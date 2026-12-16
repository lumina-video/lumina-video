use std::any::Any;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ffmpeg_next as ffmpeg;
use ffmpeg_next::ffi;

use crate::audio::AudioSamples;
use crate::media_backend::{
    ticks_to_duration, AudioDecode, AudioDecoderProvider, AudioOutput, ChapterInfo, ContainerInfo,
    DecodedVideo, DecoderOptions, Demuxer, DemuxerProvider, MediaError, MediaProviders,
    NativeHandle, Packet, PacketFactory, PacketPayload, ProgramInfo, RawCodec, RawVideoDecoder,
    RawVideoSpec, Receive, StreamInfo, StreamKind, SubtitleCue, SubtitleDecode,
    SubtitleDecoderProvider, VideoDecode, VideoDecoderProvider,
};
use crate::video::{CpuFrame, DecodedFrame, PixelFormat, Plane};

pub fn providers() -> MediaProviders {
    MediaProviders {
        demuxer: Arc::new(FfmpegDemuxerProvider),
        hardware_video: Vec::new(),
        software_video: Arc::new(FfmpegVideoProvider),
        audio: Arc::new(FfmpegAudioProvider),
        subtitle: Arc::new(FfmpegSubtitleProvider),
    }
}

fn init() -> Result<(), MediaError> {
    ffmpeg::init().map_err(|e| MediaError::Open(format!("FFmpeg init failed: {e}")))
}

struct SharedParameters(Mutex<ffmpeg::codec::Parameters>);

fn parameters_of(stream: &StreamInfo) -> Result<ffmpeg::codec::Parameters, MediaError> {
    let shared = stream
        .native
        .get::<SharedParameters>()
        .ok_or_else(|| MediaError::Unsupported("stream does not come from FFmpeg".into()))?;
    Ok(shared.0.lock().unwrap_or_else(|e| e.into_inner()).clone())
}

fn meta_get(meta: &ffmpeg::DictionaryRef<'_>, key: &str) -> Option<String> {
    meta.get(key)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn checked_pixel_format(raw: i32) -> Option<ffmpeg::format::Pixel> {
    let mut descriptor = std::ptr::null();
    loop {
        // SAFETY: av_pix_fmt_desc_next walks libavutil's static descriptor table and
        // accepts null for the first entry; it returns null after the last one.
        descriptor = unsafe { ffi::av_pix_fmt_desc_next(descriptor) };
        if descriptor.is_null() {
            return None;
        }
        // SAFETY: descriptor is a non null pointer returned by libavutil just above.
        let format = unsafe { ffi::av_pix_fmt_desc_get_id(descriptor) };
        if format as i32 == raw {
            return Some(ffmpeg::format::Pixel::from(format));
        }
    }
}

fn bit_depth_of(format: ffmpeg::format::Pixel) -> u8 {
    let Some(descriptor) = format.descriptor() else {
        return 8;
    };
    // SAFETY: the descriptor wraps a non null pointer to a static AVPixFmtDescriptor owned by libavutil.
    let depth = unsafe { (*descriptor.as_ptr()).comp[0].depth };
    u8::try_from(depth).ok().filter(|d| *d > 0).unwrap_or(8)
}

fn stream_info(stream: &ffmpeg::Stream<'_>) -> StreamInfo {
    let meta = stream.metadata();
    let params = stream.parameters();
    let disposition = stream.disposition();
    let kind = match params.medium() {
        ffmpeg::media::Type::Video => StreamKind::Video,
        ffmpeg::media::Type::Audio => StreamKind::Audio,
        ffmpeg::media::Type::Subtitle => StreamKind::Subtitle,
        _ => StreamKind::Other,
    };
    let tb = stream.time_base();
    let (width, height, channels, sample_rate, extradata, profile, depth, sar) = {
        // SAFETY: params wraps the AVCodecParameters owned by this stream, which outlives
        // the borrow, and every field read here is plain data set by avformat.
        let (raw_format, width, height, channels, sample_rate, extra, profile_id, sar) = unsafe {
            let p = params.as_ptr();
            let extra = if (*p).extradata.is_null() || (*p).extradata_size <= 0 {
                Vec::new()
            } else {
                std::slice::from_raw_parts((*p).extradata, (*p).extradata_size as usize).to_vec()
            };
            (
                (*p).format,
                (*p).width.max(0) as u32,
                (*p).height.max(0) as u32,
                (*p).ch_layout.nb_channels.max(0) as u32,
                (*p).sample_rate.max(0) as u32,
                extra,
                (*p).profile,
                (*p).sample_aspect_ratio,
            )
        };
        let depth = if kind == StreamKind::Video {
            checked_pixel_format(raw_format).map(bit_depth_of)
        } else {
            None
        };
        (
            width,
            height,
            channels,
            sample_rate,
            extra,
            format!(
                "{:?}",
                ffmpeg::codec::Profile::from((params.id(), profile_id))
            ),
            depth,
            sar,
        )
    };
    let rate = stream.avg_frame_rate();
    let fps = rate.numerator() as f32 / rate.denominator().max(1) as f32;
    StreamInfo {
        index: stream.index(),
        kind,
        codec: params.id().name().to_string(),
        extradata,
        native: NativeHandle(Some(Arc::new(SharedParameters(Mutex::new(params.clone()))))),
        profile: Some(profile),
        bit_depth: depth,
        language: meta_get(&meta, "language"),
        title: meta_get(&meta, "title"),
        default: disposition.contains(ffmpeg::format::stream::Disposition::DEFAULT),
        forced: disposition.contains(ffmpeg::format::stream::Disposition::FORCED),
        hearing_impaired: disposition
            .contains(ffmpeg::format::stream::Disposition::HEARING_IMPAIRED),
        bitmap_subtitle: matches!(
            params.id(),
            ffmpeg::codec::Id::DVD_SUBTITLE
                | ffmpeg::codec::Id::HDMV_PGS_SUBTITLE
                | ffmpeg::codec::Id::DVB_SUBTITLE
                | ffmpeg::codec::Id::XSUB
        ),
        width,
        height,
        frame_rate: (fps.is_finite() && fps > 0.0).then_some(fps),
        pixel_aspect_ratio: (sar.num > 0 && sar.den > 0).then(|| sar.num as f32 / sar.den as f32),
        channels,
        sample_rate,
        bit_rate: params.bit_rate().max(0) as u64,
        time_base: (tb.numerator(), tb.denominator()),
        start_time: ticks_to_duration(stream.start_time(), (tb.numerator(), tb.denominator())),
    }
}

fn container_info(input: &ffmpeg::format::context::Input) -> ContainerInfo {
    let streams: Vec<StreamInfo> = input.streams().map(|s| stream_info(&s)).collect();
    let chapters = input
        .chapters()
        .filter_map(|ch| {
            let base = ch.time_base();
            let tb = (base.numerator(), base.denominator());
            Some(ChapterInfo {
                start: ticks_to_duration(ch.start(), tb)?,
                end: ticks_to_duration(ch.end(), tb),
                title: meta_get(&ch.metadata(), "title"),
            })
        })
        .collect();
    let mut programs = Vec::new();
    // SAFETY: input owns a fully opened AVFormatContext, so nb_programs, programs and each
    // program's stream_index table are valid for the loop, and null entries are skipped.
    unsafe {
        let ctx = input.as_ptr();
        for i in 0..(*ctx).nb_programs as usize {
            let program = *(*ctx).programs.add(i);
            if program.is_null() {
                continue;
            }
            let dict = ffmpeg::DictionaryRef::wrap((*program).metadata);
            let bit_rate = dict
                .get("variant_bitrate")
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            let ids: Vec<usize> = (0..(*program).nb_stream_indexes as usize)
                .map(|j| *(*program).stream_index.add(j) as usize)
                .collect();
            let video = ids
                .iter()
                .filter_map(|&idx| streams.get(idx))
                .find(|s| s.kind == StreamKind::Video);
            programs.push(ProgramInfo {
                index: i,
                bit_rate,
                width: video.map(|v| v.width),
                height: video.map(|v| v.height),
                streams: ids,
            });
        }
    }
    ContainerInfo {
        duration: (input.duration() > 0).then(|| {
            Duration::from_micros(
                (input.duration() as f64 * 1_000_000.0 / ffi::AV_TIME_BASE as f64) as u64,
            )
        }),
        streams,
        chapters,
        programs,
    }
}

struct FfPacket(ffmpeg::Packet);

impl PacketPayload for FfPacket {
    fn bytes(&self) -> &[u8] {
        self.0.data().unwrap_or(&[])
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

fn ff_packet(packet: &Packet) -> Result<&ffmpeg::Packet, MediaError> {
    packet
        .payload
        .as_any()
        .downcast_ref::<FfPacket>()
        .map(|p| &p.0)
        .ok_or_else(|| MediaError::Unsupported("packet does not come from FFmpeg".into()))
}

pub struct FfmpegDemuxerProvider;

pub fn video_format(stream: &StreamInfo) -> Option<crate::annexb::VideoFormat> {
    let kind = crate::annexb::NalCodec::of(&stream.codec)?;
    let (profile, level) = stream
        .native
        .get::<SharedParameters>()
        .map(|shared| {
            let params = shared.0.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: params wraps an AVCodecParameters owned by the shared clone; profile and
            // level are plain integers.
            unsafe { ((*params.as_ptr()).profile, (*params.as_ptr()).level) }
        })
        .unwrap_or((-99, -99));
    Some(crate::annexb::format_of(
        kind,
        &stream.extradata,
        profile,
        level,
    ))
}

pub fn input_location(url: &str) -> std::borrow::Cow<'_, str> {
    use std::borrow::Cow;
    match url.strip_prefix("file://") {
        Some(path) => {
            let path = if cfg!(windows) {
                path.strip_prefix('/')
                    .filter(|p| p.get(1..2) == Some(":"))
                    .unwrap_or(path)
            } else {
                path
            };
            Cow::Owned(percent_decode(path))
        }
        None => Cow::Borrowed(url),
    }
}

fn percent_decode(path: &str) -> String {
    let bytes = path.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while let Some(&b) = bytes.get(i) {
        let hex = |c: u8| (c as char).to_digit(16).map(|d| d as u8);
        let escaped = (b == b'%')
            .then(|| {
                let hi = bytes.get(i + 1).copied().and_then(hex)?;
                let lo = bytes.get(i + 2).copied().and_then(hex)?;
                Some(hi * 16 + lo)
            })
            .flatten();
        match escaped {
            Some(byte) => {
                out.push(byte);
                i += 3;
            }
            None => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8(out).unwrap_or_else(|_| path.to_string())
}

const NETWORK_READ_TIMEOUT_US: &str = "15000000";

fn is_network_location(location: &str) -> bool {
    location
        .split_once("://")
        .is_some_and(|(scheme, _)| !scheme.eq_ignore_ascii_case("file"))
}

const LIVE_GOP_US: u64 = 960_000;
const LIVE_PMT_REPEAT_US: u64 = 500_000;
const LIVE_MAX_BYTES_PER_SEC: u64 = 2_000_000;

fn live_analyze_us() -> u64 {
    LIVE_GOP_US + LIVE_PMT_REPEAT_US
}

fn live_probe_bytes() -> u64 {
    live_analyze_us() * LIVE_MAX_BYTES_PER_SEC / 1_000_000
}

fn is_live_tuner_location(location: &str) -> bool {
    let Some((scheme, rest)) = location.split_once("://") else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("http") {
        return false;
    }
    rest.split_once('?').is_some_and(|(_, query)| {
        query
            .split('&')
            .any(|p| p.starts_with("freq=") || p.starts_with("msys="))
    })
}

impl DemuxerProvider for FfmpegDemuxerProvider {
    fn name(&self) -> &str {
        "ffmpeg"
    }

    fn open(&self, url: &str) -> Result<Box<dyn Demuxer>, MediaError> {
        self.open_cancellable(url, Arc::new(AtomicBool::new(false)))
    }

    fn open_cancellable(
        &self,
        url: &str,
        cancel: Arc<AtomicBool>,
    ) -> Result<Box<dyn Demuxer>, MediaError> {
        init()?;
        let location = input_location(url);
        let location = location.as_ref();
        if location.contains('\0') {
            return Err(MediaError::Open(format!(
                "Failed to open {url}: embedded NUL"
            )));
        }
        let mut options = ffmpeg::Dictionary::new();
        if is_network_location(location) {
            options.set("rw_timeout", NETWORK_READ_TIMEOUT_US);
            options.set("timeout", NETWORK_READ_TIMEOUT_US);
        }
        if is_live_tuner_location(location) {
            options.set("analyzeduration", &live_analyze_us().to_string());
            options.set("probesize", &live_probe_bytes().to_string());
        }
        let input = ffmpeg::format::input_with_interrupt_and_dictionary(
            location,
            move || cancel.load(Ordering::Acquire),
            options,
        )
        .map_err(|e| MediaError::Open(format!("Failed to open {url}: {e}")))?;
        let info = container_info(&input);
        Ok(Box::new(FfmpegDemuxer { input, info }))
    }
}

struct FfmpegDemuxer {
    input: ffmpeg::format::context::Input,
    info: ContainerInfo,
}

impl Demuxer for FfmpegDemuxer {
    fn info(&self) -> &ContainerInfo {
        &self.info
    }

    fn read(&mut self) -> Result<Option<Packet>, MediaError> {
        let mut packet = ffmpeg::Packet::empty();
        match packet.read(&mut self.input) {
            Ok(()) => Ok(Some(Packet {
                stream: packet.stream(),
                pts: packet.pts(),
                dts: packet.dts(),
                duration: packet.duration(),
                keyframe: packet.is_key(),
                payload: Box::new(FfPacket(packet)),
            })),
            Err(ffmpeg::Error::Eof) => Ok(None),
            Err(e) => Err(MediaError::Decode(format!("read: {e}"))),
        }
    }

    fn seek(&mut self, position: Duration) -> Result<(), MediaError> {
        let ts = position.as_micros() as i64;
        let kept = self.enable_every_stream();
        let result = self
            .input
            .seek(ts, ..ts)
            .or_else(|_| self.input.seek(ts, ..))
            .map_err(|e| MediaError::Seek(format!("{e}")));
        self.restore_streams(kept);
        result
    }

    fn set_active_streams(&mut self, streams: &[usize]) -> Result<(), MediaError> {
        // SAFETY: self.input owns an opened AVFormatContext whose streams table has
        // nb_streams valid entries, and discard is a plain field avformat reads per packet.
        unsafe {
            let ctx = self.input.as_mut_ptr();
            for i in 0..(*ctx).nb_streams as usize {
                let stream = *(*ctx).streams.add(i);
                (*stream).discard = if streams.contains(&i) {
                    ffi::AVDiscard::AVDISCARD_DEFAULT
                } else {
                    ffi::AVDiscard::AVDISCARD_ALL
                };
            }
        }
        Ok(())
    }
}

impl FfmpegDemuxer {
    fn enable_every_stream(&mut self) -> Vec<ffi::AVDiscard> {
        // SAFETY: self.input owns an opened AVFormatContext whose streams table has nb_streams valid entries, and discard is a plain field avformat reads per packet.
        unsafe {
            let ctx = self.input.as_mut_ptr();
            (0..(*ctx).nb_streams as usize)
                .map(|i| {
                    let stream = *(*ctx).streams.add(i);
                    let was = (*stream).discard;
                    (*stream).discard = ffi::AVDiscard::AVDISCARD_DEFAULT;
                    was
                })
                .collect()
        }
    }

    fn restore_streams(&mut self, kept: Vec<ffi::AVDiscard>) {
        // SAFETY: the same context and stream count as enable_every_stream, which produced one entry per stream.
        unsafe {
            let ctx = self.input.as_mut_ptr();
            for (i, was) in kept.into_iter().enumerate() {
                let stream = *(*ctx).streams.add(i);
                (*stream).discard = was;
            }
        }
    }
}

pub struct FfmpegVideoProvider;

impl VideoDecoderProvider for FfmpegVideoProvider {
    fn name(&self) -> &str {
        "ffmpeg-software"
    }

    fn supports(&self, stream: &StreamInfo) -> Result<(), String> {
        let id = stream_codec_id(stream)?;
        software_decoder(id)
            .map(|_| ())
            .map_err(|why| format!("{why} ({})", stream.codec))
    }

    fn supports_raw(&self, codec: RawCodec) -> Result<(), String> {
        software_decoder(raw_codec_id(codec)).map(|_| ())
    }

    fn open_raw(&self, spec: &RawVideoSpec) -> Result<RawVideoDecoder, MediaError> {
        init()?;
        let codec = software_decoder(raw_codec_id(spec.codec)).map_err(MediaError::Unsupported)?;
        let mut context = ffmpeg::codec::context::Context::new_with_codec(codec);
        if !spec.extradata.is_empty() {
            context.set_extradata(Some(&spec.extradata));
        }
        if spec.low_latency {
            context.set_flags(ffmpeg::codec::Flags::LOW_DELAY);
            context.set_threading(ffmpeg::threading::Config::kind(
                ffmpeg::threading::Type::None,
            ));
        }
        let decoder = context
            .decoder()
            .video()
            .map_err(|e| MediaError::Open(format!("open decoder: {e}")))?;
        Ok(RawVideoDecoder {
            decoder: Box::new(FfmpegVideoDecode {
                decoder,
                scaler: None,
                time_base: (1, 1_000_000),
            }),
            packets: Box::new(FfPacketFactory::new()),
        })
    }

    fn open(
        &self,
        stream: &StreamInfo,
        options: DecoderOptions,
    ) -> Result<Box<dyn VideoDecode>, MediaError> {
        init()?;
        let mut context = ffmpeg::codec::context::Context::from_parameters(parameters_of(stream)?)
            .map_err(|e| MediaError::Open(format!("codec context: {e}")))?;
        let mut threading = ffmpeg::threading::Config::kind(ffmpeg::threading::Type::Frame);
        threading.count = options.threads;
        context.set_threading(threading);
        let decoder = context
            .decoder()
            .video()
            .map_err(|e| MediaError::Open(format!("open decoder: {e}")))?;
        Ok(Box::new(FfmpegVideoDecode {
            decoder,
            scaler: None,
            time_base: stream.time_base,
        }))
    }
}

fn raw_codec_id(codec: RawCodec) -> ffmpeg::codec::Id {
    match codec {
        RawCodec::H264 => ffmpeg::codec::Id::H264,
        RawCodec::H265 => ffmpeg::codec::Id::HEVC,
        RawCodec::Av1 => ffmpeg::codec::Id::AV1,
        RawCodec::Vp9 => ffmpeg::codec::Id::VP9,
    }
}

struct FfPacketFactory {
    reusable: Option<Packet>,
    allocations: Arc<std::sync::atomic::AtomicU64>,
}

impl FfPacketFactory {
    fn new() -> Self {
        Self {
            reusable: None,
            allocations: Arc::new(std::sync::atomic::AtomicU64::new(0)),
        }
    }

    fn fresh(&self, data: &[u8], pts_us: u64, keyframe: bool) -> Packet {
        let mut packet = ffmpeg::Packet::copy(data);
        let ts = i64::try_from(pts_us).ok();
        packet.set_pts(ts);
        packet.set_dts(ts);
        if keyframe {
            packet.set_flags(ffmpeg::codec::packet::Flags::KEY);
        }
        Packet {
            stream: 0,
            pts: ts,
            dts: ts,
            duration: 0,
            keyframe,
            payload: Box::new(FfPacket(packet)),
        }
    }

    fn overwrite_in_place(packet: &mut ffmpeg::Packet, data: &[u8]) -> bool {
        let padding = ffi::AV_INPUT_BUFFER_PADDING_SIZE as usize;
        // SAFETY: the packet owns its AVBufferRef, so buf, its data and its size are valid; the buffer is rewritten only when this packet holds the sole reference, so the decoder cannot still read it, and the copy plus zeroed padding stay inside the buffer size that was just checked.
        unsafe {
            let raw = ffmpeg::packet::Mut::as_mut_ptr(packet);
            let buf = (*raw).buf;
            if buf.is_null() || ffi::av_buffer_get_ref_count(buf) != 1 {
                return false;
            }
            if (*buf).size < data.len() + padding || (*raw).data.is_null() {
                return false;
            }
            std::ptr::copy_nonoverlapping(data.as_ptr(), (*raw).data, data.len());
            std::ptr::write_bytes((*raw).data.add(data.len()), 0, padding);
            (*raw).size = data.len() as i32;
        }
        true
    }
}

impl PacketFactory for FfPacketFactory {
    fn packet(&self, data: &[u8], pts_us: u64, keyframe: bool) -> Packet {
        self.fresh(data, pts_us, keyframe)
    }

    fn fill(&mut self, data: &[u8], pts_us: u64, keyframe: bool) -> &Packet {
        let ts = i64::try_from(pts_us).ok();
        let reused = match self.reusable.as_mut() {
            Some(existing) => match existing.payload.as_any_mut().downcast_mut::<FfPacket>() {
                Some(ff) => {
                    if Self::overwrite_in_place(&mut ff.0, data) {
                        ff.0.set_pts(ts);
                        ff.0.set_dts(ts);
                        ff.0.set_flags(if keyframe {
                            ffmpeg::codec::packet::Flags::KEY
                        } else {
                            ffmpeg::codec::packet::Flags::empty()
                        });
                        existing.pts = ts;
                        existing.dts = ts;
                        existing.keyframe = keyframe;
                        true
                    } else {
                        false
                    }
                }
                None => false,
            },
            None => false,
        };
        if !reused {
            self.allocations
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.reusable = Some(self.fresh(data, pts_us, keyframe));
        }
        self.reusable
            .as_ref()
            .unwrap_or_else(|| unreachable!("a packet was just stored"))
    }

    fn buffer_allocations(&self) -> u64 {
        self.allocations.load(std::sync::atomic::Ordering::Relaxed)
    }
}

fn needs_hardware_device(decoder_name: &str) -> bool {
    decoder_name == "av1"
}

fn software_decoder(id: ffmpeg::codec::Id) -> Result<ffmpeg::Codec, String> {
    let codec =
        ffmpeg::decoder::find(id).ok_or_else(|| format!("no software decoder built for {id:?}"))?;
    if needs_hardware_device(codec.name()) {
        return Err(format!(
            "the only {id:?} decoder built is {}, which needs a hardware device; build FFmpeg with libdav1d",
            codec.name()
        ));
    }
    Ok(codec)
}

fn stream_codec_id(stream: &StreamInfo) -> Result<ffmpeg::codec::Id, String> {
    let params = parameters_of(stream).map_err(|e| e.to_string())?;
    Ok(params.id())
}

pub fn stream_colour(stream: &StreamInfo) -> Option<crate::colour::ColourInfo> {
    if stream.kind != StreamKind::Video {
        return None;
    }
    let params = parameters_of(stream).ok()?;
    // SAFETY: params owns a valid AVCodecParameters for the duration of this call; the side
    // data array and every entry it points at are owned by it and only read here.
    unsafe {
        let p = params.as_ptr();
        let mut mastering: Option<&[u8]> = None;
        let mut light: Option<&[u8]> = None;
        let mut dovi: Option<&[u8]> = None;
        let count = (*p).nb_coded_side_data.max(0) as usize;
        if !(*p).coded_side_data.is_null() {
            let entries = std::slice::from_raw_parts((*p).coded_side_data, count);
            for e in entries {
                if e.data.is_null() || e.size == 0 || e.size > 4096 {
                    continue;
                }
                let bytes = std::slice::from_raw_parts(e.data, e.size);
                match e.type_ {
                    ffi::AVPacketSideDataType::AV_PKT_DATA_MASTERING_DISPLAY_METADATA => {
                        mastering = Some(bytes)
                    }
                    ffi::AVPacketSideDataType::AV_PKT_DATA_CONTENT_LIGHT_LEVEL => {
                        light = Some(bytes)
                    }
                    ffi::AVPacketSideDataType::AV_PKT_DATA_DOVI_CONF => dovi = Some(bytes),
                    _ => {}
                }
            }
        }
        let range = match (*p).color_range {
            ffi::AVColorRange::AVCOL_RANGE_MPEG => 1,
            ffi::AVColorRange::AVCOL_RANGE_JPEG => 2,
            _ => 0,
        };
        Some(crate::colour_parse::colour_from_stream(
            &crate::colour_parse::StreamColourTags {
                primaries: (*p).color_primaries as u8,
                transfer: (*p).color_trc as u8,
                matrix: (*p).color_space as u8,
                range,
                bit_depth: stream.bit_depth.unwrap_or(8),
                width: stream.width,
                mastering,
                content_light: light,
                dovi_config: dovi,
            },
        ))
    }
}

fn frame_side_data(frame: &ffmpeg::frame::Video) -> crate::colour::FrameColour {
    let mut out = crate::colour::FrameColour::default();
    // SAFETY: frame wraps a valid AVFrame; side_data points at nb_side_data entries owned by
    // it, each with data of the stated size, and all of it is only read here.
    unsafe {
        let f = frame.as_ptr();
        let count = (*f).nb_side_data.max(0) as usize;
        if (*f).side_data.is_null() || count == 0 {
            return out;
        }
        for &entry in std::slice::from_raw_parts((*f).side_data, count.min(64)) {
            if entry.is_null() {
                continue;
            }
            let e = &*entry;
            if e.data.is_null() || e.size == 0 || e.size > 65_536 {
                continue;
            }
            let bytes = std::slice::from_raw_parts(e.data, e.size);
            match e.type_ {
                ffi::AVFrameSideDataType::AV_FRAME_DATA_MASTERING_DISPLAY_METADATA => {
                    out.mastering = crate::colour_parse::parse_ffmpeg_mastering(bytes)
                        .ok()
                        .filter(crate::colour::MasteringDisplay::is_present);
                }
                ffi::AVFrameSideDataType::AV_FRAME_DATA_CONTENT_LIGHT_LEVEL => {
                    out.content_light = crate::colour_parse::parse_ffmpeg_content_light(bytes).ok();
                }
                ffi::AVFrameSideDataType::AV_FRAME_DATA_DOVI_RPU_BUFFER => {
                    let body = if bytes.first() == Some(&0x19) {
                        &bytes[1..]
                    } else {
                        bytes
                    };
                    out.dolby_vision_rpu = crate::colour_parse::parse_rpu_header(body).ok();
                }
                _ => {}
            }
        }
    }
    out
}

struct FfmpegVideoDecode {
    decoder: ffmpeg::decoder::Video,
    scaler: Option<ffmpeg::software::scaling::Context>,
    time_base: (i32, i32),
}

// SAFETY: the decoder and scaler are owned by this value alone and are only used
// through &mut self, so moving it to another thread cannot alias them.
unsafe impl Send for FfmpegVideoDecode {}

impl FfmpegVideoDecode {
    fn convert(&mut self, frame: &ffmpeg::frame::Video) -> Result<CpuFrame, MediaError> {
        match frame.format() {
            ffmpeg::format::Pixel::YUV420P => Ok(copy_planes(frame, PixelFormat::Yuv420p, 3)),
            ffmpeg::format::Pixel::NV12 => Ok(copy_planes(frame, PixelFormat::Nv12, 2)),
            ffmpeg::format::Pixel::YUV420P10LE => Ok(copy_planes(frame, PixelFormat::Yuv420p10, 3)),
            ffmpeg::format::Pixel::P010LE => Ok(copy_planes(frame, PixelFormat::P010, 2)),
            src => {
                let (width, height) = (frame.width(), frame.height());
                let stale = self.scaler.as_ref().is_none_or(|s| {
                    let i = s.input();
                    i.format != src || i.width != width || i.height != height
                });
                if stale {
                    self.scaler = Some(
                        ffmpeg::software::scaling::Context::get(
                            src,
                            width,
                            height,
                            ffmpeg::format::Pixel::RGBA,
                            width,
                            height,
                            ffmpeg::software::scaling::Flags::BILINEAR,
                        )
                        .map_err(|e| MediaError::Decode(format!("scaler: {e}")))?,
                    );
                }
                let Some(scaler) = self.scaler.as_mut() else {
                    return Err(MediaError::Decode("scaler missing".into()));
                };
                let mut out = ffmpeg::frame::Video::empty();
                scaler
                    .run(frame, &mut out)
                    .map_err(|e| MediaError::Decode(format!("scale: {e}")))?;
                Ok(copy_planes(&out, PixelFormat::Rgba, 1))
            }
        }
    }
}

fn copy_planes(frame: &ffmpeg::frame::Video, format: PixelFormat, planes: usize) -> CpuFrame {
    let planes = (0..planes)
        .map(|i| {
            let stride = frame.stride(i);
            let rows = frame.plane_height(i) as usize;
            let row_bytes = match format {
                PixelFormat::Rgba | PixelFormat::Bgra => frame.width() as usize * 4,
                PixelFormat::Rgb24 => frame.width() as usize * 3,
                PixelFormat::Nv12 if i == 1 => frame.plane_width(i) as usize * 2,
                PixelFormat::P010 if i == 1 => frame.plane_width(i) as usize * 4,
                PixelFormat::P010 | PixelFormat::Yuv420p10 => frame.plane_width(i) as usize * 2,
                _ => frame.plane_width(i) as usize,
            };
            let data = frame.data(i);
            let mut out = Vec::with_capacity(row_bytes * rows);
            for y in 0..rows {
                let start = y * stride;
                if let Some(row) = data.get(start..start + row_bytes) {
                    out.extend_from_slice(row);
                }
            }
            Plane {
                data: out,
                stride: row_bytes,
            }
        })
        .collect();
    CpuFrame::new(format, frame.width(), frame.height(), planes)
}

impl VideoDecode for FfmpegVideoDecode {
    fn send(&mut self, packet: &Packet) -> Result<(), MediaError> {
        self.decoder
            .send_packet(ff_packet(packet)?)
            .map_err(|e| MediaError::Decode(format!("send packet: {e}")))
    }

    fn drain(&mut self) {
        self.decoder.send_eof().ok();
    }

    fn receive(&mut self) -> Result<Receive<DecodedVideo>, MediaError> {
        let mut frame = ffmpeg::frame::Video::empty();
        match self.decoder.receive_frame(&mut frame) {
            Ok(()) => {
                let ts = frame.timestamp().or(frame.pts()).unwrap_or(0);
                let pts = ticks_to_duration(ts, self.time_base).unwrap_or(Duration::ZERO);
                Ok(Receive::Item(DecodedVideo {
                    pts,
                    side: frame_side_data(&frame),
                    frame: DecodedFrame::Cpu(self.convert(&frame)?),
                }))
            }
            Err(ffmpeg::Error::Eof) => Ok(Receive::Finished),
            Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::error::EAGAIN => {
                Ok(Receive::NeedInput)
            }
            Err(e) => Err(MediaError::Decode(format!("decode: {e}"))),
        }
    }

    fn flush(&mut self) {
        self.decoder.flush();
    }
}

pub struct FfmpegAudioProvider;

impl AudioDecoderProvider for FfmpegAudioProvider {
    fn name(&self) -> &str {
        "ffmpeg"
    }

    fn supports(&self, stream: &StreamInfo) -> Result<(), String> {
        let id = stream_codec_id(stream)?;
        ffmpeg::decoder::find(id)
            .map(|_| ())
            .ok_or_else(|| format!("no audio decoder built for {}", stream.codec))
    }

    fn open(
        &self,
        stream: &StreamInfo,
        output: AudioOutput,
    ) -> Result<Box<dyn AudioDecode>, MediaError> {
        init()?;
        let context = ffmpeg::codec::context::Context::from_parameters(parameters_of(stream)?)
            .map_err(|e| MediaError::Open(format!("codec context: {e}")))?;
        let decoder = context
            .decoder()
            .audio()
            .map_err(|e| MediaError::Open(format!("open decoder: {e}")))?;
        Ok(Box::new(FfmpegAudioDecode {
            decoder,
            resampler: None,
            output: AudioOutput {
                channels: supported_output_channels(output.channels),
                ..output
            },
            time_base: stream.time_base,
            next_pts: None,
        }))
    }
}

struct FfmpegAudioDecode {
    decoder: ffmpeg::decoder::Audio,
    resampler: Option<ffmpeg::software::resampling::Context>,
    output: AudioOutput,
    time_base: (i32, i32),
    next_pts: Option<i64>,
}

// SAFETY: the decoder and resampler are owned by this value alone and are only used
// through &mut self, so moving it to another thread cannot alias them.
unsafe impl Send for FfmpegAudioDecode {}

impl FfmpegAudioDecode {
    fn output_layout(&self) -> ffmpeg::ChannelLayout {
        ffmpeg_layout(self.output.channels)
    }

    fn ensure_resampler(&mut self, frame: &ffmpeg::frame::Audio) -> Result<(), MediaError> {
        let stale = self.resampler.as_ref().is_none_or(|r| {
            let i = r.input();
            i.format != frame.format()
                || i.rate != frame.rate()
                || i.channel_layout != frame.channel_layout()
        });
        if stale {
            let layout = self.output_layout();
            self.resampler = Some(
                ffmpeg::software::resampling::Context::get(
                    frame.format(),
                    frame.channel_layout(),
                    frame.rate(),
                    ffmpeg::format::Sample::F32(ffmpeg::format::sample::Type::Packed),
                    layout,
                    self.output.sample_rate,
                )
                .map_err(|e| MediaError::Decode(format!("resampler: {e}")))?,
            );
        }
        Ok(())
    }
}

impl FfmpegAudioDecode {
    fn flush_resampler_tail(&mut self) -> Option<AudioSamples> {
        let mut resampler = self.resampler.take()?;
        let layout = self.output_layout();
        let capacity = resampler.delay().map_or(0, |d| d.output.max(0) as usize) + 64;
        let mut out = ffmpeg::frame::Audio::new(
            ffmpeg::format::Sample::F32(ffmpeg::format::sample::Type::Packed),
            capacity,
            layout,
        );
        resampler.flush(&mut out).ok()?;
        let channels = self.output.channels.max(1) as usize;
        let wanted = out.samples() * channels;
        if wanted == 0 {
            return None;
        }
        let data: Vec<f32> = out
            .data(0)
            .as_chunks::<4>()
            .0
            .iter()
            .take(wanted)
            .map(|b| f32::from_ne_bytes(*b))
            .collect();
        let pts = self
            .next_pts
            .and_then(|t| ticks_to_duration(t, self.time_base))
            .unwrap_or(Duration::ZERO);
        Some(AudioSamples {
            data,
            sample_rate: self.output.sample_rate,
            channels: self.output.channels,
            pts,
        })
    }
}

impl AudioDecode for FfmpegAudioDecode {
    fn send(&mut self, packet: &Packet) -> Result<(), MediaError> {
        self.decoder
            .send_packet(ff_packet(packet)?)
            .map_err(|e| MediaError::Decode(format!("send packet: {e}")))
    }

    fn drain(&mut self) {
        self.decoder.send_eof().ok();
    }

    fn receive(&mut self) -> Result<Receive<AudioSamples>, MediaError> {
        let mut frame = ffmpeg::frame::Audio::empty();
        match self.decoder.receive_frame(&mut frame) {
            Ok(()) => {
                self.ensure_resampler(&frame)?;
                let layout = self.output_layout();
                let Some(resampler) = self.resampler.as_mut() else {
                    return Err(MediaError::Decode("resampler missing".into()));
                };
                let capacity = (frame.samples() as u64 * self.output.sample_rate as u64
                    / frame.rate().max(1) as u64) as usize
                    + resampler.delay().map_or(0, |d| d.output.max(0) as usize)
                    + 64;
                let mut out = ffmpeg::frame::Audio::new(
                    ffmpeg::format::Sample::F32(ffmpeg::format::sample::Type::Packed),
                    capacity,
                    layout,
                );
                resampler
                    .run(&frame, &mut out)
                    .map_err(|e| MediaError::Decode(format!("resample: {e}")))?;
                let channels = self.output.channels.max(1) as usize;
                let wanted = out.samples() * channels;
                let data: Vec<f32> = out
                    .data(0)
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .take(wanted)
                    .map(|b| f32::from_ne_bytes(*b))
                    .collect();
                let ts = frame.pts().unwrap_or(0);
                self.next_pts = Some(ts + frame.samples() as i64);
                Ok(Receive::Item(AudioSamples {
                    data,
                    sample_rate: self.output.sample_rate,
                    channels: self.output.channels,
                    pts: ticks_to_duration(ts, self.time_base).unwrap_or(Duration::ZERO),
                }))
            }
            Err(ffmpeg::Error::Eof) => match self.flush_resampler_tail() {
                Some(tail) => Ok(Receive::Item(tail)),
                None => Ok(Receive::Finished),
            },
            Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::error::EAGAIN => {
                Ok(Receive::NeedInput)
            }
            Err(e) => Err(MediaError::Decode(format!("decode: {e}"))),
        }
    }

    fn flush(&mut self) {
        self.decoder.flush();
        self.resampler = None;
        self.next_pts = None;
    }

    fn set_output_rate(&mut self, sample_rate: u32) {
        self.output.sample_rate = sample_rate.max(1);
        self.resampler = None;
    }

    fn set_output_channels(&mut self, channels: u16) {
        self.output.channels = supported_output_channels(channels);
        self.resampler = None;
    }
}

fn supported_output_channels(channels: u16) -> u16 {
    crate::audio_passthrough::ChannelLayout::largest_within(channels).channels()
}

fn ffmpeg_layout(channels: u16) -> ffmpeg::ChannelLayout {
    match supported_output_channels(channels) {
        1 => ffmpeg::ChannelLayout::MONO,
        6 => ffmpeg::ChannelLayout::_5POINT1,
        8 => ffmpeg::ChannelLayout::_7POINT1,
        _ => ffmpeg::ChannelLayout::STEREO,
    }
}

pub struct FfmpegSubtitleProvider;

impl SubtitleDecoderProvider for FfmpegSubtitleProvider {
    fn name(&self) -> &str {
        "ffmpeg"
    }

    fn supports(&self, stream: &StreamInfo) -> Result<(), String> {
        if stream.bitmap_subtitle {
            return Err("bitmap subtitles cannot be drawn as text".into());
        }
        let id = stream_codec_id(stream)?;
        ffmpeg::decoder::find(id)
            .map(|_| ())
            .ok_or_else(|| format!("no subtitle decoder built for {}", stream.codec))
    }

    fn open(&self, stream: &StreamInfo) -> Result<Box<dyn SubtitleDecode>, MediaError> {
        init()?;
        let context = ffmpeg::codec::context::Context::from_parameters(parameters_of(stream)?)
            .map_err(|e| MediaError::Open(format!("codec context: {e}")))?;
        let decoder = context
            .decoder()
            .subtitle()
            .map_err(|e| MediaError::Open(format!("open decoder: {e}")))?;
        Ok(Box::new(FfmpegSubtitleDecode {
            decoder,
            time_base: stream.time_base,
        }))
    }
}

struct FfmpegSubtitleDecode {
    decoder: ffmpeg::decoder::Subtitle,
    time_base: (i32, i32),
}

// SAFETY: the decoder is owned by this value alone and is only used through &mut self.
unsafe impl Send for FfmpegSubtitleDecode {}

struct SubtitleGuard(ffmpeg::Subtitle);

impl SubtitleGuard {
    fn new() -> Self {
        Self(ffmpeg::Subtitle::new())
    }
}

impl Drop for SubtitleGuard {
    fn drop(&mut self) {
        // SAFETY: the guard owns the AVSubtitle, which was either zeroed or filled by avcodec_decode_subtitle2, and avsubtitle_free accepts both.
        unsafe { ffi::avsubtitle_free(self.0.as_mut_ptr()) };
    }
}

impl SubtitleDecode for FfmpegSubtitleDecode {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<SubtitleCue>, MediaError> {
        let ff = ff_packet(packet)?;
        let mut guard = SubtitleGuard::new();
        let sub = &mut guard.0;
        if !self.decoder.decode(ff, sub).unwrap_or(false) {
            return Ok(Vec::new());
        }
        let base = packet
            .pts
            .and_then(|p| ticks_to_duration(p, self.time_base))
            .unwrap_or(Duration::ZERO);
        let start = base + Duration::from_millis(sub.start() as u64);
        let end = if sub.end() > sub.start() {
            base + Duration::from_millis(sub.end() as u64)
        } else if packet.duration > 0 {
            start
                + ticks_to_duration(packet.duration, self.time_base)
                    .unwrap_or(Duration::from_secs(3))
        } else {
            start + Duration::from_secs(3)
        };
        let mut cues = Vec::new();
        for rect in sub.rects() {
            let text = match rect {
                ffmpeg::codec::subtitle::Rect::Text(t) => t.get().to_string(),
                ffmpeg::codec::subtitle::Rect::Ass(a) => ass_text(a.get()),
                _ => continue,
            };
            if !crate::media_info::strip_markup(&text).is_empty() {
                cues.push(SubtitleCue { start, end, text });
            }
        }
        Ok(cues)
    }
}

fn ass_text(line: &str) -> String {
    let body = line.splitn(9, ',').nth(8).unwrap_or(line);
    let mut out = String::new();
    let mut in_override = false;
    let mut chars = body.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '{' => in_override = true,
            '}' => in_override = false,
            '\\' if !in_override => match chars.peek() {
                Some('N') | Some('n') => {
                    chars.next();
                    out.push('\n');
                }
                _ => out.push(c),
            },
            c if !in_override => out.push(c),
            _ => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    fn streams_with_parameters(
        file: &std::path::Path,
        analyze_us: u64,
        probe_bytes: u64,
    ) -> (usize, usize) {
        let mut options = ffmpeg::Dictionary::new();
        options.set("analyzeduration", &analyze_us.to_string());
        options.set("probesize", &probe_bytes.to_string());
        let input = ffmpeg::format::input_with_dictionary(file, options).expect("open");
        let video = input
            .streams()
            .filter(|s| s.parameters().medium() == ffmpeg::media::Type::Video)
            .filter(|s| {
                ffmpeg::codec::context::Context::from_parameters(s.parameters())
                    .ok()
                    .and_then(|c| c.decoder().video().ok())
                    .is_some_and(|v| v.width() > 0)
            })
            .count();
        let audio = input
            .streams()
            .filter(|s| s.parameters().medium() == ffmpeg::media::Type::Audio)
            .filter(|s| {
                ffmpeg::codec::context::Context::from_parameters(s.parameters())
                    .ok()
                    .and_then(|c| c.decoder().audio().ok())
                    .is_some_and(|a| a.rate() > 0)
            })
            .count();
        (video, audio)
    }

    fn late_audio_ts(late_secs: f64) -> Option<std::path::PathBuf> {
        let path =
            std::env::temp_dir().join(format!("lumina-live-probe-{}.ts", std::process::id()));
        let ok = std::process::Command::new("ffmpeg")
            .args(["-loglevel", "error", "-y"])
            .args([
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x180:rate=25:duration=6",
            ])
            .args(["-f", "lavfi", "-i", "sine=frequency=440:duration=6"])
            .args([
                "-itsoffset",
                &late_secs.to_string(),
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=880:duration=5",
            ])
            .args(["-map", "0:v", "-map", "1:a", "-map", "2:a"])
            .args([
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-g",
                "24",
                "-c:a",
                "mp2",
                "-f",
                "mpegts",
            ])
            .arg(&path)
            .status()
            .ok()?
            .success();
        ok.then_some(path)
    }

    #[test]
    fn the_live_probe_still_finds_a_second_audio_track_that_starts_a_pmt_repeat_after_the_first_key_frame(
    ) {
        let Some(file) = late_audio_ts(1.2) else {
            eprintln!("skipped: no ffmpeg");
            return;
        };
        ffmpeg::init().unwrap();
        let found =
            streams_with_parameters(&file, super::live_analyze_us(), super::live_probe_bytes());
        let too_short = streams_with_parameters(&file, 500_000, 500_000);
        let _ = std::fs::remove_file(&file);
        assert_eq!(
            found,
            (1, 2),
            "derived probe {} us",
            super::live_analyze_us()
        );
        assert!(
            too_short.1 < 2,
            "a 0.5 s probe should miss the late track: {too_short:?}"
        );
    }

    #[test]
    fn the_live_probe_is_one_gop_plus_the_longest_pmt_repeat() {
        assert_eq!(super::live_analyze_us(), 1_460_000);
        assert_eq!(super::live_probe_bytes(), 2_920_000);
    }

    #[test]
    fn a_tuner_url_gets_the_short_live_probe_and_a_file_or_server_url_does_not() {
        use super::is_live_tuner_location as live;
        assert!(live("http://10.0.0.2:8875/?src=1&freq=10773&msys=dvbs2"));
        assert!(!live("http://media.example/Videos/1/stream?static=true"));
        assert!(!live("https://10.0.0.2/?freq=1&msys=dvbs2"));
        assert!(!live("file:///a.ts"));
        assert!(!live("/tmp/a.ts"));
    }

    use super::*;

    fn video_stream(file: &str) -> StreamInfo {
        let path = format!("{}/tests/fixtures/{file}", env!("CARGO_MANIFEST_DIR"));
        let demuxer = FfmpegDemuxerProvider.open(&path).expect("open");
        let info = demuxer.info().clone();
        info.best(StreamKind::Video).expect("video").clone()
    }

    #[test]
    fn the_video_format_comes_from_the_container_without_a_video_decoder() {
        use crate::annexb::VideoFormat;
        let h264 = video_format(&video_stream("counter_h264.mkv")).unwrap();
        assert_eq!(
            h264,
            VideoFormat {
                profile_idc: Some(100),
                level_idc: Some(20),
                chroma_format_idc: Some(1),
                bit_depth: Some(8),
            }
        );
        let hevc = video_format(&video_stream("counter_hevc_10bit.mkv")).unwrap();
        assert_eq!(hevc.profile_idc, Some(2));
        assert_eq!(hevc.chroma_format_idc, Some(1));
        assert_eq!(hevc.bit_depth, Some(10));
        assert!(hevc.level_idc.is_some_and(|l| l > 0));
    }

    #[test]
    fn file_urls_become_plain_paths() {
        assert_eq!(input_location("http://h/x.m3u8"), "http://h/x.m3u8");
        assert_eq!(input_location("/tmp/a.mp4"), "/tmp/a.mp4");
        if cfg!(windows) {
            assert_eq!(input_location("file://C:\\v\\a.mp4"), "C:\\v\\a.mp4");
            assert_eq!(input_location("file:///C:/v/a.mp4"), "C:/v/a.mp4");
        } else {
            assert_eq!(input_location("file:///tmp/a.mp4"), "/tmp/a.mp4");
        }
    }

    #[test]
    fn only_network_locations_get_a_read_timeout() {
        assert!(is_network_location("http://h/a.mp4"));
        assert!(is_network_location("https://h/a.m3u8"));
        assert!(is_network_location("rtmp://h/live"));
        assert!(!is_network_location("file:///tmp/a.mp4"));
        assert!(!is_network_location("/tmp/a.mp4"));
        assert!(!is_network_location("C:\\v\\a.mp4"));
    }

    #[test]
    fn a_raised_cancel_flag_stops_an_open_that_would_block() {
        use std::io::Read;
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let (requested_tx, requested_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut socket) = stream else { continue };
                let requested_tx = requested_tx.clone();
                std::thread::spawn(move || {
                    let mut request = [0u8; 1024];
                    let _ = socket.read(&mut request);
                    let _ = requested_tx.send(());
                    std::thread::sleep(Duration::from_secs(60));
                });
            }
        });
        let cancel = Arc::new(AtomicBool::new(false));
        let raise = Arc::clone(&cancel);
        std::thread::spawn(move || {
            if requested_rx.recv_timeout(Duration::from_secs(10)).is_ok() {
                std::thread::sleep(Duration::from_millis(300));
                raise.store(true, Ordering::Release);
            }
        });
        let started = std::time::Instant::now();
        let result = FfmpegDemuxerProvider
            .open_cancellable(&format!("http://127.0.0.1:{port}/a.mp4"), cancel);
        assert!(result.is_err());
        assert!(
            started.elapsed() >= Duration::from_millis(300),
            "open failed after {:?}, before the request reached the stalled server",
            started.elapsed()
        );
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "open took {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn unknown_pixel_format_numbers_are_not_turned_into_an_enum() {
        assert!(checked_pixel_format(i32::MAX).is_none());
        assert!(checked_pixel_format(-12345).is_none());
        assert!(checked_pixel_format(1_000_000).is_none());
    }

    #[test]
    fn known_pixel_formats_keep_their_bit_depth() {
        let yuv420p = ffi::AVPixelFormat::AV_PIX_FMT_YUV420P as i32;
        let yuv420p10 = ffi::AVPixelFormat::AV_PIX_FMT_YUV420P10LE as i32;
        let yuv420p12 = ffi::AVPixelFormat::AV_PIX_FMT_YUV420P12LE as i32;
        assert_eq!(checked_pixel_format(yuv420p).map(bit_depth_of), Some(8));
        assert_eq!(checked_pixel_format(yuv420p10).map(bit_depth_of), Some(10));
        assert_eq!(checked_pixel_format(yuv420p12).map(bit_depth_of), Some(12));
        let yuv420p14 = ffi::AVPixelFormat::AV_PIX_FMT_YUV420P14LE as i32;
        let yuv444p16 = ffi::AVPixelFormat::AV_PIX_FMT_YUV444P16LE as i32;
        let yuv420p9 = ffi::AVPixelFormat::AV_PIX_FMT_YUV420P9LE as i32;
        assert_eq!(checked_pixel_format(yuv420p14).map(bit_depth_of), Some(14));
        assert_eq!(checked_pixel_format(yuv444p16).map(bit_depth_of), Some(16));
        assert_eq!(checked_pixel_format(yuv420p9).map(bit_depth_of), Some(9));
    }

    #[test]
    fn an_escaped_nul_in_a_file_url_is_an_open_error_not_a_panic() {
        let result = FfmpegDemuxerProvider
            .open_cancellable("file:///tmp/a%00b.mp4", Arc::new(AtomicBool::new(false)));
        assert!(matches!(result, Err(MediaError::Open(_))));
    }

    #[test]
    fn file_urls_are_decoded_into_paths() {
        assert_eq!(
            input_location("file:///tmp/my%20clip.mp4"),
            "/tmp/my clip.mp4"
        );
        assert_eq!(input_location("/tmp/my%20clip.mp4"), "/tmp/my%20clip.mp4");
        assert_eq!(
            input_location("https://host/a%20b.mp4"),
            "https://host/a%20b.mp4"
        );
    }

    #[test]
    fn every_unsafe_block_in_this_file_has_a_safety_comment() {
        let source = include_str!("ffmpeg_media.rs");
        let lines: Vec<&str> = source.lines().collect();
        let mut missing = Vec::new();
        for (n, line) in lines.iter().enumerate() {
            let code = line.split("//").next().unwrap_or("");
            let opens = code.contains("unsafe {") || code.contains("unsafe impl");
            if !opens || line.trim_start().starts_with("//") || code.contains("\"unsafe") {
                continue;
            }
            let documented = lines[..n]
                .iter()
                .rev()
                .take_while(|l| l.trim_start().starts_with("//"))
                .any(|l| l.contains("SAFETY:"));
            if !documented {
                missing.push(n + 1);
            }
        }
        assert!(
            missing.is_empty(),
            "unsafe without SAFETY at lines {missing:?}"
        );
    }

    #[test]
    fn only_the_native_av1_decoder_needs_a_hardware_device() {
        assert!(needs_hardware_device("av1"));
        assert!(!needs_hardware_device("libdav1d"));
        assert!(!needs_hardware_device("libaom-av1"));
        assert!(!needs_hardware_device("h264"));
        assert!(!needs_hardware_device("hevc"));
        assert!(!needs_hardware_device("vp9"));
    }

    #[test]
    fn the_software_decoder_choice_agrees_with_what_is_built() {
        let built = ffmpeg::decoder::find(ffmpeg::codec::Id::AV1).map(|c| c.name().to_string());
        let chosen = software_decoder(ffmpeg::codec::Id::AV1);
        match built {
            Some(name) if needs_hardware_device(&name) => assert!(chosen.is_err()),
            Some(_) => assert!(chosen.is_ok()),
            None => assert!(chosen.is_err()),
        }
        assert!(software_decoder(ffmpeg::codec::Id::H264).is_ok());
    }

    #[test]
    fn ass_dialogue_text_is_extracted() {
        let line = "0,0,Default,,0,0,0,,{\\i1}Hello\\Nthere{\\i0}";
        assert_eq!(ass_text(line), "Hello\nthere");
    }

    #[test]
    fn tick_helpers_agree_with_the_backend_trait() {
        let tb = (1, 90_000);
        assert_eq!(
            crate::media_backend::duration_to_ticks(Duration::from_secs(1), tb),
            90_000
        );
    }
}
