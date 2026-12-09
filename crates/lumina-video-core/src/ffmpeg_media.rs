use std::any::Any;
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
use crate::video::{CpuFrame, PixelFormat, Plane};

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

fn bit_depth_of(format: ffmpeg::format::Pixel) -> u8 {
    let name = format.descriptor().map(|d| d.name()).unwrap_or("");
    if name.contains("16") {
        16
    } else if name.contains("12") {
        12
    } else if name.contains("10") {
        10
    } else {
        8
    }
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
    let (width, height, channels, sample_rate, extradata, profile, depth, sar) = unsafe {
        let p = params.as_ptr();
        let extra = if (*p).extradata.is_null() || (*p).extradata_size <= 0 {
            Vec::new()
        } else {
            std::slice::from_raw_parts((*p).extradata, (*p).extradata_size as usize).to_vec()
        };
        let pixel = ffmpeg::format::Pixel::from(std::mem::transmute::<i32, ffi::AVPixelFormat>(
            (*p).format,
        ));
        (
            (*p).width.max(0) as u32,
            (*p).height.max(0) as u32,
            (*p).ch_layout.nb_channels.max(0) as u32,
            (*p).sample_rate.max(0) as u32,
            extra,
            format!(
                "{:?}",
                ffmpeg::codec::Profile::from((params.id(), (*p).profile))
            ),
            if kind == StreamKind::Video {
                Some(bit_depth_of(pixel))
            } else {
                None
            },
            (*p).sample_aspect_ratio,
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

pub fn input_location(url: &str) -> &str {
    match url.strip_prefix("file://") {
        Some(path) if cfg!(windows) => path
            .strip_prefix('/')
            .filter(|p| p.get(1..2) == Some(":"))
            .unwrap_or(path),
        Some(path) => path,
        None => url,
    }
}

impl DemuxerProvider for FfmpegDemuxerProvider {
    fn name(&self) -> &str {
        "ffmpeg"
    }

    fn open(&self, url: &str) -> Result<Box<dyn Demuxer>, MediaError> {
        init()?;
        let location = input_location(url);
        let input = ffmpeg::format::input(&location)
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
        self.input
            .seek(ts, ..ts)
            .or_else(|_| self.input.seek(ts, ..))
            .map_err(|e| MediaError::Seek(format!("{e}")))
    }

    fn set_active_streams(&mut self, streams: &[usize]) -> Result<(), MediaError> {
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

pub struct FfmpegVideoProvider;

impl VideoDecoderProvider for FfmpegVideoProvider {
    fn name(&self) -> &str {
        "ffmpeg-software"
    }

    fn supports(&self, stream: &StreamInfo) -> Result<(), String> {
        let id = stream_codec_id(stream)?;
        ffmpeg::decoder::find(id)
            .map(|_| ())
            .ok_or_else(|| format!("no software decoder built for {}", stream.codec))
    }

    fn supports_raw(&self, codec: RawCodec) -> Result<(), String> {
        ffmpeg::decoder::find(raw_codec_id(codec))
            .map(|_| ())
            .ok_or_else(|| format!("no software decoder built for {codec:?}"))
    }

    fn open_raw(&self, spec: &RawVideoSpec) -> Result<RawVideoDecoder, MediaError> {
        init()?;
        let codec = ffmpeg::decoder::find(raw_codec_id(spec.codec))
            .ok_or_else(|| MediaError::Unsupported(format!("no decoder for {:?}", spec.codec)))?;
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
            packets: Box::new(FfPacketFactory),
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

struct FfPacketFactory;

impl PacketFactory for FfPacketFactory {
    fn packet(&self, data: &[u8], pts_us: u64, keyframe: bool) -> Packet {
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
}

fn stream_codec_id(stream: &StreamInfo) -> Result<ffmpeg::codec::Id, String> {
    let params = parameters_of(stream).map_err(|e| e.to_string())?;
    Ok(params.id())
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
            ffmpeg::format::Pixel::YUV420P | ffmpeg::format::Pixel::YUVJ420P => {
                Ok(copy_planes(frame, PixelFormat::Yuv420p, 3))
            }
            ffmpeg::format::Pixel::NV12 => Ok(copy_planes(frame, PixelFormat::Nv12, 2)),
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
                    frame: self.convert(&frame)?,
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
            output,
            time_base: stream.time_base,
        }))
    }
}

struct FfmpegAudioDecode {
    decoder: ffmpeg::decoder::Audio,
    resampler: Option<ffmpeg::software::resampling::Context>,
    output: AudioOutput,
    time_base: (i32, i32),
}

// SAFETY: the decoder and resampler are owned by this value alone and are only used
// through &mut self, so moving it to another thread cannot alias them.
unsafe impl Send for FfmpegAudioDecode {}

impl FfmpegAudioDecode {
    fn ensure_resampler(&mut self, frame: &ffmpeg::frame::Audio) -> Result<(), MediaError> {
        let stale = self.resampler.as_ref().is_none_or(|r| {
            let i = r.input();
            i.format != frame.format()
                || i.rate != frame.rate()
                || i.channel_layout != frame.channel_layout()
        });
        if stale {
            let layout = if self.output.channels == 1 {
                ffmpeg::ChannelLayout::MONO
            } else {
                ffmpeg::ChannelLayout::STEREO
            };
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
                let Some(resampler) = self.resampler.as_mut() else {
                    return Err(MediaError::Decode("resampler missing".into()));
                };
                let layout = if self.output.channels == 1 {
                    ffmpeg::ChannelLayout::MONO
                } else {
                    ffmpeg::ChannelLayout::STEREO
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
                Ok(Receive::Item(AudioSamples {
                    data,
                    sample_rate: self.output.sample_rate,
                    channels: self.output.channels,
                    pts: ticks_to_duration(ts, self.time_base).unwrap_or(Duration::ZERO),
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
        self.resampler = None;
    }

    fn set_output_rate(&mut self, sample_rate: u32) {
        self.output.sample_rate = sample_rate.max(1);
        self.resampler = None;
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

impl SubtitleDecode for FfmpegSubtitleDecode {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<SubtitleCue>, MediaError> {
        let ff = ff_packet(packet)?;
        let mut sub = ffmpeg::Subtitle::new();
        if !self.decoder.decode(ff, &mut sub).unwrap_or(false) {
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
            let text = crate::media_info::strip_markup(&text);
            if !text.trim().is_empty() {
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
    use super::*;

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
