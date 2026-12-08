use std::time::Duration;

use ffmpeg_next as ffmpeg;
use ffmpeg_next::ffi;

use crate::decode_path::{DecodePathInfo, DecodePathReason};
use crate::media_info::{
    normalize_language, subtitle_flags_from_title, validate_speed, AudioTrack, Chapter,
    EmbeddedCue, MediaInfoHandle, SubtitleKind, SubtitleTrackInfo, Variant,
};
use crate::video::{
    CpuFrame, DecodedFrame, HwAccelType, PixelFormat, Plane, VideoDecoderBackend, VideoError,
    VideoFrame, VideoMetadata,
};

const MAX_SEEK_DISCARD: Duration = Duration::from_secs(30);

pub fn init() -> Result<(), VideoError> {
    ffmpeg::init().map_err(|e| VideoError::DecoderInit(format!("FFmpeg init failed: {e}")))
}

fn ts_to_duration(ts: i64, base: ffmpeg::Rational) -> Option<Duration> {
    if ts < 0 || base.denominator() <= 0 {
        return None;
    }
    let us = ts as i128 * base.numerator() as i128 * 1_000_000 / base.denominator() as i128;
    u64::try_from(us).ok().map(Duration::from_micros)
}

fn duration_to_ts(d: Duration, base: ffmpeg::Rational) -> i64 {
    if base.numerator() <= 0 {
        return 0;
    }
    (d.as_micros() as i128 * base.denominator() as i128 / (base.numerator() as i128 * 1_000_000))
        as i64
}

fn meta_get(meta: &ffmpeg::DictionaryRef<'_>, key: &str) -> Option<String> {
    meta.get(key)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

pub fn read_media_info(input: &ffmpeg::format::context::Input, media: &MediaInfoHandle) {
    let mut audio = Vec::new();
    let mut subs = Vec::new();
    for stream in input.streams() {
        let meta = stream.metadata();
        let language = meta_get(&meta, "language").and_then(|l| normalize_language(&l));
        let title = meta_get(&meta, "title");
        let params = stream.parameters();
        let codec = params.id().name().to_string();
        let disposition = stream.disposition();
        match params.medium() {
            ffmpeg::media::Type::Audio => {
                let (channels, rate) = unsafe {
                    let p = params.as_ptr();
                    ((*p).ch_layout.nb_channels as u32, (*p).sample_rate as u32)
                };
                let index = audio.len() as u32;
                audio.push((
                    stream.index(),
                    AudioTrack {
                        index,
                        id: stream.index().to_string(),
                        language,
                        title,
                        codec: Some(codec),
                        channels: (channels > 0).then_some(channels),
                        sample_rate: (rate > 0).then_some(rate),
                        bitrate: (params.bit_rate() > 0).then_some(params.bit_rate() as u32),
                        default: disposition.contains(ffmpeg::format::stream::Disposition::DEFAULT),
                    },
                ));
            }
            ffmpeg::media::Type::Subtitle => {
                let bitmap = matches!(
                    params.id(),
                    ffmpeg::codec::Id::DVD_SUBTITLE
                        | ffmpeg::codec::Id::HDMV_PGS_SUBTITLE
                        | ffmpeg::codec::Id::DVB_SUBTITLE
                        | ffmpeg::codec::Id::XSUB
                );
                let (title_forced, title_sdh) =
                    subtitle_flags_from_title(title.as_deref().unwrap_or(""));
                let index = subs.len() as u32;
                subs.push((
                    stream.index(),
                    SubtitleTrackInfo {
                        index,
                        id: stream.index().to_string(),
                        language,
                        title,
                        codec: Some(codec),
                        kind: if bitmap {
                            SubtitleKind::Bitmap
                        } else {
                            SubtitleKind::Text
                        },
                        forced: title_forced
                            || disposition.contains(ffmpeg::format::stream::Disposition::FORCED),
                        sdh: title_sdh
                            || disposition
                                .contains(ffmpeg::format::stream::Disposition::HEARING_IMPAIRED),
                        default: disposition.contains(ffmpeg::format::stream::Disposition::DEFAULT),
                    },
                ));
            }
            _ => {}
        }
    }
    let mut chapters = Vec::new();
    for ch in input.chapters() {
        let base = ch.time_base();
        let Some(start) = ts_to_duration(ch.start(), base) else {
            continue;
        };
        chapters.push(Chapter {
            start,
            end: ts_to_duration(ch.end(), base),
            title: meta_get(&ch.metadata(), "title"),
        });
    }
    let default_audio = audio
        .iter()
        .find(|(_, t)| t.default)
        .or_else(|| audio.first())
        .map(|(_, t)| t.index);
    media.update(|m| {
        m.audio_tracks = audio.into_iter().map(|(_, t)| t).collect();
        m.subtitle_tracks = subs.into_iter().map(|(_, t)| t).collect();
        m.chapters = chapters;
        m.selected_audio = default_audio;
        m.selected_subtitle = None;
    });
}

pub fn audio_stream_indices(input: &ffmpeg::format::context::Input) -> Vec<usize> {
    input
        .streams()
        .filter(|s| s.parameters().medium() == ffmpeg::media::Type::Audio)
        .map(|s| s.index())
        .collect()
}

pub fn subtitle_stream_indices(input: &ffmpeg::format::context::Input) -> Vec<usize> {
    input
        .streams()
        .filter(|s| s.parameters().medium() == ffmpeg::media::Type::Subtitle)
        .map(|s| s.index())
        .collect()
}

pub fn program_variants(input: &ffmpeg::format::context::Input) -> Vec<Variant> {
    let mut found = Vec::new();
    unsafe {
        let ctx = input.as_ptr();
        let n = (*ctx).nb_programs as usize;
        for i in 0..n {
            let program = *(*ctx).programs.add(i);
            if program.is_null() {
                continue;
            }
            let mut bitrate = 0u64;
            let mut width = None;
            let mut height = None;
            let mut uri = None;
            let dict = ffmpeg::DictionaryRef::wrap((*program).metadata);
            if let Some(v) = dict.get("variant_bitrate") {
                bitrate = v.parse().unwrap_or(0);
            }
            let ns = (*program).nb_stream_indexes as usize;
            for j in 0..ns {
                let idx = *(*program).stream_index.add(j) as usize;
                if let Some(stream) = input.stream(idx) {
                    let p = stream.parameters();
                    if p.medium() == ffmpeg::media::Type::Video {
                        let raw = p.as_ptr();
                        width = Some((*raw).width as u32);
                        height = Some((*raw).height as u32);
                        if uri.is_none() {
                            uri = Some(format!("stream:{idx}"));
                        }
                    }
                }
            }
            found.push(Variant {
                index: i as u32,
                bitrate,
                width,
                height,
                codecs: None,
                uri,
            });
        }
    }
    crate::media_info::finish_variants(found)
}

struct HwDevice(*mut ffi::AVBufferRef);

impl Drop for HwDevice {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { ffi::av_buffer_unref(&mut self.0) };
        }
    }
}

unsafe impl Send for HwDevice {}

pub struct FfmpegVideoDecoder {
    input: ffmpeg::format::context::Input,
    video_index: usize,
    time_base: ffmpeg::Rational,
    decoder: ffmpeg::decoder::Video,
    scaler: Option<ffmpeg::software::scaling::Context>,
    metadata: VideoMetadata,
    media: MediaInfoHandle,
    audio_streams: Vec<usize>,
    subtitle_streams: Vec<usize>,
    subtitle_decoder: Option<(usize, ffmpeg::decoder::Subtitle)>,
    stream_start: Duration,
    speed: f32,
    eof_sent: bool,
    eof: bool,
    discard_until: Option<Duration>,
    seek_target: Option<Duration>,
    _hw: Option<HwDevice>,
}

unsafe impl Send for FfmpegVideoDecoder {}

impl FfmpegVideoDecoder {
    pub fn open_with(url: &str, threads: usize) -> Result<Self, VideoError> {
        init()?;
        let input = ffmpeg::format::input(&url)
            .map_err(|e| VideoError::OpenFailed(format!("Failed to open {url}: {e}")))?;
        let (video_index, time_base, params, stream_start, rate) = {
            let stream = input
                .streams()
                .best(ffmpeg::media::Type::Video)
                .ok_or_else(|| VideoError::OpenFailed("No video stream found".to_string()))?;
            (
                stream.index(),
                stream.time_base(),
                stream.parameters(),
                ts_to_duration(stream.start_time(), stream.time_base()).unwrap_or(Duration::ZERO),
                stream.avg_frame_rate(),
            )
        };
        let mut context = ffmpeg::codec::context::Context::from_parameters(params)
            .map_err(|e| VideoError::DecoderInit(format!("codec context: {e}")))?;
        let mut threading = ffmpeg::threading::Config::kind(ffmpeg::threading::Type::Frame);
        threading.count = threads;
        context.set_threading(threading);
        let decoder = context
            .decoder()
            .video()
            .map_err(|e| VideoError::DecoderInit(format!("open decoder: {e}")))?;
        let duration = (input.duration() > 0).then(|| {
            Duration::from_micros(
                (input.duration() as f64 * 1_000_000.0 / ffi::AV_TIME_BASE as f64) as u64,
            )
        });
        let fps = rate.numerator() as f32 / rate.denominator().max(1) as f32;
        let metadata = VideoMetadata {
            width: decoder.width(),
            height: decoder.height(),
            duration,
            frame_rate: if fps.is_finite() && fps > 0.0 {
                fps
            } else {
                30.0
            },
            codec: decoder
                .codec()
                .map(|c| c.name().to_string())
                .unwrap_or_else(|| "unknown".to_string()),
            pixel_aspect_ratio: {
                let a = decoder.aspect_ratio();
                if a.numerator() > 0 && a.denominator() > 0 {
                    a.numerator() as f32 / a.denominator() as f32
                } else {
                    1.0
                }
            },
            start_time: None,
        };
        let media = MediaInfoHandle::new();
        read_media_info(&input, &media);
        let variants = program_variants(&input);
        media.update(|m| m.variants = variants);
        let audio_streams = audio_stream_indices(&input);
        let subtitle_streams = subtitle_stream_indices(&input);
        Ok(Self {
            input,
            video_index,
            time_base,
            decoder,
            scaler: None,
            metadata,
            media,
            audio_streams,
            subtitle_streams,
            subtitle_decoder: None,
            stream_start,
            speed: 1.0,
            eof_sent: false,
            eof: false,
            discard_until: None,
            seek_target: None,
            _hw: None,
        })
    }

    pub fn stream_params(&self) -> crate::decode_path::StreamParams {
        let profile = format!("{:?}", self.decoder.profile());
        let bit_depth = self
            .decoder
            .format()
            .descriptor()
            .map(|d| {
                let bits = d.bits_per_pixel();
                let comps = d.nb_components().max(1) as i32;
                let per = bits / comps;
                if per > 10 {
                    10
                } else {
                    8
                }
            })
            .unwrap_or(8);
        crate::decode_path::StreamParams {
            codec: self.metadata.codec.clone(),
            profile: Some(profile),
            bit_depth,
            width: self.metadata.width,
            height: self.metadata.height,
        }
    }

    fn pts_of(&self, frame: &ffmpeg::frame::Video) -> Duration {
        let ts = frame.timestamp().or(frame.pts()).unwrap_or(0);
        ts_to_duration(ts, self.time_base)
            .unwrap_or(Duration::ZERO)
            .saturating_sub(self.stream_start)
    }

    fn convert(&mut self, frame: &ffmpeg::frame::Video) -> Result<CpuFrame, VideoError> {
        let width = frame.width();
        let height = frame.height();
        match frame.format() {
            ffmpeg::format::Pixel::YUV420P | ffmpeg::format::Pixel::YUVJ420P => Ok(copy_planes(
                frame,
                PixelFormat::Yuv420p,
                &[(0, 1), (1, 2), (2, 2)],
            )),
            ffmpeg::format::Pixel::NV12 => {
                Ok(copy_planes(frame, PixelFormat::Nv12, &[(0, 1), (1, 2)]))
            }
            src => {
                let needs_new = self.scaler.as_ref().is_none_or(|s| {
                    let i = s.input();
                    i.format != src || i.width != width || i.height != height
                });
                if needs_new {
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
                        .map_err(|e| VideoError::DecodeFailed(format!("scaler: {e}")))?,
                    );
                }
                let Some(scaler) = self.scaler.as_mut() else {
                    return Err(VideoError::DecodeFailed("scaler missing".into()));
                };
                let mut out = ffmpeg::frame::Video::empty();
                scaler
                    .run(frame, &mut out)
                    .map_err(|e| VideoError::DecodeFailed(format!("scale: {e}")))?;
                Ok(copy_planes(&out, PixelFormat::Rgba, &[(0, 1)]))
            }
        }
    }

    fn handle_subtitle_packet(&mut self, stream: usize, packet: &ffmpeg::Packet) {
        let selected = self.media.snapshot().selected_subtitle;
        let Some(sel) = selected else { return };
        let Some(&wanted) = self.subtitle_streams.get(sel as usize) else {
            return;
        };
        if wanted != stream {
            return;
        }
        if self
            .subtitle_decoder
            .as_ref()
            .is_none_or(|(idx, _)| *idx != stream)
        {
            let Some(s) = self.input.stream(stream) else {
                return;
            };
            let Ok(ctx) = ffmpeg::codec::context::Context::from_parameters(s.parameters()) else {
                return;
            };
            let Ok(dec) = ctx.decoder().subtitle() else {
                return;
            };
            self.subtitle_decoder = Some((stream, dec));
        }
        let Some((_, dec)) = self.subtitle_decoder.as_mut() else {
            return;
        };
        let mut sub = ffmpeg::Subtitle::new();
        if !dec.decode(packet, &mut sub).unwrap_or(false) {
            return;
        }
        let base = self
            .input
            .stream(stream)
            .map(|s| s.time_base())
            .unwrap_or(ffmpeg::Rational(1, 1_000_000));
        let pts = packet
            .pts()
            .and_then(|p| ts_to_duration(p, base))
            .unwrap_or(Duration::ZERO)
            .saturating_sub(self.stream_start);
        let start = pts + Duration::from_millis(sub.start() as u64);
        let end = if sub.end() > sub.start() {
            pts + Duration::from_millis(sub.end() as u64)
        } else if packet.duration() > 0 {
            start + ts_to_duration(packet.duration(), base).unwrap_or(Duration::from_secs(3))
        } else {
            start + Duration::from_secs(3)
        };
        let id = stream.to_string();
        for rect in sub.rects() {
            let text = match rect {
                ffmpeg::codec::subtitle::Rect::Text(t) => t.get().to_string(),
                ffmpeg::codec::subtitle::Rect::Ass(a) => ass_text(a.get()),
                _ => continue,
            };
            let text = crate::media_info::strip_markup(&text);
            if text.trim().is_empty() {
                continue;
            }
            self.media.push_cue(EmbeddedCue {
                start,
                end,
                text,
                stream: Some(id.clone()),
            });
        }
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

fn copy_planes(
    frame: &ffmpeg::frame::Video,
    format: PixelFormat,
    layout: &[(usize, usize)],
) -> CpuFrame {
    let planes = layout
        .iter()
        .map(|&(i, _)| {
            let stride = frame.stride(i);
            let rows = frame.plane_height(i) as usize;
            let width_bytes = match format {
                PixelFormat::Rgba | PixelFormat::Bgra => frame.width() as usize * 4,
                PixelFormat::Rgb24 => frame.width() as usize * 3,
                _ => {
                    frame.plane_width(i) as usize
                        * if i == 1 && format == PixelFormat::Nv12 {
                            2
                        } else {
                            1
                        }
                }
            };
            let data = frame.data(i);
            let mut out = Vec::with_capacity(width_bytes * rows);
            for y in 0..rows {
                let start = y * stride;
                if let Some(row) = data.get(start..start + width_bytes) {
                    out.extend_from_slice(row);
                }
            }
            Plane {
                data: out,
                stride: width_bytes,
            }
        })
        .collect();
    CpuFrame::new(format, frame.width(), frame.height(), planes)
}

impl VideoDecoderBackend for FfmpegVideoDecoder {
    fn open(url: &str) -> Result<Self, VideoError>
    where
        Self: Sized,
    {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().min(8))
            .unwrap_or(2);
        Self::open_with(url, threads)
    }

    fn decode_next(&mut self) -> Result<Option<VideoFrame>, VideoError> {
        if self.eof {
            return Ok(None);
        }
        let mut frame = ffmpeg::frame::Video::empty();
        loop {
            match self.decoder.receive_frame(&mut frame) {
                Ok(()) => {
                    let pts = self.pts_of(&frame);
                    if let Some(target) = self.discard_until {
                        if pts < target {
                            continue;
                        }
                        self.discard_until = None;
                        self.seek_target = None;
                    }
                    let cpu = self.convert(&frame)?;
                    return Ok(Some(VideoFrame::new(pts, DecodedFrame::Cpu(cpu))));
                }
                Err(ffmpeg::Error::Eof) => {
                    self.eof = true;
                    return Ok(None);
                }
                Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::error::EAGAIN => {
                    if self.eof_sent {
                        self.eof = true;
                        return Ok(None);
                    }
                    let mut packet = ffmpeg::Packet::empty();
                    match packet.read(&mut self.input) {
                        Ok(()) => {
                            let stream = packet.stream();
                            if stream == self.video_index {
                                if let Err(e) = self.decoder.send_packet(&packet) {
                                    tracing::debug!("video packet rejected: {e}");
                                }
                            } else if self.subtitle_streams.contains(&stream) {
                                self.handle_subtitle_packet(stream, &packet);
                            }
                        }
                        Err(ffmpeg::Error::Eof) => {
                            self.decoder.send_eof().ok();
                            self.eof_sent = true;
                        }
                        Err(e) => return Err(VideoError::DecodeFailed(format!("read: {e}"))),
                    }
                }
                Err(e) => return Err(VideoError::DecodeFailed(format!("decode: {e}"))),
            }
        }
    }

    fn seek(&mut self, position: Duration) -> Result<(), VideoError> {
        let target = position.saturating_add(self.stream_start);
        let ts = duration_to_ts(target, self.time_base);
        self.input
            .seek(ts, ..ts)
            .or_else(|_| self.input.seek(ts, ..))
            .map_err(|e| VideoError::SeekFailed(format!("seek: {e}")))?;
        self.decoder.flush();
        self.eof = false;
        self.eof_sent = false;
        self.discard_until = Some(position);
        self.seek_target = Some(position);
        self.media.clear_cues();
        let _ = MAX_SEEK_DISCARD;
        Ok(())
    }

    fn metadata(&self) -> &VideoMetadata {
        &self.metadata
    }

    fn is_eof(&self) -> bool {
        self.eof
    }

    fn hw_accel_type(&self) -> HwAccelType {
        HwAccelType::None
    }

    fn media_info(&self) -> Option<MediaInfoHandle> {
        Some(self.media.clone())
    }

    fn decode_path(&self) -> DecodePathInfo {
        DecodePathInfo::software(DecodePathReason::Requested)
    }

    fn select_audio_track(&mut self, index: u32) -> Result<(), VideoError> {
        if self.audio_streams.get(index as usize).is_none() {
            return Err(VideoError::Generic(format!("no audio track {index}")));
        }
        self.media.update(|m| m.selected_audio = Some(index));
        Ok(())
    }

    fn select_subtitle_track(&mut self, index: Option<u32>) -> Result<(), VideoError> {
        if let Some(i) = index {
            let info = self
                .media
                .snapshot()
                .subtitle_tracks
                .into_iter()
                .find(|t| t.index == i)
                .ok_or_else(|| VideoError::Generic(format!("no subtitle track {i}")))?;
            if info.kind == SubtitleKind::Bitmap {
                return Err(VideoError::UnsupportedFormat(
                    "bitmap subtitles cannot be drawn as text".into(),
                ));
            }
        }
        self.subtitle_decoder = None;
        self.media.clear_cues();
        self.media.update(|m| m.selected_subtitle = index);
        Ok(())
    }

    fn select_variant(&mut self, index: Option<u32>) -> Result<(), VideoError> {
        let variants = self.media.snapshot().variants;
        if let Some(i) = index {
            if !variants.iter().any(|v| v.index == i) {
                return Err(VideoError::Generic(format!("no variant {i}")));
            }
        }
        self.media.update(|m| m.selected_variant = index);
        Ok(())
    }

    fn set_speed(&mut self, speed: f32) -> Result<(), VideoError> {
        validate_speed(speed).map_err(VideoError::Generic)?;
        self.speed = speed;
        self.media.update(|m| m.speed = speed);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamp_conversion_round_trips() {
        let base = ffmpeg::Rational(1, 90_000);
        let d = Duration::from_millis(1500);
        let ts = duration_to_ts(d, base);
        assert_eq!(ts, 135_000);
        assert_eq!(ts_to_duration(ts, base), Some(d));
    }

    #[test]
    fn negative_timestamps_have_no_duration() {
        assert_eq!(ts_to_duration(-1, ffmpeg::Rational(1, 1000)), None);
    }

    #[test]
    fn ass_dialogue_text_is_extracted() {
        let line = "0,0,Default,,0,0,0,,{\\i1}Hello\\Nthere{\\i0}";
        assert_eq!(ass_text(line), "Hello\nthere");
    }
}
