use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::abr::{AbrController, AbrDecision};
use crate::audio::AudioSamples;
use crate::audio_policy::{self, AudioCodec, Playability, SinkCaps, TrackDesc};
use crate::decode_path::{DecodePathInfo, DecodePathReason, StreamParams};
use crate::media_backend::{
    AudioDecode, AudioDecoderProvider, AudioOutput, ContainerInfo, DecoderOptions, Demuxer,
    MediaError, MediaProviders, Packet, RawVideoDecoder, RawVideoSpec, Receive, StreamInfo,
    StreamKind, SubtitleDecode, VideoDecode,
};
use crate::media_info::{
    normalize_language, strip_markup, subtitle_flags_from_title, validate_speed, AudioTrack,
    Chapter, EmbeddedCue, MediaInfoHandle, SubtitleKind, SubtitleTrackInfo, Variant,
};
use crate::video::{
    DecodedFrame, HwAccelType, VideoDecoderBackend, VideoError, VideoFrame, VideoMetadata,
};

pub fn open_raw_decoder(
    providers: &MediaProviders,
    spec: &RawVideoSpec,
    hardware_disabled: bool,
) -> Result<(RawVideoDecoder, DecodePathInfo), MediaError> {
    let mut reason = if hardware_disabled {
        DecodePathReason::HardwareDisabledByHost
    } else if providers.hardware_video.is_empty() {
        DecodePathReason::CapabilityQuery("no hardware decoder on this platform".into())
    } else {
        DecodePathReason::CapabilityQuery("no hardware decoder supports this stream".into())
    };
    if !hardware_disabled {
        for hw in &providers.hardware_video {
            match hw.supports_raw(spec.codec) {
                Ok(()) => match hw.open_raw(spec) {
                    Ok(raw) => return Ok((raw, DecodePathInfo::hardware(hw.name()))),
                    Err(e) => {
                        tracing::warn!("{} failed to open: {e}", hw.name());
                        reason = DecodePathReason::HardwareOpenFailed(e.to_string());
                    }
                },
                Err(why) => reason = DecodePathReason::CapabilityQuery(why),
            }
        }
    }
    providers
        .software_video
        .supports_raw(spec.codec)
        .map_err(MediaError::Unsupported)?;
    let raw = providers.software_video.open_raw(spec)?;
    Ok((raw, DecodePathInfo::software(reason)))
}

fn video_error(e: MediaError) -> VideoError {
    match e {
        MediaError::Open(s) => VideoError::OpenFailed(s),
        MediaError::Unsupported(s) => VideoError::UnsupportedFormat(s),
        MediaError::Decode(s) => VideoError::DecodeFailed(s),
        MediaError::Seek(s) => VideoError::SeekFailed(s),
    }
}

pub fn stream_params(stream: &StreamInfo) -> StreamParams {
    StreamParams {
        codec: stream.codec.clone(),
        profile: stream.profile.clone(),
        bit_depth: stream.bit_depth.unwrap_or(8),
        width: stream.width,
        height: stream.height,
    }
}

const SINK_CHANNELS: u32 = 2;

fn sink_caps() -> SinkCaps {
    SinkCaps::pcm(SINK_CHANNELS)
}

fn audio_candidates(info: &ContainerInfo) -> Vec<&StreamInfo> {
    let extra: Vec<usize> = info
        .programs
        .iter()
        .skip(1)
        .flat_map(|p| p.streams.iter().copied())
        .collect();
    info.streams_of(StreamKind::Audio)
        .filter(|s| !extra.contains(&s.index))
        .collect()
}

fn track_descs(candidates: &[&StreamInfo]) -> Vec<TrackDesc> {
    candidates
        .iter()
        .enumerate()
        .map(|(i, s)| TrackDesc {
            index: i as u32,
            codec: AudioCodec::classify(&s.codec),
            channels: if s.channels > 0 { s.channels } else { 2 },
            language: s.language.as_deref().and_then(normalize_language),
            default: s.default,
        })
        .collect()
}

fn decoder_query<'a>(
    candidates: &'a [&'a StreamInfo],
    provider: &'a dyn AudioDecoderProvider,
) -> impl Fn(AudioCodec) -> bool + 'a {
    move |codec| {
        candidates
            .iter()
            .any(|s| AudioCodec::classify(&s.codec) == codec && provider.supports(s).is_ok())
    }
}

pub fn preferred_audio_stream(
    info: &ContainerInfo,
    provider: &dyn AudioDecoderProvider,
) -> Option<usize> {
    let candidates = audio_candidates(info);
    let descs = track_descs(&candidates);
    let has_decoder = decoder_query(&candidates, provider);
    let pick = audio_policy::choose_track(&descs, &sink_caps(), None, &has_decoder);
    pick.and_then(|i| candidates.get(i as usize))
        .map(|s| s.index)
        .or_else(|| info.best(StreamKind::Audio).map(|s| s.index))
}

pub fn tracks_from_info(
    info: &ContainerInfo,
    media: &MediaInfoHandle,
    audio_provider: &dyn AudioDecoderProvider,
) {
    let candidates = audio_candidates(info);
    let descs = track_descs(&candidates);
    let sink = sink_caps();
    let has_decoder = decoder_query(&candidates, audio_provider);
    let audio: Vec<AudioTrack> = candidates
        .iter()
        .zip(&descs)
        .map(|(s, d)| AudioTrack {
            index: d.index,
            id: s.index.to_string(),
            language: s.language.as_deref().and_then(normalize_language),
            title: s.title.clone(),
            codec: Some(s.codec.clone()),
            channels: (s.channels > 0).then_some(s.channels),
            sample_rate: (s.sample_rate > 0).then_some(s.sample_rate),
            bitrate: (s.bit_rate > 0).then_some(s.bit_rate as u32),
            default: s.default,
            unavailable: match audio_policy::playability(d, &sink, &has_decoder) {
                Playability::Unavailable(why) => Some(why),
                Playability::Playable { .. } => None,
            },
        })
        .collect();
    let subs: Vec<SubtitleTrackInfo> = info
        .streams_of(StreamKind::Subtitle)
        .enumerate()
        .map(|(i, s)| {
            let (forced, sdh) = subtitle_flags_from_title(s.title.as_deref().unwrap_or(""));
            SubtitleTrackInfo {
                index: i as u32,
                id: s.index.to_string(),
                language: s.language.as_deref().and_then(normalize_language),
                title: s.title.clone(),
                codec: Some(s.codec.clone()),
                kind: if s.bitmap_subtitle {
                    SubtitleKind::Bitmap
                } else {
                    SubtitleKind::Text
                },
                forced: forced || s.forced,
                sdh: sdh || s.hearing_impaired,
                default: s.default,
            }
        })
        .collect();
    let chapters: Vec<Chapter> = info
        .chapters
        .iter()
        .map(|c| Chapter {
            start: c.start,
            end: c.end,
            title: c.title.clone(),
        })
        .collect();
    let selected = audio_policy::choose_track(&descs, &sink, None, &has_decoder)
        .or_else(|| audio.iter().find(|t| t.default).map(|t| t.index))
        .or_else(|| audio.first().map(|t| t.index));
    media.update(|m| {
        m.audio_tracks = audio;
        m.subtitle_tracks = subs;
        m.chapters = chapters;
        m.selected_audio = selected;
        m.selected_subtitle = None;
    });
}

#[derive(Debug, Clone, PartialEq)]
pub struct VariantMap {
    pub variants: Vec<Variant>,
    pub program_of: Vec<usize>,
}

pub fn variant_map(info: &ContainerInfo) -> VariantMap {
    let found: Vec<Variant> = info
        .programs
        .iter()
        .filter(|p| p.bit_rate > 0)
        .map(|p| Variant {
            index: 0,
            bitrate: p.bit_rate,
            width: p.width,
            height: p.height,
            codecs: None,
            uri: Some(p.index.to_string()),
        })
        .collect();
    let variants = crate::media_info::finish_variants(found);
    let program_of = variants
        .iter()
        .map(|v| {
            v.uri
                .as_deref()
                .and_then(|u| u.parse().ok())
                .unwrap_or_default()
        })
        .collect();
    let variants = variants
        .into_iter()
        .map(|mut v| {
            v.uri = None;
            v
        })
        .collect();
    VariantMap {
        variants,
        program_of,
    }
}

fn program_video_stream(info: &ContainerInfo, program: usize) -> Option<usize> {
    info.programs
        .get(program)?
        .streams
        .iter()
        .copied()
        .find(|&i| {
            info.streams
                .get(i)
                .is_some_and(|s| s.kind == StreamKind::Video)
        })
}

struct Adaptive {
    map: VariantMap,
    abr: AbrController,
    pinned: Option<usize>,
    active: usize,
}

pub struct MediaVideoDecoder {
    providers: Arc<MediaProviders>,
    demuxer: Box<dyn Demuxer>,
    info: ContainerInfo,
    video: StreamInfo,
    decoder: Box<dyn VideoDecode>,
    metadata: VideoMetadata,
    media: MediaInfoHandle,
    subtitle: Option<(usize, Box<dyn SubtitleDecode>)>,
    subtitle_streams: Vec<usize>,
    origin: Duration,
    discard_until: Option<Duration>,
    last_pts: Option<Duration>,
    eof_sent: bool,
    eof: bool,
    hardware_disabled: bool,
    path: DecodePathInfo,
    adaptive: Option<Adaptive>,
    pending: Option<VideoFrame>,
    anchor: Option<(Instant, Duration)>,
    speed: f32,
    paced: bool,
}

const PACING_LEAD: Duration = Duration::from_millis(300);
const PACING_SLICE: Duration = Duration::from_millis(10);

fn pacing_wait(
    anchor: Option<(Instant, Duration)>,
    pts: Duration,
    speed: f32,
    now: Instant,
) -> Option<Duration> {
    let (wall, base) = anchor?;
    let media_ahead = pts.saturating_sub(base);
    let due = wall + media_ahead.div_f32(speed.max(0.01));
    let release_at = due.checked_sub(PACING_LEAD).unwrap_or(wall);
    release_at
        .checked_duration_since(now)
        .filter(|d| !d.is_zero())
}

impl MediaVideoDecoder {
    pub fn open(url: &str, providers: Arc<MediaProviders>) -> Result<Self, VideoError> {
        Self::open_with(url, providers, false)
    }

    pub fn open_with(
        url: &str,
        providers: Arc<MediaProviders>,
        hardware_disabled: bool,
    ) -> Result<Self, VideoError> {
        let mut demuxer = providers.demuxer.open(url).map_err(video_error)?;
        let info = demuxer.info().clone();
        let map = variant_map(&info);
        let adaptive = AbrController::new(&map.variants).map(|abr| {
            let active = abr.current();
            Adaptive {
                map,
                abr,
                pinned: None,
                active,
            }
        });
        let video = match &adaptive {
            Some(a) => a
                .map
                .program_of
                .get(a.active)
                .and_then(|&p| program_video_stream(&info, p))
                .and_then(|i| info.streams.get(i))
                .cloned(),
            None => info.best(StreamKind::Video).cloned(),
        }
        .ok_or_else(|| VideoError::OpenFailed("No video stream found".to_string()))?;
        let (decoder, path) = Self::pick_decoder(&providers, &video, hardware_disabled)?;
        let media = MediaInfoHandle::new();
        tracks_from_info(&info, &media, providers.audio.as_ref());
        let variants = adaptive
            .as_ref()
            .map(|a| a.map.variants.clone())
            .unwrap_or_default();
        let active = adaptive.as_ref().map(|a| a.active as u32);
        media.update(|m| {
            m.variants = variants;
            m.active_variant = active;
        });
        let metadata = VideoMetadata {
            width: video.width,
            height: video.height,
            duration: info.duration,
            frame_rate: video.frame_rate.unwrap_or(30.0),
            codec: video.codec.clone(),
            pixel_aspect_ratio: video.pixel_aspect_ratio.unwrap_or(1.0),
            start_time: None,
        };
        let subtitle_streams = info
            .streams_of(StreamKind::Subtitle)
            .map(|s| s.index)
            .collect();
        let origin = info.origin();
        demuxer
            .set_active_streams(&[video.index])
            .map_err(video_error)?;
        Ok(Self {
            providers,
            demuxer,
            info,
            video,
            decoder,
            metadata,
            media,
            subtitle: None,
            subtitle_streams,
            origin,
            discard_until: None,
            last_pts: None,
            eof_sent: false,
            eof: false,
            hardware_disabled,
            path,
            adaptive,
            pending: None,
            anchor: None,
            speed: 1.0,
            paced: false,
        })
    }

    fn pick_decoder(
        providers: &MediaProviders,
        video: &StreamInfo,
        hardware_disabled: bool,
    ) -> Result<(Box<dyn VideoDecode>, DecodePathInfo), VideoError> {
        let options = DecoderOptions {
            threads: std::thread::available_parallelism()
                .map(|n| n.get().min(8))
                .unwrap_or(2),
        };
        let mut reason = if hardware_disabled {
            DecodePathReason::HardwareDisabledByHost
        } else if providers.hardware_video.is_empty() {
            DecodePathReason::CapabilityQuery("no hardware decoder on this platform".into())
        } else {
            DecodePathReason::CapabilityQuery("no hardware decoder supports this stream".into())
        };
        if !hardware_disabled {
            for hw in &providers.hardware_video {
                match hw.supports(video) {
                    Ok(()) => match hw.open(video, options) {
                        Ok(decoder) => {
                            let label =
                                hw.hardware_label(video).unwrap_or_else(|| hw.name().into());
                            return Ok((decoder, DecodePathInfo::hardware(label)));
                        }
                        Err(e) => {
                            tracing::warn!("{} failed to open: {e}", hw.name());
                            reason = DecodePathReason::HardwareOpenFailed(e.to_string());
                        }
                    },
                    Err(why) => reason = DecodePathReason::CapabilityQuery(why),
                }
            }
        }
        tracing::info!("software decode path: {reason:?}");
        let decoder = providers
            .software_video
            .open(video, options)
            .map_err(video_error)?;
        Ok((decoder, DecodePathInfo::software(reason)))
    }

    fn selected_subtitle_stream(&self) -> Option<usize> {
        let sel = self.media.snapshot().selected_subtitle?;
        self.subtitle_streams.get(sel as usize).copied()
    }

    fn apply_active_streams(&mut self) -> Result<(), VideoError> {
        let mut active = vec![self.video.index];
        if let Some(s) = self.selected_subtitle_stream() {
            active.push(s);
        }
        self.demuxer
            .set_active_streams(&active)
            .map_err(video_error)
    }

    pub fn stream_params(&self) -> StreamParams {
        stream_params(&self.video)
    }

    pub fn container(&self) -> &ContainerInfo {
        &self.info
    }

    pub fn active_variant(&self) -> Option<u32> {
        self.adaptive.as_ref().map(|a| a.active as u32)
    }

    fn switch_variant(&mut self, variant: usize) -> Result<(), VideoError> {
        let Some(adaptive) = self.adaptive.as_ref() else {
            return Ok(());
        };
        if variant == adaptive.active {
            return Ok(());
        }
        let stream = adaptive
            .map
            .program_of
            .get(variant)
            .and_then(|&p| program_video_stream(&self.info, p))
            .and_then(|i| self.info.streams.get(i))
            .cloned()
            .ok_or_else(|| VideoError::Generic(format!("no variant {variant}")))?;
        let (decoder, path) = Self::pick_decoder(&self.providers, &stream, self.hardware_disabled)?;
        tracing::info!(
            "variant switch {:?} -> {variant} ({}x{})",
            self.adaptive.as_ref().map(|a| a.active),
            stream.width,
            stream.height
        );
        self.video = stream;
        self.decoder = decoder;
        self.path = path;
        self.metadata.width = self.video.width;
        self.metadata.height = self.video.height;
        self.eof_sent = false;
        self.discard_until = self.last_pts;
        self.apply_active_streams()?;
        if let Some(resume) = self.last_pts {
            self.demuxer
                .seek(resume.saturating_add(self.origin))
                .map_err(video_error)?;
        }
        if let Some(a) = self.adaptive.as_mut() {
            a.active = variant;
        }
        self.media
            .update(|m| m.active_variant = Some(variant as u32));
        Ok(())
    }

    fn subtitle_packet(&mut self, packet: &Packet) {
        let Some(wanted) = self.selected_subtitle_stream() else {
            return;
        };
        if wanted != packet.stream {
            return;
        }
        if self.subtitle.as_ref().is_none_or(|(i, _)| *i != wanted) {
            let Some(stream) = self.info.streams.get(wanted) else {
                return;
            };
            match self.providers.subtitle.open(stream) {
                Ok(dec) => self.subtitle = Some((wanted, dec)),
                Err(e) => {
                    tracing::warn!("subtitle decoder: {e}");
                    return;
                }
            }
        }
        let Some((_, dec)) = self.subtitle.as_mut() else {
            return;
        };
        let id = wanted.to_string();
        if let Ok(cues) = dec.decode(packet) {
            for cue in cues {
                self.media.push_cue(EmbeddedCue {
                    start: cue.start.saturating_sub(self.origin),
                    end: cue.end.saturating_sub(self.origin),
                    text: strip_markup(&cue.text),
                    stream: Some(id.clone()),
                });
            }
        }
    }

    fn read_packet(&mut self) -> Result<Option<Packet>, VideoError> {
        let started = Instant::now();
        let packet = self.demuxer.read().map_err(video_error)?;
        let decision = match (&packet, self.adaptive.as_mut()) {
            (Some(p), Some(a)) if a.pinned.is_none() => {
                a.abr.record_read(p.bytes().len(), started.elapsed())
            }
            _ => AbrDecision::Stay,
        };
        if let AbrDecision::Switch(target) = decision {
            self.switch_variant(target)?;
        }
        Ok(packet)
    }
}

impl MediaVideoDecoder {
    pub fn paced(mut self) -> Self {
        self.paced = true;
        self
    }

    fn release(&mut self, frame: VideoFrame) -> Option<VideoFrame> {
        if !self.paced {
            return Some(frame);
        }
        let now = Instant::now();
        if self.anchor.is_none() {
            self.anchor = Some((now, frame.pts));
        }
        match pacing_wait(self.anchor, frame.pts, self.speed, now) {
            Some(wait) => {
                std::thread::sleep(wait.min(PACING_SLICE));
                self.pending = Some(frame);
                None
            }
            None => Some(frame),
        }
    }

    fn seek_raw(&mut self, position: Duration) -> Result<(), VideoError> {
        self.demuxer
            .seek(position.saturating_add(self.origin))
            .map_err(video_error)?;
        self.decoder.flush();
        self.eof = false;
        self.eof_sent = false;
        self.discard_until = Some(position);
        self.last_pts = None;
        self.media.clear_cues();
        Ok(())
    }

    fn decode_raw(&mut self) -> Result<Option<VideoFrame>, VideoError> {
        if self.eof {
            return Ok(None);
        }
        loop {
            match self.decoder.receive().map_err(video_error)? {
                Receive::Item(frame) => {
                    let pts = frame.pts.saturating_sub(self.origin);
                    if let Some(target) = self.discard_until {
                        if pts < target || (pts <= target && self.last_pts.is_some()) {
                            continue;
                        }
                        self.discard_until = None;
                    }
                    self.last_pts = Some(pts);
                    return Ok(Some(VideoFrame::new(pts, DecodedFrame::Cpu(frame.frame))));
                }
                Receive::Finished => {
                    self.eof = true;
                    return Ok(None);
                }
                Receive::NeedInput => {
                    if self.eof_sent {
                        self.eof = true;
                        return Ok(None);
                    }
                    match self.read_packet()? {
                        Some(p) if p.stream == self.video.index => {
                            if let Err(e) = self.decoder.send(&p) {
                                tracing::debug!("video packet rejected: {e}");
                            }
                        }
                        Some(p) => self.subtitle_packet(&p),
                        None => {
                            self.decoder.drain();
                            self.eof_sent = true;
                        }
                    }
                }
            }
        }
    }
}

impl VideoDecoderBackend for MediaVideoDecoder {
    fn open(url: &str) -> Result<Self, VideoError>
    where
        Self: Sized,
    {
        let providers = crate::media_backend::default_providers()
            .ok_or_else(|| VideoError::DecoderInit("no media backend built".into()))?;
        Self::open(url, Arc::new(providers))
    }

    fn decode_next(&mut self) -> Result<Option<VideoFrame>, VideoError> {
        if let Some(frame) = self.pending.take() {
            return Ok(self.release(frame));
        }
        match self.decode_raw()? {
            Some(frame) => Ok(self.release(frame)),
            None => Ok(None),
        }
    }

    fn pause(&mut self) -> Result<(), VideoError> {
        self.anchor = None;
        Ok(())
    }

    fn resume(&mut self) -> Result<(), VideoError> {
        self.anchor = None;
        Ok(())
    }

    fn seek(&mut self, position: Duration) -> Result<(), VideoError> {
        self.pending = None;
        self.anchor = None;
        self.seek_raw(position)
    }

    fn metadata(&self) -> &VideoMetadata {
        &self.metadata
    }

    fn is_eof(&self) -> bool {
        self.eof && self.pending.is_none()
    }

    fn hw_accel_type(&self) -> HwAccelType {
        if self.path.is_software() {
            HwAccelType::None
        } else {
            HwAccelType::platform_default()
        }
    }

    fn media_info(&self) -> Option<MediaInfoHandle> {
        Some(self.media.clone())
    }

    fn decode_path(&self) -> DecodePathInfo {
        self.path.clone()
    }

    fn select_audio_track(&mut self, index: u32) -> Result<(), VideoError> {
        if !self
            .media
            .snapshot()
            .audio_tracks
            .iter()
            .any(|t| t.index == index)
        {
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
        self.subtitle = None;
        self.media.clear_cues();
        self.media.update(|m| m.selected_subtitle = index);
        self.apply_active_streams()?;
        match self.last_pts {
            Some(position) if index.is_some() && !self.path.is_software() => {
                self.seek_raw(position)
            }
            _ => Ok(()),
        }
    }

    fn select_variant(&mut self, index: Option<u32>) -> Result<(), VideoError> {
        let Some(adaptive) = self.adaptive.as_mut() else {
            return Err(VideoError::UnsupportedFormat(
                "stream is not adaptive".to_string(),
            ));
        };
        match index {
            None => adaptive.pinned = None,
            Some(i) => {
                if adaptive.map.variants.get(i as usize).is_none() {
                    return Err(VideoError::Generic(format!("no variant {i}")));
                }
                adaptive.pinned = Some(i as usize);
                adaptive.abr.pin(i as usize);
            }
        }
        self.media.update(|m| m.selected_variant = index);
        if let Some(i) = index {
            self.switch_variant(i as usize)?;
        }
        Ok(())
    }

    fn set_speed(&mut self, speed: f32) -> Result<(), VideoError> {
        validate_speed(speed).map_err(VideoError::Generic)?;
        self.speed = speed;
        self.anchor = self.last_pts.map(|p| (Instant::now(), p));
        self.media.update(|m| m.speed = speed);
        Ok(())
    }
}

pub struct MediaAudioDecoder {
    providers: Arc<MediaProviders>,
    demuxer: Box<dyn Demuxer>,
    decoder: Box<dyn AudioDecode>,
    stream: StreamInfo,
    audio_streams: Vec<usize>,
    output: AudioOutput,
    origin: Duration,
    relative: bool,
    eof_sent: bool,
    eof: bool,
    seeking: bool,
    empty_after_seek: u32,
}

const MAX_EMPTY_AFTER_SEEK: u32 = 100;

impl MediaAudioDecoder {
    pub fn open(
        url: &str,
        providers: Arc<MediaProviders>,
        output: AudioOutput,
        relative: bool,
    ) -> Result<Self, MediaError> {
        let mut demuxer = providers.demuxer.open(url)?;
        let info = demuxer.info().clone();
        let tracks: Vec<usize> = audio_candidates(&info).iter().map(|s| s.index).collect();
        let chosen = preferred_audio_stream(&info, providers.audio.as_ref())
            .and_then(|i| info.streams.get(i))
            .cloned();
        let stream = chosen.ok_or_else(|| MediaError::Open("No audio stream found".into()))?;
        providers
            .audio
            .supports(&stream)
            .map_err(MediaError::Unsupported)?;
        let decoder = providers.audio.open(&stream, output)?;
        demuxer.set_active_streams(&[stream.index])?;
        Ok(Self {
            providers,
            demuxer,
            decoder,
            stream,
            audio_streams: tracks,
            output,
            origin: info.origin(),
            relative,
            eof_sent: false,
            eof: false,
            seeking: false,
            empty_after_seek: 0,
        })
    }

    pub fn stream(&self) -> &StreamInfo {
        &self.stream
    }

    pub fn output(&self) -> AudioOutput {
        self.output
    }

    pub fn duration(&self) -> Option<Duration> {
        self.demuxer.info().duration
    }

    pub fn set_output_rate(&mut self, sample_rate: u32) {
        self.output.sample_rate = sample_rate.max(1);
        self.decoder.set_output_rate(sample_rate);
    }

    pub fn select_track(&mut self, track: u32) -> Result<(), MediaError> {
        let index = *self
            .audio_streams
            .get(track as usize)
            .ok_or_else(|| MediaError::Unsupported(format!("no audio track {track}")))?;
        let stream = self
            .demuxer
            .info()
            .streams
            .get(index)
            .cloned()
            .ok_or_else(|| MediaError::Unsupported(format!("no stream {index}")))?;
        self.providers
            .audio
            .supports(&stream)
            .map_err(MediaError::Unsupported)?;
        let decoder = self.providers.audio.open(&stream, self.output)?;
        self.demuxer.set_active_streams(&[index])?;
        self.decoder = decoder;
        self.stream = stream;
        self.eof = false;
        self.eof_sent = false;
        Ok(())
    }

    pub fn decode_next(&mut self) -> Result<Option<AudioSamples>, MediaError> {
        if self.eof {
            return Ok(None);
        }
        loop {
            match self.decoder.receive()? {
                Receive::Item(mut samples) => {
                    self.seeking = false;
                    self.empty_after_seek = 0;
                    if self.relative {
                        samples.pts = samples.pts.saturating_sub(self.origin);
                    }
                    return Ok(Some(samples));
                }
                Receive::Finished => {
                    self.eof = true;
                    return Ok(None);
                }
                Receive::NeedInput => {
                    if self.eof_sent {
                        self.eof = true;
                        return Ok(None);
                    }
                    match self.demuxer.read()? {
                        Some(p) if p.stream == self.stream.index => {
                            if let Err(e) = self.decoder.send(&p) {
                                tracing::debug!("audio packet rejected: {e}");
                            }
                        }
                        Some(_) => {}
                        None => {
                            if self.seeking {
                                self.empty_after_seek += 1;
                                if self.empty_after_seek >= MAX_EMPTY_AFTER_SEEK {
                                    self.seeking = false;
                                    self.eof = true;
                                }
                                return Ok(None);
                            }
                            self.decoder.drain();
                            self.eof_sent = true;
                        }
                    }
                }
            }
        }
    }

    pub fn seek(&mut self, position: Duration) -> Result<(), MediaError> {
        let target = if self.relative {
            position.saturating_add(self.origin)
        } else {
            position
        };
        self.demuxer.seek(target)?;
        self.decoder.flush();
        self.eof = false;
        self.eof_sent = false;
        self.seeking = true;
        self.empty_after_seek = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_backend::ProgramInfo;

    fn video(index: usize, h: u32) -> StreamInfo {
        StreamInfo {
            index,
            kind: StreamKind::Video,
            codec: "h264".into(),
            extradata: Vec::new(),
            native: Default::default(),
            profile: None,
            bit_depth: Some(8),
            language: None,
            title: None,
            default: false,
            forced: false,
            hearing_impaired: false,
            bitmap_subtitle: false,
            width: h * 16 / 9,
            height: h,
            frame_rate: None,
            pixel_aspect_ratio: None,
            channels: 0,
            sample_rate: 0,
            bit_rate: 0,
            time_base: (1, 90_000),
            start_time: None,
        }
    }

    fn hls_info() -> ContainerInfo {
        ContainerInfo {
            streams: vec![video(0, 360), video(1, 180), video(2, 270)],
            programs: vec![
                ProgramInfo {
                    index: 0,
                    bit_rate: 1_500_000,
                    width: Some(640),
                    height: Some(360),
                    streams: vec![0],
                },
                ProgramInfo {
                    index: 1,
                    bit_rate: 400_000,
                    width: Some(320),
                    height: Some(180),
                    streams: vec![1],
                },
                ProgramInfo {
                    index: 2,
                    bit_rate: 800_000,
                    width: Some(480),
                    height: Some(270),
                    streams: vec![2],
                },
            ],
            ..Default::default()
        }
    }

    #[test]
    fn variants_are_ordered_by_height_and_map_back_to_programs() {
        let map = variant_map(&hls_info());
        let heights: Vec<_> = map.variants.iter().map(|v| v.height).collect();
        assert_eq!(heights, vec![Some(360), Some(270), Some(180)]);
        assert_eq!(map.program_of, vec![0, 2, 1]);
        assert!(map.variants.iter().all(|v| v.uri.is_none()));
        assert_eq!(map.variants[1].index, 1);
    }

    #[test]
    fn program_video_stream_finds_the_video_of_a_program() {
        let info = hls_info();
        assert_eq!(program_video_stream(&info, 2), Some(2));
        assert_eq!(program_video_stream(&info, 9), None);
    }

    #[test]
    fn pacing_waits_until_the_frame_is_nearly_due() {
        let t0 = Instant::now();
        let anchor = Some((t0, Duration::from_secs(10)));
        assert!(pacing_wait(None, Duration::from_secs(11), 1.0, t0).is_none());
        let wait = pacing_wait(anchor, Duration::from_millis(11_000), 1.0, t0).unwrap();
        assert!(wait > Duration::from_millis(650) && wait <= Duration::from_millis(700));
        assert!(pacing_wait(anchor, Duration::from_millis(10_200), 1.0, t0).is_none());
        let later = t0 + Duration::from_millis(800);
        assert!(pacing_wait(anchor, Duration::from_millis(11_000), 1.0, later).is_none());
    }

    #[test]
    fn pacing_scales_with_speed() {
        let t0 = Instant::now();
        let anchor = Some((t0, Duration::ZERO));
        let normal = pacing_wait(anchor, Duration::from_secs(4), 1.0, t0).unwrap();
        let double = pacing_wait(anchor, Duration::from_secs(4), 2.0, t0).unwrap();
        assert!(double < normal);
        assert!(double > Duration::from_millis(1600) && double <= Duration::from_millis(1700));
    }

    #[test]
    fn programs_without_a_bitrate_are_not_variants() {
        let mut info = hls_info();
        for p in &mut info.programs {
            p.bit_rate = 0;
        }
        assert!(variant_map(&info).variants.is_empty());
    }
}
