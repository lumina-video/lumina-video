use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::abr::{AbrController, AbrDecision};
use crate::audio::AudioSamples;
use crate::audio_policy::{self, AudioCodec, Playability, SinkCaps, TrackDesc};
use crate::decode_path::{DecodePathInfo, DecodePathReason, StreamParams};
use crate::media_backend::{
    ticks_to_duration, AudioDecode, AudioDecoderProvider, AudioOutput, ContainerInfo,
    DecoderOptions, Demuxer, MediaError, MediaProviders, Packet, RawVideoDecoder, RawVideoSpec,
    Receive, StreamInfo, StreamKind, SubtitleDecode, VideoDecode,
};
use crate::media_info::{
    normalize_language, strip_markup, subtitle_flags_from_title, validate_speed, AudioTrack,
    Chapter, EmbeddedCue, MediaInfoHandle, SubtitleKind, SubtitleTrackInfo, Variant,
};
use crate::video::{HwAccelType, VideoDecoderBackend, VideoError, VideoFrame, VideoMetadata};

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

fn reference_program(info: &ContainerInfo) -> Option<usize> {
    info.programs
        .iter()
        .filter(|p| p.bit_rate > 0)
        .min_by_key(|p| p.bit_rate)
        .map(|p| p.index)
        .or_else(|| info.programs.first().map(|p| p.index))
}

pub fn audio_track_indices(info: &ContainerInfo) -> Vec<usize> {
    let reference = reference_program(info);
    let in_reference = |index: usize| {
        reference.is_some_and(|r| {
            info.programs
                .iter()
                .any(|p| p.index == r && p.streams.contains(&index))
        })
    };
    let in_other_program = |index: usize| {
        info.programs
            .iter()
            .any(|p| Some(p.index) != reference && p.streams.contains(&index))
    };
    info.streams_of(StreamKind::Audio)
        .map(|s| s.index)
        .filter(|&i| in_reference(i) || !in_other_program(i))
        .collect()
}

pub fn initial_audio_stream(info: &ContainerInfo) -> Option<&StreamInfo> {
    let tracks = audio_track_indices(info);
    let streams: Vec<&StreamInfo> = tracks.iter().filter_map(|&i| info.streams.get(i)).collect();
    streams
        .iter()
        .find(|s| s.default)
        .or_else(|| streams.first())
        .copied()
}

const SINK_CHANNELS: u32 = 2;

fn sink_caps() -> SinkCaps {
    SinkCaps::pcm(SINK_CHANNELS)
}

fn audio_candidates(info: &ContainerInfo) -> Vec<&StreamInfo> {
    audio_track_indices(info)
        .into_iter()
        .filter_map(|i| info.streams.get(i))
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
) -> impl Fn(&TrackDesc) -> bool + 'a {
    move |track| {
        candidates
            .get(track.index as usize)
            .is_some_and(|s| provider.supports(s).is_ok())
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
        .or_else(|| initial_audio_stream(info).map(|s| s.index))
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
        .filter(|p| p.bit_rate > 0 && program_video_stream(info, p.index).is_some())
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
    cancel: Arc<AtomicBool>,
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
    last_side: crate::colour::FrameColour,
    hdr10_plus_by_pts: BTreeMap<Duration, crate::colour::Hdr10Plus>,
    eof_sent: bool,
    eof: bool,
    hardware_disabled: bool,
    software_fallback: bool,
    path: DecodePathInfo,
    path_handle: crate::decode_path::DecodePathHandle,
    hardware_errors: u32,
    hardware_silent_packets: u32,
    hardware_silent_since: Option<Instant>,
    hardware_silence_floor: Duration,
    key_seen: bool,
    packets_since_key: u32,
    key_interval_packets: u32,
    adaptive: Option<Adaptive>,
    pending: Option<VideoFrame>,
    anchor: Option<(Instant, Duration)>,
    speed: f32,
    paced: bool,
}

const PACING_LEAD: Duration = Duration::from_millis(300);
const MAX_PENDING_HDR10_PLUS: usize = 64;
const PACING_SLICE: Duration = Duration::from_millis(10);
const HARDWARE_MAX_CONSECUTIVE_ERRORS: u32 = 3;
const H264_MAX_DPB_FRAMES: u32 = 16;
const HARDWARE_MAX_PACKETS_WITHOUT_OUTPUT: u32 = 3 * H264_MAX_DPB_FRAMES;
const HARDWARE_MIN_SILENCE: Duration = Duration::from_secs(2);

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
        Self::open_with_cancel(
            url,
            providers,
            hardware_disabled,
            Arc::new(AtomicBool::new(false)),
        )
    }

    pub fn open_with_cancel(
        url: &str,
        providers: Arc<MediaProviders>,
        hardware_disabled: bool,
        cancel: Arc<AtomicBool>,
    ) -> Result<Self, VideoError> {
        let mut demuxer = providers
            .demuxer
            .open_cancellable(url, Arc::clone(&cancel))
            .map_err(video_error)?;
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
            cancel,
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
            last_side: Default::default(),
            hdr10_plus_by_pts: BTreeMap::new(),
            eof_sent: false,
            eof: false,
            hardware_disabled,
            software_fallback: true,
            path_handle: crate::decode_path::DecodePathHandle::new(path.clone()),
            path,
            hardware_errors: 0,
            hardware_silent_packets: 0,
            hardware_silent_since: None,
            hardware_silence_floor: HARDWARE_MIN_SILENCE,
            key_seen: false,
            packets_since_key: 0,
            key_interval_packets: 0,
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

    #[cfg(all(
        feature = "ffmpeg",
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    ))]
    pub fn colour(&self) -> Option<crate::colour::ColourInfo> {
        crate::ffmpeg_media::stream_colour(&self.video).map(|c| c.with_frame(&self.last_side))
    }

    pub fn active_variant(&self) -> Option<u32> {
        self.adaptive.as_ref().map(|a| a.active as u32)
    }

    pub fn abr_current(&self) -> Option<usize> {
        self.adaptive.as_ref().map(|a| a.abr.current())
    }

    fn resync_abr_to_active(&mut self) {
        if let Some(a) = self.adaptive.as_mut() {
            a.abr.pin(a.active);
        }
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
        let (decoder, path) = Self::pick_decoder(&self.providers, &stream, self.hardware_disabled)
            .inspect_err(|_| self.resync_abr_to_active())?;
        if !self.software_fallback && path.is_software() {
            self.resync_abr_to_active();
            return Err(VideoError::Generic(format!(
                "variant {variant} needs software decode and software fallback is off"
            )));
        }
        tracing::info!(
            "variant switch {:?} -> {variant} ({}x{})",
            self.adaptive.as_ref().map(|a| a.active),
            stream.width,
            stream.height
        );
        let previous = (
            std::mem::replace(&mut self.video, stream),
            std::mem::replace(&mut self.decoder, decoder),
            std::mem::replace(&mut self.path, path),
            self.eof_sent,
            self.discard_until,
            (self.metadata.width, self.metadata.height),
        );
        self.metadata.width = self.video.width;
        self.metadata.height = self.video.height;
        self.eof_sent = false;
        self.discard_until = self.last_pts;
        let applied = self
            .apply_active_streams()
            .and_then(|()| match self.last_pts {
                Some(resume) => self
                    .demuxer
                    .seek(resume.saturating_add(self.origin))
                    .map_err(video_error),
                None => Ok(()),
            });
        if let Err(e) = applied {
            tracing::warn!("variant switch to {variant} refused, staying on the current one: {e}");
            let (video, decoder, path, eof_sent, discard_until, (width, height)) = previous;
            self.video = video;
            self.decoder = decoder;
            self.path = path;
            self.path_handle.set(self.path.clone());
            self.eof_sent = eof_sent;
            self.discard_until = discard_until;
            self.metadata.width = width;
            self.metadata.height = height;
            let _ = self.apply_active_streams();
            if let Some(a) = self.adaptive.as_mut() {
                a.abr.pin(a.active);
            }
            return Err(e);
        }
        if let Some(a) = self.adaptive.as_mut() {
            a.active = variant;
        }
        self.last_side = Default::default();
        self.hdr10_plus_by_pts.clear();
        self.path_handle.set(self.path.clone());
        self.hardware_errors = 0;
        self.hardware_silent_packets = 0;
        self.restart_key_tracking();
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
            if let Err(e) = self.switch_variant(target) {
                tracing::debug!("automatic variant switch skipped: {e}");
            }
        }
        Ok(packet)
    }
}

impl MediaVideoDecoder {
    pub fn paced(mut self) -> Self {
        self.paced = true;
        self
    }

    pub fn without_software_fallback(mut self) -> Self {
        self.software_fallback = false;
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
        self.hardware_errors = 0;
        self.hardware_silent_packets = 0;
        self.restart_key_tracking();
        self.eof = false;
        self.eof_sent = false;
        self.discard_until = Some(position);
        self.last_pts = None;
        self.hdr10_plus_by_pts.clear();
        self.last_side.hdr10_plus = None;
        self.media.clear_cues();
        Ok(())
    }

    fn hand_over_to_software(&mut self, why: String) -> Result<(), VideoError> {
        if !self.software_fallback {
            return Err(VideoError::Generic(format!(
                "hardware decoder failed and software fallback is off: {why}"
            )));
        }
        tracing::warn!("hardware decoder failed, switching to software: {why}");
        let options = DecoderOptions {
            threads: std::thread::available_parallelism()
                .map(|n| n.get().min(8))
                .unwrap_or(2),
        };
        let decoder = self
            .providers
            .software_video
            .open(&self.video, options)
            .map_err(video_error)?;
        let resume = self.last_pts;
        let seek_to = resume.or(self.discard_until).unwrap_or(Duration::ZERO);
        self.demuxer
            .seek(seek_to.saturating_add(self.origin))
            .map_err(video_error)?;
        self.decoder = decoder;
        self.discard_until = resume.or(self.discard_until);
        self.pending = None;
        self.anchor = None;
        self.eof = false;
        self.eof_sent = false;
        self.hardware_disabled = true;
        self.hardware_errors = 0;
        self.hardware_silent_packets = 0;
        self.path = DecodePathInfo {
            path: crate::decode_path::DecodePath::Software,
            reason: DecodePathReason::HardwareFailedDuringPlayback(why),
            switched_at: resume,
        };
        self.path_handle.set(self.path.clone());
        Ok(())
    }

    fn on_decoder_error(&mut self, e: MediaError) -> Result<(), VideoError> {
        if self.path.is_software() {
            return Err(video_error(e));
        }
        self.hardware_errors += 1;
        if self.hardware_errors >= HARDWARE_MAX_CONSECUTIVE_ERRORS {
            return self.hand_over_to_software(e.to_string());
        }
        Ok(())
    }

    fn restart_key_tracking(&mut self) {
        self.key_seen = false;
        self.packets_since_key = 0;
        self.key_interval_packets = 0;
    }

    fn silent_packet_limit(&self) -> u32 {
        HARDWARE_MAX_PACKETS_WITHOUT_OUTPUT.max(self.key_interval_packets.saturating_mul(2))
    }

    fn note_packet_sent(&mut self, keyframe: bool) -> Result<(), VideoError> {
        if self.path.is_software() {
            return Ok(());
        }
        if keyframe {
            if self.key_seen && self.packets_since_key > 0 {
                self.key_interval_packets = self.packets_since_key;
            }
            self.key_seen = true;
            self.packets_since_key = 0;
        } else {
            self.packets_since_key = self.packets_since_key.saturating_add(1);
        }
        if !self.key_seen {
            return Ok(());
        }
        if self.hardware_silent_packets == 0 {
            self.hardware_silent_since = Some(Instant::now());
        }
        self.hardware_silent_packets += 1;
        let silent_for = self
            .hardware_silent_since
            .map_or(Duration::ZERO, |t| t.elapsed());
        if self.hardware_silent_packets >= self.silent_packet_limit()
            && silent_for >= self.hardware_silence_floor
        {
            return self.hand_over_to_software(format!(
                "no frame after {} packets",
                self.hardware_silent_packets
            ));
        }
        Ok(())
    }

    fn note_hdr10_plus(&mut self, packet: &Packet) {
        if self.video.codec != "hevc" {
            return;
        }
        let Some(ticks) = packet.pts else {
            return;
        };
        let Some(at) = ticks_to_duration(ticks, self.video.time_base) else {
            return;
        };
        let length_size = crate::colour_parse::hevc_length_size(&self.video.extradata);
        if let Some(h) =
            crate::colour_parse::hdr10_plus_from_hevc_packet(packet.bytes(), length_size)
        {
            if self.hdr10_plus_by_pts.len() >= MAX_PENDING_HDR10_PLUS {
                self.hdr10_plus_by_pts.pop_first();
            }
            self.hdr10_plus_by_pts.insert(at, h);
        }
    }

    fn decode_raw(&mut self) -> Result<Option<VideoFrame>, VideoError> {
        if self.eof {
            return Ok(None);
        }
        loop {
            let received = match self.decoder.receive() {
                Ok(received) => received,
                Err(e) => {
                    self.on_decoder_error(e)?;
                    continue;
                }
            };
            match received {
                Receive::Item(mut frame) => {
                    self.hardware_errors = 0;
                    self.hardware_silent_packets = 0;
                    frame.side.hdr10_plus = self.hdr10_plus_by_pts.remove(&frame.pts);
                    let pts = frame.pts.saturating_sub(self.origin);
                    if let Some(target) = self.discard_until {
                        if pts < target || (pts <= target && self.last_pts.is_some()) {
                            continue;
                        }
                        self.discard_until = None;
                    }
                    self.last_pts = Some(pts);
                    let carried = std::mem::take(&mut self.last_side);
                    self.last_side = crate::colour::FrameColour {
                        mastering: frame.side.mastering.or(carried.mastering),
                        content_light: frame.side.content_light.or(carried.content_light),
                        dolby_vision_rpu: frame.side.dolby_vision_rpu.or(carried.dolby_vision_rpu),
                        hdr10_plus: frame.side.hdr10_plus.clone(),
                    };
                    return Ok(Some(VideoFrame::new(pts, frame.frame)));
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
                            self.note_hdr10_plus(&p);
                            if let Err(e) = self.decoder.send(&p) {
                                tracing::debug!("video packet rejected: {e}");
                            }
                            self.note_packet_sent(p.keyframe)?;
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
    fn cancel_handle(&self) -> Option<Arc<AtomicBool>> {
        Some(Arc::clone(&self.cancel))
    }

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

    fn decode_path_handle(&self) -> Option<crate::decode_path::DecodePathHandle> {
        Some(self.path_handle.clone())
    }

    fn timeline_origin(&self) -> Option<Duration> {
        Some(self.origin)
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
        let Some(adaptive) = self.adaptive.as_ref() else {
            return Err(VideoError::UnsupportedFormat(
                "stream is not adaptive".to_string(),
            ));
        };
        let previous = (adaptive.pinned, self.media.snapshot().selected_variant);
        let Some(adaptive) = self.adaptive.as_mut() else {
            return Ok(());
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
            if let Err(e) = self.switch_variant(i as usize) {
                if let Some(a) = self.adaptive.as_mut() {
                    a.pinned = previous.0;
                }
                self.media.update(|m| m.selected_variant = previous.1);
                return Err(e);
            }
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
        Self::open_cancellable(
            url,
            providers,
            output,
            relative,
            Arc::new(AtomicBool::new(false)),
        )
    }

    pub fn open_cancellable(
        url: &str,
        providers: Arc<MediaProviders>,
        output: AudioOutput,
        relative: bool,
        cancel: Arc<AtomicBool>,
    ) -> Result<Self, MediaError> {
        let mut demuxer = providers.demuxer.open_cancellable(url, cancel)?;
        let info = demuxer.info().clone();
        let tracks = audio_track_indices(&info);
        let stream = preferred_audio_stream(&info, providers.audio.as_ref())
            .and_then(|i| info.streams.get(i))
            .cloned()
            .ok_or_else(|| MediaError::Open("No audio stream found".into()))?;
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

    pub fn adopt_origin(&mut self, origin: Duration) {
        self.origin = origin;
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

    pub fn set_output_channels(&mut self, channels: u16) {
        self.decoder.set_output_channels(channels);
        self.output.channels = channels;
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

    pub fn is_eof(&self) -> bool {
        self.eof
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

    fn audio(index: usize) -> StreamInfo {
        StreamInfo {
            kind: StreamKind::Audio,
            codec: "aac".into(),
            width: 0,
            height: 0,
            channels: 2,
            sample_rate: 48_000,
            ..video(index, 0)
        }
    }

    fn program(
        index: usize,
        bit_rate: u64,
        height: Option<u32>,
        streams: Vec<usize>,
    ) -> ProgramInfo {
        ProgramInfo {
            index,
            bit_rate,
            width: height.map(|h| h * 16 / 9),
            height,
            streams,
        }
    }

    #[test]
    fn an_audio_only_program_is_not_a_video_variant() {
        let info = ContainerInfo {
            streams: vec![audio(0), video(1, 360), audio(2), video(3, 180), audio(4)],
            programs: vec![
                program(0, 64_000, None, vec![0]),
                program(1, 1_500_000, Some(360), vec![1, 2]),
                program(2, 400_000, Some(180), vec![3, 4]),
            ],
            ..Default::default()
        };
        let map = variant_map(&info);
        assert_eq!(map.program_of, vec![1, 2]);
        assert!(map
            .program_of
            .iter()
            .all(|&p| program_video_stream(&info, p).is_some()));
        let abr = AbrController::new(&map.variants).expect("two video variants");
        let start = map.program_of[abr.current()];
        assert!(program_video_stream(&info, start).is_some());
    }

    #[test]
    fn a_shared_audio_rendition_stays_in_the_track_list() {
        let info = ContainerInfo {
            streams: vec![video(0, 360), video(1, 180), audio(2)],
            programs: vec![
                program(0, 1_500_000, Some(360), vec![0, 2]),
                program(1, 400_000, Some(180), vec![1, 2]),
            ],
            ..Default::default()
        };
        let media = MediaInfoHandle::new();
        tracks_from_info(&info, &media, &FakeAudioProvider);
        assert_eq!(media.snapshot().audio_tracks.len(), 1);
        assert_eq!(audio_track_indices(&info), vec![2]);
    }

    #[test]
    fn muxed_audio_of_each_variant_lists_only_the_cheapest_programs_track() {
        let info = ContainerInfo {
            streams: vec![video(0, 360), audio(1), video(2, 180), audio(3)],
            programs: vec![
                program(0, 1_500_000, Some(360), vec![0, 1]),
                program(1, 400_000, Some(180), vec![2, 3]),
            ],
            ..Default::default()
        };
        assert_eq!(audio_track_indices(&info), vec![3]);
    }

    #[test]
    fn the_audio_decoder_starts_on_the_cheapest_programs_audio() {
        let info = ContainerInfo {
            streams: vec![video(0, 360), audio(1), video(2, 180), audio(3)],
            programs: vec![
                program(0, 1_500_000, Some(360), vec![0, 1]),
                program(1, 400_000, Some(180), vec![2, 3]),
            ],
            ..Default::default()
        };
        assert_eq!(initial_audio_stream(&info).map(|s| s.index), Some(3));
    }

    #[test]
    fn the_default_audio_track_wins_inside_the_cheapest_program() {
        let mut dub = audio(4);
        dub.default = true;
        let info = ContainerInfo {
            streams: vec![video(0, 360), audio(1), video(2, 180), audio(3), dub],
            programs: vec![
                program(0, 1_500_000, Some(360), vec![0, 1]),
                program(1, 400_000, Some(180), vec![2, 3, 4]),
            ],
            ..Default::default()
        };
        assert_eq!(initial_audio_stream(&info).map(|s| s.index), Some(4));
    }

    struct BytesPayload(Vec<u8>);

    impl crate::media_backend::PacketPayload for BytesPayload {
        fn bytes(&self) -> &[u8] {
            &self.0
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
    }

    struct FakeDemuxer {
        info: ContainerInfo,
        seek_works: bool,
        read_count: u64,
        first_key_at: u64,
        active: Arc<std::sync::Mutex<Vec<usize>>>,
    }

    impl Demuxer for FakeDemuxer {
        fn info(&self) -> &ContainerInfo {
            &self.info
        }
        fn read(&mut self) -> Result<Option<Packet>, crate::media_backend::MediaError> {
            self.read_count += 1;
            let stream = self
                .active
                .lock()
                .map(|a| a.first().copied().unwrap_or(0))
                .unwrap_or(0);
            Ok(Some(Packet {
                stream,
                pts: Some(self.read_count as i64 * 40),
                dts: None,
                duration: 40,
                keyframe: self.read_count >= self.first_key_at,
                payload: Box::new(BytesPayload(vec![0u8; 64])),
            }))
        }
        fn seek(&mut self, _: Duration) -> Result<(), crate::media_backend::MediaError> {
            if self.seek_works {
                Ok(())
            } else {
                Err(crate::media_backend::MediaError::Seek(
                    "not seekable".into(),
                ))
            }
        }
        fn set_active_streams(
            &mut self,
            streams: &[usize],
        ) -> Result<(), crate::media_backend::MediaError> {
            if let Ok(mut active) = self.active.lock() {
                *active = streams.to_vec();
            }
            Ok(())
        }
    }

    struct FakeDecoder {
        queued: Option<Duration>,
        height: u32,
    }

    impl VideoDecode for FakeDecoder {
        fn send(&mut self, packet: &Packet) -> Result<(), crate::media_backend::MediaError> {
            self.queued = Some(Duration::from_millis(packet.pts.unwrap_or(0) as u64));
            Ok(())
        }
        fn drain(&mut self) {}
        fn receive(
            &mut self,
        ) -> Result<Receive<crate::media_backend::DecodedVideo>, crate::media_backend::MediaError>
        {
            match self.queued.take() {
                Some(pts) => Ok(Receive::Item(crate::media_backend::DecodedVideo {
                    pts,
                    frame: crate::video::DecodedFrame::Cpu(crate::video::CpuFrame {
                        format: crate::video::PixelFormat::Yuv420p,
                        width: self.height * 16 / 9,
                        height: self.height,
                        planes: Vec::new(),
                    }),
                    side: Default::default(),
                })),
                None => Ok(Receive::NeedInput),
            }
        }
        fn flush(&mut self) {
            self.queued = None;
        }
    }

    struct FakeVideoProvider;

    impl crate::media_backend::VideoDecoderProvider for FakeVideoProvider {
        fn name(&self) -> &str {
            "fake"
        }
        fn supports(&self, _: &StreamInfo) -> Result<(), String> {
            Ok(())
        }
        fn supports_raw(&self, _: crate::media_backend::RawCodec) -> Result<(), String> {
            Err("raw not supported".into())
        }
        fn open_raw(
            &self,
            _: &crate::media_backend::RawVideoSpec,
        ) -> Result<crate::media_backend::RawVideoDecoder, crate::media_backend::MediaError>
        {
            Err(crate::media_backend::MediaError::Unsupported("raw".into()))
        }
        fn open(
            &self,
            stream: &StreamInfo,
            _: crate::media_backend::DecoderOptions,
        ) -> Result<Box<dyn VideoDecode>, crate::media_backend::MediaError> {
            Ok(Box::new(FakeDecoder {
                queued: None,
                height: stream.height,
            }))
        }
    }

    struct FakeAudioProvider;

    struct CodecAudioProvider(&'static [&'static str]);

    struct RejectsStreamsProvider(&'static [usize]);

    impl crate::media_backend::AudioDecoderProvider for RejectsStreamsProvider {
        fn name(&self) -> &str {
            "rejects-streams"
        }
        fn supports(&self, stream: &StreamInfo) -> Result<(), String> {
            if self.0.contains(&stream.index) {
                Err(format!("stream {} is not supported", stream.index))
            } else {
                Ok(())
            }
        }
        fn open(
            &self,
            _: &StreamInfo,
            _: AudioOutput,
        ) -> Result<Box<dyn crate::media_backend::AudioDecode>, crate::media_backend::MediaError>
        {
            Err(crate::media_backend::MediaError::Unsupported(
                "audio".into(),
            ))
        }
    }

    impl crate::media_backend::AudioDecoderProvider for CodecAudioProvider {
        fn name(&self) -> &str {
            "codecs"
        }
        fn supports(&self, stream: &StreamInfo) -> Result<(), String> {
            if self.0.contains(&stream.codec.as_str()) {
                Ok(())
            } else {
                Err(format!("no decoder for {}", stream.codec))
            }
        }
        fn open(
            &self,
            _: &StreamInfo,
            _: AudioOutput,
        ) -> Result<Box<dyn crate::media_backend::AudioDecode>, crate::media_backend::MediaError>
        {
            Err(crate::media_backend::MediaError::Unsupported(
                "audio".into(),
            ))
        }
    }

    fn audio_codec(index: usize, codec: &str) -> StreamInfo {
        StreamInfo {
            codec: codec.into(),
            ..audio(index)
        }
    }

    #[test]
    fn the_provider_skips_a_default_track_it_cannot_decode() {
        let mut dts = audio_codec(1, "dts");
        dts.default = true;
        let info = ContainerInfo {
            streams: vec![video(0, 360), dts, audio(2)],
            ..Default::default()
        };
        let provider = CodecAudioProvider(&["aac"]);
        assert_eq!(preferred_audio_stream(&info, &provider), Some(2));
        let media = MediaInfoHandle::new();
        tracks_from_info(&info, &media, &provider);
        let snap = media.snapshot();
        assert!(snap.audio_tracks[0].unavailable.is_some());
        assert!(snap.audio_tracks[1].unavailable.is_none());
        assert_eq!(snap.selected_audio, Some(1));
    }

    #[test]
    fn support_is_judged_per_stream_not_per_codec() {
        let mut first = audio_codec(1, "dts");
        first.default = true;
        let second = audio_codec(2, "dts");
        let info = ContainerInfo {
            streams: vec![video(0, 360), first, second],
            ..Default::default()
        };
        let provider = RejectsStreamsProvider(&[1]);
        assert_eq!(preferred_audio_stream(&info, &provider), Some(2));
        let media = MediaInfoHandle::new();
        tracks_from_info(&info, &media, &provider);
        let snap = media.snapshot();
        assert!(snap.audio_tracks[0].unavailable.is_some());
        assert!(snap.audio_tracks[1].unavailable.is_none());
        assert_eq!(snap.selected_audio, Some(1));
    }

    #[test]
    fn the_provider_keeps_the_default_track_when_it_can_decode_it() {
        let mut dub = audio(2);
        dub.default = true;
        let info = ContainerInfo {
            streams: vec![video(0, 360), audio(1), dub],
            ..Default::default()
        };
        let provider = CodecAudioProvider(&["aac"]);
        assert_eq!(preferred_audio_stream(&info, &provider), Some(2));
    }

    #[test]
    fn the_provider_choice_stays_inside_the_cheapest_program() {
        let info = ContainerInfo {
            streams: vec![
                video(0, 360),
                audio_codec(1, "opus"),
                video(2, 180),
                audio_codec(3, "ac3"),
                audio(4),
            ],
            programs: vec![
                program(0, 1_500_000, Some(360), vec![0, 1]),
                program(1, 400_000, Some(180), vec![2, 3, 4]),
            ],
            ..Default::default()
        };
        let provider = CodecAudioProvider(&["aac", "opus"]);
        assert_eq!(audio_track_indices(&info), vec![3, 4]);
        assert_eq!(preferred_audio_stream(&info, &provider), Some(4));
    }

    #[test]
    fn a_shared_rendition_the_provider_cannot_take_is_listed_unavailable() {
        let info = ContainerInfo {
            streams: vec![
                video(0, 360),
                video(1, 180),
                audio_codec(2, "eac3"),
                audio(3),
            ],
            programs: vec![
                program(0, 1_500_000, Some(360), vec![0, 2]),
                program(1, 400_000, Some(180), vec![1, 2, 3]),
            ],
            ..Default::default()
        };
        let provider = CodecAudioProvider(&["aac"]);
        assert_eq!(audio_track_indices(&info), vec![2, 3]);
        assert_eq!(preferred_audio_stream(&info, &provider), Some(3));
        let media = MediaInfoHandle::new();
        tracks_from_info(&info, &media, &provider);
        let snap = media.snapshot();
        assert_eq!(snap.audio_tracks.len(), 2);
        assert_eq!(snap.audio_tracks[0].id, "2");
        assert!(snap.audio_tracks[0].unavailable.is_some());
        assert_eq!(snap.selected_audio, Some(1));
    }

    #[test]
    fn a_lone_shared_rendition_the_provider_cannot_take_is_still_the_start_track() {
        let info = ContainerInfo {
            streams: vec![video(0, 360), video(1, 180), audio_codec(2, "eac3")],
            programs: vec![
                program(0, 1_500_000, Some(360), vec![0, 2]),
                program(1, 400_000, Some(180), vec![1, 2]),
            ],
            ..Default::default()
        };
        let provider = CodecAudioProvider(&["aac"]);
        assert_eq!(preferred_audio_stream(&info, &provider), Some(2));
        let media = MediaInfoHandle::new();
        tracks_from_info(&info, &media, &provider);
        let snap = media.snapshot();
        assert_eq!(snap.audio_tracks.len(), 1);
        assert!(snap.audio_tracks[0].unavailable.is_some());
    }

    impl crate::media_backend::AudioDecoderProvider for FakeAudioProvider {
        fn name(&self) -> &str {
            "fake"
        }
        fn supports(&self, _: &StreamInfo) -> Result<(), String> {
            Err("no audio".into())
        }
        fn open(
            &self,
            _: &StreamInfo,
            _: AudioOutput,
        ) -> Result<Box<dyn crate::media_backend::AudioDecode>, crate::media_backend::MediaError>
        {
            Err(crate::media_backend::MediaError::Unsupported(
                "audio".into(),
            ))
        }
    }

    struct FakeSubtitleProvider;

    impl crate::media_backend::SubtitleDecoderProvider for FakeSubtitleProvider {
        fn name(&self) -> &str {
            "fake"
        }
        fn supports(&self, _: &StreamInfo) -> Result<(), String> {
            Err("no subtitles".into())
        }
        fn open(
            &self,
            _: &StreamInfo,
        ) -> Result<Box<dyn crate::media_backend::SubtitleDecode>, crate::media_backend::MediaError>
        {
            Err(crate::media_backend::MediaError::Unsupported(
                "subtitle".into(),
            ))
        }
    }

    struct FakeDemuxerProvider {
        info: ContainerInfo,
        seek_works: bool,
        first_key_at: u64,
    }

    impl crate::media_backend::DemuxerProvider for FakeDemuxerProvider {
        fn name(&self) -> &str {
            "fake"
        }
        fn open(&self, _: &str) -> Result<Box<dyn Demuxer>, crate::media_backend::MediaError> {
            let first = program_video_stream(&self.info, 1).unwrap_or(0);
            Ok(Box::new(FakeDemuxer {
                info: self.info.clone(),
                seek_works: self.seek_works,
                read_count: 0,
                first_key_at: self.first_key_at,
                active: Arc::new(std::sync::Mutex::new(vec![first])),
            }))
        }
    }

    fn fake_providers(info: ContainerInfo, seek_works: bool) -> Arc<MediaProviders> {
        Arc::new(MediaProviders {
            demuxer: Arc::new(FakeDemuxerProvider {
                info,
                seek_works,
                first_key_at: 0,
            }),
            hardware_video: Vec::new(),
            software_video: Arc::new(FakeVideoProvider),
            audio: Arc::new(FakeAudioProvider),
            subtitle: Arc::new(FakeSubtitleProvider),
        })
    }

    fn two_variant_info() -> ContainerInfo {
        ContainerInfo {
            streams: vec![video(0, 360), video(1, 180)],
            programs: vec![
                program(0, 1_500_000, Some(360), vec![0]),
                program(1, 400_000, Some(180), vec![1]),
            ],
            ..Default::default()
        }
    }

    fn pull_frames(decoder: &mut MediaVideoDecoder, n: usize) {
        for _ in 0..n {
            decoder.decode_next().expect("decode").expect("frame");
        }
    }

    struct FlakyHardwareDecoder {
        warmup_packets: u32,
        since_sync: u32,
        queued: Option<Duration>,
        frames_before_failure: Option<u32>,
        stall_after: Option<u32>,
        delivered: u32,
        sent: u32,
        synced: bool,
        height: u32,
    }

    impl VideoDecode for FlakyHardwareDecoder {
        fn send(&mut self, packet: &Packet) -> Result<(), crate::media_backend::MediaError> {
            self.sent += 1;
            if packet.keyframe {
                self.synced = true;
            }
            if self.synced {
                self.queued = Some(Duration::from_millis(packet.pts.unwrap_or(0) as u64));
                self.since_sync += 1;
            }
            Ok(())
        }
        fn drain(&mut self) {}
        fn receive(
            &mut self,
        ) -> Result<Receive<crate::media_backend::DecodedVideo>, crate::media_backend::MediaError>
        {
            if let Some(limit) = self.frames_before_failure {
                if self.delivered >= limit {
                    return Err(crate::media_backend::MediaError::Decode(
                        "device lost".into(),
                    ));
                }
            }
            if let Some(limit) = self.stall_after {
                if self.delivered >= limit {
                    self.queued = None;
                    return Ok(Receive::NeedInput);
                }
            }
            if self.since_sync <= self.warmup_packets {
                self.queued = None;
                return Ok(Receive::NeedInput);
            }
            match self.queued.take() {
                Some(pts) => {
                    self.delivered += 1;
                    Ok(Receive::Item(crate::media_backend::DecodedVideo {
                        pts,
                        frame: crate::video::DecodedFrame::Cpu(crate::video::CpuFrame {
                            format: crate::video::PixelFormat::Yuv420p,
                            width: self.height * 16 / 9,
                            height: self.height,
                            planes: Vec::new(),
                        }),
                        side: Default::default(),
                    }))
                }
                None => Ok(Receive::NeedInput),
            }
        }
        fn flush(&mut self) {
            self.queued = None;
        }
    }

    struct FlakyHardwareProvider {
        warmup_packets: u32,
        frames_before_failure: Option<u32>,
        stall_after: Option<u32>,
    }

    impl crate::media_backend::VideoDecoderProvider for FlakyHardwareProvider {
        fn name(&self) -> &str {
            "flaky-hw"
        }
        fn supports(&self, _: &StreamInfo) -> Result<(), String> {
            Ok(())
        }
        fn supports_raw(&self, _: crate::media_backend::RawCodec) -> Result<(), String> {
            Err("raw not supported".into())
        }
        fn open_raw(
            &self,
            _: &crate::media_backend::RawVideoSpec,
        ) -> Result<crate::media_backend::RawVideoDecoder, crate::media_backend::MediaError>
        {
            Err(crate::media_backend::MediaError::Unsupported("raw".into()))
        }
        fn open(
            &self,
            stream: &StreamInfo,
            _: crate::media_backend::DecoderOptions,
        ) -> Result<Box<dyn VideoDecode>, crate::media_backend::MediaError> {
            Ok(Box::new(FlakyHardwareDecoder {
                warmup_packets: self.warmup_packets,
                since_sync: 0,
                queued: None,
                frames_before_failure: self.frames_before_failure,
                stall_after: self.stall_after,
                delivered: 0,
                sent: 0,
                synced: false,
                height: stream.height,
            }))
        }
    }

    fn flaky_providers(
        frames_before_failure: Option<u32>,
        stall_after: Option<u32>,
    ) -> Arc<MediaProviders> {
        flaky_providers_joined_at(frames_before_failure, stall_after, 0)
    }

    fn flaky_providers_joined_at(
        frames_before_failure: Option<u32>,
        stall_after: Option<u32>,
        join_at: u64,
    ) -> Arc<MediaProviders> {
        Arc::new(MediaProviders {
            demuxer: Arc::new(FakeDemuxerProvider {
                info: two_variant_info(),
                seek_works: true,
                first_key_at: join_at,
            }),
            hardware_video: vec![Arc::new(FlakyHardwareProvider {
                warmup_packets: 0,
                frames_before_failure,
                stall_after,
            })],
            software_video: Arc::new(FakeVideoProvider),
            audio: Arc::new(FakeAudioProvider),
            subtitle: Arc::new(FakeSubtitleProvider),
        })
    }

    fn pull_pts(decoder: &mut MediaVideoDecoder, n: usize) -> Vec<Duration> {
        (0..n)
            .map(|_| decoder.decode_next().expect("decode").expect("frame").pts)
            .collect()
    }

    #[test]
    fn a_hardware_decoder_that_fails_after_open_hands_over_to_software() {
        let mut decoder =
            MediaVideoDecoder::open("fake://vod", flaky_providers(Some(5), None)).expect("open");
        assert!(!decoder.decode_path().is_software());
        let pts = pull_pts(&mut decoder, 12);
        assert!(pts.windows(2).all(|w| w[1] > w[0]), "{pts:?}");
        let info = decoder.decode_path();
        assert!(info.is_software());
        assert!(matches!(
            info.reason,
            DecodePathReason::HardwareFailedDuringPlayback(ref why) if why.contains("device lost")
        ));
        assert_eq!(info.switched_at, Some(pts[4]));
        assert_eq!(decoder.hw_accel_type(), HwAccelType::None);
    }

    #[test]
    fn the_published_path_follows_a_handover_and_a_variant_switch() {
        let mut decoder =
            MediaVideoDecoder::open("fake://vod", flaky_providers(Some(5), None)).expect("open");
        let handle = decoder.decode_path_handle().expect("handle");
        assert!(!handle.get().is_software());
        pull_pts(&mut decoder, 12);
        let published = handle.get();
        assert!(published.is_software());
        assert!(matches!(
            published.reason,
            DecodePathReason::HardwareFailedDuringPlayback(_)
        ));
        assert_eq!(published, decoder.decode_path());
    }

    #[test]
    fn a_handover_before_the_first_frame_after_a_seek_keeps_the_seek_target() {
        let mut decoder =
            MediaVideoDecoder::open("fake://vod", flaky_providers(None, None)).expect("open");
        decoder.seek(Duration::from_secs(30)).expect("seek");
        assert_eq!(decoder.last_pts, None);
        decoder
            .hand_over_to_software("lost".into())
            .expect("handover");
        assert_eq!(decoder.discard_until, Some(Duration::from_secs(30)));
        assert_eq!(decoder.last_pts, None);
    }

    #[test]
    fn a_new_decoder_from_a_variant_switch_starts_with_a_clean_watchdog() {
        let mut decoder =
            MediaVideoDecoder::open("fake://vod", flaky_providers(None, None)).expect("open");
        pull_pts(&mut decoder, 2);
        decoder.hardware_silent_packets = HARDWARE_MAX_PACKETS_WITHOUT_OUTPUT - 1;
        decoder.hardware_errors = HARDWARE_MAX_CONSECUTIVE_ERRORS - 1;
        decoder.select_variant(Some(0)).expect("switch");
        assert_eq!(decoder.hardware_silent_packets, 0);
        assert_eq!(decoder.hardware_errors, 0);
    }

    #[test]
    fn the_caller_supplied_cancel_flag_is_the_one_the_decoder_exposes() {
        let cancel = Arc::new(AtomicBool::new(false));
        let decoder = MediaVideoDecoder::open_with_cancel(
            "fake://vod",
            flaky_providers(None, None),
            false,
            Arc::clone(&cancel),
        )
        .expect("open");
        assert!(Arc::ptr_eq(
            &decoder.cancel_handle().expect("flag"),
            &cancel
        ));
    }

    #[test]
    fn a_decoder_without_software_fallback_reports_hardware_failure_instead_of_switching() {
        let mut decoder = MediaVideoDecoder::open("fake://vod", flaky_providers(Some(5), None))
            .expect("open")
            .without_software_fallback();
        let mut failure = None;
        for _ in 0..12 {
            if let Err(e) = decoder.decode_next() {
                failure = Some(e);
                break;
            }
        }
        assert!(failure.is_some());
        assert!(!decoder.decode_path().is_software());
    }

    #[test]
    fn a_hardware_decoder_that_stops_producing_frames_hands_over_to_software() {
        let mut decoder =
            MediaVideoDecoder::open("fake://vod", flaky_providers(None, Some(3))).expect("open");
        decoder.hardware_silence_floor = Duration::ZERO;
        let pts = pull_pts(&mut decoder, 10);
        assert!(pts.windows(2).all(|w| w[1] > w[0]), "{pts:?}");
        let info = decoder.decode_path();
        assert!(info.is_software());
        assert!(matches!(
            info.reason,
            DecodePathReason::HardwareFailedDuringPlayback(ref why) if why.contains("no frame")
        ));
    }

    #[test]
    fn a_live_join_in_the_middle_of_a_gop_stays_on_hardware_until_the_key_frame() {
        let join_at = 3 * HARDWARE_MAX_PACKETS_WITHOUT_OUTPUT as u64;
        let mut decoder = MediaVideoDecoder::open(
            "fake://live",
            flaky_providers_joined_at(None, None, join_at),
        )
        .expect("open");
        let pts = pull_pts(&mut decoder, 5);
        assert!(pts.windows(2).all(|w| w[1] > w[0]), "{pts:?}");
        assert!(!decoder.decode_path().is_software());
    }

    #[test]
    fn a_hardware_decoder_still_filling_its_pipeline_is_not_a_failure() {
        let providers = Arc::new(MediaProviders {
            demuxer: Arc::new(FakeDemuxerProvider {
                info: two_variant_info(),
                seek_works: true,
                first_key_at: 0,
            }),
            hardware_video: vec![Arc::new(FlakyHardwareProvider {
                warmup_packets: 2 * HARDWARE_MAX_PACKETS_WITHOUT_OUTPUT,
                frames_before_failure: None,
                stall_after: None,
            })],
            software_video: Arc::new(FakeVideoProvider),
            audio: Arc::new(FakeAudioProvider),
            subtitle: Arc::new(FakeSubtitleProvider),
        });
        let mut decoder = MediaVideoDecoder::open("fake://live", providers).expect("open");
        let pts = pull_pts(&mut decoder, 5);
        assert!(pts.windows(2).all(|w| w[1] > w[0]), "{pts:?}");
        assert!(!decoder.decode_path().is_software());
    }

    #[test]
    fn a_long_key_frame_interval_widens_the_silence_tolerance() {
        let mut decoder =
            MediaVideoDecoder::open("fake://live", flaky_providers(None, None)).expect("open");
        decoder.key_interval_packets = 200;
        assert_eq!(decoder.silent_packet_limit(), 400);
        decoder.key_interval_packets = 5;
        assert_eq!(
            decoder.silent_packet_limit(),
            HARDWARE_MAX_PACKETS_WITHOUT_OUTPUT
        );
    }

    #[test]
    fn a_software_decoder_error_is_still_reported() {
        let mut decoder =
            MediaVideoDecoder::open("fake://vod", fake_providers(two_variant_info(), true))
                .expect("open");
        assert!(decoder.decode_next().is_ok());
        assert!(decoder.decode_path().is_software());
    }

    #[test]
    fn a_refused_manual_switch_does_not_leave_the_stream_pinned() {
        let providers = fake_providers(two_variant_info(), false);
        let mut decoder = MediaVideoDecoder::open("fake://live", providers).expect("open");
        pull_frames(&mut decoder, 2);
        assert!(decoder.select_variant(Some(0)).is_err());
        let snap = decoder.media_info().expect("media").snapshot();
        assert_eq!(snap.selected_variant, None);
        assert_eq!(snap.active_variant, Some(1));
        assert!(decoder
            .adaptive
            .as_ref()
            .is_some_and(|a| a.pinned.is_none()));
    }

    #[test]
    fn pinning_the_active_variant_still_establishes_the_pin() {
        let providers = fake_providers(two_variant_info(), true);
        let mut decoder = MediaVideoDecoder::open("fake://vod", providers).expect("open");
        pull_frames(&mut decoder, 2);
        decoder.select_variant(Some(1)).expect("pin");
        let snap = decoder.media_info().expect("media").snapshot();
        assert_eq!(snap.selected_variant, Some(1));
        assert!(decoder
            .adaptive
            .as_ref()
            .is_some_and(|a| a.pinned == Some(1)));
    }

    #[test]
    fn the_abr_follows_the_active_variant_when_no_decoder_can_open_the_target() {
        let mut providers = fake_providers(two_variant_info(), true);
        if let Some(p) = Arc::get_mut(&mut providers) {
            p.software_video = Arc::new(OpensOnlyHeight(180));
        }
        let mut decoder = MediaVideoDecoder::open("fake://vod", providers).expect("open");
        pull_frames(&mut decoder, 2);
        assert_eq!(decoder.abr_current(), Some(1));
        if let Some(a) = decoder.adaptive.as_mut() {
            a.abr.pin(0);
        }
        assert_eq!(decoder.abr_current(), Some(0));
        assert!(decoder.switch_variant(0).is_err());
        assert_eq!(decoder.active_variant(), Some(1));
        assert_eq!(decoder.abr_current(), Some(1));
    }

    struct OpensOnlyHeight(u32);

    impl crate::media_backend::VideoDecoderProvider for OpensOnlyHeight {
        fn name(&self) -> &str {
            "one-height"
        }
        fn supports(&self, _: &StreamInfo) -> Result<(), String> {
            Ok(())
        }
        fn supports_raw(&self, _: crate::media_backend::RawCodec) -> Result<(), String> {
            Err("raw not supported".into())
        }
        fn open_raw(
            &self,
            _: &crate::media_backend::RawVideoSpec,
        ) -> Result<crate::media_backend::RawVideoDecoder, crate::media_backend::MediaError>
        {
            Err(crate::media_backend::MediaError::Unsupported("raw".into()))
        }
        fn open(
            &self,
            stream: &StreamInfo,
            _: crate::media_backend::DecoderOptions,
        ) -> Result<Box<dyn VideoDecode>, crate::media_backend::MediaError> {
            if stream.height != self.0 {
                return Err(crate::media_backend::MediaError::Unsupported(
                    "height".into(),
                ));
            }
            Ok(Box::new(FakeDecoder {
                queued: None,
                height: stream.height,
            }))
        }
    }

    #[test]
    fn a_variant_switch_whose_seek_is_refused_keeps_the_current_variant() {
        let providers = fake_providers(two_variant_info(), false);
        let mut decoder = MediaVideoDecoder::open("fake://live", providers).expect("open");
        assert_eq!(decoder.active_variant(), Some(1));
        pull_frames(&mut decoder, 3);
        let before = decoder.metadata().height;
        let switched = decoder.select_variant(Some(0));
        assert!(switched.is_err());
        assert_eq!(decoder.active_variant(), Some(1));
        assert_eq!(decoder.metadata().height, before);
        decoder.decode_next().expect("decode").expect("frame");
        assert_eq!(
            decoder
                .media_info()
                .expect("media")
                .snapshot()
                .active_variant,
            Some(1)
        );
    }

    #[test]
    fn a_variant_switch_with_a_working_seek_moves_to_the_new_variant() {
        let providers = fake_providers(two_variant_info(), true);
        let mut decoder = MediaVideoDecoder::open("fake://vod", providers).expect("open");
        pull_frames(&mut decoder, 3);
        decoder.select_variant(Some(0)).expect("switch");
        assert_eq!(decoder.active_variant(), Some(0));
        assert_eq!(decoder.metadata().height, 360);
    }

    #[test]
    fn a_variant_switch_drops_the_old_stream_metadata_only_when_it_succeeds() {
        let mastering = Some(crate::colour::MasteringDisplay::default());
        let mut decoder =
            MediaVideoDecoder::open("fake://live", fake_providers(two_variant_info(), false))
                .expect("open");
        pull_frames(&mut decoder, 2);
        decoder.last_side.mastering = mastering;
        assert!(decoder.switch_variant(0).is_err());
        assert_eq!(decoder.last_side.mastering, mastering);

        let mut decoder =
            MediaVideoDecoder::open("fake://vod", fake_providers(two_variant_info(), true))
                .expect("open");
        pull_frames(&mut decoder, 3);
        decoder.last_side.mastering = mastering;
        decoder.select_variant(Some(0)).expect("switch");
        assert_eq!(decoder.last_side.mastering, None);
    }

    #[test]
    fn a_refused_automatic_switch_does_not_stop_playback() {
        let providers = fake_providers(two_variant_info(), false);
        let mut decoder = MediaVideoDecoder::open("fake://live", providers).expect("open");
        pull_frames(&mut decoder, 2);
        let target = decoder.adaptive.as_ref().map(|a| a.map.variants.len() - 1);
        assert_eq!(target, Some(1));
        if let Some(a) = decoder.adaptive.as_mut() {
            a.abr.pin(0);
        }
        let result = decoder.switch_variant(0);
        assert!(result.is_err());
        pull_frames(&mut decoder, 5);
        assert_eq!(decoder.active_variant(), Some(1));
    }

    #[test]
    fn the_abr_is_told_to_go_back_when_a_switch_fails() {
        let providers = fake_providers(two_variant_info(), false);
        let mut decoder = MediaVideoDecoder::open("fake://live", providers).expect("open");
        pull_frames(&mut decoder, 2);
        let _ = decoder.select_variant(Some(0));
        assert_eq!(decoder.abr_current(), Some(1));
    }

    #[test]
    fn a_file_without_programs_lists_every_audio_stream() {
        let info = ContainerInfo {
            streams: vec![video(0, 360), audio(1), audio(2)],
            ..Default::default()
        };
        assert_eq!(audio_track_indices(&info), vec![1, 2]);
    }

    #[test]
    fn markup_is_stripped_once_so_an_escaped_heart_survives() {
        let raw = "I &lt;3 you <i>so</i> much";
        let once = strip_markup(raw);
        assert_eq!(once, "I <3 you so much");
        let twice = strip_markup(&once);
        assert_ne!(
            twice, once,
            "a second pass eats the text, so the pipeline must strip once"
        );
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
