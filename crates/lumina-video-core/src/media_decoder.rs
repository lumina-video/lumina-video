use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use crate::audio::AudioSamples;
use crate::decode_path::{DecodePathInfo, DecodePathReason, StreamParams};
use crate::media_backend::{
    AudioDecode, AudioOutput, ContainerInfo, DecoderOptions, Demuxer, MediaError, MediaProviders,
    Packet, Receive, StreamInfo, StreamKind, SubtitleDecode, VideoDecode,
};
use crate::media_info::{
    normalize_language, strip_markup, subtitle_flags_from_title, validate_speed, AudioTrack,
    Chapter, EmbeddedCue, MediaInfoHandle, SubtitleKind, SubtitleTrackInfo, Variant,
};
use crate::video::{
    DecodedFrame, HwAccelType, VideoDecoderBackend, VideoError, VideoFrame, VideoMetadata,
};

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

pub fn tracks_from_info(info: &ContainerInfo, media: &MediaInfoHandle) {
    let audio: Vec<AudioTrack> = info
        .streams_of(StreamKind::Audio)
        .enumerate()
        .map(|(i, s)| AudioTrack {
            index: i as u32,
            id: s.index.to_string(),
            language: s.language.as_deref().and_then(normalize_language),
            title: s.title.clone(),
            codec: Some(s.codec.clone()),
            channels: (s.channels > 0).then_some(s.channels),
            sample_rate: (s.sample_rate > 0).then_some(s.sample_rate),
            bitrate: (s.bit_rate > 0).then_some(s.bit_rate as u32),
            default: s.default,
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
    let selected = audio
        .iter()
        .find(|t| t.default)
        .or_else(|| audio.first())
        .map(|t| t.index);
    media.update(|m| {
        m.audio_tracks = audio;
        m.subtitle_tracks = subs;
        m.chapters = chapters;
        m.selected_audio = selected;
        m.selected_subtitle = None;
    });
}

pub fn variants_from_programs(info: &ContainerInfo) -> Vec<Variant> {
    let found = info
        .programs
        .iter()
        .filter(|p| p.bit_rate > 0)
        .map(|p| Variant {
            index: 0,
            bitrate: p.bit_rate,
            width: p.width,
            height: p.height,
            codecs: None,
            uri: None,
        })
        .collect();
    crate::media_info::finish_variants(found)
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
    pending: VecDeque<Packet>,
    stream_start: Duration,
    discard_until: Option<Duration>,
    eof_sent: bool,
    eof: bool,
    path: DecodePathInfo,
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
        let demuxer = providers.demuxer.open(url).map_err(video_error)?;
        let info = demuxer.info().clone();
        let video = info
            .best(StreamKind::Video)
            .cloned()
            .ok_or_else(|| VideoError::OpenFailed("No video stream found".to_string()))?;
        let (decoder, path) = Self::pick_decoder(&providers, &video, hardware_disabled)?;
        let media = MediaInfoHandle::new();
        tracks_from_info(&info, &media);
        let variants = variants_from_programs(&info);
        media.update(|m| m.variants = variants);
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
        let stream_start = video.start_time.unwrap_or(Duration::ZERO);
        let mut this = Self {
            providers,
            demuxer,
            info,
            video,
            decoder,
            metadata,
            media,
            subtitle: None,
            subtitle_streams,
            pending: VecDeque::new(),
            stream_start,
            discard_until: None,
            eof_sent: false,
            eof: false,
            path,
        };
        this.apply_active_streams()?;
        Ok(this)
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
                            return Ok((decoder, DecodePathInfo::hardware(hw.name())));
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

    fn selected_audio_stream(&self) -> Option<usize> {
        let sel = self.media.snapshot().selected_audio?;
        self.info
            .streams_of(StreamKind::Audio)
            .nth(sel as usize)
            .map(|s| s.index)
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
                    start: cue.start.saturating_sub(self.stream_start),
                    end: cue.end.saturating_sub(self.stream_start),
                    text: strip_markup(&cue.text),
                    stream: Some(id.clone()),
                });
            }
        }
    }
}

impl VideoDecoderBackend for MediaVideoDecoder {
    fn open(_url: &str) -> Result<Self, VideoError>
    where
        Self: Sized,
    {
        let providers = crate::media_backend::default_providers()
            .ok_or_else(|| VideoError::DecoderInit("no media backend built".into()))?;
        Self::open(_url, Arc::new(providers))
    }

    fn decode_next(&mut self) -> Result<Option<VideoFrame>, VideoError> {
        if self.eof {
            return Ok(None);
        }
        loop {
            match self.decoder.receive().map_err(video_error)? {
                Receive::Item(frame) => {
                    let pts = frame.pts.saturating_sub(self.stream_start);
                    if let Some(target) = self.discard_until {
                        if pts < target {
                            continue;
                        }
                        self.discard_until = None;
                    }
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
                    let packet = match self.pending.pop_front() {
                        Some(p) => Some(p),
                        None => self.demuxer.read().map_err(video_error)?,
                    };
                    match packet {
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

    fn seek(&mut self, position: Duration) -> Result<(), VideoError> {
        self.demuxer
            .seek(position.saturating_add(self.stream_start))
            .map_err(video_error)?;
        self.decoder.flush();
        self.pending.clear();
        self.eof = false;
        self.eof_sent = false;
        self.discard_until = Some(position);
        self.media.clear_cues();
        Ok(())
    }

    fn metadata(&self) -> &VideoMetadata {
        &self.metadata
    }

    fn is_eof(&self) -> bool {
        self.eof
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
        if self
            .info
            .streams_of(StreamKind::Audio)
            .nth(index as usize)
            .is_none()
        {
            return Err(VideoError::Generic(format!("no audio track {index}")));
        }
        self.media.update(|m| m.selected_audio = Some(index));
        let _ = self.selected_audio_stream();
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
        self.apply_active_streams()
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
        self.media.update(|m| m.speed = speed);
        Ok(())
    }
}

pub struct MediaAudioDecoder {
    demuxer: Box<dyn Demuxer>,
    decoder: Box<dyn AudioDecode>,
    stream: StreamInfo,
    output: AudioOutput,
    eof_sent: bool,
    eof: bool,
    seeking: bool,
    empty_after_seek: u32,
}

const MAX_EMPTY_AFTER_SEEK: u32 = 100;

impl MediaAudioDecoder {
    pub fn open(
        url: &str,
        providers: &MediaProviders,
        output: AudioOutput,
    ) -> Result<Self, MediaError> {
        let mut demuxer = providers.demuxer.open(url)?;
        let stream = demuxer
            .info()
            .best(StreamKind::Audio)
            .cloned()
            .ok_or_else(|| MediaError::Open("No audio stream found".into()))?;
        providers
            .audio
            .supports(&stream)
            .map_err(MediaError::Unsupported)?;
        let decoder = providers.audio.open(&stream, output)?;
        demuxer.set_active_streams(&[stream.index])?;
        Ok(Self {
            demuxer,
            decoder,
            stream,
            output,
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

    pub fn decode_next(&mut self) -> Result<Option<AudioSamples>, MediaError> {
        if self.eof {
            return Ok(None);
        }
        loop {
            match self.decoder.receive()? {
                Receive::Item(samples) => {
                    self.seeking = false;
                    self.empty_after_seek = 0;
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
        self.demuxer.seek(position)?;
        self.decoder.flush();
        self.eof = false;
        self.eof_sent = false;
        self.seeking = true;
        self.empty_after_seek = 0;
        Ok(())
    }
}
