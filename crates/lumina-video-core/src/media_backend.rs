use std::sync::Arc;
use std::time::Duration;

use crate::audio::AudioSamples;
use crate::video::DecodedFrame;

#[derive(Debug, Clone, PartialEq)]
pub enum MediaError {
    Open(String),
    Unsupported(String),
    Decode(String),
    Seek(String),
}

impl std::fmt::Display for MediaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Open(s) => write!(f, "open failed: {s}"),
            Self::Unsupported(s) => write!(f, "unsupported: {s}"),
            Self::Decode(s) => write!(f, "decode failed: {s}"),
            Self::Seek(s) => write!(f, "seek failed: {s}"),
        }
    }
}

impl std::error::Error for MediaError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamKind {
    Video,
    Audio,
    Subtitle,
    Other,
}

#[derive(Clone, Default)]
pub struct NativeHandle(pub Option<Arc<dyn std::any::Any + Send + Sync>>);

impl std::fmt::Debug for NativeHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "NativeHandle({})", self.0.is_some())
    }
}

impl PartialEq for NativeHandle {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl NativeHandle {
    pub fn get<T: 'static>(&self) -> Option<&T> {
        self.0.as_ref().and_then(|a| a.downcast_ref::<T>())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct StreamInfo {
    pub index: usize,
    pub kind: StreamKind,
    pub codec: String,
    pub extradata: Vec<u8>,
    pub native: NativeHandle,
    pub profile: Option<String>,
    pub bit_depth: Option<u8>,
    pub language: Option<String>,
    pub title: Option<String>,
    pub default: bool,
    pub forced: bool,
    pub hearing_impaired: bool,
    pub bitmap_subtitle: bool,
    pub width: u32,
    pub height: u32,
    pub frame_rate: Option<f32>,
    pub pixel_aspect_ratio: Option<f32>,
    pub channels: u32,
    pub sample_rate: u32,
    pub bit_rate: u64,
    pub time_base: (i32, i32),
    pub start_time: Option<Duration>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChapterInfo {
    pub start: Duration,
    pub end: Option<Duration>,
    pub title: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ProgramInfo {
    pub index: usize,
    pub bit_rate: u64,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub streams: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct ContainerInfo {
    pub duration: Option<Duration>,
    pub streams: Vec<StreamInfo>,
    pub chapters: Vec<ChapterInfo>,
    pub programs: Vec<ProgramInfo>,
}

impl ContainerInfo {
    pub fn origin(&self) -> Duration {
        self.streams
            .iter()
            .filter(|s| matches!(s.kind, StreamKind::Video | StreamKind::Audio))
            .filter_map(|s| s.start_time)
            .min()
            .unwrap_or(Duration::ZERO)
    }

    pub fn program_streams(&self, program: usize) -> &[usize] {
        self.programs
            .iter()
            .find(|p| p.index == program)
            .map(|p| p.streams.as_slice())
            .unwrap_or(&[])
    }

    pub fn streams_in(&self, program: Option<usize>, kind: StreamKind) -> Vec<&StreamInfo> {
        match program {
            None => self.streams_of(kind).collect(),
            Some(p) => {
                let members = self.program_streams(p);
                self.streams_of(kind)
                    .filter(|s| members.contains(&s.index))
                    .collect()
            }
        }
    }

    pub fn top_program(&self) -> Option<usize> {
        self.programs
            .iter()
            .filter(|p| p.bit_rate > 0)
            .max_by_key(|p| p.bit_rate)
            .map(|p| p.index)
    }

    pub fn streams_of(&self, kind: StreamKind) -> impl Iterator<Item = &StreamInfo> {
        self.streams.iter().filter(move |s| s.kind == kind)
    }

    pub fn best(&self, kind: StreamKind) -> Option<&StreamInfo> {
        let mut candidates = self.streams_of(kind);
        let first = candidates.next()?;
        Some(
            candidates
                .find(|s| s.default)
                .filter(|_| !first.default)
                .unwrap_or(first),
        )
    }
}

pub trait PacketPayload: Send {
    fn bytes(&self) -> &[u8];
    fn as_any(&self) -> &dyn std::any::Any;
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any;
}

pub struct Packet {
    pub stream: usize,
    pub pts: Option<i64>,
    pub dts: Option<i64>,
    pub duration: i64,
    pub keyframe: bool,
    pub payload: Box<dyn PacketPayload>,
}

impl Packet {
    pub fn bytes(&self) -> &[u8] {
        self.payload.bytes()
    }
}

#[derive(Debug, Clone)]
pub struct DecodedVideo {
    pub pts: Duration,
    pub frame: DecodedFrame,
    pub side: crate::colour::FrameColour,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SubtitleCue {
    pub start: Duration,
    pub end: Duration,
    pub text: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioOutput {
    pub sample_rate: u32,
    pub channels: u16,
}

pub enum AudioMessage {
    Packet { generation: u64, packet: Packet },
    Replace { decoder: Box<dyn AudioDecode> },
}

pub struct AudioShared {
    pub generation: std::sync::atomic::AtomicU64,
    pub seek_target_us: std::sync::atomic::AtomicU64,
    pub device_rate: std::sync::atomic::AtomicU32,
}

impl AudioShared {
    pub fn new() -> Self {
        Self {
            generation: std::sync::atomic::AtomicU64::new(0),
            seek_target_us: std::sync::atomic::AtomicU64::new(0),
            device_rate: std::sync::atomic::AtomicU32::new(48_000),
        }
    }
}

impl Default for AudioShared {
    fn default() -> Self {
        Self::new()
    }
}

pub struct AudioFeed {
    pub stream: StreamInfo,
    pub providers: Arc<MediaProviders>,
    pub messages: std::sync::mpsc::Receiver<AudioMessage>,
    pub shared: Arc<AudioShared>,
    pub origin: Duration,
}

pub const AUDIO_QUEUE_PACKETS: usize = 2048;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DecoderOptions {
    pub threads: usize,
}

#[derive(Debug)]
pub enum Receive<T> {
    Item(T),
    NeedInput,
    Finished,
}

pub trait Demuxer: Send {
    fn info(&self) -> &ContainerInfo;
    fn read(&mut self) -> Result<Option<Packet>, MediaError>;
    fn seek(&mut self, position: Duration) -> Result<(), MediaError>;
    fn set_active_streams(&mut self, streams: &[usize]) -> Result<(), MediaError>;
}

pub trait VideoDecode: Send {
    fn send(&mut self, packet: &Packet) -> Result<(), MediaError>;
    fn drain(&mut self);
    fn receive(&mut self) -> Result<Receive<DecodedVideo>, MediaError>;
    fn flush(&mut self);
}

pub trait AudioDecode: Send {
    fn send(&mut self, packet: &Packet) -> Result<(), MediaError>;
    fn drain(&mut self);
    fn receive(&mut self) -> Result<Receive<AudioSamples>, MediaError>;
    fn flush(&mut self);
    fn set_output_rate(&mut self, sample_rate: u32);
    fn set_output_channels(&mut self, channels: u16);
}

pub trait SubtitleDecode: Send {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<SubtitleCue>, MediaError>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RawCodec {
    H264,
    H265,
    Av1,
    Vp9,
}

#[derive(Debug, Clone)]
pub struct RawVideoSpec {
    pub codec: RawCodec,
    pub extradata: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub low_latency: bool,
}

pub trait PacketFactory: Send {
    fn packet(&self, data: &[u8], pts_us: u64, keyframe: bool) -> Packet;
    fn fill(&mut self, data: &[u8], pts_us: u64, keyframe: bool) -> &Packet;
    fn buffer_allocations(&self) -> u64;
}

pub struct RawVideoDecoder {
    pub decoder: Box<dyn VideoDecode>,
    pub packets: Box<dyn PacketFactory>,
}

pub trait DemuxerProvider: Send + Sync {
    fn name(&self) -> &str;
    fn open(&self, url: &str) -> Result<Box<dyn Demuxer>, MediaError>;
    fn open_cancellable(
        &self,
        url: &str,
        cancel: Arc<std::sync::atomic::AtomicBool>,
    ) -> Result<Box<dyn Demuxer>, MediaError> {
        let _ = cancel;
        self.open(url)
    }
}

pub trait VideoDecoderProvider: Send + Sync {
    fn name(&self) -> &str;
    fn hardware_label(&self, _stream: &StreamInfo) -> Option<String> {
        None
    }
    fn supports(&self, stream: &StreamInfo) -> Result<(), String>;
    fn supports_raw(&self, codec: RawCodec) -> Result<(), String>;
    fn open_raw(&self, spec: &RawVideoSpec) -> Result<RawVideoDecoder, MediaError>;
    fn open(
        &self,
        stream: &StreamInfo,
        options: DecoderOptions,
    ) -> Result<Box<dyn VideoDecode>, MediaError>;
}

pub trait AudioDecoderProvider: Send + Sync {
    fn name(&self) -> &str;
    fn supports(&self, stream: &StreamInfo) -> Result<(), String>;
    fn open(
        &self,
        stream: &StreamInfo,
        output: AudioOutput,
    ) -> Result<Box<dyn AudioDecode>, MediaError>;
}

pub trait SubtitleDecoderProvider: Send + Sync {
    fn name(&self) -> &str;
    fn supports(&self, stream: &StreamInfo) -> Result<(), String>;
    fn open(&self, stream: &StreamInfo) -> Result<Box<dyn SubtitleDecode>, MediaError>;
}

pub struct MediaProviders {
    pub demuxer: Arc<dyn DemuxerProvider>,
    pub hardware_video: Vec<Arc<dyn VideoDecoderProvider>>,
    pub software_video: Arc<dyn VideoDecoderProvider>,
    pub audio: Arc<dyn AudioDecoderProvider>,
    pub subtitle: Arc<dyn SubtitleDecoderProvider>,
}

#[cfg(all(
    feature = "ffmpeg",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]
pub fn default_providers() -> Option<MediaProviders> {
    #[allow(unused_mut)]
    let mut providers = crate::ffmpeg_media::providers();
    #[cfg(feature = "hwmedia")]
    providers
        .hardware_video
        .push(Arc::new(crate::hwmedia_video::HwmediaVideoProvider::new()));
    Some(providers)
}

#[cfg(not(all(
    feature = "ffmpeg",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
)))]
pub fn default_providers() -> Option<MediaProviders> {
    None
}

pub fn ticks_to_duration(ticks: i64, time_base: (i32, i32)) -> Option<Duration> {
    if ticks < 0 {
        return None;
    }
    ticks_to_us(ticks, time_base).map(|us| Duration::from_micros(us as u64))
}

pub fn ticks_to_us(ticks: i64, time_base: (i32, i32)) -> Option<i64> {
    if time_base.1 <= 0 || time_base.0 <= 0 {
        return None;
    }
    let us = ticks as i128 * time_base.0 as i128 * 1_000_000 / time_base.1 as i128;
    i64::try_from(us).ok()
}

pub fn duration_to_ticks(d: Duration, time_base: (i32, i32)) -> i64 {
    if time_base.0 <= 0 || time_base.1 <= 0 {
        return 0;
    }
    let ticks = d.as_micros() as i128 * time_base.1 as i128 / (time_base.0 as i128 * 1_000_000);
    i64::try_from(ticks).unwrap_or(i64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_ticks_keep_a_negative_priming_offset() {
        assert_eq!(ticks_to_us(-1024, (1, 44_100)), Some(-23_219));
        assert_eq!(ticks_to_us(90_000, (1, 90_000)), Some(1_000_000));
        assert_eq!(ticks_to_us(5, (0, 1)), None);
    }

    fn stream(index: usize, kind: StreamKind, default: bool) -> StreamInfo {
        StreamInfo {
            index,
            kind,
            codec: "x".into(),
            extradata: Vec::new(),
            native: NativeHandle::default(),
            profile: None,
            bit_depth: None,
            language: None,
            title: None,
            default,
            forced: false,
            hearing_impaired: false,
            bitmap_subtitle: false,
            width: 0,
            height: 0,
            frame_rate: None,
            pixel_aspect_ratio: None,
            channels: 0,
            sample_rate: 0,
            bit_rate: 0,
            time_base: (1, 1000),
            start_time: None,
        }
    }

    #[test]
    fn a_duration_too_long_for_the_time_base_saturates_instead_of_going_negative() {
        let huge = Duration::from_secs(10_000_000_000_000);
        assert_eq!(duration_to_ticks(huge, (1, 1_000_000)), i64::MAX);
        assert_eq!(
            duration_to_ticks(Duration::from_secs(2), (1, 90_000)),
            180_000
        );
    }

    #[test]
    fn ticks_round_trip() {
        let tb = (1, 90_000);
        let d = Duration::from_millis(1500);
        assert_eq!(duration_to_ticks(d, tb), 135_000);
        assert_eq!(ticks_to_duration(135_000, tb), Some(d));
        assert_eq!(ticks_to_duration(-1, tb), None);
    }

    #[test]
    fn origin_is_the_earliest_start_of_the_audio_and_video_streams() {
        let mut video = stream(0, StreamKind::Video, true);
        video.start_time = Some(Duration::from_millis(1400));
        let mut audio = stream(1, StreamKind::Audio, true);
        audio.start_time = Some(Duration::from_millis(1450));
        let both = ContainerInfo {
            streams: vec![video.clone(), audio.clone()],
            ..Default::default()
        };
        assert_eq!(both.origin(), Duration::from_millis(1400));
        audio.start_time = Some(Duration::from_millis(900));
        let audio_first = ContainerInfo {
            streams: vec![video.clone(), audio.clone()],
            ..Default::default()
        };
        assert_eq!(audio_first.origin(), Duration::from_millis(900));
        let only_audio = ContainerInfo {
            streams: vec![audio],
            ..Default::default()
        };
        assert_eq!(only_audio.origin(), Duration::from_millis(900));
        let only_video = ContainerInfo {
            streams: vec![video],
            ..Default::default()
        };
        assert_eq!(only_video.origin(), Duration::from_millis(1400));
        assert_eq!(ContainerInfo::default().origin(), Duration::ZERO);
    }

    #[test]
    fn origin_counts_an_audio_track_that_is_not_the_default() {
        let mut video = stream(0, StreamKind::Video, true);
        video.start_time = Some(Duration::from_secs(6));
        let mut default_audio = stream(1, StreamKind::Audio, true);
        default_audio.start_time = Some(Duration::from_secs(5));
        let mut other_audio = stream(2, StreamKind::Audio, false);
        other_audio.start_time = Some(Duration::from_secs(4));
        let mut subtitle = stream(3, StreamKind::Subtitle, false);
        subtitle.start_time = Some(Duration::from_secs(1));
        let info = ContainerInfo {
            streams: vec![video, default_audio, other_audio, subtitle],
            ..Default::default()
        };
        assert_eq!(info.origin(), Duration::from_secs(4));
    }

    #[test]
    fn best_prefers_the_default_stream() {
        let info = ContainerInfo {
            streams: vec![
                stream(0, StreamKind::Audio, false),
                stream(1, StreamKind::Audio, true),
            ],
            ..Default::default()
        };
        assert_eq!(info.best(StreamKind::Audio).map(|s| s.index), Some(1));
        assert!(info.best(StreamKind::Video).is_none());
    }

    #[test]
    fn best_keeps_the_first_when_it_is_default() {
        let info = ContainerInfo {
            streams: vec![
                stream(0, StreamKind::Audio, true),
                stream(1, StreamKind::Audio, true),
            ],
            ..Default::default()
        };
        assert_eq!(info.best(StreamKind::Audio).map(|s| s.index), Some(0));
    }
}
