use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use crate::video::{VideoDecoderBackend, VideoError, VideoFrame, VideoMetadata};

const MAX_CONSECUTIVE_HARDWARE_ERRORS: u32 = 3;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodePath {
    Hardware { backend: String },
    Software,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodePathReason {
    CapabilityQuery(String),
    HardwareOpenFailed(String),
    HardwareFailedDuringPlayback(String),
    HardwareDisabledByHost,
    Requested,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodePathInfo {
    pub path: DecodePath,
    pub reason: DecodePathReason,
    pub switched_at: Option<Duration>,
}

impl DecodePathInfo {
    pub fn hardware(backend: impl Into<String>) -> Self {
        Self {
            path: DecodePath::Hardware {
                backend: backend.into(),
            },
            reason: DecodePathReason::CapabilityQuery("ok".to_string()),
            switched_at: None,
        }
    }

    pub fn software(reason: DecodePathReason) -> Self {
        Self {
            path: DecodePath::Software,
            reason,
            switched_at: None,
        }
    }

    pub fn is_software(&self) -> bool {
        self.path == DecodePath::Software
    }
}

#[derive(Clone)]
pub struct DecodePathHandle {
    inner: Arc<Mutex<DecodePathInfo>>,
}

impl DecodePathHandle {
    pub fn new(info: DecodePathInfo) -> Self {
        Self {
            inner: Arc::new(Mutex::new(info)),
        }
    }

    fn state(&self) -> MutexGuard<'_, DecodePathInfo> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn get(&self) -> DecodePathInfo {
        self.state().clone()
    }

    pub fn set(&self, info: DecodePathInfo) {
        *self.state() = info;
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamParams {
    pub codec: String,
    pub profile: Option<String>,
    pub bit_depth: u8,
    pub width: u32,
    pub height: u32,
}

pub trait HardwareProbe: Send + Sync {
    fn probe(&self, params: &StreamParams) -> Result<String, String>;
}

pub struct NoHardware;

impl HardwareProbe for NoHardware {
    fn probe(&self, _params: &StreamParams) -> Result<String, String> {
        Err("no hardware decoder on this platform".to_string())
    }
}

pub type DecoderFactory =
    Box<dyn Fn(Option<Duration>) -> Result<Box<dyn VideoDecoderBackend + Send>, VideoError> + Send>;

pub struct FallbackDecoder {
    active: Box<dyn VideoDecoderBackend + Send>,
    software: Option<DecoderFactory>,
    path: DecodePathHandle,
    last_pts: Option<Duration>,
    discard_until: Option<Duration>,
    consecutive_errors: u32,
}

impl FallbackDecoder {
    pub fn open(
        params: &StreamParams,
        probe: &dyn HardwareProbe,
        hardware_disabled: bool,
        hardware: Option<DecoderFactory>,
        software: DecoderFactory,
    ) -> Result<Self, VideoError> {
        let reason = if hardware_disabled {
            DecodePathReason::HardwareDisabledByHost
        } else {
            match (probe.probe(params), hardware) {
                (Ok(backend), Some(factory)) => match factory(None) {
                    Ok(decoder) => {
                        return Ok(Self {
                            active: decoder,
                            software: Some(software),
                            path: DecodePathHandle::new(DecodePathInfo::hardware(backend)),
                            last_pts: None,
                            discard_until: None,
                            consecutive_errors: 0,
                        });
                    }
                    Err(e) => {
                        tracing::warn!("hardware decoder failed to open: {e}");
                        DecodePathReason::HardwareOpenFailed(e.to_string())
                    }
                },
                (Ok(_), None) => {
                    DecodePathReason::CapabilityQuery("no hardware decoder factory".to_string())
                }
                (Err(why), _) => DecodePathReason::CapabilityQuery(why),
            }
        };
        tracing::info!("software decode path: {reason:?}");
        let active = software(None)?;
        Ok(Self {
            active,
            software: None,
            path: DecodePathHandle::new(DecodePathInfo::software(reason)),
            last_pts: None,
            discard_until: None,
            consecutive_errors: 0,
        })
    }

    pub fn path_handle(&self) -> DecodePathHandle {
        self.path.clone()
    }

    fn hand_over(&mut self, why: String) -> Result<(), VideoError> {
        let Some(factory) = self.software.take() else {
            return Err(VideoError::DecodeFailed(why));
        };
        tracing::warn!("hardware decoder failed, switching to software: {why}");
        let resume = self.last_pts;
        let mut decoder = factory(resume)?;
        if let Some(position) = resume {
            decoder.seek(position)?;
        }
        self.active = decoder;
        self.discard_until = resume;
        self.consecutive_errors = 0;
        self.path.set(DecodePathInfo {
            path: DecodePath::Software,
            reason: DecodePathReason::HardwareFailedDuringPlayback(why),
            switched_at: resume,
        });
        Ok(())
    }
}

impl VideoDecoderBackend for FallbackDecoder {
    fn open(_url: &str) -> Result<Self, VideoError>
    where
        Self: Sized,
    {
        Err(VideoError::DecoderInit(
            "FallbackDecoder is built with FallbackDecoder::open".to_string(),
        ))
    }

    fn decode_next(&mut self) -> Result<Option<VideoFrame>, VideoError> {
        loop {
            match self.active.decode_next() {
                Ok(Some(frame)) => {
                    self.consecutive_errors = 0;
                    if let Some(target) = self.discard_until {
                        if frame.pts <= target {
                            continue;
                        }
                        self.discard_until = None;
                    }
                    self.last_pts = Some(frame.pts);
                    return Ok(Some(frame));
                }
                Ok(None) => return Ok(None),
                Err(e) => {
                    if self.software.is_none() {
                        return Err(e);
                    }
                    self.consecutive_errors += 1;
                    if self.consecutive_errors >= MAX_CONSECUTIVE_HARDWARE_ERRORS {
                        self.hand_over(e.to_string())?;
                    }
                }
            }
        }
    }

    fn seek(&mut self, position: Duration) -> Result<(), VideoError> {
        self.active.seek(position)?;
        self.last_pts = Some(position);
        self.discard_until = None;
        self.consecutive_errors = 0;
        Ok(())
    }

    fn metadata(&self) -> &VideoMetadata {
        self.active.metadata()
    }

    fn timeline_origin(&self) -> Option<Duration> {
        self.active.timeline_origin()
    }

    fn pause(&mut self) -> Result<(), VideoError> {
        self.active.pause()
    }

    fn resume(&mut self) -> Result<(), VideoError> {
        self.active.resume()
    }

    fn handles_audio_internally(&self) -> bool {
        self.active.handles_audio_internally()
    }

    fn is_eof(&self) -> bool {
        self.active.is_eof()
    }

    fn hw_accel_type(&self) -> crate::video::HwAccelType {
        self.active.hw_accel_type()
    }

    fn media_info(&self) -> Option<crate::media_info::MediaInfoHandle> {
        self.active.media_info()
    }

    fn select_audio_track(&mut self, index: u32) -> Result<(), VideoError> {
        self.active.select_audio_track(index)
    }

    fn select_subtitle_track(&mut self, index: Option<u32>) -> Result<(), VideoError> {
        self.active.select_subtitle_track(index)
    }

    fn select_variant(&mut self, index: Option<u32>) -> Result<(), VideoError> {
        self.active.select_variant(index)
    }

    fn set_speed(&mut self, speed: f32) -> Result<(), VideoError> {
        self.active.set_speed(speed)
    }

    fn decode_path(&self) -> DecodePathInfo {
        self.path.get()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video::{CpuFrame, DecodedFrame, PixelFormat, Plane};
    use std::sync::atomic::{AtomicU32, Ordering};

    fn meta() -> VideoMetadata {
        VideoMetadata {
            width: 2,
            height: 2,
            duration: None,
            frame_rate: 10.0,
            codec: "fake".to_string(),
            pixel_aspect_ratio: 1.0,
            start_time: None,
        }
    }

    fn frame(ms: u64) -> VideoFrame {
        VideoFrame::new(
            Duration::from_millis(ms),
            DecodedFrame::Cpu(CpuFrame::new(
                PixelFormat::Rgba,
                1,
                1,
                vec![Plane {
                    data: vec![0; 4],
                    stride: 4,
                }],
            )),
        )
    }

    struct Fake {
        meta: VideoMetadata,
        next_ms: u64,
        fail_after: Option<u32>,
        produced: u32,
        label: &'static str,
        seeks: Arc<AtomicU32>,
    }

    impl VideoDecoderBackend for Fake {
        fn open(_url: &str) -> Result<Self, VideoError> {
            Err(VideoError::Generic("unused".into()))
        }

        fn decode_next(&mut self) -> Result<Option<VideoFrame>, VideoError> {
            if let Some(n) = self.fail_after {
                if self.produced >= n {
                    return Err(VideoError::DecodeFailed(format!(
                        "{} lost device",
                        self.label
                    )));
                }
            }
            self.produced += 1;
            let f = frame(self.next_ms);
            self.next_ms += 100;
            Ok(Some(f))
        }

        fn seek(&mut self, position: Duration) -> Result<(), VideoError> {
            self.seeks.fetch_add(1, Ordering::SeqCst);
            self.next_ms = (position.as_millis() as u64).saturating_sub(300);
            Ok(())
        }

        fn metadata(&self) -> &VideoMetadata {
            &self.meta
        }
    }

    fn fake(label: &'static str, fail_after: Option<u32>, seeks: &Arc<AtomicU32>) -> Fake {
        Fake {
            meta: meta(),
            next_ms: 0,
            fail_after,
            produced: 0,
            label,
            seeks: Arc::clone(seeks),
        }
    }

    fn params() -> StreamParams {
        StreamParams {
            codec: "h264".into(),
            profile: Some("high".into()),
            bit_depth: 8,
            width: 1920,
            height: 1080,
        }
    }

    struct Probe(Result<String, String>);

    impl HardwareProbe for Probe {
        fn probe(&self, _p: &StreamParams) -> Result<String, String> {
            self.0.clone()
        }
    }

    fn sw_factory(seeks: &Arc<AtomicU32>) -> DecoderFactory {
        let seeks = Arc::clone(seeks);
        Box::new(move |_| Ok(Box::new(fake("software", None, &seeks))))
    }

    fn hw_factory(fail_after: Option<u32>, seeks: &Arc<AtomicU32>) -> DecoderFactory {
        let seeks = Arc::clone(seeks);
        Box::new(move |_| Ok(Box::new(fake("hardware", fail_after, &seeks))))
    }

    #[test]
    fn no_hardware_in_capability_query_plays_software() {
        let seeks = Arc::new(AtomicU32::new(0));
        let mut d = FallbackDecoder::open(
            &params(),
            &Probe(Err("codec not supported".into())),
            false,
            Some(hw_factory(None, &seeks)),
            sw_factory(&seeks),
        )
        .unwrap();
        let info = d.decode_path();
        assert_eq!(info.path, DecodePath::Software);
        assert_eq!(
            info.reason,
            DecodePathReason::CapabilityQuery("codec not supported".into())
        );
        assert!(d.decode_next().unwrap().is_some());
    }

    #[test]
    fn hardware_is_used_when_capability_query_says_yes() {
        let seeks = Arc::new(AtomicU32::new(0));
        let d = FallbackDecoder::open(
            &params(),
            &Probe(Ok("vaapi".into())),
            false,
            Some(hw_factory(None, &seeks)),
            sw_factory(&seeks),
        )
        .unwrap();
        assert_eq!(
            d.decode_path().path,
            DecodePath::Hardware {
                backend: "vaapi".into()
            }
        );
    }

    #[test]
    fn host_can_disable_hardware() {
        let seeks = Arc::new(AtomicU32::new(0));
        let d = FallbackDecoder::open(
            &params(),
            &Probe(Ok("vaapi".into())),
            true,
            Some(hw_factory(None, &seeks)),
            sw_factory(&seeks),
        )
        .unwrap();
        let info = d.decode_path();
        assert!(info.is_software());
        assert_eq!(info.reason, DecodePathReason::HardwareDisabledByHost);
    }

    #[test]
    fn hardware_open_failure_falls_back_with_reason() {
        let seeks = Arc::new(AtomicU32::new(0));
        let failing: DecoderFactory =
            Box::new(|_| Err(VideoError::DecoderInit("device busy".into())));
        let d = FallbackDecoder::open(
            &params(),
            &Probe(Ok("vaapi".into())),
            false,
            Some(failing),
            sw_factory(&seeks),
        )
        .unwrap();
        let info = d.decode_path();
        assert!(info.is_software());
        assert!(
            matches!(info.reason, DecodePathReason::HardwareOpenFailed(ref s) if s.contains("device busy"))
        );
    }

    #[test]
    fn hardware_failing_mid_stream_hands_over_without_gap_or_repeat() {
        let seeks = Arc::new(AtomicU32::new(0));
        let mut d = FallbackDecoder::open(
            &params(),
            &Probe(Ok("vaapi".into())),
            false,
            Some(hw_factory(Some(5), &seeks)),
            sw_factory(&seeks),
        )
        .unwrap();
        let mut pts = Vec::new();
        for _ in 0..10 {
            pts.push(d.decode_next().unwrap().unwrap().pts.as_millis() as u64);
        }
        assert_eq!(pts, vec![0, 100, 200, 300, 400, 500, 600, 700, 800, 900]);
        let info = d.decode_path();
        assert!(info.is_software());
        assert_eq!(info.switched_at, Some(Duration::from_millis(400)));
        assert!(matches!(
            info.reason,
            DecodePathReason::HardwareFailedDuringPlayback(ref s) if s.contains("lost device")
        ));
        assert_eq!(seeks.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn software_failure_is_reported_not_swallowed() {
        let seeks = Arc::new(AtomicU32::new(0));
        let seeks2 = Arc::clone(&seeks);
        let sw: DecoderFactory =
            Box::new(move |_| Ok(Box::new(fake("software", Some(1), &seeks2))));
        let mut d =
            FallbackDecoder::open(&params(), &Probe(Err("none".into())), false, None, sw).unwrap();
        assert!(d.decode_next().unwrap().is_some());
        assert!(d.decode_next().is_err());
    }

    #[test]
    fn a_refused_seek_keeps_the_previous_resume_point() {
        struct RefusesSeek(Fake);
        impl VideoDecoderBackend for RefusesSeek {
            fn open(_url: &str) -> Result<Self, VideoError> {
                Err(VideoError::Generic("unused".into()))
            }
            fn decode_next(&mut self) -> Result<Option<VideoFrame>, VideoError> {
                self.0.decode_next()
            }
            fn seek(&mut self, _position: Duration) -> Result<(), VideoError> {
                Err(VideoError::SeekFailed("refused".into()))
            }
            fn metadata(&self) -> &VideoMetadata {
                self.0.metadata()
            }
        }
        let seeks = Arc::new(AtomicU32::new(0));
        let inner = Arc::clone(&seeks);
        let hardware: DecoderFactory =
            Box::new(move |_| Ok(Box::new(RefusesSeek(fake("hardware", Some(2), &inner)))));
        let mut d = FallbackDecoder::open(
            &params(),
            &Probe(Ok("vaapi".into())),
            false,
            Some(hardware),
            sw_factory(&seeks),
        )
        .unwrap();
        d.decode_next().unwrap();
        d.decode_next().unwrap();
        assert!(d.seek(Duration::from_secs(10)).is_err());
        for _ in 0..4 {
            d.decode_next().unwrap();
        }
        assert_eq!(
            d.decode_path().switched_at,
            Some(Duration::from_millis(100))
        );
    }

    #[test]
    fn seek_resets_error_count_and_updates_resume_point() {
        let seeks = Arc::new(AtomicU32::new(0));
        let mut d = FallbackDecoder::open(
            &params(),
            &Probe(Ok("vaapi".into())),
            false,
            Some(hw_factory(Some(2), &seeks)),
            sw_factory(&seeks),
        )
        .unwrap();
        d.decode_next().unwrap();
        d.seek(Duration::from_secs(10)).unwrap();
        for _ in 0..4 {
            d.decode_next().unwrap();
        }
        assert_eq!(
            d.decode_path().switched_at,
            Some(Duration::from_millis(9700))
        );
    }
}
