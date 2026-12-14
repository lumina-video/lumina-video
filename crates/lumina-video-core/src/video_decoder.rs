use std::time::Duration;

use crate::video::{
    HwAccelType, PixelFormat, VideoDecoderBackend, VideoError, VideoFrame, VideoMetadata,
};

#[derive(Debug, Clone)]
pub struct HwAccelConfig {
    pub hw_type: HwAccelType,
    pub fallback_to_software: bool,
    pub preferred_output_format: Option<PixelFormat>,
}

impl Default for HwAccelConfig {
    fn default() -> Self {
        Self {
            hw_type: HwAccelType::platform_default(),
            fallback_to_software: true,
            preferred_output_format: None,
        }
    }
}

impl HwAccelConfig {
    pub fn software_only() -> Self {
        Self {
            hw_type: HwAccelType::None,
            fallback_to_software: false,
            preferred_output_format: None,
        }
    }

    pub fn with_hw_type(hw_type: HwAccelType) -> Self {
        Self {
            hw_type,
            fallback_to_software: true,
            preferred_output_format: None,
        }
    }
}

#[cfg(all(
    feature = "ffmpeg",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]
mod real_impl {
    use super::*;
    use crate::decode_path::DecodePathInfo;
    use crate::media_decoder::MediaVideoDecoder;
    use std::sync::Arc;

    pub struct FfmpegDecoder {
        inner: MediaVideoDecoder,
        hw_config: HwAccelConfig,
    }

    impl FfmpegDecoder {
        pub fn new(url: &str) -> Result<Self, VideoError> {
            Self::new_with_config(url, HwAccelConfig::default())
        }

        pub fn new_with_config(url: &str, hw_config: HwAccelConfig) -> Result<Self, VideoError> {
            let providers = crate::media_backend::default_providers()
                .ok_or_else(|| VideoError::DecoderInit("no media backend built".into()))?;
            let hardware_disabled = hw_config.hw_type != HwAccelType::platform_default();
            let inner = MediaVideoDecoder::open_with(url, Arc::new(providers), hardware_disabled)?;
            if hw_config.hw_type != HwAccelType::None
                && !hw_config.fallback_to_software
                && inner.decode_path().is_software()
            {
                return Err(VideoError::DecoderInit(format!(
                    "hardware decode with {:?} is not available and software fallback is off",
                    hw_config.hw_type
                )));
            }
            let inner = if hw_config.hw_type != HwAccelType::None && !hw_config.fallback_to_software
            {
                inner.without_software_fallback()
            } else {
                inner
            };
            Ok(Self { inner, hw_config })
        }

        pub fn hw_config(&self) -> &HwAccelConfig {
            &self.hw_config
        }

        pub fn is_hw_accel_active(&self) -> bool {
            !self.inner.decode_path().is_software()
        }

        pub fn into_paced(self) -> Self {
            Self {
                inner: self.inner.paced(),
                hw_config: self.hw_config,
            }
        }
    }

    impl VideoDecoderBackend for FfmpegDecoder {
        fn open(url: &str) -> Result<Self, VideoError>
        where
            Self: Sized,
        {
            Self::new(url)
        }

        fn decode_next(&mut self) -> Result<Option<VideoFrame>, VideoError> {
            self.inner.decode_next()
        }

        fn seek(&mut self, position: Duration) -> Result<(), VideoError> {
            self.inner.seek(position)
        }

        fn metadata(&self) -> &VideoMetadata {
            self.inner.metadata()
        }

        fn pause(&mut self) -> Result<(), VideoError> {
            self.inner.pause()
        }

        fn resume(&mut self) -> Result<(), VideoError> {
            self.inner.resume()
        }

        fn is_eof(&self) -> bool {
            self.inner.is_eof()
        }

        fn hw_accel_type(&self) -> HwAccelType {
            self.inner.hw_accel_type()
        }

        fn media_info(&self) -> Option<crate::media_info::MediaInfoHandle> {
            self.inner.media_info()
        }

        fn decode_path(&self) -> DecodePathInfo {
            self.inner.decode_path()
        }

        fn decode_path_handle(&self) -> Option<crate::decode_path::DecodePathHandle> {
            self.inner.decode_path_handle()
        }

        fn cancel_handle(&self) -> Option<Arc<std::sync::atomic::AtomicBool>> {
            self.inner.cancel_handle()
        }

        fn timeline_origin(&self) -> Option<Duration> {
            self.inner.timeline_origin()
        }

        fn select_audio_track(&mut self, index: u32) -> Result<(), VideoError> {
            self.inner.select_audio_track(index)
        }

        fn select_subtitle_track(&mut self, index: Option<u32>) -> Result<(), VideoError> {
            self.inner.select_subtitle_track(index)
        }

        fn select_variant(&mut self, index: Option<u32>) -> Result<(), VideoError> {
            self.inner.select_variant(index)
        }

        fn set_speed(&mut self, speed: f32) -> Result<(), VideoError> {
            self.inner.set_speed(speed)
        }
    }
}

#[cfg(not(all(
    feature = "ffmpeg",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
)))]
mod placeholder_impl {
    use super::*;
    use crate::video::{CpuFrame, DecodedFrame, Plane};

    pub struct FfmpegDecoder {
        metadata: VideoMetadata,
        hw_config: HwAccelConfig,
        current_pts: Duration,
        eof_reached: bool,
    }

    impl FfmpegDecoder {
        pub fn new(url: &str) -> Result<Self, VideoError> {
            Self::new_with_config(url, HwAccelConfig::default())
        }

        pub fn new_with_config(url: &str, hw_config: HwAccelConfig) -> Result<Self, VideoError> {
            let _ = (url, hw_config);
            Err(VideoError::DecoderInit(
                "FFmpeg is not built into this binary, enable the ffmpeg feature".to_string(),
            ))
        }

        pub fn test_pattern(url: &str, hw_config: HwAccelConfig) -> Self {
            tracing::warn!("FfmpegDecoder: test pattern for {url}");
            let metadata = VideoMetadata {
                width: 1920,
                height: 1080,
                duration: Some(Duration::from_secs(60)),
                frame_rate: 30.0,
                codec: "placeholder".to_string(),
                pixel_aspect_ratio: 1.0,
                start_time: None,
            };
            Self {
                metadata,
                hw_config,
                current_pts: Duration::ZERO,
                eof_reached: false,
            }
        }

        pub fn hw_config(&self) -> &HwAccelConfig {
            &self.hw_config
        }

        pub fn is_hw_accel_active(&self) -> bool {
            false
        }

        pub fn into_paced(self) -> Self {
            self
        }

        fn generate_test_frame(&self) -> CpuFrame {
            let width = self.metadata.width;
            let height = self.metadata.height;
            let mut pixels = Vec::with_capacity((width * height * 4) as usize);
            let frame_num = (self.current_pts.as_secs_f32() * 30.0) as u8;
            for y in 0..height {
                for x in 0..width {
                    let r = ((x as f32 / width as f32) * 255.0) as u8;
                    let g = ((y as f32 / height as f32) * 255.0) as u8;
                    let b = frame_num.wrapping_mul(3);
                    pixels.extend_from_slice(&[r, g, b, 255]);
                }
            }
            CpuFrame::new(
                PixelFormat::Rgba,
                width,
                height,
                vec![Plane {
                    data: pixels,
                    stride: width as usize * 4,
                }],
            )
        }
    }

    impl VideoDecoderBackend for FfmpegDecoder {
        fn open(url: &str) -> Result<Self, VideoError>
        where
            Self: Sized,
        {
            Self::new(url)
        }

        fn decode_next(&mut self) -> Result<Option<VideoFrame>, VideoError> {
            if self.eof_reached {
                return Ok(None);
            }
            let frame_duration = self.metadata.frame_duration();
            if let Some(duration) = self.metadata.duration {
                if self.current_pts >= duration {
                    self.eof_reached = true;
                    return Ok(None);
                }
            }
            let pts = self.current_pts;
            self.current_pts += frame_duration;
            let cpu_frame = self.generate_test_frame();
            Ok(Some(VideoFrame::new(pts, DecodedFrame::Cpu(cpu_frame))))
        }

        fn seek(&mut self, position: Duration) -> Result<(), VideoError> {
            self.current_pts = position;
            self.eof_reached = false;
            Ok(())
        }

        fn metadata(&self) -> &VideoMetadata {
            &self.metadata
        }

        fn is_eof(&self) -> bool {
            self.eof_reached
        }
    }
}

#[cfg(all(
    feature = "ffmpeg",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]
pub use real_impl::FfmpegDecoder;

#[cfg(not(all(
    feature = "ffmpeg",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
)))]
pub use placeholder_impl::FfmpegDecoder;

pub struct FfmpegDecoderBuilder {
    url: String,
    hw_config: HwAccelConfig,
}

impl FfmpegDecoderBuilder {
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            hw_config: HwAccelConfig::default(),
        }
    }

    pub fn with_hw_accel(mut self, hw_type: HwAccelType) -> Self {
        self.hw_config.hw_type = hw_type;
        self
    }

    pub fn software_only(mut self) -> Self {
        self.hw_config = HwAccelConfig::software_only();
        self
    }

    pub fn with_fallback(mut self, fallback: bool) -> Self {
        self.hw_config.fallback_to_software = fallback;
        self
    }

    pub fn with_output_format(mut self, format: PixelFormat) -> Self {
        self.hw_config.preferred_output_format = Some(format);
        self
    }

    pub fn with_hw_config(mut self, config: HwAccelConfig) -> Self {
        self.hw_config = config;
        self
    }

    pub fn build(self) -> Result<FfmpegDecoder, VideoError> {
        FfmpegDecoder::new_with_config(&self.url, self.hw_config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hw_accel_config_default_falls_back_to_software() {
        let config = HwAccelConfig::default();
        assert!(config.fallback_to_software);
        assert!(config.preferred_output_format.is_none());
    }

    #[test]
    fn software_only_disables_hardware() {
        let config = HwAccelConfig::software_only();
        assert_eq!(config.hw_type, HwAccelType::None);
        assert!(!config.fallback_to_software);
    }

    #[test]
    fn builder_collects_the_configuration() {
        let b = FfmpegDecoderBuilder::new("x.mp4")
            .software_only()
            .with_fallback(true)
            .with_output_format(PixelFormat::Nv12);
        assert_eq!(b.hw_config.hw_type, HwAccelType::None);
        assert!(b.hw_config.fallback_to_software);
        assert_eq!(b.hw_config.preferred_output_format, Some(PixelFormat::Nv12));
    }

    #[cfg(all(
        feature = "ffmpeg",
        not(feature = "hwmedia"),
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    ))]
    mod requested_hardware {
        use super::*;

        fn clip() -> String {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/counter_h264.mkv")
                .to_string_lossy()
                .into_owned()
        }

        #[test]
        fn a_hardware_request_without_fallback_fails_when_only_software_is_available() {
            let config = HwAccelConfig {
                fallback_to_software: false,
                ..HwAccelConfig::with_hw_type(HwAccelType::platform_default())
            };
            let err = FfmpegDecoder::new_with_config(&clip(), config).err();
            assert!(matches!(err, Some(VideoError::DecoderInit(_))), "{err:?}");
        }

        #[test]
        fn a_hardware_request_with_fallback_plays_in_software() {
            let d = FfmpegDecoder::new_with_config(
                &clip(),
                HwAccelConfig::with_hw_type(HwAccelType::platform_default()),
            )
            .expect("open");
            assert!(!d.is_hw_accel_active());
        }

        #[test]
        fn an_explicit_type_the_platform_does_not_have_never_enables_hardware() {
            let other = if HwAccelType::platform_default() == HwAccelType::Vaapi {
                HwAccelType::VideoToolbox
            } else {
                HwAccelType::Vaapi
            };
            let d = FfmpegDecoder::new_with_config(&clip(), HwAccelConfig::with_hw_type(other))
                .expect("open");
            assert!(matches!(
                d.decode_path().reason,
                crate::decode_path::DecodePathReason::HardwareDisabledByHost
            ));
        }
    }

    #[cfg(all(
        feature = "ffmpeg",
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    ))]
    #[test]
    fn a_missing_file_is_an_open_error_not_a_placeholder() {
        let err = FfmpegDecoder::new("/definitely/not/here.mp4").err();
        assert!(matches!(err, Some(VideoError::OpenFailed(_))), "{err:?}");
    }

    #[cfg(not(all(
        feature = "ffmpeg",
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    )))]
    #[test]
    fn a_build_without_ffmpeg_refuses_to_open_instead_of_painting_a_gradient() {
        let err = FfmpegDecoder::new("x.mkv").err();
        assert!(matches!(err, Some(VideoError::DecoderInit(_))), "{err:?}");
    }

    #[cfg(not(all(
        feature = "ffmpeg",
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    )))]
    #[test]
    fn the_test_pattern_decoder_still_produces_frames_when_asked_for() {
        let mut d = FfmpegDecoder::test_pattern("x.mp4", HwAccelConfig::default());
        assert!(d.decode_next().unwrap().is_some());
        assert_eq!(d.metadata().width, 1920);
    }
}
