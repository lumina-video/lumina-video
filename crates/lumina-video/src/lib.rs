//! lumina-video: Cross-platform video playback for egui with hardware acceleration
//!
//! This crate provides hardware-accelerated video playback for egui applications
//! using the **native platform media stack where there is one**, with FFmpeg as the
//! demuxer, the audio decoder and the software video fallback. FFmpeg is on by
//! default on Linux, macOS and Windows, so build machines need its development
//! libraries (see CONTRIBUTING.md).
//!
//! # Platform Support
//!
//! | Platform | Video decode | Hardware Acceleration |
//! |----------|--------------|----------------------|
//! | macOS | FFmpeg demuxer, VideoToolbox through hwmedia when enabled | Apple Silicon / Intel QuickSync |
//! | Linux | FFmpeg, hwmedia (VA-API, NVDEC) when enabled | VA-API, NVDEC |
//! | Windows | Media Foundation, FFmpeg fallback | DXVA2, D3D11VA |
//! | Android | MediaCodec | Device hardware codecs |
//!
//! # Example
//!
//! ```ignore
//! use lumina_video::{VideoPlayer, VideoPlayerExt};
//!
//! // Store the player in your app state (created once):
//! let mut player = VideoPlayer::new("https://example.com/video.mp4");
//!
//! // In your egui update() function, render with controls:
//! let response = player.show(ui, available_size);
//!
//! // Or use the extension trait on Ui:
//! let response = ui.video_player(&mut player, available_size);
//! ```
//!
//! # Feature Flags
//!
//! Decoders:
//! - `macos-native-video`: AVFoundation + VideoToolbox on macOS
//! - `ffmpeg` (on by default on Linux, macOS and Windows): demuxer, audio decoder and software video
//! - `windows-native-video`: Media Foundation + DXVA2 on Windows
//! - `hwmedia`: hardware decode through hwmedia (VA-API, NVDEC, VideoToolbox, D3D11)

#![deny(clippy::disallowed_methods)]

pub mod media;

#[cfg(any(target_os = "android", test))]
pub mod android_wgpu;

// Re-export main video types for convenience
pub use media::{
    AudioConfig, AudioHandle, AudioPlayer, AudioSamples, AudioState, AudioSync, CpuFrame,
    DecodedFrame, HwAccelType, PixelFormat, Plane, VideoControls, VideoControlsConfig,
    VideoControlsResponse, VideoDecoderBackend, VideoError, VideoFrame, VideoMetadata,
    VideoPlayerHandle, VideoState,
};

// VideoPlayer and SyncMetrics are only available on native platforms (not wasm32)
#[cfg(not(target_arch = "wasm32"))]
pub use media::{
    SyncMetrics, SyncMetricsSnapshot, VideoPlayer, VideoPlayerExt, VideoPlayerResponse,
    SYNC_DRIFT_THRESHOLD_MS,
};

#[cfg(any(target_os = "macos", target_os = "ios"))]
pub use media::{FfmpegDecoder, FfmpegDecoderBuilder, HwAccelConfig};

#[cfg(target_os = "android")]
pub use media::android_video::{
    android_zero_copy_snapshot, AndroidZeroCopySnapshot, ZeroCopyStatus,
};
#[cfg(target_os = "android")]
pub use media::AndroidVideoDecoder;

#[cfg(target_arch = "wasm32")]
pub use media::{HlsBufferInfo, HlsQualityLevel, WebVideoPlayer};
