//! lumina-video-core: Core video decode and zero-copy pipeline.
//!
//! This crate provides the egui-free foundation for hardware-accelerated video
//! playback. It contains:
//!
//! - Core types: [`video`], [`audio`], [`subtitles`]
//! - Platform decoders: macOS (AVFoundation), Linux (GStreamer), Android (ExoPlayer), Windows (Media Foundation)
//! - Zero-copy GPU import: `zero_copy`
//! - Threading primitives: [`frame_queue`], [`triple_buffer`], [`sync_metrics`]
//! - Network utilities: [`network`]
//!
//! This crate has **zero egui dependency**. It is consumed by:
//! - `lumina-video` (egui integration layer)
//! - `lumina-video-ios` (C FFI for iOS/Swift)

// === Universal modules (compile on all targets including wasm32) ===

#[cfg(any(target_os = "android", test))]
pub mod android_media;
pub mod audio;
pub mod audio_policy;
pub mod media_info;
pub mod subtitles;
pub mod video;

/// Internal bridge API — public only for cross-crate re-export by lumina-video.
/// NOT semver-stable. Do not depend on this module directly from external crates.
/// May change or be removed in any minor version.
#[doc(hidden)]
#[cfg(any(target_os = "macos", target_os = "linux", target_os = "android"))]
pub mod audio_ring_buffer;

// === Native-only modules (not available on wasm32) ===

pub mod frame_order;
#[cfg(not(target_arch = "wasm32"))]
pub mod frame_queue;
#[cfg(not(target_arch = "wasm32"))]
pub mod network;
#[cfg(not(target_arch = "wasm32"))]
pub mod player;
#[cfg(not(target_arch = "wasm32"))]
pub mod sync_metrics;
#[cfg(not(target_arch = "wasm32"))]
pub mod triple_buffer;

// === Platform decoders ===

#[cfg(any(target_os = "macos", target_os = "ios"))]
pub mod apple_media;
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub mod audio_decoder;
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub mod macos_video;
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub mod video_decoder;

#[cfg(all(not(target_arch = "wasm32"), feature = "hwmedia"))]
pub mod http_range;
#[cfg(all(not(target_arch = "wasm32"), feature = "hwmedia"))]
pub mod hwmedia_video;
#[cfg(all(not(target_arch = "wasm32"), feature = "hwmedia"))]
pub mod mkv;

#[cfg(all(target_os = "linux", feature = "gstreamer"))]
pub mod linux_media;
#[cfg(all(target_os = "linux", feature = "gstreamer"))]
pub mod linux_video;
#[cfg(all(target_os = "linux", feature = "gstreamer"))]
pub mod linux_video_gst;

#[cfg(target_os = "android")]
pub mod android_video;
#[cfg(target_os = "android")]
pub mod android_vulkan;
#[cfg(target_os = "android")]
pub mod ndk_image_reader;

#[cfg(all(target_os = "windows", feature = "windows-native-video"))]
pub mod windows_audio;
#[cfg(all(target_os = "windows", feature = "windows-native-video"))]
pub mod windows_media;
#[cfg(all(target_os = "windows", feature = "windows-native-video"))]
pub mod windows_video;

// === Zero-copy GPU import ===

#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "linux",
    target_os = "android",
    all(target_os = "windows", feature = "windows-native-video")
))]
pub mod zero_copy;

#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "linux",
    target_os = "android"
))]
pub mod gpu_video;

// === Vendored runtime (Linux only) ===

#[cfg(all(target_os = "linux", feature = "vendored-runtime"))]
pub mod vendored_runtime;
