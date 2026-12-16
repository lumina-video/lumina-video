//! lumina-video-core: Core video decode and zero-copy pipeline.
//!
//! This crate provides the egui-free foundation for hardware-accelerated video
//! playback. It contains:
//!
//! - Core types: [`video`], [`audio`], [`subtitles`]
//! - Platform decoders: FFmpeg on Linux, macOS and Windows (hardware decode through hwmedia when enabled), Media Foundation on Windows, ExoPlayer on Android, AVFoundation on iOS
//! - Zero-copy GPU import: `zero_copy`
//! - Threading primitives: [`frame_queue`], [`triple_buffer`], [`sync_metrics`]
//! - Network utilities: [`network`]
//!
//! This crate has **zero egui dependency**. It is consumed by:
//! - `lumina-video` (egui integration layer)
//! - `lumina-video-ios` (C FFI for iOS/Swift)

// === Universal modules (compile on all targets including wasm32) ===

pub mod abr;
#[cfg(any(target_os = "android", test))]
pub mod android_media;
pub mod annexb;
pub mod audio;
pub mod audio_passthrough;
pub mod audio_policy;
#[cfg(any(
    target_os = "macos",
    target_os = "android",
    target_os = "windows",
    all(target_os = "linux", feature = "device-audio")
))]
pub mod audio_output;
#[cfg(any(
    target_os = "macos",
    target_os = "android",
    target_os = "windows",
    all(target_os = "linux", feature = "device-audio")
))]
pub(crate) mod audio_pump;
pub mod colour;
pub mod colour_parse;
pub mod decode_path;
pub mod capabilities;
#[cfg(not(target_arch = "wasm32"))]
pub mod audio_buffer;
pub mod present_meter;
#[cfg(all(target_os = "linux", feature = "ffmpeg"))]
pub mod probe;
#[cfg(not(target_arch = "wasm32"))]
pub mod decode_attempts;
#[cfg(target_os = "linux")]
pub mod gpu_memory;
pub mod display_probe;
#[cfg(all(
    feature = "ffmpeg",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]
pub mod ffmpeg_media;
pub mod media_backend;
#[cfg(not(target_arch = "wasm32"))]
pub mod media_clock;
pub mod media_decoder;
pub mod media_info;
#[cfg(any(
    target_os = "macos",
    target_os = "linux",
    target_os = "android",
    target_os = "windows"
))]
pub mod packet_audio;
#[cfg(any(
    target_os = "macos",
    target_os = "linux",
    target_os = "android",
    target_os = "windows"
))]
pub mod packet_player;
pub mod playback_plan;
pub mod presented_pacing;
pub mod read_ahead;
#[cfg(any(
    target_os = "macos",
    target_os = "linux",
    target_os = "android",
    target_os = "windows"
))]
pub mod ring_feed;
pub mod subtitles;
pub mod tonemap;
pub mod video;

/// Internal bridge API — public only for cross-crate re-export by lumina-video.
/// NOT semver-stable. Do not depend on this module directly from external crates.
/// May change or be removed in any minor version.
#[doc(hidden)]
#[cfg(any(
    target_os = "macos",
    target_os = "linux",
    target_os = "android",
    target_os = "windows"
))]
pub mod audio_ring_buffer;

// === Native-only modules (not available on wasm32) ===

pub mod frame_order;
#[cfg(not(target_arch = "wasm32"))]
pub mod frame_queue;
pub mod frame_scheduler;
#[cfg(not(target_arch = "wasm32"))]
pub mod network;
#[cfg(not(target_arch = "wasm32"))]
pub mod player;
#[cfg(not(target_arch = "wasm32"))]
pub mod sync_metrics;
#[cfg(not(target_arch = "wasm32"))]
pub mod triple_buffer;

// === Platform decoders ===

#[cfg(target_os = "ios")]
pub mod apple_media;
#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "linux",
    target_os = "windows"
))]
pub mod audio_decoder;
#[cfg(target_os = "ios")]
pub mod macos_video;
#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "windows",
    target_os = "linux"
))]
pub mod video_decoder;

#[cfg(all(not(target_arch = "wasm32"), feature = "hwmedia"))]
pub mod hwmedia_video;

#[cfg(target_os = "linux")]
pub mod linux_video;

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

#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "linux",
    target_os = "android"
))]
pub mod hdr_surface;
