# Removing FFmpeg from macOS

Issue 1987. The goal is no FFmpeg dependency on any target, with playback no slower than today. FFmpeg stays compiled until the benchmark gate in this file passes.

## Inventory

Checked against origin/main (d477f5f). `ffmpeg-next` is declared in the workspace `Cargo.toml` and used only on macOS.

| Where | What it does | Replacement |
|---|---|---|
| `crates/lumina-video-core/Cargo.toml` and `crates/lumina-video/Cargo.toml`, `[target.'cfg(target_os = "macos")'.dependencies]` | declares `ffmpeg-next` | removed at the end |
| `crates/lumina-video-core/src/audio_decoder.rs` (macOS `real_impl`) | demux (any container FFmpeg knows), audio decode, resample to f32 stereo at the device rate, seek | `rust_audio.rs`: Symphonia demux and codecs, rubato resample |
| `crates/lumina-video-core/src/video_decoder.rs` (macOS `real_impl`, `FfmpegDecoder`) | MKV and WebM demux, video decode with a VideoToolbox hwaccel device, `sws_scale` to RGBA on the CPU, seek | `mkv_video.rs`: matroska demux, VTDecompressionSession for the packets |
| `crates/lumina-video-core/src/player.rs` `init_decoder` | picks `MacOSVideoDecoder` for AVFoundation containers, `FfmpegDecoder` for the rest and on failure | picks the Rust MKV decoder |
| `crates/lumina-video-core/src/frame_queue.rs` `AudioThread` (macOS) | runs `AudioDecoder` on a thread feeding the cpal ring buffer | unchanged, same `AudioDecoder` interface |
| `crates/lumina-video/build.rs` | warns when `SDKROOT` is unset (needed by ffmpeg-sys bindgen) | block removed |
| `scripts/setup-macos-ffmpeg.sh`, `vendor/README.md`, README, CONTRIBUTING | setup instructions | removed |
| `.github/workflows/ci.yml`, `release-macos.yml` | `brew install ffmpeg`, FFmpeg cache and `FFMPEG_PREFIX` | removed |
| `crates/lumina-video/src/lib.rs`, `media/mod.rs`, demo | re-export `FfmpegDecoder`, `FfmpegDecoderBuilder`, `HwAccelConfig` | kept as aliases until the gate, then removed |
| `docs/PLATFORMS.md`, `docs/AV-SYNC.md`, `AGENTS.md` | describe the `ffmpeg` feature | updated at the end |
| Windows CI (`vcpkg install ffmpeg`) | FFmpeg for a build that no longer uses it | removed at the end |

Linux uses GStreamer, Windows uses Media Foundation, Android uses ExoPlayer. None of them link FFmpeg. The test helpers under `crates/lumina-video-core/tests` call the `ffmpeg` command line to generate fixtures only. That is a tool on the developer machine, not a dependency.
