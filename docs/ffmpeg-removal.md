# Removing FFmpeg from macOS

Issue 1987. The goal is no FFmpeg dependency on any target, with playback no slower than today. FFmpeg stays compiled until every row of the gate below passes, so this branch adds the Rust path next to it and removes nothing.

## Inventory

Checked against origin/main (d477f5f). `ffmpeg-next` is declared in the workspace `Cargo.toml` and used only on macOS.

| Where | What it does | Replacement |
|---|---|---|
| `crates/lumina-video-core/Cargo.toml` and `crates/lumina-video/Cargo.toml`, macOS target dependencies | declares `ffmpeg-next` | removed once the gate passes |
| `crates/lumina-video-core/src/audio_decoder.rs` (macOS `real_impl`) | demux, audio decode, resample to f32 stereo at the device rate, seek | `rust_audio.rs`: matroska demux, Opus, Vorbis and AAC decode, rubato resample |
| `crates/lumina-video-core/src/video_decoder.rs` (macOS `real_impl`, `FfmpegDecoder`) | MKV and WebM demux, video decode with a VideoToolbox hwaccel device, `sws_scale` to RGBA on the CPU, seek | `mkv_video.rs`: matroska demux and a VTDecompressionSession fed with the packets, IOSurface output |
| `crates/lumina-video-core/src/player.rs` `init_decoder` | picks `MacOSVideoDecoder` for AVFoundation containers, `FfmpegDecoder` for the rest and on failure | not switched yet |
| `crates/lumina-video-core/src/frame_queue.rs` `AudioThread` (macOS) | runs `AudioDecoder` on a thread feeding the cpal ring buffer | unchanged, same interface |
| `crates/lumina-video/build.rs` | warns when `SDKROOT` is unset (needed by ffmpeg-sys bindgen) | removed with the dependency |
| `scripts/setup-macos-ffmpeg.sh`, `vendor/README.md`, README, CONTRIBUTING | setup instructions | removed with the dependency |
| `.github/workflows/ci.yml`, `release-macos.yml` | `brew install ffmpeg`, FFmpeg cache, `FFMPEG_PREFIX`, Windows `vcpkg install ffmpeg` | removed with the dependency |
| `crates/lumina-video/src/lib.rs`, `media/mod.rs`, demo | re-export `FfmpegDecoder`, `FfmpegDecoderBuilder`, `HwAccelConfig` | removed with the dependency |
| `docs/PLATFORMS.md`, `docs/AV-SYNC.md`, `AGENTS.md` | describe the `ffmpeg` feature | updated with the removal |

Linux uses GStreamer, Windows uses Media Foundation, Android uses ExoPlayer. None of them link FFmpeg. The test helpers under `crates/lumina-video-core/tests` call the `ffmpeg` command line to generate fixtures only. That is a tool on the developer machine, not a dependency.

## Crates chosen

Read from the crate sources in the registry, not by name.

| Crate | Use | Licence | Maintenance | Verdict |
|---|---|---|---|---|
| `matroska-demuxer` 0.8.1 | MKV and WebM demux of every track, chapters, cue seeking | Zlib OR MIT OR Apache-2.0 | updated Aug 2026 | used. Its cue seek needs a workaround: it reads cues only when the SeekHead lists them and its own narrow phase walks every block, so `mkv.rs` parses Cues itself and redirects the demuxer to the cue cluster (about 0.3 ms per seek on 60 s files) |
| `symphonia-format-mkv` 0.5.5 | Matroska demux | MPL-2.0 | stable, no release since 2024 | rejected: MPL-2.0 is outside the allowed licences, and it drops video tracks |
| `symphonia-codec-aac` 0.5.5 | AAC-LC decode | MPL-2.0 | stable | already a dependency of this repo for MoQ audio, reused as is |
| `opus` 0.3.1 | Opus decode | MIT OR Apache-2.0 | already a dependency, links libopus (BSD-3) | used |
| `lewton` 0.10.2 | Vorbis decode | MIT OR Apache-2.0 | no release since 2021, pure Rust | used. 1.6 times the CPU of FFmpeg's libvorbis decoder |
| `symphonia-codec-vorbis` 0.5.5 | Vorbis decode | MPL-2.0 | stable | rejected on licence |
| `rubato` 5.1.0 | resampling (FFT) | MIT OR Apache-2.0 | updated Nov 2026 | used |
| `mp4parse` 0.17 | MP4 | MPL-2.0 | last release 2023 | not needed: AVFoundation opens MP4 |
| `dav1d` 0.12.1 | AV1 | MIT (binding), dav1d is BSD-2 | updated Nov 2026 | not adopted: needs a C library |
| `rav1d` 1.1.0 | AV1, Rust port of dav1d | BSD-2-Clause | last release May 2025 | not adopted, see the gate |

Video decode uses VideoToolbox through `mkv_video.rs` (raw `VTDecompressionSession`, frames come out as BGRA IOSurfaces so the existing zero copy renderer takes them without a CPU copy). `VTIsHardwareDecodeSupported` on the M1 Pro (macOS 26.5) returns true for H.264, HEVC and VP9, false for AV1 and VP8.

## Codec coverage on the Mac

| Container and codec | Rust path | Result |
|---|---|---|
| MKV or WebM with H.264, HEVC or VP9 | VideoToolbox | works, measured below |
| MKV or WebM with VP8 | none | no hardware decoder and no pure Rust VP8 decoder in the allowed licences. Unsupported without FFmpeg |
| MKV with AV1 | none | M1 has no AV1 hardware decoder. `rav1d` is a software decoder with no benchmark against FFmpeg's libdav1d here. Unsupported without FFmpeg until measured |
| Opus, Vorbis, AAC audio in MKV or WebM | symphonia, opus, lewton | works |
| FLAC, MP3, PCM audio in MKV | not wired | FFmpeg path only |
| MKV and WebM over http | not wired | the Rust demuxer reads local files only. FFmpeg opens network sources today |

## Performance gate

Binary: `crates/lumina-video-core/examples/ffmpeg_gate` built with `--release`, driven by `benches/ffmpeg_gate.sh`. Machine: M1 Pro, macOS 26.5, one build at a time. A number is kept only when the one minute load average is below the fifteen minute average and no `simruntime` process runs, checked before and after the run; otherwise it is logged as VOID and rerun. Files: 60 s, 1920x1080, 30 fps (H.264 plus AAC in MKV, VP9 plus Opus in WebM, VP8 plus Vorbis in WebM), generated with ffmpeg 7.1 on the primary desktop.

Each cell is the median of 5 runs (3 for playback). `A` and `A2` are the FFmpeg path run twice, which gives the run to run spread. `B` is the Rust path. Ratios are `B / A`; the spread is `A2 / A` and the min to max range inside the 5 runs.

| Metric | File | A (FFmpeg) | A2 (FFmpeg again) | B (Rust) | B vs A | Gate |
|---|---|---|---|---|---|---|
| first frame, ms | H.264 MKV | 99.9 (96-114) | 95.7 | 92.0 | 0.92 | pass |
| first frame, ms | VP9 WebM | 92.0 (89-179) | 92.9 | 83.3 | 0.91 | pass |
| open only, ms | H.264 MKV | 5.5 | 5.3 | 68.1 | 12.4 | fail, but included in the first frame row |
| demux throughput, MB/s | H.264 MKV | 3515 | 3586 | 8700 | 2.5 faster | pass |
| demux throughput, MB/s | VP9 WebM | 1927 | 1974 | 7801 | 4.0 faster | pass |
| seek to first frame, ms | H.264 MKV | 11.4 | 11.5 | 10.5 | 0.92 | pass |
| seek to first frame, ms | VP9 WebM | 4.55 | 4.57 | 3.87 | 0.85 | pass |
| audio seek, ms | H.264 MKV (AAC) | 0.045 | 0.045 | 0.115 | 2.6 | fail (spread 1.0) |
| audio seek, ms | VP9 WebM (Opus) | 0.046 | 0.047 | 0.100 | 2.2 | fail (spread 1.0) |
| audio CPU, ms per s of audio | AAC | 0.578 | 0.575 | 0.530 | 0.92 | pass |
| audio CPU, ms per s of audio | Opus | 1.292 | 1.324 | 1.338 | 1.04 | within the 1.03 spread plus noise: marginal |
| audio CPU, ms per s of audio | Vorbis | 0.955 | 0.962 | 1.510 | 1.58 | fail |
| playback CPU, percent of one core, 60 s | H.264 MKV | 19.4 | 19.1 | 2.7 | 0.14 | pass |
| playback CPU, percent | VP9 WebM | 18.7 | 19.2 | 2.4 | 0.13 | pass |
| frames late by more than 33 ms in 60 s of 1800 | H.264 MKV | 3 | 3 | 0 | | pass |
| frames late by more than 33 ms in 60 s of 1800 | VP9 WebM | 3 | 2 | 0 | | pass |
| peak memory, 20 s playback | H.264 MKV | 67 MB | | 18 MB | 0.27 | pass (single run) |

The Rust path wins on video: it hands VideoToolbox frames straight to the GPU where FFmpeg downloads them and converts with `sws_scale`. It loses on three audio items and on the fixed cost of opening a file (the 65 ms is VTDecompressionSession creation, measured by timing the call).

Audio seek is an absolute 0.1 ms against 0.045 ms, far under one frame, but the rule is no slower beyond the spread, so it counts as a failure. Vorbis decode through `lewton` is 1.58 times slower than FFmpeg's decoder; the only pure Rust alternative, `symphonia-codec-vorbis`, is MPL-2.0.

## Status

The gate does not pass, so nothing is deleted:

- VP8 and AV1 have no hardware decoder on this Mac and no allowed pure Rust decoder that was measured, so they cannot be served without FFmpeg.
- Vorbis audio CPU and audio seek time exceed the spread.
- The Rust path covers local files only.

The decision whether to accept these losses and remove FFmpeg anyway belongs to the project owner. The Rust path is not wired into `player.rs`, so playback behaviour is unchanged.

## Reproduce

```bash
rsync -az --exclude target --exclude .git ./ mac:git/<dir>/
ssh mac 'cd ~/git/<dir> && cargo build --release -p lumina-video-core --example ffmpeg_gate'
ssh mac 'cd ~/git/<dir> && bash crates/lumina-video-core/benches/ffmpeg_gate.sh'
```

Fixtures are made with `ffmpeg -f lavfi -i testsrc2=size=1920x1080:rate=30:duration=60` and `sine`, encoded with libx264, libvpx-vp9 and libvpx, libopus, aac and libvorbis.
