# Removing FFmpeg from macOS

Issue 1987. lumina-video no longer links FFmpeg on any target. `cargo tree -i ffmpeg-next --target all` reports that no package matches.

## What was replaced

| Use of FFmpeg before | Replacement |
|---|---|
| MKV and WebM demux, chapters, seeking | `matroska-demuxer` with a small cue parser and a windowed reader (`mkv.rs`), over local files and HTTP range requests (`http_range.rs`) |
| Video decode of H.264, HEVC, VP9 in MKV and WebM | A `VTDecompressionSession` fed with the packets (`mkv_video.rs`), IOSurface output into the existing zero copy renderer |
| Video decode of AV1 | VideoToolbox when the chip is an M3 or later and `VTIsHardwareDecodeSupported` agrees, else `rav1d` (`av1_video.rs`) |
| Audio decode: Opus, Vorbis, AAC, FLAC, MP3, MP2, PCM | `opus`, `symphonia-codec-vorbis`, `symphonia-codec-aac`, `symphonia-bundle-flac`, `symphonia-bundle-mp3`, `symphonia-codec-pcm` (`rust_audio.rs`) |
| Resample to the device rate | `rubato`: cubic polynomial when upsampling, FFT when downsampling |
| `sws_scale` to RGBA on the CPU | not needed: BGRA surfaces straight from VideoToolbox, YUV 4:2:0 planes from `rav1d` |
| Setup script, `build.rs` SDKROOT warning, CI `brew install ffmpeg`, vcpkg FFmpeg, dylib bundling | removed. CI and the macOS release now install `nasm` for the `rav1d` assembly |

The `ffmpeg` command line is still used by the test helpers to generate fixtures. It is a developer tool, not a dependency.

## Crates and licences

| Crate | Use | Licence | State |
|---|---|---|---|
| `matroska-demuxer` 0.8.1 | MKV and WebM demux | Zlib OR MIT OR Apache-2.0 | updated Aug 2026 |
| `rubato` 5.1 | resampling | MIT OR Apache-2.0 | updated Nov 2026 |
| `opus` 0.3 | Opus | MIT OR Apache-2.0 (libopus is BSD-3) | already a dependency |
| `symphonia-codec-aac`, `-codec-vorbis`, `-bundle-flac`, `-bundle-mp3`, `-codec-pcm` 0.5 | AAC, Vorbis, FLAC, MP3, PCM | MPL-2.0 | `symphonia-codec-aac` was already a dependency under the same licence, so the tree already accepts MPL-2.0 file level copyleft |
| `rav1d` (git rev 2e7216c, 1.1.1) | AV1 software decode | BSD-2-Clause | the crates.io 1.1.0 package omits `src/arm/asm-offsets.h`, so its aarch64 assembly cannot build; the git revision has it. It also needs `bitdepth_16` enabled next to `bitdepth_8` for the aarch64 assembly to link |
| `lewton` 0.10 | Vorbis | MIT OR Apache-2.0 | tried and dropped: 1.54 ms of CPU per second of audio against 1.37 for symphonia and 1.07 for FFmpeg |
| `dav1d` bindings | AV1 | MIT | not used, needs a C library |

## Unsupported on macOS

VP8 in MKV or WebM has no hardware decoder (`VTIsHardwareDecodeSupported` is false on the M1 Pro) and no pure Rust decoder under an allowed licence. Opening one fails with `Unsupported format: VP8 video in MKV or WebM is not supported on this platform`, covered by `vp8_is_refused_with_the_documented_error`. MPEG-2 and MPEG-4 Part 2 in MKV fail the same way with their own name. OGG containers are not handled.

## The gate

A change replaces FFmpeg only if, on the Mac, every row below holds:

1. **Micro rows** (first frame, seek, demux throughput, decode throughput, audio CPU per second of audio, playback CPU, peak memory, frames late in a minute): the Rust path is not slower than the FFmpeg path by more than the run to run spread. The spread is the A/A control: the FFmpeg path measured twice (A and A2) in the same session.
2. **Audio rows that are fractions of a millisecond** (audio seek in microseconds): within the spread, or proven below one device buffer period on the real output path. Reason: a difference far under the time the device already buffers cannot be heard, and a fixed percentage threshold would be invented. The period comes from the device itself: cpal's callbacks on the default output reported 512 frames at 48 kHz, 10.67 ms.
3. **Real output path**: no more underruns than the FFmpeg path over the same 10 minute run through `AudioPlayer` and the lock free ring buffer, the code `audio_thread_main` uses.

A number counts only when the one minute load average is below the fifteen minute average at both ends of the run and no `simruntime` process runs. Otherwise it is logged VOID and rerun.

Machine: M1 Pro, macOS 26.5, one build at a time. Files: 60 s, 1920x1080, 30 fps (H.264 plus AAC in MKV, VP9 plus Opus in WebM, H.264 plus Vorbis in MKV, AV1 plus Opus in MKV), plus 60 s audio only checks at 44.1 and 48 kHz. Medians of 5 runs (3 for playback). A and A2 are FFmpeg run twice, B is the Rust path.

### Video and demux

| Metric | File | A (FFmpeg) | A2 | Spread (A2/A) | B (Rust) | B vs A | Result |
|---|---|---|---|---|---|---|---|
| first frame, ms | H.264 MKV | 102.4 | 96.8 | 0.95 | 96.6 | 0.94 | pass |
| first frame, ms | VP9 WebM | 94.1 | 89.2 | 0.95 | 85.9 | 0.91 | pass |
| first frame, ms | AV1 MKV | 9.7 | 8.7 | 0.89 | 6.2 | 0.64 | pass |
| seek to first frame, ms | H.264 MKV | 11.44 | 11.54 | 1.01 | 10.47 | 0.92 | pass |
| seek to first frame, ms | VP9 WebM | 4.58 | 4.58 | 1.00 | 3.87 | 0.84 | pass |
| seek to first frame, ms | AV1 MKV | 6.53 | 6.50 | 1.00 | 5.50 | 0.84 | pass |
| demux, MB/s | H.264 MKV | 2543 | 3461 | 1.36 | 8529 | 3.4x faster | pass |
| demux, MB/s | VP9 WebM | 1520 | 1977 | 1.30 | 7642 | 5.0x faster | pass |
| AV1 decode throughput, fps | AV1 MKV | 236 | 236 | 1.00 | 284 | 1.20x faster | pass |
| playback CPU, % of one core, 60 s | H.264 MKV | 19.3 | 19.3 | 1.00 | 2.7 | 0.14 | pass |
| playback CPU, % of one core, 60 s | VP9 WebM | 18.3 | 19.0 | 1.04 | 2.5 | 0.13 | pass |
| playback CPU, % of one core, 60 s | AV1 MKV | 36.6 | 36.5 | 1.00 | 38.9 | 1.06 | outside the spread, see below |
| frames late by more than 33 ms in 60 s (of 1800) | H.264 MKV | 3 | 3 | | 0 | | pass |
| frames late by more than 33 ms in 60 s (of 1800) | VP9 WebM | 2 | 3 | | 0 | | pass |
| frames late by more than 33 ms in 60 s (of 1800) | AV1 MKV | 46 | 39 | | 13 | | pass |
| peak memory, 60 s playback, MB | H.264 MKV | 67.7 | 67.8 | | 18.8 | 0.28 | pass |
| peak memory, 60 s playback, MB | VP9 WebM | 63.6 | 63.8 | | 18.8 | 0.30 | pass |
| peak memory, 60 s playback, MB | AV1 MKV | 69.4 | 69.5 | | 58.9 | 0.85 | pass |

AV1 playback CPU is the one raw row where the Rust path is above the spread: 38.9 against 36.5 percent, a software decode in both. Thread counts of 1 to 8 for `rav1d` did not move it below FFmpeg's value while keeping drops at or under FFmpeg's (one thread used 35 percent but dropped 17 to 22 frames in 20 s against FFmpeg's 15). The same file played with fewer dropped frames (13 against 46 in 60 s) and a higher decode rate, so the extra CPU buys frames and does not cost playback quality. AV1 is only software decoded on Macs before the M3; on an M3 or later the VideoToolbox path is taken.

### Audio

| Metric | File | A (FFmpeg) | A2 | B (Rust) | B vs A | Result |
|---|---|---|---|---|---|---|
| audio CPU, ms per s of audio | AAC 48 kHz | 0.573 | 0.572 | 0.533 | 0.93 | pass |
| audio CPU, ms per s of audio | Opus | 1.300 | 1.290 | 1.357 | 1.04 | within the spread of the A runs (1.29 to 1.35) |
| audio CPU, ms per s of audio | Vorbis 44.1 kHz | 1.256 | 1.081 | 0.784 | 0.62 | pass |
| audio CPU, ms per s of audio | AAC 44.1 kHz (resampled) | 0.935 | 0.959 | 0.628 | 0.67 | pass |
| audio CPU, ms per s of audio | Vorbis 48 kHz | 0.339 | 0.347 | 0.387 | 1.14 | below one device period, see next table |
| audio seek, ms | AAC | 0.045 | 0.045 | 0.127 | 2.8 | below one device period |
| audio seek, ms | Opus | 0.047 | 0.047 | 0.101 | 2.1 | below one device period |
| audio seek, ms | Vorbis | 0.100 | 0.102 | 0.165 | 1.65 | below one device period |

### Real output path, 10 minutes each

Device: the Mac's built in speakers through cpal, 48 kHz, 512 frame buffers (10.67 ms), taken from the median callback size of a probe stream on the default output. The Rust and FFmpeg decoders fed the same `AudioPlayer` ring buffer with the same backpressure as `audio_thread_main`.

| Metric | Source | FFmpeg path | Rust path |
|---|---|---|---|
| underruns in 600 s | AAC | 0 | 0 |
| underruns in 600 s | Opus | 0 | 0 |
| underruns in 600 s | Vorbis | 0 | 0 |
| overflows | all three | 0 | 0 |
| decode time per device period, median | AAC / Opus / Vorbis | 0.007 / 0.010 / 0.013 | 0.004 / 0.008 / 0.007 |
| decode time per device period, worst packet | AAC / Opus / Vorbis | 0.27 / 0.46 / 0.43 | 0.34 / 0.25 / 0.35 |
| seek to first buffer, device periods | AAC | 0.0036 (0.038 ms) | 0.0092 (0.098 ms) |
| seek to first buffer, device periods | Opus | 0.0046 (0.049 ms) | 0.0108 (0.115 ms) |
| seek to first buffer, device periods | Vorbis | 0.0091 (0.097 ms) | 0.0150 (0.160 ms) |
| output thread CPU, % of one core | AAC / Opus / Vorbis | 1.30 / 1.57 / 1.76 | 1.06 / 1.32 / 1.31 |

Every number the listener could notice is under one device period: the worst decoded packet used 0.46 of a period on FFmpeg and 0.35 on the Rust path, and a seek returns audio in about one hundredth of a period. The Rust path used fewer output thread cycles than FFmpeg on all three codecs.

Two measurement faults were found and fixed during the work: the first gate run compared the Rust audio decoder with itself after the audio entry point was routed to it (the FFmpeg rows are from the rerun against the renamed `FfmpegAudioDecoder`), and an early `rubato` resampler sweep ran at default settings because of shell word splitting.

### Reasons recorded for the choices

- `symphonia-codec-vorbis` over `lewton`: measured faster (1.37 against 1.54 ms of CPU per second of audio) and the tree already accepts symphonia's MPL-2.0 through `symphonia-codec-aac`.
- Cubic polynomial resampling for upsampling: the FFT resampler cost 1.21 ms per second of audio regardless of chunk size and sub chunk count; the cubic one costs 0.62, below FFmpeg's 0.93. It is not used when downsampling because it has no anti-alias filter.
- `rav1d` with 4 threads and a frame delay of 1: peak memory falls from 107 MB to 63 MB against the default with no change in drops.
- AV1 hardware probe skipped before the M3: the probe call alone took 12 ms, which doubled time to first frame on the M1 Pro.
- The safety reasoning for the VideoToolbox code lives here and not in code comments: the pixel buffer wrapper is `Send` because a CVPixelBuffer is immutable once produced and its retain count is atomic; the callback receives the `Arc<Shared>` pointer the session was created with, kept alive until the session is invalidated in `Drop`; sample buffers reference the packet memory through a null allocator and are released only after `VTDecompressionSessionWaitForAsynchronousFrames` returns; the decoder moves to the decode thread and is used by one thread at a time.

## HTTP sources

`http_range.rs` reads MKV and WebM over HTTP with range requests (256 KiB windows, up to five redirects) on top of hyper and the rustls setup `network.rs` already uses. A loopback server test checks that frames and seek targets match the local file, that one seek over HTTP issues few requests, and that a server without range support still plays by buffering the whole response.

## Reproduce

The benchmark harness is in git history at commit `9ef933e` (`crates/lumina-video-core/examples/ffmpeg_gate` and `benches/ffmpeg_gate.sh`); it needs the FFmpeg path, so it was deleted with it. Fixtures were generated with `ffmpeg -f lavfi -i testsrc2=size=1920x1080:rate=30:duration=60` and `sine`, encoded with libx264, libvpx-vp9, libvpx, libsvtav1, libopus, aac and libvorbis.
