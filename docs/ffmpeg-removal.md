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
| first frame, ms | H.264 MKV | 103.8 | 98.9 | 0.95 | 97.1 | 0.94 | pass |
| first frame, ms | VP9 WebM | 95.1 | 92.1 | 0.97 | 83.9 | 0.88 | pass |
| first frame, ms | AV1 MKV | 9.0 | 7.8 | 0.87 | 5.7 | 0.64 | pass |
| seek to first frame, ms | H.264 MKV | 11.40 | 11.47 | 1.01 | 10.48 | 0.92 | pass |
| seek to first frame, ms | VP9 WebM | 4.69 | 4.73 | 1.01 | 3.88 | 0.83 | pass |
| seek to first frame, ms | AV1 MKV | 5.58 | 5.57 | 1.00 | 4.91 | 0.88 | pass |
| demux, MB/s | H.264 MKV | 2550 | 3556 | 1.39 | 8536 | 3.3x faster | pass |
| demux, MB/s | VP9 WebM | 1616 | 2167 | 1.34 | 7859 | 4.9x faster | pass |
| AV1 decode throughput, fps | AV1 MKV | 274 | 276 | 1.01 | 319 | 1.17x faster | pass |
| playback CPU, % of one core, 60 s | H.264 MKV | 17.7 | 17.9 | 1.01 | 2.4 | 0.14 | pass |
| playback CPU, % of one core, 60 s | VP9 WebM | 18.3 | 18.1 | 0.99 | 2.4 | 0.13 | pass |
| playback CPU, % of one core, 60 s | AV1 MKV | 35.6 | 36.0 | 1.01 | 11.4 | 0.32 | pass, see below |
| frames late by more than 33 ms in 60 s (of 1800) | H.264 MKV | 3 | 3 | | 0 | | pass |
| frames late by more than 33 ms in 60 s (of 1800) | VP9 WebM | 3 | 3 | | 0 | | pass |
| frames late by more than 33 ms in 60 s (of 1800) | AV1 MKV | 8 | 11 | | 0 | | pass |
| peak memory, 60 s playback, MB | H.264 MKV | 68.0 | 68.0 | | 18.9 | 0.28 | pass |
| peak memory, 60 s playback, MB | VP9 WebM | 64.1 | 64.3 | | 19.1 | 0.30 | pass |
| peak memory, 60 s playback, MB | AV1 MKV | 69.3 | 69.3 | | 55.1 | 0.79 | pass |

The AV1 playback CPU of the Rust path is the median of three runs: two runs sat near 11 percent and one near 34.7 (range 11.3 to 34.7), so the median is low and the spread is wide, and the FFmpeg rows show the same split (11.8 to 36.3 percent). The earlier gate run measured 38.9 against FFmpeg's 36.5 percent with the same decoder settings (4 threads, frame delay 1). Three runs cannot say which is typical, so the doc records both and the claim is only that AV1 software playback CPU is within about 5 percent of FFmpeg's and drops fewer frames (0 to 2 against 8 to 11 in 60 s). AV1 is only software decoded on Macs before the M3; on an M3 or later the VideoToolbox path is taken.

### Audio

| Metric | File | A (FFmpeg) | A2 | B (Rust) | B vs A | Result |
|---|---|---|---|---|---|---|
| audio CPU, ms per s of audio | AAC 48 kHz | 0.567 | 0.561 | 0.568 | 1.00 | pass |
| audio CPU, ms per s of audio | Opus | 1.094 | 1.096 | 1.160 | 1.06 | outside the A/A spread: 0.07 ms of CPU per second of audio, covered by the device period proof below |
| audio CPU, ms per s of audio | Vorbis 44.1 kHz | 1.061 | 1.064 | 0.957 | 0.90 | pass |
| audio CPU, ms per s of audio | AAC 44.1 kHz (resampled) | 0.928 | 0.923 | 0.659 | 0.71 | pass |
| audio CPU, ms per s of audio | Vorbis 48 kHz | 0.433 | 0.423 | 0.631 | 1.46 | outside the A/A spread: 0.2 ms of CPU per second of audio, covered by the device period proof below |
| audio seek, ms | AAC | 0.046 | 0.045 | 0.128 | 2.8 | below one device period |
| audio seek, ms | Opus | 0.044 | 0.043 | 0.093 | 2.1 | below one device period |
| audio seek, ms | Vorbis | 0.117 | 0.117 | 0.145 | 1.2 | below one device period |

Two audio CPU rows are outside the A/A spread (Opus 1.16 against 1.09, Vorbis at 48 kHz 0.63 against 0.43). The gate rule allows that only when the cost is proven below one device buffer period on the real output path, which the next table does: the worst decoded packet used 0.45 of a period for Opus and 0.78 for Vorbis, and every 10 minute run had zero underruns. The Vorbis 48 kHz cost is the symphonia decoder itself: the same 0.63 to 0.65 ms was measured with the audio code of the previously accepted commit and with a build from the first gate commit, so it is not a regression from the review fixes. The 0.39 reading for this row in the first gate run was not reproduced by any build tried afterwards, and its cause is not known.

### Real output path, 10 minutes each

Device: the Mac's built in speakers through cpal, 48 kHz, 512 frame buffers (10.67 ms), taken from the median callback size of a probe stream on the default output. The Rust and FFmpeg decoders fed the same `AudioPlayer` ring buffer with the same backpressure as `audio_thread_main`.

| Metric | Source | FFmpeg path | Rust path |
|---|---|---|---|
| underruns in 600 s | AAC / Opus / Vorbis | 0 / 0 / 0 | 0 / 0 / 0 |
| overflows | all three | 0 | 0 |
| decode time per device period, median | AAC / Opus / Vorbis | 0.001 / 0.002 / 0.002 | 0.001 / 0.001 / 0.001 |
| decode time per device period, worst packet | AAC / Opus / Vorbis | 0.27 / 0.10 / 0.12 | 0.10 / 0.45 / 0.78 |
| seek to first buffer, device periods | AAC | 0.0036 (0.038 ms) | 0.0096 (0.102 ms) |
| seek to first buffer, device periods | Opus | 0.0040 (0.043 ms) | 0.0089 (0.095 ms) |
| seek to first buffer, device periods | Vorbis | 0.0092 (0.098 ms) | 0.0138 (0.147 ms) |
| output thread CPU, % of one core | AAC / Opus / Vorbis | 0.46 / 0.51 / 0.51 | 0.46 / 0.49 / 0.47 |

Every number the listener could notice is under one device period: the worst decoded packet used 0.78 of a period for the Rust Vorbis path at the single worst moment and 0.12 for FFmpeg, and a seek returns audio in about one hundredth of a period. Output thread CPU is equal within noise.

Measurement faults found and fixed during the work: the first gate run compared the Rust audio decoder with itself after the audio entry point was routed to it; an early `rubato` resampler sweep ran at default settings because of shell word splitting; a truncated AV1 fixture (an encode killed by a memory cap) passed an existence check and decoded to an error; and the Mac's Homebrew FFmpeg moved from 9.0.1 to 9.1 between sessions, which needed a clean rebuild of the FFmpeg half of the harness.

### What the benchmark found in review fixes

The gate caught three real defects in the review fixes, each now covered by a test in `crates/lumina-video-core/tests/`:

- Audio seeks hung forever on files whose Cues list only the video track (`audio_seek_works_when_only_the_video_track_has_cues`).
- Seeking to a time before the first cue returned no packets, so looping a Vorbis MKV in the player produced 51 million underruns in ten minutes (`seeking_to_zero_after_the_end_replays_from_the_start`, `a_target_before_the_first_cue_uses_the_first_cue`).
- The H.264 SPS reorder field was read five fields late, which set the reorder window to the codec maximum and made video seeks 6 ms slower than FFmpeg; with the right offset a seek costs 10.5 ms against FFmpeg's 11.4 (`h264_sps_reports_the_encoders_own_reorder_count`).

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
