# FFmpeg as the software fallback and the universal demuxer

Status: decision record, slice 1 of the FFmpeg migration. Slices 2 to 8 implemented it; the results are in sections 11 to 19.

Facts below were read from origin/main at 34ce31c, from the published crates, and from this machine. Anything not read or measured is listed under Unknowns.

## Contents

1. Decision
2. What GStreamer gives on Linux today and what replaces it
3. The FFmpeg binding crate
4. Licensing and distribution
5. Build and CI per platform
6. Platform matrix
7. Run time fallback state machine and the host API
8. Performance gate
9. Slice plan
10. Unknowns

## 1. Decision

1. Hardware decode stays the first choice. The platform decoder is picked by a capability query for the actual codec, profile, bit depth and size.
2. FFmpeg (libavformat, libavcodec, libswresample, libswscale) is the one software fallback. It is also the universal demuxer and the audio decoder on Linux, macOS and Windows, because hardware audio decode is rare and the container list must not depend on the platform.
3. GStreamer is removed from the repo: the crates, the Linux backend, the vendored runtime, the build script bundling, the MoQ decoder pipeline, the split A/V HLS test and the docs.
4. The binding is `ffmpeg-next`, already in use, pinned. Reasons in section 3.
5. We never ship a GPL or nonfree FFmpeg. Our own FFmpeg builds are LGPL 2.1 or later only.
6. Android keeps ExoPlayer and MediaCodec only. iOS keeps AVFoundation only for now.
7. The host app can always read which path is active and why.

## 2. What GStreamer gives on Linux today and what replaces it

Files that use GStreamer on origin/main: `crates/lumina-video-core/src/zero_copy.rs` (6553 lines), `linux_video.rs` (2672), `linux_video_gst.rs` (1500), `linux_media.rs` (444), `vendored_runtime.rs` (228), `crates/lumina-video/build.rs` (228), `crates/lumina-video/src/media/moq_decoder.rs` (4808, of which the GStreamer decoder starts near line 3950), `crates/lumina-video-core/tests/split_av_hls.rs`. The target dependency is declared in `crates/lumina-video-core/Cargo.toml` and `crates/lumina-video/Cargo.toml` (gstreamer, gstreamer-app, gstreamer-video, gstreamer-allocators). Packaging that names it: `.github/workflows/ci.yml`, `release-linux.yml`, `package-gstreamer.yml`, `links.yml`, `flake.nix`, `flatpak/io.github.lumina_video.Demo.yml`, `README.md`, `vendor/README.md`, `docs/PLATFORMS.md`, `crates/lumina-video/src/lib.rs`, `media/mod.rs`.

| Feature | Today (GStreamer) | Replacement | Gap |
|---|---|---|---|
| Demux and container support | `uridecodebin` in `linux_video.rs` | libavformat: MP4, MKV, WebM, TS, Ogg and the rest from one code path | None for containers. Network protocol support depends on how our FFmpeg is configured (https needs TLS, see section 4). |
| Video decode, hardware | `vapostproc` after the VA decoders, `nvh264dec` seen in the zero copy probe | hwmedia (`HwmediaDecoder`, PR 77) on VA-API and NVDEC, chosen by `hwmedia::backend().capabilities()` | Depends on PR 77 landing. hwmedia 0.1.0 is published and does not demux or software decode, so FFmpeg supplies the packets. |
| Video decode, software | `avdec_*` through gst-libav, `videoconvert` | libavcodec software decoders (H.264, VP8, VP9, AV1 through dav1d or the native AV1 decoder, MPEG), then `swscale` or a GPU upload of the planar frame | Today the CPU path converts to NV12 or RGBA on the CPU. Uploading planar YUV and converting on the GPU is a follow up, not required for parity. |
| HLS adaptive | `hlsdemux` plus `pin_variant_bitrate` in `linux_media.rs` | libavformat HLS demuxer. Variants appear as programs, one per variant, with `AVProgram` metadata. Pinning a variant means selecting the program, or opening the variant playlist. | libavformat does not switch variants by bandwidth on its own. It plays the program the caller picks. Automatic adaptive switching must be written by us (measure throughput, reopen at the same timestamp) or a fixed program is used. This is a real gap and the largest risk in the Linux switch. |
| DASH | not supported today | libavformat DASH demuxer | New capability, not a regression. |
| Audio tracks | `StreamCollection` in `linux_media.rs` | `AVStream` list with language and title metadata and disposition flags (forced, default) | None. |
| Subtitle tracks | text sink in `attach_text_sink` | libavcodec subtitle decoders (text and ASS to cues, bitmap flagged and refused for selection as on Android) | None expected. |
| Chapters | `TocEntry` in `collect_chapters` | `AVFormatContext.chapters` | None. |
| Speed | pipeline seek with a rate in `set_speed` | the master clock runs at the rate, audio is resampled with swresample (or a time stretch) so pitch is kept, video frames are dropped or held by the clock | Pitch preserving audio at 0.25 to 4.0 needs a time stretch filter (`atempo` in libavfilter, which is not in the minimal build) or a small in house stretcher. Plain resampling changes pitch. |
| Seek | pipeline flush seek | `av_seek_frame` or `avformat_seek_file`, flush the codec, drop frames before the target | Accurate seek needs decode and discard to the target. |
| DMABuf zero copy | `vapostproc` output as DMABuf, imported by `zero_copy.rs` through Vulkan external memory | the same importer, fed from (a) hwmedia VA-API frames, or (b) FFmpeg hwaccel frames (`AV_PIX_FMT_VAAPI`) exported with `av_hwframe_map` to `AV_PIX_FMT_DRM_PRIME` | The importer in `zero_copy.rs` takes DMABuf plane descriptors, so it is reusable. About 6500 lines, most of it Vulkan import and tests that do not mention GStreamer types; the part that does (buffer and caps extraction) is what changes. Option (b) is only needed if hwmedia lacks a codec FFmpeg can do through VA-API. |
| MoQ decoder | `MoqGStreamerDecoder` in `moq_decoder.rs`: `appsrc`, `h264parse`, `vaH264Dec` or `avdec_h264`, `appsink`; codecs H264, H265 | no demuxer needed (MoQ delivers NAL units). Feed them to hwmedia, or to a libavcodec decoder opened by codec id, with the parser (`av_parser`) for framing. | Frames arrive as bare NAL units with a microsecond timestamp, so the FFmpeg path uses `avcodec_send_packet` directly. Low latency flags (`AV_CODEC_FLAG_LOW_DELAY`, no frame threading) are needed. |
| Audio output | GStreamer pipeline audio, `handles_audio_internally` true | the existing cpal output path and `audio_ring_buffer` already used on macOS | The Linux player must start a separate audio thread, as macOS does for FFmpeg audio. |
| Vendored runtime | `vendored_runtime.rs`, `build.rs` download of a GStreamer bundle (minimum 100 MB check) | none: removed. Our LGPL FFmpeg shared libraries ship next to the binary where we ship binaries. | The `vendored-runtime` feature goes away. This is a breaking change for hosts that set it. |

Reusable as is: the `VideoDecoderBackend` trait (`video.rs`, with `media_info`, `select_audio_track`, `select_variant`, `set_speed` already defaulted), `MediaInfoHandle`, `audio_decoder.rs` (526 lines, resample and downmix with ffmpeg-next), `video_decoder.rs` (929 lines, software and hwaccel decode on macOS), the `media_info`, `hls_offset`, `hls_variants` and `macos_media_info` tests, and the generated fixtures.

## 3. The FFmpeg binding crate

Read from crates.io and the published sources on the day of writing.

| Crate | Version | Supported FFmpeg | Last update | Downloads | Build story |
|---|---|---|---|---|---|
| `ffmpeg-next` with `ffmpeg-sys-next` | 9.1.0 and 9.1.1 | crate major and minor track FFmpeg; cfg flags `ffmpeg_3_0` upward are probed at build time, so older installed versions work | 2026-11-11 | about 9.8 million | system install through pkg-config, `FFMPEG_DIR`, vcpkg on Windows; feature `build` compiles FFmpeg from source and links it statically; features `build-license-gpl`, `build-license-version3`, `build-license-nonfree` are off by default; per library features such as `build-lib-dav1d` and `build-lib-opus` |
| `ffmpeg-the-third` with `ffmpeg-sys-the-third` | 6.0.0 for FFmpeg 9.0 | 5.1 to 9.0 per its README, older ones unmaintained | 2026-08-09 | about 188 thousand | the same shape (a fork of the above), MSRV 1.80 |
| `rsmpeg` on `rusty_ffmpeg` | 0.18.0 for FFmpeg 8.0 | 6, 7, 7.1, 8 through features | 2025-08-24 | about 355 thousand | features `link_system_ffmpeg` and `link_vcpkg_ffmpeg`; closer to raw FFI with safe wrappers added; MSRV 1.81 |
| thin in house binding over `ffmpeg-sys-next` or `rusty_ffmpeg` | none | whichever the sys crate supports | n/a | n/a | we write and test every wrapper, including seek, flush, hwaccel and DRM frames |

Decision: stay on `ffmpeg-next`, pinned to the 9.1 series, and use `ffmpeg_next::ffi` for the few calls the safe wrapper lacks (hwaccel device context, DRM PRIME mapping). Reasons: it is already used in `video_decoder.rs`, `audio_decoder.rs` and the macOS tests, so slice 2 reuses working code instead of porting it; it has the most users by a wide margin; it ships the static build and license switches we need for the LGPL plan; it was updated last month.

Known risk: `ffmpeg-sys-next` 9.1.1 broke CI once against Homebrew headers (recorded in the issue). The mitigation is to pin the FFmpeg we build against in CI (section 5) instead of whatever Homebrew has that day. If `ffmpeg-next` falls more than one FFmpeg major behind a distro we target, move to `ffmpeg-the-third`, whose API is a near drop in (same module layout), and keep all use behind our own `ffmpeg_media` module so the switch touches one directory. A thin in house binding is rejected: it costs more than the wrapper saves and the crate already exposes `ffi`.

Not read: whether `ffmpeg-next` 9.1 builds against the FFmpeg 6.1 headers of Ubuntu 24.04 (the CI runner image). This machine has FFmpeg 7.1.5 (Debian 13, `libavcodec.so.61`), which is the first thing slice 2 builds against.

## 4. Licensing and distribution

Rules:

1. Our FFmpeg build uses `--disable-gpl --disable-nonfree --disable-version3` unless a needed LGPL 3 library requires version 3, and then it is stated. No x264, x265, fdk-aac, no `--enable-gpl` filters. The result is LGPL 2.1 or later.
2. Enabled only what we use: demuxers `mov`, `matroska`, `mpegts`, `hls`, `dash`, `ogg`, `flv`, `mp3`, `aac`, `wav`, `flac`; the `https`, `tls` and `file` protocols (TLS from the platform library or a permissively licensed one; GnuTLS is LGPL, OpenSSL 3 is Apache 2); decoders `h264`, `hevc`, `vp8`, `vp9`, `av1` (native hwaccel only) plus `libdav1d` (BSD), `aac`, `mp3`, `opus` (native), `vorbis`, `flac`, `pcm_*`, `ac3`, `eac3`, subtitle decoders; parsers and bitstream filters those need; `swresample` and `swscale`. `--disable-programs --disable-doc --disable-network` is not used since HLS needs network.
3. Dynamic linking wherever we ship binaries: the FFmpeg shared libraries sit next to the executable (`$ORIGIN/lib`) so a user can replace them with their own build. This satisfies LGPL relinking without a source offer for our own code.
4. Static linking (the `build` feature, or a host that wants a single binary) is allowed only if the host also ships object files or equivalent relink material and the offer below. Our release workflows do not use it.
5. When we distribute FFmpeg libraries, the repo and the release page must publish: the exact FFmpeg version and tarball URL, the full `./configure` line, any patches (none planned), and the license texts. The files are `vendor/README.md` (replace the GStreamer section with the FFmpeg one and the configure line), `README.md` (replace the vendored runtime section near line 410 with the same summary), and a `THIRD_PARTY_LICENSES` file attached to each release archive.
6. We never ship the distro GPL build. This machine's Debian FFmpeg 7.1.5 reports `--enable-gpl` with libx264 and libx265; linking it dynamically is the user's choice and does not change our license, but a `.deb` or `.rpm` that depends on the distro package must say that codec coverage and license come from the distro.
7. Hosts that link statically through their own build take on LGPL duties themselves. The README says so in one paragraph.

Patent caveat, to be stated in the README: H.264, HEVC and AAC are covered by patent pools in some jurisdictions, and the FFmpeg LGPL license does not grant patent rights. Software HEVC and AAC decode in our binaries is the same exposure as any distro FFmpeg. Hardware decode through the OS does not remove it for the software fallback. The option for a cautious distributor is to build FFmpeg without `hevc` and `aac` decoders; the capability query then reports no software path for those and the player says so. This is not legal advice and the record does not claim it is.

## 5. Build and CI per platform

Current state (read from `.github/workflows`): `clippy` and `test-linux` install GStreamer dev packages; `test-macos` and `check-macos-extra` run `brew install ffmpeg pkg-config` and export `PKG_CONFIG_PATH`; `test-windows` runs `vcpkg install ffmpeg:x64-windows`; `moq-linux` installs GStreamer; `release-linux.yml` writes GStreamer into the `.deb` and `.rpm` dependency lists; `release-macos.yml` installs Homebrew FFmpeg and rewrites install names with a leftover Homebrew path check; `package-gstreamer.yml` builds the vendor bundle.

Target state:

| Platform | Development and CI | Release |
|---|---|---|
| Linux | `apt install libavformat-dev libavcodec-dev libswresample-dev libswscale-dev libavutil-dev pkg-config clang` replaces the GStreamer packages in `clippy`, `test-linux` and `moq-linux` | `.deb` and `.rpm` depend on the distro `libavformat`, `libavcodec`, `libswresample`, `libswscale` packages; tarball, AppImage and flatpak ship our LGPL shared libraries built by a new `package-ffmpeg.yml` workflow that replaces `package-gstreamer.yml` and publishes the build with the configure line |
| macOS | Homebrew FFmpeg stays for CI speed, but the version is pinned in the cache key (already done) and `ffmpeg-sys-next` is pinned, to avoid a repeat of the header break | a pinned vendored LGPL build (the same configure line, `--enable-shared`, install names set to `@rpath`) replaces Homebrew FFmpeg in `release-macos.yml`, which removes the rewrite and leftover path checks for the Homebrew copy |
| Windows | vcpkg `ffmpeg` already used in CI; vcpkg's default FFmpeg feature set is LGPL, and the exact feature list must be pinned in a manifest | release ships the FFmpeg DLLs beside the exe, from a vcpkg manifest with `default-features: false` and only the features in section 4; there is no Windows release workflow today (only Android, Linux, macOS), so one is part of the CI and release slice |
| Android | no change, no FFmpeg | no change |
| iOS | no change for now | no change |
| Web | no change | no change |

Binary size: not measured for an LGPL minimal build. The only number read is this machine's full distro build: `libavcodec.so.61` 17 MB, `libavformat.so.61` 2.9 MB, `libavutil.so.59` 1.1 MB, `libswscale.so.8` 676 KB, `libswresample.so.5` 136 KB, about 22 MB, and `docs/PLATFORMS.md` quotes 15 to 30 MB. A minimal configure with only the lists above is expected to be smaller, and slice 2 must measure it. The GStreamer path today needs a vendor bundle with a 100 MB minimum size check in `build.rs`, so the replacement is expected to shrink the Linux download, again to be measured.

CI time: not measured. Building FFmpeg from source in CI is the cost to measure. The plan is to build once per FFmpeg version and platform in `package-ffmpeg.yml`, upload to a release asset, and let normal CI download the asset instead of building.

## 6. Platform matrix

| Platform | Hardware decode first | Software fallback | Demux | Audio decode | FFmpeg linked |
|---|---|---|---|---|---|
| Linux | hwmedia: VA-API, NVDEC, then V4L2 | FFmpeg software | FFmpeg | FFmpeg | yes, replaces GStreamer entirely |
| macOS | AVFoundation with VideoToolbox | FFmpeg software, and FFmpeg demux for MKV and WebM (as today) | AVFoundation for MP4, MOV, HLS; FFmpeg for the rest | AVFoundation when it plays the file; FFmpeg when FFmpeg demuxes | yes, already |
| Windows | Media Foundation with DXVA2 or D3D11VA (feature `windows-native-video`, opt in today) | FFmpeg software | Media Foundation; FFmpeg when MF cannot open the container | Media Foundation; FFmpeg otherwise | yes, FFmpeg is only built in CI today |
| Android | MediaCodec through ExoPlayer | none | ExoPlayer | ExoPlayer | no. ExoPlayer already demuxes and decodes audio, and its software decoders are in the platform. Adding FFmpeg means NDK builds for four ABIs, a second player core, and a JNI path for frames, for no feature in the issue. If a stream fails on ExoPlayer, the host sees the error. |
| iOS | AVFoundation with VideoToolbox | none for now | AVFoundation | AVFoundation | no. A static LGPL FFmpeg on iOS is possible, but App Store distribution needs the relinking material for a static library and no device build has been done; revisit after the Linux and macOS slices. |
| Web | browser | browser | browser | browser | no |

## 7. Run time fallback state machine and the host API

Host API, in `lumina-video-core::video`:

```rust
pub enum DecodePath {
    Hardware { backend: String },
    Software,
}

pub enum DecodePathReason {
    CapabilityQuery(String),
    HardwareOpenFailed(String),
    HardwareFailedDuringPlayback(String),
    HardwareDisabledByHost,
    Requested,
}

pub struct DecodePathInfo {
    pub path: DecodePath,
    pub reason: DecodePathReason,
    pub switched_at: Option<Duration>,
}
```

`VideoDecoderBackend` gains `fn decode_path(&self) -> DecodePathInfo` with a default derived from `hw_accel_type()` (hardware when it names one, software otherwise). `VideoPlayer::decode_path()` forwards it; there is no change event, so an app that wants to show it reads it when it needs it. Software means FFmpeg. The `Software` value carries no codec library name; the reason string carries the detail.

States per stream:

1. **Probe.** FFmpeg opens the URL and reads stream parameters (codec, profile, bit depth, size). The hardware capability query is asked with those exact values.
2. **Hardware.** The query says yes: open the hardware decoder, feed it packets from libavformat. Path is `Hardware`, reason `CapabilityQuery("ok")`.
3. **Software.** The query says no, or the open call fails: open the libavcodec decoder, path is `Software`, reason names what refused (the layer that refused is carried in the hwmedia error). If `HardwareDisabledByHost` is set by the app, same state.
4. **Handover.** In Hardware, a decoder error that is not recoverable (device lost, repeated decode errors over a bounded count, no output within a bounded time after input) moves to Software without reopening the file: keep the demuxer, seek to the last presented timestamp, rewind to the previous keyframe, decode and discard until the target timestamp, then continue. Audio is not interrupted, because audio is decoded by FFmpeg in every state and the master clock is the audio clock. The switch logs at warn level with the reason and sets `DecodePathInfo`. There is no silent switch and there is no switch back during the same playback; the next open asks the capability query again.
5. **Failed.** Software cannot decode (no decoder built for the codec, for example when HEVC is left out for patent reasons): playback of that stream errors with the reason; audio only playback continues if the file has audio and the host allows it.

Bounds: handover must finish within a timeout (a constant set when the state machine is written and measured then), frames are dropped while resyncing, and no queue grows, per the media rules in `AGENTS.md`.

Tested with a fake capability query (says no hardware, the FFmpeg path plays and reports `Software` with `CapabilityQuery`), a fake hardware decoder that errors after N frames (handover, position continuous, audio uninterrupted), and one that errors at open.

## 8. Performance gate

Standing rule from the issue, applied from slice 2 on: measure the FFmpeg path against the current path on the same files for time to first frame, audio decode CPU per second, seek latency, peak memory and dropped frames over one minute at 1080p. Linux compares against GStreamer, the Mac against AVFoundation and the current FFmpeg audio. An A/A control of the old path against itself gives the spread, and the new path must not be slower beyond that spread. On the Mac, one build at a time and numbers only when the one minute load is below its fifteen minute average with no simulator runtime running. Each number is recorded with its source command. No thresholds are invented here.

## 9. Slice plan

Each is filed as an issue in this repo, goal g1, backlog, in this order.

1. **ffmpeg_media backend and the capability query wiring.** New module with demux, audio decode (resample and downmix reused from `audio_decoder.rs`), software video decode, seek, tracks, chapters, speed (including the pitch decision from section 2), behind the cargo feature `ffmpeg` (default on for Linux, macOS, Windows), plus `DecodePath` and the state machine with fake capability tests. Includes the measurements for binary size and the Ubuntu 24.04 FFmpeg 6.1 build question.
2. **Linux switch.** Make `ffmpeg_media` the Linux backend with hwmedia first (needs PR 77 landed), feed `zero_copy.rs` from hwmedia frames and DRM PRIME, port `hls_variants` and tracks tests, solve variant switching for HLS (section 2 gap), run the performance gate against GStreamer.
3. **macOS and Windows fallback wiring.** Route containers and codecs the native decoder refuses to `ffmpeg_media`, replace the macOS only `video_decoder.rs` and `audio_decoder.rs` with the shared module, wire Windows behind the same state machine, run the Mac performance gate.
4. **MoQ decoder port.** Replace `MoqGStreamerDecoder` with an hwmedia or libavcodec decoder fed NAL units, low latency, keep the drop oldest rule, test with a recorded stream and the existing MoQ tests.
5. **CI and release work.** `package-ffmpeg.yml` building the LGPL libraries and the configure line publication, replace GStreamer packages in `ci.yml`, `release-linux.yml`, `flake.nix` and flatpak, pin FFmpeg on macOS, a Windows release workflow with a vcpkg manifest, README and `vendor/README.md` license text, binary size and CI time numbers.
6. **Tests migration.** Move `media_info`, `gpu_video`, `hls_offset`, `hls_variants` and the `common` helpers off GStreamer types, add FFmpeg audio tests on every container the old paths handled, replace `split_av_hls.rs`, and keep the lavapipe run green.
7. **Removal.** Delete the GStreamer crates, `linux_video.rs`, `linux_video_gst.rs`, `linux_media.rs`, `vendored_runtime.rs`, the build script bundling, the `vendored-runtime` and `linux-gstreamer-video` feature names, the vendored directory, `package-gstreamer.yml`, and the GStreamer text in docs and `AGENTS.md`; update `docs/PLATFORMS.md` with the new matrix. Last, after the performance gate passes.

PR 76 (drop FFmpeg on macOS) and PR 77 (hwmedia) are not touched by this plan. Slice 2 reads PR 77 but does not merge it. The decision about PR 76 belongs to the owner.

## 11. Slice 2 results: the FFmpeg media backend

Built from the FFmpeg release tarballs with `--disable-gpl --disable-nonfree --disable-version3 --enable-shared --disable-programs --disable-avdevice --disable-avfilter --disable-postproc --disable-everything` plus the demuxer, decoder, parser and protocol lists of section 4, on this machine (3 jobs).

| FFmpeg | libavcodec | libavformat | libavutil | libswscale | libswresample | total | build time |
|---|---|---|---|---|---|---|---|
| 6.1.2 | 6.4 MB | 684 KB | 1000 KB | 584 KB | 128 KB | about 8.8 MB | 46 s |
| 7.1.1 | 5.5 MB | 736 KB | 1.1 MB | 624 KB | 124 KB | 8.0 MB total | 56 s |

The distro build on this machine is about 22 MB for the same libraries (section 5), so the minimal LGPL build is about 8 MB, a third of it. These are `du` sizes of the unstripped shared objects.

The `ffmpeg_media` integration tests (8 tests: software decode, tracks, chapters, subtitle cues, accurate seek, speed, audio on MKV and MP4, fallback with no hardware, handover mid stream) pass against both the 6.1.2 and the 7.1.1 minimal builds and against the Debian 7.1.5 system libraries. ffmpeg-next 9.1 builds against all three. The workspace dependency now disables the `device` and `filter` features, because the minimal build has no libavdevice or libavfilter and the player does not use them.

Decisions that changed while writing the module:

1. Software frames leave the decoder as planar YUV 4:2:0 or NV12 when FFmpeg produces them, and only other pixel formats go through swscale to RGBA. This avoids a CPU colour conversion in the common case.
2. HLS variants are read from the libavformat programs (`variant_bitrate` metadata). Selecting a variant only records the choice for now. The bandwidth switcher is slice 3.
3. Speed is recorded and validated in the decoder. Applying it to audio (resampling) and the clock is done where the audio thread lives, in slice 3.
4. `FallbackDecoder` takes the hardware factory and the capability query as inputs, so the hardware backend (hwmedia or a platform decoder) is plugged in by the platform wiring and is not linked by this slice.

Not yet measured: the performance gate of section 8. Slice 2 adds no path that replaces an existing one by default (GStreamer on Linux uses FFmpeg only when it cannot open a file), so there is nothing to compare yet. The first paired numbers are taken in slice 3, where the default changes.

## 12. Slice 3 results: the Linux switch

Bases: the diff stat of this slice is 16 files, +1435/-109, against 23c4097 (the trait refactor head). Against 4fd917d (slice 2 head) it is 16 files, +2839/-1049. Against origin/main (34ce31c) the whole branch so far is 20 files, +3996/-491.

What changed:

1. On Linux `CorePlayer` opens `MediaVideoDecoder` (FFmpeg through the provider traits) first and falls back to GStreamer only when FFmpeg cannot open the file. `LUMINA_VIDEO_BACKEND=gstreamer` forces the old path. FFmpeg runs its own audio thread and clock, the same one macOS used.
2. Frames are paced against the clock in the decoder (`paced()`), so the queue holds about 300 ms instead of racing ahead of audio.
3. Speed reaches the audio resampler (output rate is the device rate divided by the speed), the audio handle (`AudioHandle::speed` scales the audio position) and the scheduler rate. Tests: `speed_scales_the_audio_clock`, `audio_resampling_follows_the_requested_rate_for_speed`, `seek_keeps_playback_rate`, `speed_change_is_reported_and_scales_clock`.
4. Audio track selection reseeks the audio thread to the current position.
5. HLS variants come from libavformat programs. An `AbrController` (`abr.rs`) measures throughput from blocking reads (cached reads are ignored), picks the highest variant that fits with a 15 percent margin when stepping down and 50 percent when stepping up, needs three samples above the line before stepping up, and is overridden by `select_variant(Some(i))`; `None` returns to automatic. A switch reopens the video decoder on the new program's stream, discards frames up to the last shown timestamp and continues. Audio is not interrupted by a switch because it does not depend on the video program.
6. The proof is `tests/hls_adaptive.rs` against the fake server in `tests/common` (`serve_with_rate`, a byte rate that the test changes while it plays). The test starts on the lowest variant, climbs on a fast link, steps down when the link is throttled to 60 kB/s, climbs again when it recovers, and asserts that timestamps never go backwards and that the largest gap between frames stays under 1.5 s. Three more tests cover a manual switch (no repeated frames), pinning and unpinning, and a non adaptive file refusing selection. Three consecutive runs of the HLS tests were green.

Gates on this head: `cargo fmt --all -- --check` clean, `clippy -D warnings` clean for core, lumina-video and the demo, the whole `lumina-video-core` suite single threaded with lavapipe: 117 unit tests, 10 ffmpeg_media, 4 hls_adaptive, 9 hls_download, 1 hls_offset, 1 hls_variants, 5 media_info, 4 gpu_video, 1 split_av_hls (self skips: no `vapostproc` here), 0 failed.

### Paired measurements

Machine: AMD Ryzen Threadripper 9960X, 48 threads, kernel 6.12, release build of `examples/playback_bench`, two 30 s 1080p30 H.264 files with AAC audio (`testsrc2`, 6 Mb/s, one in MP4 and one in MKV, made with ffmpeg), 12 s per run, no display and no sound card check (the player opens the real audio device when one exists). `scripts/bench-playback.sh` alternates the backends in the orders GStreamer, FFmpeg, GStreamer and FFmpeg, GStreamer, FFmpeg, so every round holds an A/A pair (the two runs of the same backend) as the spread. The load average (1 minute) is printed beside every run in the raw files; it was 5 to 15 on 48 threads during these runs (the machine was shared; the first single run at load 42 is not used). Rows are medians with the min to max range.

GStreamer here picks the NVIDIA NVDEC decoder by default, the files decode on the GPU and the frames come back to the CPU. To compare software with software the second table sets `GST_PLUGIN_FEATURE_RANK` to zero for the NVIDIA and VA decoders, so GStreamer uses libav software decode. FFmpeg has no hardware path in this slice, so it is software in both tables.

Table A, GStreamer with NVDEC against FFmpeg software, MP4, 9 runs each (load 5 to 15):

| Metric | GStreamer (NVDEC) | FFmpeg software |
|---|---|---|
| Time to first frame, ms | 1164 (1059 to 1502) | 23.3 (23.1 to 29.8) |
| CPU, seconds per second | 0.061 (0.054 to 0.067) | 0.137 (0.129 to 0.161) |
| Peak RSS, MB | 585 (583 to 591) | 137 (136 to 139) |
| Frames dropped in 12 s | 63 (54 to 72) | 0 |
| Largest gap between frames, ms | 333 | 33 |

Table B, both software, 5 rounds (7 to 8 FFmpeg runs and 8 GStreamer runs per file, load 7 to 15):

| Metric | File | GStreamer software | FFmpeg software |
|---|---|---|---|
| Time to first frame, ms | MP4 | 52.4 (50.3 to 54.8) | 23.3 (21.4 to 25.9) |
| | MKV | 52.4 (48.5 to 54.9) | 23.4 (21.1 to 27.4) |
| CPU, seconds per second | MP4 | 0.192 (0.187 to 0.197) | 0.139 (0.128 to 0.146) |
| | MKV | 0.190 (0.188 to 0.199) | 0.136 (0.134 to 0.143) |
| Peak RSS, MB | MP4 | 536 (535 to 538) | 137 (136 to 138) |
| | MKV | 536 (535 to 539) | 138 (137 to 141) |
| Frames dropped in 12 s | MP4 | 67.5 (54 to 72) | 0 |
| | MKV | 63 (54 to 81) | 0 |
| Largest gap between frames, ms | MP4, MKV | 333 to 334 | 33 to 34 |

Reading the numbers:

1. Where FFmpeg is worse: CPU in Table A. FFmpeg decodes on the CPU (0.137 CPU seconds per second) while GStreamer used the GPU decoder (0.061). That is the cost of having no hardware path yet in this slice, and it is why hardware decode stays first in the design. The spread of the A/A pairs is under 0.01 for both, so the gap of 0.076 is real. Against GStreamer software (Table B) FFmpeg uses 0.05 less CPU per second, a gap far outside the A/A spread of about 0.01.
2. Time to first frame: 23 ms against 1.1 s with NVDEC (the GPU decoder and its CUDA setup dominate) and 52 ms against 23 ms in software. The A/A spread is under 8 ms in software and 450 ms with NVDEC.
3. Dropped frames: GStreamer drops 54 to 81 of about 360 frames in every run, in a bursty pattern (largest gap 333 ms) that does not change with the decoder. This is the `appsink` with `max_buffers(2)` and `drop(true)` in `linux_video.rs` combined with this bench's 4 ms poll, so part of it belongs to the bench driving a queue designed for a render loop; the same bench shows 0 drops for FFmpeg, whose frames are paced into the shared frame queue. Whether GStreamer drops in the real app render loop was not measured here, so this row is a bench result, not a claim about the app.
4. Memory: 137 MB against 536 to 585 MB.
5. Not measured: audio decode CPU in isolation, seek latency, and audio output through a real device (the bench uses a muted fake sink, and this host has no GPU surface test for the DMABuf path). Those stay open for the next measurement pass.

Binary and library size (this machine, `du` of the files, no stripping):

| Set | Bytes |
|---|---|
| GStreamer and glib libraries the bench links (10 files from `ldd`), plugins excluded | 7.7 MB |
| Distro FFmpeg 7.1.5 (avcodec, avformat, avutil, swscale, swresample) | 21.9 MB |
| Minimal LGPL FFmpeg 7.1.1 built for slice 2 | 8.4 MB |
| `playback_bench` release binary | 7.1 MB |

The GStreamer figure leaves out its plugin directory and the avcodec copy inside the libav plugin, so it understates what GStreamer needs; the minimal FFmpeg libraries are 8.4 MB in total.

One failure mode found while measuring: before frames were paced, FFmpeg ran far ahead of the audio clock and the scheduler held frames back, which showed as media time running at about 2.2 times wall time. The pacing in `MediaVideoDecoder` fixed that. The A/V gap after the fix was not measured with a real audio device.

Open after this slice: hardware decode first on Linux (a hwmedia provider, after the hwmedia branch is rebased onto this one), the DMABuf path for FFmpeg frames, a real audio device run, the HLS tests were only run against the system FFmpeg 7.1.5 (the 6.1 and 7.1 minimal builds were only run against the `ffmpeg_media` tests), and the removal of the GStreamer path in slice 8.

## 13. Slice 4 results: macOS and Windows wiring

Bases: the code and docs of this slice are 5ac4327 against d89bc4d (the slice 3 head). Everything runs on one tree; the Mac and the Windows box each got a copy of the final or the previous commit, as stated per run below.

What changed:

1. `video_decoder.rs` is now a thin front door over `MediaVideoDecoder`: `FfmpegDecoder`, `FfmpegDecoderBuilder` and `HwAccelConfig` keep their API but the old macOS only FFmpeg code is gone. The FFmpeg audio thread, the ring buffer and `cpal` output are now built on Linux, macOS and Windows.
2. macOS: AVFoundation with VideoToolbox stays first. A file AVFoundation refuses, or fails on, plays through FFmpeg (software, paced). `LUMINA_VIDEO_BACKEND=ffmpeg` forces FFmpeg for a paired run.
3. Windows: Media Foundation stays first (feature `windows-native-video`). When it fails to open, or the feature is off, FFmpeg plays the file. `LUMINA_VIDEO_BACKEND=ffmpeg` forces FFmpeg.
4. The demuxer turns `file://` URLs into plain paths, including `file://C:\dir\a.mp4` and `file:///C:/dir/a.mp4` on Windows (found when the Windows box refused to open a `file://` path).
5. `CorePlayer::decode_path()` exposes the `DecodePathInfo` of the chosen decoder, and the bench prints it.
6. The integration tests `ffmpeg_media` and `hls_adaptive` now run on all three platforms.

Boxes: both were reachable. Mac: M1 Pro, macOS 26, Homebrew FFmpeg 9.1, 10 cores, built with `CARGO_BUILD_JOBS=3`, headless, the build directory is deleted afterwards. Windows: Ryzen 5 3600 with 32 GB, Windows 11 24H2, MSVC, over ssh (its RDP session was left disconnected and untouched), built against a prebuilt LGPL shared FFmpeg 9.1 (this one is LGPL version 3, which section 19 explains) and LLVM for bindgen, all installed in a throwaway directory.

Gates, with the host load beside each:

| Where | Run | Result | Load |
|---|---|---|---|
| Linux | `cargo fmt --all -- --check`, clippy `-D warnings` for core, lumina-video and the demo, whole core suite single threaded | clean, 122 unit, 10 ffmpeg_media, 4 hls_adaptive, 9 hls_download, 1 hls_offset, 1 hls_variants, 5 media_info, 4 gpu_video, 1 split_av_hls, 0 failed | 10.4 on 48 threads |
| macOS (on 5ac4327) | whole core suite single threaded | 121 unit, 10 ffmpeg_media, 4 hls_adaptive, 9 hls_download, 1 hls_offset, 1 iosurface import, the 8 `macos_media_info` cases, 0 failed | 3.9 to 8.5 on 10 cores |
| Windows (on ef0f069, the commit before the docs only commit) | `ffmpeg_media` 10 passed, `hls_adaptive` 4 passed, lib 130 passed | 0 failed | 18 to 32 percent CPU |

Only the integration test files `ffmpeg_media` and `hls_adaptive` were run on Windows (plus the unit tests); the Linux only suites (`media_info`, `hls_variants`, `split_av_hls`) are not built there. The Windows test fixtures needed the full Gyan ffmpeg build (libx264, aac) on PATH because the LGPL build has no encoders; the player itself only uses the decoders.

### Paired measurements: the platform's own decoder against FFmpeg software

Same two 1080p30 H.264 files as slice 3 (`f1080.mp4`, `f1080.mkv`), 12 s runs, `playback_bench` release build, alternating order with an A/A pair per round. Raw runs with the load beside each are in `docs/bench/macos-native-vs-ffmpeg-mp4.txt`, `windows-native-vs-ffmpeg-mp4.txt` and `windows-native-vs-ffmpeg-mkv.txt`. Medians with the min to max range.

macOS, MP4, AVFoundation with VideoToolbox against FFmpeg software (8 and 7 runs, load 2 to 4 on 10 cores). AVFoundation cannot open the MKV, so there is no native number for it; FFmpeg plays the MKV at 0.43 CPU seconds per second, 140 MB, first frame 25 ms.

| Metric | AVFoundation (VideoToolbox) | FFmpeg software |
|---|---|---|
| Time to first frame, ms | 261 (246 to 264) | 20.8 (19.5 to 36.0) |
| CPU, seconds per second | 0.998 (0.995 to 0.998) | 0.428 (0.421 to 0.429) |
| Peak RSS, MB | 1380 (1155 to 1385) | 140 (138 to 147) |
| Frames dropped in 12 s | 0 | 0 |
| Largest gap between frames, ms | 33.3 | 33.3 |

Windows, MP4, Media Foundation (D3D11VA) against FFmpeg software (8 and 7 runs, CPU load 13 to 76 percent):

| Metric | Media Foundation | FFmpeg software |
|---|---|---|
| Time to first frame, ms | 346 (343 to 362) | 39.8 (28.6 to 54.8) |
| CPU, seconds per second | 0.296 (0.242 to 0.305) | 0.279 (0.245 to 0.290) |
| Peak RSS, MB | 146 (143 to 147) | 114 (113 to 114) |
| Frames dropped | 2 per run | 0 |
| Largest gap between frames, ms | 100 | 33.3 |

Windows, MKV, 5 native and 4 FFmpeg runs (CPU load 14 to 51 percent): Media Foundation reports 15 frames per second for the MKV (`fps=15.00`, a 100 ms frame gap), 0.207 (0.188 to 0.221) CPU seconds per second, 136 MB, 357 ms to the first frame; FFmpeg reports 30 fps, 0.281 (0.258 to 0.322) CPU, 113 MB, 40 ms (28 to 45).

Reading the numbers:

1. Where FFmpeg is worse. On Windows with the MKV file FFmpeg uses more CPU than the Media Foundation path: 0.281 (0.258 to 0.322) against 0.207 (0.188 to 0.221) CPU seconds per second, ranges that do not overlap. That is software decode against D3D11VA, as designed. On Windows MP4 the two overlap (0.279 against 0.296), so no difference can be claimed. On macOS FFmpeg uses less CPU than the native path (0.43 against 1.00); that native number covers the whole AVPlayer pipeline and the 1.1 to 1.4 GB it holds, so it is not a decode cost alone. No difference was judged against an invented threshold; the A/A spreads above are the reference.
2. Time to first frame is 8 to 13 times shorter with FFmpeg on both boxes (21 against 261 ms, 40 against 346 ms). I did not find out why the native paths take longer to start; an AVPlayer or Media Foundation pipeline setup is the likely cause and is unverified.
3. Dropped frames: the Media Foundation run drops 2 (MP4) or 1 (MKV) frames and has a 100 ms largest gap; its output also reports a media span of 24.6 s in 12 s of wall time and 15 fps for the MKV, so that decoder's timestamps do not advance at wall speed in this bench. I did not investigate why; treat the Windows native frame counts, rates and gaps as unverified, and do not read them as a defect or a win for either side.
4. FFmpeg never ran a hardware decode on either box (the `decode_path` line says `Software` with the reason `no hardware decoder on this platform`), which is correct for this slice: the native decoders are the hardware paths there, and FFmpeg is only the fallback.

Not measured on either box, so unverified: audio output through a real device (the player opened the cpal output for real on the Mac and Windows boxes, but whether sound came out was not checked), seek latency, a forced fallback (Media Foundation or AVFoundation failing mid stream), the FFmpeg path inside the egui demo, and a build of FFmpeg that is LGPL only on macOS (the Mac used the Homebrew build; slice 6 builds the pinned LGPL one).

## 14. Slice 5 results: MoQ video decode off GStreamer

Bases: the slice is ac4a412 against 330d2be (the slice 4 head).

What was there. `MoqGStreamerDecoder` (about 800 lines in `moq_decoder.rs`, GStreamer `appsrc`, `h264parse`, VA-API or `avdec_h264`, `appsink`) had no caller anywhere in the workspace: `VideoPlayer` builds `MoqDecoder`, and on Linux `MoqDecoder::decode_frame` returned a gray YUV frame with a TODO for FFmpeg. So live MoQ video on Linux and Windows showed gray frames. The GStreamer decoder is deleted and the gray placeholder is replaced by a real decoder.

What changed:

1. `media_backend.rs`: `RawCodec`, `RawVideoSpec`, `PacketFactory`, `RawVideoDecoder`, and `supports_raw` and `open_raw` on `VideoDecoderProvider`, so a decoder can be opened from a codec, its extradata and a size, with no container. The FFmpeg provider implements it with `AV_CODEC_FLAG_LOW_DELAY` and no frame threading.
2. `media_decoder::open_raw_decoder` asks hardware providers first through `supports_raw` and falls back to software with the reason, the same rule as files.
3. `moq_live_decode.rs` (new, `lumina-video`): `LiveVideoDecoder` waits for a keyframe, refuses H.264 without parameter sets (no catalog extradata and no Annex B start code), resyncs on a decode error, and returns frames with the packet's microsecond timestamp. `MoqDecoder` uses it on every platform except macOS (VideoToolbox stays) and Android (MediaCodec stays), and reports `hw_accel_type` from the decode path.
4. The catalog codec name is mapped to `RawCodec` for H.264, H.265, AV1 and VP9.

Tests: 3 live decoder tests against real H.264 access units (leading delta frames refused, every access unit then returns one frame with increasing timestamps, resync waits for the next keyframe, no parameter sets refused), 2 mapping tests, and `raw_access_units_decode_with_catalog_extradata_and_no_reorder_delay` in `ffmpeg_media` (50 access units in, 50 frames out with no reorder delay, first pts 0 and last 1960 ms).

Gates: Linux fmt clean, clippy `-D warnings` clean for core, lumina-video and the demo with `moq` on, core suite 122 unit, 11 ffmpeg_media, 4 hls_adaptive, 9 hls_download, 1 hls_offset, 1 hls_variants, 5 media_info, 4 gpu_video, 1 split_av_hls, 0 failed; `lumina-video` with `moq`: 61 unit tests, 0 failed. macOS (copy of ac4a412, load 5.9 to 7.7): core 121 unit and 11 ffmpeg_media plus the rest, 0 failed; `lumina-video` with `moq` 56 unit, 0 failed. Windows (ac4a412, CPU load 17 to 32 percent): `ffmpeg_media` 11 passed.

Not verified:

1. MoQ video on Windows: `moq::worker` is compiled only on macOS, Linux and Android, so `lumina-video` with `moq` does not build on Windows. That is the same on origin/main (the call at `moq_decoder.rs` line 742 already fails there), and was not changed here. The Windows run of the `lumina-video` moq tests failed to compile for that reason and is not a pass.
2. A real MoQ relay and publisher end to end. The tests feed real H.264 access units straight to the decoder; no network stream was played, and live latency and dropped frames were not measured.
3. Linux hardware decode for MoQ: there is no hardware provider yet, so the decode path is software with the reason `no hardware decoder on this platform`. The old GStreamer path never ran either.
4. Audio on MoQ is unchanged (`moq_audio.rs` already used its own Opus and AAC decoders).

Found while working: the core test `linux_media::tests::variant_fetch_gives_up_on_silent_server` fails with a rustls provider panic when the `moq` feature is on (also on 330d2be, so not caused by this slice; it passes without `moq`).

## 14. Slice 5 results, second part: the MoQ decoder off GStreamer

Bases: against 330d2be (the slice 4 head), commit ac4a412 on this branch.

What changed:

1. `MoqGStreamerDecoder` (an appsrc, h264parse, VA-API or avdec pipeline, about 800 lines in `moq_decoder.rs`) is deleted. Nothing outside the file used it. `moq_decoder.rs` no longer mentions GStreamer.
2. The decoder that Linux and Windows actually construct for a `moq://` URL, `MoqDecoder`, returned gray placeholder frames on every platform except macOS (a TODO in the code said FFmpeg was missing). It now decodes the real stream: `moq_live_decode.rs` opens a raw decoder through the new provider methods `supports_raw` and `open_raw` (`RawCodec`, `RawVideoSpec`, `RawVideoDecoder`, `PacketFactory` in `media_backend.rs`) with the catalog codec description as extradata, low delay flags and no frame threading, so each access unit returns its frame at once. `open_raw_decoder` in `media_decoder.rs` runs the same capability query as files: a hardware provider first, FFmpeg software otherwise, and the chosen path is logged.
3. Frames before the first keyframe are refused, and an error resyncs on the next keyframe. H.264 data with no catalog description and no Annex B start code is refused instead of being fed to the decoder.
4. macOS keeps VideoToolbox for MoQ, Android keeps MediaCodec.

Tests: `raw_access_units_decode_with_catalog_extradata_and_no_reorder_delay` (core, 50 access units from a real MP4, every unit returns a frame, timestamps 0 to 1960 ms increasing); in `lumina-video` the codec name mapping, the Annex B check, `live_decoder_drops_leading_delta_frames_then_decodes_every_access_unit`, `a_resync_waits_for_the_next_keyframe` and `avc_data_without_parameter_sets_is_not_fed_to_the_decoder`.

Gates: Linux `cargo fmt --all -- --check` clean, clippy `-D warnings` for core, lumina-video (with `moq`) and the demo clean, `lumina-video-core` suite single threaded 122 unit, 11 ffmpeg_media, 4 hls_adaptive and the rest, 0 failed; `lumina-video` with `--features moq` 61 unit tests passed in the lib (load average 20 on 48 threads). macOS on the committed head: core suite 121 unit, 11 ffmpeg_media, 4 hls_adaptive, 9 hls_download, 1 hls_offset, 1 iosurface import, 0 failed, and `lumina-video --features moq --lib` 56 passed (the live decoder module is not compiled on macOS), load 5.9 to 8.0 on 10 cores. Windows: `ffmpeg_media` 11 passed. The `moq` feature does not compile on Windows at all, before or after this change (the worker module is gated to macOS, Linux and Android), so the live decoder is untested there.

Not measured, so unverified: a run against a live MoQ relay (no relay or publisher was available here, so the full path from the network to the screen was not exercised, only the decoder fed real access units), decode latency per frame, CPU use against the GStreamer pipeline, H.265, VP9 and AV1 streams, and hardware decode (no hardware provider exists until the hwmedia work lands). Also found: a core network test fails when the `moq` feature is on because rustls has two providers; it fails the same way before this change.

## 15. Slice 6 results: CI and release with the LGPL FFmpeg

Bases: dabfff3 against 0f6510e (the slice 5 head): 15 files, +771/-322.

What was added or changed:

1. `scripts/build-ffmpeg.sh` builds FFmpeg from the release tarball with a fixed configure line (`--disable-gpl --disable-nonfree --disable-version3`, shared, only the demuxers, decoders, parsers, protocols and bitstream filters the player uses). It refuses `FFMPEG_EXTRA_ARGS`, writes `CONFIGURE_LINE.txt`, `SOURCE_URL.txt` and `FFMPEG_VERSION.txt`, and runs the licence check on its own output.
2. `scripts/check-ffmpeg-license.sh` fails on a GPL, version3 or nonfree option in the configure line and also reads the licence string compiled into `libavcodec` and `libavformat` (`libavcodec license: LGPL version 2.1 or later`), and fails when it finds fewer than two libraries.
3. `scripts/check-no-gpl-ffmpeg.sh` fails when a workflow, script, flake, flatpak or packaging file enables a GPL option or installs x264 or x265.
4. `scripts/write-third-party-licenses.sh` writes `THIRD_PARTY_LICENSES` (version, source URL, configure line, no patches, how to replace the libraries, the patent note).
5. Workflows: `ci.yml` now builds and tests with the LGPL FFmpeg (Linux builds it from source and caches it, macOS builds it, Windows downloads the BtbN LGPL shared build) and the Windows job runs the same suites I ran by hand (core lib tests, `ffmpeg_media`, `hls_adaptive`); `package-ffmpeg.yml` builds the libraries on the three platforms and attaches them to a release; `release-linux.yml` ships a tarball, a .deb and an .rpm that carry the libraries in `/opt/lumina-video-demo/lib` plus the licence files, and no GStreamer dependency; `release-macos.yml` builds the LGPL FFmpeg and bundles it; new `release-windows.yml` makes a zip with the DLLs next to the exe.
6. `crates/lumina-video-demo/build.rs` sets the runpath (`$ORIGIN/lib`, `$ORIGIN/../lib` on Linux, `@executable_path/../Frameworks` and `lib` on macOS) so the shipped libraries are replaceable.
7. `vendor/README.md` is rewritten for FFmpeg (what is shipped, what we publish, replacing the libraries, patents); the README has a licensing section; the flatpak manifest builds a pinned LGPL FFmpeg 7.1.1 (sha256 checked against the tarball on this machine) instead of the GStreamer plugins; the AUR file and the flake no longer name GStreamer.

What was run for real:

| Check | Result |
|---|---|
| `scripts/build-ffmpeg.sh` on this machine (FFmpeg 7.1.1, 3 jobs), first run | built, licence check passed, 8,357,760 bytes, but `ldd` showed the libraries had autodetected libX11, libdrm, Vulkan and ALSA support |
| the same after adding `--disable-autodetect` | built, licence check passed, 8,214,096 bytes, `ldd` shows only libc and libm outside the prefix |
| `scripts/build-ffmpeg.sh` with `FFMPEG_TARGET_OS=macos` on the Mac (M1 Pro, 3 jobs, 77 s), first run | built, licence check passed, but it linked Homebrew libX11 |
| the same after `--disable-autodetect` | built, licence check passed, 6,524 KB of dylibs, `otool -L` shows only system frameworks (CoreFoundation, CoreMedia, CoreVideo, Security) and libSystem |
| `check-ffmpeg-license.sh` | passes on both builds; on a configure line with `--enable-gpl` and `--enable-libx264` it fails; on the Debian 7.1.5 libraries (GPL) with a clean configure line it fails; on a directory with no libraries it fails |
| `check-no-gpl-ffmpeg.sh` on the repository | passes |
| the whole `lumina-video-core` suite, single threaded, with the test binaries linked to the LGPL build (`ldd` shows all five libraries from the LGPL prefix; the fixture encoder is the system `ffmpeg` with its own libraries) | 122 unit, 12 ffmpeg_media, 4 gpu_video, 4 hls_adaptive, 9 hls_download, 1 hls_offset, 1 hls_variants, 5 media_info, 1 split_av_hls, 0 failed. The same decode, seek, HLS variant switching and raw access unit tests that passed on the Debian libraries pass on the minimal LGPL build |
| release build of `lumina-video-demo` against that LGPL build, then `ldd` with `LD_LIBRARY_PATH` unset in a directory that holds the binary and `lib/` | all five FFmpeg libraries resolve to `lib/` next to the binary; the binary has `RUNPATH $ORIGIN/lib:$ORIGIN/../lib` |
| `actionlint` on all workflows | no errors (only existing shellcheck notes on lines I did not change) |
| `bash -n` on every script, `cargo fmt --all -- --check`, clippy `-D warnings` for core, lumina-video and the demo | clean |

A second finding, made by a parallel writer in this tree and then checked by me: the first LGPL build had HTTPS compiled out (`--disable-everything` removes TLS), so HLS and DASH over https would have failed with `protocol not found`. `build-ffmpeg.sh` now enables GnuTLS on Linux (LGPL, a runtime dependency of the libraries, listed in the deb and rpm dependencies), SecureTransport on macOS and Schannel on Windows, and refuses to continue when `CONFIG_HTTPS_PROTOCOL` is off. The Linux build with GnuTLS passes the licence check, and the new test `the_ffmpeg_build_has_the_https_protocol_compiled_in` passes against it (12 `ffmpeg_media` tests). The flatpak manifest uses the same flags and `libgnutls28-dev` is installed in the Linux jobs. I did not run a TLS handshake against a real https server; the test only shows that the protocol is built in. The macOS build was repeated with SecureTransport and checked on the Mac (next paragraph); the Windows build was not repeated with Schannel.

A third check, on the Mac after the TLS change (M1 Pro, load 3.6 to 22 on 10 cores): `build-ffmpeg.sh` with `FFMPEG_TARGET_OS=macos` built FFmpeg 7.1.1 with `--disable-gpl --disable-nonfree --disable-autodetect --enable-securetransport`; `CONFIG_HTTPS_PROTOCOL` and `CONFIG_TLS_PROTOCOL` are 1; both libraries report `LGPL version 2.1 or later`; `otool -L` shows only system frameworks; the dylibs total 6,524 KB; `check-ffmpeg-license.sh` passes. The whole `lumina-video-core` suite was then built and run single threaded against that source built LGPL FFmpeg (`otool -L` of the test binary shows all five libraries from that prefix, not Homebrew): 121 unit, 12 ffmpeg_media, 4 hls_adaptive, 9 hls_download, 1 hls_offset, 1 iosurface import, 0 failed.

Not run, so unverified:

1. Every GitHub Actions workflow. Nothing here can run Actions; they are linted only. The Windows and macOS jobs mirror the commands I ran by hand on the two boxes (Windows against the same BtbN LGPL FFmpeg 9.1 build, macOS only against Homebrew FFmpeg 9.1) but the macOS job builds FFmpeg 7.1.1 from source with `--enable-securetransport` (which I built by hand on the Mac) and the Windows release job has never run.
2. `build-ffmpeg.sh` on Windows (`--toolchain=msvc` inside MSYS2). It was run on Linux and on the Mac only.
3. The `.deb`, `.rpm` and flatpak builds, and the macOS bundle step with the new library paths. The `install_name_tool` loop in `release-macos.yml` still rewrites Homebrew paths only; with the source build in `/usr/local/lumina-ffmpeg` it rewrites those paths too (they match `/usr/local`), which was not tested.
4. The flake: `nix` is not installed here, so `flake.nix` was not evaluated.
5. A real LGPL only FFmpeg on Windows from source: `build-ffmpeg.sh` with `--toolchain=msvc` inside MSYS2 has not been run (the Windows runs used the BtbN LGPL build).

## 16. Slice 7 results: tests off GStreamer

Bases: ab92373 against 3d3d47b (the slice 6 head).

What was left. After slices 3 and 5 the only test that named a GStreamer type was `tests/split_av_hls.rs` (it opened `ZeroCopyGStreamerDecoder` and skipped itself when the `vapostproc` element was missing, which is every machine without VA-API, including this one: it had not run here). Every other integration test already goes through `CorePlayer`, `MediaVideoDecoder` or the provider traits. A search of `tests`, the examples and the demo for `gstreamer`, `linux_video`, `linux_media`, `ZeroCopyGStreamer` finds nothing else; the remaining users are in `src` and are listed for slice 8.

What changed:

1. `split_av_hls.rs` now opens the same fixture (a master playlist with a separate fMP4 audio rendition and a video track whose decode time starts at 9483 s) through `MediaVideoDecoder`, and runs on Linux, macOS and Windows. It asserts 45 frames, non decreasing timestamps, `buffering_percent() == 100` and the first video pts. A second test decodes one second of the audio rendition with `MediaAudioDecoder`.
2. A real bug found by running it on the Mac. The shared timeline origin was the start time FFmpeg reports for the video stream. For this fixture that value depends on the FFmpeg version: Linux (FFmpeg 7.1) reports 9483.4 s for the video and 9104.832 s for the audio, the Mac (FFmpeg 9.1) reports 9104.832 s for both while the first video packet is at 9483.4 s. So the first video pts was 0 on Linux and 378.568 s on the Mac, and the first version of the test (the same ported test with the old `origin()`) passed on Linux and failed on the Mac. `ContainerInfo::origin()` is now the earliest start of the video and audio streams, which is 9104.832 s on both, so audio and video share one timeline on every FFmpeg version and the first video frame is at 378.568 s, the gap the playlist itself has between the two renditions. The unit test `origin_is_the_earliest_start_of_the_audio_and_video_streams` covers video first, audio first, one stream only and none.
3. The assertion on the audio rendition is that the first audio pts on that timeline is under 200 ms, which fails if the audio origin is wrong.

How I got it wrong first: the video assertion was copied from `hls_offset.rs` (first pts under 5 s). That is true for the old origin on Linux only, so it passed there and failed on the Mac with 378.568 s. The test now states the expected gap from the playlist numbers (9483.4 minus 9104.832), which holds on all three platforms. A probe that opened the same playlist from a plain file path (not over HTTP) printed a first pts of 0 for both the old and the new `origin()` on Linux; I did not find out why, so it is not evidence for or against the fix.

Gates, with the load beside each: Linux (load 19 to 34 on 48 threads) fmt clean, clippy `-D warnings` for core, lumina-video and the demo, core suite single threaded 122 unit, 12 ffmpeg_media, 4 hls_adaptive, 9 hls_download, 1 hls_offset, 1 hls_variants, 5 media_info, 4 gpu_video, 2 split_av_hls, 0 failed. macOS (copy of this tree, load 3.7 to 6.2): core suite 121 unit, 12 ffmpeg_media, 4 hls_adaptive, 9 hls_download, 1 hls_offset, 1 iosurface import, 2 split_av_hls, the 8 `macos_media_info` cases, and `lumina-video` with `moq` 56 unit, 0 failed. Windows (BtbN LGPL FFmpeg 9.1, CPU load 16 to 25 percent): 130 unit, 12 ffmpeg_media, 4 hls_adaptive, 2 split_av_hls, 0 failed.

Not verified: the 130 unit tests on Windows were run on the earlier and the final tree of this slice but the full Windows suite (hls_download, hls_offset) is not built there; the Linux only suites `hls_variants` and `media_info` do not run on macOS or Windows.

## 17. Slice 8 results: GStreamer removed

Bases: db5e200 against 41a238f (the slice 7 head). The code half of this slice was committed as 377f1e9 (17 files, +149/-5997 against 41a238f) and the docs and packaging half as db5e200.

Every user of GStreamer before the removal (searched in `crates`, `scripts`, `.github`, `packaging`, `flatpak`, `flake.nix`, docs):

1. `linux_video.rs` (2672 lines, the zero-copy decoder), `linux_video_gst.rs` (1500), `linux_media.rs` (444, track and chapter probing), `vendored_runtime.rs` (228): deleted.
2. `crates/lumina-video/build.rs` (bundle download for `vendored-runtime`): reduced to the macOS SDKROOT warning.
3. Cargo: `gstreamer`, `gstreamer-app`, `gstreamer-video`, `gstreamer-allocators` in both crates, `drm-fourcc` (used only by them), the `vendored-runtime` feature in both crates: removed. `Cargo.lock` has no `gstreamer` or `glib` entry any more.
4. `player.rs`: the Linux open path is FFmpeg only; the `LUMINA_VIDEO_BACKEND=gstreamer` switch and the GStreamer fallback after an FFmpeg open failure are gone (an open failure is now an error).
5. Public items removed: `ZeroCopyGStreamerDecoder`, `GStreamerDecoder`, `vendored_runtime`. Kept on purpose: `lumina_video::linux_video::{LinuxZeroCopyMetricsSnapshot, ZeroCopyMetrics}` and `VideoPlayer::linux_zero_copy_metrics()`, moved into a GStreamer free `linux_video.rs` with a unit test, because the demo, `play_url` and the hwmedia branch call them. They report no frames until a decoder feeds them. New: `VideoPlayer::decode_path()` and `lumina_video::media::decode_path`.
6. Demo: the Linux panel no longer shows the GStreamer audio sink choices (the `EGUI_VID_*_AUDIO` variables were read only by the deleted code); it shows the decoder (hardware or FFmpeg software, and why).
7. Files and workflows removed: `package-gstreamer.yml`, `scripts/fetch-vendor-libs.sh`, `vendor/linux-x86_64/.gitkeep`. Rewritten: README (Linux install, feature table, tree), `crates/lumina-video/README.md`, AGENTS.md (the table named a `linux-gstreamer-video` feature that never existed in Cargo.toml), CONTRIBUTING.md, docs/PLATFORMS.md, `packaging/debian` and `packaging/rpm` (FFmpeg dependencies instead of GStreamer plugins), the links workflow exclude, the bench script default baseline.
8. Left alone: comments in `video.rs`, `audio.rs`, `frame_queue.rs`, `zero_copy.rs`, `moq/worker.rs` that mention GStreamer as an example, and the older design documents (`docs/AV-SYNC.md`, `docs/ios-foundation-plan.md`, `NATIVE_AV_SYNC.md`, `duf-moq-video-debug-history.md`), which describe history. `docs/ffmpeg-fallback.md` keeps its comparison sections.

Proof the Linux player does not need GStreamer:

| Check | Before (41a238f) | After (db5e200) |
|---|---|---|
| release `lumina-video-demo` size | 66,214,528 bytes | 64,580,576 bytes |
| `NEEDED` libraries in the binary | 19, including libgstreamer, libgstbase, libgstvideo, libgstapp, libgstallocators, glib, gobject, gio | 11, none of those |
| `ldd` of the binary built against the LGPL FFmpeg and placed in a directory with only `lib/` next to it, `LD_LIBRARY_PATH` unset | not run | resolves with no gst, glib, gobject, gio or cairo-gobject; FFmpeg from `lib/` |
| running player (`play_url`, 9 s, headless sway, 1920x1080 H.264 file) | not run | decodes and shows the picture with the controls; `/proc/<pid>/maps` has no `libgst*`, `glib`, `gobject` or `gio`, and has `libavcodec`, `libavformat`, `libavutil`; log says `software decode path` |

The screenshot showed the colour bars at 0:02 of 0:30 with the seek bar. The log also had `Failed to query audio device` (the sandbox has no sound card) and buffer underrun warnings in the first second; I did not check whether the underruns also happen on the previous commit, so I make no claim about them.

Gates, with the load beside each: Linux (load 40 to 70 on 48 threads, so the timings are not comparable with earlier slices) fmt clean, clippy `-D warnings` for core, lumina-video (with `moq`) and the demo; core suite single threaded 118 unit, 12 ffmpeg_media, 4 gpu_video, 4 hls_adaptive, 9 hls_download, 1 hls_offset, 1 hls_variants, 5 media_info, 2 split_av_hls, 0 failed (the 4 unit tests that went were the GStreamer probe tests); `lumina-video` with `moq` 61 unit, 0 failed. macOS (copy of db5e200, load 4 to 8): core suite 121 unit, 12 ffmpeg_media, 4 hls_adaptive, 9 hls_download, 1 hls_offset, 1 iosurface import, 2 split_av_hls, the 8 `macos_media_info` cases, and `lumina-video` with `moq` 56 unit, 0 failed. The GStreamer removal touches only Linux gated code, `Cargo.toml` and docs, so the Windows suite was not rerun for this slice; the last Windows run is slice 7.

The hwmedia branch. Read only: `git merge-tree` of this branch against the hwmedia branch (merge base 34ce31c) reports conflicts in `Cargo.lock`, both `Cargo.toml`, `lumina-video-core/src/lib.rs`, `player.rs`, `linux_video.rs`, `linux_media.rs` (deleted here, modified there), `split_av_hls.rs`, `media/mod.rs`, `moq_decoder.rs` and `video_player.rs`. They are the files both sides changed; none of them was resolved or tried. What that branch needs from the GStreamer files and what I kept: it gates the GStreamer modules behind a `gstreamer` feature (now removed, so its `cfg(feature = "gstreamer")` lines and the `[features] gstreamer` entry in both manifests become dead and should be deleted when it rebases); it adds `audio_policy` hooks inside `linux_media.rs` (`decoder_present` asks GStreamer element names), which will need an FFmpeg decoder query instead; its `hwmedia_video::HwmediaDecoder` entry and the `hwmedia` feature do not touch the files I deleted, and `CorePlayer::open` there tries hwmedia first, which is compatible with the FFmpeg path here as the fallback. Its tests `frame_pacing`, `hls_offset`, `hls_variants`, `media_info`, `split_av_hls` are gated on `feature = "gstreamer"` and will need the same port as slices 3 and 7. The entry points it exposes (`HwmediaDecoder`, `poll_new_frame`, `Arc<VideoFrame>`) are untouched.

Not verified: the Windows suite after this slice; the flatpak, deb and rpm builds with the new dependency lists; `nix` evaluation of the flake; the buffer underruns noted above.

## 18. Final report of the series

End state: local `main` equals the migration branch. Nothing was pushed here and the hwmedia branch was not touched. The maintainer opens the pull request and rebases the hwmedia branch.

Bases of every diff stat. Each slice against the head of the previous one, and the whole series against origin/main 34ce31c:

| Slice | Base | Head | Stat |
|---|---|---|---|
| 1 decision record | 34ce31c | 8983d4c | docs only |
| 2 `ffmpeg_media`, `DecodePath` | 8983d4c | 4fd917d | in section 11 |
| 3 Linux switch | 4fd917d | d89bc4d | main at d89bc4d against 34ce31c: 23 files, +4115/-491 |
| 4 macOS and Windows | d89bc4d | 330d2be | 15 files, +490/-706 |
| 5 MoQ decode | 330d2be | 0f6510e | 8 files, +562/-849 |
| 6 CI and release | 0f6510e | 3d3d47b | 17 files, +849/-322 |
| 7 tests | 3d3d47b | 41a238f | 3 files, +117/-22 |
| 8 remove GStreamer | 41a238f | ef5cccc | 28 files, +235/-6196 |
| final review fixes | ef5cccc | the head of this branch | the files named in the next paragraph |
| whole series | 34ce31c | the head of this branch | 80 files, +8005/-8554 when the review fixes were recorded |

The final review fixes: the words GStreamer reworded in place in `audio.rs`, `frame_queue.rs`, `sync_metrics.rs`, `video.rs`, `zero_copy.rs`, `moq/worker.rs` and `NATIVE_AV_SYNC.md`; the new test `tests/no_gstreamer.rs` that scans every `crates/*/src` file for the word (it failed first on 28 lines, then passed); four `//` comments that existed on origin/main in the demo and that the formatter had moved were removed along with two doc comments I had added in `video_decoder.rs` and `video_player.rs`.

Final gates on the head of this branch, with load: Linux fmt clean, guard script exit 0, clippy `-D warnings` for core, lumina-video (with `moq`) and the demo clean. Core suite single threaded: 118 unit, 12 ffmpeg_media, 4 gpu_video, 4 hls_adaptive, 9 hls_download, 1 hls_offset, 1 hls_variants, 5 media_info, 1 no_gstreamer, 2 split_av_hls, 0 failed. `lumina-video` with `moq`: 61 unit, 8 and 3 integration, 0 failed. macOS (copy of the head, load 3 to 5 on 10 cores): core suite 121 unit, 12 ffmpeg_media, 4 hls_adaptive, 9 hls_download, 1 hls_offset, 1 iosurface import, 1 no_gstreamer, 2 split_av_hls and the 8 macos_media_info cases, 0 failed; `lumina-video` with `moq` 56 unit, 0 failed. Windows (BtbN LGPL FFmpeg 9.1, CPU load 11 to 48 percent, the RDP session stayed disconnected): `cargo test -p lumina-video-core --features windows-native-video` all test targets pass (130 unit, 12 ffmpeg_media, 4 hls_adaptive, 9 hls_download, 1 hls_offset, 1 no_gstreamer, 2 split_av_hls, 9 windows_media_info) and one doctest fails: `video::WindowsGpuSurface (line 171)` imports `lumina_video` from the core crate. That doc example is unchanged since origin/main and only compiles on Windows with the feature, so it was never run before. All the Mac and Windows trees and installers were deleted afterwards.

Open items, none of which I could do here:

1. Run the GitHub Actions workflows of slice 6 (`ci.yml`, `package-ffmpeg.yml`, `release-linux.yml`, `release-macos.yml`, `release-windows.yml`). Only `actionlint` ran. They need a push.
2. `scripts/build-ffmpeg.sh` has not run on Windows (MSYS2 with `--toolchain=msvc`, Schannel).
3. The deb, rpm and flatpak builds, the macOS bundle step, and `nix` evaluation of `flake.nix`.
4. A core network test panics in rustls when `moq` is on and both crates are tested in one cargo command.
5. The Windows doctest above.
6. The rebase of the hwmedia branch onto this branch: 12 conflicting files listed in section 17, the `gstreamer` feature gates and the `audio_policy` hook to move to an FFmpeg query.
8. Not measured at any point: audible audio on any platform, seek latency, a live MoQ relay end to end, hardware decode (there is no Linux hardware provider until hwmedia lands), H.265, VP9 and AV1 live streams, and Windows native Media Foundation timestamps in the bench.

## 19. Review fixes (PR 78 review, 17 inline comments and 2 blockers, 13 majors)

Base for every figure here: 4acab0c, the head the review read. The commits after it are `9f5f234` to `7feed63` (31 commits, 37 files, +1766/-197 against 4acab0c). Against origin/main 34ce31c the whole branch is 80 files, +8005/-8554.

Each finding has a test that failed first unless the table says otherwise.

| Finding | Fix | Test (red before, green after) |
|---|---|---|
| B1 Android `moq` did not compile | cfg guards of the live decoder now match its module; Android and iOS keep the placeholder path; the CI Android job also checks `--features moq` | `cargo ndk check -p lumina-video --features moq`: 3 errors before, clean after (a cross target build cannot be a host unit test) |
| B2 drop hangs on a stalled network read | interrupt callback tied to a stop flag, 15 s read timeout for network inputs, `stop()` raises the flag | `tests/stall.rs` (25 s timeout before, 5 s after), `ffmpeg_media` cancel and timeout unit tests |
| M1 audio clock jumps on speed change | the clock keeps an anchor and scales only samples played after it | 3 unit tests in `audio.rs` |
| M2 clock at speed squared after a seek | the device rate is recorded, not the resampled rate | `reseed_audio_clock` test: 14 s before, 12 s after |
| M3 audio demuxer pulls the wrong variant | the audio side opens the cheapest program, the track list follows it, the default track wins inside it | `tests/hls_audio_requests.rs` (counts HTTP requests after open), 3 unit tests |
| M4 half applied variant switch | state is rolled back and the ABR pinned back when the resume seek is refused; an automatic switch error no longer stops playback | 4 unit tests with fake providers |
| M5, M6 audio only programs as variants, shared renditions lost | `variant_map` keeps programs with video; one `audio_track_indices` helper | 4 unit tests |
| M7, M8 no software AV1, no DASH | `--enable-libdav1d --enable-libxml2` in the shared configure line and the flatpak, and the build refuses to finish without `CONFIG_DASH_DEMUXER` and `CONFIG_LIBDAV1D_DECODER`; `supports()` refuses the hardware only `av1` decoder | 3 unit tests, 5 script checks in `scripts/tests/ffmpeg-scripts.sh` |
| M9 Windows FFmpeg was LGPL v3 | see below | script checks |
| M10 MSVC not found from MSYS2 | `vcvars64.bat` environment exported before the shell, `binutils` installed, `cl` checked; the GNU `link` is detected by its banner | run for real on the Windows box |
| M11 no LGPL text in bundles | `COPYING.LGPLv2.1` is installed into the prefix and copied next to `THIRD_PARTY_LICENSES` by every workflow | 4 script checks |
| M12 gradient fallback reported success | `FfmpegDecoder::new` returns an error without the feature; the pattern is `test_pattern` only | 2 unit tests (no default features) |
| M13 unsafe without SAFETY, enum transmute | SAFETY comments; the pixel format comes from libavutil's own table | 3 unit tests, one scans the file and was shown to fail when a comment is removed |
| m1 track published before accepted | the audio thread publishes after `select_track` succeeds | unit test |
| m3 `playback_bench` on Windows | the Windows helper only compiles with `windows-native-video` | Windows build |
| m4 bench compares a decoder with itself | the script refuses it on Linux | 2 script checks |
| m5 guard skips Cargo.toml | it scans `Cargo.toml` and `crates` | script check |
| m7 unverified source tarball | `build-ffmpeg.sh` always verifies a pinned hash and fails without one | 2 script checks |
| m8 flatpak commit pin | not fixed: the manifest pins a commit that does not exist, and the right value is the release commit, which does not exist yet | open |
| m9, m10 stale docs | PLATFORMS, AGENTS, CONTRIBUTING and this record corrected | none (text) |
| m11 fixture tests skip silently | `LUMINA_REQUIRE_FIXTURES=1` in CI makes a missing encoder a failure | 2 tests in `tests/fixtures_required.rs` |
| n1 unguarded indexing in `abr.rs` | one checked lookup | unit test |
| n2 unused `ffmpeg-next` in `lumina-video` | removed | `cargo clippy` of the three crates |
| n3 host detail in this record | removed | none |
| m2 Media Foundation plays without sound | not fixed here, an existing known gap | open |
| m6 per frame allocation in the software path | not changed, a buffer pool is a separate design | open |

The CodeRabbit comment about the Windows exit code was already fixed in `4acab0c`.

### Windows FFmpeg, decision 1 (supervisor)

The prebuilt Windows FFmpeg used so far (the BtbN `lgpl-shared` 9.1 zip) reports `LGPL version 3 or later` and was built with `--enable-version3`. The decision record says 2.1 or later with version3 off, so the release workflow's check rightly rejected it. The rule stays and Windows now builds its own FFmpeg:

1. `scripts/build-ffmpeg-windows.sh` builds FFmpeg 7.1.1 with MSVC inside MSYS2, with dav1d and libxml2 from vcpkg (a pinned vcpkg tag), through the same `build-ffmpeg.sh` as Linux and macOS, so the codec list is one list.
2. `package-ffmpeg.yml` builds it on `windows-latest`, runs `check-ffmpeg-license.sh` on the DLLs and uploads `ffmpeg-lgpl-windows-x86_64`. `release-windows.yml` calls that workflow and installs only that artifact. A script check fails if any release or packaging workflow names a prebuilt FFmpeg download.
3. The prebuilt v3 build stays in `ci.yml` for tests only (the step says so) and its `ffmpeg.exe` is deleted. The GPL `ffmpeg.exe` that makes test fixtures stays out of the build and is first on PATH only in the test step.

Run for real on the Windows test PC (this is the first time the MSYS2 build ran; the CI job has still not run on GitHub):

| Check | Result |
|---|---|
| build | FFmpeg 7.1.1 with MSVC toolset 14.44, about 6 minutes, exit 0 |
| `check-ffmpeg-license.sh` | exit 0; `avcodec-61`, `avformat-61`, `avutil-59`, `swresample-5`, `swscale-8` each report `LGPL version 2.1 or later` |
| size | 14.5 MB of DLLs (Linux build 8 MB; the extra is dav1d and libxml2) |
| `cargo test -p lumina-video-core --features windows-native-video` against it | unit 149, ffmpeg_media 12, hls_adaptive 4, hls_download 9, hls_offset 1, no_gstreamer 1, split_av_hls 2, stall 1, windows_media_info 9, all passed; one doctest fails (unchanged since origin/main) |
| libraries the test process loaded | all five from the new prefix (read from the live process module list) |
| `ffmpeg -version` | does not exist: `--disable-programs` builds no program; the DLL licence banners above are the equivalent |

Problems the box found in the script, all fixed: the GNU `link` shadowing the MSVC linker, a path doubling in vcpkg, a stale vcpkg tag, dav1d needing the dynamic CRT (`-MD`), the libxml2 include directory, import libraries landing in `bin` instead of `lib`. This box also has a Visual Studio toolset (14.50) that has `cl` but no `link`, so the run pinned 14.44 through `VCPKG_MSVC_TOOLSET`; the CI runner image does not need that pin.

### Found while verifying

1. With the default backend order on Windows (Media Foundation first) a stalled http read still hangs the drop; forced onto FFmpeg it drops in about 5 s. `tests/stall.rs` forces FFmpeg on Windows and macOS until that hang is fixed.
2. The B2 fix does not reach the Media Foundation path, so the first Windows run of `tests/stall.rs` failed there until the test was made to force FFmpeg; the Windows run is what showed it.

### Gates on the head of this branch

Linux (load 20 to 40 on 48 threads): fmt clean, clippy `-D warnings` for core, lumina-video (with `moq`) and the demo clean, guard script exit 0, `scripts/tests/ffmpeg-scripts.sh` all passed, actionlint no errors. Core suite single threaded: 141 unit, 12 ffmpeg_media, 4 gpu_video, 4 hls_adaptive, 1 hls_audio_requests, 9 hls_download, 1 hls_offset, 1 hls_variants, 5 media_info, 1 no_gstreamer, 2 split_av_hls, 1 stall, 3 fixtures_required; `lumina-video` with `moq` 61 unit, 8 and 3 integration, 0 failed. macOS (load 2 to 5 on 10 cores): core 144 unit and every integration suite, `lumina-video` with `moq` 56 unit, 0 failed. Windows as in the table (the last full run was on `dbcd812`; the later commits changed no Windows code except the audio track publish, the HLS audio program choice and the bench helper, which the Linux and macOS suites cover; that is not a Windows run).

Open items, none doable here: run the changed workflows on GitHub Actions (the Windows packaging job in particular has only run by hand on one box); the flatpak commit pin (m8); `nix` evaluation of the flake; deb, rpm and flatpak builds; the known failures listed above; audible audio on any platform; a live MoQ relay end to end.

## 10. Unknowns

1. Whether `ffmpeg-next` 9.1 builds and runs against FFmpeg 6.1 (Ubuntu 24.04, the CI runner) and 7.1 (this machine). Not built in slice 1.
2. Size of the minimal LGPL FFmpeg build per platform, and the time to build it in CI.
3. How libavformat picks and switches HLS variants on real adaptive streams, and how much code the bandwidth switching costs.
4. Pitch preserving speed without libavfilter in the minimal build.
5. Whether hwmedia covers every codec and profile the VA-API path of GStreamer covers today, and its frame export format for the Vulkan importer (PR 77 is not merged).
6. Whether FFmpeg hwaccel frames through DRM PRIME give modifiers the importer accepts on Intel, AMD and NVIDIA.
7. Whether the flatpak runtime can carry our FFmpeg libraries or needs the runtime codec extension.
8. Whether iOS should ever carry FFmpeg.
9. Legal review of the patent paragraph for the project's distribution.
