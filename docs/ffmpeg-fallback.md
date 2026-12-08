# FFmpeg as the software fallback and the universal demuxer

Status: decision record, slice 1 of issue 2159. Nothing in the code changes with this document.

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

`VideoDecoderBackend` gains `fn decode_path(&self) -> DecodePathInfo` with a default of `Hardware` for the platform decoders that only have a hardware path. `VideoPlayer` forwards it and also emits a `DecodePathChanged` event so the app can show it without polling. Software means FFmpeg. The `Software` value carries no codec library name; the reason string carries the detail.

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

## 9a. Decision change: constrained Linux targets

Some Linux hosts of this library are appliance systems with no browser, no shell for users, no system package manager and no ALSA. For them:

1. Audio output on Linux goes through PipeWire only. FFmpeg decodes and resamples to the PipeWire graph rate, and no ALSA device is opened by our code. Today `cpal` is the output on Linux and its backend is ALSA (reached through the PipeWire ALSA plugin on desktops). Replacing that with a native PipeWire stream is a separate slice, filed as its own issue, and it is not part of the FFmpeg slices.
2. Distribution cannot depend on distro packages. The FFmpeg shared libraries we build (section 4) ship beside the binary, and the `.deb` and `.rpm` dependency lists are only one of the supported routes.
3. Our FFmpeg build enables no ALSA, no device input and no external tools (`--disable-programs`, `--disable-avdevice`), so it adds no audio backend of its own.
4. Nothing in the player may shell out. Test scripts that call the `ffmpeg` program stay in the test tree only.

## 11. Slice 2 results (issue 2162)

Built from the FFmpeg release tarballs with `--disable-gpl --disable-nonfree --disable-version3 --enable-shared --disable-programs --disable-avdevice --disable-avfilter --disable-postproc --disable-everything` plus the demuxer, decoder, parser and protocol lists of section 4, on this machine (3 jobs).

| FFmpeg | libavcodec | libavformat | libavutil | libswscale | libswresample | total | build time |
|---|---|---|---|---|---|---|---|
| 6.1.2 | 6.4 MB | 684 KB | 1000 KB | 584 KB | 128 KB | about 8.8 MB | 46 s |
| 7.1.1 | 5.5 MB | 736 KB | 1.1 MB | 624 KB | 124 KB | 8.0 MB total | 56 s |

The distro build on this machine is about 22 MB for the same libraries (section 5), so the minimal LGPL build is about 8 MB, a third of it. These are `du` sizes of the unstripped shared objects.

The `ffmpeg_media` integration tests (8 tests: software decode, tracks, chapters, subtitle cues, accurate seek, speed, audio on MKV and MP4, fallback with no hardware, handover mid stream) pass against both the 6.1.2 and the 7.1.1 minimal builds and against the Debian 7.1.5 system libraries. ffmpeg-next 9.1 builds against all three. The workspace dependency now disables the `device` and `filter` features, because the minimal build has no libavdevice or libavfilter and the player does not use them.

Decisions that changed while writing the module:

1. Software frames leave the decoder as planar YUV 4:2:0 or NV12 when FFmpeg produces them, and only other pixel formats go through swscale to RGBA. This avoids a CPU colour conversion in the common case.
2. HLS variants are read from the libavformat programs (`variant_bitrate` metadata). Selecting a variant only records the choice for now. The bandwidth switcher is slice 2163.
3. Speed is recorded and validated in the decoder. Applying it to audio (resampling) and the clock is done where the audio thread lives, in slice 2163.
4. `FallbackDecoder` takes the hardware factory and the capability query as inputs, so the hardware backend (hwmedia or a platform decoder) is plugged in by the platform wiring and is not linked by this slice.

Not yet measured: the performance gate of section 8. Slice 2 adds no path that replaces an existing one by default (GStreamer on Linux uses FFmpeg only when it cannot open a file), so there is nothing to compare yet. The first paired numbers are taken in slice 2163, where the default changes.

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
10. Whether `cpal` offers a PipeWire backend at the version we pin, or a direct PipeWire client is needed.
