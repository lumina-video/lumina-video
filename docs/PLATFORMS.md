# Platform Support

Detailed platform requirements, supported codecs, and hardware specifications.

## Support Matrix

| Platform | Decoder | HW Decode | Rendering | Status |
|----------|---------|-----------|-----------|--------|
| macOS | VideoToolbox | Yes | Zero-copy (MP4, MKV and WebM with H.264, HEVC, VP9); CPU for AV1 without hardware | **Tested** |
| Linux | GStreamer + VA-API | Yes | Zero-copy (DMABuf → Vulkan) | **Tested** |
| Android | ExoPlayer + MediaCodec | Yes | 1 GPU hop* | **Tested** |
| Web | HTMLVideoElement + hls.js | Yes (browser) | GPU-to-GPU (WebGPU) | **Tested** |
| Windows | Media Foundation | Yes | CPU copy to wgpu; zero-copy import untested | **Partial**: playback, audio tracks, speed, HLS variants tested on a Windows 11 box; embedded subtitles and chapters not available |

\* Android uses `VkSamplerYcbcrConversion` for GPU-side YUV→RGBA conversion with zero CPU copies. See [#22](https://github.com/lumina-video/lumina-video/pull/22).

### Tracks, chapters, variants and speed

| Platform | Audio and subtitle tracks | Chapters | HLS variants | Speed |
|----------|---------------------------|----------|--------------|-------|
| Linux | Yes | Yes | Yes | Yes |
| Android | Unverified on repeat, see below | MP3 ID3 chapters only | Unverified on repeat, see below | Unverified on repeat, see below |

Android details are in the Android section below.

## macOS

- **OS**: macOS 10.13 (High Sierra) or later
- **Hardware**: Any Mac with Metal support
  - Apple Silicon (M1, M2, M3, M4) — native hardware decode
  - Intel Macs with QuickSync (2012 and later)
- **Codecs**: H.264, HEVC, VP9, AV1 (M3+ for AV1)
- **Containers**: MP4, MOV, HLS through AVFoundation; MKV and WebM through a pure Rust demuxer (`matroska-demuxer`) feeding VideoToolbox, with local files and HTTP range requests
- **MKV and WebM video**: H.264, HEVC and VP9 decode on VideoToolbox. AV1 decodes on VideoToolbox when `VTIsHardwareDecodeSupported` says so and otherwise in software with `rav1d`. **VP8 is not supported on macOS** (no hardware decoder, no allowed pure Rust decoder): opening a VP8 file fails with `Unsupported format: VP8 video in MKV or WebM is not supported on this platform`
- **MKV and WebM audio**: Opus, Vorbis, AAC, FLAC, MP3, MP2 and PCM. Other codecs are listed but not played

### Tracks, chapters, quality and speed

| Feature | macOS (AVFoundation) | iOS (AVFoundation) |
|---------|----------------------|--------------------|
| Audio tracks, subtitle tracks, chapters listed | Verified on an M1 Pro (MP4 with two audio, two mov_text, chapters) | Compiles for `aarch64-apple-ios` and `aarch64-apple-ios-sim`; not run |
| Audio and text subtitle selection, embedded cues | Verified on the Mac | Compiles only |
| HLS variants listed, quality cap | Verified on the Mac (master playlist on loopback; the cap is `preferredPeakBitRate` and `preferredMaximumResolution`, playback at the cap was not measured) | Compiles only |
| Speed 0.25 to 4, kept across seek and pause | Verified on the Mac | Compiles only |

Image based subtitles are listed as bitmap and are not selectable. The macOS checks live in `crates/lumina-video-core/tests/macos_media_info/` and need `ffmpeg` on the machine. No iOS simulator run has been done for this feature.

## Windows

- **OS**: Windows 10 version 1803 or later (Windows 11 recommended)
- **Hardware**: Any GPU with DirectX 11 support
  - NVIDIA: Kepler (GTX 600) or newer
  - AMD: GCN 1.0 (HD 7000) or newer
  - Intel: Haswell (4th gen) or newer
- **Codecs**: H.264, HEVC (may require HEVC Video Extensions on Windows 10; included in Windows 11), AV1 (with AV1 Extensions)

### Windows tracks, chapters, variants and speed

Tested on Windows 11 (build 26100) with the `windows-native-video` feature, a generated MP4 and Matroska file with two AAC tracks, and an HLS master with two variants served on loopback (`crates/lumina-video-core/tests/windows_media_info.rs`).

| Feature | Windows result |
|---------|----------------|
| Audio track list | Works for MP4 and Matroska. Language (normalised to two letters), name, codec, channels, sample rate and bitrate are read from the presentation streams. The container default track is listed first. |
| Audio track selection | Works. The source reader switches stream and restarts at the current position. `selected_audio` changes after the switch succeeds. |
| Subtitle tracks | Not available. Media Foundation file sources expose only audio and video streams, so `subtitle_tracks` is empty and `select_subtitle_track(Some(_))` is refused. |
| Chapters | Not available. Neither the MP4 chapter track nor Matroska chapters are exposed by the Media Foundation sources, so `chapters` is empty. |
| HLS variants | Works for VOD playlists. Media Foundation cannot open `.m3u8` itself, so the master is parsed with the shared parser, the chosen variant playlist is downloaded to a temporary transport stream file and opened from there. Selecting a variant or `None` (the best variant) reopens at the same position. The whole stream is downloaded before playback starts, up to 1 GiB, and live playlists are refused. |
| Speed | Works from 0.25 to 4.0 through `IMFRateControl`. The value in `media_info().speed` is updated only after the source reports the new rate. Non finite and out of range rates are rejected and the previous rate stays. A seek keeps the rate. |
| DASH variants | Not available. |

`WindowsVideoDecoder` is marked `Send` by hand. Every COM object it holds is created under the process wide multithreaded apartment (the decoder keeps an MTA usage cookie for its lifetime), so the interfaces are free threaded. The decoder is created on the init thread, moved once to the decode thread and only used by one thread at a time.

Audio output is not connected on Windows yet: the decoder produces PCM through `read_audio_sample`, but nothing feeds it to `WindowsAudioPlayback`, so `CorePlayer` plays video without sound. The tests decode the PCM and check the tone frequency of each track.

## Linux

- **OS**: Ubuntu 22.04+, Fedora 38+, or any distro with GStreamer 1.24+
- **Hardware**: VA-API compatible GPU with appropriate drivers
  - Intel: Haswell (4th gen) or newer with `intel-media-va-driver`
  - AMD: GCN 1.0 or newer with Mesa VA-API
  - NVIDIA: With proprietary drivers and NVDEC via `nvcodec` plugin
- **Runtime packages**: `gstreamer1.0-plugins-good`, `gstreamer1.0-plugins-bad`, `gstreamer1.0-libav`
- **GStreamer requirement**: 1.24+ required for zero-copy (explicit DRM modifier support via `drm-format` caps field)

> **Note**: The modern `va` plugin (in `gstreamer1.0-plugins-bad`) replaces the deprecated `gstreamer-vaapi` plugin. The `va` decoders have higher rank and support explicit DRM modifiers for zero-copy.

### Linux Audio Configuration

By default, lumina-video uses **alsasink** for audio output on Linux. This bypasses PulseAudio to avoid a known bug where video freezes after 2-4 seeks on HTTP streams.

**Trade-offs:**
- ✅ Reliable video seeking on HTTP streams
- ✅ Audio sharing works via ALSA's dmix plugin
- ⚠️ No per-app volume control in system tray
- ⚠️ No automatic audio device switching (Bluetooth, headphones)

**Environment variables to override:**

| Variable | Audio Sink | Notes |
|----------|------------|-------|
| *(default)* | alsasink | Reliable seeking |
| `LUMINA_VIDEO_PULSE_AUDIO=1` | pulsesink | May freeze after seek on HTTP |
| `LUMINA_VIDEO_PIPEWIRE_AUDIO=1` | pipewiresink | May glitch on backward seek |
| `LUMINA_VIDEO_FAKE_AUDIO=1` | fakesink | No audio output |
| `LUMINA_VIDEO_NO_AUDIO=1` | *(disabled)* | Video only |

### Linux MoQ live streaming (local relay run)

Run on Linux with a local `moq-relay` (kixelated/moq at the rev pinned in `crates/lumina-video/Cargo.toml`, built with `cargo install --locked`), ffmpeg publishing fMP4 through `moq publish ... fmp4` (H.264 640x360 30fps plus 48 kHz mono audio), and `crates/lumina-video-demo/examples/play_url.rs` in a headless sway with a private PipeWire null sink. Pause and resume are driven by `PLAY_URL_PAUSE_AT` and `PLAY_URL_RESUME_AT` (seconds).

| Check | AAC | Opus |
|-------|-----|------|
| Connect over QUIC, catalog parse | Pass | Pass |
| Video (640x360, ~60 fps UI, 0 decode errors) | Pass | Pass |
| Audio decode and cpal output (ALSA to PipeWire) | Pass (symphonia) | Pass (libopus) |
| Pause and resume | Pass, position held, playback resumes | Pass |
| `audio_stalled` | stays false | stays false |
| A/V sync | **Fails over time**: video leads audio by 0.5 s at start, 6 to 12 s after about 40 s | **Fails over time**: same pattern |

The A/V drift is the open issue for Linux MoQ: the audio thread logs repeated "inserted Nms silence for PTS gap" lines when the publisher bursts audio and the audio clock falls behind video. Linux MoQ stays **experimental** until that is fixed. A local relay needs the matching `moq-relay`; a newer relay (v0.17) did not accept the pinned client.

Without a sound server, cpal fails with `snd_pcm_open ... Host is down` and the player runs video only (wall clock pacing).

## Android

- **OS**: Android 5.0 (API 21) or later
- **Tested devices**: Pixel 4a/6/7/8, Samsung Galaxy S10+/S21/S23, OnePlus 8T/9 Pro
- **Hardware**: Any device with hardware MediaCodec support (virtually all Android 5.0+ devices)
- **Codecs**: H.264, HEVC, VP8, VP9, AV1 (Pixel 8+, recent Samsung flagships)

> **Note**: Hardware acceleration availability varies by device manufacturer and Android version. H.264 is universally supported; HEVC/VP9 support is widespread on 2018+ devices.

### Android tracks, chapters, variants and speed

Run on an x86_64 API 34 emulator (SwiftShader, software H.264 decoder, goldfish decoder disabled), through `MediaInfoHandle` and the `VideoDecoderBackend` methods, not on a physical device. The emulator does not give repeatable runs: plain H.264 playback fails during the first ImageReader resize in 5 of 5 runs on main and 5 of 5 on this branch (issue 1981), so the existing bridge is the cause. With player creation retried in the test, 3 attempts per fixture gave full passes in 1 of 3 for MKV, 0 of 3 for MP4 and 1 of 3 for HLS. Earlier single full passes were seen for MKV, MP4 (mov_text) and HLS, but 3 consecutive passes were never reached, so these rows are unverified:

- Audio and subtitle tracks (language, title, forced, bitmap flag) are listed from ExoPlayer `Tracks` for MKV and MP4 (mov_text). Selecting an audio or subtitle track updates `selected_*` only after `onTracksChanged` confirms it. Embedded text cues arrive through `onCues`.
- HLS variants come from the tracks of the adaptive stream. `select_variant` caps `setMaxVideoBitrate` and `setMaxVideoSize`; `None` returns to automatic.
- `set_speed` rejects non finite values and values outside 0.25 to 4.0, and `speed` changes only after `onPlaybackParametersChanged`. A seek keeps the speed (about 1.8x measured at 2x).
- Chapters were read from MP3 ID3 `CHAP` frames only. The app uses media3 1.9.0 and the bridge 1.2.1, and neither exposes an MP4 or Matroska chapter list; MP4 chapter parsing was only added upstream in March 2026 (androidx/media issue 2803), after 1.9.0. Matroska chapters were empty in the test.
- Bitmap subtitle tracks are listed and refused for selection. They were not exercised on the emulator.
- The demo's GameActivity cannot start on the emulator because its Vulkan driver crashes, so the check ran through a plain test activity.
- When a run fails, ExoPlayer reports "Detaching surface timed out" and then a "Released state" error from the existing ImageReader resize path.

## Web

- **Browsers**:
  - Chrome 113+ / Edge 113+ (WebGPU stable)
  - Firefox 141+ (WebGPU stable, WebGL2 51+)
  - Safari 26.0+ (WebGPU stable, WebGL2 15+)
- **HLS Streaming**: Native support in Safari; hls.js for Chrome/Firefox/Edge
- **Codecs**: H.264 (universal), VP9 (Chrome/Firefox/Edge), HEVC (Safari), AV1 (Chrome 94+, Firefox 98+)
- **Requirements**:
  - Modern browser with WebAssembly support
  - `requestVideoFrameCallback` for frame-accurate sync (Chrome 83+, Safari 15.4+, Firefox 132+)

## Supported Formats

| Format | macOS | Linux | Windows | Android |
|--------|-------|-------|---------|---------|
| **Video** |||||
| H.264/AVC | Yes | Yes | Yes | Yes |
| H.265/HEVC | Yes | Yes | Yes* | Yes |
| VP8 | Yes | Yes | No | Yes |
| VP9 | Yes | Yes | No | Yes |
| AV1 | Yes (M3+) | Yes** | Yes** | Yes (newer) |
| **Audio** |||||
| AAC | Yes | Yes | Yes | Yes |
| MP3 | Yes | Yes | Yes | Yes |
| Opus | Yes | Yes | Yes | Yes |
| **Containers** |||||
| MP4/M4V | Yes | Yes | Yes | Yes |
| WebM | Rust demux + VideoToolbox (VP8 unsupported) | Yes | No | Yes |
| MKV | Rust demux + VideoToolbox | Yes | Partial | Yes |
| HLS (m3u8) | Yes | Yes | Yes | Yes |

\* Windows HEVC requires HEVC Video Extensions from Microsoft Store (included in Windows 11)
\*\* AV1 requires appropriate system codecs/plugins

> **Tip**: H.264 + AAC in MP4 container has the broadest compatibility across all platforms.

## Why Native Decoders Over FFmpeg?

lumina-video links no FFmpeg on any platform. The measured comparison on the Mac, where FFmpeg was removed, is in [ffmpeg-removal.md](ffmpeg-removal.md): VideoToolbox frames go straight to the GPU, playback of a 1080p MKV used 2.7 percent of a core against 19 percent through FFmpeg, and peak memory was 19 MB against 68 MB.

| Aspect | Native Decoder | FFmpeg |
|--------|---------------|--------|
| **HW Integration** | Direct API access | Abstraction layer overhead |
| **Memory Efficiency** | Optimal memory locations | Extra copy through libav buffers |
| **Power Consumption** | OS-optimized for battery | Higher power draw |
| **Binary Size** | Uses system libraries (0 MB) | +15-30 MB for FFmpeg libs |
| **Codec Updates** | Automatic via OS updates | Must rebuild/redeploy |

## Unsupported on macOS

| Container and codec | Result |
|---|---|
| VP8 in MKV or WebM | Not supported. No hardware decoder and no pure Rust decoder under an allowed licence. Opening it fails with `Unsupported format: VP8 video in MKV or WebM is not supported on this platform` |
| MPEG-2, MPEG-4 Part 2 in MKV | Not supported, same error naming the codec |
| AV1 in MKV or WebM | Works: VideoToolbox on M3 and later, `rav1d` software decode on earlier Macs |
| OGG containers | Not supported |

## Packaging Recommendations

**End users should never need to install separate video dependencies.**

| Platform | Recommendation |
|----------|---------------|
| **macOS** | VideoToolbox is a system framework — ship your `.app` as-is |
| **Windows** | Media Foundation is built-in. Document HEVC Extensions if needed |
| **Linux** | Declare GStreamer plugins as package dependencies in `.deb`/`.rpm` |
| **Android** | MediaCodec is part of Android. ExoPlayer is bundled in your APK |
