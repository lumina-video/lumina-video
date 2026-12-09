# Hardware decode through hwmedia

Issue 2017. Hardware decode in lumina goes through one call, `hwmedia::default_backend()`, with no per platform code in lumina. FFmpeg is the demuxer, the audio decoder and the software fallback, and the Linux GStreamer path is removed. This document says how the two meet, what was measured, and what is not done.

## The path

```
file or http url
  -> media_backend::Demuxer                 (FFmpeg libavformat, ffmpeg_media.rs)
  -> StreamInfo { codec, extradata, size, bit depth }
  -> MediaVideoDecoder::pick_decoder
       for each provider in MediaProviders::hardware_video:
         supports(stream)  -> Ok: open it, decode_path = Hardware { backend: "hwmedia:<provider>" }
                              Err(why): decode_path = Software, reason = CapabilityQuery(why)
       software_video (FFmpeg) otherwise
  -> VideoDecode::send(packet) / receive()
  -> DecodedVideo -> lumina VideoFrame (DecodedFrame::Cpu today)
  -> FrameQueue -> FrameScheduler::get_next_frame -> gpu_video::VideoRenderer::import_frame on the caller's wgpu device
```

`HwmediaVideoProvider` (`hwmedia_video.rs`, feature `hwmedia`) is a `VideoDecoderProvider` pushed onto `MediaProviders::hardware_video` by `default_providers()`. Its `supports` builds a `VideoDecoderConfig` from the stream (codec, size, 8 bit, Annex B) and asks `Capabilities::check` against `hwmedia::default_backend()`. Its `open` opens the hwmedia `VideoDecoder`. `send` turns each packet into a `Chunk` (length prefixed NAL units to Annex B, parameter sets from avcC or hvcC put in front of every key frame) and `receive` polls the hwmedia instance and maps NV12 to a `CpuFrame`. It does not touch the container: the demuxer is FFmpeg for MKV, MP4, HLS and everything else FFmpeg opens.

`decode_path` reports `Hardware { backend: "hwmedia:<provider>" }` when hwmedia decodes (the provider is the entry hwmedia's capability table names: nvidia, vaapi, v4l2, webos, or the platform one) and `Software` with the reason when FFmpeg decodes: no hardware for the codec, a 10 bit stream, hwmedia refused the config, the host turned hardware off, or the hardware failed to open. `FallbackDecoder` in `decode_path.rs` is the same hand over used when hardware fails.

## Audio track choice

`audio_policy` picks the default audio track by what can be played, not by the container's default flag. Its decoder query is now FFmpeg's: a track is playable when `AudioDecoderProvider::supports` accepts the stream (`decoder_query` in `media_decoder.rs`), and the sink is the stereo PCM output of the FFmpeg audio thread. `tracks_from_info` sets `AudioTrack::unavailable` with the reason for tracks nothing decodes, `MediaInfo::selected_audio` is the ranked pick, and `MediaAudioDecoder::open` opens the same track, so the track reported as selected is the track that plays. The old GStreamer element name query and the recorded sink caps are gone.

## Copies per frame on Linux

Counted for 8 bit 4:2:0 content, one count is one pass over the whole frame in host memory.

| Route | Copies | Where |
| --- | --- | --- |
| hwmedia NVDEC to CPU frame | 3 | `cuMemcpy2D` device to host into one vector, `split_off` of the chroma half (half a pass), the staging copy in `write_texture`. The scheduler hands the frame out by `Arc`, so polls add none |
| FFmpeg software | 3 or more | decoder output, plane copy into `CpuFrame`, the staging copy in `write_texture` |
| hwmedia NVDEC to Vulkan external memory | not built, planned 0 over PCIe and 2 on the GPU | see below |
| hwmedia VA-API DMABuf | planned 0 | `vaExportSurfaceHandle` gives DMABuf planes and `gpu_video.rs` already imports `LinuxGpuSurface`. Not run here: this machine has no Intel or AMD GPU |

NVIDIA zero copy is not implemented: NVDEC surfaces cannot be exported, so the floor is one device to device copy into a CUDA allocation with an exportable handle, imported in Vulkan as a buffer, then a buffer to texture copy. That needs hwmedia to hand out a native CUDA frame and an `import_to_wgpu` in the hwmedia repo.

## What each platform needs

The platform decoders stay where they are on macOS, iOS, Android and Windows. On those targets `hwmedia` is also tried first through the same provider, so the call is the same everywhere, and the platform decoder or FFmpeg plays what hwmedia cannot. Zero copy frames need an import per platform, none is implemented here.

| Platform | Native frame | Import into wgpu | Missing |
| --- | --- | --- | --- |
| Linux NVIDIA | CUDA device memory | Vulkan external memory | hwmedia native NVDEC output and `import_to_wgpu` |
| Linux VA-API | DMABuf | Done in `gpu_video.rs` (`import_dmabuf`) | hwmedia VA-API frames through this route |
| macOS and iOS | IOSurface from VideoToolbox | Metal texture from the IOSurface | hwmedia import, lumina `MacOSGpuSurface` mapping |
| Windows | D3D11 shared handle | D3D12 open of the shared handle | hwmedia import, lumina `WindowsGpuSurface` mapping |
| Android | AHardwareBuffer | `VK_ANDROID_external_memory_android_hardware_buffer` | hwmedia import, lumina `AndroidGpuSurface` mapping |
| webOS | None, the TV draws on its own plane | No texture | A presented output player |

## Features

| Feature | Crate | Effect |
| --- | --- | --- |
| `ffmpeg` (default in core) | `lumina-video-core` | Demux, audio decode and software video decode |
| `hwmedia` (off) | `lumina-video-core`, `lumina-video` | `HwmediaVideoProvider` and the `hwmedia` dependency. Builds on every native target and on wasm32 |

## Web (wasm32)

On wasm32 there is no FFmpeg, no blocking and no HTTP range reader. `hwmedia_mkv::HwmediaDecoder` plays a Matroska file that the caller fetched whole: `HwmediaDecoder::open_bytes_with(bytes, &backend, HwmediaOptions)`, where `backend` is `hwmedia::web::shared_backend()` after `.probe().await`. The Matroska demux (`mkv.rs`) is pure Rust and only compiled for wasm32. `decode_next` returns `Ok(None)` when WebCodecs has no frame yet, so the caller polls it from its own async loop. Frames come out as RGBA, the only conversion WebCodecs offers. `allow_not_hardware` is an option because a browser may report its decoder as not hardware.

Test: `tests/hwmedia_web.rs` decodes the H.264 counter fixture in headless Chrome on the real WebCodecs backend, 30 frame numbers in order from the RGBA pixels. Hardware decode in a browser, HEVC in the browser, range reads and seeking, and use by the egui web player are not done.

## Measurements

Machine: NVIDIA RTX PRO 6000 Blackwell on GPU1 only (`gpu-run 1`), driver 595.112.07, NVDEC through hwmedia 0.1.0. Files are made by ffmpeg from `testsrc2` with the frame number burned in, 240 frames each, 30 fps: `h264_1080p.mkv` 8 Mbps, `hevc_1632p.mkv` 2900x1632 19 Mbps, `hevc_2160p.mkv` 30 Mbps. Tool: `crates/lumina-video-core/examples/hwmedia_bench/`, driven by `benches/hwmedia_paired.sh`. Each run opens `MediaVideoDecoder`, decodes 240 frames as fast as it can, deep clones the planes once, imports each frame through `VideoRenderer::import_frame` and waits for the queue. Route A is hwmedia, route B is FFmpeg software with hardware switched off. A, B, A2, B2 are interleaved so A against A2 is the control.

The numbers from the earlier comparison with the removed Linux decoder are dropped with it. The new table and the decode_path lines are in the report on issue 2017.

## Conformance

`tests/hwmedia_path.rs`:

| Check | Result |
| --- | --- |
| H.264 and HEVC counter streams decode in hardware, `decode_path` is `Hardware { backend: "hwmedia:..." }` | NVDEC on GPU1 |
| Frame numbers 0 to 29 in order, FNV hash of the NV12 equals ffmpeg's own decode, counter read back from lavapipe pixels | pass |
| Empty hwmedia backend: plays in software, reason names hwmedia | pass |
| 10 bit HEVC: plays in software, reason names the depth | pass |
| Host turns hardware off: software, `HardwareDisabledByHost` | pass |
| `CorePlayer` plays the file and `decode_path()` says hardware | pass |

The hardware tests return early when the capability query does not list H.264 and HEVC decode.

## Follow ups

Native NVDEC output and CUDA to Vulkan import in hwmedia, NVDEC pipelining in hwmedia, VA-API frames through the lumina route, and one each for VideoToolbox, Media Foundation, MediaCodec and webOS presented output in lumina. Issue 1979 stays the umbrella for MoQ and the platform slices.
