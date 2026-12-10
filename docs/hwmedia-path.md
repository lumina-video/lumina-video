# Hardware decode through hwmedia

Hardware decode in lumina goes through one call, `hwmedia::default_backend()`, with no per platform code in lumina. FFmpeg is the demuxer, the audio decoder and the software fallback, and the Linux GStreamer path is removed. This document says how the two meet, what was measured, and what is not done.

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

`audio_policy` picks the default audio track by what can be played, not by the container's default flag. Its decoder query is now FFmpeg's: a track is playable when `AudioDecoderProvider::supports` accepts the stream (`decoder_query` in `media_decoder.rs`), and the sink is the stereo PCM output of the FFmpeg audio thread. `tracks_from_info` sets `AudioTrack::unavailable` with the reason for tracks nothing decodes, `MediaInfo::selected_audio` is the ranked pick, and `MediaAudioDecoder::open` opens the same track, so the track reported as selected is the track that plays. The old GStreamer element name query and the recorded sink caps are gone. Support is judged per stream, so two tracks of one codec can differ.

`AudioTrack::unavailable` is `None` when the provider accepted the stream. Android and iOS also leave it `None` when they report no rejection reason, so `None` does not promise the track plays there. `MediaInfo::active_variant` is the variant the adaptive controller is playing now, and `MediaInfo::selected_variant` is the variant the user pinned, or `None` for automatic.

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

The platform decoders stay where they are on macOS, iOS, Android and Windows. Android and iOS start their native decoders directly. On macOS and Linux with `hwmedia` enabled, hwmedia is tried first through the provider and FFmpeg plays what it cannot. On Windows, Media Foundation is tried first when `windows-native-video` is enabled, and FFmpeg is the fallback. Windows hwmedia returns CPU NV12 frames. Zero copy frames need an import per platform, and only the Apple one is mapped here.

| Platform | Native frame | Import into wgpu | Missing |
| --- | --- | --- | --- |
| Linux NVIDIA | CUDA device memory | Vulkan external memory | hwmedia native NVDEC output and `import_to_wgpu` |
| Linux VA-API | DMABuf | Done in `gpu_video.rs` (`import_dmabuf`) | hwmedia VA-API frames through this route |
| macOS and iOS | IOSurface from VideoToolbox | Done: `hwmedia_video.rs` maps IOSurface frames to `MacOSGpuSurface` and `gpu_video.rs` imports them into wgpu | Provider selection on iOS, where the native decoder starts directly |
| Windows | D3D11 shared handle | D3D12 open of the shared handle | hwmedia import, lumina `WindowsGpuSurface` mapping |
| Android | AHardwareBuffer | `VK_ANDROID_external_memory_android_hardware_buffer` | hwmedia import, lumina `AndroidGpuSurface` mapping |
| webOS | None, the TV draws on its own plane | No texture | A presented output player |

## Features

| Feature | Crate | Effect |
| --- | --- | --- |
| `ffmpeg` (default in core) | `lumina-video-core` | Demux, audio decode and software video decode |
| `hwmedia` (off) | `lumina-video-core`, `lumina-video` | `HwmediaVideoProvider` and the `hwmedia` dependency. Native targets only |

## Web (wasm32)

On wasm32 the player does not use hwmedia. FFmpeg is not built for the browser, and a Rust demuxer would cover only a few of the containers FFmpeg opens, so the browser keeps its own playback through `HTMLVideoElement`. The `hwmedia` feature builds on native targets only.

The earlier wasm32 route (a Rust Matroska demux and a WebCodecs decoder, tested in headless Chrome) was removed for that reason.

## Measurements

Machine: NVIDIA RTX PRO 6000 Blackwell on GPU1 only (`gpu-run 1`), driver 595.112.07, NVDEC through hwmedia 0.1.0. Files are made by ffmpeg from `testsrc2` with the frame number burned in, 240 frames each, 30 fps: `h264_1080p.mkv` 8 Mbps, `hevc_1632p.mkv` 2900x1632 19 Mbps, `hevc_2160p.mkv` 30 Mbps. Tool: `crates/lumina-video-core/examples/hwmedia_bench/`, driven by `benches/hwmedia_paired.sh`. Each run opens `MediaVideoDecoder`, decodes 240 frames as fast as it can, deep clones the planes once, imports each frame through `VideoRenderer::import_frame` and waits for the queue. Route A is hwmedia, route B is FFmpeg software with hardware switched off. A, B, A2, B2 are interleaved so A against A2 is the control.

The numbers from the earlier comparison with the removed Linux decoder are dropped with it.

### Download copy before the pinned ring

The claim was that hwmedia runs at about half the frame rate of the older GStreamer path at 1632p HEVC because of a blocking device to host copy per frame. Before hwmedia c5a68d5 the copy is not on the caller's thread. `read_frame` in hwmedia's `nvidia/decoder.rs` runs in the NVDEC display callback on the decoder worker thread, with two synchronous `cuMemcpy2D` calls into pageable host vectors, and the caller reads finished frames from a queue of 8. A frame costs the caller one `poll`, one `split_off` of the chroma half and the `write_texture` staging copy.

Machine: RTX PRO 6000 on GPU1 only, host load 20 to 25 during these rounds (the first round, load 33 to 58, is discarded: A against A2 spread was over 10 percent). 240 frames, 5 rounds of A, B, A2, B2, medians in frames per second, spread is min to max. Files made with ffmpeg testsrc2: `hevc_1632p.mkv` 2900x1632 19 Mbps, `h264_1080p.mkv` 8 Mbps. A and A2 are hwmedia, B and B2 are FFmpeg software.

| Run | A | A2 | B | B2 | A against A2 |
| --- | --- | --- | --- | --- | --- |
| 1632p HEVC, decode, clone, import | 396 (387 to 450) | 404 (369 to 422) | 284 (224 to 334) | 274 (232 to 319) | 2 percent |
| 1080p H.264, decode, clone, import | 1142 (1102 to 1245) | 1125 (736 to 1235) | 1518 (1330 to 1632) | 1435 (295 to 1653) | 1.5 percent |
| 1632p HEVC, decode only (`BENCH_DECODE_ONLY=1`) | 538 (390 to 608) | 538 (383 to 578) | 550 (212 to 595) | 543 (239 to 580) | 0 percent |
| 1080p H.264, decode only | 1321 (1054 to 1379) | 1383 (1169 to 1504) | 1705 (1586 to 1830) | 1800 (1499 to 1866) | 5 percent |

CPU use per run (percent of one core): 1632p hwmedia 132 to 136, software 389 to 410; 1080p hwmedia 139 to 143, software 640 to 643.

Per stage p50 and p99 in ms, 1632p HEVC, hwmedia: decode wait 0.39 and 4.1, plane clone 0.27 and 0.94 (bench only), import and wait 0.70 and 2.1. Software: 1.18 and 1.94, 1.07 and 1.87, 0.66 and 1.38. 1080p H.264 hwmedia: 0.05 to 0.30 and 1.8, 0.08 and 0.39, 0.31 and 0.74; software 0.21 and 1.28, 0.05 and 0.34, 0.23 and 0.86.

Result: at 1632p HEVC hwmedia is about 1.4 times the software path, not half, and uses a third of the CPU. At 1080p H.264 it is 25 percent slower in frames per second because the software decoder runs six threads on this CPU for a simple synthetic stream, which is also why its CPU use is 640 percent. Decode only shows the same gap at 1080p (hwmedia 1350, software 1750) and none at 1632p (both about 540), so the limit is the decoder side and not the import.

Where the time goes at 1632p: the worker thread's two `cuMemcpy2D` calls into pageable memory move 7.1 MB a frame and cap decode only at about 540 frames a second (1.85 ms a frame, about 3.8 GB/s). The caller adds import and wait at 0.7 ms, the `split_off` and staging copy, which brings the full path to about 400. The remaining fix is in the hwmedia repo, not in lumina: copy into pinned host memory or hand out the CUDA device frame (`OutputPreference::Native`, which keeps 32 output surfaces) and `NvidiaBackend::export_dma_buf`, then import the DMABuf through the `LinuxGpuSurface` path. Neither was changed here because nothing in lumina's thread blocks on the copy, so a change inside lumina could not beat the A against A2 spread.

The tool prints load and CPU pressure beside each run (`benches/hwmedia_paired.sh`) and `BENCH_DECODE_ONLY=1` skips the clone and import stages.

### Pinned asynchronous download

lumina pins hwmedia at `c5a68d5` on hwmedia main (`crates/lumina-video-core/Cargo.toml`), the first commit with this change (new `nvidia/download.rs`, `read_frame` and the display callback in `nvidia/decoder.rs`). NVDEC CPU output now copies each surface with `cuMemcpy2DAsync` on a dedicated stream into a ring of 3 pinned host buffers (`cuMemHostAlloc`) with one event per slot. The display callback returns once the copy is queued and the surface stays mapped until its frame lands, two frames behind the decoder, with 4 decode surfaces instead of 2. Each frame is read out of its slot after `cuEventSynchronize`, which is where an asynchronous copy error is reported (as an `Event::Error`).

Paired with `BENCH_DECODE_ONLY=1`, GPU1 only, 6 alternating rounds of old, new, old, new, the old and new builds being the same lumina bench linked against hwmedia before and after the change. Every run printed `Hardware { backend: "hwmedia:nvidia" }`, a run that fell back to software was rejected and retried. Load 23 to 35 during the rounds, printed beside each run in the raw output.

| Decode only | old (8520153) | old (A/A) | new (c5a68d5) | new (A/A) | old against old | new against old |
| --- | --- | --- | --- | --- | --- | --- |
| 1632p HEVC, fps | 538 (491 to 593) | 518 (331 to 602) | 655 (504 to 685) | 663 (525 to 679) | 4 percent | +23 percent |
| 1080p H.264, fps | 1344 (1261 to 1483) | 1290 (1129 to 1477) | 1602 (1515 to 1686) | 1625 (1586 to 1697) | 4 percent | +20 percent |
| CPU percent of one core, 1632p and 1080p | 70 and 98 | 82 and 102 | 56 and 63 | 54 and 64 | | |

The table is the run on the rebased head (load 23 to 35). Two earlier runs agree: before the rebase at load 5 to 41, 1632p 445 and 470 old against 607 and 586 new, 1080p 1327 and 1326 against 1622 and 1636; with the non blocking stream variant at load 12 to 27, 1632p 561 and 573 against 669 and 657, 1080p 1234 and 1225 against 1593 and 1589. All three put the gain outside the A/A spread. The stream is created blocking, not non blocking, because a non blocking stream let the copy race the decoder's own writes to the surface and `nvidia_native` flaked in 2 of 3 runs; blocking it passed 12 of 12.

Tests on hwmedia c5a68d5: the error path test creates its own CUDA context, which hangs a lib test binary that already holds contexts from the other tests (cuInit from the NVIDIA VA-API driver library load against `dlsym`, seen with gdb), so it runs as a child process of the test binary. The full suite on GPU1 with `nvidia conformance wgpu vkvideo-av1`: 217 passed, 0 failed. `vulkan_video_decode` and `vulkan_video_timing` crash with SIGSEGV on hwmedia main as well as on this branch, so they are not caused by the change.

The gain is well outside both A/A spreads. Frame bytes are unchanged, and the hwmedia stream conformance against ffmpeg checksums and the NVDEC conformance suite pass on the new path.

What is still in the path: the final copy out of the pinned slot into the frame's `Vec` (one pass, 7.1 MB at 1632p), then lumina's `split_off` and the staging copy in `write_texture`. The zero copy fix (`OutputPreference::Native` then DMABuf import) is the way to remove those.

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

Native NVDEC output and CUDA to Vulkan import in hwmedia, NVDEC pipelining in hwmedia, VA-API frames through the lumina route, and one each for VideoToolbox, Media Foundation, MediaCodec and webOS presented output in lumina.
