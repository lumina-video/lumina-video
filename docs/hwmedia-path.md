# Shortest hardware decode path through hwmedia

Issue 2017. This is the plan and the measurements for playing a file with hardware decode and no GStreamer and no FFmpeg. The platform by platform follow ups stay in issue 1979.

## The path

```
file or http url
  -> mkv::MkvFile (pure Rust demux, shared with the macOS FFmpeg removal work)
  -> Chunk { Annex B, pts_us, key }          (length prefixes rewritten in place, parameter sets from hvcC or avcC in the config)
  -> hwmedia::VideoDecoder submit / poll     (NVDEC on NVIDIA, VA-API on Intel and AMD)
  -> hwmedia VideoFrame
  -> lumina VideoFrame (DecodedFrame::Cpu today, DecodedFrame::Linux for DMABuf later)
  -> FrameQueue -> FrameScheduler::get_next_frame -> gpu_video::VideoRenderer::import_frame on the caller's wgpu device
  -> draw
```

Pieces, all in `lumina-video-core` behind the `hwmedia` feature (off by default):

| Piece | File | Job |
| --- | --- | --- |
| `HwmediaDecoder` | `hwmedia_video.rs` | `VideoDecoderBackend`. Opens the demuxer, asks `Capabilities::check` first, opens `VideoDecoder`, feeds it, polls it. No capability: `open` fails with `VideoError::UnsupportedFormat` and the existing path stays in charge. hwmedia has no software path, so there is nothing to fall back to inside it. |
| frame mapping | `hwmedia_video.rs` | hwmedia `Cpu` NV12 to `CpuFrame`. P010 and DMABuf frames are refused with an error until the zero copy follow ups land. |
| demux | `mkv.rs`, `http_range.rs` | Taken unchanged from the issue 1987 branch so the two branches merge without a conflict. MP4 is not there yet. |

The decode loop is the existing `DecodeThread`. `HwmediaDecoder::decode_next` blocks inside the decode thread, never on the render thread: it submits at most what the decoder accepts (`SubmitError::Full` hands the chunk back), polls, and returns one frame.

## Copies per frame on Linux

Counted for 8 bit 4:2:0 content. One count is one pass over the whole frame in host memory unless the row says otherwise. The GStreamer rows are what ran on this machine: the zero copy pipeline is refused here (no `vapostproc`, the NVIDIA VA driver is hidden), so `ZeroCopyGStreamerDecoder` runs its CPU copy pipeline with nvh265dec.

| Route | Copies | Where |
| --- | --- | --- |
| GStreamer, nvh265dec, CPU copy pipeline, before the scheduler change | 4 plus 1 per poll | device to host download inside the pipeline, `to_vec` of the Y plane and of the UV plane (one pass together), the staging copy in `write_texture`, and a deep clone of both planes in every `FrameScheduler::get_next_frame` call that returns a frame |
| hwmedia NVDEC to CPU frame, this issue | 3 plus 1 per poll before the scheduler change, 3 after | `cuMemcpy2D` device to host into one vector, `split_off` of the chroma half (half a pass), the staging copy in `write_texture` |
| hwmedia NVDEC to Vulkan external memory | not built, planned 0 over PCIe and 2 on the GPU | see below |
| hwmedia VA-API DMABuf | planned 0 | `vaExportSurfaceHandle` gives DMABuf planes and `gpu_video.rs` already imports `LinuxGpuSurface`. Not run: hwmedia main has no VA-API yet and this machine has no Intel or AMD GPU |

The scheduler change is `CpuFrame.planes: Arc<Vec<Plane>>`. A poll that returns the held frame, or a frame that goes on to `PendingFrame`, now copies a pointer. `crates/lumina-video-core/tests/frame_sharing.rs` fails on the old code (three polls gave three allocations) and passes now. The player calls `poll_frame` once per tick (`video_player.rs update_frame`), there is no drain loop to fix in this tree.

NVIDIA zero copy, not implemented: NVDEC surfaces cannot be exported, so the floor is one device to device copy into a CUDA allocation made with `cuMemCreate` and an exportable handle, imported in Vulkan as a buffer through `VK_KHR_external_memory_fd`, then a buffer to texture copy. That needs hwmedia to hand out a `Native` CUDA frame kind (D5, D14 item 7, issue 1982) and an `import_to_wgpu` (D10) in the hwmedia repo. Filed as follow ups, see the issue list at the end.

PCIe traffic for a 2900x1632 NV12 frame is 7.1 MB, 213 MB per second at 30 fps each way on the CPU routes.

## What each platform needs

The shortest path on the others is the same shape: hwmedia gives a `Native` frame and `gpu_video.rs` imports it on the caller's device. Nothing is implemented for these in this issue. One issue per missing piece is filed from this document.

| Platform | Native frame | Import into wgpu | Missing |
| --- | --- | --- | --- |
| Linux NVIDIA | CUDA device memory (hwmedia has none yet) | Vulkan external memory, opaque fd, buffer to texture copy | hwmedia native NVDEC output, hwmedia `import_to_wgpu` for CUDA (step 2 here, on a hwmedia branch) |
| Linux VA-API | DMABuf | Done in `gpu_video.rs` (`import_dmabuf`) | hwmedia VA-API is not on hwmedia main yet, HEVC Main 10 and AV1 |
| macOS and iOS | IOSurface from VideoToolbox | Metal texture from the IOSurface through the wgpu Metal hal | hwmedia `import_to_wgpu` for IOSurface, lumina `MacOSGpuSurface` mapping |
| Windows | D3D11 shared handle from Media Foundation | Open the shared handle on the wgpu D3D12 device | hwmedia `import_to_wgpu` for D3D11, lumina `WindowsGpuSurface` mapping |
| Android | AHardwareBuffer from MediaCodec | `VK_ANDROID_external_memory_android_hardware_buffer` | hwmedia import, lumina `AndroidGpuSurface` mapping |
| webOS | None. The TV draws on its own plane (D21 presented output) | No texture. A transparent hole and `PresentTarget::Layer` | A lumina presented output player that never calls `import_frame` |

## Measurements

Machine: NVIDIA RTX PRO 6000 Blackwell on GPU1 only (`gpu-run 1`), driver 595.112.07, NVDEC through hwmedia main 69e35ae and through GStreamer nvh265dec and nvh264dec. Files are made by ffmpeg from `testsrc2` with the frame number burned in, 240 frames each, 30 fps, GOP 30 with 3 B frames for HEVC: `h264_1080p.mkv` 8 Mbps, `hevc_1632p.mkv` 2900x1632 19 Mbps, `hevc_2160p.mkv` 30 Mbps.

What runs: `crates/lumina-video-core/examples/hwmedia_bench.rs`, driven by `benches/hwmedia_paired.sh`. Each run opens the route, decodes 240 frames as fast as it can (GStreamer with `sync=false`, `drop=false`, so no clock pacing and no dropped frames), deep clones the planes once as the old scheduler did, imports each frame through `VideoRenderer::import_frame` on a wgpu device on GPU1 and waits for the queue. Submit, poll and map are measured inside `HwmediaDecoder`. Per file the script runs 6 rounds of A (hwmedia), B (GStreamer), A2 (hwmedia again), B2 (GStreamer again). A against A2 and B against B2 are the A/A control: the same binary, same route, interleaved. n is 12 runs per route and file. Times are ms per frame, as mean, p50, p99, averaged over the runs.

| File | Route | fps (mean, min to max) | A/A spread | CPU % of one core | decode call | submit | poll | map to CpuFrame | plane clone | import |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1080p H.264 | hwmedia | 1274 (1112 to 1385) | 1.3% | 137 | 0.33 / 0.17 / 1.41 | 0.000 / 0.000 / 0.002 | 0.000 / 0.000 / 0.001 | 0.042 / 0.033 / 0.135 | 0.091 / 0.073 / 0.314 | 0.325 / 0.308 / 0.821 |
| 1080p H.264 | GStreamer | 2013 (1946 to 2054) | 0.4% | 160 | 0.13 / 0.10 / 0.85 | | | | 0.054 / 0.046 / 0.230 | 0.312 / 0.299 / 0.707 |
| 1632p HEVC | hwmedia | 401 (374 to 421) | 0.6% | 125 | 1.22 / 0.60 / 4.13 | 0.001 / 0.000 / 0.002 | 0.000 / 0.000 / 0.001 | 0.098 / 0.085 / 0.303 | 0.271 / 0.259 / 0.745 | 0.650 / 0.616 / 1.310 |
| 1632p HEVC | GStreamer | 836 (830 to 840) | 0.0% | 119 | 0.47 / 0.21 / 2.08 | | | | 0.139 / 0.111 / 0.675 | 0.584 / 0.546 / 1.315 |
| 2160p HEVC | hwmedia | 232 (215 to 245) | 1.2% | 126 | 2.13 / 0.97 / 7.18 | 0.001 / 0.001 / 0.003 | 0.000 / 0.000 / 0.001 | 0.213 / 0.174 / 0.664 | 0.760 / 0.742 / 1.649 | 0.726 / 0.690 / 1.354 |
| 2160p HEVC | GStreamer | 506 (501 to 508) | 0.2% | 112 | 1.06 / 0.43 / 4.15 | | | | 0.345 / 0.288 / 1.225 | 0.566 / 0.528 / 1.167 |

The A/A spread is the gap between the two interleaved halves of the same route as a share of their mean. Every route and file is within 1.3%, so a difference under about 2% between routes would not be a finding. The differences here are 37% to 55%, far outside it.

What the numbers say:

1. On this machine neither decode route is slow. Both decode a 1632p 19 Mbps HEVC stream at several hundred frames per second, so the 2 s per frame seen in a downstream player is not decode time here. It is not reproduced by this benchmark, which has no egui, no clock pacing and no audio. The plane clone costs 0.14 to 0.76 ms per frame, which is small next to 33 ms but is a per poll cost that scales with every extra poll and with 4K, and it is gone after the Arc change.
2. hwmedia is slower than GStreamer on this hardware, about half the frame rate. The per frame cost of the hwmedia calls themselves is nothing (submit and poll under 3 microseconds, the work is in the decode call that waits for its worker thread). Likely reasons, unverified: hwmedia blocks per picture on `cuMemcpy2D` into a fresh vector on its worker, one picture in flight (`ulMaxNumDecodeSurfaces` is 1 and `ulMaxDisplayDelay` 0 in `nvidia/decoder.rs`), while nvh265dec keeps several in flight. That is a hwmedia change, filed below.
3. GStreamer here is the CPU copy pipeline, not the zero copy one (`mode=CpuCopy`). The benchmark records the mode.
4. `order_breaks` is 1 for every GStreamer run and 0 for hwmedia: one frame has a pts that is not greater than the one before it. Cause not investigated, it does not affect the fps.

## Conformance

`crates/lumina-video-core/tests/hwmedia_path.rs` decodes two 320x240 streams (H.264 and HEVC with B frames, 30 frames each) that carry a binary frame counter in the top rows:

| Check | Result |
| --- | --- |
| Frame numbers 0 to 29 in order, read back from the decoded luma | pass, NVDEC on GPU1, both codecs |
| FNV hash of all 30 NV12 frames equals the hash of ffmpeg's own NV12 decode of the same file | pass, bit exact, both codecs |
| The same frames through `VideoRenderer::import_frame` and a draw on lavapipe, counter read back from the RGBA pixels | pass, both codecs |
| No hardware path: open fails with a message naming hwmedia | pass, empty backend |
| Missing file is an open error | pass |

The hardware part runs only when the capability query lists H.264 and HEVC decode, otherwise the test returns early. The NVDEC output is not rendered on the NVIDIA device in the test (the render check uses lavapipe, as the existing gpu tests do); the benchmark imports every NVDEC frame on the GPU1 device without error.

Gates on the final head: see the report on issue 2017.

## Follow ups

Filed from this document, goal g1, one per missing piece: native NVDEC output and CUDA to Vulkan import in hwmedia, NVDEC pipelining in hwmedia, VA-API frames through the lumina route once hwmedia has it, and one each for VideoToolbox, Media Foundation, MediaCodec and webOS presented output in lumina. Issue 1979 stays the umbrella for MoQ and the platform slices.
