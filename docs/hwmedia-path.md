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
| frame mapping | `hwmedia_video.rs` | hwmedia `Cpu` NV12 or P010 to `CpuFrame`, hwmedia `DmaBuf` to `LinuxGpuSurface`. |
| demux | `mkv.rs`, `http_range.rs` | Taken unchanged from the issue 1987 branch so the two branches merge without a conflict. MP4 is not there yet. |

The decode loop is the existing `DecodeThread`. `HwmediaDecoder::decode_next` blocks inside the decode thread, never on the render thread: it submits at most what the decoder accepts (`SubmitError::Full` hands the chunk back), polls, and returns one frame.

## Copies per frame on Linux

Counted for 8 bit 4:2:0 content, one count is one pass over the whole frame in host or device memory.

| Route | Copies | Where |
| --- | --- | --- |
| GStreamer today, `uridecodebin ! videoconvert ! appsink` with nvh265dec | 6 | decoder surface to system memory (PCIe), videoconvert into the appsink buffer, `to_vec` of the Y plane, `to_vec` of the UV plane, a deep clone of both planes in `FrameScheduler::get_next_frame` for every poll (the scheduler returns `current_frame.clone()` also when it holds the frame), and the row padding plus staging copy in `write_texture` |
| hwmedia NVDEC to CPU frame, this issue step 2 | 5 | `cuMemcpy2D` device to host (PCIe, one per plane), `split_off` of the chroma half from the single hwmedia plane, `pad_rows` when the pitch is not 256 aligned, the wgpu staging copy in `write_texture`, then the host to device upload |
| hwmedia NVDEC, scheduler fixed (step 3) | the above minus the per poll deep clone | frames are handed out by reference count |
| hwmedia NVDEC to Vulkan external memory (step 2, zero copy) | 0 over PCIe, 2 on the GPU | NVDEC output to an exportable CUDA allocation (device to device), imported in Vulkan as a buffer, then copied to the plane textures. NVDEC surfaces themselves cannot be exported, so one device local copy is the floor on NVIDIA without sampling from the decoder's own memory |
| hwmedia VA-API DMABuf | 0 | `vaExportSurfaceHandle` gives DMABuf planes, `gpu_video.rs` already imports `LinuxGpuSurface` through external memory with the DRM format modifier |

PCIe traffic is the number that matters for a 1632p HEVC stream: a 2900x1632 NV12 frame is 7.1 MB, so the CPU route moves 213 MB per second at 30 fps in each direction.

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

Filled in at the end of the work.
