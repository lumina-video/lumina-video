use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

#[cfg(not(target_arch = "wasm32"))]
use std::thread;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

#[cfg(any(target_os = "linux", target_os = "macos", target_os = "ios"))]
use hwmedia::NativeKind;
use hwmedia::{
    Backend, Chunk, Codec, ConfigInfo, Direction, Event, FlushId, FrameData, Media, NativeFrame,
    OutputPreference, Packaging, PixelFormat as HwFormat, Plane as HwPlane, SideData, SubmitError,
    VideoDecoder, VideoDecoderConfig, VideoFrame as HwFrame,
};

use crate::media_backend::{
    ticks_to_duration, DecodedVideo, DecoderOptions, MediaError, Packet, RawCodec, RawVideoDecoder,
    RawVideoSpec, Receive, StreamInfo, VideoDecode, VideoDecoderProvider,
};
#[cfg(any(target_os = "macos", target_os = "ios"))]
use crate::video::MacOSGpuSurface;
use crate::video::{CpuFrame, DecodedFrame, PixelFormat, Plane};
#[cfg(target_os = "linux")]
use crate::video::{DmaBufPlane, LinuxGpuSurface};

#[cfg(not(target_arch = "wasm32"))]
const POLL_IDLE: Duration = Duration::from_micros(200);
#[cfg(not(target_arch = "wasm32"))]
const STALL_LIMIT: Duration = Duration::from_secs(5);
#[cfg(not(target_arch = "wasm32"))]
const PENDING_LIMIT: usize = 32;

#[cfg(any(target_os = "macos", target_os = "ios"))]
const MAX_DEPTH: u8 = 8;
#[cfg(any(target_os = "macos", target_os = "ios"))]
const MAX_DEPTH_LABEL: &str = "8 bit";
#[cfg(not(any(target_os = "macos", target_os = "ios")))]
const MAX_DEPTH: u8 = 10;
#[cfg(not(any(target_os = "macos", target_os = "ios")))]
const MAX_DEPTH_LABEL: &str = "8 and 10 bit";

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn output_for(_bit_depth: u8) -> OutputPreference {
    OutputPreference::Native
}
#[cfg(not(any(target_os = "macos", target_os = "ios")))]
fn output_for(bit_depth: u8) -> OutputPreference {
    OutputPreference::Cpu(if bit_depth > 8 {
        HwFormat::P010
    } else {
        HwFormat::Nv12
    })
}

use crate::annexb::{headers_of, AnnexB, NalCodec as Kind};

fn hw_codec(kind: Kind) -> Codec {
    match kind {
        Kind::Avc => Codec::H264,
        Kind::Hevc => Codec::Hevc,
    }
}

struct Plan {
    config: VideoDecoderConfig,
    annex_b: AnnexB,
}

fn plan_for(stream: &StreamInfo) -> Result<Plan, String> {
    let kind = Kind::of(&stream.codec)
        .ok_or_else(|| format!("hwmedia route plays H.264 and HEVC, not {}", stream.codec))?;
    let headers = headers_of(kind, &stream.extradata);
    let depth = headers
        .as_ref()
        .map_or(0, |h| h.bit_depth)
        .max(stream.bit_depth.unwrap_or(8));
    if depth > MAX_DEPTH {
        return Err(format!(
            "hwmedia route plays {MAX_DEPTH_LABEL} video, this stream is {depth} bit"
        ));
    }
    let bit_depth = if depth > 8 { 10 } else { 8 };
    let sets = headers.as_ref().map(|h| h.sets.clone()).unwrap_or_default();
    let config = VideoDecoderConfig {
        codec: hw_codec(kind),
        width: stream.width,
        height: stream.height,
        bit_depth,
        packaging: Packaging::AnnexB,
        side_data: if sets.is_empty() {
            Vec::new()
        } else {
            vec![SideData::ParameterSets(sets)]
        },
        output: output_for(bit_depth),
        allow_not_hardware: false,
        ..Default::default()
    };
    Ok(Plan {
        config,
        annex_b: AnnexB::new(kind, headers.as_ref()),
    })
}

fn map_frame(frame: HwFrame) -> Result<DecodedVideo, MediaError> {
    let pts = Duration::from_micros(frame.pts_us.max(0) as u64);
    let (width, height) = (frame.width, frame.height);
    let format = match &frame.data {
        FrameData::Native(native) => {
            return Ok(DecodedVideo {
                pts,
                frame: native_surface(native, width, height)?,
                side: Default::default(),
            })
        }
        FrameData::Cpu { format, .. } => *format,
    };
    let FrameData::Cpu { planes, .. } = frame.data else {
        return Err(MediaError::Unsupported("unexpected frame kind".into()));
    };
    let mut planes = planes.into_iter();
    let first = planes
        .next()
        .ok_or_else(|| MediaError::Decode("hwmedia frame has no plane".into()))?;
    let cpu = match format {
        HwFormat::Rgba8 => CpuFrame::new(
            PixelFormat::Rgba,
            frame.width,
            frame.height,
            vec![Plane {
                data: first.data,
                stride: first.stride,
            }],
        ),
        HwFormat::Nv12 | HwFormat::P010 => {
            let (luma, chroma) = match planes.next() {
                Some(chroma) => (first, chroma),
                None => split_contiguous(first, frame.height as usize)?,
            };
            let target = if format == HwFormat::P010 {
                PixelFormat::P010
            } else {
                PixelFormat::Nv12
            };
            CpuFrame::new(
                target,
                frame.width,
                frame.height,
                vec![
                    Plane {
                        data: luma.data,
                        stride: luma.stride,
                    },
                    Plane {
                        data: chroma.data,
                        stride: chroma.stride,
                    },
                ],
            )
        }
        other => {
            return Err(MediaError::Unsupported(format!(
                "hwmedia frame format {other:?}"
            )))
        }
    };
    Ok(DecodedVideo {
        pts,
        frame: DecodedFrame::Cpu(cpu),
        side: Default::default(),
    })
}

#[cfg(target_os = "linux")]
fn drm_pixel_format(fourcc: u32) -> Option<PixelFormat> {
    match &fourcc.to_le_bytes() {
        b"NV12" => Some(PixelFormat::Nv12),
        b"YU12" => Some(PixelFormat::Yuv420p),
        b"AR24" | b"XR24" => Some(PixelFormat::Bgra),
        b"AB24" | b"XB24" => Some(PixelFormat::Rgba),
        _ => None,
    }
}

fn native_surface(
    native: &NativeFrame,
    width: u32,
    height: u32,
) -> Result<DecodedFrame, MediaError> {
    match native.kind {
        #[cfg(target_os = "linux")]
        NativeKind::DmaBuf => {
            let format = drm_pixel_format(native.drm_fourcc).ok_or_else(|| {
                MediaError::Unsupported(format!(
                    "DMABuf fourcc {:#x} has no lumina pixel format",
                    native.drm_fourcc
                ))
            })?;
            let owner = native
                .owner
                .clone()
                .ok_or_else(|| MediaError::Decode("DMABuf frame without an owner".into()))?;
            let planes: Vec<DmaBufPlane> = native
                .dma_planes
                .iter()
                .map(|p| DmaBufPlane {
                    fd: p.fd,
                    offset: u64::from(p.offset),
                    stride: p.stride,
                    size: 0,
                })
                .collect();
            let single_fd = planes.len() > 1 && planes.iter().all(|p| p.fd == planes[0].fd);
            // SAFETY: the owner holds the exported surface and its file descriptors for as long as the surface lives.
            let surface = unsafe {
                LinuxGpuSurface::new(
                    planes,
                    width,
                    height,
                    format,
                    native.drm_modifier,
                    single_fd,
                    None,
                    owner,
                )
            };
            Ok(DecodedFrame::Linux(surface))
        }
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        NativeKind::IoSurface | NativeKind::CvPixelBuffer => {
            let surface = hwmedia::apple::io_surface_handle(native)
                .filter(|h| *h != 0)
                .ok_or_else(|| MediaError::Decode("frame has no IOSurface behind it".into()))?;
            let owner = native
                .owner
                .clone()
                .ok_or_else(|| MediaError::Decode("native frame without an owner".into()))?;
            // SAFETY: the owner keeps the CVPixelBuffer, and with it the IOSurface, alive for the surface's lifetime.
            let surface = unsafe {
                MacOSGpuSurface::new(
                    surface as *mut std::ffi::c_void,
                    width,
                    height,
                    PixelFormat::Nv12,
                    None,
                    owner,
                )
            };
            Ok(DecodedFrame::MacOS(surface))
        }
        kind => Err(MediaError::Unsupported(format!(
            "hwmedia {kind:?} frames ({width}x{height}) are not imported on this platform yet"
        ))),
    }
}

fn split_contiguous(mut first: HwPlane, height: usize) -> Result<(HwPlane, HwPlane), MediaError> {
    let luma_len = first.stride * height;
    if first.data.len() < luma_len {
        return Err(MediaError::Decode("short NV12 frame".into()));
    }
    let chroma = HwPlane {
        data: first.data.split_off(luma_len),
        stride: first.stride,
    };
    Ok((first, chroma))
}

pub struct HwmediaVideoProvider {
    backend: OnceLock<Arc<dyn Backend>>,
}

impl HwmediaVideoProvider {
    pub fn new() -> Self {
        Self {
            backend: OnceLock::new(),
        }
    }

    pub fn with_backend(backend: Arc<dyn Backend>) -> Self {
        let cell = OnceLock::new();
        let _ = cell.set(backend);
        Self { backend: cell }
    }

    fn backend(&self) -> &Arc<dyn Backend> {
        self.backend.get_or_init(hwmedia::default_backend)
    }

    fn capable(&self, plan: &Plan) -> Result<(), String> {
        self.backend()
            .capabilities()
            .check(Media::Video, Direction::Decode, &plan.config)
            .map_err(|e| format!("hwmedia: {e}"))
    }
}

impl Default for HwmediaVideoProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl VideoDecoderProvider for HwmediaVideoProvider {
    fn name(&self) -> &str {
        "hwmedia"
    }

    fn supports(&self, stream: &StreamInfo) -> Result<(), String> {
        self.capable(&plan_for(stream)?)
    }

    fn hardware_label(&self, stream: &StreamInfo) -> Option<String> {
        let plan = plan_for(stream).ok()?;
        let caps = self.backend().capabilities();
        let entry = caps
            .find(Media::Video, Direction::Decode, plan.config.codec())
            .into_iter()
            .find(|e| {
                e.implementation == hwmedia::Implementation::Hardware && plan.config.fits(e).is_ok()
            })?;
        let provider = if entry.provider.is_empty() {
            caps.backend.clone()
        } else {
            entry.provider.clone()
        };
        Some(format!("hwmedia:{provider}"))
    }

    fn supports_raw(&self, _codec: RawCodec) -> Result<(), String> {
        Err("hwmedia does not decode live MoQ streams yet".into())
    }

    fn open_raw(&self, _spec: &RawVideoSpec) -> Result<RawVideoDecoder, MediaError> {
        Err(MediaError::Unsupported(
            "hwmedia does not decode live MoQ streams yet".into(),
        ))
    }

    fn open(
        &self,
        stream: &StreamInfo,
        _options: DecoderOptions,
    ) -> Result<Box<dyn VideoDecode>, MediaError> {
        let plan = plan_for(stream).map_err(MediaError::Unsupported)?;
        self.capable(&plan).map_err(MediaError::Unsupported)?;
        let decoder = self
            .backend()
            .open_video_decoder(plan.config)
            .map_err(|e| MediaError::Open(format!("hwmedia: {e}")))?;
        Ok(Box::new(HwmediaVideoDecode {
            decoder,
            pending: VecDeque::new(),
            flush: None,
            draining: false,
            annex_b: plan.annex_b,
            time_base: stream.time_base,
        }))
    }
}

struct HwmediaVideoDecode {
    decoder: Box<VideoDecoder>,
    pending: VecDeque<Chunk>,
    flush: Option<FlushId>,
    draining: bool,
    annex_b: AnnexB,
    time_base: (i32, i32),
}

impl HwmediaVideoDecode {
    fn chunk_of(&self, packet: &Packet) -> Result<Chunk, MediaError> {
        let ticks = packet.pts.or(packet.dts).unwrap_or(0);
        let pts_us = ticks_to_duration(ticks, self.time_base)
            .map_or(0, |d| d.as_micros().min(i64::MAX as u128) as i64);
        let (data, key) = self
            .annex_b
            .access_unit(packet.bytes(), packet.keyframe)
            .map_err(MediaError::Decode)?;
        Ok(Chunk::new(data, pts_us, key))
    }

    fn pump(&mut self) -> Result<(), MediaError> {
        while let Some(chunk) = self.pending.pop_front() {
            match self.decoder.submit(chunk) {
                Ok(()) => {}
                Err(SubmitError::Full(chunk)) => {
                    self.pending.push_front(chunk);
                    return Ok(());
                }
                Err(SubmitError::Failed(e, _)) => {
                    return Err(MediaError::Decode(format!("hwmedia submit: {e}")))
                }
            }
        }
        if self.draining && self.flush.is_none() {
            self.flush = Some(
                self.decoder
                    .flush()
                    .map_err(|e| MediaError::Decode(format!("hwmedia flush: {e}")))?,
            );
        }
        Ok(())
    }
}

impl VideoDecode for HwmediaVideoDecode {
    fn send(&mut self, packet: &Packet) -> Result<(), MediaError> {
        let chunk = self.chunk_of(packet)?;
        self.pending.push_back(chunk);
        self.pump()
    }

    fn drain(&mut self) {
        self.draining = true;
    }

    fn receive(&mut self) -> Result<Receive<DecodedVideo>, MediaError> {
        #[cfg(not(target_arch = "wasm32"))]
        let started = Instant::now();
        loop {
            self.pump()?;
            match self.decoder.poll() {
                Some(Event::Output(frame)) => return Ok(Receive::Item(map_frame(frame)?)),
                Some(Event::Flushed(id)) if Some(id) == self.flush => return Ok(Receive::Finished),
                Some(Event::Error(e)) => return Err(MediaError::Decode(format!("hwmedia: {e}"))),
                Some(_) => {}
                None => {
                    #[cfg(target_arch = "wasm32")]
                    return Ok(Receive::NeedInput);
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        let waiting = self.draining || self.pending.len() >= PENDING_LIMIT;
                        if !waiting {
                            return Ok(Receive::NeedInput);
                        }
                        if started.elapsed() > STALL_LIMIT {
                            return Err(MediaError::Decode("hwmedia decoder stalled".into()));
                        }
                        thread::sleep(POLL_IDLE);
                    }
                }
            }
        }
    }

    fn flush(&mut self) {
        let _ = self.decoder.reset();
        self.pending.clear();
        self.flush = None;
        self.draining = false;
    }
}
