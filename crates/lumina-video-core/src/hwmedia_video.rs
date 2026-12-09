use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

#[cfg(not(target_arch = "wasm32"))]
use std::thread;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

#[cfg(any(
    target_os = "linux",
    target_os = "macos",
    target_os = "ios",
    all(target_os = "windows", feature = "windows-native-video")
))]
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
#[cfg(all(target_os = "windows", feature = "windows-native-video"))]
use crate::video::WindowsGpuSurface;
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
const OUTPUT: OutputPreference = OutputPreference::Native;
#[cfg(all(target_os = "windows", feature = "windows-native-video"))]
const OUTPUT: OutputPreference = OutputPreference::Native;
#[cfg(not(any(
    target_os = "macos",
    target_os = "ios",
    all(target_os = "windows", feature = "windows-native-video")
)))]
const OUTPUT: OutputPreference = OutputPreference::Cpu(HwFormat::Nv12);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Avc,
    Hevc,
}

impl Kind {
    fn of(codec: &str) -> Option<Kind> {
        match codec {
            "h264" => Some(Kind::Avc),
            "hevc" | "h265" => Some(Kind::Hevc),
            _ => None,
        }
    }

    fn codec(self) -> Codec {
        match self {
            Kind::Avc => Codec::H264,
            Kind::Hevc => Codec::Hevc,
        }
    }

    fn is_key(self, nal_header: u8) -> bool {
        match self {
            Kind::Avc => nal_header & 0x1f == 5,
            Kind::Hevc => (16..=23).contains(&((nal_header >> 1) & 0x3f)),
        }
    }
}

struct Headers {
    sets: Vec<Vec<u8>>,
    nal_length: usize,
    bit_depth: u8,
}

fn be16(data: &[u8], pos: usize) -> Option<usize> {
    Some(u16::from_be_bytes([*data.get(pos)?, *data.get(pos + 1)?]) as usize)
}

fn avcc_headers(private: &[u8]) -> Option<Headers> {
    let nal_length = (private.get(4)? & 3) as usize + 1;
    let mut sets = Vec::new();
    let mut pos = 6;
    for _ in 0..(private.get(5)? & 0x1f) {
        let len = be16(private, pos)?;
        sets.push(private.get(pos + 2..pos + 2 + len)?.to_vec());
        pos += 2 + len;
    }
    let pps = *private.get(pos)? as usize;
    pos += 1;
    for _ in 0..pps {
        let len = be16(private, pos)?;
        sets.push(private.get(pos + 2..pos + 2 + len)?.to_vec());
        pos += 2 + len;
    }
    let high_profile = matches!(private.get(1)?, 100 | 110 | 122 | 144);
    let bit_depth = match private.get(pos + 1) {
        Some(b) if high_profile => (b & 7) + 8,
        _ => 8,
    };
    Some(Headers {
        sets,
        nal_length,
        bit_depth,
    })
}

fn hvcc_headers(private: &[u8]) -> Option<Headers> {
    let nal_length = (private.get(21)? & 3) as usize + 1;
    let arrays = *private.get(22)? as usize;
    let mut sets = Vec::new();
    let mut pos = 23;
    for _ in 0..arrays {
        let count = be16(private, pos + 1)?;
        pos += 3;
        for _ in 0..count {
            let len = be16(private, pos)?;
            sets.push(private.get(pos + 2..pos + 2 + len)?.to_vec());
            pos += 2 + len;
        }
    }
    let bit_depth = (private.get(17)? & 7) + 8;
    Some(Headers {
        sets,
        nal_length,
        bit_depth,
    })
}

fn headers_of(kind: Kind, extradata: &[u8]) -> Option<Headers> {
    if extradata.first() != Some(&1) {
        return None;
    }
    match kind {
        Kind::Avc => avcc_headers(extradata),
        Kind::Hevc => hvcc_headers(extradata),
    }
}

fn to_annex_b(data: &[u8], nal_length: usize, kind: Kind) -> Option<(Vec<u8>, bool)> {
    let mut out = Vec::with_capacity(data.len() + data.len() / 16 + 8);
    let mut pos = 0;
    let mut key = false;
    while pos < data.len() {
        let mut len = 0usize;
        for byte in data.get(pos..pos + nal_length)? {
            len = (len << 8) | *byte as usize;
        }
        pos += nal_length;
        let nal = data.get(pos..pos + len)?;
        key |= nal.first().is_some_and(|h| kind.is_key(*h));
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(nal);
        pos += len;
    }
    Some((out, key))
}

struct Plan {
    kind: Kind,
    config: VideoDecoderConfig,
    nal_length: Option<usize>,
    parameter_sets: Vec<u8>,
}

fn plan_for(stream: &StreamInfo) -> Result<Plan, String> {
    let kind = Kind::of(&stream.codec)
        .ok_or_else(|| format!("hwmedia route plays H.264 and HEVC, not {}", stream.codec))?;
    let headers = headers_of(kind, &stream.extradata);
    let depth = headers
        .as_ref()
        .map_or(0, |h| h.bit_depth)
        .max(stream.bit_depth.unwrap_or(8));
    if depth > 8 {
        return Err(format!(
            "hwmedia route plays 8 bit video, this stream is {depth} bit"
        ));
    }
    let sets = headers.as_ref().map(|h| h.sets.clone()).unwrap_or_default();
    let parameter_sets = sets
        .iter()
        .flat_map(|set| [&[0u8, 0, 0, 1][..], set.as_slice()].concat())
        .collect();
    let config = VideoDecoderConfig {
        codec: kind.codec(),
        width: stream.width,
        height: stream.height,
        bit_depth: 8,
        packaging: Packaging::AnnexB,
        side_data: if sets.is_empty() {
            Vec::new()
        } else {
            vec![SideData::ParameterSets(sets)]
        },
        output: OUTPUT,
        allow_not_hardware: false,
        ..Default::default()
    };
    Ok(Plan {
        kind,
        config,
        nal_length: headers.map(|h| h.nal_length),
        parameter_sets,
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
        HwFormat::Nv12 => {
            let (luma, chroma) = match planes.next() {
                Some(chroma) => (first, chroma),
                None => split_contiguous(first, frame.height as usize)?,
            };
            CpuFrame::new(
                PixelFormat::Nv12,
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
        #[cfg(all(target_os = "windows", feature = "windows-native-video"))]
        NativeKind::D3d11SharedHandle => {
            let owner = native
                .owner
                .clone()
                .ok_or_else(|| MediaError::Decode("native frame without an owner".into()))?;
            let handle = windows::Win32::Foundation::HANDLE(native.handle as *mut std::ffi::c_void);
            // SAFETY: the owner keeps the shared texture and its NT handle alive for the surface's lifetime.
            let surface = unsafe {
                WindowsGpuSurface::new(handle, width, height, PixelFormat::Nv12, None, owner)
            };
            Ok(DecodedFrame::Windows(surface))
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
            kind: plan.kind,
            nal_length: plan.nal_length,
            parameter_sets: plan.parameter_sets,
            time_base: stream.time_base,
        }))
    }
}

struct HwmediaVideoDecode {
    decoder: Box<VideoDecoder>,
    pending: VecDeque<Chunk>,
    flush: Option<FlushId>,
    draining: bool,
    kind: Kind,
    nal_length: Option<usize>,
    parameter_sets: Vec<u8>,
    time_base: (i32, i32),
}

impl HwmediaVideoDecode {
    fn chunk_of(&self, packet: &Packet) -> Result<Chunk, MediaError> {
        let ticks = packet.pts.or(packet.dts).unwrap_or(0);
        let pts_us = ticks_to_duration(ticks, self.time_base)
            .map_or(0, |d| d.as_micros().min(i64::MAX as u128) as i64);
        let (data, key) = match self.nal_length {
            Some(nal_length) => {
                let (mut data, scanned) = to_annex_b(packet.bytes(), nal_length, self.kind)
                    .ok_or_else(|| MediaError::Decode("malformed length prefixed sample".into()))?;
                let key = scanned || packet.keyframe;
                if key {
                    data.splice(0..0, self.parameter_sets.iter().copied());
                }
                (data, key)
            }
            None => (packet.bytes().to_vec(), packet.keyframe),
        };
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
