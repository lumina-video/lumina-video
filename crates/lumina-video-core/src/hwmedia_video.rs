use std::time::Duration;

#[cfg(not(target_arch = "wasm32"))]
use std::thread;
use web_time::Instant;

use hwmedia::{
    Backend, Chunk, Codec, Direction, Event, FlushId, FrameData, Media, OutputPreference,
    Packaging, PixelFormat as HwFormat, SideData, SubmitError, VideoDecoder, VideoDecoderConfig,
    VideoFrame as HwFrame,
};
use matroska_demuxer::{Frame as MkvPacket, TrackEntry, TrackType};

use crate::mkv::{self, MkvFile};
use crate::video::{
    CpuFrame, DecodedFrame, PixelFormat, Plane, VideoDecoderBackend, VideoError, VideoFrame,
    VideoMetadata,
};

const HEVC_ID: &str = "V_MPEGH/ISO/HEVC";
const AVC_ID: &str = "V_MPEG4/ISO/AVC";
#[cfg(not(target_arch = "wasm32"))]
const POLL_IDLE: Duration = Duration::from_micros(200);
#[cfg(not(target_arch = "wasm32"))]
const STALL_LIMIT: Duration = Duration::from_secs(5);
#[cfg(target_arch = "wasm32")]
const OUTPUT_FORMAT: HwFormat = HwFormat::Rgba8;
#[cfg(not(target_arch = "wasm32"))]
const OUTPUT_FORMAT: HwFormat = HwFormat::Nv12;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Avc,
    Hevc,
}

impl Kind {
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

fn video_track(file: &MkvFile) -> Result<(TrackEntry, Kind), VideoError> {
    for kind in [Kind::Hevc, Kind::Avc] {
        let id = if kind == Kind::Hevc { HEVC_ID } else { AVC_ID };
        if let Some(track) = mkv::first_track(file, TrackType::Video, &[id]) {
            return Ok((track, kind));
        }
    }
    Err(VideoError::UnsupportedFormat(
        "hwmedia route plays H.264 and HEVC in Matroska".into(),
    ))
}

fn micros(ticks: u64, scale_ns: u64) -> i64 {
    (u128::from(ticks) * u128::from(scale_ns) / 1000) as i64
}

fn map_frame(frame: HwFrame) -> Result<VideoFrame, VideoError> {
    let pts = Duration::from_micros(frame.pts_us.max(0) as u64);
    let FrameData::Cpu { format, mut planes } = frame.data else {
        return Err(VideoError::UnsupportedFormat(
            "hwmedia delivered a native frame, this route maps CPU frames".into(),
        ));
    };
    if format == HwFormat::Rgba8 {
        let plane = planes
            .drain(..)
            .next()
            .ok_or_else(|| VideoError::DecodeFailed("hwmedia frame has no plane".into()))?;
        let cpu = CpuFrame::new(
            PixelFormat::Rgba,
            frame.width,
            frame.height,
            vec![Plane {
                data: plane.data,
                stride: plane.stride,
            }],
        );
        return Ok(VideoFrame::new(pts, DecodedFrame::Cpu(cpu)));
    }
    if format != HwFormat::Nv12 {
        return Err(VideoError::UnsupportedFormat(format!(
            "hwmedia frame format {format:?}"
        )));
    }
    let mut planes = planes.into_iter();
    let first = planes
        .next()
        .ok_or_else(|| VideoError::DecodeFailed("hwmedia frame has no plane".into()))?;
    let (luma, chroma) = match planes.next() {
        Some(chroma) => (first, chroma),
        None => {
            let mut first = first;
            let luma_len = first.stride * frame.height as usize;
            if first.data.len() < luma_len {
                return Err(VideoError::DecodeFailed("short NV12 frame".into()));
            }
            let chroma_data = first.data.split_off(luma_len);
            let chroma = hwmedia::Plane {
                data: chroma_data,
                stride: first.stride,
            };
            (first, chroma)
        }
    };
    let cpu = CpuFrame::new(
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
    );
    Ok(VideoFrame::new(pts, DecodedFrame::Cpu(cpu)))
}

#[derive(Default, Debug, Clone)]
pub struct Timings {
    pub submit: Vec<Duration>,
    pub poll: Vec<Duration>,
    pub map: Vec<Duration>,
}

pub struct HwmediaDecoder {
    timings: Option<Timings>,
    file: MkvFile,
    track: u64,
    kind: Kind,
    nal_length: usize,
    parameter_sets: Vec<u8>,
    scale_ns: u64,
    decoder: Box<VideoDecoder>,
    metadata: VideoMetadata,
    packet: MkvPacket,
    pending: Option<Chunk>,
    demux_done: bool,
    flush: Option<FlushId>,
    eof: bool,
    skip_before: Option<Duration>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct HwmediaOptions {
    pub allow_not_hardware: bool,
}

impl HwmediaDecoder {
    pub fn open_with(url: &str, backend: &dyn Backend) -> Result<Self, VideoError> {
        let file = mkv::open(url).map_err(|e| VideoError::OpenFailed(e.0))?;
        Self::from_file(file, backend, HwmediaOptions::default())
    }

    pub fn open_bytes_with(
        bytes: std::sync::Arc<[u8]>,
        backend: &dyn Backend,
        options: HwmediaOptions,
    ) -> Result<Self, VideoError> {
        let file = mkv::open_bytes(bytes).map_err(|e| VideoError::OpenFailed(e.0))?;
        Self::from_file(file, backend, options)
    }

    fn from_file(
        file: MkvFile,
        backend: &dyn Backend,
        options: HwmediaOptions,
    ) -> Result<Self, VideoError> {
        let (track, kind) = video_track(&file)?;
        let private = track.codec_private().unwrap_or(&[]);
        let headers = match kind {
            Kind::Avc => avcc_headers(private),
            Kind::Hevc => hvcc_headers(private),
        }
        .ok_or_else(|| VideoError::DecoderInit("bad codec private data".into()))?;
        let video = track
            .video()
            .ok_or_else(|| VideoError::DecoderInit("track has no video settings".into()))?;
        let (width, height) = (
            video.pixel_width().get() as u32,
            video.pixel_height().get() as u32,
        );
        let parameter_sets = headers
            .sets
            .iter()
            .flat_map(|set| [&[0u8, 0, 0, 1][..], set.as_slice()].concat())
            .collect();
        let coded_depth = headers.bit_depth.max(
            video
                .colour()
                .and_then(|c| c.bits_per_channel())
                .unwrap_or(8) as u8,
        );
        if coded_depth > 8 {
            return Err(VideoError::UnsupportedFormat(format!(
                "hwmedia route plays 8 bit video, this track is {coded_depth} bit"
            )));
        }
        let config = VideoDecoderConfig {
            codec: kind.codec(),
            width,
            height,
            bit_depth: 8,
            packaging: Packaging::AnnexB,
            side_data: vec![SideData::ParameterSets(headers.sets)],
            output: OutputPreference::Cpu(OUTPUT_FORMAT),
            allow_not_hardware: options.allow_not_hardware,
            ..Default::default()
        };
        backend
            .capabilities()
            .check(Media::Video, Direction::Decode, &config)
            .map_err(|e| VideoError::UnsupportedFormat(format!("hwmedia: {e}")))?;
        let decoder = backend
            .open_video_decoder(config)
            .map_err(|e| VideoError::DecoderInit(format!("hwmedia: {e}")))?;
        let scale_ns = file.info().timestamp_scale().get();
        let frame_rate = track
            .default_duration()
            .map(|d| 1e9 / d.get() as f32)
            .unwrap_or(30.0);
        let metadata = VideoMetadata {
            width,
            height,
            duration: mkv::container_duration(&file),
            frame_rate,
            codec: kind.codec().name().to_string(),
            pixel_aspect_ratio: 1.0,
            start_time: None,
        };
        Ok(Self {
            timings: None,
            track: track.track_number().get(),
            file,
            kind,
            nal_length: headers.nal_length,
            parameter_sets,
            scale_ns,
            decoder,
            metadata,
            packet: MkvPacket::default(),
            pending: None,
            demux_done: false,
            flush: None,
            eof: false,
            skip_before: None,
        })
    }

    pub fn record_timings(&mut self) {
        self.timings = Some(Timings {
            submit: Vec::with_capacity(4096),
            poll: Vec::with_capacity(4096),
            map: Vec::with_capacity(4096),
        });
    }

    pub fn take_timings(&mut self) -> Option<Timings> {
        self.timings.take()
    }

    fn next_chunk(&mut self) -> Result<Option<Chunk>, VideoError> {
        if !mkv::next_frame_of(&mut self.file, self.track, &mut self.packet)
            .map_err(|e| VideoError::DecodeFailed(e.0))?
        {
            return Ok(None);
        }
        let (mut data, key) = to_annex_b(&self.packet.data, self.nal_length, self.kind)
            .ok_or_else(|| VideoError::DecodeFailed("malformed length prefixed sample".into()))?;
        if key {
            data.splice(0..0, self.parameter_sets.iter().copied());
        }
        Ok(Some(Chunk::new(
            data,
            micros(self.packet.timestamp, self.scale_ns),
            key,
        )))
    }

    fn feed(&mut self) -> Result<(), VideoError> {
        loop {
            let chunk = match self.pending.take() {
                Some(c) => c,
                None if self.demux_done => break,
                None => match self.next_chunk()? {
                    Some(c) => c,
                    None => {
                        self.demux_done = true;
                        break;
                    }
                },
            };
            let submit_start = Instant::now();
            let submitted = self.decoder.submit(chunk);
            if let (Some(t), Ok(())) = (self.timings.as_mut(), &submitted) {
                t.submit.push(submit_start.elapsed());
            }
            match submitted {
                Ok(()) => {}
                Err(SubmitError::Full(chunk)) => {
                    self.pending = Some(chunk);
                    return Ok(());
                }
                Err(SubmitError::Failed(e, _)) => {
                    return Err(VideoError::DecodeFailed(format!("hwmedia submit: {e}")))
                }
            }
        }
        if self.demux_done && self.flush.is_none() {
            self.flush = Some(
                self.decoder
                    .flush()
                    .map_err(|e| VideoError::DecodeFailed(format!("hwmedia flush: {e}")))?,
            );
        }
        Ok(())
    }
}

impl VideoDecoderBackend for HwmediaDecoder {
    fn open(url: &str) -> Result<Self, VideoError> {
        Self::open_with(url, hwmedia::default_backend().as_ref())
    }

    fn decode_next(&mut self) -> Result<Option<VideoFrame>, VideoError> {
        #[cfg(not(target_arch = "wasm32"))]
        let started = Instant::now();
        while !self.eof {
            self.feed()?;
            let poll_start = Instant::now();
            let polled = self.decoder.poll();
            let poll_time = poll_start.elapsed();
            match polled {
                Some(Event::Output(frame)) => {
                    let map_start = Instant::now();
                    let mapped = map_frame(frame)?;
                    if let Some(t) = self.timings.as_mut() {
                        t.poll.push(poll_time);
                        t.map.push(map_start.elapsed());
                    }
                    if self.skip_before.is_some_and(|t| mapped.pts < t) {
                        continue;
                    }
                    self.skip_before = None;
                    return Ok(Some(mapped));
                }
                Some(Event::Flushed(id)) if Some(id) == self.flush => {
                    self.eof = true;
                }
                Some(Event::Error(e)) => {
                    return Err(VideoError::DecodeFailed(format!("hwmedia: {e}")))
                }
                Some(_) => {}
                None => {
                    #[cfg(target_arch = "wasm32")]
                    return Ok(None);
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        if started.elapsed() > STALL_LIMIT {
                            return Err(VideoError::DecodeFailed("hwmedia decoder stalled".into()));
                        }
                        thread::sleep(POLL_IDLE);
                    }
                }
            }
        }
        Ok(None)
    }

    fn seek(&mut self, position: Duration) -> Result<(), VideoError> {
        self.decoder
            .reset()
            .map_err(|e| VideoError::SeekFailed(format!("hwmedia reset: {e}")))?;
        self.pending = None;
        self.demux_done = false;
        self.flush = None;
        self.eof = false;
        let ticks = mkv::duration_to_ticks(position, self.scale_ns);
        if let Err(e) = self.file.seek_keyframe(ticks) {
            self.eof = true;
            return Err(VideoError::SeekFailed(e.0));
        }
        self.skip_before = Some(position);
        Ok(())
    }

    fn metadata(&self) -> &VideoMetadata {
        &self.metadata
    }

    fn is_eof(&self) -> bool {
        self.eof
    }
}

impl HwmediaDecoder {
    pub fn has_audio(&self) -> bool {
        self.file
            .tracks()
            .iter()
            .any(|t| t.track_type() == TrackType::Audio && t.flag_enabled())
    }
}
