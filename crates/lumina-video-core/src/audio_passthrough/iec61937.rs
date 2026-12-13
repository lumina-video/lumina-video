use std::time::Duration;

use super::framing::{parse_dolby, parse_dts, truehd_unit_bytes, DolbyFrame, FramingError};
use super::{BitstreamCodec, Carrier};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PackError {
    UnsupportedRate(u32),
    Framing(FramingError),
    TooLarge { bytes: usize, room: usize },
    RateChanged { expected: u32, found: u32 },
    UnsupportedFrame(&'static str),
}

impl std::fmt::Display for PackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedRate(r) => write!(f, "no IEC 61937 carrier for {r} Hz"),
            Self::Framing(e) => write!(f, "{e}"),
            Self::TooLarge { bytes, room } => {
                write!(f, "{bytes} bytes do not fit a burst of {room}")
            }
            Self::RateChanged { expected, found } => {
                write!(f, "frame at {found} Hz in a {expected} Hz stream")
            }
            Self::UnsupportedFrame(why) => write!(f, "{why}"),
        }
    }
}

impl std::error::Error for PackError {}

impl From<FramingError> for PackError {
    fn from(e: FramingError) -> Self {
        Self::Framing(e)
    }
}

const PA: u16 = 0xf872;
const PB: u16 = 0x4e1f;
const PREAMBLE_BYTES: usize = 8;
const STEREO_FRAME_BYTES: usize = 4;

const PC_AC3: u16 = 1;
const PC_PAUSE: u16 = 3;
const PC_DTS_512: u16 = 11;
const PC_DTS_1024: u16 = 12;
const PC_DTS_2048: u16 = 13;
const PC_DTS_HD: u16 = 17;
const PC_EAC3: u16 = 21;
const PC_MAT: u16 = 22;

const AC3_PERIOD: usize = 1536;
const EAC3_PERIOD: usize = AC3_PERIOD * 4;
const EAC3_BLOCKS_PER_BURST: u8 = 6;
const HBR_RATIO: usize = 16;
const DTS_HD_START: [u8; 10] = [0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xfe, 0xfe];

const MAT_PERIOD: usize = 15_360;
const MAT_FRAME_BYTES: usize = 61_424;
const MAT_UNITS_PER_FRAME: usize = 24;
const MAT_UNIT_SPACING: usize = 2_560;
const MAT_START: [u8; 20] = [
    0x07, 0x9e, 0x00, 0x03, 0x84, 0x01, 0x01, 0x01, 0x80, 0x00, 0x56, 0xa5, 0x3b, 0xf4, 0x81, 0x83,
    0x49, 0x80, 0x77, 0xe0,
];
const MAT_MIDDLE: [u8; 12] = [
    0xc3, 0xc1, 0x42, 0x49, 0x3b, 0xfa, 0x82, 0x83, 0x49, 0x80, 0x77, 0xe0,
];
const MAT_END: [u8; 16] = [
    0xc3, 0xc2, 0xc0, 0xc4, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x97, 0x11,
];
const MAT_MIDDLE_AT: usize = MAT_FRAME_BYTES / 2 - 4;
const MAT_END_AT: usize = MAT_FRAME_BYTES - MAT_END.len();

const PAUSE_PERIOD_AC3: usize = 3;
const PAUSE_PERIOD_OTHER: usize = 4;

pub struct Iec61937Packer {
    codec: BitstreamCodec,
    carrier: Carrier,
    source_rate: u32,
    gather: Vec<u8>,
    gathered_blocks: u8,
    mat: MatState,
}

struct MatState {
    frame: Vec<u8>,
    cursor: usize,
    slot: usize,
}

impl MatState {
    fn new() -> Self {
        Self {
            frame: Vec::new(),
            cursor: 0,
            slot: 0,
        }
    }

    fn start_frame(&mut self) {
        self.frame.clear();
        self.frame.resize(MAT_FRAME_BYTES, 0);
        if let Some(dst) = self.frame.get_mut(..MAT_START.len()) {
            dst.copy_from_slice(&MAT_START);
        }
        if let Some(dst) = self
            .frame
            .get_mut(MAT_MIDDLE_AT..MAT_MIDDLE_AT + MAT_MIDDLE.len())
        {
            dst.copy_from_slice(&MAT_MIDDLE);
        }
        if let Some(dst) = self.frame.get_mut(MAT_END_AT..) {
            dst.copy_from_slice(&MAT_END);
        }
        self.cursor = MAT_START.len();
        self.slot = 0;
    }

    fn skip_middle(&mut self) {
        let middle = MAT_MIDDLE_AT..MAT_MIDDLE_AT + MAT_MIDDLE.len();
        if middle.contains(&self.cursor) {
            self.cursor = middle.end;
        }
    }

    fn limit(&self) -> usize {
        if self.cursor < MAT_MIDDLE_AT {
            MAT_MIDDLE_AT
        } else {
            MAT_END_AT
        }
    }
}

impl Iec61937Packer {
    pub fn new(codec: BitstreamCodec, source_rate: u32) -> Result<Self, PackError> {
        let carrier = Carrier::for_codec(codec, source_rate)
            .ok_or(PackError::UnsupportedRate(source_rate))?;
        Ok(Self {
            codec,
            carrier,
            source_rate,
            gather: Vec::new(),
            gathered_blocks: 0,
            mat: MatState::new(),
        })
    }

    pub fn codec(&self) -> BitstreamCodec {
        self.codec
    }

    pub fn carrier(&self) -> Carrier {
        self.carrier
    }

    pub fn duration_of(&self, bytes: usize) -> Duration {
        let per_second = self.carrier.bytes_per_second().max(1);
        Duration::from_nanos((bytes as u128 * 1_000_000_000 / u128::from(per_second)) as u64)
    }

    pub fn reset(&mut self) {
        self.gather.clear();
        self.gathered_blocks = 0;
        self.mat.frame.clear();
        self.mat.cursor = 0;
        self.mat.slot = 0;
    }

    pub fn push(&mut self, frame: &[u8], out: &mut Vec<u8>) -> Result<(), PackError> {
        match self.codec {
            BitstreamCodec::Ac3 => self.push_ac3(frame, out),
            BitstreamCodec::Eac3 => self.push_eac3(frame, out),
            BitstreamCodec::Dts => self.push_dts(frame, out),
            BitstreamCodec::DtsHd => self.push_dts_hd(frame, out),
            BitstreamCodec::TrueHd => self.push_truehd(frame, out),
        }
    }

    pub fn finish(&mut self, out: &mut Vec<u8>) -> Result<(), PackError> {
        match self.codec {
            BitstreamCodec::Eac3 if !self.gather.is_empty() => self.emit_eac3(out),
            BitstreamCodec::TrueHd if !self.mat.frame.is_empty() => {
                self.emit_mat(out);
                self.mat.frame.clear();
                Ok(())
            }
            _ => Ok(()),
        }
    }

    pub fn pause(&mut self, gap: Duration, out: &mut Vec<u8>) {
        let period = match self.codec {
            BitstreamCodec::Ac3 | BitstreamCodec::Dts => PAUSE_PERIOD_AC3,
            _ => PAUSE_PERIOD_OTHER,
        };
        let gap_frames = (gap.as_nanos()
            * u128::from(self.carrier.sample_rate)
            * u128::from(self.carrier.channels)
            / 2
            / 1_000_000_000) as usize;
        let bursts = gap_frames.div_ceil(period).max(1);
        let gap_word = (bursts * period).min(usize::from(u16::MAX)) as u16;
        for _ in 0..bursts {
            let start = out.len();
            put_preamble(out, PC_PAUSE, 32);
            out.extend_from_slice(&gap_word.to_le_bytes());
            out.extend_from_slice(&[0, 0]);
            out.resize(start + period * STEREO_FRAME_BYTES, 0);
        }
    }

    fn push_ac3(&mut self, frame: &[u8], out: &mut Vec<u8>) -> Result<(), PackError> {
        let mut rest = frame;
        while !rest.is_empty() {
            let DolbyFrame::Ac3(info) = parse_dolby(rest)? else {
                return Err(PackError::UnsupportedFrame(
                    "E-AC-3 frame in an AC-3 stream",
                ));
            };
            self.check_rate(info.sample_rate)?;
            let payload = rest.get(..info.bytes).ok_or(FramingError::Truncated)?;
            let pc = PC_AC3 | (u16::from(info.bsmod) << 8);
            put_burst(out, pc, payload, payload.len() * 8, AC3_PERIOD)?;
            rest = rest.get(info.bytes..).unwrap_or_default();
        }
        Ok(())
    }

    fn push_eac3(&mut self, frame: &[u8], out: &mut Vec<u8>) -> Result<(), PackError> {
        let mut rest = frame;
        while !rest.is_empty() {
            let info = match parse_dolby(rest)? {
                DolbyFrame::Eac3(info) => info,
                DolbyFrame::Ac3(_) => {
                    return Err(PackError::UnsupportedFrame(
                        "AC-3 frame in an E-AC-3 stream",
                    ))
                }
            };
            let bytes = rest.get(..info.bytes).ok_or(FramingError::Truncated)?;
            let starts_group = info.independent && info.substream == 0;
            if starts_group {
                self.check_rate(info.sample_rate)?;
                if self.gathered_blocks >= EAC3_BLOCKS_PER_BURST {
                    self.emit_eac3(out)?;
                }
                self.gathered_blocks = self.gathered_blocks.saturating_add(info.blocks);
            }
            let room = EAC3_PERIOD * STEREO_FRAME_BYTES - PREAMBLE_BYTES;
            if self.gather.len() + bytes.len() > room {
                let gathered = self.gather.len() + bytes.len();
                self.gather.clear();
                self.gathered_blocks = 0;
                return Err(PackError::TooLarge {
                    bytes: gathered,
                    room,
                });
            }
            if self.gathered_blocks > 0 {
                self.gather.extend_from_slice(bytes);
            }
            rest = rest.get(info.bytes..).unwrap_or_default();
        }
        Ok(())
    }

    fn emit_eac3(&mut self, out: &mut Vec<u8>) -> Result<(), PackError> {
        let result = put_burst(out, PC_EAC3, &self.gather, self.gather.len(), EAC3_PERIOD);
        self.gather.clear();
        self.gathered_blocks = 0;
        result
    }

    fn push_dts(&mut self, frame: &[u8], out: &mut Vec<u8>) -> Result<(), PackError> {
        let info = parse_dts(frame)?;
        let pc = match info.samples {
            512 => PC_DTS_512,
            1024 => PC_DTS_1024,
            2048 => PC_DTS_2048,
            _ => {
                return Err(PackError::UnsupportedFrame(
                    "DTS frame length not 512, 1024 or 2048",
                ))
            }
        };
        let period = info.samples as usize;
        let payload = frame
            .get(..info.core_bytes)
            .ok_or(FramingError::Truncated)?;
        if payload.len() == period * STEREO_FRAME_BYTES {
            put_swapped(out, payload);
            return Ok(());
        }
        put_burst(out, pc, payload, payload.len() * 8, period)
    }

    fn push_dts_hd(&mut self, frame: &[u8], out: &mut Vec<u8>) -> Result<(), PackError> {
        let info = parse_dts(frame)?;
        let period = info.samples as usize * HBR_RATIO;
        let code = (period / 512).trailing_zeros() as u16;
        if 512usize << code != period || code > 7 {
            return Err(PackError::UnsupportedFrame(
                "DTS-HD period is not a power of two",
            ));
        }
        let size = u16::try_from(frame.len()).map_err(|_| PackError::TooLarge {
            bytes: frame.len(),
            room: usize::from(u16::MAX),
        })?;
        let mut payload = Vec::with_capacity(DTS_HD_START.len() + 2 + frame.len());
        payload.extend_from_slice(&DTS_HD_START);
        payload.extend_from_slice(&size.to_be_bytes());
        payload.extend_from_slice(frame);
        put_burst(
            out,
            PC_DTS_HD | (code << 8),
            &payload,
            payload.len(),
            period,
        )
    }

    fn push_truehd(&mut self, data: &[u8], out: &mut Vec<u8>) -> Result<(), PackError> {
        let mut rest = data;
        while !rest.is_empty() {
            let len = truehd_unit_bytes(rest)?;
            let unit = rest.get(..len).ok_or(FramingError::Truncated)?;
            self.push_mat_unit(unit, out);
            rest = rest.get(len..).unwrap_or_default();
        }
        Ok(())
    }

    fn push_mat_unit(&mut self, unit: &[u8], out: &mut Vec<u8>) {
        if self.mat.frame.is_empty() {
            self.mat.start_frame();
        }
        self.mat.cursor = self.mat.cursor.max(self.mat.slot * MAT_UNIT_SPACING);
        self.mat.skip_middle();
        let mut spilled = false;
        let mut rest = unit;
        while !rest.is_empty() {
            if self.mat.cursor >= MAT_END_AT {
                self.emit_mat(out);
                self.mat.start_frame();
                spilled = rest.len() < unit.len();
            }
            let take = self
                .mat
                .limit()
                .saturating_sub(self.mat.cursor)
                .min(rest.len());
            let (head, tail) = rest.split_at(take);
            if let Some(dst) = self
                .mat
                .frame
                .get_mut(self.mat.cursor..self.mat.cursor + take)
            {
                dst.copy_from_slice(head);
            }
            self.mat.cursor += take;
            rest = tail;
            self.mat.skip_middle();
        }
        if !spilled {
            self.mat.slot += 1;
        }
        if self.mat.slot == MAT_UNITS_PER_FRAME {
            self.emit_mat(out);
            self.mat.frame.clear();
        }
    }

    fn emit_mat(&mut self, out: &mut Vec<u8>) {
        let start = out.len();
        put_preamble(out, PC_MAT, MAT_FRAME_BYTES as u16);
        put_swapped(out, &self.mat.frame);
        out.resize(start + MAT_PERIOD * STEREO_FRAME_BYTES, 0);
    }

    fn check_rate(&self, found: u32) -> Result<(), PackError> {
        if found == self.source_rate {
            Ok(())
        } else {
            Err(PackError::RateChanged {
                expected: self.source_rate,
                found,
            })
        }
    }
}

fn put_preamble(out: &mut Vec<u8>, pc: u16, pd: u16) {
    for word in [PA, PB, pc, pd] {
        out.extend_from_slice(&word.to_le_bytes());
    }
}

fn put_swapped(out: &mut Vec<u8>, payload: &[u8]) {
    let (pairs, tail) = payload.as_chunks::<2>();
    for [a, b] in pairs {
        out.push(*b);
        out.push(*a);
    }
    if let Some(last) = tail.first() {
        out.push(0);
        out.push(*last);
    }
}

fn put_burst(
    out: &mut Vec<u8>,
    pc: u16,
    payload: &[u8],
    pd: usize,
    period_frames: usize,
) -> Result<(), PackError> {
    let burst_bytes = period_frames * STEREO_FRAME_BYTES;
    let room = burst_bytes - PREAMBLE_BYTES;
    if payload.len() > room {
        return Err(PackError::TooLarge {
            bytes: payload.len(),
            room,
        });
    }
    let pd = u16::try_from(pd).map_err(|_| PackError::TooLarge {
        bytes: payload.len(),
        room,
    })?;
    let start = out.len();
    put_preamble(out, pc, pd);
    put_swapped(out, payload);
    out.resize(start + burst_bytes, 0);
    Ok(())
}
