#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FramingError {
    Truncated,
    BadSync,
    BadHeader,
}

impl std::fmt::Display for FramingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Truncated => write!(f, "frame shorter than its header says"),
            Self::BadSync => write!(f, "no sync word at the frame start"),
            Self::BadHeader => write!(f, "frame header has a reserved value"),
        }
    }
}

impl std::error::Error for FramingError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ac3Frame {
    pub bytes: usize,
    pub sample_rate: u32,
    pub bsmod: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Eac3Frame {
    pub bytes: usize,
    pub sample_rate: u32,
    pub independent: bool,
    pub substream: u8,
    pub blocks: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DolbyFrame {
    Ac3(Ac3Frame),
    Eac3(Eac3Frame),
}

impl DolbyFrame {
    pub fn bytes(self) -> usize {
        match self {
            Self::Ac3(f) => f.bytes,
            Self::Eac3(f) => f.bytes,
        }
    }
}

const AC3_SYNC: [u8; 2] = [0x0b, 0x77];
const AC3_BITRATES_KBPS: [u32; 19] = [
    32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640,
];
const EAC3_REDUCED_RATES: [u32; 3] = [24_000, 22_050, 16_000];
const EAC3_BLOCKS: [u8; 4] = [1, 2, 3, 6];

fn byte(data: &[u8], i: usize) -> Result<u8, FramingError> {
    data.get(i).copied().ok_or(FramingError::Truncated)
}

pub fn parse_dolby(data: &[u8]) -> Result<DolbyFrame, FramingError> {
    if data.get(..2) != Some(&AC3_SYNC[..]) {
        return Err(FramingError::BadSync);
    }
    let bsid = byte(data, 5)? >> 3;
    match bsid {
        0..=10 => parse_ac3(data, bsid.saturating_sub(8)).map(DolbyFrame::Ac3),
        11..=16 => parse_eac3(data).map(DolbyFrame::Eac3),
        _ => Err(FramingError::BadHeader),
    }
}

fn parse_ac3(data: &[u8], rate_shift: u8) -> Result<Ac3Frame, FramingError> {
    let b4 = byte(data, 4)?;
    let fscod = b4 >> 6;
    let frmsizecod = usize::from(b4 & 0x3f);
    let kbps = *AC3_BITRATES_KBPS
        .get(frmsizecod / 2)
        .ok_or(FramingError::BadHeader)?;
    let (sample_rate, words) = match fscod {
        0 => (48_000, kbps * 2),
        1 => (
            44_100,
            kbps * 1000 * 1536 / 44_100 / 16 + (frmsizecod as u32 & 1),
        ),
        2 => (32_000, kbps * 3),
        _ => return Err(FramingError::BadHeader),
    };
    let bytes = words as usize * 2;
    if data.len() < bytes {
        return Err(FramingError::Truncated);
    }
    Ok(Ac3Frame {
        bytes,
        sample_rate: sample_rate >> rate_shift,
        bsmod: byte(data, 5)? & 0x07,
    })
}

fn parse_eac3(data: &[u8]) -> Result<Eac3Frame, FramingError> {
    let b2 = byte(data, 2)?;
    let b3 = byte(data, 3)?;
    let b4 = byte(data, 4)?;
    let strmtyp = b2 >> 6;
    let frmsiz = (usize::from(b2 & 0x07) << 8) | usize::from(b3);
    let bytes = (frmsiz + 1) * 2;
    let fscod = b4 >> 6;
    let blocks_at = |code: u8| EAC3_BLOCKS.get(usize::from(code & 3)).copied();
    let (sample_rate, blocks) = match fscod {
        0 => (48_000, blocks_at(b4 >> 4)),
        1 => (44_100, blocks_at(b4 >> 4)),
        2 => (32_000, blocks_at(b4 >> 4)),
        _ => (
            *EAC3_REDUCED_RATES
                .get(usize::from((b4 >> 4) & 3))
                .ok_or(FramingError::BadHeader)?,
            Some(6),
        ),
    };
    let blocks = blocks.ok_or(FramingError::BadHeader)?;
    if strmtyp == 3 {
        return Err(FramingError::BadHeader);
    }
    if data.len() < bytes {
        return Err(FramingError::Truncated);
    }
    Ok(Eac3Frame {
        bytes,
        sample_rate,
        independent: strmtyp != 1,
        substream: (b2 >> 3) & 0x07,
        blocks,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DtsFrame {
    pub core_bytes: usize,
    pub samples: u32,
}

const DTS_SYNC_BE: [u8; 4] = [0x7f, 0xfe, 0x80, 0x01];

pub fn parse_dts(data: &[u8]) -> Result<DtsFrame, FramingError> {
    if data.get(..4) != Some(&DTS_SYNC_BE[..]) {
        return Err(FramingError::BadSync);
    }
    let b4 = byte(data, 4)?;
    let b5 = byte(data, 5)?;
    let b6 = byte(data, 6)?;
    let b7 = byte(data, 7)?;
    let nblks = (u32::from(b4 & 0x01) << 6) | u32::from(b5 >> 2);
    let fsize = (usize::from(b5 & 0x03) << 12) | (usize::from(b6) << 4) | usize::from(b7 >> 4);
    let core_bytes = fsize + 1;
    if core_bytes < 96 {
        return Err(FramingError::BadHeader);
    }
    if data.len() < core_bytes {
        return Err(FramingError::Truncated);
    }
    Ok(DtsFrame {
        core_bytes,
        samples: (nblks + 1) * 32,
    })
}

const TRUEHD_MAJOR_SYNC: [u8; 4] = [0xf8, 0x72, 0x6f, 0xba];

pub fn truehd_unit_bytes(data: &[u8]) -> Result<usize, FramingError> {
    let words = (usize::from(byte(data, 0)? & 0x0f) << 8) | usize::from(byte(data, 1)?);
    let bytes = words * 2;
    if bytes < 4 {
        return Err(FramingError::BadHeader);
    }
    if data.len() < bytes {
        return Err(FramingError::Truncated);
    }
    Ok(bytes)
}

pub fn truehd_has_major_sync(unit: &[u8]) -> bool {
    unit.get(4..8) == Some(&TRUEHD_MAJOR_SYNC[..])
}
