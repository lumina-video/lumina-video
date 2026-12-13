use crate::colour::{
    ColourInfo, ContentLight, DolbyVisionInfo, DolbyVisionProfile, Hdr10Plus, MasteringDisplay,
    Matrix, Primaries, Range, Transfer,
};

pub const MAX_RPU_BYTES: usize = 65_536;
pub const MAX_SEI_BYTES: usize = 1 << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParseError {
    Truncated,
    Invalid,
    Unsupported,
    TooLarge,
}

pub struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub fn bits_left(&self) -> usize {
        (self.data.len() * 8).saturating_sub(self.pos)
    }

    pub fn read(&mut self, n: u32) -> Result<u32, ParseError> {
        if n > 32 {
            return Err(ParseError::Invalid);
        }
        if self.bits_left() < n as usize {
            return Err(ParseError::Truncated);
        }
        let mut out = 0u32;
        for _ in 0..n {
            let byte = self.data.get(self.pos / 8).copied().unwrap_or(0);
            let bit = (byte >> (7 - (self.pos % 8))) & 1;
            out = (out << 1) | bit as u32;
            self.pos += 1;
        }
        Ok(out)
    }

    pub fn flag(&mut self) -> Result<bool, ParseError> {
        Ok(self.read(1)? == 1)
    }

    pub fn ue(&mut self) -> Result<u32, ParseError> {
        let mut zeros = 0u32;
        while !self.flag()? {
            zeros += 1;
            if zeros > 31 {
                return Err(ParseError::Invalid);
            }
        }
        if zeros == 0 {
            return Ok(0);
        }
        let rest = self.read(zeros)?;
        Ok(((1u32 << zeros) - 1).wrapping_add(rest))
    }
}

pub fn unescape(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let mut zeros = 0usize;
    for &b in data {
        if zeros >= 2 && b == 3 {
            zeros = 0;
            continue;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
        out.push(b);
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeiMessage<'a> {
    pub payload_type: u32,
    pub payload: &'a [u8],
}

pub fn sei_messages(rbsp: &[u8]) -> Vec<SeiMessage<'_>> {
    let mut out = Vec::new();
    let mut i = 0usize;
    let rbsp = &rbsp[..rbsp.len().min(MAX_SEI_BYTES)];
    while i < rbsp.len() {
        if rbsp.len() - i <= 1 && rbsp.get(i) == Some(&0x80) {
            break;
        }
        let mut payload_type = 0u32;
        loop {
            let Some(&b) = rbsp.get(i) else {
                return out;
            };
            i += 1;
            payload_type = payload_type.saturating_add(b as u32);
            if b != 0xFF {
                break;
            }
        }
        let mut size = 0usize;
        loop {
            let Some(&b) = rbsp.get(i) else {
                return out;
            };
            i += 1;
            size = size.saturating_add(b as usize);
            if b != 0xFF {
                break;
            }
        }
        let Some(end) = i.checked_add(size) else {
            return out;
        };
        let Some(payload) = rbsp.get(i..end) else {
            return out;
        };
        out.push(SeiMessage {
            payload_type,
            payload,
        });
        i = end;
    }
    out
}

fn be16(d: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_be_bytes([*d.get(at)?, *d.get(at + 1)?]))
}

fn be32(d: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes([
        *d.get(at)?,
        *d.get(at + 1)?,
        *d.get(at + 2)?,
        *d.get(at + 3)?,
    ]))
}

pub fn parse_mastering_display(payload: &[u8]) -> Result<MasteringDisplay, ParseError> {
    if payload.len() < 24 {
        return Err(ParseError::Truncated);
    }
    let chroma = |at: usize| -> Option<(f32, f32)> {
        Some((
            be16(payload, at)? as f32 * 0.00002,
            be16(payload, at + 2)? as f32 * 0.00002,
        ))
    };
    let green = chroma(0).ok_or(ParseError::Truncated)?;
    let blue = chroma(4).ok_or(ParseError::Truncated)?;
    let red = chroma(8).ok_or(ParseError::Truncated)?;
    let white = chroma(12).ok_or(ParseError::Truncated)?;
    let max = be32(payload, 16).ok_or(ParseError::Truncated)?;
    let min = be32(payload, 20).ok_or(ParseError::Truncated)?;
    Ok(MasteringDisplay {
        red,
        green,
        blue,
        white,
        max_nits: max as f32 * 0.0001,
        min_nits: min as f32 * 0.0001,
    })
}

pub fn parse_content_light(payload: &[u8]) -> Result<ContentLight, ParseError> {
    match (be16(payload, 0), be16(payload, 2)) {
        (Some(max_cll), Some(max_fall)) => Ok(ContentLight { max_cll, max_fall }),
        _ => Err(ParseError::Truncated),
    }
}

pub fn parse_hdr10_plus_t35(payload: &[u8]) -> Result<Hdr10Plus, ParseError> {
    if payload.len() < 7 {
        return Err(ParseError::Truncated);
    }
    if payload[0] != 0xB5 || be16(payload, 1) != Some(0x003C) || be16(payload, 3) != Some(0x0001) {
        return Err(ParseError::Invalid);
    }
    let mut r = BitReader::new(&payload[5..]);
    if r.read(8)? != 4 {
        return Err(ParseError::Invalid);
    }
    let application_version = r.read(8)? as u8;
    if application_version > 1 {
        return Err(ParseError::Unsupported);
    }
    let windows = r.read(2)?;
    if windows != 1 {
        return if windows == 0 {
            Err(ParseError::Invalid)
        } else {
            Err(ParseError::Unsupported)
        };
    }
    let targeted_peak_nits = r.read(27)? as f32;
    if r.flag()? {
        let rows = r.read(5)?;
        let cols = r.read(5)?;
        let cells = rows.checked_mul(cols).ok_or(ParseError::Invalid)?;
        if cells as usize * 4 > r.bits_left() {
            return Err(ParseError::Truncated);
        }
        for _ in 0..cells {
            r.read(4)?;
        }
    }
    let mut maxscl = [0f32; 3];
    for m in maxscl.iter_mut() {
        *m = r.read(17)? as f32 * 0.1;
    }
    let average_maxrgb = r.read(17)? as f32 * 0.1;
    let count = r.read(4)?;
    let mut percentiles = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let percent = r.read(7)? as u8;
        let value = r.read(17)? as f32 * 0.1;
        percentiles.push((percent, value));
    }
    r.read(10)?;
    if r.flag()? {
        let rows = r.read(5)?;
        let cols = r.read(5)?;
        let cells = rows.checked_mul(cols).ok_or(ParseError::Invalid)?;
        if cells as usize * 4 > r.bits_left() {
            return Err(ParseError::Truncated);
        }
        for _ in 0..cells {
            r.read(4)?;
        }
    }
    let mut knee_point = None;
    let mut bezier_anchors = Vec::new();
    if r.flag()? {
        let kx = r.read(12)? as f32 / 4095.0;
        let ky = r.read(12)? as f32 / 4095.0;
        knee_point = Some((kx, ky));
        let n = r.read(4)?;
        for _ in 0..n {
            bezier_anchors.push(r.read(10)? as f32 / 1023.0);
        }
    }
    Ok(Hdr10Plus {
        application_version,
        targeted_peak_nits,
        maxscl,
        average_maxrgb,
        percentiles,
        knee_point,
        bezier_anchors,
    })
}

pub fn parse_dovi_config(record: &[u8]) -> Result<DolbyVisionInfo, ParseError> {
    if record.len() < 5 {
        return Err(ParseError::Truncated);
    }
    let major = record[0];
    if major == 0 || major > 2 {
        return Err(ParseError::Unsupported);
    }
    let word = u16::from_be_bytes([record[2], record[3]]);
    let profile = ((word >> 9) & 0x7F) as u8;
    let level = ((word >> 3) & 0x3F) as u8;
    let rpu_present = word & 0b100 != 0;
    let el_present = word & 0b010 != 0;
    let bl_present = word & 0b001 != 0;
    let compat = record[4] >> 4;
    if profile == 0 {
        return Err(ParseError::Invalid);
    }
    Ok(DolbyVisionInfo {
        profile: DolbyVisionProfile::from_number(profile),
        level,
        rpu_present,
        el_present,
        bl_present,
        bl_compatibility_id: compat,
        inferred: false,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RpuHeader {
    pub rpu_type: u8,
    pub rpu_format: u16,
    pub profile_field: u8,
    pub level_field: u8,
    pub seq_info_present: bool,
    pub full_range: Option<bool>,
    pub bl_bit_depth: Option<u8>,
    pub el_bit_depth: Option<u8>,
    pub vdr_bit_depth: Option<u8>,
}

pub fn parse_rpu_header(rpu: &[u8]) -> Result<RpuHeader, ParseError> {
    if rpu.len() > MAX_RPU_BYTES {
        return Err(ParseError::TooLarge);
    }
    let mut r = BitReader::new(rpu);
    let rpu_type = r.read(6)? as u8;
    let rpu_format = r.read(11)? as u16;
    if rpu_type != 2 {
        return Err(ParseError::Unsupported);
    }
    let profile_field = r.read(4)? as u8;
    let level_field = r.read(4)? as u8;
    let seq_info_present = r.flag()?;
    let mut full_range = None;
    let mut bl_bit_depth = None;
    let mut el_bit_depth = None;
    let mut vdr_bit_depth = None;
    if seq_info_present {
        r.flag()?;
        let coefficient_data_type = r.read(2)?;
        if coefficient_data_type == 0 {
            r.ue()?;
        }
        r.read(2)?;
        full_range = Some(r.flag()?);
        if rpu_format & 0x700 == 0 {
            bl_bit_depth = Some(r.ue()?.min(8) as u8 + 8);
            el_bit_depth = Some(r.ue()?.min(8) as u8 + 8);
            vdr_bit_depth = Some(r.ue()?.min(8) as u8 + 8);
        }
    }
    Ok(RpuHeader {
        rpu_type,
        rpu_format,
        profile_field,
        level_field,
        seq_info_present,
        full_range,
        bl_bit_depth,
        el_bit_depth,
        vdr_bit_depth,
    })
}

pub fn parse_rpu_nal(nal: &[u8]) -> Result<RpuHeader, ParseError> {
    if nal.len() > MAX_RPU_BYTES + 3 {
        return Err(ParseError::TooLarge);
    }
    if nal.len() < 3 {
        return Err(ParseError::Truncated);
    }
    let nal_type = (nal[0] >> 1) & 0x3F;
    if nal_type != 62 {
        return Err(ParseError::Invalid);
    }
    let body = unescape(&nal[2..]);
    if body.first() != Some(&0x19) {
        return Err(ParseError::Invalid);
    }
    parse_rpu_header(&body[1..])
}

pub fn infer_dolby_vision(
    header: &RpuHeader,
    el_nal_seen: bool,
    transfer_pq: bool,
    transfer_hlg: bool,
    matrix_ipt: bool,
) -> DolbyVisionInfo {
    let (profile, compat) = if el_nal_seen {
        (7, 6)
    } else if matrix_ipt || (!transfer_pq && !transfer_hlg && header.vdr_bit_depth.is_none()) {
        (5, 0)
    } else if transfer_hlg {
        (8, 4)
    } else if transfer_pq {
        (8, 1)
    } else {
        (8, 2)
    };
    DolbyVisionInfo {
        profile: DolbyVisionProfile::from_number(profile),
        level: header.level_field,
        rpu_present: true,
        el_present: el_nal_seen,
        bl_present: true,
        bl_compatibility_id: compat,
        inferred: true,
    }
}

const MAX_NALS_PER_PACKET: usize = 64;

pub fn hevc_length_size(extradata: &[u8]) -> Option<usize> {
    if extradata.len() >= 23 && extradata[0] == 1 {
        Some((extradata[21] & 3) as usize + 1)
    } else {
        None
    }
}

fn split_nal_units(data: &[u8], length_size: Option<usize>) -> Vec<&[u8]> {
    let mut out = Vec::new();
    match length_size {
        Some(n) if (1..=4).contains(&n) => {
            let mut at = 0usize;
            while out.len() < MAX_NALS_PER_PACKET {
                let Some(prefix) = data.get(at..at + n) else {
                    break;
                };
                let len = prefix.iter().fold(0usize, |a, b| (a << 8) | *b as usize);
                let start = at + n;
                let Some(nal) = start.checked_add(len).and_then(|end| data.get(start..end)) else {
                    break;
                };
                if nal.is_empty() {
                    break;
                }
                out.push(nal);
                at = start + len;
            }
        }
        Some(_) => {}
        None => {
            let mut starts = Vec::new();
            let mut i = 0usize;
            while i + 3 <= data.len() && starts.len() <= MAX_NALS_PER_PACKET {
                if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
                    starts.push(i + 3);
                    i += 3;
                } else {
                    i += 1;
                }
            }
            for (k, s) in starts.iter().enumerate().take(MAX_NALS_PER_PACKET) {
                let mut end = starts.get(k + 1).map(|n| n - 3).unwrap_or(data.len());
                while end > *s && data.get(end - 1) == Some(&0) {
                    end -= 1;
                }
                if let Some(nal) = data.get(*s..end) {
                    if !nal.is_empty() {
                        out.push(nal);
                    }
                }
            }
        }
    }
    out
}

pub fn hdr10_plus_from_hevc_packet(data: &[u8], length_size: Option<usize>) -> Option<Hdr10Plus> {
    for nal in split_nal_units(data, length_size) {
        let nal_type = (nal.first()? >> 1) & 0x3F;
        if nal_type != 39 && nal_type != 40 {
            continue;
        }
        let body = unescape(nal.get(2..)?);
        for m in sei_messages(&body) {
            if m.payload_type == 4 {
                if let Ok(h) = parse_hdr10_plus_t35(m.payload) {
                    return Some(h);
                }
            }
        }
    }
    None
}

pub struct StreamColourTags<'a> {
    pub primaries: u8,
    pub transfer: u8,
    pub matrix: u8,
    pub range: i32,
    pub bit_depth: u8,
    pub width: u32,
    pub mastering: Option<&'a [u8]>,
    pub content_light: Option<&'a [u8]>,
    pub dovi_config: Option<&'a [u8]>,
}

fn rational(d: &[u8], at: usize) -> Option<f32> {
    let num = i32::from_ne_bytes(d.get(at..at + 4)?.try_into().ok()?);
    let den = i32::from_ne_bytes(d.get(at + 4..at + 8)?.try_into().ok()?);
    (den != 0).then(|| num as f32 / den as f32)
}

pub fn parse_ffmpeg_mastering(d: &[u8]) -> Result<MasteringDisplay, ParseError> {
    if d.len() < 88 {
        return Err(ParseError::Truncated);
    }
    let has_primaries = i32::from_ne_bytes(d[80..84].try_into().map_err(|_| ParseError::Invalid)?);
    let has_luminance = i32::from_ne_bytes(d[84..88].try_into().map_err(|_| ParseError::Invalid)?);
    let mut out = MasteringDisplay::default();
    if has_primaries != 0 {
        let point = |i: usize| -> Option<(f32, f32)> {
            Some((rational(d, i * 16)?, rational(d, i * 16 + 8)?))
        };
        out.red = point(0).ok_or(ParseError::Invalid)?;
        out.green = point(1).ok_or(ParseError::Invalid)?;
        out.blue = point(2).ok_or(ParseError::Invalid)?;
        out.white = (
            rational(d, 48).ok_or(ParseError::Invalid)?,
            rational(d, 56).ok_or(ParseError::Invalid)?,
        );
    }
    if has_luminance != 0 {
        out.min_nits = rational(d, 64).ok_or(ParseError::Invalid)?;
        out.max_nits = rational(d, 72).ok_or(ParseError::Invalid)?;
    }
    Ok(out)
}

pub fn parse_ffmpeg_content_light(d: &[u8]) -> Result<ContentLight, ParseError> {
    let max_cll = d.get(0..4).ok_or(ParseError::Truncated)?;
    let max_fall = d.get(4..8).ok_or(ParseError::Truncated)?;
    let clamp = |b: &[u8]| -> u16 {
        let v = u32::from_ne_bytes([b[0], b[1], b[2], b[3]]);
        v.min(u16::MAX as u32) as u16
    };
    Ok(ContentLight {
        max_cll: clamp(max_cll),
        max_fall: clamp(max_fall),
    })
}

pub fn parse_ffmpeg_dovi(d: &[u8]) -> Result<DolbyVisionInfo, ParseError> {
    if d.len() < 9 {
        return Err(ParseError::Truncated);
    }
    if d[0] == 0 || d[0] > 2 {
        return Err(ParseError::Unsupported);
    }
    if d[2] == 0 || d[2] > 127 || d[3] > 63 || d[7] > 15 {
        return Err(ParseError::Invalid);
    }
    Ok(DolbyVisionInfo {
        profile: DolbyVisionProfile::from_number(d[2]),
        level: d[3],
        rpu_present: d[4] != 0,
        el_present: d[5] != 0,
        bl_present: d[6] != 0,
        bl_compatibility_id: d[7],
        inferred: false,
    })
}

pub fn colour_from_stream(tags: &StreamColourTags<'_>) -> ColourInfo {
    let mut c = ColourInfo {
        primaries: Primaries::from_h273(tags.primaries),
        transfer: Transfer::from_h273(tags.transfer),
        matrix: Matrix::from_h273(tags.matrix),
        range: match tags.range {
            1 => Range::Limited,
            2 => Range::Full,
            _ => Range::Unspecified,
        },
        bit_depth: tags.bit_depth,
        width: tags.width,
        ..Default::default()
    };
    c.mastering = tags
        .mastering
        .and_then(|d| parse_ffmpeg_mastering(d).ok())
        .filter(MasteringDisplay::is_present);
    c.content_light = tags
        .content_light
        .and_then(|d| parse_ffmpeg_content_light(d).ok())
        .filter(|l| l.max_cll > 0 || l.max_fall > 0);
    c.dolby_vision = tags.dovi_config.and_then(|d| parse_ffmpeg_dovi(d).ok());
    c
}

#[derive(Default)]
pub struct SeiColour {
    pub mastering: Option<MasteringDisplay>,
    pub content_light: Option<ContentLight>,
    pub hdr10_plus: Option<Hdr10Plus>,
    pub alternative_transfer: Option<u8>,
}

pub fn collect_sei(rbsp: &[u8]) -> SeiColour {
    let mut out = SeiColour::default();
    for m in sei_messages(rbsp) {
        match m.payload_type {
            137 => out.mastering = parse_mastering_display(m.payload).ok(),
            144 => out.content_light = parse_content_light(m.payload).ok(),
            147 => out.alternative_transfer = m.payload.first().copied(),
            4 => {
                if let Ok(p) = parse_hdr10_plus_t35(m.payload) {
                    out.hdr10_plus = Some(p);
                }
            }
            _ => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) struct BitWriter {
        pub bytes: Vec<u8>,
        used: u32,
    }

    impl BitWriter {
        pub fn new() -> Self {
            Self {
                bytes: Vec::new(),
                used: 0,
            }
        }
        pub fn put(&mut self, value: u32, n: u32) {
            for i in (0..n).rev() {
                if self.used == 0 {
                    self.bytes.push(0);
                }
                let bit = ((value >> i) & 1) as u8;
                if let Some(last) = self.bytes.last_mut() {
                    *last |= bit << (7 - self.used);
                }
                self.used = (self.used + 1) % 8;
            }
        }
        pub fn ue(&mut self, v: u32) {
            let x = v + 1;
            let len = 32 - x.leading_zeros();
            self.put(0, len - 1);
            self.put(x, len);
        }
    }

    fn mastering_bytes() -> Vec<u8> {
        let mut v = Vec::new();
        for (x, y) in [
            (8500u16, 39850u16),
            (6550, 2300),
            (35400, 14600),
            (15635, 16450),
        ] {
            v.extend_from_slice(&x.to_be_bytes());
            v.extend_from_slice(&y.to_be_bytes());
        }
        v.extend_from_slice(&10_000_000u32.to_be_bytes());
        v.extend_from_slice(&50u32.to_be_bytes());
        v
    }

    fn hdr10_plus_payload() -> Vec<u8> {
        let mut v = vec![0xB5, 0x00, 0x3C, 0x00, 0x01];
        let mut w = BitWriter::new();
        w.put(4, 8);
        w.put(1, 8);
        w.put(1, 2);
        w.put(1000, 27);
        w.put(0, 1);
        w.put(5000, 17);
        w.put(4000, 17);
        w.put(3000, 17);
        w.put(1234, 17);
        w.put(2, 4);
        w.put(50, 7);
        w.put(900, 17);
        w.put(99, 7);
        w.put(8000, 17);
        w.put(100, 10);
        w.put(0, 1);
        w.put(1, 1);
        w.put(2048, 12);
        w.put(1024, 12);
        w.put(2, 4);
        w.put(512, 10);
        w.put(1023, 10);
        v.extend_from_slice(&w.bytes);
        v
    }

    fn sei(payload_type: u8, payload: &[u8]) -> Vec<u8> {
        let mut v = vec![payload_type, payload.len() as u8];
        v.extend_from_slice(payload);
        v
    }

    #[test]
    fn mastering_display_decodes_units() {
        let m = parse_mastering_display(&mastering_bytes()).unwrap();
        assert!((m.max_nits - 1000.0).abs() < 1e-3);
        assert!((m.min_nits - 0.005).abs() < 1e-6);
        assert!((m.green.0 - 0.17).abs() < 1e-5);
        assert!((m.red.0 - 0.708).abs() < 1e-5);
        assert!((m.white.0 - 0.3127).abs() < 1e-5);
    }

    #[test]
    fn content_light_decodes() {
        let c = parse_content_light(&[0x03, 0xE8, 0x01, 0x90]).unwrap();
        assert_eq!((c.max_cll, c.max_fall), (1000, 400));
    }

    #[test]
    fn hdr10_plus_decodes_the_curve() {
        let h = parse_hdr10_plus_t35(&hdr10_plus_payload()).unwrap();
        assert_eq!(h.application_version, 1);
        assert_eq!(h.targeted_peak_nits, 1000.0);
        assert!((h.maxscl[0] - 500.0).abs() < 0.01);
        assert!((h.average_maxrgb - 123.4).abs() < 0.01);
        assert_eq!(h.percentiles.len(), 2);
        assert_eq!(h.percentiles[1].0, 99);
        let (kx, ky) = h.knee_point.unwrap();
        assert!((kx - 2048.0 / 4095.0).abs() < 1e-6);
        assert!((ky - 1024.0 / 4095.0).abs() < 1e-6);
        assert_eq!(h.bezier_anchors.len(), 2);
        assert!((h.bezier_anchors[1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn hdr10_plus_decision_table() {
        let good = hdr10_plus_payload();
        let mut wrong_country = good.clone();
        wrong_country[0] = 0xB4;
        let mut wrong_app = good.clone();
        wrong_app[5] = 2;
        let mut future_version = good.clone();
        future_version[6] = 9;
        let mut two_windows = good.clone();
        two_windows[7] = (two_windows[7] & 0x3F) | 0x80;
        let mut zero_windows = good.clone();
        zero_windows[7] &= 0x3F;
        assert_eq!(
            parse_hdr10_plus_t35(&wrong_country),
            Err(ParseError::Invalid)
        );
        assert_eq!(parse_hdr10_plus_t35(&wrong_app), Err(ParseError::Invalid));
        assert_eq!(
            parse_hdr10_plus_t35(&future_version),
            Err(ParseError::Unsupported)
        );
        assert_eq!(
            parse_hdr10_plus_t35(&two_windows),
            Err(ParseError::Unsupported)
        );
        assert_eq!(
            parse_hdr10_plus_t35(&zero_windows),
            Err(ParseError::Invalid)
        );
        assert_eq!(parse_hdr10_plus_t35(&good[..9]), Err(ParseError::Truncated));
    }

    fn dovi_record(profile: u16, level: u16, flags: u16, compat: u8) -> Vec<u8> {
        let word = (profile << 9) | (level << 3) | flags;
        let mut v = vec![1, 0];
        v.extend_from_slice(&word.to_be_bytes());
        v.push(compat << 4);
        v.extend_from_slice(&[0u8; 19]);
        v
    }

    #[test]
    fn dovi_config_decision_table() {
        let cases = [
            (5u16, 6u16, 0b101u16, 0u8, DolbyVisionProfile::P5, false),
            (7, 6, 0b111, 6, DolbyVisionProfile::P7, true),
            (8, 9, 0b101, 1, DolbyVisionProfile::P8, false),
            (8, 9, 0b101, 2, DolbyVisionProfile::P8, false),
            (8, 9, 0b101, 4, DolbyVisionProfile::P8, false),
            (9, 3, 0b101, 2, DolbyVisionProfile::P9, false),
            (10, 6, 0b101, 1, DolbyVisionProfile::P10, false),
            (31, 1, 0b101, 0, DolbyVisionProfile::Unknown(31), false),
        ];
        for (p, l, f, c, want, el) in cases {
            let info = parse_dovi_config(&dovi_record(p, l, f, c)).unwrap();
            assert_eq!(info.profile, want);
            assert_eq!(info.level as u16, l);
            assert_eq!(info.bl_compatibility_id, c);
            assert_eq!(info.el_present, el);
            assert!(info.rpu_present);
            assert!(!info.inferred);
        }
        assert_eq!(parse_dovi_config(&[1, 0, 0]), Err(ParseError::Truncated));
        assert_eq!(
            parse_dovi_config(&dovi_record(0, 1, 5, 0)),
            Err(ParseError::Invalid)
        );
        let mut v3 = dovi_record(8, 1, 5, 1);
        v3[0] = 3;
        assert_eq!(parse_dovi_config(&v3), Err(ParseError::Unsupported));
    }

    fn rpu_bytes(full_range: bool, with_seq: bool) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.put(2, 6);
        w.put(0x000, 11);
        w.put(1, 4);
        w.put(6, 4);
        w.put(with_seq as u32, 1);
        if with_seq {
            w.put(0, 1);
            w.put(0, 2);
            w.ue(23);
            w.put(0, 2);
            w.put(full_range as u32, 1);
            w.ue(2);
            w.ue(2);
            w.ue(4);
        }
        w.put(0, 8);
        w.bytes
    }

    #[test]
    fn rpu_header_decodes_depths_and_range() {
        let h = parse_rpu_header(&rpu_bytes(false, true)).unwrap();
        assert_eq!(h.rpu_type, 2);
        assert_eq!(h.profile_field, 1);
        assert_eq!(h.level_field, 6);
        assert_eq!(h.full_range, Some(false));
        assert_eq!(h.bl_bit_depth, Some(10));
        assert_eq!(h.el_bit_depth, Some(10));
        assert_eq!(h.vdr_bit_depth, Some(12));
        let h = parse_rpu_header(&rpu_bytes(true, true)).unwrap();
        assert_eq!(h.full_range, Some(true));
        let h = parse_rpu_header(&rpu_bytes(true, false)).unwrap();
        assert!(!h.seq_info_present);
        assert_eq!(h.bl_bit_depth, None);
    }

    #[test]
    fn rpu_nal_unwraps_escapes_and_prefix() {
        let mut body = vec![0x19];
        body.extend_from_slice(&rpu_bytes(false, true));
        let mut nal = vec![62 << 1, 1];
        nal.extend_from_slice(&body);
        assert!(parse_rpu_nal(&nal).is_ok());
        let mut wrong_type = nal.clone();
        wrong_type[0] = 61 << 1;
        assert_eq!(parse_rpu_nal(&wrong_type), Err(ParseError::Invalid));
        let mut no_prefix = nal.clone();
        no_prefix[2] = 0x18;
        assert_eq!(parse_rpu_nal(&no_prefix), Err(ParseError::Invalid));
        assert_eq!(unescape(&[0, 0, 3, 1, 0, 0, 3]), vec![0, 0, 1, 0, 0]);
        assert_eq!(parse_rpu_nal(&nal[..2]), Err(ParseError::Truncated));
    }

    #[test]
    fn rpu_other_types_are_unsupported() {
        let mut w = BitWriter::new();
        w.put(1, 6);
        w.put(0, 11);
        w.put(0, 16);
        assert_eq!(parse_rpu_header(&w.bytes), Err(ParseError::Unsupported));
    }

    #[test]
    fn inference_matches_the_profile_table() {
        let h = parse_rpu_header(&rpu_bytes(false, true)).unwrap();
        let p = |el, pq, hlg, ipt| infer_dolby_vision(&h, el, pq, hlg, ipt);
        assert_eq!(p(true, true, false, false).profile, DolbyVisionProfile::P7);
        assert_eq!(p(false, true, false, false).bl_compatibility_id, 1);
        assert_eq!(p(false, false, true, false).bl_compatibility_id, 4);
        assert_eq!(p(false, false, false, true).profile, DolbyVisionProfile::P5);
        assert_eq!(p(false, false, false, false).bl_compatibility_id, 2);
        assert!(p(false, true, false, false).inferred);
    }

    #[test]
    fn sei_walk_collects_known_payloads() {
        let mut rbsp = Vec::new();
        rbsp.extend(sei(137, &mastering_bytes()));
        rbsp.extend(sei(144, &[0x03, 0xE8, 0x01, 0x90]));
        rbsp.extend(sei(4, &hdr10_plus_payload()));
        rbsp.extend(sei(147, &[18]));
        rbsp.push(0x80);
        let c = collect_sei(&rbsp);
        assert!(c.mastering.is_some());
        assert_eq!(c.content_light.unwrap().max_cll, 1000);
        assert!(c.hdr10_plus.is_some());
        assert_eq!(c.alternative_transfer, Some(18));
    }

    fn sei_nal(nal_type: u8, payload_type: u8, payload: &[u8]) -> Vec<u8> {
        let mut body = vec![payload_type, payload.len() as u8];
        body.extend_from_slice(payload);
        body.push(0x80);
        let mut escaped = Vec::new();
        let mut zeros = 0;
        for b in body {
            if zeros >= 2 && b <= 3 {
                escaped.push(3);
                zeros = 0;
            }
            zeros = if b == 0 { zeros + 1 } else { 0 };
            escaped.push(b);
        }
        let mut nal = vec![nal_type << 1, 1];
        nal.extend(escaped);
        nal
    }

    fn length_prefixed(nals: &[Vec<u8>], size: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for n in nals {
            out.extend_from_slice(&(n.len() as u32).to_be_bytes()[4 - size..]);
            out.extend_from_slice(n);
        }
        out
    }

    fn annex_b(nals: &[Vec<u8>]) -> Vec<u8> {
        let mut out = Vec::new();
        for n in nals {
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(n);
        }
        out
    }

    #[test]
    fn hdr10_plus_is_found_in_hevc_packets_in_both_framings() {
        let slice = vec![1 << 1, 1, 0xAF, 0x00, 0x00, 0x01, 0x10];
        for nal_type in [39u8, 40] {
            let sei = sei_nal(nal_type, 4, &hdr10_plus_payload());
            let nals = vec![sei, slice.clone()];
            for size in [1usize, 2, 4] {
                let h = hdr10_plus_from_hevc_packet(&length_prefixed(&nals, size), Some(size))
                    .unwrap_or_else(|| panic!("type {nal_type} size {size}"));
                assert_eq!(h.targeted_peak_nits, 1000.0);
                assert_eq!(h.percentiles.len(), 2);
            }
            let h = hdr10_plus_from_hevc_packet(&annex_b(&nals), None).expect("annex b");
            assert_eq!(h.bezier_anchors.len(), 2);
        }
    }

    #[test]
    fn hdr10_plus_decision_table_for_packets() {
        let slice = vec![1 << 1, 1, 0xAF];
        let other_sei = sei_nal(39, 137, &mastering_bytes());
        let wrong_t35 = sei_nal(39, 4, &[0xB5, 0x00, 0x31, 0x00, 0x47, 0x41, 0x39, 0x34]);
        for nals in [
            vec![slice.clone()],
            vec![other_sei],
            vec![wrong_t35],
            vec![],
        ] {
            assert!(hdr10_plus_from_hevc_packet(&length_prefixed(&nals, 4), Some(4)).is_none());
            assert!(hdr10_plus_from_hevc_packet(&annex_b(&nals), None).is_none());
        }
        let good = length_prefixed(&[sei_nal(39, 4, &hdr10_plus_payload())], 4);
        assert!(hdr10_plus_from_hevc_packet(&good, Some(0)).is_none());
        assert!(hdr10_plus_from_hevc_packet(&good, Some(5)).is_none());
        assert!(hdr10_plus_from_hevc_packet(&good, None).is_none());
        assert!(hdr10_plus_from_hevc_packet(&good[..good.len() - 3], Some(4)).is_none());
    }

    #[test]
    fn hevc_length_size_reads_the_hvcc_record() {
        let mut record = vec![0u8; 23];
        record[0] = 1;
        record[21] = 0xFF;
        assert_eq!(hevc_length_size(&record), Some(4));
        record[21] = 0xFC;
        assert_eq!(hevc_length_size(&record), Some(1));
        assert_eq!(hevc_length_size(&[0, 0, 0, 1, 0x40]), None);
        assert_eq!(hevc_length_size(&[]), None);
    }

    #[test]
    fn packet_scanner_survives_hostile_lengths_and_random_bytes() {
        let mut rng = Lcg(0xABCD_2437);
        for round in 0..5_000u32 {
            let len = (rng.next() % 300) as usize;
            let mut data: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
            if round % 3 == 0 && data.len() > 8 {
                data[0..4].copy_from_slice(&0xFFFF_FFFFu32.to_be_bytes());
            }
            if round % 5 == 0 && data.len() > 8 {
                data[0..4].copy_from_slice(&[0, 0, 0, 1]);
                data[4] = 39 << 1;
            }
            for size in [None, Some(1), Some(2), Some(3), Some(4)] {
                let _ = hdr10_plus_from_hevc_packet(&data, size);
            }
        }
        let many: Vec<u8> = std::iter::repeat_n([0u8, 0, 1, 0x4E, 1, 0x80], 10_000)
            .flatten()
            .collect();
        assert!(hdr10_plus_from_hevc_packet(&many, None).is_none());
    }

    #[test]
    fn ffmpeg_dovi_record_decision_table() {
        let ok = parse_ffmpeg_dovi(&[1, 0, 7, 6, 1, 1, 1, 6, 0]).unwrap();
        assert_eq!(ok.profile, DolbyVisionProfile::P7);
        assert!(ok.el_present && ok.rpu_present && ok.bl_present);
        assert_eq!(ok.bl_compatibility_id, 6);
        let p5 = parse_ffmpeg_dovi(&[1, 0, 5, 9, 1, 0, 1, 0, 0]).unwrap();
        assert_eq!(p5.base(), crate::colour::DolbyVisionBase::NoCompatibleBase);
        assert_eq!(parse_ffmpeg_dovi(&[1, 0, 8]), Err(ParseError::Truncated));
        assert_eq!(
            parse_ffmpeg_dovi(&[0, 0, 8, 6, 1, 0, 1, 1, 0]),
            Err(ParseError::Unsupported)
        );
        assert_eq!(
            parse_ffmpeg_dovi(&[1, 0, 0, 6, 1, 0, 1, 1, 0]),
            Err(ParseError::Invalid)
        );
        assert_eq!(
            parse_ffmpeg_dovi(&[1, 0, 8, 6, 1, 0, 1, 99, 0]),
            Err(ParseError::Invalid)
        );
    }

    #[test]
    fn ffmpeg_side_data_assembles_into_colour_info() {
        let mut m = Vec::new();
        let r = |n: i32, d: i32| {
            let mut v = n.to_ne_bytes().to_vec();
            v.extend_from_slice(&d.to_ne_bytes());
            v
        };
        for (n, d) in [
            (34000, 50000),
            (16000, 50000),
            (13250, 50000),
            (34500, 50000),
            (7500, 50000),
            (3000, 50000),
            (15635, 50000),
            (16450, 50000),
        ] {
            m.extend(r(n, d));
        }
        m.extend(r(1, 20000));
        m.extend(r(1000, 1));
        m.extend_from_slice(&1i32.to_ne_bytes());
        m.extend_from_slice(&1i32.to_ne_bytes());
        let mut cll = 1000u32.to_ne_bytes().to_vec();
        cll.extend_from_slice(&400u32.to_ne_bytes());
        let dovi = [1u8, 0, 8, 6, 1, 0, 1, 1, 0];
        let c = colour_from_stream(&StreamColourTags {
            primaries: 9,
            transfer: 16,
            matrix: 9,
            range: 1,
            bit_depth: 10,
            width: 3840,
            mastering: Some(&m),
            content_light: Some(&cll),
            dovi_config: Some(&dovi),
        });
        assert_eq!(c.transfer, Transfer::Pq);
        assert_eq!(c.primaries, Primaries::Bt2020);
        assert_eq!(c.range, Range::Limited);
        let md = c.mastering.unwrap();
        assert!((md.max_nits - 1000.0).abs() < 1e-3);
        assert!((md.min_nits - 0.00005).abs() < 1e-6);
        assert!((md.red.0 - 0.68).abs() < 1e-5);
        assert_eq!(c.content_light.unwrap().max_fall, 400);
        assert_eq!(c.dolby_vision.unwrap().profile, DolbyVisionProfile::P8);
        let empty = colour_from_stream(&StreamColourTags {
            primaries: 2,
            transfer: 2,
            matrix: 2,
            range: 0,
            bit_depth: 8,
            width: 640,
            mastering: Some(&m[..10]),
            content_light: Some(&cll[..3]),
            dovi_config: Some(&[1, 0, 0]),
        });
        assert!(empty.mastering.is_none() && empty.content_light.is_none());
        assert!(empty.dolby_vision.is_none());
        assert_eq!(empty.transfer, Transfer::Unspecified);
        let mut primaries_only = m.clone();
        if let Some(flag) = primaries_only.get_mut(84..88) {
            flag.copy_from_slice(&0i32.to_ne_bytes());
        }
        let c = colour_from_stream(&StreamColourTags {
            primaries: 9,
            transfer: 16,
            matrix: 9,
            range: 1,
            bit_depth: 10,
            width: 3840,
            mastering: Some(&primaries_only),
            content_light: None,
            dovi_config: None,
        });
        let md = c.mastering.expect("primaries without a peak are kept");
        assert!((md.red.0 - 0.68).abs() < 1e-5);
        assert_eq!(md.max_nits, 0.0);
        let mut neither = m.clone();
        if let Some(flags) = neither.get_mut(80..88) {
            flags.copy_from_slice(&[0; 8]);
        }
        let c = colour_from_stream(&StreamColourTags {
            primaries: 9,
            transfer: 16,
            matrix: 9,
            range: 1,
            bit_depth: 10,
            width: 3840,
            mastering: Some(&neither),
            content_light: None,
            dovi_config: None,
        });
        assert!(c.mastering.is_none());
    }

    #[test]
    fn sei_extended_type_and_size_bytes() {
        let payload = vec![7u8; 300];
        let mut rbsp = vec![0xFF, 0x05, 0xFF, 0x2D];
        rbsp.extend_from_slice(&payload);
        let msgs = sei_messages(&rbsp);
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].payload_type, 260);
        assert_eq!(msgs[0].payload.len(), 300);
    }

    #[test]
    fn declared_sizes_larger_than_the_data_are_dropped() {
        assert!(sei_messages(&[137, 0xFF, 0xFF, 0xFF, 0xFF, 5]).is_empty());
        assert!(sei_messages(&[137, 200, 1, 2, 3]).is_empty());
        assert!(sei_messages(&[137]).is_empty());
        assert!(sei_messages(&[]).is_empty());
        assert!(sei_messages(&[0xFF; 4096]).is_empty());
    }

    #[test]
    fn zero_length_inputs_do_not_panic() {
        assert!(parse_mastering_display(&[]).is_err());
        assert!(parse_content_light(&[]).is_err());
        assert!(parse_hdr10_plus_t35(&[]).is_err());
        assert!(parse_dovi_config(&[]).is_err());
        assert!(parse_rpu_header(&[]).is_err());
        assert!(parse_rpu_nal(&[]).is_err());
        assert!(collect_sei(&[]).mastering.is_none());
    }

    #[test]
    fn oversized_rpu_is_refused_without_work() {
        let big = vec![0u8; MAX_RPU_BYTES + 1];
        assert_eq!(parse_rpu_header(&big), Err(ParseError::TooLarge));
        let mut nal = vec![62 << 1, 1];
        nal.extend(vec![0u8; MAX_RPU_BYTES + 8]);
        assert_eq!(parse_rpu_nal(&nal), Err(ParseError::TooLarge));
    }

    #[test]
    fn huge_exp_golomb_and_cell_counts_are_bounded() {
        let mut r = BitReader::new(&[0u8; 16]);
        assert_eq!(r.ue(), Err(ParseError::Invalid));
        let mut p = hdr10_plus_payload();
        p.truncate(5 + 6);
        assert!(parse_hdr10_plus_t35(&p).is_err());
        let mut w = BitWriter::new();
        w.put(4, 8);
        w.put(1, 8);
        w.put(1, 2);
        w.put(1000, 27);
        w.put(1, 1);
        w.put(31, 5);
        w.put(31, 5);
        let mut payload = vec![0xB5, 0x00, 0x3C, 0x00, 0x01];
        payload.extend(w.bytes);
        assert_eq!(parse_hdr10_plus_t35(&payload), Err(ParseError::Truncated));
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
    }

    #[test]
    fn fuzz_loop_never_panics_and_keeps_allocation_bounded() {
        let mut rng = Lcg(0x5eed_2437);
        let seeds: Vec<Vec<u8>> = vec![
            mastering_bytes(),
            hdr10_plus_payload(),
            rpu_bytes(false, true),
            dovi_record(8, 6, 5, 1),
            {
                let mut v = Vec::new();
                v.extend(sei(137, &mastering_bytes()));
                v.extend(sei(4, &hdr10_plus_payload()));
                v
            },
        ];
        for round in 0..20_000u32 {
            let seed = &seeds[(round as usize) % seeds.len()];
            let mut data = if round % 4 == 0 {
                (0..(rng.next() % 600)).map(|_| rng.next() as u8).collect()
            } else {
                seed.clone()
            };
            if round % 4 != 0 && !data.is_empty() {
                for _ in 0..(1 + rng.next() % 4) {
                    let at = rng.next() as usize % data.len();
                    data[at] = rng.next() as u8;
                }
                if rng.next().is_multiple_of(3) {
                    let keep = rng.next() as usize % (data.len() + 1);
                    data.truncate(keep);
                }
            }
            let _ = parse_mastering_display(&data);
            let _ = parse_content_light(&data);
            if let Ok(h) = parse_hdr10_plus_t35(&data) {
                assert!(h.percentiles.len() <= 15);
                assert!(h.bezier_anchors.len() <= 15);
            }
            let _ = parse_dovi_config(&data);
            let _ = parse_rpu_header(&data);
            let mut nal = vec![62 << 1, 1, 0x19];
            nal.extend_from_slice(&data);
            let _ = parse_rpu_nal(&nal);
            let msgs = sei_messages(&data);
            let total: usize = msgs.iter().map(|m| m.payload.len()).sum();
            assert!(total <= data.len());
            let _ = collect_sei(&data);
        }
    }
}
