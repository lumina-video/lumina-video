struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn bit(&mut self) -> Option<u32> {
        let byte = *self.data.get(self.pos / 8)?;
        let bit = (byte >> (7 - (self.pos % 8))) & 1;
        self.pos += 1;
        Some(bit as u32)
    }

    fn u(&mut self, n: usize) -> Option<u32> {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.bit()?;
        }
        Some(v)
    }

    fn skip(&mut self, n: usize) -> Option<()> {
        if self.pos + n > self.data.len() * 8 {
            return None;
        }
        self.pos += n;
        Some(())
    }

    fn ue(&mut self) -> Option<u32> {
        let mut zeros = 0;
        while self.bit()? == 0 {
            zeros += 1;
            if zeros > 31 {
                return None;
            }
        }
        let rest = self.u(zeros)?;
        Some((1u32 << zeros) - 1 + rest)
    }

    fn se(&mut self) -> Option<i32> {
        let k = self.ue()?;
        Some(if k % 2 == 1 {
            k.div_ceil(2) as i32
        } else {
            -((k / 2) as i32)
        })
    }
}

fn unescape(nal: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(nal.len());
    let mut zeros = 0;
    for &b in nal {
        if zeros >= 2 && b == 3 {
            zeros = 0;
            continue;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
        out.push(b);
    }
    out
}

pub const MAX_REORDER_FRAMES: usize = 16;

fn h264_max_dpb_mbs(level_idc: u32) -> Option<u32> {
    Some(match level_idc {
        9 | 10 => 396,
        11 => 900,
        12 | 13 | 20 => 2376,
        21 => 4752,
        22 | 30 => 8100,
        31 => 18000,
        32 => 20480,
        40 | 41 => 32768,
        42 => 34816,
        50 => 110400,
        51 | 52 => 184320,
        60..=62 => 696320,
        _ => return None,
    })
}

fn skip_scaling_list(bits: &mut Bits, size: usize) -> Option<()> {
    let mut last = 8i32;
    let mut next = 8i32;
    for _ in 0..size {
        if next != 0 {
            let delta = bits.se()?;
            next = (last + delta + 256) % 256;
        }
        if next != 0 {
            last = next;
        }
    }
    Some(())
}

fn skip_hrd(bits: &mut Bits) -> Option<()> {
    let cpb_cnt = bits.ue()? + 1;
    bits.skip(8)?;
    for _ in 0..cpb_cnt {
        bits.ue()?;
        bits.ue()?;
        bits.skip(1)?;
    }
    bits.skip(20)
}

fn h264_sps_reorder(sps_nal: &[u8]) -> Option<usize> {
    let rbsp = unescape(sps_nal.get(1..)?);
    let mut b = Bits::new(&rbsp);
    let profile = b.u(8)?;
    b.skip(8)?;
    let level = b.u(8)?;
    b.ue()?;
    if matches!(
        profile,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135
    ) {
        let chroma_format = b.ue()?;
        if chroma_format == 3 {
            b.skip(1)?;
        }
        b.ue()?;
        b.ue()?;
        b.skip(1)?;
        if b.bit()? == 1 {
            let lists = if chroma_format == 3 { 12 } else { 8 };
            for i in 0..lists {
                if b.bit()? == 1 {
                    skip_scaling_list(&mut b, if i < 6 { 16 } else { 64 })?;
                }
            }
        }
    }
    b.ue()?;
    let poc_type = b.ue()?;
    match poc_type {
        0 => {
            b.ue()?;
        }
        1 => {
            b.skip(1)?;
            b.se()?;
            b.se()?;
            let cycle = b.ue()?;
            for _ in 0..cycle {
                b.se()?;
            }
        }
        _ => {}
    }
    b.ue()?;
    b.skip(1)?;
    let width_mbs = b.ue()?.checked_add(1)?;
    let height_map_units = b.ue()?.checked_add(1)?;
    let frame_mbs_only = b.bit()?;
    if frame_mbs_only == 0 {
        b.skip(1)?;
    }
    b.skip(1)?;
    if b.bit()? == 1 {
        for _ in 0..4 {
            b.ue()?;
        }
    }
    if poc_type == 2 {
        return Some(0);
    }
    let height_mbs = height_map_units.checked_mul(2 - frame_mbs_only)?;
    let frame_mbs = width_mbs.checked_mul(height_mbs)?;
    let level_bound = h264_max_dpb_mbs(level)
        .map(|mbs| (mbs / frame_mbs.max(1)).min(MAX_REORDER_FRAMES as u32) as usize)
        .unwrap_or(MAX_REORDER_FRAMES);
    if b.bit()? == 0 {
        return Some(level_bound);
    }
    if b.bit()? == 1 && b.u(8)? == 255 {
        b.skip(32)?;
    }
    if b.bit()? == 1 {
        b.skip(1)?;
    }
    if b.bit()? == 1 {
        b.skip(4)?;
        if b.bit()? == 1 {
            b.skip(24)?;
        }
    }
    if b.bit()? == 1 {
        b.ue()?;
        b.ue()?;
    }
    if b.bit()? == 1 {
        b.skip(65)?;
    }
    let nal_hrd = b.bit()?;
    if nal_hrd == 1 {
        skip_hrd(&mut b)?;
    }
    let vcl_hrd = b.bit()?;
    if vcl_hrd == 1 {
        skip_hrd(&mut b)?;
    }
    if nal_hrd == 1 || vcl_hrd == 1 {
        b.skip(1)?;
    }
    b.skip(1)?;
    if b.bit()? == 0 {
        return Some(level_bound);
    }
    b.skip(1)?;
    for _ in 0..4 {
        b.ue()?;
    }
    let reorder = b.ue()? as usize;
    Some(reorder.min(MAX_REORDER_FRAMES))
}

fn hevc_sps_reorder(sps_nal: &[u8]) -> Option<usize> {
    let rbsp = unescape(sps_nal.get(2..)?);
    let mut b = Bits::new(&rbsp);
    b.skip(4)?;
    let max_sub_layers_minus1 = b.u(3)? as usize;
    b.skip(1)?;
    b.skip(96)?;
    let mut profile_present = [false; 8];
    let mut level_present = [false; 8];
    for i in 0..max_sub_layers_minus1 {
        profile_present[i] = b.bit()? == 1;
        level_present[i] = b.bit()? == 1;
    }
    if max_sub_layers_minus1 > 0 {
        for _ in max_sub_layers_minus1..8 {
            b.skip(2)?;
        }
    }
    for i in 0..max_sub_layers_minus1 {
        if profile_present[i] {
            b.skip(88)?;
        }
        if level_present[i] {
            b.skip(8)?;
        }
    }
    b.ue()?;
    if b.ue()? == 3 {
        b.skip(1)?;
    }
    b.ue()?;
    b.ue()?;
    if b.bit()? == 1 {
        for _ in 0..4 {
            b.ue()?;
        }
    }
    b.ue()?;
    b.ue()?;
    b.ue()?;
    let ordering_info_present = b.bit()? == 1;
    let first = if ordering_info_present {
        0
    } else {
        max_sub_layers_minus1
    };
    let mut reorder = 0;
    for _ in first..=max_sub_layers_minus1 {
        b.ue()?;
        reorder = b.ue()? as usize;
        b.ue()?;
    }
    Some(reorder.min(MAX_REORDER_FRAMES))
}

fn avcc_first_sps(private: &[u8]) -> Option<&[u8]> {
    if *private.get(5)? & 0x1f == 0 {
        return None;
    }
    let len = u16::from_be_bytes([*private.get(6)?, *private.get(7)?]) as usize;
    private.get(8..8 + len)
}

fn hvcc_first_sps(private: &[u8]) -> Option<&[u8]> {
    let arrays = *private.get(22)? as usize;
    let mut pos = 23;
    for _ in 0..arrays {
        let kind = private.get(pos)? & 0x3f;
        let count = u16::from_be_bytes([*private.get(pos + 1)?, *private.get(pos + 2)?]) as usize;
        pos += 3;
        for _ in 0..count {
            let len = u16::from_be_bytes([*private.get(pos)?, *private.get(pos + 1)?]) as usize;
            let nal = private.get(pos + 2..pos + 2 + len)?;
            if kind == 33 {
                return Some(nal);
            }
            pos += 2 + len;
        }
    }
    None
}

pub fn reorder_bound(codec_id: &str, codec_private: &[u8]) -> usize {
    let parsed = match codec_id {
        "V_VP9" | "V_AV1" => Some(0),
        "V_MPEG4/ISO/AVC" => avcc_first_sps(codec_private).and_then(h264_sps_reorder),
        "V_MPEGH/ISO/HEVC" => hvcc_first_sps(codec_private).and_then(hevc_sps_reorder),
        _ => None,
    };
    parsed.unwrap_or(MAX_REORDER_FRAMES)
}

pub fn nal_length_size(codec_id: &str, codec_private: &[u8]) -> usize {
    let byte = match codec_id {
        "V_MPEG4/ISO/AVC" => codec_private.get(4),
        "V_MPEGH/ISO/HEVC" => codec_private.get(21),
        _ => None,
    };
    byte.map_or(4, |b| (b & 3) as usize + 1)
}

pub fn packet_reorder_bound(codec_id: &str, nal_length: usize, packet: &[u8]) -> Option<usize> {
    let mut best: Option<usize> = None;
    let mut pos = 0;
    while pos + nal_length <= packet.len() {
        let mut len = 0usize;
        for &b in &packet[pos..pos + nal_length] {
            len = (len << 8) | b as usize;
        }
        pos += nal_length;
        let nal = packet.get(pos..pos + len)?;
        pos += len;
        let found = match codec_id {
            "V_MPEG4/ISO/AVC" if nal.first().is_some_and(|b| b & 0x1f == 7) => {
                h264_sps_reorder(nal)
            }
            "V_MPEGH/ISO/HEVC" if nal.first().is_some_and(|b| (b >> 1) & 0x3f == 33) => {
                hevc_sps_reorder(nal)
            }
            _ => None,
        };
        if let Some(v) = found {
            best = Some(best.map_or(v, |b| b.max(v)));
        }
    }
    best
}

pub struct ReorderTracker {
    codec_id: String,
    nal_length: usize,
    depth: usize,
}

impl ReorderTracker {
    pub fn new(codec_id: &str, codec_private: &[u8]) -> Self {
        Self {
            codec_id: codec_id.to_string(),
            nal_length: nal_length_size(codec_id, codec_private),
            depth: reorder_bound(codec_id, codec_private),
        }
    }

    pub fn depth(&self) -> usize {
        self.depth
    }

    pub fn observe(&mut self, packet: &[u8]) -> usize {
        if let Some(found) = packet_reorder_bound(&self.codec_id, self.nal_length, packet) {
            self.depth = self.depth.max(found);
        }
        self.depth
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Vp9Config {
    pub profile: u8,
    pub bit_depth: u8,
    pub chroma_subsampling: u8,
}

pub fn vp9_config_from_keyframe(data: &[u8]) -> Option<Vp9Config> {
    let mut b = Bits::new(data);
    if b.u(2)? != 2 {
        return None;
    }
    let low = b.bit()?;
    let high = b.bit()?;
    let profile = (high << 1) | low;
    if profile == 3 {
        b.skip(1)?;
    }
    if b.bit()? == 1 {
        return None;
    }
    let frame_type = b.bit()?;
    b.skip(2)?;
    if frame_type != 0 {
        return None;
    }
    if b.u(24)? != 0x49_8342 {
        return None;
    }
    let bit_depth = if profile >= 2 {
        if b.bit()? == 1 {
            12
        } else {
            10
        }
    } else {
        8
    };
    let color_space = b.u(3)?;
    let (sub_x, sub_y) = if color_space != 7 {
        b.skip(1)?;
        if profile == 1 || profile == 3 {
            let x = b.bit()?;
            let y = b.bit()?;
            (x, y)
        } else {
            (1, 1)
        }
    } else if profile == 1 || profile == 3 {
        (0, 0)
    } else {
        return None;
    };
    let chroma_subsampling = match (sub_x, sub_y) {
        (1, 1) => 1,
        (1, 0) => 2,
        (0, 0) => 3,
        _ => return None,
    };
    Some(Vp9Config {
        profile: profile as u8,
        bit_depth,
        chroma_subsampling,
    })
}

pub const MAX_CONSECUTIVE_PACKET_FAILURES: usize = 30;

#[derive(Debug, Default)]
pub struct PacketFailures {
    consecutive: usize,
}

impl PacketFailures {
    pub fn succeeded(&mut self) {
        self.consecutive = 0;
    }

    pub fn failed(&mut self) -> bool {
        self.consecutive += 1;
        self.consecutive >= MAX_CONSECUTIVE_PACKET_FAILURES
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sps_nal(width_mbs_minus1: u64, height_units_minus1: u64) -> Vec<u8> {
        let mut bits: Vec<bool> = Vec::new();
        let push = |bits: &mut Vec<bool>, value: u64, n: usize| {
            for i in (0..n).rev() {
                bits.push((value >> i) & 1 == 1);
            }
        };
        let exp_golomb = |bits: &mut Vec<bool>, v: u64| {
            let coded = v + 1;
            let len = 64 - coded.leading_zeros() as usize;
            for _ in 0..len - 1 {
                bits.push(false);
            }
            for i in (0..len).rev() {
                bits.push((coded >> i) & 1 == 1);
            }
        };
        push(&mut bits, 66, 8);
        push(&mut bits, 0, 8);
        push(&mut bits, 40, 8);
        exp_golomb(&mut bits, 0);
        exp_golomb(&mut bits, 0);
        exp_golomb(&mut bits, 0);
        exp_golomb(&mut bits, 1);
        exp_golomb(&mut bits, 0);
        bits.push(false);
        exp_golomb(&mut bits, width_mbs_minus1);
        exp_golomb(&mut bits, height_units_minus1);
        bits.push(true);
        bits.push(true);
        bits.push(false);
        bits.push(false);
        bits.push(false);
        bits.push(true);
        let mut nal = vec![0x67u8];
        for chunk in bits.chunks(8) {
            let mut byte = 0u8;
            for (i, bit) in chunk.iter().enumerate() {
                if *bit {
                    byte |= 0x80 >> i;
                }
            }
            nal.push(byte);
        }
        nal
    }

    #[test]
    fn a_well_formed_small_sps_parses() {
        assert!(h264_sps_reorder(&sps_nal(119, 67)).is_some());
    }

    #[test]
    fn an_sps_with_absurd_dimensions_falls_back_instead_of_overflowing() {
        let nal = sps_nal(4_294_967_000, 4_294_967_000);
        let outcome = std::panic::catch_unwind(|| h264_sps_reorder(&nal));
        assert!(outcome.is_ok(), "parsing an oversized SPS must not panic");
    }

    #[test]
    fn exp_golomb_values() {
        let mut b = Bits::new(&[0b1010_0110, 0b0100_0000]);
        assert_eq!(b.ue(), Some(0));
        assert_eq!(b.ue(), Some(1));
        assert_eq!(b.ue(), Some(2));
        assert_eq!(b.se(), Some(2));
    }

    #[test]
    fn unparseable_private_data_falls_back_to_the_codec_maximum() {
        assert_eq!(reorder_bound("V_MPEG4/ISO/AVC", &[1, 2, 3]), 16);
        assert_eq!(reorder_bound("V_MPEGH/ISO/HEVC", &[]), 16);
        assert_eq!(reorder_bound("V_VP9", &[]), 0);
        assert_eq!(reorder_bound("V_AV1", &[]), 0);
    }

    #[test]
    fn failure_run_trips_after_the_limit_and_resets_on_success() {
        let mut run = PacketFailures::default();
        for _ in 0..MAX_CONSECUTIVE_PACKET_FAILURES - 1 {
            assert!(!run.failed());
        }
        run.succeeded();
        for _ in 0..MAX_CONSECUTIVE_PACKET_FAILURES - 1 {
            assert!(!run.failed());
        }
        assert!(run.failed());
    }

    #[test]
    fn vp9_header_without_a_keyframe_is_rejected() {
        assert_eq!(vp9_config_from_keyframe(&[0x86, 0x00]), None);
        assert_eq!(vp9_config_from_keyframe(&[]), None);
    }
}
