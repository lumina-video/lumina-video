#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NalCodec {
    Avc,
    Hevc,
}

impl NalCodec {
    pub fn of(codec: &str) -> Option<NalCodec> {
        match codec {
            "h264" => Some(NalCodec::Avc),
            "hevc" | "h265" => Some(NalCodec::Hevc),
            _ => None,
        }
    }

    pub fn is_key(self, nal_header: u8) -> bool {
        match self {
            NalCodec::Avc => nal_header & 0x1f == 5,
            NalCodec::Hevc => (16..=23).contains(&((nal_header >> 1) & 0x3f)),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Headers {
    pub sets: Vec<Vec<u8>>,
    pub nal_length: usize,
    pub bit_depth: u8,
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

pub fn headers_of(kind: NalCodec, extradata: &[u8]) -> Option<Headers> {
    if extradata.first() != Some(&1) {
        return None;
    }
    match kind {
        NalCodec::Avc => avcc_headers(extradata),
        NalCodec::Hevc => hvcc_headers(extradata),
    }
}

pub fn to_annex_b(data: &[u8], nal_length: usize, kind: NalCodec) -> Option<(Vec<u8>, bool)> {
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

pub fn annex_b_sets(sets: &[Vec<u8>]) -> Vec<u8> {
    sets.iter()
        .flat_map(|set| [&[0u8, 0, 0, 1][..], set.as_slice()].concat())
        .collect()
}

#[derive(Debug, Clone)]
pub struct AnnexB {
    kind: NalCodec,
    nal_length: Option<usize>,
    parameter_sets: Vec<u8>,
}

impl AnnexB {
    pub fn new(kind: NalCodec, headers: Option<&Headers>) -> AnnexB {
        AnnexB {
            kind,
            nal_length: headers.map(|h| h.nal_length),
            parameter_sets: headers.map_or_else(Vec::new, |h| annex_b_sets(&h.sets)),
        }
    }

    pub fn access_unit(&self, data: &[u8], keyframe: bool) -> Result<(Vec<u8>, bool), String> {
        let Some(nal_length) = self.nal_length else {
            return Ok((data.to_vec(), keyframe));
        };
        let (mut out, scanned) = to_annex_b(data, nal_length, self.kind)
            .ok_or_else(|| "malformed length prefixed sample".to_string())?;
        let key = scanned || keyframe;
        if key {
            out.splice(0..0, self.parameter_sets.iter().copied());
        }
        Ok((out, key))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn avcc() -> Vec<u8> {
        vec![1, 100, 0, 31, 0xff, 0xe1, 0, 3, 0x67, 1, 2, 1, 0, 2, 0x68, 9, 0xfd, 0xfc]
    }

    #[test]
    fn avcc_headers_give_sets_nal_length_and_depth() {
        let h = headers_of(NalCodec::Avc, &avcc()).unwrap();
        assert_eq!(h.nal_length, 4);
        assert_eq!(h.sets, vec![vec![0x67, 1, 2], vec![0x68, 9]]);
        assert_eq!(h.bit_depth, 12);
    }

    #[test]
    fn annex_b_streams_carry_no_headers() {
        assert!(headers_of(NalCodec::Avc, &[0, 0, 0, 1, 0x67]).is_none());
        let unit = AnnexB::new(NalCodec::Avc, None);
        let (out, key) = unit.access_unit(&[0, 0, 0, 1, 0x65], true).unwrap();
        assert_eq!(out, vec![0, 0, 0, 1, 0x65]);
        assert!(key);
    }

    #[test]
    fn a_key_sample_gets_the_parameter_sets_in_front_and_a_delta_does_not() {
        let h = headers_of(NalCodec::Avc, &avcc()).unwrap();
        let unit = AnnexB::new(NalCodec::Avc, Some(&h));
        let (key, is_key) = unit.access_unit(&[0, 0, 0, 2, 0x65, 0xaa], false).unwrap();
        assert!(is_key);
        assert_eq!(
            key,
            vec![0, 0, 0, 1, 0x67, 1, 2, 0, 0, 0, 1, 0x68, 9, 0, 0, 0, 1, 0x65, 0xaa]
        );
        let (delta, is_key) = unit.access_unit(&[0, 0, 0, 2, 0x41, 0xbb], false).unwrap();
        assert!(!is_key);
        assert_eq!(delta, vec![0, 0, 0, 1, 0x41, 0xbb]);
    }

    #[test]
    fn hevc_irap_nals_are_keys() {
        assert!(NalCodec::Hevc.is_key(19 << 1));
        assert!(NalCodec::Hevc.is_key(21 << 1));
        assert!(!NalCodec::Hevc.is_key(1 << 1));
    }

    #[test]
    fn a_sample_whose_length_runs_past_the_end_is_refused() {
        let h = headers_of(NalCodec::Avc, &avcc()).unwrap();
        let unit = AnnexB::new(NalCodec::Avc, Some(&h));
        assert!(unit.access_unit(&[0, 0, 0, 9, 0x65], false).is_err());
        assert!(unit.access_unit(&[0, 0], false).is_err());
    }

    #[test]
    fn only_h264_and_hevc_are_nal_codecs() {
        assert_eq!(NalCodec::of("h264"), Some(NalCodec::Avc));
        assert_eq!(NalCodec::of("hevc"), Some(NalCodec::Hevc));
        assert_eq!(NalCodec::of("av1"), None);
    }
}
