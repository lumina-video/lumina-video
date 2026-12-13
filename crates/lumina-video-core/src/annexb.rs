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
    pub format: VideoFormat,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VideoFormat {
    pub profile_idc: Option<u8>,
    pub level_idc: Option<u8>,
    pub chroma_format_idc: Option<u8>,
    pub bit_depth: Option<u8>,
}

impl VideoFormat {
    pub fn from_parameters(kind: NalCodec, profile: i32, level: i32) -> VideoFormat {
        let profile_idc = match kind {
            NalCodec::Avc if profile >= 0 => u8::try_from(profile & 0xff).ok(),
            NalCodec::Avc => None,
            NalCodec::Hevc => u8::try_from(profile).ok(),
        }
        .filter(|p| *p > 0);
        VideoFormat {
            profile_idc,
            level_idc: u8::try_from(level).ok().filter(|l| *l > 0),
            chroma_format_idc: None,
            bit_depth: None,
        }
    }

    pub fn or(self, other: VideoFormat) -> VideoFormat {
        VideoFormat {
            profile_idc: self.profile_idc.or(other.profile_idc),
            level_idc: self.level_idc.or(other.level_idc),
            chroma_format_idc: self.chroma_format_idc.or(other.chroma_format_idc),
            bit_depth: self.bit_depth.or(other.bit_depth),
        }
    }

    pub fn with_profile_defaults(self, kind: NalCodec) -> VideoFormat {
        let implied = match (kind, self.profile_idc) {
            (NalCodec::Avc, Some(66 | 77 | 88 | 100)) => Some((1, 8)),
            (NalCodec::Hevc, Some(1)) => Some((1, 8)),
            (NalCodec::Hevc, Some(2)) => Some((1, 10)),
            _ => None,
        };
        VideoFormat {
            chroma_format_idc: self.chroma_format_idc.or(implied.map(|i| i.0)),
            bit_depth: self.bit_depth.or(implied.map(|i| i.1)),
            ..self
        }
    }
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
    let tail = high_profile.then(|| private.get(pos..pos + 2)).flatten();
    let bit_depth = match tail {
        Some(t) => (t[1] & 7) + 8,
        None => 8,
    };
    Some(Headers {
        sets,
        nal_length,
        bit_depth,
        format: VideoFormat {
            profile_idc: private.get(1).copied(),
            level_idc: private.get(3).copied(),
            chroma_format_idc: tail.map(|t| t[0] & 3),
            bit_depth: tail.map(|_| bit_depth),
        },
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
        format: VideoFormat {
            profile_idc: Some(private.get(1)? & 0x1f),
            level_idc: Some(*private.get(12)?),
            chroma_format_idc: Some(private.get(16)? & 3),
            bit_depth: Some(bit_depth),
        },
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

pub fn format_of(kind: NalCodec, extradata: &[u8], profile: i32, level: i32) -> VideoFormat {
    headers_of(kind, extradata)
        .map(|h| h.format)
        .unwrap_or_default()
        .or(VideoFormat::from_parameters(kind, profile, level))
        .with_profile_defaults(kind)
}

pub fn to_annex_b(data: &[u8], nal_length: usize, kind: NalCodec) -> Option<(Vec<u8>, bool)> {
    if !(1..=4).contains(&nal_length) {
        return None;
    }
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
        vec![
            1, 100, 0, 31, 0xff, 0xe1, 0, 3, 0x67, 1, 2, 1, 0, 2, 0x68, 9, 0xfd, 0xfc,
        ]
    }

    #[test]
    fn avcc_headers_give_sets_nal_length_and_depth() {
        let h = headers_of(NalCodec::Avc, &avcc()).unwrap();
        assert_eq!(h.nal_length, 4);
        assert_eq!(h.sets, vec![vec![0x67, 1, 2], vec![0x68, 9]]);
        assert_eq!(h.bit_depth, 12);
        assert_eq!(
            h.format,
            VideoFormat {
                profile_idc: Some(100),
                level_idc: Some(31),
                chroma_format_idc: Some(1),
                bit_depth: Some(12),
            }
        );
    }

    #[test]
    fn annex_b_extradata_falls_back_to_the_codec_parameters_and_the_profile() {
        let ts_baseline = format_of(NalCodec::Avc, &[0, 0, 1, 0x67], 578, 10);
        assert_eq!(
            ts_baseline,
            VideoFormat {
                profile_idc: Some(66),
                level_idc: Some(10),
                chroma_format_idc: Some(1),
                bit_depth: Some(8),
            }
        );
        let ts_main = format_of(NalCodec::Hevc, &[0, 0, 1, 0x40], 1, 30);
        assert_eq!(ts_main.chroma_format_idc, Some(1));
        assert_eq!(ts_main.bit_depth, Some(8));
        let unknown = format_of(NalCodec::Hevc, &[], -99, -99);
        assert_eq!(unknown, VideoFormat::default());
        let unknown_avc = VideoFormat::from_parameters(NalCodec::Avc, -99, -99);
        assert_eq!(unknown_avc.profile_idc, None);
    }

    #[test]
    fn hvcc_headers_carry_profile_level_chroma_and_depth() {
        let mut hvcc = vec![0u8; 23];
        hvcc[0] = 1;
        hvcc[1] = 2;
        hvcc[12] = 153;
        hvcc[16] = 0xfc | 2;
        hvcc[17] = 0xf8 | 2;
        hvcc[21] = 3;
        let h = headers_of(NalCodec::Hevc, &hvcc).unwrap();
        assert_eq!(
            h.format,
            VideoFormat {
                profile_idc: Some(2),
                level_idc: Some(153),
                chroma_format_idc: Some(2),
                bit_depth: Some(10),
            }
        );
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
    fn a_nal_length_outside_one_to_four_is_refused() {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let results: Vec<bool> = [0usize, 5, 8]
                .into_iter()
                .map(|n| to_annex_b(&[0, 0, 0, 1, 0x65, 0, 0, 0, 0], n, NalCodec::Avc).is_none())
                .collect();
            tx.send(results).ok();
        });
        let refused = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("to_annex_b did not return");
        assert_eq!(refused, vec![true, true, true]);
        assert!(to_annex_b(&[0, 0, 0, 1, 0x65], 4, NalCodec::Avc).is_some());
    }

    #[test]
    fn only_h264_and_hevc_are_nal_codecs() {
        assert_eq!(NalCodec::of("h264"), Some(NalCodec::Avc));
        assert_eq!(NalCodec::of("hevc"), Some(NalCodec::Hevc));
        assert_eq!(NalCodec::of("av1"), None);
    }
}
