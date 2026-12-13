use super::AudioOutputCaps;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EldFormat {
    Lpcm,
    Ac3,
    Mpeg1,
    Mp3,
    Mpeg2,
    Aac,
    Dts,
    Atrac,
    Dsd,
    Eac3,
    DtsHd,
    TrueHd,
    Dst,
    WmaPro,
    Other(u8),
}

impl EldFormat {
    pub fn from_code(code: u8) -> EldFormat {
        match code {
            1 => EldFormat::Lpcm,
            2 => EldFormat::Ac3,
            3 => EldFormat::Mpeg1,
            4 => EldFormat::Mp3,
            5 => EldFormat::Mpeg2,
            6 => EldFormat::Aac,
            7 => EldFormat::Dts,
            8 => EldFormat::Atrac,
            9 => EldFormat::Dsd,
            10 => EldFormat::Eac3,
            11 => EldFormat::DtsHd,
            12 => EldFormat::TrueHd,
            13 => EldFormat::Dst,
            14 => EldFormat::WmaPro,
            c => EldFormat::Other(c),
        }
    }

    pub fn code(self) -> u8 {
        match self {
            EldFormat::Lpcm => 1,
            EldFormat::Ac3 => 2,
            EldFormat::Mpeg1 => 3,
            EldFormat::Mp3 => 4,
            EldFormat::Mpeg2 => 5,
            EldFormat::Aac => 6,
            EldFormat::Dts => 7,
            EldFormat::Atrac => 8,
            EldFormat::Dsd => 9,
            EldFormat::Eac3 => 10,
            EldFormat::DtsHd => 11,
            EldFormat::TrueHd => 12,
            EldFormat::Dst => 13,
            EldFormat::WmaPro => 14,
            EldFormat::Other(c) => c,
        }
    }

    pub fn label(self) -> String {
        match self {
            EldFormat::Lpcm => "PCM".into(),
            EldFormat::Ac3 => "Dolby Digital".into(),
            EldFormat::Mpeg1 => "MPEG-1".into(),
            EldFormat::Mp3 => "MP3".into(),
            EldFormat::Mpeg2 => "MPEG-2".into(),
            EldFormat::Aac => "AAC".into(),
            EldFormat::Dts => "DTS".into(),
            EldFormat::Atrac => "ATRAC".into(),
            EldFormat::Dsd => "DSD".into(),
            EldFormat::Eac3 => "Dolby Digital Plus".into(),
            EldFormat::DtsHd => "DTS-HD".into(),
            EldFormat::TrueHd => "Dolby TrueHD".into(),
            EldFormat::Dst => "DST".into(),
            EldFormat::WmaPro => "WMA Pro".into(),
            EldFormat::Other(c) => format!("format {c}"),
        }
    }

    pub fn short_label(self) -> String {
        match self {
            EldFormat::Ac3 => "DD".into(),
            EldFormat::Eac3 => "DD+".into(),
            EldFormat::TrueHd => "TrueHD".into(),
            f => f.label(),
        }
    }

    pub fn is_bitstream(self) -> bool {
        matches!(
            self,
            EldFormat::Ac3
                | EldFormat::Eac3
                | EldFormat::Dts
                | EldFormat::DtsHd
                | EldFormat::TrueHd
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EldSad {
    pub format: EldFormat,
    pub max_channels: u8,
    pub rates_hz: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EldLayout {
    Stereo,
    Surround51,
    Surround71,
}

impl EldLayout {
    pub fn channels(self) -> u32 {
        match self {
            EldLayout::Stereo => 2,
            EldLayout::Surround51 => 6,
            EldLayout::Surround71 => 8,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            EldLayout::Stereo => "2.0",
            EldLayout::Surround51 => "5.1",
            EldLayout::Surround71 => "7.1",
        }
    }

    pub fn from_channels(n: u32) -> EldLayout {
        if n >= 8 {
            EldLayout::Surround71
        } else if n >= 6 {
            EldLayout::Surround51
        } else {
            EldLayout::Stereo
        }
    }
}

const SPEAKER_CHANNELS: [(u8, u32); 7] = [
    (0x01, 2),
    (0x02, 1),
    (0x04, 1),
    (0x08, 2),
    (0x10, 1),
    (0x20, 2),
    (0x40, 2),
];

const SAD_RATES_HZ: [u32; 7] = [32000, 44100, 48000, 88200, 96000, 176400, 192000];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Eld {
    pub monitor_name: String,
    pub connected: bool,
    pub sads: Vec<u8>,
    pub speakers: u8,
    pub audio_sync_delay_ms: u32,
}

const ELD_HEADER: usize = 4;
const ELD_BASELINE_FIXED: usize = 16;

impl Eld {
    pub fn parse_binary(eld: &[u8]) -> Option<Self> {
        let version = eld.first()? >> 3;
        if version != 2 {
            return None;
        }
        let baseline_len = usize::from(*eld.get(2)?) * 4;
        let baseline = eld.get(ELD_HEADER..ELD_HEADER + baseline_len)?;
        let mnl = usize::from(baseline.first()? & 0x1f);
        let sad_count = usize::from(baseline.get(1)? >> 4);
        let name_start = ELD_BASELINE_FIXED;
        let name = baseline.get(name_start..name_start + mnl)?;
        let sad_start = name_start + mnl;
        let sads = baseline.get(sad_start..sad_start + sad_count * 3)?;
        Some(Self {
            monitor_name: String::from_utf8_lossy(name)
                .trim_end_matches('\0')
                .to_string(),
            connected: true,
            sads: sads.to_vec(),
            speakers: baseline.get(3).copied().unwrap_or(0) & 0x7f,
            audio_sync_delay_ms: u32::from(baseline.get(2).copied().unwrap_or(0)) * 2,
        })
    }

    pub fn parse_proc_text(text: &str) -> Self {
        let mut monitor_name = String::new();
        let mut present = false;
        let mut valid = false;
        let mut speakers = 0u8;
        let mut delay = 0u32;
        let mut sads: Vec<[u8; 3]> = Vec::new();
        for line in text.lines() {
            let mut parts = line.splitn(2, char::is_whitespace);
            let key = parts.next().unwrap_or_default();
            let value = parts.next().unwrap_or_default().trim();
            match key {
                "monitor_present" => present = value == "1",
                "eld_valid" => valid = value == "1",
                "monitor_name" => monitor_name = value.to_string(),
                "speakers" => speakers = bracket_hex(value).unwrap_or(0) as u8,
                "audio_sync_delay" => delay = value.parse().unwrap_or(0),
                _ => {
                    if let Some(rest) = key.strip_prefix("sad") {
                        parse_sad_line(rest, value, &mut sads);
                    }
                }
            }
        }
        Self {
            monitor_name,
            connected: present && valid,
            sads: sads.concat(),
            speakers,
            audio_sync_delay_ms: delay,
        }
    }

    pub fn parse_proc(text: &str) -> Option<Self> {
        (Self::proc_flag(text, "eld_valid") == Some(true)).then(|| Self::parse_proc_text(text))
    }

    pub fn proc_monitor_present(text: &str) -> Option<bool> {
        Self::proc_flag(text, "monitor_present")
    }

    fn proc_flag(text: &str, key: &str) -> Option<bool> {
        text.lines().find_map(|l| {
            let mut it = l.split_whitespace();
            (it.next() == Some(key)).then(|| it.next() == Some("1"))
        })
    }

    pub fn from_descriptors(
        monitor_name: &str,
        connected: bool,
        speakers: u8,
        audio_sync_delay_ms: u32,
        descriptors: &[EldSad],
    ) -> Self {
        let mut sads = Vec::new();
        for d in descriptors {
            let rates = SAD_RATES_HZ
                .iter()
                .enumerate()
                .filter(|(_, r)| d.rates_hz.contains(r))
                .fold(0u8, |acc, (i, _)| acc | (1 << i));
            sads.push((d.format.code() << 3) | (d.max_channels.saturating_sub(1) & 0x07));
            sads.push(rates);
            sads.push(0);
        }
        Self {
            monitor_name: monitor_name.to_string(),
            connected,
            sads,
            speakers: speakers & 0x7f,
            audio_sync_delay_ms,
        }
    }

    pub fn descriptors(&self) -> Vec<EldSad> {
        self.sads
            .as_chunks::<3>()
            .0
            .iter()
            .map(|[head, rates, _]| EldSad {
                format: EldFormat::from_code((head >> 3) & 0x0f),
                max_channels: (head & 0x07) + 1,
                rates_hz: SAD_RATES_HZ
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| rates & (1 << i) != 0)
                    .map(|(_, r)| *r)
                    .collect(),
            })
            .collect()
    }

    pub fn speaker_channels(&self) -> u32 {
        SPEAKER_CHANNELS
            .iter()
            .filter(|(bit, _)| self.speakers & bit != 0)
            .map(|(_, n)| n)
            .sum()
    }

    pub fn max_pcm_channels(&self) -> Option<u32> {
        self.descriptors()
            .iter()
            .filter(|s| s.format == EldFormat::Lpcm)
            .map(|s| u32::from(s.max_channels))
            .max()
    }

    pub fn layout(&self) -> EldLayout {
        let mut n = self.speaker_channels();
        if let Some(pcm) = self.max_pcm_channels() {
            n = n.min(pcm);
        }
        EldLayout::from_channels(n)
    }

    pub fn accepts(&self, format: EldFormat) -> bool {
        self.descriptors().iter().any(|s| s.format == format)
    }

    pub fn bitstreams(&self) -> Vec<EldFormat> {
        let mut out = Vec::new();
        for s in self.descriptors() {
            if s.format.is_bitstream() && !out.contains(&s.format) {
                out.push(s.format);
            }
        }
        out
    }

    pub fn accepts_compact(&self) -> String {
        self.accepts_labelled(|s| match s.format {
            EldFormat::DtsHd => "DTS-HD".to_string(),
            f => f.short_label(),
        })
    }

    pub fn accepts_summary(&self) -> String {
        self.accepts_labelled(|s| s.format.short_label())
    }

    fn accepts_labelled(&self, label: impl Fn(&EldSad) -> String) -> String {
        let descriptors = self.descriptors();
        if descriptors.is_empty() {
            return "nothing reported".into();
        }
        let mut parts: Vec<String> = Vec::new();
        for s in &descriptors {
            let text = if s.format == EldFormat::Lpcm {
                format!("PCM {}", EldLayout::from_channels(u32::from(s.max_channels)).label())
            } else {
                label(s)
            };
            if !parts.contains(&text) {
                parts.push(text);
            }
        }
        parts.join(", ")
    }

    pub fn caps(&self) -> Option<AudioOutputCaps> {
        self.connected
            .then(|| AudioOutputCaps::from_short_audio_descriptors(&self.sads))
    }
}

fn bracket_hex(value: &str) -> Option<u32> {
    let start = value.find("[0x")? + 3;
    let end = start + value.get(start..)?.find(']')?;
    u32::from_str_radix(value.get(start..end)?, 16).ok()
}

fn parse_sad_line(rest: &str, value: &str, sads: &mut Vec<[u8; 3]>) {
    let Some((index, field)) = rest.split_once('_') else {
        return;
    };
    let Ok(index) = index.parse::<usize>() else {
        return;
    };
    if index >= 16 {
        return;
    }
    if sads.len() <= index {
        sads.resize(index + 1, [0; 3]);
    }
    let Some(sad) = sads.get_mut(index) else {
        return;
    };
    match field {
        "coding_type" => {
            if let Some(code) = bracket_hex(value) {
                sad[0] = (sad[0] & 0x07) | (((code & 0x0f) as u8) << 3);
            }
        }
        "channels" => {
            if let Ok(n) = value.parse::<u8>() {
                sad[0] = (sad[0] & 0x78) | (n.saturating_sub(1) & 0x07);
            }
        }
        "rates" => {
            if let Some(bits) = bracket_hex(value) {
                sad[1] = proc_rates_to_sad(bits);
            }
        }
        _ => {}
    }
}

fn proc_rates_to_sad(bits: u32) -> u8 {
    const PROC_BITS: [u32; 7] = [5, 6, 7, 9, 10, 11, 12];
    PROC_BITS
        .iter()
        .enumerate()
        .filter(|(_, b)| bits & (1 << **b) != 0)
        .fold(0u8, |acc, (i, _)| acc | (1 << i))
}
