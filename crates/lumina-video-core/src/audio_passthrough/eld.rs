use super::AudioOutputCaps;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Eld {
    pub monitor_name: String,
    pub connected: bool,
    pub sads: Vec<u8>,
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
        })
    }

    pub fn parse_proc_text(text: &str) -> Self {
        let mut monitor_name = String::new();
        let mut present = false;
        let mut valid = false;
        let mut sads: Vec<[u8; 3]> = Vec::new();
        for line in text.lines() {
            let mut parts = line.splitn(2, char::is_whitespace);
            let key = parts.next().unwrap_or_default();
            let value = parts.next().unwrap_or_default().trim();
            match key {
                "monitor_present" => present = value == "1",
                "eld_valid" => valid = value == "1",
                "monitor_name" => monitor_name = value.to_string(),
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
        }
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
