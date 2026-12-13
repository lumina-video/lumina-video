#[cfg(not(target_arch = "wasm32"))]
mod bitstream;
mod eld;
pub mod framing;
mod iec61937;
#[cfg(all(
    feature = "ffmpeg",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]
mod thread;

#[cfg(all(
    feature = "ffmpeg",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]
pub use thread::{PassthroughExit, PassthroughOutput, PassthroughThread};

#[cfg(not(target_arch = "wasm32"))]
pub use bitstream::{
    source_of, BitstreamReader, CompressedFrame, PassthroughError, PassthroughPlayer,
    PassthroughSink, Pump, SinkError, CODEC_CHANGE_PAUSE, SEEK_PAUSE,
};
pub use eld::{Eld, EldFormat, EldLayout, EldSad};
pub use framing::FramingError;
pub use iec61937::{Iec61937Packer, PackError};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BitstreamCodec {
    Ac3,
    Eac3,
    Dts,
    DtsHd,
    TrueHd,
}

impl BitstreamCodec {
    pub fn from_codec_name(name: &str, profile: Option<&str>) -> Option<Self> {
        match name {
            "ac3" => Some(Self::Ac3),
            "eac3" => Some(Self::Eac3),
            "truehd" => Some(Self::TrueHd),
            "dts" | "dca" => {
                let hd = profile.is_some_and(|p| p.contains("HD") || p.contains("DTS:X"));
                Some(if hd { Self::DtsHd } else { Self::Dts })
            }
            _ => None,
        }
    }

    pub fn needs_hbr(self) -> bool {
        matches!(self, Self::DtsHd | Self::TrueHd)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ChannelLayout {
    Mono,
    Stereo,
    Surround51,
    Surround71,
}

impl ChannelLayout {
    pub fn channels(self) -> u16 {
        match self {
            Self::Mono => 1,
            Self::Stereo => 2,
            Self::Surround51 => 6,
            Self::Surround71 => 8,
        }
    }

    pub fn largest_within(channels: u16) -> Self {
        match channels {
            0 | 1 => Self::Mono,
            2..=5 => Self::Stereo,
            6 | 7 => Self::Surround51,
            _ => Self::Surround71,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioOutputCaps {
    pub pcm_layouts: Vec<ChannelLayout>,
    pub pcm_rates: Vec<u32>,
    pub passthrough: Vec<BitstreamCodec>,
    pub max_carrier_rate: u32,
    pub hbr: bool,
}

impl Default for AudioOutputCaps {
    fn default() -> Self {
        Self {
            pcm_layouts: vec![ChannelLayout::Stereo],
            pcm_rates: Vec::new(),
            passthrough: Vec::new(),
            max_carrier_rate: 0,
            hbr: false,
        }
    }
}

const SAD_LPCM: u8 = 1;
const SAD_AC3: u8 = 2;
const SAD_DTS: u8 = 7;
const SAD_EAC3: u8 = 10;
const SAD_DTS_HD: u8 = 11;
const SAD_MAT: u8 = 12;

const SAD_RATES: [u32; 7] = [32_000, 44_100, 48_000, 88_200, 96_000, 176_400, 192_000];

impl AudioOutputCaps {
    pub fn from_short_audio_descriptors(sads: &[u8]) -> Self {
        let mut caps = Self {
            pcm_layouts: Vec::new(),
            ..Self::default()
        };
        for [head, rates, _] in sads.as_chunks::<3>().0.iter().copied() {
            let coding = (head >> 3) & 0x0f;
            let channels = u16::from(head & 0x07) + 1;
            let rate_list: Vec<u32> = SAD_RATES
                .iter()
                .enumerate()
                .filter(|(bit, _)| rates & (1 << bit) != 0)
                .map(|(_, r)| *r)
                .collect();
            match coding {
                SAD_LPCM => {
                    let top = ChannelLayout::largest_within(channels);
                    for layout in [
                        ChannelLayout::Stereo,
                        ChannelLayout::Surround51,
                        ChannelLayout::Surround71,
                    ] {
                        if layout <= top && !caps.pcm_layouts.contains(&layout) {
                            caps.pcm_layouts.push(layout);
                        }
                    }
                    for rate in &rate_list {
                        if !caps.pcm_rates.contains(rate) {
                            caps.pcm_rates.push(*rate);
                        }
                        caps.max_carrier_rate = caps.max_carrier_rate.max(*rate);
                    }
                    if channels >= 8 && rate_list.contains(&192_000) {
                        caps.hbr = true;
                    }
                }
                SAD_AC3 => caps.add_passthrough(BitstreamCodec::Ac3),
                SAD_DTS => caps.add_passthrough(BitstreamCodec::Dts),
                SAD_EAC3 => caps.add_passthrough(BitstreamCodec::Eac3),
                SAD_DTS_HD => caps.add_passthrough(BitstreamCodec::DtsHd),
                SAD_MAT => caps.add_passthrough(BitstreamCodec::TrueHd),
                _ => {}
            }
        }
        caps.pcm_layouts.sort();
        caps.pcm_rates.sort_unstable();
        if caps.pcm_layouts.is_empty() {
            caps.pcm_layouts.push(ChannelLayout::Stereo);
        }
        caps
    }

    fn add_passthrough(&mut self, codec: BitstreamCodec) {
        if !self.passthrough.contains(&codec) {
            self.passthrough.push(codec);
        }
    }

    fn accepts(&self, codec: BitstreamCodec) -> bool {
        self.passthrough.contains(&codec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioSource {
    pub codec: Option<BitstreamCodec>,
    pub channels: u16,
    pub sample_rate: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Carrier {
    pub sample_rate: u32,
    pub channels: u16,
}

impl Carrier {
    pub fn for_codec(codec: BitstreamCodec, source_rate: u32) -> Option<Self> {
        let family_192 = match source_rate {
            32_000 => None,
            44_100 | 88_200 | 176_400 => Some(176_400),
            48_000 | 96_000 | 192_000 => Some(192_000),
            _ => None,
        };
        match codec {
            BitstreamCodec::Ac3 => Some(Self {
                sample_rate: source_rate,
                channels: 2,
            }),
            BitstreamCodec::Dts => Some(Self {
                sample_rate: dts_core_rate(source_rate),
                channels: 2,
            }),
            BitstreamCodec::Eac3 => match source_rate {
                44_100 | 48_000 => Some(Self {
                    sample_rate: source_rate * 4,
                    channels: 2,
                }),
                _ => None,
            },
            BitstreamCodec::DtsHd | BitstreamCodec::TrueHd => family_192.map(|rate| Self {
                sample_rate: rate,
                channels: 8,
            }),
        }
    }

    pub fn bytes_per_second(self) -> u64 {
        u64::from(self.sample_rate) * u64::from(self.channels) * 2
    }
}

pub fn dts_core_rate(stream_rate: u32) -> u32 {
    let mut rate = stream_rate;
    while rate > 48_000 && rate.is_multiple_of(2) {
        rate /= 2;
    }
    rate
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioPlan {
    Pcm {
        layout: ChannelLayout,
        sample_rate: u32,
    },
    Passthrough {
        codec: BitstreamCodec,
        carrier: Carrier,
    },
}

pub fn plan_audio(source: &AudioSource, caps: &AudioOutputCaps) -> AudioPlan {
    if let Some(plan) = source
        .codec
        .and_then(|codec| passthrough_plan(codec, source.sample_rate, caps))
    {
        return plan;
    }
    pcm_plan(source, caps)
}

fn passthrough_plan(
    codec: BitstreamCodec,
    sample_rate: u32,
    caps: &AudioOutputCaps,
) -> Option<AudioPlan> {
    let fits = |codec: BitstreamCodec| {
        let carrier = Carrier::for_codec(codec, sample_rate)?;
        let link_ok = if codec.needs_hbr() {
            caps.hbr
        } else {
            carrier.sample_rate <= caps.max_carrier_rate || caps.max_carrier_rate == 0
        };
        (caps.accepts(codec) && link_ok).then_some(AudioPlan::Passthrough { codec, carrier })
    };
    match codec {
        BitstreamCodec::DtsHd => fits(BitstreamCodec::DtsHd).or_else(|| fits(BitstreamCodec::Dts)),
        other => fits(other),
    }
}

fn pcm_plan(source: &AudioSource, caps: &AudioOutputCaps) -> AudioPlan {
    let within = caps
        .pcm_layouts
        .iter()
        .copied()
        .filter(|l| l.channels() <= source.channels.max(1))
        .max();
    let layout = within
        .or_else(|| caps.pcm_layouts.iter().copied().min())
        .unwrap_or(ChannelLayout::Stereo);
    let sample_rate = if caps.pcm_rates.is_empty() || caps.pcm_rates.contains(&source.sample_rate) {
        source.sample_rate
    } else {
        caps.pcm_rates
            .iter()
            .copied()
            .find(|r| *r >= source.sample_rate)
            .or_else(|| caps.pcm_rates.last().copied())
            .unwrap_or(source.sample_rate)
    };
    AudioPlan::Pcm {
        layout,
        sample_rate,
    }
}

pub fn pcm_output_channels(
    source: &AudioSource,
    caps: &AudioOutputCaps,
    device_channels: u16,
) -> u16 {
    let pcm_caps = AudioOutputCaps {
        passthrough: Vec::new(),
        ..caps.clone()
    };
    let wanted = match plan_audio(source, &pcm_caps) {
        AudioPlan::Pcm { layout, .. } => layout.channels(),
        AudioPlan::Passthrough { .. } => ChannelLayout::Stereo.channels(),
    };
    ChannelLayout::largest_within(wanted.min(device_channels.max(1))).channels()
}

#[cfg(test)]
mod tests;
