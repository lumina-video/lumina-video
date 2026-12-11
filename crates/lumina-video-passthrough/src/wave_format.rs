use lumina_video_core::audio_passthrough::{BitstreamCodec, Carrier};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Iec61937WaveFormat {
    pub subformat: u128,
    pub channels: u16,
    pub samples_per_sec: u32,
    pub channel_mask: u32,
    pub encoded_samples_per_sec: u32,
    pub encoded_channels: u32,
}

const WAVE_FORMAT_EXTENSIBLE: u16 = 0xfffe;
const CB_SIZE_IEC61937: u16 = 34;
const SPEAKER_STEREO: u32 = 0x3;
const SPEAKER_51: u32 = 0x3f;
const SPEAKER_71_SURROUND: u32 = 0x63f;

const SUB_AC3: u128 = 0x0000_0092_0000_0010_8000_00aa_0038_9b71;
const SUB_DTS: u128 = 0x0000_0008_0000_0010_8000_00aa_0038_9b71;
const SUB_EAC3: u128 = 0x0000_000a_0cea_0010_8000_00aa_0038_9b71;
const SUB_DTS_HD: u128 = 0x0000_000b_0cea_0010_8000_00aa_0038_9b71;
const SUB_MAT20: u128 = 0x0000_010c_0cea_0010_8000_00aa_0038_9b71;

pub fn iec61937_wave_format(
    codec: BitstreamCodec,
    carrier: Carrier,
    source_rate: u32,
    source_channels: u16,
) -> Iec61937WaveFormat {
    let subformat = match codec {
        BitstreamCodec::Ac3 => SUB_AC3,
        BitstreamCodec::Eac3 => SUB_EAC3,
        BitstreamCodec::Dts => SUB_DTS,
        BitstreamCodec::DtsHd => SUB_DTS_HD,
        BitstreamCodec::TrueHd => SUB_MAT20,
    };
    let channel_mask = match carrier.channels {
        8 => SPEAKER_71_SURROUND,
        _ if source_channels >= 6 => SPEAKER_51,
        _ => SPEAKER_STEREO,
    };
    Iec61937WaveFormat {
        subformat,
        channels: carrier.channels,
        samples_per_sec: carrier.sample_rate,
        channel_mask,
        encoded_samples_per_sec: source_rate,
        encoded_channels: u32::from(source_channels),
    }
}

impl Iec61937WaveFormat {
    pub fn block_align(&self) -> u16 {
        self.channels * 2
    }

    pub fn to_bytes(&self) -> [u8; 52] {
        let mut b = [0u8; 52];
        let mut at = 0;
        let mut put = |bytes: &[u8]| {
            if let Some(dst) = b.get_mut(at..at + bytes.len()) {
                dst.copy_from_slice(bytes);
            }
            at += bytes.len();
        };
        put(&WAVE_FORMAT_EXTENSIBLE.to_le_bytes());
        put(&self.channels.to_le_bytes());
        put(&self.samples_per_sec.to_le_bytes());
        put(&(self.samples_per_sec * u32::from(self.block_align())).to_le_bytes());
        put(&self.block_align().to_le_bytes());
        put(&16u16.to_le_bytes());
        put(&CB_SIZE_IEC61937.to_le_bytes());
        put(&16u16.to_le_bytes());
        put(&self.channel_mask.to_le_bytes());
        put(&guid_bytes(self.subformat));
        put(&self.encoded_samples_per_sec.to_le_bytes());
        put(&self.encoded_channels.to_le_bytes());
        put(&0u32.to_le_bytes());
        b
    }
}

fn guid_bytes(guid: u128) -> [u8; 16] {
    let data1 = (guid >> 96) as u32;
    let data2 = (guid >> 80) as u16;
    let data3 = (guid >> 64) as u16;
    let data4 = (guid as u64).to_be_bytes();
    let mut out = [0u8; 16];
    out[..4].copy_from_slice(&data1.to_le_bytes());
    out[4..6].copy_from_slice(&data2.to_le_bytes());
    out[6..8].copy_from_slice(&data3.to_le_bytes());
    out[8..].copy_from_slice(&data4);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eac3_at_48k_matches_the_published_example() {
        let f = iec61937_wave_format(
            BitstreamCodec::Eac3,
            Carrier {
                sample_rate: 192_000,
                channels: 2,
            },
            48_000,
            6,
        );
        let b = f.to_bytes();
        assert_eq!(&b[0..2], &0xfffeu16.to_le_bytes());
        assert_eq!(&b[2..4], &2u16.to_le_bytes());
        assert_eq!(&b[4..8], &192_000u32.to_le_bytes());
        assert_eq!(&b[8..12], &768_000u32.to_le_bytes());
        assert_eq!(&b[12..14], &4u16.to_le_bytes());
        assert_eq!(&b[14..16], &16u16.to_le_bytes());
        assert_eq!(&b[16..18], &34u16.to_le_bytes());
        assert_eq!(&b[18..20], &16u16.to_le_bytes());
        assert_eq!(&b[20..24], &0x3fu32.to_le_bytes());
        assert_eq!(
            &b[24..40],
            &[
                0x0a, 0x00, 0x00, 0x00, 0xea, 0x0c, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38,
                0x9b, 0x71
            ]
        );
        assert_eq!(&b[40..44], &48_000u32.to_le_bytes());
        assert_eq!(&b[44..48], &6u32.to_le_bytes());
        assert_eq!(&b[48..52], &[0, 0, 0, 0]);
    }

    #[test]
    fn truehd_uses_mat_20_on_eight_channels_at_192k() {
        let f = iec61937_wave_format(
            BitstreamCodec::TrueHd,
            Carrier {
                sample_rate: 192_000,
                channels: 8,
            },
            96_000,
            8,
        );
        let b = f.to_bytes();
        assert_eq!(&b[8..12], &3_072_000u32.to_le_bytes());
        assert_eq!(&b[12..14], &16u16.to_le_bytes());
        assert_eq!(&b[20..24], &0x63fu32.to_le_bytes());
        assert_eq!(&b[24..28], &[0x0c, 0x01, 0x00, 0x00]);
    }

    #[test]
    fn ac3_uses_the_wave_format_subtype() {
        let f = iec61937_wave_format(
            BitstreamCodec::Ac3,
            Carrier {
                sample_rate: 48_000,
                channels: 2,
            },
            48_000,
            2,
        );
        assert_eq!(
            &f.to_bytes()[24..40],
            &[
                0x92, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38,
                0x9b, 0x71
            ]
        );
        assert_eq!(f.channel_mask, 0x3);
    }
}
