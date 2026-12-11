use std::time::Duration;

use alsa::pcm::{Access, Format, HwParams, PCM};
use alsa::{Direction, ValueOr};
use lumina_video_core::audio_passthrough::{Carrier, PassthroughSink, SinkError};

const AES0_NON_AUDIO: u8 = 0x06;
const AES1_ORIGINAL_PCM_CODER: u8 = 0x82;
const AES2: u8 = 0x00;
const BUFFER_TIME_US: u32 = 200_000;

fn aes3_for_rate(rate: u32) -> u8 {
    match rate {
        22_050 => 0x04,
        24_000 => 0x06,
        32_000 => 0x03,
        44_100 => 0x00,
        48_000 => 0x02,
        88_200 => 0x08,
        96_000 => 0x0a,
        176_400 => 0x0c,
        192_000 => 0x0e,
        768_000 => 0x09,
        _ => 0x01,
    }
}

pub fn iec958_device_name(base: &str, carrier: Carrier) -> String {
    let aes = format!(
        "AES0={AES0_NON_AUDIO:#04x},AES1={AES1_ORIGINAL_PCM_CODER:#04x},AES2={AES2:#04x},AES3={:#04x}",
        aes3_for_rate(carrier.sample_rate)
    );
    match base.split_once(':') {
        Some((plugin, args)) if plugin == "hdmi" || plugin == "iec958" => {
            format!("{plugin}:{args},{aes}")
        }
        Some(_) => base.to_string(),
        None if base == "hdmi" || base == "iec958" => format!("{base}:{aes}"),
        None => base.to_string(),
    }
}

pub struct AlsaPassthroughSink {
    device: String,
    pcm: Option<PCM>,
    carrier: Option<Carrier>,
    frame_bytes: usize,
    samples: Vec<i16>,
}

impl AlsaPassthroughSink {
    pub fn new(device: impl Into<String>) -> Self {
        Self {
            device: device.into(),
            pcm: None,
            carrier: None,
            frame_bytes: 4,
            samples: Vec::new(),
        }
    }

    pub fn opened_device(&self) -> Option<String> {
        self.carrier.map(|c| iec958_device_name(&self.device, c))
    }

    fn configure(pcm: &PCM, carrier: Carrier) -> Result<(), alsa::Error> {
        let hw = HwParams::any(pcm)?;
        hw.set_access(Access::RWInterleaved)?;
        hw.set_format(Format::s16())?;
        hw.set_channels(u32::from(carrier.channels))?;
        hw.set_rate(carrier.sample_rate, ValueOr::Nearest)?;
        hw.set_buffer_time_near(BUFFER_TIME_US, ValueOr::Nearest)?;
        pcm.hw_params(&hw)?;
        let rate = pcm.hw_params_current()?.get_rate()?;
        if rate != carrier.sample_rate {
            return Err(alsa::Error::unsupported(
                "the device moved the carrier rate",
            ));
        }
        pcm.prepare()
    }
}

impl PassthroughSink for AlsaPassthroughSink {
    fn open(&mut self, carrier: Carrier) -> Result<(), SinkError> {
        self.close();
        let name = iec958_device_name(&self.device, carrier);
        let pcm = PCM::new(&name, Direction::Playback, false)
            .map_err(|e| SinkError::Open(format!("{name}: {e}")))?;
        Self::configure(&pcm, carrier).map_err(|e| SinkError::Open(format!("{name}: {e}")))?;
        self.frame_bytes = usize::from(carrier.channels) * 2;
        self.pcm = Some(pcm);
        self.carrier = Some(carrier);
        Ok(())
    }

    fn write(&mut self, bytes: &[u8]) -> Result<(), SinkError> {
        let Some(pcm) = self.pcm.as_ref() else {
            return Err(SinkError::Write("sink is not open".into()));
        };
        if !bytes.len().is_multiple_of(self.frame_bytes) {
            return Err(SinkError::Write(format!(
                "{} bytes is not whole frames of {}",
                bytes.len(),
                self.frame_bytes
            )));
        }
        self.samples.clear();
        self.samples.extend(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| i16::from_le_bytes(*pair)),
        );
        let io = pcm.io_i16().map_err(|e| SinkError::Write(e.to_string()))?;
        let channels = self.frame_bytes / 2;
        let mut rest = self.samples.as_slice();
        while !rest.is_empty() {
            match io.writei(rest) {
                Ok(frames) => rest = rest.get(frames * channels..).unwrap_or_default(),
                Err(e) => pcm
                    .try_recover(e, true)
                    .map_err(|e| SinkError::Write(e.to_string()))?,
            }
        }
        Ok(())
    }

    fn delay(&self) -> Option<Duration> {
        let pcm = self.pcm.as_ref()?;
        let rate = self.carrier?.sample_rate;
        let frames = pcm.delay().ok()?.max(0) as u64;
        Some(Duration::from_nanos(
            frames * 1_000_000_000 / u64::from(rate.max(1)),
        ))
    }

    fn close(&mut self) {
        if let Some(pcm) = self.pcm.take() {
            let _ = pcm.drain();
        }
        self.carrier = None;
    }
}

impl Drop for AlsaPassthroughSink {
    fn drop(&mut self) {
        self.close();
    }
}
