use std::time::Duration;

use lumina_video_core::audio_passthrough::{
    AudioOutputCaps, BitstreamCodec, Carrier, ChannelLayout, PassthroughSink, SinkError,
};
use windows::Win32::Media::Audio::{
    eConsole, eRender, IAudioClient, IAudioRenderClient, IMMDevice, IMMDeviceEnumerator,
    MMDeviceEnumerator, AUDCLNT_SHAREMODE_EXCLUSIVE, WAVEFORMATEX,
};
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CLSCTX_ALL, COINIT_MULTITHREADED,
};

use crate::wave_format::{iec61937_wave_format, Iec61937WaveFormat};

const BUFFER_100NS: i64 = 2_000_000;
const ALL_CODECS: [BitstreamCodec; 5] = [
    BitstreamCodec::Ac3,
    BitstreamCodec::Eac3,
    BitstreamCodec::Dts,
    BitstreamCodec::DtsHd,
    BitstreamCodec::TrueHd,
];

fn default_device() -> Result<IMMDevice, windows::core::Error> {
    // SAFETY: COM is initialised for this thread first; a second call on the same
    // thread returns S_FALSE, which is ignored. The enumerator and device are COM
    // smart pointers released on drop.
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let enumerator: IMMDeviceEnumerator =
            CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)?;
        enumerator.GetDefaultAudioEndpoint(eRender, eConsole)
    }
}

fn activate(device: &IMMDevice) -> Result<IAudioClient, windows::core::Error> {
    // SAFETY: device is a live IMMDevice and Activate returns an owned COM pointer.
    unsafe { device.Activate::<IAudioClient>(CLSCTX_ALL, None) }
}

fn supported(client: &IAudioClient, format: &Iec61937WaveFormat) -> bool {
    let bytes = format.to_bytes();
    // SAFETY: bytes is a WAVEFORMATEXTENSIBLE_IEC61937 laid out byte for byte with
    // cbSize 34, alive for the whole call; exclusive mode never writes a closest match.
    unsafe {
        client
            .IsFormatSupported(
                AUDCLNT_SHAREMODE_EXCLUSIVE,
                bytes.as_ptr().cast::<WAVEFORMATEX>(),
                None,
            )
            .is_ok()
    }
}

pub fn wasapi_caps() -> Result<AudioOutputCaps, SinkError> {
    let device = default_device().map_err(|e| SinkError::Open(e.to_string()))?;
    let client = activate(&device).map_err(|e| SinkError::Open(e.to_string()))?;
    let mut caps = AudioOutputCaps {
        pcm_layouts: vec![ChannelLayout::Stereo],
        ..AudioOutputCaps::default()
    };
    for codec in ALL_CODECS {
        let Some(carrier) = Carrier::for_codec(codec, 48_000) else {
            continue;
        };
        let channels = if codec.needs_hbr() { 8 } else { 6 };
        if supported(
            &client,
            &iec61937_wave_format(codec, carrier, 48_000, channels),
        ) {
            caps.passthrough.push(codec);
            caps.max_carrier_rate = caps.max_carrier_rate.max(carrier.sample_rate);
            caps.hbr |= codec.needs_hbr();
        }
    }
    Ok(caps)
}

pub struct WasapiPassthroughSink {
    codec: BitstreamCodec,
    source_rate: u32,
    source_channels: u16,
    client: Option<IAudioClient>,
    render: Option<IAudioRenderClient>,
    carrier: Option<Carrier>,
    buffer_frames: u32,
}

// SAFETY: the COM pointers are created with COINIT_MULTITHREADED and used only through
// &mut self, so one thread at a time calls into them.
unsafe impl Send for WasapiPassthroughSink {}

impl WasapiPassthroughSink {
    pub fn new(codec: BitstreamCodec, source_rate: u32, source_channels: u16) -> Self {
        Self {
            codec,
            source_rate,
            source_channels,
            client: None,
            render: None,
            carrier: None,
            buffer_frames: 0,
        }
    }

    fn open_client(&mut self, carrier: Carrier) -> Result<(), windows::core::Error> {
        let client = activate(&default_device()?)?;
        let format =
            iec61937_wave_format(self.codec, carrier, self.source_rate, self.source_channels);
        let bytes = format.to_bytes();
        // SAFETY: bytes is a complete WAVEFORMATEXTENSIBLE_IEC61937 that outlives the call;
        // the client is a fresh IAudioClient not yet initialised.
        unsafe {
            client.Initialize(
                AUDCLNT_SHAREMODE_EXCLUSIVE,
                0,
                BUFFER_100NS,
                BUFFER_100NS,
                bytes.as_ptr().cast::<WAVEFORMATEX>(),
                None,
            )?;
            self.buffer_frames = client.GetBufferSize()?;
            let render: IAudioRenderClient = client.GetService()?;
            client.Start()?;
            self.render = Some(render);
        }
        self.client = Some(client);
        Ok(())
    }
}

impl PassthroughSink for WasapiPassthroughSink {
    fn open(&mut self, carrier: Carrier) -> Result<(), SinkError> {
        self.close();
        self.open_client(carrier)
            .map_err(|e| SinkError::Open(e.to_string()))?;
        self.carrier = Some(carrier);
        Ok(())
    }

    fn write(&mut self, bytes: &[u8]) -> Result<(), SinkError> {
        let (Some(client), Some(render), Some(carrier)) =
            (self.client.as_ref(), self.render.as_ref(), self.carrier)
        else {
            return Err(SinkError::Write("sink is not open".into()));
        };
        let frame_bytes = usize::from(carrier.channels) * 2;
        if !bytes.len().is_multiple_of(frame_bytes) {
            return Err(SinkError::Write("write is not whole frames".into()));
        }
        let mut rest = bytes;
        while !rest.is_empty() {
            // SAFETY: GetBuffer returns a writable region of exactly `room` frames that
            // stays valid until ReleaseBuffer, and at most that many bytes are copied in.
            unsafe {
                let padding = client
                    .GetCurrentPadding()
                    .map_err(|e| SinkError::Write(e.to_string()))?;
                let room = self.buffer_frames.saturating_sub(padding) as usize;
                if room == 0 {
                    std::thread::sleep(Duration::from_millis(2));
                    continue;
                }
                let frames = room.min(rest.len() / frame_bytes);
                let dst = render
                    .GetBuffer(frames as u32)
                    .map_err(|e| SinkError::Write(e.to_string()))?;
                let (head, tail) = rest.split_at(frames * frame_bytes);
                std::ptr::copy_nonoverlapping(head.as_ptr(), dst, head.len());
                render
                    .ReleaseBuffer(frames as u32, 0)
                    .map_err(|e| SinkError::Write(e.to_string()))?;
                rest = tail;
            }
        }
        Ok(())
    }

    fn delay(&self) -> Option<Duration> {
        let client = self.client.as_ref()?;
        let rate = self.carrier?.sample_rate;
        // SAFETY: client is an initialised IAudioClient owned by this sink.
        let padding = unsafe { client.GetCurrentPadding().ok()? };
        Some(Duration::from_nanos(
            u64::from(padding) * 1_000_000_000 / u64::from(rate.max(1)),
        ))
    }

    fn close(&mut self) {
        if let Some(client) = self.client.take() {
            // SAFETY: client is an initialised IAudioClient; Stop on a stopped stream is harmless.
            unsafe {
                let _ = client.Stop();
            }
        }
        self.render = None;
        self.carrier = None;
    }
}

impl Drop for WasapiPassthroughSink {
    fn drop(&mut self) {
        self.close();
    }
}
