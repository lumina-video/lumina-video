#![allow(unsafe_code)]

use std::ffi::{c_char, c_int, c_void, CString};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use crate::audio::{AudioHandle, AudioState};
use crate::audio_pump::OutputPump;
use crate::audio_ring_buffer::{audio_ring_buffer, RingBufferConfig, RingBufferProducer};

const PA_SAMPLE_S16LE: c_int = 3;
const PA_STREAM_PLAYBACK: c_int = 1;
const RATE: u32 = 48_000;
const CHANNELS: u16 = 2;
const BUFFER_MS: u32 = 250;
const PERIOD_FRAMES: usize = 480;
const PULSE_SOCKET: &str = "/var/run/pulse/native";

#[repr(C)]
struct SampleSpec {
    format: c_int,
    rate: u32,
    channels: u8,
}

#[repr(C)]
struct BufferAttr {
    maxlength: u32,
    tlength: u32,
    prebuf: u32,
    minreq: u32,
    fragsize: u32,
}

type PaNew = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    c_int,
    *const c_char,
    *const c_char,
    *const SampleSpec,
    *const c_void,
    *const BufferAttr,
    *mut c_int,
) -> *mut c_void;
type PaWrite = unsafe extern "C" fn(*mut c_void, *const c_void, usize, *mut c_int) -> c_int;
type PaLatency = unsafe extern "C" fn(*mut c_void, *mut c_int) -> u64;
type PaFlush = unsafe extern "C" fn(*mut c_void, *mut c_int) -> c_int;
type PaFree = unsafe extern "C" fn(*mut c_void);

struct Stream {
    _lib: libloading::Library,
    handle: *mut c_void,
    write: PaWrite,
    latency: PaLatency,
    flush: PaFlush,
    free: PaFree,
}

// SAFETY: the pa_simple handle is only used from the one worker thread that owns the Stream.
unsafe impl Send for Stream {}

fn symbol<T: Copy>(lib: &libloading::Library, name: &[u8]) -> Result<T, String> {
    // SAFETY: the type parameter is the C signature of the named libpulse-simple function.
    unsafe { lib.get::<T>(name).map(|s| *s).map_err(|e| e.to_string()) }
}

impl Stream {
    fn open(server: Option<&str>) -> Result<Stream, String> {
        // SAFETY: loading libpulse-simple runs its initialisers, which have no preconditions.
        let lib = ["libpulse-simple.so.0", "libpulse-simple.so"]
            .iter()
            .find_map(|n| unsafe { libloading::Library::new(n).ok() })
            .ok_or("libpulse-simple is not on this system")?;
        let new: PaNew = symbol(&lib, b"pa_simple_new\0")?;
        let write: PaWrite = symbol(&lib, b"pa_simple_write\0")?;
        let latency: PaLatency = symbol(&lib, b"pa_simple_get_latency\0")?;
        let flush: PaFlush = symbol(&lib, b"pa_simple_flush\0")?;
        let free: PaFree = symbol(&lib, b"pa_simple_free\0")?;
        let spec = SampleSpec {
            format: PA_SAMPLE_S16LE,
            rate: RATE,
            channels: CHANNELS as u8,
        };
        let bytes_per_ms = RATE * u32::from(CHANNELS) * 2 / 1000;
        let attr = BufferAttr {
            maxlength: u32::MAX,
            tlength: bytes_per_ms * BUFFER_MS,
            prebuf: u32::MAX,
            minreq: u32::MAX,
            fragsize: u32::MAX,
        };
        let app = CString::new("lumina-video").map_err(|e| e.to_string())?;
        let stream = CString::new("playback").map_err(|e| e.to_string())?;
        let server_c = server
            .map(CString::new)
            .transpose()
            .map_err(|e| e.to_string())?;
        let mut err: c_int = 0;
        // SAFETY: every pointer names a live C string or struct for the duration of the call.
        let handle = unsafe {
            new(
                server_c.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                app.as_ptr(),
                PA_STREAM_PLAYBACK,
                std::ptr::null(),
                stream.as_ptr(),
                &spec,
                std::ptr::null(),
                &attr,
                &mut err,
            )
        };
        if handle.is_null() {
            return Err(format!("pa_simple_new failed with error {err}"));
        }
        Ok(Stream {
            _lib: lib,
            handle,
            write,
            latency,
            flush,
            free,
        })
    }

    fn write(&mut self, pcm: &[i16]) -> Result<(), String> {
        let mut err = 0;
        // SAFETY: handle is a live pa_simple and pcm is a valid slice of len * 2 bytes.
        let rc =
            unsafe { (self.write)(self.handle, pcm.as_ptr().cast(), pcm.len() * 2, &mut err) };
        if rc < 0 {
            Err(format!("pa_simple_write error {err}"))
        } else {
            Ok(())
        }
    }

    fn latency_frames(&mut self) -> u64 {
        let mut err = 0;
        // SAFETY: handle is a live pa_simple.
        let us = unsafe { (self.latency)(self.handle, &mut err) };
        if us == u64::MAX {
            0
        } else {
            us * u64::from(RATE) / 1_000_000
        }
    }

    fn flush(&mut self) {
        let mut err = 0;
        // SAFETY: handle is a live pa_simple.
        unsafe { (self.flush)(self.handle, &mut err) };
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // SAFETY: handle came from pa_simple_new and is freed exactly once here.
        unsafe { (self.free)(self.handle) };
    }
}

pub fn pulse_reachable() -> bool {
    std::os::unix::net::UnixStream::connect(PULSE_SOCKET).is_ok()
}

fn to_i16(sample: f32) -> i16 {
    (sample.clamp(-1.0, 1.0) * 32767.0) as i16
}

pub struct PulsePlayer {
    handle: AudioHandle,
    state: AudioState,
    playing: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
    delay_frames: Arc<AtomicU64>,
}

impl PulsePlayer {
    pub fn query_device_sample_rate() -> Result<u32, String> {
        Ok(RATE)
    }

    pub fn device_max_channels() -> Result<u16, String> {
        Ok(CHANNELS)
    }

    pub fn new_ring_buffer(
        ring_config: RingBufferConfig,
        external_handle: Option<AudioHandle>,
        output_sample_rate: Option<u32>,
    ) -> Result<(Self, RingBufferProducer), String> {
        Self::new_ring_buffer_with_channels(ring_config, external_handle, output_sample_rate, 2)
    }

    pub fn new_ring_buffer_with_channels(
        ring_config: RingBufferConfig,
        external_handle: Option<AudioHandle>,
        _output_sample_rate: Option<u32>,
        _wanted_channels: u16,
    ) -> Result<(Self, RingBufferProducer), String> {
        let server = std::env::var("PULSE_SERVER").ok();
        if server.is_none() && !pulse_reachable() {
            return Err(format!("PulseAudio: {PULSE_SOCKET} is not reachable"));
        }
        let stream = Stream::open(server.as_deref())?;
        let handle = external_handle.unwrap_or_default();
        handle.set_available(true);
        let (producer, consumer) = audio_ring_buffer(ring_config);
        let playing = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let delay_frames = Arc::new(AtomicU64::new(0));
        let worker = {
            let (playing, stop, delay, handle) = (
                playing.clone(),
                stop.clone(),
                delay_frames.clone(),
                handle.clone(),
            );
            std::thread::Builder::new()
                .name("lumina-pulse".into())
                .spawn(move || {
                    let mut stream = stream;
                    let mut pump = OutputPump::new(consumer, handle, usize::from(CHANNELS));
                    let mut buffer = vec![0i16; PERIOD_FRAMES * usize::from(CHANNELS)];
                    let mut was_playing = false;
                    while !stop.load(Ordering::Acquire) {
                        if !playing.load(Ordering::Acquire) {
                            if was_playing {
                                stream.flush();
                                was_playing = false;
                            }
                            std::thread::sleep(Duration::from_millis(5));
                            continue;
                        }
                        was_playing = true;
                        let latency = stream.latency_frames();
                        delay.store(latency, Ordering::Relaxed);
                        pump.set_device_delay_samples(latency * u64::from(CHANNELS));
                        pump.fill_with(&mut buffer, true, to_i16);
                        if let Err(e) = stream.write(&buffer) {
                            tracing::error!("pulse audio error: {e}");
                            playing.store(false, Ordering::Release);
                        }
                    }
                })
                .map_err(|e| e.to_string())?
        };
        tracing::info!("Audio player initialized (PulseAudio, {RATE} Hz, {CHANNELS} ch)");
        Ok((
            Self {
                handle,
                state: AudioState::Paused,
                playing,
                stop,
                worker: Some(worker),
                delay_frames,
            },
            producer,
        ))
    }

    pub fn device_sample_rate(&self) -> u32 {
        RATE
    }

    pub fn channels(&self) -> u16 {
        CHANNELS
    }

    pub fn device_delay_frames(&self) -> u64 {
        self.delay_frames.load(Ordering::Relaxed)
    }

    pub fn handle(&self) -> AudioHandle {
        self.handle.clone()
    }

    pub fn state(&self) -> AudioState {
        self.state
    }

    pub fn play(&mut self) {
        self.playing.store(true, Ordering::Release);
        self.state = AudioState::Playing;
    }

    pub fn pause(&mut self) {
        self.playing.store(false, Ordering::Release);
        self.state = AudioState::Paused;
    }
}

impl Drop for PulsePlayer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_are_clamped_and_scaled_to_16_bit() {
        assert_eq!(to_i16(0.0), 0);
        assert_eq!(to_i16(1.0), 32767);
        assert_eq!(to_i16(-2.0), -32767);
        assert_eq!(to_i16(0.5), 16383);
    }

    #[test]
    fn without_a_sound_server_the_player_says_why() {
        if pulse_reachable() || std::env::var_os("PULSE_SERVER").is_some() {
            return;
        }
        let err = PulsePlayer::new_ring_buffer(RingBufferConfig::default(), None, None)
            .err()
            .unwrap();
        assert!(err.contains("PulseAudio"), "{err}");
    }
}
