use std::time::Duration;

#[cfg(not(target_os = "macos"))]
use crate::audio::AudioSamples;

#[derive(Debug, Clone)]
pub enum AudioError {
    OpenFailed(String),
    NoAudioStream,
    DecoderInit(String),
    DecodeFailed(String),
    SeekFailed(String),
}

impl std::fmt::Display for AudioError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OpenFailed(s) => write!(f, "Open failed: {s}"),
            Self::NoAudioStream => write!(f, "No audio stream found"),
            Self::DecoderInit(s) => write!(f, "Decoder init failed: {s}"),
            Self::DecodeFailed(s) => write!(f, "Decode failed: {s}"),
            Self::SeekFailed(s) => write!(f, "Seek failed: {s}"),
        }
    }
}

impl std::error::Error for AudioError {}

#[derive(Debug, Clone)]
pub struct AudioMetadata {
    pub sample_rate: u32,
    pub channels: u16,
    pub codec: String,
    pub duration: Option<Duration>,
    pub start_time: Option<Duration>,
}

#[cfg(target_os = "macos")]
pub use crate::rust_audio::RustAudioDecoder as AudioDecoder;

#[cfg(not(target_os = "macos"))]
mod placeholder_impl {
    use super::*;

    pub struct AudioDecoder {
        metadata: AudioMetadata,
    }

    impl AudioDecoder {
        pub fn new(_url: &str, _target_sample_rate: u32) -> Result<Self, AudioError> {
            Err(AudioError::NoAudioStream)
        }

        pub fn metadata(&self) -> &AudioMetadata {
            &self.metadata
        }

        pub fn decode_next(&mut self) -> Result<Option<AudioSamples>, AudioError> {
            Ok(None)
        }

        pub fn seek(&mut self, _position: Duration) -> Result<(), AudioError> {
            Ok(())
        }
    }
}

#[cfg(not(target_os = "macos"))]
pub use placeholder_impl::AudioDecoder;
