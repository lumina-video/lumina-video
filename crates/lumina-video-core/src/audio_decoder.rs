use std::time::Duration;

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

#[cfg(not(target_arch = "wasm32"))]
mod imp {
    use super::*;
    use crate::media_backend::{default_providers, AudioOutput, MediaError};
    use crate::media_decoder::MediaAudioDecoder;

    pub struct AudioDecoder {
        inner: MediaAudioDecoder,
        metadata: AudioMetadata,
    }

    impl AudioDecoder {
        pub fn new(url: &str, target_sample_rate: u32) -> Result<Self, AudioError> {
            Self::open(url, target_sample_rate, false)
        }

        pub fn new_on_video_timeline(
            url: &str,
            target_sample_rate: u32,
        ) -> Result<Self, AudioError> {
            Self::open(url, target_sample_rate, true)
        }

        pub fn new_on_video_timeline_cancellable(
            url: &str,
            target_sample_rate: u32,
            cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
        ) -> Result<Self, AudioError> {
            Self::open_cancellable(url, target_sample_rate, true, cancel)
        }

        fn open(url: &str, target_sample_rate: u32, relative: bool) -> Result<Self, AudioError> {
            Self::open_cancellable(
                url,
                target_sample_rate,
                relative,
                std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            )
        }

        fn open_cancellable(
            url: &str,
            target_sample_rate: u32,
            relative: bool,
            cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
        ) -> Result<Self, AudioError> {
            let providers = default_providers()
                .ok_or_else(|| AudioError::DecoderInit("no media backend built".into()))?;
            let output = AudioOutput {
                sample_rate: target_sample_rate,
                channels: 2,
            };
            let inner = MediaAudioDecoder::open_cancellable(
                url,
                std::sync::Arc::new(providers),
                output,
                relative,
                cancel,
            )
            .map_err(|e| match e {
                MediaError::Open(s) if s.contains("No audio stream") => AudioError::NoAudioStream,
                MediaError::Open(s) => AudioError::OpenFailed(s),
                MediaError::Unsupported(s) => AudioError::DecoderInit(s),
                MediaError::Decode(s) => AudioError::DecodeFailed(s),
                MediaError::Seek(s) => AudioError::SeekFailed(s),
            })?;
            let metadata = Self::metadata_of(&inner);
            tracing::info!(
                "Audio: {}Hz -> {}Hz, {} channels, codec: {}",
                metadata.sample_rate,
                target_sample_rate,
                metadata.channels,
                metadata.codec
            );
            Ok(Self { inner, metadata })
        }

        pub fn metadata(&self) -> &AudioMetadata {
            &self.metadata
        }

        pub fn decode_next(&mut self) -> Result<Option<AudioSamples>, AudioError> {
            self.inner
                .decode_next()
                .map_err(|e| AudioError::DecodeFailed(e.to_string()))
        }

        pub fn is_eof(&self) -> bool {
            self.inner.is_eof()
        }

        pub fn seek(&mut self, position: Duration) -> Result<(), AudioError> {
            self.inner
                .seek(position)
                .map_err(|e| AudioError::SeekFailed(e.to_string()))
        }

        pub fn set_output_rate(&mut self, sample_rate: u32) {
            self.inner.set_output_rate(sample_rate);
        }

        pub fn set_output_channels(&mut self, channels: u16) {
            self.inner.set_output_channels(channels);
        }

        pub fn source(&self) -> crate::audio_passthrough::AudioSource {
            let stream = self.inner.stream();
            crate::audio_passthrough::AudioSource {
                codec: crate::audio_passthrough::BitstreamCodec::from_codec_name(
                    &stream.codec,
                    stream.profile.as_deref(),
                ),
                channels: stream.channels.min(u32::from(u16::MAX)) as u16,
                sample_rate: stream.sample_rate,
            }
        }

        pub fn select_track(&mut self, track: u32) -> Result<(), AudioError> {
            self.inner
                .select_track(track)
                .map_err(|e| AudioError::DecoderInit(e.to_string()))?;
            self.metadata = Self::metadata_of(&self.inner);
            Ok(())
        }

        fn metadata_of(inner: &MediaAudioDecoder) -> AudioMetadata {
            let stream = inner.stream();
            AudioMetadata {
                sample_rate: stream.sample_rate,
                channels: stream.channels as u16,
                codec: stream.codec.clone(),
                duration: inner.duration(),
                start_time: stream.start_time,
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use imp::AudioDecoder;
