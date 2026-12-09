use std::time::{Duration, Instant};

use windows::core::{Interface, GUID};
use windows::Win32::Media::MediaFoundation::{
    IMFRateControl, IMFRateSupport, IMFSourceReader, MFAudioFormat_AAC, MFAudioFormat_Dolby_AC3,
    MFAudioFormat_Dolby_DDPlus, MFAudioFormat_FLAC, MFAudioFormat_Float, MFAudioFormat_MP3,
    MFAudioFormat_Opus, MFAudioFormat_PCM, MFAudioFormat_Vorbis, MFMediaType_Audio,
    MFMediaType_Video, MFRATE_FORWARD, MF_MT_AUDIO_AVG_BYTES_PER_SECOND, MF_MT_AUDIO_NUM_CHANNELS,
    MF_MT_AUDIO_SAMPLES_PER_SECOND, MF_MT_MAJOR_TYPE, MF_MT_SUBTYPE, MF_RATE_CONTROL_SERVICE,
    MF_SD_LANGUAGE, MF_SD_STREAM_NAME, MF_SOURCE_READER_MEDIASOURCE,
};
use windows::Win32::System::Com::StructuredStorage::{PropVariantClear, PROPVARIANT};
use windows::Win32::System::Variant::VT_LPWSTR;

use crate::media_info::{normalize_language, AudioTrack, Variant};
use crate::video::VideoError;

pub const MIN_SPEED: f32 = 0.25;
pub const MAX_SPEED: f32 = 4.0;
const RATE_CONFIRM_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamKind {
    Audio,
    Video,
    Other,
}

#[derive(Debug, Clone)]
pub struct StreamInfo {
    pub reader_index: u32,
    pub kind: StreamKind,
    pub default_selected: bool,
    pub language: Option<String>,
    pub name: Option<String>,
    pub codec: Option<String>,
    pub channels: Option<u32>,
    pub sample_rate: Option<u32>,
    pub bitrate: Option<u32>,
}

fn codec_name(subtype: &GUID) -> Option<String> {
    let name = if *subtype == MFAudioFormat_AAC {
        "aac"
    } else if *subtype == MFAudioFormat_MP3 {
        "mp3"
    } else if *subtype == MFAudioFormat_Dolby_AC3 {
        "ac3"
    } else if *subtype == MFAudioFormat_Dolby_DDPlus {
        "eac3"
    } else if *subtype == MFAudioFormat_FLAC {
        "flac"
    } else if *subtype == MFAudioFormat_Opus {
        "opus"
    } else if *subtype == MFAudioFormat_Vorbis {
        "vorbis"
    } else if *subtype == MFAudioFormat_PCM || *subtype == MFAudioFormat_Float {
        "pcm"
    } else {
        return None;
    };
    Some(name.to_string())
}

fn string_attribute(reader: &IMFSourceReader, stream: u32, key: &GUID) -> Option<String> {
    unsafe {
        let mut var: PROPVARIANT = reader.GetPresentationAttribute(stream, key).ok()?;
        let inner = &*var.Anonymous.Anonymous;
        let text = if inner.vt == VT_LPWSTR {
            inner.Anonymous.pwszVal.to_string().ok()
        } else {
            None
        };
        let _ = PropVariantClear(&mut var);
        text.filter(|t| !t.trim().is_empty())
    }
}

pub fn enumerate_streams(reader: &IMFSourceReader) -> Vec<StreamInfo> {
    let mut streams = Vec::new();
    let mut index = 0u32;
    unsafe {
        while reader.GetStreamSelection(index).is_ok() {
            let native = reader.GetNativeMediaType(index, 0).ok();
            let major = native
                .as_ref()
                .and_then(|t| t.GetGUID(&MF_MT_MAJOR_TYPE).ok());
            let kind = match major {
                Some(m) if m == MFMediaType_Audio => StreamKind::Audio,
                Some(m) if m == MFMediaType_Video => StreamKind::Video,
                _ => StreamKind::Other,
            };
            let default_selected = reader
                .GetStreamSelection(index)
                .map(|b| b.as_bool())
                .unwrap_or(false);
            let mut info = StreamInfo {
                reader_index: index,
                kind,
                default_selected,
                language: None,
                name: None,
                codec: None,
                channels: None,
                sample_rate: None,
                bitrate: None,
            };
            if kind == StreamKind::Audio {
                info.language = string_attribute(reader, index, &MF_SD_LANGUAGE)
                    .and_then(|l| normalize_language(&l));
                info.name = string_attribute(reader, index, &MF_SD_STREAM_NAME);
                if let Some(native) = native.as_ref() {
                    info.codec = native
                        .GetGUID(&MF_MT_SUBTYPE)
                        .ok()
                        .and_then(|s| codec_name(&s));
                    info.channels = native.GetUINT32(&MF_MT_AUDIO_NUM_CHANNELS).ok();
                    info.sample_rate = native.GetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND).ok();
                    info.bitrate = native
                        .GetUINT32(&MF_MT_AUDIO_AVG_BYTES_PER_SECOND)
                        .ok()
                        .map(|b| b.saturating_mul(8));
                }
            }
            streams.push(info);
            index += 1;
        }
    }
    streams
}

pub fn audio_streams(streams: &[StreamInfo]) -> Vec<&StreamInfo> {
    let mut audio: Vec<&StreamInfo> = streams
        .iter()
        .filter(|s| s.kind == StreamKind::Audio)
        .collect();
    audio.sort_by_key(|s| (!s.default_selected, s.reader_index));
    audio
}

pub fn audio_tracks(streams: &[StreamInfo]) -> Vec<AudioTrack> {
    audio_streams(streams)
        .into_iter()
        .enumerate()
        .map(|(i, s)| AudioTrack {
            index: i as u32,
            id: format!("mf-stream-{}", s.reader_index),
            language: s.language.clone(),
            title: s.name.clone(),
            codec: s.codec.clone(),
            channels: s.channels,
            sample_rate: s.sample_rate,
            bitrate: s.bitrate,
            default: i == 0,
            unavailable: None,
        })
        .collect()
}

pub struct TempSource(std::path::PathBuf);

impl Drop for TempSource {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

pub fn prepare_source(
    url: &str,
    variants: &[Variant],
    selected: Option<u32>,
) -> Result<(String, Option<TempSource>), VideoError> {
    let path = url
        .split(['?', '#'])
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    if !url.starts_with("http") || !path.ends_with(".m3u8") {
        return Ok((url.to_string(), None));
    }
    let playlist = match selected {
        Some(i) => variants
            .iter()
            .find(|v| v.index == i)
            .and_then(|v| v.uri.clone())
            .ok_or_else(|| VideoError::Generic(format!("no variant {i}")))?,
        None => variants
            .first()
            .and_then(|v| v.uri.clone())
            .unwrap_or_else(|| url.to_string()),
    };
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dest = std::env::temp_dir().join(format!("lumina-hls-{}-{nanos}.ts", std::process::id()));
    let temp = TempSource(dest.clone());
    crate::network::download_hls_vod(&playlist, &dest).map_err(VideoError::OpenFailed)?;
    Ok((dest.to_string_lossy().into_owned(), Some(temp)))
}

pub fn validate_speed(speed: f32) -> Result<f32, VideoError> {
    if !speed.is_finite() || !(MIN_SPEED..=MAX_SPEED).contains(&speed) {
        return Err(VideoError::Generic(format!("speed {speed} out of range")));
    }
    Ok(speed)
}

pub trait RateBackend {
    fn supported(&self, speed: f32) -> Result<(), String>;
    fn fastest(&self) -> Option<f32>;
    fn set_rate(&self, speed: f32) -> Result<(), String>;
    fn rate(&self) -> Option<f32>;
}

struct MfRate {
    control: IMFRateControl,
    support: IMFRateSupport,
}

impl RateBackend for MfRate {
    fn supported(&self, speed: f32) -> Result<(), String> {
        let mut nearest = 0.0f32;
        unsafe {
            self.support
                .IsRateSupported(false, speed, &mut nearest)
                .map_err(|e| e.to_string())
        }
    }

    fn fastest(&self) -> Option<f32> {
        unsafe { self.support.GetFastestRate(MFRATE_FORWARD, false).ok() }
    }

    fn set_rate(&self, speed: f32) -> Result<(), String> {
        unsafe {
            self.control
                .SetRate(false, speed)
                .map_err(|e| e.to_string())
        }
    }

    fn rate(&self) -> Option<f32> {
        let mut thin = windows::core::BOOL(0);
        let mut rate = 0.0f32;
        unsafe { self.control.GetRate(&mut thin, &mut rate).ok()? };
        Some(rate)
    }
}

pub struct RateControl {
    backend: Box<dyn RateBackend>,
    confirm_timeout: Duration,
}

impl RateControl {
    pub fn new(reader: &IMFSourceReader) -> Option<Self> {
        Some(Self::with_backend(
            Box::new(MfRate {
                control: rate_service::<IMFRateControl>(reader)?,
                support: rate_service::<IMFRateSupport>(reader)?,
            }),
            RATE_CONFIRM_TIMEOUT,
        ))
    }

    pub fn with_backend(backend: Box<dyn RateBackend>, confirm_timeout: Duration) -> Self {
        Self {
            backend,
            confirm_timeout,
        }
    }

    pub fn set(&self, speed: f32) -> Result<f32, VideoError> {
        let speed = validate_speed(speed)?;
        self.backend.supported(speed).map_err(|e| {
            VideoError::UnsupportedFormat(format!("rate {speed} not supported: {e}"))
        })?;
        let fastest = self.backend.fastest().unwrap_or(MAX_SPEED);
        if speed > fastest {
            return Err(VideoError::UnsupportedFormat(format!(
                "rate {speed} above the source maximum {fastest}"
            )));
        }
        self.backend
            .set_rate(speed)
            .map_err(|e| VideoError::Generic(format!("speed change failed: {e}")))?;
        self.wait_for_rate(speed)
    }

    pub fn apply(&self, wanted: f32, recorded: f32) -> (f32, Result<(), VideoError>) {
        match self.set(wanted) {
            Ok(confirmed) => (confirmed, Ok(())),
            Err(e) => (self.current().unwrap_or(recorded), Err(e)),
        }
    }

    fn wait_for_rate(&self, wanted: f32) -> Result<f32, VideoError> {
        let deadline = Instant::now() + self.confirm_timeout;
        loop {
            let now = self.current();
            if let Some(rate) = now {
                if (rate - wanted).abs() < 1e-3 {
                    return Ok(rate);
                }
            }
            if Instant::now() >= deadline {
                return Err(VideoError::Generic(format!(
                    "session did not confirm rate {wanted}, still {now:?}"
                )));
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    pub fn current(&self) -> Option<f32> {
        self.backend.rate()
    }
}

fn rate_service<T: Interface>(reader: &IMFSourceReader) -> Option<T> {
    let mut raw: *mut core::ffi::c_void = std::ptr::null_mut();
    unsafe {
        reader
            .GetServiceForStream(
                MF_SOURCE_READER_MEDIASOURCE.0 as u32,
                &MF_RATE_CONTROL_SERVICE,
                &T::IID,
                &mut raw,
            )
            .ok()?;
        if raw.is_null() {
            return None;
        }
        Some(T::from_raw(raw))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    struct FakeRate {
        applied: Cell<f32>,
        confirms: bool,
    }

    impl RateBackend for FakeRate {
        fn supported(&self, _: f32) -> Result<(), String> {
            Ok(())
        }
        fn fastest(&self) -> Option<f32> {
            Some(4.0)
        }
        fn set_rate(&self, speed: f32) -> Result<(), String> {
            self.applied.set(speed);
            Ok(())
        }
        fn rate(&self) -> Option<f32> {
            Some(if self.confirms {
                self.applied.get()
            } else {
                1.0
            })
        }
    }

    #[test]
    fn confirmed_rate_is_recorded() {
        let control = RateControl::with_backend(
            Box::new(FakeRate {
                applied: Cell::new(1.0),
                confirms: true,
            }),
            Duration::from_millis(50),
        );
        let (recorded, result) = control.apply(2.0, 1.0);
        assert!(result.is_ok());
        assert_eq!(recorded, 2.0);
    }

    #[test]
    fn unconfirmed_rate_records_the_native_rate_and_keeps_the_error() {
        struct Drifting(Cell<f32>);
        impl RateBackend for Drifting {
            fn supported(&self, _: f32) -> Result<(), String> {
                Ok(())
            }
            fn fastest(&self) -> Option<f32> {
                Some(4.0)
            }
            fn set_rate(&self, _: f32) -> Result<(), String> {
                self.0.set(1.5);
                Ok(())
            }
            fn rate(&self) -> Option<f32> {
                Some(self.0.get())
            }
        }
        let control = RateControl::with_backend(
            Box::new(Drifting(Cell::new(1.0))),
            Duration::from_millis(30),
        );
        let (recorded, result) = control.apply(2.0, 1.0);
        assert!(result.is_err());
        assert_eq!(recorded, 1.5);
    }

    #[test]
    fn unreadable_native_rate_keeps_the_recorded_value() {
        struct Blind;
        impl RateBackend for Blind {
            fn supported(&self, _: f32) -> Result<(), String> {
                Ok(())
            }
            fn fastest(&self) -> Option<f32> {
                Some(4.0)
            }
            fn set_rate(&self, _: f32) -> Result<(), String> {
                Ok(())
            }
            fn rate(&self) -> Option<f32> {
                None
            }
        }
        let control = RateControl::with_backend(Box::new(Blind), Duration::from_millis(30));
        let (recorded, result) = control.apply(2.0, 1.25);
        assert!(result.is_err());
        assert_eq!(recorded, 1.25);
    }

    #[test]
    fn rate_above_the_source_maximum_is_refused_and_not_applied() {
        let fake = FakeRate {
            applied: Cell::new(1.0),
            confirms: true,
        };
        struct Capped(FakeRate);
        impl RateBackend for Capped {
            fn supported(&self, s: f32) -> Result<(), String> {
                self.0.supported(s)
            }
            fn fastest(&self) -> Option<f32> {
                Some(1.0)
            }
            fn set_rate(&self, s: f32) -> Result<(), String> {
                self.0.set_rate(s)
            }
            fn rate(&self) -> Option<f32> {
                self.0.rate()
            }
        }
        let control = RateControl::with_backend(Box::new(Capped(fake)), Duration::from_millis(30));
        let (recorded, result) = control.apply(2.0, 1.0);
        assert!(result.is_err());
        assert_eq!(recorded, 1.0);
    }

    fn audio(reader_index: u32, language: &str) -> StreamInfo {
        StreamInfo {
            reader_index,
            kind: StreamKind::Audio,
            default_selected: false,
            language: normalize_language(language),
            name: None,
            codec: Some("aac".to_string()),
            channels: Some(2),
            sample_rate: Some(48000),
            bitrate: None,
        }
    }

    #[test]
    fn audio_tracks_skip_video_and_number_from_zero() {
        let video = StreamInfo {
            kind: StreamKind::Video,
            ..audio(0, "und")
        };
        let streams = vec![video, audio(1, "eng"), audio(2, "fra")];
        let tracks = audio_tracks(&streams);
        assert_eq!(tracks.len(), 2);
        assert_eq!(tracks[0].index, 0);
        assert_eq!(tracks[0].id, "mf-stream-1");
        assert_eq!(tracks[0].language.as_deref(), Some("en"));
        assert!(tracks[0].default);
        assert_eq!(tracks[1].id, "mf-stream-2");
        assert!(!tracks[1].default);
    }

    #[test]
    fn the_container_default_audio_stream_is_listed_first() {
        let mut default = audio(1, "eng");
        default.default_selected = true;
        let streams = vec![audio(0, "fra"), default, audio(3, "deu")];
        let tracks = audio_tracks(&streams);
        assert_eq!(tracks[0].language.as_deref(), Some("en"));
        assert!(tracks[0].default);
        assert_eq!(tracks[1].language.as_deref(), Some("fr"));
        assert_eq!(tracks[2].language.as_deref(), Some("de"));
    }

    #[test]
    fn speeds_outside_range_or_not_finite_are_rejected() {
        assert!(validate_speed(f32::NAN).is_err());
        assert!(validate_speed(f32::INFINITY).is_err());
        assert!(validate_speed(0.0).is_err());
        assert!(validate_speed(-1.0).is_err());
        assert!(validate_speed(8.0).is_err());
        assert_eq!(validate_speed(2.0).unwrap(), 2.0);
    }
}
