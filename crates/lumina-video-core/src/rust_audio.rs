use std::time::Duration;

use matroska_demuxer::{Frame, TrackEntry, TrackType};
use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Fft, FixedSync, Resampler};
use symphonia_core::codecs::{
    CodecParameters, Decoder as SymphoniaDecoder, DecoderOptions, CODEC_TYPE_AAC,
};
use symphonia_core::formats::Packet;

use crate::audio::AudioSamples;
use crate::audio_decoder::{AudioError, AudioMetadata};
use crate::mkv::{self, MkvFile};

const AUDIO_CODECS: &[&str] = &[
    "A_OPUS",
    "A_VORBIS",
    "A_AAC",
    "A_AAC/MPEG2/LC",
    "A_AAC/MPEG4/LC",
    "A_AAC/MPEG4/LC/SBR",
];
const RESAMPLE_CHUNK: usize = 1024;
const MAX_OPUS_FRAME: usize = 5760;

enum Codec {
    Opus {
        decoder: opus::Decoder,
        channels: usize,
        skip_left: usize,
        scratch: Vec<f32>,
    },
    Vorbis {
        ident: Box<lewton::header::IdentHeader>,
        setup: Box<lewton::header::SetupHeader>,
        window: lewton::audio::PreviousWindowRight,
    },
    Aac {
        decoder: Box<dyn SymphoniaDecoder>,
    },
}

struct Decoded {
    interleaved: Vec<f32>,
    channels: usize,
}

impl Codec {
    fn open(track: &TrackEntry) -> Result<(Self, u32, usize), AudioError> {
        let audio = track
            .audio()
            .ok_or_else(|| AudioError::DecoderInit("audio track without audio settings".into()))?;
        let rate = audio.sampling_frequency().round() as u32;
        let channels = audio.channels().get() as usize;
        let private = track.codec_private().unwrap_or(&[]);
        match track.codec_id() {
            "A_OPUS" => {
                let ch = if channels >= 2 {
                    opus::Channels::Stereo
                } else {
                    opus::Channels::Mono
                };
                let decoder = opus::Decoder::new(48_000, ch)
                    .map_err(|e| AudioError::DecoderInit(format!("opus: {e}")))?;
                let pre_skip =
                    (track.codec_delay().unwrap_or(0) as u128 * 48_000 / 1_000_000_000) as usize;
                Ok((
                    Self::Opus {
                        decoder,
                        channels: channels.min(2),
                        skip_left: pre_skip,
                        scratch: vec![0.0; MAX_OPUS_FRAME * 2],
                    },
                    48_000,
                    channels.min(2),
                ))
            }
            "A_VORBIS" => {
                let (ident, setup) = vorbis_headers(private)?;
                let channels = ident.audio_channels as usize;
                let rate = ident.audio_sample_rate;
                Ok((
                    Self::Vorbis {
                        ident: Box::new(ident),
                        setup: Box::new(setup),
                        window: lewton::audio::PreviousWindowRight::new(),
                    },
                    rate,
                    channels,
                ))
            }
            _ => {
                let mut params = CodecParameters::new();
                params
                    .for_codec(CODEC_TYPE_AAC)
                    .with_sample_rate(rate)
                    .with_extra_data(private.to_vec().into_boxed_slice());
                let decoder =
                    symphonia_codec_aac::AacDecoder::try_new(&params, &DecoderOptions::default())
                        .map_err(|e| AudioError::DecoderInit(format!("aac: {e}")))?;
                Ok((
                    Self::Aac {
                        decoder: Box::new(decoder),
                    },
                    rate,
                    channels,
                ))
            }
        }
    }

    fn name(&self) -> &'static str {
        match self {
            Self::Opus { .. } => "opus",
            Self::Vorbis { .. } => "vorbis",
            Self::Aac { .. } => "aac",
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Opus {
                decoder, skip_left, ..
            } => {
                let _ = decoder.reset_state();
                *skip_left = 0;
            }
            Self::Vorbis { window, .. } => *window = lewton::audio::PreviousWindowRight::new(),
            Self::Aac { decoder } => decoder.reset(),
        }
    }

    fn decode(&mut self, data: &[u8]) -> Result<Option<Decoded>, AudioError> {
        match self {
            Self::Opus {
                decoder,
                channels,
                skip_left,
                scratch,
            } => {
                let n = decoder
                    .decode_float(data, scratch, false)
                    .map_err(|e| AudioError::DecodeFailed(format!("opus: {e}")))?;
                let skip = (*skip_left).min(n);
                *skip_left -= skip;
                let out = scratch[skip * *channels..n * *channels].to_vec();
                if out.is_empty() {
                    return Ok(None);
                }
                Ok(Some(Decoded {
                    interleaved: out,
                    channels: *channels,
                }))
            }
            Self::Vorbis {
                ident,
                setup,
                window,
            } => {
                let samples: lewton::samples::InterleavedSamples<f32> =
                    lewton::audio::read_audio_packet_generic(ident, setup, data, window)
                        .map_err(|e| AudioError::DecodeFailed(format!("vorbis: {e:?}")))?;
                if samples.samples.is_empty() {
                    return Ok(None);
                }
                Ok(Some(Decoded {
                    interleaved: samples.samples,
                    channels: samples.channel_count,
                }))
            }
            Self::Aac { decoder } => {
                let packet = Packet::new_from_slice(0, 0, 0, data);
                let decoded = decoder
                    .decode(&packet)
                    .map_err(|e| AudioError::DecodeFailed(format!("aac: {e}")))?;
                let spec = *decoded.spec();
                let frames = decoded.frames();
                if frames == 0 {
                    return Ok(None);
                }
                let mut buf = symphonia_core::audio::SampleBuffer::<f32>::new(frames as u64, spec);
                buf.copy_interleaved_ref(decoded);
                Ok(Some(Decoded {
                    interleaved: buf.samples().to_vec(),
                    channels: spec.channels.count(),
                }))
            }
        }
    }
}

fn vorbis_headers(
    private: &[u8],
) -> Result<(lewton::header::IdentHeader, lewton::header::SetupHeader), AudioError> {
    let bad = |m: &str| AudioError::DecoderInit(format!("vorbis headers: {m}"));
    let count = *private.first().ok_or_else(|| bad("empty"))? as usize;
    let mut pos = 1;
    let mut sizes = Vec::with_capacity(count);
    for _ in 0..count {
        let mut size = 0usize;
        loop {
            let b = *private.get(pos).ok_or_else(|| bad("truncated lengths"))?;
            pos += 1;
            size += b as usize;
            if b != 255 {
                break;
            }
        }
        sizes.push(size);
    }
    let mut packets = Vec::new();
    for size in sizes {
        packets.push(
            private
                .get(pos..pos + size)
                .ok_or_else(|| bad("truncated"))?,
        );
        pos += size;
    }
    packets.push(private.get(pos..).ok_or_else(|| bad("truncated"))?);
    if packets.len() < 3 {
        return Err(bad("needs three packets"));
    }
    let ident =
        lewton::header::read_header_ident(packets[0]).map_err(|e| bad(&format!("{e:?}")))?;
    let setup = lewton::header::read_header_setup(
        packets[2],
        ident.audio_channels,
        (ident.blocksize_0, ident.blocksize_1),
    )
    .map_err(|e| bad(&format!("{e:?}")))?;
    Ok((ident, setup))
}

pub struct RustAudioDecoder {
    file: MkvFile,
    track: u64,
    scale_ns: u64,
    codec: Codec,
    source_rate: u32,
    target_rate: u32,
    resampler: Option<Fft<f32>>,
    pending: Vec<f32>,
    read: usize,
    out_base: Duration,
    out_frames: u64,
    base_set: bool,
    frame: Frame,
    metadata: AudioMetadata,
    eof: bool,
    draining: bool,
}

impl RustAudioDecoder {
    pub fn new(url: &str, target_sample_rate: u32) -> Result<Self, AudioError> {
        let file = mkv::open(url).map_err(|e| AudioError::OpenFailed(e.0))?;
        let track = mkv::first_track(&file, TrackType::Audio, AUDIO_CODECS)
            .ok_or(AudioError::NoAudioStream)?;
        let (codec, source_rate, _) = Codec::open(&track)?;
        let scale_ns = file.info().timestamp_scale().get();
        let resampler = if source_rate != target_sample_rate {
            Some(
                Fft::<f32>::new(
                    source_rate as usize,
                    target_sample_rate as usize,
                    RESAMPLE_CHUNK,
                    2,
                    FixedSync::Input,
                )
                .map_err(|e| AudioError::DecoderInit(format!("resampler: {e}")))?,
            )
        } else {
            None
        };
        let metadata = AudioMetadata {
            sample_rate: source_rate,
            channels: track
                .audio()
                .map(|a| a.channels().get() as u16)
                .unwrap_or(2),
            codec: codec.name().to_string(),
            duration: mkv::container_duration(&file),
            start_time: Some(Duration::ZERO),
        };
        Ok(Self {
            file,
            track: track.track_number().get(),
            scale_ns,
            codec,
            source_rate,
            target_rate: target_sample_rate,
            resampler,
            pending: Vec::new(),
            read: 0,
            out_base: Duration::ZERO,
            out_frames: 0,
            base_set: false,
            frame: Frame::default(),
            metadata,
            eof: false,
            draining: false,
        })
    }

    pub fn metadata(&self) -> &AudioMetadata {
        &self.metadata
    }

    fn to_stereo(decoded: &Decoded, out: &mut Vec<f32>) {
        let ch = decoded.channels.max(1);
        if ch == 2 {
            out.extend_from_slice(&decoded.interleaved);
            return;
        }
        out.reserve(decoded.interleaved.len() / ch * 2);
        for frame in decoded.interleaved.chunks_exact(ch) {
            let left = frame[0];
            let right = if ch > 1 { frame[1] } else { frame[0] };
            out.push(left);
            out.push(right);
        }
    }

    fn take_chunk(&mut self, frames: usize) -> Vec<f32> {
        let end = self.read + frames * 2;
        let chunk = self.pending[self.read..end].to_vec();
        self.read = end;
        if self.read >= 65_536 {
            self.pending.drain(..self.read);
            self.read = 0;
        }
        chunk
    }

    fn buffered(&self) -> usize {
        self.pending.len() - self.read
    }

    fn emit(&mut self, data: Vec<f32>) -> AudioSamples {
        let frames = (data.len() / 2) as u64;
        let pts = self.out_base
            + Duration::from_nanos(self.out_frames * 1_000_000_000 / self.target_rate as u64);
        self.out_frames += frames;
        AudioSamples {
            data,
            sample_rate: self.target_rate,
            channels: 2,
            pts,
        }
    }

    fn resample_chunk(&mut self, input: &[f32]) -> Result<Vec<f32>, AudioError> {
        let Some(resampler) = self.resampler.as_mut() else {
            return Ok(input.to_vec());
        };
        let in_frames = input.len() / 2;
        let out_cap = resampler.output_frames_max();
        let mut out = vec![0.0f32; out_cap * 2];
        let in_adapter = InterleavedSlice::new(input, 2, in_frames)
            .map_err(|e| AudioError::DecodeFailed(format!("resample input: {e}")))?;
        let mut out_adapter = InterleavedSlice::new_mut(&mut out, 2, out_cap)
            .map_err(|e| AudioError::DecodeFailed(format!("resample output: {e}")))?;
        let indexing = rubato::Indexing {
            input_offset: 0,
            output_offset: 0,
            partial_len: (in_frames < resampler.input_frames_next()).then_some(in_frames),
            active_channels_mask: None,
        };
        let (_, written) = resampler
            .process_into_buffer(&in_adapter, &mut out_adapter, Some(&indexing))
            .map_err(|e| AudioError::DecodeFailed(format!("resample: {e}")))?;
        out.truncate(written * 2);
        Ok(out)
    }

    pub fn decode_next(&mut self) -> Result<Option<AudioSamples>, AudioError> {
        loop {
            let needed = match &self.resampler {
                Some(r) => r.input_frames_next(),
                None => 1024,
            };
            if self.buffered() >= needed * 2 {
                let chunk = self.take_chunk(needed);
                let out = self.resample_chunk(&chunk)?;
                if out.is_empty() {
                    continue;
                }
                return Ok(Some(self.emit(out)));
            }
            if self.eof {
                if self.buffered() == 0 || self.draining {
                    return Ok(None);
                }
                self.draining = true;
                let frames = self.buffered() / 2;
                let chunk = self.take_chunk(frames);
                let out = self.resample_chunk(&chunk)?;
                if out.is_empty() {
                    return Ok(None);
                }
                return Ok(Some(self.emit(out)));
            }
            let more = mkv::next_frame_of(&mut self.file, self.track, &mut self.frame)
                .map_err(|e| AudioError::DecodeFailed(e.0))?;
            if !more {
                self.eof = true;
                continue;
            }
            if !self.base_set {
                self.out_base = mkv::ticks_to_duration(self.frame.timestamp, self.scale_ns);
                self.out_frames = 0;
                self.base_set = true;
            }
            match self.codec.decode(&self.frame.data) {
                Ok(Some(decoded)) => {
                    if self.resampler.is_none() && self.buffered() == 0 && decoded.channels == 2 {
                        return Ok(Some(self.emit(decoded.interleaved)));
                    }
                    Self::to_stereo(&decoded, &mut self.pending)
                }
                Ok(None) => {}
                Err(e) => tracing::debug!("audio packet skipped: {e}"),
            }
        }
    }

    pub fn seek(&mut self, position: Duration) -> Result<(), AudioError> {
        let ticks = mkv::duration_to_ticks(position, self.scale_ns);
        self.file
            .seek(ticks)
            .map_err(|e| AudioError::SeekFailed(e.0))?;
        self.codec.reset();
        if self.resampler.is_some() {
            self.resampler = Some(
                Fft::<f32>::new(
                    self.source_rate as usize,
                    self.target_rate as usize,
                    RESAMPLE_CHUNK,
                    2,
                    FixedSync::Input,
                )
                .map_err(|e| AudioError::SeekFailed(format!("resampler: {e}")))?,
            );
        }
        self.pending.clear();
        self.read = 0;
        self.base_set = false;
        self.eof = false;
        self.draining = false;
        Ok(())
    }
}
