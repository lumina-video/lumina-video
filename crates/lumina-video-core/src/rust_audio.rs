use std::time::Duration;

use matroska_demuxer::{Frame, TrackEntry, TrackType};
use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Fft, FixedSync, Resampler};
use symphonia_core::codecs::{
    CodecParameters, Decoder as SymphoniaDecoder, DecoderOptions, CODEC_TYPE_AAC, CODEC_TYPE_FLAC,
    CODEC_TYPE_MP2, CODEC_TYPE_MP3, CODEC_TYPE_PCM_F32LE, CODEC_TYPE_PCM_S16LE,
    CODEC_TYPE_PCM_S24LE, CODEC_TYPE_PCM_S32LE, CODEC_TYPE_VORBIS,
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
    "A_FLAC",
    "A_MPEG/L3",
    "A_MPEG/L2",
    "A_PCM/INT/LIT",
    "A_PCM/FLOAT/IEEE",
];
const RESAMPLE_CHUNK: usize = 1024;
const GAP_TOLERANCE: Duration = Duration::from_millis(30);
const MAX_GAP_FRAMES_FACTOR: usize = 10;

fn frames_to_duration(frames: u64, rate: u32) -> Duration {
    Duration::from_nanos((frames as u128 * 1_000_000_000 / rate.max(1) as u128) as u64)
}

fn make_resampler(from: u32, to: u32) -> Result<Box<dyn Resampler<f32>>, String> {
    let ratio = to as f64 / from as f64;
    if ratio < 1.0 {
        return Ok(Box::new(
            Fft::<f32>::new(
                from as usize,
                to as usize,
                RESAMPLE_CHUNK,
                2,
                FixedSync::Input,
            )
            .map_err(|e| format!("resampler: {e}"))?,
        ));
    }
    let boxed: Box<dyn Resampler<f32>> = Box::new(
        rubato::Async::<f32>::new_poly(
            ratio,
            1.1,
            rubato::PolynomialDegree::Cubic,
            RESAMPLE_CHUNK,
            2,
            rubato::FixedAsync::Input,
        )
        .map_err(|e| format!("resampler: {e}"))?,
    );
    Ok(boxed)
}
const MAX_OPUS_FRAME: usize = 5760;

enum Codec {
    Opus {
        decoder: opus::Decoder,
        channels: usize,
        skip_left: usize,
        scratch: Vec<f32>,
    },
    Symphonia {
        decoder: Box<dyn SymphoniaDecoder>,
        name: &'static str,
    },
}

struct Decoded {
    interleaved: Vec<f32>,
    channels: usize,
}

pub fn pcm_channel_layout(channels: usize) -> Option<symphonia_core::audio::Channels> {
    use symphonia_core::audio::Channels as C;
    Some(match channels {
        1 => C::FRONT_LEFT,
        2 => C::FRONT_LEFT | C::FRONT_RIGHT,
        3 => C::FRONT_LEFT | C::FRONT_RIGHT | C::FRONT_CENTRE,
        4 => C::FRONT_LEFT | C::FRONT_RIGHT | C::REAR_LEFT | C::REAR_RIGHT,
        5 => C::FRONT_LEFT | C::FRONT_RIGHT | C::FRONT_CENTRE | C::REAR_LEFT | C::REAR_RIGHT,
        6 => {
            C::FRONT_LEFT
                | C::FRONT_RIGHT
                | C::FRONT_CENTRE
                | C::LFE1
                | C::REAR_LEFT
                | C::REAR_RIGHT
        }
        _ => return None,
    })
}

pub fn downmix_to_stereo(interleaved: &[f32], channels: usize, out: &mut Vec<f32>) {
    const CENTRE: f32 = std::f32::consts::FRAC_1_SQRT_2;
    let ch = channels.max(1);
    if ch == 2 {
        out.extend_from_slice(interleaved);
        return;
    }
    out.reserve(interleaved.len() / ch * 2);
    for frame in interleaved.chunks_exact(ch) {
        let (left, right) = match ch {
            1 => (frame[0], frame[0]),
            2 => (frame[0], frame[1]),
            3 => (frame[0] + CENTRE * frame[2], frame[1] + CENTRE * frame[2]),
            4 => (frame[0] + CENTRE * frame[2], frame[1] + CENTRE * frame[3]),
            5 => (
                frame[0] + CENTRE * frame[2] + CENTRE * frame[3],
                frame[1] + CENTRE * frame[2] + CENTRE * frame[4],
            ),
            6 => (
                frame[0] + CENTRE * frame[2] + CENTRE * frame[4],
                frame[1] + CENTRE * frame[2] + CENTRE * frame[5],
            ),
            7 => (
                frame[0] + CENTRE * frame[2] + CENTRE * frame[4] + CENTRE * frame[6],
                frame[1] + CENTRE * frame[2] + CENTRE * frame[5] + CENTRE * frame[6],
            ),
            _ => (
                frame[0] + CENTRE * frame[2] + CENTRE * frame[4] + CENTRE * frame[6],
                frame[1] + CENTRE * frame[2] + CENTRE * frame[5] + CENTRE * frame[7],
            ),
        };
        let gain = match ch {
            3..=6 => 1.0 / (1.0 + 2.0 * CENTRE),
            7 | 8 => 1.0 / (1.0 + 3.0 * CENTRE),
            _ => 1.0,
        };
        out.push(left * gain);
        out.push(right * gain);
    }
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
                let (channels, rate) = vorbis_format(private)?;
                let extra = vorbis_symphonia_extra(private)?;
                let mut params = CodecParameters::new();
                params
                    .for_codec(CODEC_TYPE_VORBIS)
                    .with_sample_rate(rate)
                    .with_extra_data(extra);
                let decoder = symphonia_codec_vorbis::VorbisDecoder::try_new(
                    &params,
                    &DecoderOptions::default(),
                )
                .map_err(|e| AudioError::DecoderInit(format!("vorbis: {e}")))?;
                Ok((
                    Self::Symphonia {
                        decoder: Box::new(decoder),
                        name: "vorbis",
                    },
                    rate,
                    channels,
                ))
            }
            "A_FLAC" => {
                let mut params = CodecParameters::new();
                params
                    .for_codec(CODEC_TYPE_FLAC)
                    .with_sample_rate(rate)
                    .with_extra_data(flac_stream_info(private)?);
                let decoder = symphonia_bundle_flac::FlacDecoder::try_new(
                    &params,
                    &DecoderOptions::default(),
                )
                .map_err(|e| AudioError::DecoderInit(format!("flac: {e}")))?;
                Ok((
                    Self::Symphonia {
                        decoder: Box::new(decoder),
                        name: "flac",
                    },
                    rate,
                    channels,
                ))
            }
            "A_MPEG/L3" | "A_MPEG/L2" => {
                let codec = if track.codec_id() == "A_MPEG/L3" {
                    CODEC_TYPE_MP3
                } else {
                    CODEC_TYPE_MP2
                };
                let mut params = CodecParameters::new();
                params.for_codec(codec).with_sample_rate(rate);
                let decoder =
                    symphonia_bundle_mp3::MpaDecoder::try_new(&params, &DecoderOptions::default())
                        .map_err(|e| AudioError::DecoderInit(format!("mpeg audio: {e}")))?;
                Ok((
                    Self::Symphonia {
                        decoder: Box::new(decoder),
                        name: "mp3",
                    },
                    rate,
                    channels,
                ))
            }
            "A_PCM/INT/LIT" | "A_PCM/FLOAT/IEEE" => {
                let bits = audio.bit_depth().map(|b| b.get()).unwrap_or(16);
                let codec = match (track.codec_id(), bits) {
                    ("A_PCM/FLOAT/IEEE", 32) => CODEC_TYPE_PCM_F32LE,
                    ("A_PCM/INT/LIT", 16) => CODEC_TYPE_PCM_S16LE,
                    ("A_PCM/INT/LIT", 24) => CODEC_TYPE_PCM_S24LE,
                    ("A_PCM/INT/LIT", 32) => CODEC_TYPE_PCM_S32LE,
                    _ => {
                        return Err(AudioError::DecoderInit(format!(
                            "unsupported PCM layout {} at {bits} bits",
                            track.codec_id()
                        )))
                    }
                };
                let layout = pcm_channel_layout(channels).ok_or_else(|| {
                    AudioError::DecoderInit(format!("unsupported PCM channel count {channels}"))
                })?;
                let mut params = CodecParameters::new();
                params
                    .for_codec(codec)
                    .with_sample_rate(rate)
                    .with_bits_per_sample(bits as u32)
                    .with_max_frames_per_packet(8192)
                    .with_channels(layout);
                let decoder =
                    symphonia_codec_pcm::PcmDecoder::try_new(&params, &DecoderOptions::default())
                        .map_err(|e| AudioError::DecoderInit(format!("pcm: {e}")))?;
                Ok((
                    Self::Symphonia {
                        decoder: Box::new(decoder),
                        name: "pcm",
                    },
                    rate,
                    channels,
                ))
            }
            _ => {
                let mut params = CodecParameters::new();
                params.for_codec(CODEC_TYPE_AAC).with_sample_rate(rate);
                if private.is_empty() {
                    params.with_channels(pcm_channel_layout(channels.max(1)).ok_or_else(|| {
                        AudioError::DecoderInit(format!("aac: {channels} channels not supported"))
                    })?);
                } else {
                    params.with_extra_data(private.to_vec().into_boxed_slice());
                }
                let decoder =
                    symphonia_codec_aac::AacDecoder::try_new(&params, &DecoderOptions::default())
                        .map_err(|e| AudioError::DecoderInit(format!("aac: {e}")))?;
                Ok((
                    Self::Symphonia {
                        decoder: Box::new(decoder),
                        name: "aac",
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
            Self::Symphonia { name, .. } => name,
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
            Self::Symphonia { decoder, .. } => decoder.reset(),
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
            Self::Symphonia { decoder, name } => {
                let packet = Packet::new_from_slice(0, 0, 0, data);
                let decoded = decoder
                    .decode(&packet)
                    .map_err(|e| AudioError::DecodeFailed(format!("{name}: {e}")))?;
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

fn vorbis_symphonia_extra(private: &[u8]) -> Result<Box<[u8]>, AudioError> {
    let packets = vorbis_packets(private)?;
    Ok([packets[0], packets[2]].concat().into_boxed_slice())
}

fn flac_stream_info(private: &[u8]) -> Result<Box<[u8]>, AudioError> {
    let bad = || AudioError::DecoderInit("flac: bad codec private".into());
    let body = private.get(4..).ok_or_else(bad)?;
    let len = u32::from_be_bytes([
        0,
        *body.get(1).ok_or_else(bad)?,
        *body.get(2).ok_or_else(bad)?,
        *body.get(3).ok_or_else(bad)?,
    ]) as usize;
    Ok(body
        .get(4..4 + len)
        .ok_or_else(bad)?
        .to_vec()
        .into_boxed_slice())
}

fn vorbis_packets(private: &[u8]) -> Result<Vec<&[u8]>, AudioError> {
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
    Ok(packets)
}

fn vorbis_format(private: &[u8]) -> Result<(usize, u32), AudioError> {
    let bad = || AudioError::DecoderInit("vorbis: bad identification header".into());
    let packets = vorbis_packets(private)?;
    let ident = packets.first().ok_or_else(bad)?;
    let channels = *ident.get(11).ok_or_else(bad)? as usize;
    let rate = u32::from_le_bytes(
        ident
            .get(12..16)
            .ok_or_else(bad)?
            .try_into()
            .map_err(|_| bad())?,
    );
    Ok((channels, rate))
}

pub struct RustAudioDecoder {
    file: MkvFile,
    track: u64,
    scale_ns: u64,
    codec: Codec,
    source_rate: u32,
    target_rate: u32,
    resampler: Option<Box<dyn Resampler<f32>>>,
    pending: Vec<f32>,
    read: usize,
    out_base: Duration,
    out_frames: u64,
    source_frames_in: u64,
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
            Some(make_resampler(source_rate, target_sample_rate).map_err(AudioError::DecoderInit)?)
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
            source_frames_in: 0,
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
        downmix_to_stereo(&decoded.interleaved, decoded.channels, out);
    }

    fn timeline_end(&self) -> Duration {
        self.out_base + frames_to_duration(self.source_frames_in, self.source_rate)
    }

    fn insert_gap_silence(&mut self, packet_start: Duration) {
        let end = self.timeline_end();
        if packet_start <= end + GAP_TOLERANCE {
            return;
        }
        let gap = packet_start - end;
        let source_frames = (gap.as_nanos() * self.source_rate as u128 / 1_000_000_000) as usize;
        let silent = source_frames.min(MAX_GAP_FRAMES_FACTOR * self.source_rate as usize);
        self.pending.extend(std::iter::repeat_n(0.0f32, silent * 2));
        self.source_frames_in += silent as u64;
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
                self.source_frames_in = 0;
                self.base_set = true;
            } else {
                let start = mkv::ticks_to_duration(self.frame.timestamp, self.scale_ns);
                self.insert_gap_silence(start);
            }
            match self.codec.decode(&self.frame.data) {
                Ok(Some(decoded)) => {
                    self.source_frames_in +=
                        (decoded.interleaved.len() / decoded.channels.max(1)) as u64;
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
            .seek(self.track, ticks)
            .map_err(|e| AudioError::SeekFailed(e.0))?;
        self.codec.reset();
        if self.resampler.is_some() {
            self.resampler = Some(
                make_resampler(self.source_rate, self.target_rate)
                    .map_err(AudioError::SeekFailed)?,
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
