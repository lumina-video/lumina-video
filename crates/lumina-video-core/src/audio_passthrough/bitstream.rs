use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Duration;

use super::{plan_audio, AudioOutputCaps, AudioPlan, AudioSource, BitstreamCodec, Carrier};
use super::{Iec61937Packer, PackError};
use crate::media_backend::{
    ticks_to_duration, Demuxer, MediaError, MediaProviders, Packet, StreamInfo,
};
use crate::media_decoder::{audio_track_indices, initial_audio_stream};

pub struct CompressedFrame {
    pub pts: Option<Duration>,
    packet: Packet,
}

impl CompressedFrame {
    pub fn data(&self) -> &[u8] {
        self.packet.bytes()
    }
}

pub struct BitstreamReader {
    demuxer: Box<dyn Demuxer>,
    stream: StreamInfo,
    audio_streams: Vec<usize>,
    origin: Duration,
    relative: bool,
}

impl BitstreamReader {
    pub fn open(url: &str, providers: &MediaProviders, relative: bool) -> Result<Self, MediaError> {
        Self::open_cancellable(url, providers, relative, Arc::new(AtomicBool::new(false)))
    }

    pub fn open_cancellable(
        url: &str,
        providers: &MediaProviders,
        relative: bool,
        cancel: Arc<AtomicBool>,
    ) -> Result<Self, MediaError> {
        let mut demuxer = providers.demuxer.open_cancellable(url, cancel)?;
        let info = demuxer.info().clone();
        let stream = initial_audio_stream(&info)
            .cloned()
            .ok_or_else(|| MediaError::Open("No audio stream found".into()))?;
        demuxer.set_active_streams(&[stream.index])?;
        Ok(Self {
            demuxer,
            stream,
            audio_streams: audio_track_indices(&info),
            origin: info.origin(),
            relative,
        })
    }

    pub fn stream(&self) -> &StreamInfo {
        &self.stream
    }

    pub fn adopt_origin(&mut self, origin: Duration) {
        self.origin = origin;
    }

    pub fn source(&self) -> AudioSource {
        source_of(&self.stream)
    }

    pub fn read(&mut self) -> Result<Option<CompressedFrame>, MediaError> {
        loop {
            let Some(packet) = self.demuxer.read()? else {
                return Ok(None);
            };
            if packet.stream != self.stream.index {
                continue;
            }
            let pts = packet
                .pts
                .and_then(|t| ticks_to_duration(t, self.stream.time_base))
                .map(|p| {
                    if self.relative {
                        p.saturating_sub(self.origin)
                    } else {
                        p
                    }
                });
            return Ok(Some(CompressedFrame { pts, packet }));
        }
    }

    pub fn seek(&mut self, position: Duration) -> Result<(), MediaError> {
        let target = if self.relative {
            position.saturating_add(self.origin)
        } else {
            position
        };
        self.demuxer.seek(target)
    }

    pub fn select_track(&mut self, track: u32) -> Result<(), MediaError> {
        let index = *self
            .audio_streams
            .get(track as usize)
            .ok_or_else(|| MediaError::Unsupported(format!("no audio track {track}")))?;
        let stream = self
            .demuxer
            .info()
            .streams
            .get(index)
            .cloned()
            .ok_or_else(|| MediaError::Unsupported(format!("no stream {index}")))?;
        self.demuxer.set_active_streams(&[index])?;
        self.stream = stream;
        Ok(())
    }
}

pub fn source_of(stream: &StreamInfo) -> AudioSource {
    AudioSource {
        codec: BitstreamCodec::from_codec_name(&stream.codec, stream.profile.as_deref()),
        channels: stream.channels.min(u32::from(u16::MAX)) as u16,
        sample_rate: stream.sample_rate,
    }
}

#[derive(Debug)]
pub enum SinkError {
    Open(String),
    Write(String),
}

impl std::fmt::Display for SinkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Open(s) => write!(f, "passthrough sink open: {s}"),
            Self::Write(s) => write!(f, "passthrough sink write: {s}"),
        }
    }
}

impl std::error::Error for SinkError {}

pub trait PassthroughSink: Send {
    fn open(&mut self, carrier: Carrier) -> Result<(), SinkError>;
    fn write(&mut self, bytes: &[u8]) -> Result<(), SinkError>;
    fn delay(&self) -> Option<Duration> {
        None
    }
    fn close(&mut self);
}

impl PassthroughSink for Box<dyn PassthroughSink> {
    fn open(&mut self, carrier: Carrier) -> Result<(), SinkError> {
        (**self).open(carrier)
    }

    fn write(&mut self, bytes: &[u8]) -> Result<(), SinkError> {
        (**self).write(bytes)
    }

    fn delay(&self) -> Option<Duration> {
        (**self).delay()
    }

    fn close(&mut self) {
        (**self).close()
    }
}

#[derive(Debug)]
pub enum PassthroughError {
    Media(MediaError),
    Pack(PackError),
    Sink(SinkError),
    NotPassthrough(AudioPlan),
}

impl std::fmt::Display for PassthroughError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Media(e) => write!(f, "{e}"),
            Self::Pack(e) => write!(f, "{e}"),
            Self::Sink(e) => write!(f, "{e}"),
            Self::NotPassthrough(plan) => write!(f, "the plan for this stream is {plan:?}"),
        }
    }
}

impl std::error::Error for PassthroughError {}

impl From<MediaError> for PassthroughError {
    fn from(e: MediaError) -> Self {
        Self::Media(e)
    }
}

impl From<PackError> for PassthroughError {
    fn from(e: PackError) -> Self {
        Self::Pack(e)
    }
}

impl From<SinkError> for PassthroughError {
    fn from(e: SinkError) -> Self {
        Self::Sink(e)
    }
}

pub const SEEK_PAUSE: Duration = Duration::from_millis(32);
pub const CODEC_CHANGE_PAUSE: Duration = Duration::from_millis(100);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pump {
    Wrote,
    Finished,
}

pub struct PassthroughPlayer<S: PassthroughSink> {
    reader: BitstreamReader,
    packer: Iec61937Packer,
    sink: S,
    out: Vec<u8>,
    base_pts: Option<Duration>,
    data_bytes: u64,
    lead_bytes: u64,
    lip_sync_offset: Duration,
    muted: bool,
    finished: bool,
}

impl<S: PassthroughSink> PassthroughPlayer<S> {
    pub fn open(
        reader: BitstreamReader,
        caps: &AudioOutputCaps,
        mut sink: S,
    ) -> Result<Self, PassthroughError> {
        let plan = plan_audio(&reader.source(), caps);
        let AudioPlan::Passthrough { codec, carrier } = plan else {
            return Err(PassthroughError::NotPassthrough(plan));
        };
        let packer = Iec61937Packer::new(codec, reader.stream().sample_rate)?;
        sink.open(carrier)?;
        Ok(Self {
            reader,
            packer,
            sink,
            out: Vec::with_capacity(65_536),
            base_pts: None,
            data_bytes: 0,
            lead_bytes: 0,
            lip_sync_offset: Duration::ZERO,
            muted: false,
            finished: false,
        })
    }

    pub fn codec(&self) -> BitstreamCodec {
        self.packer.codec()
    }

    pub fn carrier(&self) -> Carrier {
        self.packer.carrier()
    }

    pub fn sink(&self) -> &S {
        &self.sink
    }

    pub fn set_muted(&mut self, muted: bool) {
        self.muted = muted;
    }

    pub fn set_lip_sync_offset(&mut self, offset: Duration) {
        self.lip_sync_offset = offset;
    }

    pub fn position(&self) -> Option<Duration> {
        let base = self.base_pts?;
        let played = self
            .packer
            .duration_of(self.data_bytes as usize)
            .saturating_sub(self.packer.duration_of(self.lead_bytes as usize));
        let behind = self.sink.delay().unwrap_or_default() + self.lip_sync_offset;
        Some((base + played).saturating_sub(behind))
    }

    pub fn pump(&mut self) -> Result<Pump, PassthroughError> {
        if self.finished {
            return Ok(Pump::Finished);
        }
        self.out.clear();
        let Some(frame) = self.reader.read()? else {
            self.packer.finish(&mut self.out)?;
            self.write_out()?;
            self.finished = true;
            return Ok(Pump::Finished);
        };
        if self.base_pts.is_none() {
            self.base_pts = Some(frame.pts.unwrap_or_default());
        }
        self.packer.push(frame.data(), &mut self.out)?;
        self.write_out()?;
        Ok(Pump::Wrote)
    }

    fn write_out(&mut self) -> Result<(), PassthroughError> {
        if self.out.is_empty() {
            return Ok(());
        }
        if self.muted {
            let gap = self.packer.duration_of(self.out.len());
            self.out.clear();
            self.packer.pause(gap, &mut self.out);
        }
        self.sink.write(&self.out)?;
        self.data_bytes += self.out.len() as u64;
        Ok(())
    }

    fn write_pause(&mut self, gap: Duration) -> Result<(), PassthroughError> {
        self.out.clear();
        self.packer.pause(gap, &mut self.out);
        self.sink.write(&self.out)?;
        self.lead_bytes += self.out.len() as u64;
        self.data_bytes += self.out.len() as u64;
        Ok(())
    }

    pub fn idle(&mut self, gap: Duration) -> Result<(), PassthroughError> {
        if self.sink.delay().is_some_and(|d| d >= gap * 2) {
            std::thread::sleep(gap / 2);
            return Ok(());
        }
        self.write_pause(gap)?;
        if self.sink.delay().is_none() {
            std::thread::sleep(gap);
        }
        Ok(())
    }

    fn restart_clock(&mut self) {
        self.base_pts = None;
        self.data_bytes = 0;
        self.lead_bytes = 0;
        self.finished = false;
    }

    pub fn seek(&mut self, position: Duration) -> Result<(), PassthroughError> {
        self.packer.reset();
        self.reader.seek(position)?;
        self.restart_clock();
        self.write_pause(SEEK_PAUSE)
    }

    pub fn select_track(
        &mut self,
        track: u32,
        caps: &AudioOutputCaps,
    ) -> Result<AudioPlan, PassthroughError> {
        let resume = self.position();
        self.reader.select_track(track)?;
        let plan = plan_audio(&self.reader.source(), caps);
        let AudioPlan::Passthrough { codec, carrier } = plan else {
            self.sink.close();
            return Ok(plan);
        };
        let packer = Iec61937Packer::new(codec, self.reader.stream().sample_rate)?;
        let same_carrier = carrier == self.packer.carrier();
        self.packer.reset();
        if same_carrier {
            self.packer = packer;
            self.restart_clock();
            self.write_pause(CODEC_CHANGE_PAUSE)?;
        } else {
            self.sink.close();
            self.sink.open(carrier)?;
            self.packer = packer;
            self.restart_clock();
            self.write_pause(SEEK_PAUSE)?;
        }
        if let Some(at) = resume {
            self.reader.seek(at)?;
        }
        Ok(plan)
    }

    pub fn into_parts(mut self) -> (BitstreamReader, S) {
        self.sink.close();
        (self.reader, self.sink)
    }
}
