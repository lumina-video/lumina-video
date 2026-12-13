use std::collections::VecDeque;
use std::time::Duration;

use crate::media_backend::{ContainerInfo, Demuxer, Packet};
use crate::packet_audio::PacketAudio;
use crate::read_ahead::{ReadAhead, ReadAheadFill};

pub const PACKETS_PER_POLL: usize = 64;
pub const MAX_SINK_BACKLOG: usize = 240;
pub const DRAINED_US: i64 = i64::MAX / 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Offer {
    Taken { pts_us: i64 },
    Busy,
    Skipped,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SinkEvent {
    Started,
    FirstPresented { pts_us: i64 },
    Ended,
}

pub trait PacketSink {
    fn stream(&self) -> usize;
    fn offer(&mut self, packet: &Packet) -> Result<Offer, String>;
    fn backlog(&self) -> usize {
        0
    }
    fn set_clock(&mut self, clock_us: Option<i64>);
    fn set_paused(&mut self, paused: bool);
    fn finish(&mut self) -> Result<(), String>;
    fn reset(&mut self) -> Result<(), String>;
    fn poll(&mut self) -> Result<Vec<SinkEvent>, String>;
    fn close(&mut self);
}

#[derive(Debug, Clone, PartialEq)]
pub enum PacketEvent {
    Position(f64),
    Note(String),
    Ended,
}

pub struct PacketPlayer<S: PacketSink> {
    demux: ReadAhead,
    info: ContainerInfo,
    origin: Duration,
    sink: Option<S>,
    audio: Option<PacketAudio>,
    audio_stream: Option<usize>,
    audio_time_base: (i32, i32),
    audio_started: bool,
    held: Option<Packet>,
    demux_done: bool,
    first_presented: bool,
    video_ended: bool,
    audio_ended: bool,
    position_us: i64,
    paused: bool,
    finished: bool,
    events: VecDeque<PacketEvent>,
}

fn secs_of(us: i64) -> f64 {
    us as f64 / 1_000_000.0
}

fn packet_us(packet: &Packet, time_base: (i32, i32), origin: Duration) -> Option<i64> {
    let ticks = packet.pts.or(packet.dts)?;
    crate::media_backend::ticks_to_us(ticks, time_base).map(|us| us - origin.as_micros() as i64)
}

impl<S: PacketSink> PacketPlayer<S> {
    pub fn new(
        mut inner: Box<dyn Demuxer>,
        start_secs: u32,
        sink: Option<S>,
        audio: Option<(usize, PacketAudio)>,
    ) -> PacketPlayer<S> {
        let info = inner.info().clone();
        let origin = info.origin();
        let audio_stream = audio.as_ref().map(|a| a.0);
        let active: Vec<usize> = sink
            .iter()
            .map(|s| s.stream())
            .chain(audio_stream)
            .collect();
        let _ = inner.set_active_streams(&active);
        let mut start_us = 0;
        let mut events = VecDeque::new();
        if start_secs > 0 {
            match inner.seek(origin + Duration::from_secs(u64::from(start_secs))) {
                Ok(()) => start_us = i64::from(start_secs) * 1_000_000,
                Err(e) => events.push_back(PacketEvent::Note(format!(
                    "start at {start_secs} s refused, playing from 0: {e}"
                ))),
            }
        }
        let audio_time_base = audio_stream
            .and_then(|i| info.streams.get(i))
            .map(|s| s.time_base)
            .unwrap_or((1, 1));
        PacketPlayer {
            demux: ReadAhead::spawn(inner),
            info,
            origin,
            video_ended: sink.is_none(),
            first_presented: sink.is_none(),
            audio_ended: audio.is_none(),
            sink,
            audio: audio.map(|a| a.1),
            audio_stream,
            audio_time_base,
            audio_started: false,
            held: None,
            demux_done: false,
            position_us: start_us,
            paused: false,
            finished: false,
            events,
        }
    }

    pub fn info(&self) -> &ContainerInfo {
        &self.info
    }

    pub fn sink(&self) -> Option<&S> {
        self.sink.as_ref()
    }

    pub fn sink_mut(&mut self) -> Option<&mut S> {
        self.sink.as_mut()
    }

    pub fn audio(&self) -> Option<&PacketAudio> {
        self.audio.as_ref()
    }

    pub fn fill(&self) -> ReadAheadFill {
        self.demux.fill()
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }

    pub fn is_paused(&self) -> bool {
        self.paused
    }

    pub fn position_secs(&self) -> f64 {
        secs_of(self.position_us)
    }

    pub fn duration_secs(&self) -> f64 {
        self.info.duration.map(|d| d.as_secs_f64()).unwrap_or(0.0)
    }

    pub fn audio_clock_us(&self) -> Option<i64> {
        let audio = self.audio.as_ref()?;
        if audio.is_drained() {
            return Some(DRAINED_US);
        }
        if !audio.clock_ready() {
            return None;
        }
        let h = audio.handle();
        h.audio_base_pts()?;
        h.playback_epoch()?;
        Some(h.position().as_micros() as i64 - self.origin.as_micros() as i64)
    }

    fn share_clock(&mut self) {
        let clock = self.audio_clock_us();
        if let Some(sink) = self.sink.as_mut() {
            sink.set_clock(clock);
        }
        if let Some(c) = clock.filter(|c| *c < DRAINED_US) {
            self.position_us = c;
        }
    }

    fn route(&mut self, packet: Packet) -> Result<Option<Packet>, String> {
        if Some(packet.stream) == self.audio_stream {
            let Some(audio) = self.audio.as_mut() else {
                return Ok(None);
            };
            if !audio.has_room() {
                return Ok(Some(packet));
            }
            audio.push(&packet).map_err(|e| e.to_string())?;
            if !self.audio_started {
                self.audio_started = true;
                audio.start();
            }
            if self.sink.is_none() && self.audio_clock_us().is_none() {
                if let Some(p) = packet_us(&packet, self.audio_time_base, self.origin) {
                    self.position_us = p;
                }
            }
            return Ok(None);
        }
        let Some(sink) = self.sink.as_mut() else {
            return Ok(None);
        };
        if packet.stream != sink.stream() {
            return Ok(None);
        }
        match sink.offer(&packet)? {
            Offer::Taken { pts_us } => {
                self.position_us = pts_us;
                Ok(None)
            }
            Offer::Busy => Ok(Some(packet)),
            Offer::Skipped => Ok(None),
        }
    }

    fn end_of_stream(&mut self) -> Result<(), String> {
        self.demux_done = true;
        if let Some(sink) = self.sink.as_mut() {
            sink.finish()?;
        }
        if let Some(audio) = self.audio.as_mut() {
            audio.finish().map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn pump(&mut self) -> Result<(), String> {
        if self.paused {
            return Ok(());
        }
        self.share_clock();
        for _ in 0..PACKETS_PER_POLL {
            let backlog = self.sink.as_ref().map(|s| s.backlog()).unwrap_or(0);
            if self.demux_done || backlog > MAX_SINK_BACKLOG {
                break;
            }
            let next = match self.held.take() {
                Some(p) => p,
                None => match self.demux.try_read() {
                    None => break,
                    Some(Err(e)) => return Err(e.to_string()),
                    Some(Ok(None)) => {
                        self.end_of_stream()?;
                        break;
                    }
                    Some(Ok(Some(p))) => p,
                },
            };
            if let Some(back) = self.route(next)? {
                self.held = Some(back);
                break;
            }
        }
        self.share_clock();
        Ok(())
    }

    fn drain_sink(&mut self) -> Result<(), String> {
        let Some(sink) = self.sink.as_mut() else {
            return Ok(());
        };
        for e in sink.poll()? {
            match e {
                SinkEvent::Started => self
                    .events
                    .push_back(PacketEvent::Note("video started".into())),
                SinkEvent::FirstPresented { pts_us } => {
                    self.events.push_back(PacketEvent::Note(format!(
                        "video first presented at {pts_us} us"
                    )));
                    if !self.first_presented {
                        self.first_presented = true;
                        self.events
                            .push_back(PacketEvent::Position(secs_of(pts_us)));
                    }
                }
                SinkEvent::Ended => {
                    self.video_ended = true;
                    self.events
                        .push_back(PacketEvent::Note("video ended".into()));
                }
            }
        }
        Ok(())
    }

    pub fn poll(&mut self) -> Result<Vec<PacketEvent>, String> {
        if self.finished {
            return Ok(self.events.drain(..).collect());
        }
        self.pump()?;
        self.drain_sink()?;
        if self.first_presented && !self.paused {
            self.events
                .push_back(PacketEvent::Position(secs_of(self.position_us)));
        }
        if self.demux_done
            && !self.audio_ended
            && self.audio.as_ref().is_some_and(|a| a.is_drained())
        {
            self.audio_ended = true;
            self.events
                .push_back(PacketEvent::Note("audio ended".into()));
        }
        if self.demux_done && self.video_ended && self.audio_ended {
            self.finished = true;
            self.events.push_back(PacketEvent::Ended);
        }
        Ok(self.events.drain(..).collect())
    }

    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
        if let Some(a) = self.audio.as_mut().filter(|_| self.audio_started) {
            if paused {
                a.pause();
            } else {
                a.play();
            }
        }
        if let Some(s) = self.sink.as_mut() {
            s.set_paused(paused);
        }
    }

    pub fn seek(&mut self, secs: f64) -> Result<(), String> {
        let secs = match self.duration_secs() {
            d if d > 0.0 => secs.clamp(0.0, d),
            _ => secs.max(0.0),
        };
        let _ = self.demux.seek(Duration::from_secs_f64(secs) + self.origin);
        if let Some(sink) = self.sink.as_mut() {
            sink.reset()?;
        }
        if let Some(a) = self.audio.as_mut() {
            a.flush();
        }
        self.held = None;
        self.demux_done = false;
        self.finished = false;
        self.video_ended = self.sink.is_none();
        self.audio_ended = self.audio.is_none();
        self.first_presented = self.sink.is_none();
        self.position_us = (secs * 1_000_000.0) as i64;
        self.events.push_back(PacketEvent::Position(secs));
        self.events.push_back(PacketEvent::Note(format!(
            "seek to {secs:.1} s, decoders reset"
        )));
        Ok(())
    }

    pub fn switch_audio(&mut self, stream: usize, audio: PacketAudio) -> Result<(), String> {
        let active: Vec<usize> = self
            .sink
            .iter()
            .map(|s| s.stream())
            .chain([stream])
            .collect();
        let _ = self.demux.set_active_streams(&active);
        self.audio = Some(audio);
        self.audio_started = false;
        self.audio_stream = Some(stream);
        self.audio_time_base = self
            .info
            .streams
            .get(stream)
            .map(|s| s.time_base)
            .unwrap_or((1, 1));
        let at = self.position_secs();
        self.seek(at)
    }

    pub fn close(&mut self) {
        if let Some(s) = self.sink.as_mut() {
            s.close();
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::{AudioHandle, AudioSamples};
    use crate::media_backend::{
        AudioDecode, ContainerInfo, MediaError, NativeHandle, PacketPayload, Receive, StreamInfo,
        StreamKind,
    };
    use std::sync::{Arc, Mutex};

    struct Bytes;

    impl PacketPayload for Bytes {
        fn bytes(&self) -> &[u8] {
            &[1, 2, 3]
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
    }

    fn stream(index: usize, kind: StreamKind) -> StreamInfo {
        StreamInfo {
            index,
            kind,
            codec: "x".into(),
            extradata: Vec::new(),
            native: NativeHandle::default(),
            profile: None,
            bit_depth: None,
            language: None,
            title: None,
            default: true,
            forced: false,
            hearing_impaired: false,
            bitmap_subtitle: false,
            width: 0,
            height: 0,
            frame_rate: None,
            pixel_aspect_ratio: None,
            channels: 2,
            sample_rate: 48_000,
            bit_rate: 0,
            time_base: (1, 1_000_000),
            start_time: Some(Duration::ZERO),
        }
    }

    fn packet(stream: usize, pts: i64, key: bool) -> Packet {
        Packet {
            stream,
            pts: Some(pts),
            dts: Some(pts),
            duration: 0,
            keyframe: key,
            payload: Box::new(Bytes),
        }
    }

    struct Source {
        info: ContainerInfo,
        queue: VecDeque<(usize, i64, bool)>,
        count: usize,
        seeks: Arc<Mutex<Vec<Duration>>>,
        refuse_seek: bool,
    }

    fn script(start: i64, count: usize) -> VecDeque<(usize, i64, bool)> {
        (0..count)
            .flat_map(|i| {
                let pts = start + i as i64 * 40_000;
                [(0, pts, i == 0), (1, pts, true)]
            })
            .collect()
    }

    impl Demuxer for Source {
        fn info(&self) -> &ContainerInfo {
            &self.info
        }
        fn read(&mut self) -> Result<Option<Packet>, MediaError> {
            Ok(self.queue.pop_front().map(|(s, p, k)| packet(s, p, k)))
        }
        fn seek(&mut self, position: Duration) -> Result<(), MediaError> {
            if self.refuse_seek {
                return Err(MediaError::Unsupported("no seeking".into()));
            }
            self.seeks.lock().unwrap().push(position);
            self.queue = script(position.as_micros() as i64, self.count.min(5));
            Ok(())
        }
        fn set_active_streams(&mut self, _streams: &[usize]) -> Result<(), MediaError> {
            Ok(())
        }
    }

    fn source(count: usize) -> (Box<dyn Demuxer>, Arc<Mutex<Vec<Duration>>>) {
        let seeks = Arc::new(Mutex::new(Vec::new()));
        let info = ContainerInfo {
            duration: Some(Duration::from_secs(600)),
            streams: vec![stream(0, StreamKind::Video), stream(1, StreamKind::Audio)],
            ..ContainerInfo::default()
        };
        (
            Box::new(Source {
                info,
                queue: script(0, count),
                count,
                seeks: seeks.clone(),
                refuse_seek: false,
            }),
            seeks,
        )
    }

    #[derive(Default)]
    struct SinkLog {
        offered: Vec<i64>,
        clocks: Vec<Option<i64>>,
        resets: u32,
        finished: bool,
        paused: Vec<bool>,
        busy: bool,
        closed: bool,
        started: bool,
    }

    struct FakeSink(Arc<Mutex<SinkLog>>);

    impl PacketSink for FakeSink {
        fn stream(&self) -> usize {
            0
        }
        fn offer(&mut self, packet: &Packet) -> Result<Offer, String> {
            let mut l = self.0.lock().unwrap();
            if l.busy {
                return Ok(Offer::Busy);
            }
            let pts = packet.pts.unwrap();
            l.offered.push(pts);
            Ok(Offer::Taken { pts_us: pts })
        }
        fn set_clock(&mut self, clock_us: Option<i64>) {
            self.0.lock().unwrap().clocks.push(clock_us);
        }
        fn set_paused(&mut self, paused: bool) {
            self.0.lock().unwrap().paused.push(paused);
        }
        fn finish(&mut self) -> Result<(), String> {
            self.0.lock().unwrap().finished = true;
            Ok(())
        }
        fn reset(&mut self) -> Result<(), String> {
            let mut l = self.0.lock().unwrap();
            l.resets += 1;
            l.started = false;
            Ok(())
        }
        fn poll(&mut self) -> Result<Vec<SinkEvent>, String> {
            let mut l = self.0.lock().unwrap();
            let mut out = Vec::new();
            if !l.offered.is_empty() && !l.started {
                l.started = true;
                out.push(SinkEvent::Started);
                out.push(SinkEvent::FirstPresented {
                    pts_us: l.offered[0],
                });
            }
            if l.finished {
                out.push(SinkEvent::Ended);
                l.finished = false;
            }
            Ok(out)
        }
        fn close(&mut self) {
            self.0.lock().unwrap().closed = true;
        }
    }

    struct Tone;

    impl AudioDecode for Tone {
        fn send(&mut self, _p: &Packet) -> Result<(), MediaError> {
            Ok(())
        }
        fn drain(&mut self) {}
        fn receive(&mut self) -> Result<Receive<AudioSamples>, MediaError> {
            Ok(Receive::NeedInput)
        }
        fn flush(&mut self) {}
        fn set_output_rate(&mut self, _r: u32) {}
        fn set_output_channels(&mut self, _c: u16) {}
    }

    fn audio() -> PacketAudio {
        let (producer, _consumer) =
            crate::audio_ring_buffer::audio_ring_buffer(PacketAudio::ring_config());
        struct Null;
        impl crate::packet_audio::Transport for Null {
            fn play(&mut self) {}
            fn pause(&mut self) {}
        }
        PacketAudio::new(Box::new(Tone), producer, AudioHandle::new(), Box::new(Null))
    }

    fn run(p: &mut PacketPlayer<FakeSink>) -> Vec<PacketEvent> {
        let mut all = Vec::new();
        let until = std::time::Instant::now() + Duration::from_secs(5);
        while std::time::Instant::now() < until && !p.is_finished() {
            all.extend(p.poll().unwrap());
            std::thread::sleep(Duration::from_millis(2));
        }
        all
    }

    #[test]
    fn video_packets_reach_the_sink_in_order_and_the_player_ends_once_everything_ended() {
        let (d, _) = source(10);
        let log = Arc::new(Mutex::new(SinkLog::default()));
        let mut p = PacketPlayer::new(d, 0, Some(FakeSink(log.clone())), Some((1, audio())));
        let events = run(&mut p);
        let l = log.lock().unwrap();
        assert_eq!(l.offered.len(), 10);
        assert!(l.offered.windows(2).all(|w| w[0] < w[1]));
        assert!(
            matches!(events.last(), Some(PacketEvent::Ended)),
            "{events:?}"
        );
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, PacketEvent::Ended))
                .count(),
            1
        );
    }

    #[test]
    fn a_busy_sink_holds_one_packet_and_loses_none() {
        let (d, _) = source(6);
        let log = Arc::new(Mutex::new(SinkLog {
            busy: true,
            ..SinkLog::default()
        }));
        let mut p = PacketPlayer::new(d, 0, Some(FakeSink(log.clone())), None);
        for _ in 0..50 {
            let _ = p.poll();
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(log.lock().unwrap().offered.is_empty());
        log.lock().unwrap().busy = false;
        let _ = run(&mut p);
        assert_eq!(log.lock().unwrap().offered.len(), 6);
    }

    #[test]
    fn a_seek_flushes_the_sink_and_the_demuxer_and_starts_the_picture_again() {
        let (d, seeks) = source(100);
        let log = Arc::new(Mutex::new(SinkLog::default()));
        let mut p = PacketPlayer::new(d, 0, Some(FakeSink(log.clone())), None);
        for _ in 0..20 {
            let _ = p.poll();
            std::thread::sleep(Duration::from_millis(2));
        }
        p.seek(120.0).unwrap();
        let events = run(&mut p);
        assert_eq!(
            seeks.lock().unwrap().as_slice(),
            &[Duration::from_secs(120)]
        );
        assert_eq!(log.lock().unwrap().resets, 1);
        let notes: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                PacketEvent::Note(n) => Some(n.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            notes.contains(&"seek to 120.0 s, decoders reset"),
            "{notes:?}"
        );
        assert!(events
            .iter()
            .any(|e| matches!(e, PacketEvent::Position(s) if *s >= 120.0)));
    }

    #[test]
    fn pause_stops_the_pump_and_tells_the_sink_and_the_audio() {
        let (d, _) = source(50);
        let log = Arc::new(Mutex::new(SinkLog::default()));
        let mut p = PacketPlayer::new(d, 0, Some(FakeSink(log.clone())), Some((1, audio())));
        for _ in 0..5 {
            let _ = p.poll();
            std::thread::sleep(Duration::from_millis(2));
        }
        p.set_paused(true);
        let before = log.lock().unwrap().offered.len();
        for _ in 0..10 {
            let _ = p.poll();
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(log.lock().unwrap().offered.len(), before);
        assert_eq!(log.lock().unwrap().paused, vec![true]);
        assert!(p.is_paused());
    }

    #[test]
    fn audio_only_playback_has_no_sink_and_reports_a_position_from_the_audio_packets() {
        let (d, _) = source(10);
        let mut p: PacketPlayer<FakeSink> = PacketPlayer::new(d, 0, None, Some((1, audio())));
        let events = run(&mut p);
        assert!(events.iter().any(|e| matches!(e, PacketEvent::Position(_))));
        assert!(
            matches!(events.last(), Some(PacketEvent::Ended)),
            "{events:?}"
        );
    }

    #[test]
    fn a_start_offset_seeks_the_container_before_the_first_read() {
        let (d, seeks) = source(10);
        let log = Arc::new(Mutex::new(SinkLog::default()));
        let _p = PacketPlayer::new(d, 30, Some(FakeSink(log)), None);
        assert_eq!(seeks.lock().unwrap().as_slice(), &[Duration::from_secs(30)]);
    }

    #[test]
    fn a_start_offset_the_container_refuses_starts_at_zero_and_says_so() {
        let seeks = Arc::new(Mutex::new(Vec::new()));
        let d = Box::new(Source {
            info: ContainerInfo {
                duration: Some(Duration::from_secs(600)),
                streams: vec![stream(0, StreamKind::Video), stream(1, StreamKind::Audio)],
                ..ContainerInfo::default()
            },
            queue: script(0, 2),
            count: 2,
            seeks,
            refuse_seek: true,
        });
        let log = Arc::new(Mutex::new(SinkLog::default()));
        let mut p = PacketPlayer::new(d, 30, Some(FakeSink(log)), None);
        assert_eq!(p.position_secs(), 0.0);
        let events = p.poll().unwrap();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, PacketEvent::Note(n) if n.contains("start at 30 s refused"))),
            "{events:?}"
        );
    }

    #[cfg(any(
        target_os = "macos",
        target_os = "android",
        target_os = "windows",
        all(target_os = "linux", feature = "device-audio")
    ))]
    #[test]
    fn the_audio_clock_is_withheld_until_the_output_has_applied_a_seek() {
        let (producer, consumer) =
            crate::audio_ring_buffer::audio_ring_buffer(PacketAudio::ring_config());
        struct Null;
        impl crate::packet_audio::Transport for Null {
            fn play(&mut self) {}
            fn pause(&mut self) {}
        }
        struct Blocks(Arc<Mutex<VecDeque<i64>>>);
        impl AudioDecode for Blocks {
            fn send(&mut self, _p: &Packet) -> Result<(), MediaError> {
                Ok(())
            }
            fn drain(&mut self) {}
            fn receive(&mut self) -> Result<Receive<AudioSamples>, MediaError> {
                Ok(match self.0.lock().unwrap().pop_front() {
                    Some(secs) => Receive::Item(AudioSamples {
                        data: vec![0.1; 12_000 * 2],
                        sample_rate: 48_000,
                        channels: 2,
                        pts: Duration::from_secs(secs as u64),
                    }),
                    None => Receive::NeedInput,
                })
            }
            fn flush(&mut self) {}
            fn set_output_rate(&mut self, _r: u32) {}
            fn set_output_channels(&mut self, _c: u16) {}
        }
        let blocks = Arc::new(Mutex::new(VecDeque::from([0])));
        let handle = AudioHandle::new();
        let audio = PacketAudio::new(
            Box::new(Blocks(blocks.clone())),
            producer,
            handle.clone(),
            Box::new(Null),
        );
        let mut pump = crate::audio_pump::OutputPump::new(consumer, handle.clone(), 2);
        let (d, _) = source(0);
        let mut p: PacketPlayer<FakeSink> = PacketPlayer::new(d, 0, None, Some((1, audio)));
        p.route(packet(1, 0, true)).unwrap();
        pump.fill_with(&mut vec![0.0f32; 6_000 * 2], true, |s| s);
        assert_eq!(p.audio_clock_us(), Some(125_000));
        p.seek(100.0).unwrap();
        blocks.lock().unwrap().push_back(100);
        assert!(p.route(packet(1, 100_000_000, true)).unwrap().is_none());
        assert_eq!(p.audio_clock_us(), None);
        pump.fill_with(&mut [0.0f32; 2], true, |s| s);
        assert_eq!(p.audio_clock_us(), Some(100_000_000));
    }

    #[test]
    fn closing_the_player_closes_the_sink() {
        let (d, _) = source(2);
        let log = Arc::new(Mutex::new(SinkLog::default()));
        let mut p = PacketPlayer::new(d, 0, Some(FakeSink(log.clone())), None);
        p.close();
        assert!(log.lock().unwrap().closed);
    }
}
