use std::time::Duration;

use crate::audio::AudioHandle;
use crate::audio_ring_buffer::{RingBufferConfig, RingBufferProducer};
use crate::media_backend::{AudioDecode, MediaError, Packet, Receive};
use crate::ring_feed::RingFeed;

pub const OUTPUT_RATE: u32 = 48_000;
pub const OUTPUT_CHANNELS: u16 = 2;

pub trait Transport: Send {
    fn play(&mut self);
    fn pause(&mut self);
    fn flush(&mut self) {}
    fn tune(&mut self, _refill_gap: Option<crate::audio_buffer::RefillGap>) {}
}

#[cfg(any(
    all(target_os = "linux", feature = "device-audio"),
    target_os = "macos",
    target_os = "windows",
    target_os = "android"
))]
impl Transport for crate::audio::AudioPlayer {
    fn play(&mut self) {
        crate::audio::AudioPlayer::play(self)
    }

    fn pause(&mut self) {
        crate::audio::AudioPlayer::pause(self)
    }

    fn tune(&mut self, refill_gap: Option<crate::audio_buffer::RefillGap>) {
        crate::audio::AudioPlayer::tune(self, refill_gap);
    }
}

pub struct PacketAudio {
    decoder: Box<dyn AudioDecode>,
    feed: RingFeed,
    transport: Box<dyn Transport>,
    ended: bool,
    refills: crate::audio_buffer::GapTracker,
    began: std::time::Instant,
}

impl PacketAudio {
    pub fn new(
        decoder: Box<dyn AudioDecode>,
        producer: RingBufferProducer,
        handle: AudioHandle,
        transport: Box<dyn Transport>,
    ) -> PacketAudio {
        handle.set_available(true);
        PacketAudio {
            decoder,
            feed: RingFeed::new(producer, handle, OUTPUT_RATE),
            transport,
            ended: false,
            refills: crate::audio_buffer::GapTracker::default(),
            began: std::time::Instant::now(),
        }
    }

    pub fn ring_config() -> RingBufferConfig {
        RingBufferConfig::for_vod(OUTPUT_RATE, OUTPUT_CHANNELS)
    }

    #[cfg(all(target_os = "linux", feature = "device-audio"))]
    pub fn open_device(
        decoder: Box<dyn AudioDecode>,
        handle: AudioHandle,
        policy: &crate::audio_buffer::AudioBufferPolicy,
    ) -> Result<PacketAudio, String> {
        let (player, producer) = crate::audio::AudioPlayer::new_ring_buffer_with_channels(
            Self::ring_config(),
            Some(handle.clone()),
            Some(OUTPUT_RATE),
            OUTPUT_CHANNELS,
            policy,
        )?;
        Ok(PacketAudio::new(
            decoder,
            producer,
            handle,
            Box::new(player),
        ))
    }

    pub fn handle(&self) -> &AudioHandle {
        self.feed.handle()
    }

    pub fn has_room(&self) -> bool {
        self.feed.fill_level() + self.feed.pending_samples() < self.feed.capacity() / 2
    }

    pub fn expect_start(&mut self, start: Option<Duration>) {
        self.feed.expect_start(start);
    }

    pub fn service(&mut self) {
        self.feed.service();
    }

    pub fn fill_level(&self) -> usize {
        self.feed.fill_level()
    }

    pub fn capacity(&self) -> usize {
        self.feed.capacity()
    }

    pub fn start(&mut self) {
        self.feed.handle().start_playback_epoch();
        self.transport.play();
    }

    pub fn play(&mut self) {
        self.transport.play();
    }

    pub fn tune(&mut self) {
        let gap = self.refills.measured();
        self.transport.tune(gap);
    }

    pub fn pause(&mut self) {
        self.transport.pause();
    }

    pub fn push(&mut self, packet: &Packet) -> Result<(), MediaError> {
        self.ended = false;
        if let Err(e) = self.decoder.send(packet) {
            tracing::debug!("audio packet rejected: {e}");
        }
        self.drain_decoder()
    }

    fn drain_decoder(&mut self) -> Result<(), MediaError> {
        loop {
            match self.decoder.receive()? {
                Receive::Item(samples) => {
                    self.refills.note(self.began.elapsed());
                    self.feed.write(&samples)
                }
                Receive::NeedInput | Receive::Finished => return Ok(()),
            }
        }
    }

    pub fn finish(&mut self) -> Result<(), MediaError> {
        self.decoder.drain();
        self.drain_decoder()?;
        self.feed.finish();
        self.ended = true;
        Ok(())
    }

    pub fn is_drained(&self) -> bool {
        self.ended && self.feed.fill_level() == 0 && self.feed.pending_samples() == 0
    }

    pub fn flush(&mut self) {
        self.feed.flush();
        self.decoder.flush();
        self.transport.flush();
        self.ended = false;
    }

    pub fn set_speed(&mut self, speed: f32) {
        self.decoder.set_output_rate(self.feed.set_speed(speed));
    }

    pub fn position(&self) -> Duration {
        self.feed.handle().position()
    }

    pub fn clock_ready(&self) -> bool {
        self.feed.producer().flush_applied()
    }

    pub fn metrics(&self) -> crate::audio_ring_buffer::RingBufferMetrics {
        self.feed.metrics()
    }

    #[cfg(any(
        all(target_os = "linux", feature = "device-audio"),
        target_os = "macos",
        target_os = "windows",
        target_os = "android"
    ))]
    pub fn open_null(
        decoder: Box<dyn AudioDecode>,
        handle: AudioHandle,
        speed: f32,
    ) -> PacketAudio {
        let (producer, consumer) = crate::audio_ring_buffer::audio_ring_buffer(Self::ring_config());
        let output = NullOutput::spawn(consumer, handle.clone(), speed);
        PacketAudio::new(decoder, producer, handle, Box::new(output))
    }
}

#[cfg(any(
    all(target_os = "linux", feature = "device-audio"),
    target_os = "macos",
    target_os = "windows",
    target_os = "android"
))]
pub(crate) struct NullOutput {
    playing: std::sync::Arc<std::sync::atomic::AtomicBool>,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

#[cfg(any(
    all(target_os = "linux", feature = "device-audio"),
    target_os = "macos",
    target_os = "windows",
    target_os = "android"
))]
impl NullOutput {
    const TICK: Duration = Duration::from_millis(5);

    pub(crate) fn spawn(
        consumer: crate::audio_ring_buffer::RingBufferConsumer,
        handle: AudioHandle,
        speed: f32,
    ) -> NullOutput {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        let playing = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let (p, s) = (playing.clone(), stop.clone());
        let per_sec = f64::from(OUTPUT_RATE) * f64::from(speed.max(0.01));
        let _ = std::thread::Builder::new()
            .name("lumina-null-audio".into())
            .spawn(move || {
                let mut pump = crate::audio_pump::OutputPump::new(
                    consumer,
                    handle,
                    usize::from(OUTPUT_CHANNELS),
                );
                let mut last = std::time::Instant::now();
                let mut owed = 0.0f64;
                let mut buffer = Vec::new();
                while !s.load(Ordering::Acquire) {
                    std::thread::sleep(Self::TICK);
                    let now = std::time::Instant::now();
                    owed += now.duration_since(last).as_secs_f64() * per_sec;
                    last = now;
                    let frames = owed.floor() as usize;
                    owed -= frames as f64;
                    buffer.resize(frames * usize::from(OUTPUT_CHANNELS), 0.0f32);
                    pump.fill_with(&mut buffer, p.load(Ordering::Acquire), |v| v);
                }
            });
        NullOutput { playing, stop }
    }
}

#[cfg(any(
    all(target_os = "linux", feature = "device-audio"),
    target_os = "macos",
    target_os = "windows",
    target_os = "android"
))]
impl Transport for NullOutput {
    fn play(&mut self) {
        self.playing
            .store(true, std::sync::atomic::Ordering::Release);
    }

    fn pause(&mut self) {
        self.playing
            .store(false, std::sync::atomic::Ordering::Release);
    }
}

#[cfg(any(
    all(target_os = "linux", feature = "device-audio"),
    target_os = "macos",
    target_os = "windows",
    target_os = "android"
))]
impl Drop for NullOutput {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::AudioSamples;
    use crate::audio_ring_buffer::{audio_ring_buffer, ReadSample};
    use crate::media_backend::PacketPayload;
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};

    struct Bytes;

    impl PacketPayload for Bytes {
        fn bytes(&self) -> &[u8] {
            &[]
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
    }

    fn packet() -> Packet {
        Packet {
            stream: 1,
            pts: Some(0),
            dts: None,
            duration: 0,
            keyframe: true,
            payload: Box::new(Bytes),
        }
    }

    struct Block {
        pts: Duration,
        frames: usize,
    }

    struct Fake {
        blocks: Arc<Mutex<VecDeque<Block>>>,
        flushes: Arc<Mutex<u32>>,
    }

    impl AudioDecode for Fake {
        fn send(&mut self, _packet: &Packet) -> Result<(), MediaError> {
            Ok(())
        }
        fn drain(&mut self) {}
        fn receive(&mut self) -> Result<Receive<AudioSamples>, MediaError> {
            Ok(match self.blocks.lock().unwrap().pop_front() {
                Some(b) => Receive::Item(AudioSamples {
                    data: vec![0.25; b.frames * 2],
                    sample_rate: OUTPUT_RATE,
                    channels: 2,
                    pts: b.pts,
                }),
                None => Receive::NeedInput,
            })
        }
        fn flush(&mut self) {
            *self.flushes.lock().unwrap() += 1;
        }
        fn set_output_rate(&mut self, _sample_rate: u32) {}
        fn set_output_channels(&mut self, _channels: u16) {}
    }

    #[derive(Default)]
    struct Log(Arc<Mutex<Vec<&'static str>>>);

    impl Transport for Log {
        fn play(&mut self) {
            self.0.lock().unwrap().push("play");
        }
        fn pause(&mut self) {
            self.0.lock().unwrap().push("pause");
        }
        fn flush(&mut self) {
            self.0.lock().unwrap().push("flush");
        }
    }

    fn audio(blocks: Vec<Block>) -> (PacketAudio, Rig) {
        let (producer, _consumer) = audio_ring_buffer(PacketAudio::ring_config());
        let log = Log::default();
        let rig = Rig {
            log: log.0.clone(),
            flushes: Arc::new(Mutex::new(0)),
            blocks: Arc::new(Mutex::new(blocks.into())),
        };
        let decoder = Fake {
            blocks: rig.blocks.clone(),
            flushes: rig.flushes.clone(),
        };
        let a = PacketAudio::new(
            Box::new(decoder),
            producer,
            AudioHandle::new(),
            Box::new(log),
        );
        (a, rig)
    }

    struct Rig {
        log: Arc<Mutex<Vec<&'static str>>>,
        flushes: Arc<Mutex<u32>>,
        blocks: Arc<Mutex<VecDeque<Block>>>,
    }

    #[test]
    fn the_first_samples_set_the_clock_base_and_every_block_reaches_the_ring() {
        let (mut a, _) = audio(vec![
            Block {
                pts: Duration::from_millis(1500),
                frames: 1024,
            },
            Block {
                pts: Duration::from_millis(1521),
                frames: 1024,
            },
        ]);
        a.push(&packet()).unwrap();
        assert_eq!(
            a.handle().audio_base_pts(),
            Some(Duration::from_millis(1500))
        );
        assert_eq!(a.fill_level(), 2048 * 2);
        assert!(a.has_room());
    }

    #[test]
    fn a_flush_resets_the_ring_the_decoder_the_device_and_the_clock_base() {
        let (mut a, rig) = audio(vec![Block {
            pts: Duration::from_secs(5),
            frames: 512,
        }]);
        a.push(&packet()).unwrap();
        a.flush();
        assert_eq!(*rig.flushes.lock().unwrap(), 1);
        assert_eq!(*rig.log.lock().unwrap(), vec!["flush"]);
        assert_eq!(a.handle().audio_base_pts(), Some(Duration::from_secs(5)));
        rig.blocks.lock().unwrap().push_back(Block {
            pts: Duration::from_secs(9),
            frames: 8,
        });
        a.push(&packet()).unwrap();
        assert_eq!(a.handle().audio_base_pts(), Some(Duration::from_secs(9)));
    }

    #[test]
    fn start_opens_the_playback_epoch_and_pause_stops_the_device() {
        let (mut a, rig) = audio(Vec::new());
        assert!(a.handle().playback_epoch().is_none());
        a.start();
        assert!(a.handle().playback_epoch().is_some());
        a.pause();
        a.play();
        assert_eq!(*rig.log.lock().unwrap(), vec!["play", "pause", "play"]);
    }

    #[test]
    fn the_ring_stops_asking_for_packets_when_half_full_and_is_drained_after_the_end() {
        let (mut a, _) = audio(vec![Block {
            pts: Duration::ZERO,
            frames: 30_000,
        }]);
        assert!(a.has_room());
        a.push(&packet()).unwrap();
        assert!(!a.has_room());
        assert!(!a.is_drained());
        let (mut empty, _) = audio(Vec::new());
        empty.finish().unwrap();
        assert!(empty.is_drained());
    }

    #[cfg(any(
        all(target_os = "linux", feature = "device-audio"),
        target_os = "macos",
        target_os = "windows",
        target_os = "android"
    ))]
    #[test]
    fn the_null_output_plays_the_ring_at_the_output_rate_and_moves_the_clock() {
        let decoder = Fake {
            blocks: Arc::new(Mutex::new(
                vec![Block {
                    pts: Duration::from_secs(3),
                    frames: 48_000,
                }]
                .into(),
            )),
            flushes: Arc::new(Mutex::new(0)),
        };
        let mut a = PacketAudio::open_null(Box::new(decoder), AudioHandle::new(), 1.0);
        a.push(&packet()).unwrap();
        a.start();
        std::thread::sleep(Duration::from_millis(300));
        let at = a.position();
        assert!(
            at > Duration::from_millis(3150) && at < Duration::from_millis(3600),
            "{at:?}"
        );
        a.pause();
        std::thread::sleep(Duration::from_millis(50));
        let paused = a.position();
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(a.position(), paused);
        assert!(a.metrics().total_read > 0);
    }

    #[test]
    fn a_tail_shorter_than_the_prefill_still_plays_out_after_finish() {
        let (producer, mut consumer) = audio_ring_buffer(PacketAudio::ring_config());
        let decoder = Fake {
            blocks: Arc::new(Mutex::new(
                vec![Block {
                    pts: Duration::from_secs(59),
                    frames: 100,
                }]
                .into(),
            )),
            flushes: Arc::new(Mutex::new(0)),
        };
        let mut a = PacketAudio::new(
            Box::new(decoder),
            producer,
            AudioHandle::new(),
            Box::new(Log::default()),
        );
        a.flush();
        assert_eq!(consumer.read_sample(), ReadSample::Flushed);
        a.push(&packet()).unwrap();
        a.finish().unwrap();
        let mut got = 0;
        while let ReadSample::Sample(_) = consumer.read_sample() {
            got += 1;
        }
        assert_eq!(got, 200);
        assert!(a.is_drained());
    }

    #[test]
    fn whole_blocks_come_out_of_the_ring_in_order() {
        let (producer, mut consumer) = audio_ring_buffer(RingBufferConfig {
            capacity_samples: 4096,
            prefill_samples: 0,
        });
        let decoder = Fake {
            blocks: Arc::new(Mutex::new(
                vec![Block {
                    pts: Duration::ZERO,
                    frames: 4,
                }]
                .into(),
            )),
            flushes: Arc::new(Mutex::new(0)),
        };
        let mut a = PacketAudio::new(
            Box::new(decoder),
            producer,
            AudioHandle::new(),
            Box::new(Log::default()),
        );
        a.push(&packet()).unwrap();
        let mut got = 0;
        while let ReadSample::Sample(s) = consumer.read_sample() {
            assert_eq!(s, 0.25);
            got += 1;
        }
        assert_eq!(got, 8);
    }
}
