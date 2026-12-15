use crate::audio::{fill_interleaved, AudioHandle};
use crate::audio_ring_buffer::{ReadSample, RingBufferConsumer};

const FLUSH_SAMPLES: u64 = 256;
const STALL_CALLBACK_THRESHOLD: u32 = 3;

pub(crate) struct OutputPump {
    consumer: RingBufferConsumer,
    handle: AudioHandle,
    pending: u64,
    consumed: u64,
    reported: u64,
    device_delay_samples: u64,
    output_channels: usize,
    empty_callback_count: u32,
}

impl OutputPump {
    pub(crate) fn new(
        consumer: RingBufferConsumer,
        handle: AudioHandle,
        output_channels: usize,
    ) -> Self {
        Self {
            consumer,
            handle,
            pending: 0,
            consumed: 0,
            reported: 0,
            device_delay_samples: 0,
            output_channels: output_channels.max(1),
            empty_callback_count: 0,
        }
    }

    pub(crate) fn set_device_delay(&mut self, delay: std::time::Duration, samples: u64) {
        self.device_delay_samples = samples;
        self.handle.set_output_delay(delay);
    }

    fn flush_pending(&mut self) {
        if self.pending > 0 {
            self.consumed += self.pending;
            self.pending = 0;
        }
        let audible = self.consumed.saturating_sub(self.device_delay_samples);
        if audible > self.reported {
            self.handle.add_samples_played(audible - self.reported);
            self.reported = audible;
        }
    }

    fn apply_due_rate_changes(&mut self) {
        while let Some(speed) = self.consumer.take_due_rate() {
            self.flush_pending();
            self.handle.set_speed(speed);
        }
    }

    pub(crate) fn fill_with<T: Copy>(
        &mut self,
        data: &mut [T],
        playing: bool,
        convert: impl Fn(f32) -> T,
    ) {
        let zero = convert(0.0f32);
        self.handle
            .note_callback_frames(data.len() / self.output_channels);
        if !playing {
            data.fill(zero);
            return;
        }

        if self.handle.playback_epoch().is_none() {
            data.fill(zero);
            return;
        }

        let vol = self.handle.effective_volume();
        let source_wide = self.handle.channels() as usize;
        self.consumer.set_frame_channels(source_wide);
        if source_wide > 2 && source_wide == self.output_channels {
            let channels = self.output_channels;
            let mut any_valid = false;
            for frame in data.chunks_mut(channels) {
                self.apply_due_rate_changes();
                any_valid |= fill_interleaved(
                    frame,
                    channels,
                    |s| convert(s * vol),
                    || self.read_source_sample(),
                );
            }
            self.flush_pending();
            self.track_stall(any_valid);
            return;
        }
        let source_channels = self.handle.channels().clamp(1, 2) as usize;
        let output_channels = self.output_channels;
        let mut any_valid_in_callback = false;

        for frame in data.chunks_mut(output_channels) {
            self.apply_due_rate_changes();
            let (left, right, valid) = if source_channels == 1 {
                match self.read_source_sample() {
                    Some(mono) => (mono, mono, true),
                    None => (0.0, 0.0, false),
                }
            } else {
                let left = self.read_source_sample();
                let right = left.and_then(|_| self.read_source_sample());
                match (left, right) {
                    (Some(l), Some(r)) => (l, r, true),
                    _ => (0.0, 0.0, false),
                }
            };

            if valid {
                any_valid_in_callback = true;
            }

            if !valid {
                for sample in frame.iter_mut() {
                    *sample = zero;
                }
            } else if output_channels == 1 {
                let mono = if source_channels == 1 {
                    left
                } else {
                    (left + right) * 0.5
                };
                if let Some(s) = frame.get_mut(0) {
                    *s = convert(mono * vol);
                }
            } else {
                if let Some(s) = frame.get_mut(0) {
                    *s = convert(left * vol);
                }
                if let Some(s) = frame.get_mut(1) {
                    *s = convert(right * vol);
                }
            }

            if self.pending >= FLUSH_SAMPLES {
                self.flush_pending();
            }
        }
        self.flush_pending();
        self.track_stall(any_valid_in_callback);
    }

    fn track_stall(&mut self, any_valid_in_callback: bool) {
        self.handle
            .set_underruns(self.consumer.metrics().stall_count);
        if !any_valid_in_callback {
            self.empty_callback_count = self.empty_callback_count.saturating_add(1);
            if self.empty_callback_count >= STALL_CALLBACK_THRESHOLD {
                self.handle.set_audio_stalled(true);
            }
        } else {
            if self.empty_callback_count >= STALL_CALLBACK_THRESHOLD {
                self.handle.set_audio_stalled(false);
            }
            self.empty_callback_count = 0;
        }
    }

    #[inline]
    fn read_source_sample(&mut self) -> Option<f32> {
        match self.consumer.read_sample() {
            ReadSample::Sample(s) => {
                self.pending += 1;
                Some(s)
            }
            ReadSample::Flushed => {
                self.pending = 0;
                self.consumed = 0;
                self.reported = 0;
                self.handle.reset_samples_played();
                self.consumer.acknowledge_flush();
                None
            }
            ReadSample::Empty => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::WallClock;
    use crate::audio_ring_buffer::{audio_ring_buffer, RingBufferConfig, RingBufferProducer};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    const RATE: u64 = 48_000;
    const CHANNELS: u64 = 2;

    struct FakeWall(AtomicU64);

    impl FakeWall {
        fn advance(&self, us: u64) {
            self.0.fetch_add(us, Ordering::Relaxed);
        }
    }

    impl WallClock for FakeWall {
        fn now_us(&self) -> u64 {
            self.0.load(Ordering::Relaxed)
        }
    }

    struct Rig {
        wall: Arc<FakeWall>,
        handle: AudioHandle,
        pump: OutputPump,
        producer: RingBufferProducer,
        started_us: u64,
    }

    impl Rig {
        fn new() -> Self {
            let wall = Arc::new(FakeWall(AtomicU64::new(1_000_000)));
            let handle = AudioHandle::with_wall_clock(wall.clone());
            handle.set_audio_format(RATE as u32, CHANNELS as u32);
            handle.set_audio_base_pts(Duration::ZERO);
            handle.bound_to_wall_clock();
            let (producer, consumer) = audio_ring_buffer(RingBufferConfig {
                capacity_samples: 1 << 20,
                prefill_samples: 2,
            });
            let pump = OutputPump::new(consumer, handle.clone(), 2);
            handle.start_playback_epoch();
            let started_us = wall.0.load(Ordering::Relaxed);
            Self {
                wall,
                handle,
                pump,
                producer,
                started_us,
            }
        }

        fn feed_ms(&self, ms: u64) {
            let samples = (RATE * CHANNELS * ms / 1000) as usize;
            self.producer.write(&vec![0.25f32; samples]);
        }

        fn callback_ms(&mut self, ms: u64) {
            let samples = (RATE * CHANNELS * ms / 1000) as usize;
            self.pump.fill_with(&mut vec![0.0f32; samples], true, |s| s);
        }

        fn wall_elapsed(&self) -> Duration {
            Duration::from_micros(self.wall.0.load(Ordering::Relaxed) - self.started_us)
        }

        fn tolerance(&self) -> Duration {
            self.handle.clock_tolerance()
        }
    }

    #[test]
    fn a_sink_that_consumes_in_bursts_never_moves_the_clock_faster_than_wall_time() {
        let mut rig = Rig::new();
        rig.pump.set_device_delay(Duration::from_millis(14), 14 * 96);
        for second in 0..120u64 {
            rig.feed_ms(6_000);
            for _ in 0..600 {
                rig.callback_ms(10);
            }
            rig.wall.advance(1_000_000);
            let position = rig.handle.position();
            let wall = rig.wall_elapsed();
            assert!(
                position <= wall + rig.tolerance(),
                "after {second} s of wall time the clock reads {position:?} against {wall:?}"
            );
        }
        assert!(rig.tolerance() <= Duration::from_millis(40));
    }

    #[test]
    fn a_legitimately_large_callback_is_inside_the_derived_tolerance() {
        let mut rig = Rig::new();
        rig.feed_ms(1_000);
        rig.callback_ms(100);
        let position = rig.handle.position();
        assert_eq!(position, Duration::from_millis(100));
        assert!(rig.tolerance() >= Duration::from_millis(200));
    }

    #[test]
    fn a_sink_that_underruns_every_callback_counts_events_and_not_samples() {
        let mut rig = Rig::new();
        let callbacks = 3_000u64;
        for _ in 0..callbacks {
            rig.feed_ms(2);
            rig.callback_ms(10);
            rig.wall.advance(10_000);
        }
        let position = rig.handle.position();
        let wall = rig.wall_elapsed();
        assert!(position <= wall + rig.tolerance(), "{position:?} against {wall:?}");
        assert_eq!(rig.pump.consumer.metrics().stall_count, callbacks);
        assert_eq!(rig.handle.underruns(), callbacks);
    }

    #[test]
    fn a_long_dry_spell_is_one_underrun_however_many_callbacks_it_lasts() {
        let mut rig = Rig::new();
        rig.feed_ms(20);
        rig.callback_ms(40);
        for _ in 0..500 {
            rig.callback_ms(10);
            rig.wall.advance(10_000);
        }
        assert_eq!(rig.pump.consumer.metrics().stall_count, 1);
        assert_eq!(rig.handle.underruns(), 1);
    }
}
