use std::collections::VecDeque;
use std::time::Duration;

use crate::audio::{AudioHandle, AudioSamples};
use crate::audio_ring_buffer::{RingBufferMetrics, RingBufferProducer};

enum Trim {
    Keep,
    Drop,
    From(AudioSamples),
}

pub struct RingFeed {
    producer: RingBufferProducer,
    handle: AudioHandle,
    rate: u32,
    awaiting_first: bool,
    overflow_at_epoch: Option<u64>,
    expected_start: Option<Duration>,
    lead_remaining: usize,
    held: VecDeque<AudioSamples>,
    channels: usize,
}

impl RingFeed {
    pub fn new(producer: RingBufferProducer, handle: AudioHandle, rate: u32) -> RingFeed {
        RingFeed {
            producer,
            handle,
            rate,
            awaiting_first: true,
            overflow_at_epoch: None,
            expected_start: None,
            lead_remaining: 0,
            held: VecDeque::new(),
            channels: 2,
        }
    }

    pub fn expect_start(&mut self, start: Option<Duration>) {
        self.expected_start = start;
    }

    pub fn held_samples(&self) -> usize {
        self.held.iter().map(|b| b.data.len()).sum()
    }

    fn room(&self) -> usize {
        (self.producer.capacity() / 2).saturating_sub(self.producer.fill_level())
    }

    pub fn service(&mut self) {
        loop {
            let room = self.room();
            if room == 0 {
                break;
            }
            if self.lead_remaining > 0 {
                let channels = self.channels.max(1);
                let n = (room.min(self.lead_remaining) / channels).max(1) * channels;
                let n = n.min(self.lead_remaining);
                self.producer.write(&vec![0.0f32; n]);
                self.lead_remaining -= n;
            } else if let Some(block) = self.held.pop_front() {
                self.producer.write(&block.data);
            } else {
                break;
            }
        }
    }

    pub fn sink_consumed_nothing(&mut self) -> Option<String> {
        self.handle.playback_epoch()?;
        let m = self.producer.metrics();
        let baseline = *self.overflow_at_epoch.get_or_insert(m.overflow_count);
        (m.total_read == 0 && m.overflow_count > baseline).then(|| {
            format!(
                "the output took no audio while {} samples were offered past a full buffer",
                m.capacity_samples
            )
        })
    }

    pub fn handle(&self) -> &AudioHandle {
        &self.handle
    }

    pub fn producer(&self) -> &RingBufferProducer {
        &self.producer
    }

    pub fn awaiting_first(&self) -> bool {
        self.awaiting_first
    }

    pub fn mark_seeded(&mut self) {
        self.awaiting_first = false;
    }

    pub fn write(&mut self, samples: &AudioSamples) {
        let trimmed;
        let samples = match self.trim_before_start(samples) {
            Trim::Drop => return,
            Trim::Keep => samples,
            Trim::From(t) => {
                trimmed = t;
                &trimmed
            }
        };
        if self.awaiting_first {
            self.awaiting_first = false;
            self.channels = usize::from(samples.channels).max(1);
            self.handle
                .set_audio_format(self.rate, u32::from(samples.channels));
            let lead = self
                .expected_start
                .take()
                .and_then(|start| samples.pts.checked_sub(start))
                .filter(|lead| !lead.is_zero());
            match lead {
                Some(lead) => {
                    let frames = (lead.as_secs_f64() * f64::from(self.rate)).round() as usize;
                    self.lead_remaining = frames * self.channels;
                    self.handle.set_audio_lead(lead);
                    self.handle
                        .set_audio_base_pts(samples.pts.saturating_sub(lead));
                }
                None => self.handle.set_audio_base_pts(samples.pts),
            }
        }
        if self.lead_remaining > 0 || !self.held.is_empty() {
            self.held.push_back(samples.clone());
            self.service();
        } else {
            self.producer.write(&samples.data);
        }
    }

    fn trim_before_start(&self, samples: &AudioSamples) -> Trim {
        let Some(start) = self.expected_start.filter(|_| self.awaiting_first) else {
            return Trim::Keep;
        };
        let Some(early) = start.checked_sub(samples.pts).filter(|d| !d.is_zero()) else {
            return Trim::Keep;
        };
        let channels = usize::from(samples.channels).max(1);
        let rate = f64::from(samples.sample_rate.max(1));
        let skip = (early.as_secs_f64() * rate).round() as usize * channels;
        if skip >= samples.data.len() {
            return Trim::Drop;
        }
        Trim::From(AudioSamples {
            data: samples
                .data
                .get(skip..)
                .map(<[f32]>::to_vec)
                .unwrap_or_default(),
            sample_rate: samples.sample_rate,
            channels: samples.channels,
            pts: start,
        })
    }

    pub fn flush(&mut self) {
        self.producer.request_flush();
        self.awaiting_first = true;
        self.overflow_at_epoch = None;
        self.expected_start = None;
        self.lead_remaining = 0;
        self.handle.set_audio_lead(Duration::ZERO);
        self.held.clear();
    }

    pub fn finish(&self) {
        self.producer.release_prefill();
    }

    pub fn set_speed(&self, speed: f32) -> u32 {
        let rate = (self.rate as f32 / speed).round().max(1.0) as u32;
        if !self.producer.queue_rate(speed) {
            self.handle.set_speed(speed);
        }
        rate
    }

    pub fn pending_samples(&self) -> usize {
        self.lead_remaining + self.held_samples()
    }

    pub fn fill_level(&self) -> usize {
        self.producer.fill_level()
    }

    pub fn capacity(&self) -> usize {
        self.producer.capacity()
    }

    pub fn metrics(&self) -> RingBufferMetrics {
        self.producer.metrics()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_ring_buffer::{audio_ring_buffer, RingBufferConfig};
    use std::time::Duration;

    fn feed() -> RingFeed {
        let (producer, _consumer) = audio_ring_buffer(RingBufferConfig {
            capacity_samples: 1 << 12,
            prefill_samples: 0,
        });
        RingFeed::new(producer, AudioHandle::new(), 48_000)
    }

    fn block(pts: Duration, frames: usize) -> AudioSamples {
        AudioSamples {
            data: vec![0.5; frames * 2],
            sample_rate: 48_000,
            channels: 2,
            pts,
        }
    }

    #[test]
    fn a_sink_that_takes_nothing_is_reported_once_the_buffer_overflows() {
        let (producer, _consumer) = audio_ring_buffer(RingBufferConfig {
            capacity_samples: 1 << 10,
            prefill_samples: 0,
        });
        let handle = AudioHandle::new();
        let mut f = RingFeed::new(producer, handle.clone(), 48_000);
        handle.start_playback_epoch();
        f.write(&block(Duration::from_secs(5), 100));
        assert_eq!(f.sink_consumed_nothing(), None);
        for _ in 0..40 {
            f.write(&block(Duration::from_secs(5), 100));
        }
        assert!(f.sink_consumed_nothing().is_some());
    }

    #[test]
    fn a_sink_that_is_reading_is_never_reported() {
        use crate::audio_ring_buffer::ReadSample;
        let (producer, mut consumer) = audio_ring_buffer(RingBufferConfig {
            capacity_samples: 1 << 10,
            prefill_samples: 0,
        });
        let handle = AudioHandle::new();
        let mut f = RingFeed::new(producer, handle.clone(), 48_000);
        handle.start_playback_epoch();
        f.write(&block(Duration::from_secs(5), 100));
        assert!(matches!(consumer.read_sample(), ReadSample::Sample(_)));
        for _ in 0..40 {
            f.write(&block(Duration::from_secs(5), 100));
        }
        assert_eq!(f.sink_consumed_nothing(), None);
    }

    #[test]
    fn the_first_block_after_open_and_after_a_flush_seeds_the_clock() {
        let mut f = feed();
        f.write(&block(Duration::from_secs(5), 100));
        assert_eq!(f.handle().audio_base_pts(), Some(Duration::from_secs(5)));
        f.write(&block(Duration::from_secs(6), 100));
        assert_eq!(f.handle().audio_base_pts(), Some(Duration::from_secs(5)));
        assert_eq!(f.fill_level(), 400);
        f.flush();
        assert!(f.awaiting_first());
        f.write(&block(Duration::from_secs(9), 10));
        assert_eq!(f.handle().audio_base_pts(), Some(Duration::from_secs(9)));
    }

    #[test]
    fn audio_that_starts_before_the_seek_target_is_trimmed_to_the_target() {
        let mut f = feed();
        f.expect_start(Some(Duration::from_millis(4_492_000)));
        f.write(&block(Duration::from_millis(4_491_328), 48_000 / 10));
        assert!(f.awaiting_first());
        assert_eq!(f.fill_level(), 0);
        f.write(&block(Duration::from_millis(4_491_990), 960));
        assert_eq!(
            f.handle().audio_base_pts(),
            Some(Duration::from_millis(4_492_000))
        );
        assert_eq!(f.fill_level(), 480 * 2);
    }

    #[test]
    fn the_end_of_input_plays_a_tail_shorter_than_the_prefill() {
        use crate::audio_ring_buffer::ReadSample;
        let (producer, mut consumer) = audio_ring_buffer(RingBufferConfig {
            capacity_samples: 1 << 12,
            prefill_samples: 1000,
        });
        let mut f = RingFeed::new(producer, AudioHandle::new(), 48_000);
        f.flush();
        assert_eq!(consumer.read_sample(), ReadSample::Flushed);
        f.write(&block(Duration::from_secs(59), 10));
        assert_eq!(consumer.read_sample(), ReadSample::Empty);
        f.finish();
        let mut got = 0;
        while let ReadSample::Sample(_) = consumer.read_sample() {
            got += 1;
        }
        assert_eq!(got, 20);
        f.flush();
        assert_eq!(consumer.read_sample(), ReadSample::Flushed);
        f.write(&block(Duration::ZERO, 10));
        assert_eq!(consumer.read_sample(), ReadSample::Empty);
    }

    #[test]
    fn a_speed_change_returns_the_decoder_rate_and_moves_the_clock_at_the_boundary() {
        let f = feed();
        assert_eq!(f.set_speed(2.0), 24_000);
        assert_eq!(f.set_speed(0.5), 96_000);
    }
}
