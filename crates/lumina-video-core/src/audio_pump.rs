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
    underruns: u64,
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
            underruns: 0,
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
        if !any_valid_in_callback {
            if self.consumer.metrics().total_read > 0 {
                self.underruns += 1;
                self.handle.set_underruns(self.underruns);
            }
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
