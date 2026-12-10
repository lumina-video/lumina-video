use std::time::Duration;

use crate::media_info::Variant;

const BLOCKED_READ: Duration = Duration::from_millis(4);
const EWMA_WEIGHT: f64 = 0.5;
const DOWN_HEADROOM: f64 = 1.15;
const FAST_HEADROOM: f64 = 2.0;
const UP_MARGIN: f64 = 0.5;
const MIN_SAMPLE_BYTES: usize = 8 * 1024;
const MAX_WINDOW: Duration = Duration::from_millis(1500);
const PROBE_SECONDS_BASE: f64 = 4.0;
const PROBE_SECONDS_MAX: f64 = 64.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbrDecision {
    Stay,
    Switch(usize),
}

#[derive(Debug, Clone)]
pub struct AbrController {
    bitrates: Vec<u64>,
    current: usize,
    estimate_bps: Option<f64>,
    window_bytes: usize,
    window_time: Duration,
    unblocked_bytes: u64,
    probe_seconds: f64,
    probing: bool,
}

impl AbrController {
    pub fn new(variants: &[Variant]) -> Option<Self> {
        if variants.len() < 2 || variants.iter().any(|v| v.bitrate == 0) {
            return None;
        }
        let bitrates: Vec<u64> = variants.iter().map(|v| v.bitrate).collect();
        let lowest = bitrates
            .iter()
            .enumerate()
            .min_by_key(|(_, b)| **b)
            .map(|(i, _)| i)
            .unwrap_or(0);
        Some(Self {
            bitrates,
            current: lowest,
            estimate_bps: None,
            window_bytes: 0,
            window_time: Duration::ZERO,
            unblocked_bytes: 0,
            probe_seconds: PROBE_SECONDS_BASE,
            probing: false,
        })
    }

    pub fn current(&self) -> usize {
        self.current
    }

    pub fn estimate_bps(&self) -> Option<f64> {
        self.estimate_bps
    }

    pub fn probe_seconds(&self) -> f64 {
        self.probe_seconds
    }

    pub fn pin(&mut self, index: usize) {
        if index < self.bitrates.len() {
            self.current = index;
            self.reset_window();
            self.probing = false;
        }
    }

    fn reset_window(&mut self) {
        self.window_bytes = 0;
        self.window_time = Duration::ZERO;
        self.unblocked_bytes = 0;
    }

    fn rate_of(&self, index: usize) -> u64 {
        self.bitrates.get(index).copied().unwrap_or(0)
    }

    pub fn record_read(&mut self, bytes: usize, elapsed: Duration) -> AbrDecision {
        if bytes == 0 {
            return AbrDecision::Stay;
        }
        self.window_bytes += bytes;
        self.window_time += elapsed;
        let current_rate = self.rate_of(self.current) as f64;
        let window_target = ((current_rate / 8.0) as usize).max(MIN_SAMPLE_BYTES);
        if self.window_bytes < window_target && self.window_time < MAX_WINDOW {
            return AbrDecision::Stay;
        }
        let window_bytes = self.window_bytes;
        let seconds = self.window_time.as_secs_f64();
        self.window_bytes = 0;
        self.window_time = Duration::ZERO;
        let bps = if seconds < BLOCKED_READ.as_secs_f64() {
            f64::INFINITY
        } else {
            window_bytes as f64 * 8.0 / seconds
        };
        let up_line = self
            .next_higher()
            .map_or(current_rate * FAST_HEADROOM, |i| {
                self.rate_of(i) as f64 * (1.0 + UP_MARGIN)
            });
        if bps >= up_line {
            self.unblocked_bytes += window_bytes as u64;
            return self.maybe_probe_up();
        }
        let estimate = match self.estimate_bps {
            None => bps,
            Some(prev) => prev * (1.0 - EWMA_WEIGHT) + bps * EWMA_WEIGHT,
        };
        self.estimate_bps = Some(estimate);
        self.unblocked_bytes = 0;
        if estimate.min(bps) < current_rate * DOWN_HEADROOM {
            let target = self.best_fit(estimate.min(bps));
            if self.rate_of(target) < self.rate_of(self.current) {
                if self.probing {
                    self.probe_seconds = (self.probe_seconds * 2.0).min(PROBE_SECONDS_MAX);
                    self.probing = false;
                }
                self.current = target;
                self.reset_window();
                return AbrDecision::Switch(target);
            }
        }
        AbrDecision::Stay
    }

    fn best_fit(&self, bps: f64) -> usize {
        let mut best: Option<usize> = None;
        for (i, b) in self.bitrates.iter().enumerate() {
            if *b as f64 * DOWN_HEADROOM <= bps && best.is_none_or(|j| self.rate_of(j) < *b) {
                best = Some(i);
            }
        }
        best.unwrap_or_else(|| {
            self.bitrates
                .iter()
                .enumerate()
                .min_by_key(|(_, b)| **b)
                .map(|(i, _)| i)
                .unwrap_or(0)
        })
    }

    fn next_higher(&self) -> Option<usize> {
        let current = self.rate_of(self.current);
        self.bitrates
            .iter()
            .enumerate()
            .filter(|(_, b)| **b > current)
            .min_by_key(|(_, b)| **b)
            .map(|(i, _)| i)
    }

    fn maybe_probe_up(&mut self) -> AbrDecision {
        let needed = self.rate_of(self.current) as f64 / 8.0 * self.probe_seconds;
        if (self.unblocked_bytes as f64) < needed {
            return AbrDecision::Stay;
        }
        if self.probing {
            self.probing = false;
            self.probe_seconds = PROBE_SECONDS_BASE;
        }
        self.estimate_bps = None;
        self.unblocked_bytes = 0;
        match self.next_higher() {
            Some(target) => {
                self.current = target;
                self.probing = true;
                AbrDecision::Switch(target)
            }
            None => AbrDecision::Stay,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn variants() -> Vec<Variant> {
        [(1_500_000u64, 360u32), (400_000, 180), (800_000, 270)]
            .iter()
            .enumerate()
            .map(|(i, (bitrate, h))| Variant {
                index: i as u32,
                bitrate: *bitrate,
                width: Some(h * 16 / 9),
                height: Some(*h),
                codecs: None,
                uri: None,
            })
            .collect()
    }

    fn unblocked(c: &mut AbrController, seconds_of_media: f64) -> Vec<AbrDecision> {
        let bytes = (c.bitrates[c.current] as f64 / 8.0 * seconds_of_media) as usize;
        let chunks = 20;
        (0..chunks)
            .map(|_| c.record_read(bytes / chunks, Duration::ZERO))
            .collect()
    }

    fn blocked_at(c: &mut AbrController, bytes_per_sec: usize, seconds: usize) -> Vec<AbrDecision> {
        (0..seconds * 5)
            .map(|_| c.record_read(bytes_per_sec / 5, Duration::from_millis(200)))
            .collect()
    }

    #[test]
    fn an_out_of_range_current_index_never_panics() {
        let mut c = AbrController::new(&variants()).expect("controller");
        c.current = 99;
        assert_eq!(c.rate_of(99), 0);
        let decision = c.record_read(1_000_000, Duration::from_millis(200));
        assert!(matches!(
            decision,
            AbrDecision::Stay | AbrDecision::Switch(_)
        ));
        assert_eq!(c.next_higher().map(|i| i < 3), Some(true));
    }

    #[test]
    fn needs_at_least_two_variants_with_bitrates() {
        assert!(AbrController::new(&variants()[..1]).is_none());
        let mut v = variants();
        v[0].bitrate = 0;
        assert!(AbrController::new(&v).is_none());
    }

    #[test]
    fn starts_at_the_lowest_bitrate() {
        let c = AbrController::new(&variants()).unwrap();
        assert_eq!(c.current(), 1);
    }

    #[test]
    fn unblocked_playback_probes_up_one_step_at_a_time() {
        let mut c = AbrController::new(&variants()).unwrap();
        assert!(unblocked(&mut c, 3.0)
            .iter()
            .all(|d| *d == AbrDecision::Stay));
        let d = unblocked(&mut c, 2.5);
        assert!(d.contains(&AbrDecision::Switch(2)));
        assert_eq!(c.current(), 2);
        unblocked(&mut c, 5.5);
        assert_eq!(c.current(), 0);
    }

    #[test]
    fn a_throttled_link_steps_down_to_what_fits() {
        let mut c = AbrController::new(&variants()).unwrap();
        c.pin(0);
        let d = blocked_at(&mut c, 120_000, 3);
        assert!(d.contains(&AbrDecision::Switch(2)));
        assert_eq!(c.current(), 2);
    }

    #[test]
    fn a_very_slow_link_falls_to_the_lowest() {
        let mut c = AbrController::new(&variants()).unwrap();
        c.pin(0);
        blocked_at(&mut c, 30_000, 4);
        assert_eq!(c.current(), 1);
    }

    #[test]
    fn a_failed_probe_doubles_the_wait_before_the_next_one() {
        let mut c = AbrController::new(&variants()).unwrap();
        unblocked(&mut c, 5.5);
        assert_eq!(c.current(), 2);
        assert_eq!(c.probe_seconds(), PROBE_SECONDS_BASE);
        blocked_at(&mut c, 40_000, 3);
        assert_eq!(c.current(), 1);
        assert_eq!(c.probe_seconds(), PROBE_SECONDS_BASE * 2.0);
        unblocked(&mut c, 5.5);
        assert_eq!(c.current(), 1);
        unblocked(&mut c, 4.0);
        assert_eq!(c.current(), 2);
    }

    #[test]
    fn a_probe_that_holds_resets_the_wait() {
        let mut c = AbrController::new(&variants()).unwrap();
        unblocked(&mut c, 5.5);
        blocked_at(&mut c, 40_000, 3);
        assert_eq!(c.probe_seconds(), PROBE_SECONDS_BASE * 2.0);
        unblocked(&mut c, 10.5);
        assert_eq!(c.current(), 2);
        unblocked(&mut c, 8.5);
        assert_eq!(c.probe_seconds(), PROBE_SECONDS_BASE);
    }

    #[test]
    fn short_blocks_on_a_fast_link_are_not_congestion() {
        let mut c = AbrController::new(&variants()).unwrap();
        c.pin(0);
        for _ in 0..200 {
            assert_eq!(
                c.record_read(64_000, Duration::from_millis(1)),
                AbrDecision::Stay
            );
        }
        assert_eq!(c.current(), 0);
        assert!(c.estimate_bps().is_none());
    }

    #[test]
    fn pinning_overrides_the_current_choice() {
        let mut c = AbrController::new(&variants()).unwrap();
        c.pin(0);
        assert_eq!(c.current(), 0);
        c.pin(9);
        assert_eq!(c.current(), 0);
    }

    #[test]
    fn sustained_throughput_that_clears_the_next_variants_margin_steps_up() {
        let close: Vec<Variant> = [(400_000u64, 180u32), (450_000, 200), (1_500_000, 360)]
            .iter()
            .enumerate()
            .map(|(i, (bitrate, h))| Variant {
                index: i as u32,
                bitrate: *bitrate,
                width: Some(h * 16 / 9),
                height: Some(*h),
                codecs: None,
                uri: None,
            })
            .collect();
        let mut c = AbrController::new(&close).unwrap();
        assert_eq!(c.current(), 0);
        let measured_bytes_per_sec = 700_000 / 8;
        let mut switched = false;
        for _ in 0..(40 * 5) {
            if c.record_read(measured_bytes_per_sec / 5, Duration::from_millis(200))
                == AbrDecision::Switch(1)
            {
                switched = true;
                break;
            }
        }
        assert!(
            switched,
            "700 kb/s measured never lifted a 400 kb/s stream to 450 kb/s"
        );
        assert_eq!(c.current(), 1);
    }

    #[test]
    fn empty_reads_change_nothing() {
        let mut c = AbrController::new(&variants()).unwrap();
        assert_eq!(c.record_read(0, Duration::from_secs(1)), AbrDecision::Stay);
    }
}
