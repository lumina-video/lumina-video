#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaitStats {
    pub median_ms: f32,
    pub p95_ms: f32,
    pub p99_ms: f32,
    pub samples: usize,
}

pub fn wait_stats(waits: &[f32]) -> WaitStats {
    if waits.is_empty() {
        return WaitStats {
            median_ms: 0.0,
            p95_ms: 0.0,
            p99_ms: 0.0,
            samples: 0,
        };
    }
    let mut v = waits.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let at = |q: f32| v[(((v.len() - 1) as f32) * q).round() as usize];
    WaitStats {
        median_ms: at(0.5),
        p95_ms: at(0.95),
        p99_ms: at(0.99),
        samples: v.len(),
    }
}

pub const SHOWN_WINDOW_SECS: f64 = 10.0;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ShownReading {
    pub shown_fps: f32,
    pub interval_p50_ms: f32,
    pub interval_p95_ms: f32,
    pub interval_max_ms: f32,
    pub shown: u64,
    pub decoded: u64,
    pub unseen: u64,
    pub held: u64,
    pub source_fps: Option<f32>,
    pub refresh_hz: Option<f32>,
}

#[derive(Clone, Default)]
pub struct VideoPresentMeter {
    last_serial: Option<u64>,
    last_at: Option<f64>,
    intervals: std::collections::VecDeque<(f64, f32)>,
    pub shown: u64,
    pub unseen: u64,
    pub held: u64,
    source_fps: Option<f32>,
    refresh_hz: Option<f32>,
}

impl VideoPresentMeter {
    pub fn set_source_fps(&mut self, fps: Option<f32>) {
        self.source_fps = fps.filter(|f| *f > 1.0);
    }

    pub fn set_refresh_hz(&mut self, hz: f32) {
        self.refresh_hz = Some(hz).filter(|h| *h > 1.0);
    }

    pub fn reset(&mut self) {
        let (source_fps, refresh_hz) = (self.source_fps, self.refresh_hz);
        *self = VideoPresentMeter {
            source_fps,
            refresh_hz,
            ..Default::default()
        };
    }

    pub fn drawn(&mut self, serial: u64, now: f64) {
        if self.last_serial == Some(serial) {
            return;
        }
        if let Some(prev) = self.last_serial {
            self.unseen += serial.saturating_sub(prev).saturating_sub(1);
        }
        if let Some(t) = self.last_at {
            let ms = ((now - t) * 1000.0) as f32;
            if self.source_fps.is_some_and(|src| ms > 1500.0 / src) {
                self.held += 1;
            }
            self.intervals.push_back((now, ms));
        }
        while self
            .intervals
            .front()
            .is_some_and(|(t, _)| now - t > SHOWN_WINDOW_SECS)
        {
            self.intervals.pop_front();
        }
        self.shown += 1;
        self.last_serial = Some(serial);
        self.last_at = Some(now);
    }

    pub fn reading(&self, decoded: u64) -> Option<ShownReading> {
        if self.shown == 0 {
            return None;
        }
        let ms: Vec<f32> = self.intervals.iter().map(|(_, v)| *v).collect();
        let stats = (!ms.is_empty()).then(|| wait_stats(&ms));
        let span: f64 = ms.iter().map(|v| *v as f64).sum::<f64>() / 1000.0;
        Some(ShownReading {
            shown_fps: if span > 0.0 {
                ms.len() as f32 / span as f32
            } else {
                0.0
            },
            interval_p50_ms: stats.map(|s| s.median_ms).unwrap_or(0.0),
            interval_p95_ms: stats.map(|s| s.p95_ms).unwrap_or(0.0),
            interval_max_ms: ms.iter().copied().fold(0.0, f32::max),
            shown: self.shown,
            decoded,
            unseen: self.unseen,
            held: self.held,
            source_fps: self.source_fps,
            refresh_hz: self.refresh_hz,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_present_meter_counts_unseen_and_held_frames_exactly() {
        let mut m = VideoPresentMeter::default();
        m.set_source_fps(Some(25.0));
        m.set_refresh_hz(120.0);
        let mut t = 0.0;
        let steps = [
            (1u64, 0.040),
            (2, 0.040),
            (3, 0.040),
            (5, 0.040),
            (6, 0.080),
            (7, 0.040),
        ];
        for (serial, dt) in steps {
            t += dt;
            m.drawn(serial, t);
            m.drawn(serial, t + 0.008);
        }
        let r = m.reading(7).unwrap();
        assert_eq!(r.shown, 6);
        assert_eq!(r.unseen, 1);
        assert_eq!(r.held, 1);
        assert_eq!(r.decoded, 7);
        assert!((r.interval_max_ms - 80.0).abs() < 0.5, "{r:?}");
        assert!((r.interval_p50_ms - 40.0).abs() < 0.5, "{r:?}");
        assert_eq!(r.source_fps, Some(25.0));
        assert_eq!(r.refresh_hz, Some(120.0));
    }

    #[test]
    fn the_present_meter_forgets_intervals_older_than_ten_seconds() {
        let mut m = VideoPresentMeter::default();
        m.drawn(1, 0.0);
        m.drawn(2, 5.0);
        for i in 3..300u64 {
            m.drawn(i, 5.0 + (i - 2) as f64 * 0.04);
        }
        let r = m.reading(300).unwrap();
        assert!(r.interval_max_ms < 50.0, "{r:?}");
    }
}
