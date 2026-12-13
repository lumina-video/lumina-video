pub const VIDEO_LATE_US: i64 = 120_000;
pub const VIDEO_LEAD_US: i64 = 100_000;
pub const MAX_ADJUST: f64 = 0.005;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gate {
    Submit,
    Drop,
    Wait,
}

pub fn video_gate(pts_us: i64, key: bool, clock_us: Option<i64>, skipping: bool) -> Gate {
    let Some(clock) = clock_us else {
        return Gate::Wait;
    };
    if pts_us > clock + VIDEO_LEAD_US {
        return Gate::Wait;
    }
    if pts_us < clock - VIDEO_LATE_US {
        return Gate::Drop;
    }
    if skipping && !key {
        return Gate::Drop;
    }
    Gate::Submit
}

#[derive(Default)]
pub struct DecodePacer {
    pending: std::collections::BinaryHeap<std::cmp::Reverse<i64>>,
}

impl DecodePacer {
    pub fn push(&mut self, pts_us: i64) {
        self.pending.push(std::cmp::Reverse(pts_us));
    }

    pub fn deadline(&self) -> Option<i64> {
        self.pending.peek().map(|r| r.0)
    }

    pub fn release(&mut self) {
        self.pending.pop();
    }

    pub fn clear(&mut self) {
        self.pending.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_follows_the_audio_clock_late_dropped_early_waits() {
        let clock = Some(10_000_000);
        assert_eq!(video_gate(10_000_000, false, clock, false), Gate::Submit);
        assert_eq!(video_gate(10_050_000, false, clock, false), Gate::Submit);
        assert_eq!(video_gate(10_400_000, false, clock, false), Gate::Wait);
        assert_eq!(video_gate(9_800_000, false, clock, false), Gate::Drop);
        assert_eq!(video_gate(9_950_000, false, clock, false), Gate::Submit);
        assert_eq!(video_gate(10_000_000, false, None, false), Gate::Wait);
    }

    #[test]
    fn b_frames_in_decode_order_are_released_one_per_frame_interval() {
        let decode_order = [
            829_078_000,
            829_162_000,
            829_120_000,
            829_245_000,
            829_203_000,
            829_328_000,
            829_287_000,
        ];
        let mut pacer = DecodePacer::default();
        for p in decode_order {
            pacer.push(p);
        }
        let mut deadlines = Vec::new();
        for _ in decode_order {
            deadlines.push(pacer.deadline().unwrap());
            pacer.release();
        }
        let gaps: Vec<i64> = deadlines.windows(2).map(|w| w[1] - w[0]).collect();
        assert!(
            gaps.iter().all(|g| (40_000..=44_000).contains(g)),
            "{gaps:?}"
        );
        assert_eq!(pacer.deadline(), None);
    }

    #[test]
    fn after_a_drop_only_a_key_frame_resumes_the_picture() {
        let clock = Some(10_000_000);
        assert_eq!(video_gate(10_000_000, false, clock, true), Gate::Drop);
        assert_eq!(video_gate(10_000_000, true, clock, true), Gate::Submit);
    }
}
