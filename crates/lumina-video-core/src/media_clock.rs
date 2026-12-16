use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClockSource {
    Wall,
    Device,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceReading {
    pub position: Duration,
    pub drained: bool,
}

#[derive(Debug)]
pub struct MediaClock {
    anchor: Option<Anchor>,
    frozen: Option<Duration>,
    ran_out: bool,
    rate: f32,
}

#[derive(Debug, Clone, Copy)]
struct Anchor {
    wall: Duration,
    media: Duration,
}

impl Default for MediaClock {
    fn default() -> Self {
        Self::new()
    }
}

impl MediaClock {
    pub fn new() -> Self {
        Self {
            anchor: None,
            frozen: None,
            ran_out: false,
            rate: 1.0,
        }
    }

    pub fn observe(&mut self, wall: Duration, device: Option<DeviceReading>) {
        if self.ran_out || self.frozen.is_some() {
            return;
        }
        if let Some(reading) = device.filter(|d| d.drained) {
            self.ran_out = true;
            self.anchor = Some(Anchor {
                wall,
                media: reading.position,
            });
        }
    }

    pub fn source(&self, device: Option<DeviceReading>) -> ClockSource {
        if device.is_some() && self.frozen.is_none() && !self.ran_out {
            ClockSource::Device
        } else {
            ClockSource::Wall
        }
    }

    pub fn is_running(&self) -> bool {
        self.anchor.is_some() && self.frozen.is_none()
    }

    pub fn is_anchored(&self) -> bool {
        self.anchor.is_some()
    }

    pub fn set_rate(&mut self, wall: Duration, rate: f32) {
        if !rate.is_finite() || rate <= 0.0 {
            return;
        }
        if let Some(now) = self.now(wall, None) {
            if self.frozen.is_none() {
                self.anchor = Some(Anchor { wall, media: now });
            }
        }
        self.rate = rate;
    }

    pub fn anchor_at_first_frame(&mut self, wall: Duration, first_pts: Duration) {
        if self.anchor.is_none() {
            self.anchor = Some(Anchor {
                wall,
                media: first_pts,
            });
        }
    }

    pub fn seek(&mut self, wall: Duration, target: Duration, paused: bool) {
        self.ran_out = false;
        self.anchor = Some(Anchor {
            wall,
            media: target,
        });
        self.frozen = paused.then_some(target);
    }

    pub fn clear(&mut self) {
        self.anchor = None;
        self.frozen = None;
        self.ran_out = false;
    }

    pub fn pause(&mut self, wall: Duration, device: Option<DeviceReading>) {
        if self.frozen.is_none() {
            self.frozen = self.now(wall, device);
        }
    }

    pub fn resume(&mut self, wall: Duration) {
        if let Some(at) = self.frozen.take() {
            self.anchor = Some(Anchor { wall, media: at });
        }
    }

    pub fn now(&self, wall: Duration, device: Option<DeviceReading>) -> Option<Duration> {
        if let Some(at) = self.frozen {
            return Some(at);
        }
        if let Some(reading) = device.filter(|_| !self.ran_out) {
            return Some(reading.position);
        }
        let anchor = self.anchor?;
        let elapsed = wall.saturating_sub(anchor.wall);
        Some(anchor.media + elapsed.mul_f32(self.rate))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameGate {
    Show,
    Skip,
    Wait,
}

pub fn frame_gate(pts: Duration, next_pts: Option<Duration>, clock: Duration) -> FrameGate {
    if pts > clock {
        return FrameGate::Wait;
    }
    match next_pts {
        Some(next) if next <= clock => FrameGate::Skip,
        _ => FrameGate::Show,
    }
}

#[derive(Debug, Default)]
pub struct PtsContinuity {
    offset_us: i64,
    last: Option<i64>,
    period_us: Option<i64>,
    jumps: u32,
}

impl PtsContinuity {
    pub fn jumps(&self) -> u32 {
        self.jumps
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn offset(&self) -> i64 {
        self.offset_us
    }

    pub fn map(&mut self, pts: Duration, lookahead_frames: usize) -> Duration {
        let raw = pts.as_micros() as i64;
        let mapped = raw - self.offset_us;
        let Some(last) = self.last else {
            self.last = Some(mapped);
            return Duration::from_micros(mapped.max(0) as u64);
        };
        let delta = mapped - last;
        let period = self.period_us.unwrap_or(0);
        let reach = period
            .saturating_mul(lookahead_frames as i64 + 1)
            .max(period);
        let backwards = delta < -reach;
        let forwards = period > 0 && delta > reach;
        let mapped = if backwards || forwards {
            self.jumps += 1;
            self.offset_us = raw - (last + period);
            last + period
        } else {
            if delta > 0 {
                self.period_us = Some(match self.period_us {
                    Some(p) => p.min(delta),
                    None => delta,
                });
            }
            mapped
        };
        self.last = Some(mapped);
        Duration::from_micros(mapped.max(0) as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u64 = 48_000;

    struct FakeDevice {
        base: Option<Duration>,
        consumed_frames: u64,
        latency: Duration,
        rate: f64,
    }

    impl FakeDevice {
        fn new(base: Option<Duration>) -> Self {
            Self {
                base,
                consumed_frames: 0,
                latency: Duration::ZERO,
                rate: RATE as f64,
            }
        }

        fn callback(&mut self, frames: u64) {
            self.consumed_frames += frames;
        }

        fn reading(&self) -> Option<DeviceReading> {
            let base = self.base?;
            if self.consumed_frames == 0 {
                return None;
            }
            let played = Duration::from_secs_f64(self.consumed_frames as f64 / RATE as f64);
            Some(DeviceReading {
                position: base + played.saturating_sub(self.latency),
                drained: false,
            })
        }
    }

    fn ms(v: u64) -> Duration {
        Duration::from_millis(v)
    }

    struct Rig {
        clock: MediaClock,
        device: FakeDevice,
        wall: Duration,
        period: Duration,
    }

    impl Rig {
        fn new(base: Option<Duration>, fps: u32) -> Self {
            Self {
                clock: MediaClock::new(),
                device: FakeDevice::new(base),
                wall: Duration::from_secs(1000),
                period: Duration::from_secs_f64(1.0 / fps as f64),
            }
        }

        fn tick(&mut self, wall_ms: u64, device_callbacks: bool) {
            let step = ms(wall_ms);
            self.wall += step;
            if device_callbacks {
                self.device
                    .callback((step.as_secs_f64() * self.device.rate).round() as u64);
            }
        }

        fn now(&mut self) -> Option<Duration> {
            self.clock.now(self.wall, self.device.reading())
        }
    }

    fn tolerance(callback: Duration, period: Duration) -> Duration {
        callback + period
    }

    #[test]
    fn audio_first_the_clock_is_the_first_audio_pts_plus_what_the_device_consumed() {
        let mut rig = Rig::new(Some(ms(4_492_000)), 25);
        rig.device.callback(RATE / 2);
        rig.clock.anchor_at_first_frame(rig.wall, ms(4_492_000));
        let t = rig.now().unwrap();
        assert_eq!(rig.clock.source(rig.device.reading()), ClockSource::Device);
        assert_eq!(t, ms(4_492_500));
    }

    #[test]
    fn video_first_the_wall_clock_runs_from_the_first_frame_until_the_device_consumes_its_first_sample(
    ) {
        let mut rig = Rig::new(Some(ms(36_000)), 25);
        rig.clock.anchor_at_first_frame(rig.wall, ms(36_000));
        rig.tick(400, false);
        assert_eq!(rig.now(), Some(ms(36_400)));
        assert_eq!(rig.clock.source(rig.device.reading()), ClockSource::Wall);
        rig.tick(10, true);
        let handed = rig.now().unwrap();
        assert_eq!(rig.clock.source(rig.device.reading()), ClockSource::Device);
        assert_eq!(handed, ms(36_010));
    }

    #[test]
    fn audio_joined_late_hands_over_at_the_audio_position_by_the_single_rule() {
        let mut rig = Rig::new(Some(ms(38_600)), 25);
        rig.clock.anchor_at_first_frame(rig.wall, ms(36_000));
        rig.tick(2_600, false);
        assert_eq!(rig.now(), Some(ms(38_600)));
        rig.tick(20, true);
        let after = rig.now().unwrap();
        let callback = ms(20);
        assert!(
            after.abs_diff(ms(38_620)) <= tolerance(callback, rig.period),
            "{after:?}"
        );
    }

    #[test]
    fn resume_at_4492_s_with_nonzero_start_timestamps_follows_the_device() {
        let mut rig = Rig::new(Some(ms(4_492_000)), 24);
        rig.clock.seek(rig.wall, ms(4_492_000), false);
        for _ in 0..100 {
            rig.tick(10, true);
        }
        let t = rig.now().unwrap();
        assert!(
            t.abs_diff(ms(4_493_000)) <= tolerance(ms(10), rig.period),
            "{t:?}"
        );
    }

    #[test]
    fn negative_start_clamps_at_zero_and_does_not_underflow() {
        let mut c = PtsContinuity::default();
        assert_eq!(c.map(Duration::ZERO, 5), Duration::ZERO);
        let mut rig = Rig::new(Some(Duration::ZERO), 25);
        rig.device.latency = ms(80);
        rig.device.callback(RATE / 100);
        assert_eq!(rig.now().unwrap(), Duration::ZERO);
    }

    #[test]
    fn when_the_audio_ends_before_the_video_the_clock_carries_on_from_the_wall_at_the_last_device_position(
    ) {
        let mut rig = Rig::new(Some(ms(0)), 25);
        rig.tick(5_000, true);
        let last = rig.now().unwrap();
        let mut drained = rig.device.reading().unwrap();
        drained.drained = true;
        rig.clock.observe(rig.wall, Some(drained));
        rig.tick(1_000, false);
        let after = rig.clock.now(rig.wall, Some(drained)).unwrap();
        assert_eq!(after, last + ms(1_000));
        rig.clock.seek(rig.wall, ms(0), false);
        assert_eq!(
            rig.clock.source(Some(DeviceReading {
                drained: false,
                ..drained
            })),
            ClockSource::Device
        );
    }

    #[test]
    fn a_starved_device_does_not_advance_the_clock() {
        let mut rig = Rig::new(Some(ms(10_000)), 25);
        rig.clock.anchor_at_first_frame(rig.wall, ms(10_000));
        for _ in 0..50 {
            rig.tick(10, true);
        }
        let before = rig.now().unwrap();
        for _ in 0..300 {
            rig.tick(10, false);
        }
        assert_eq!(rig.now().unwrap(), before);
        rig.tick(10, true);
        assert!(rig.now().unwrap() > before);
    }

    #[test]
    fn a_device_whose_real_rate_differs_from_nominal_sets_the_pace() {
        let mut rig = Rig::new(Some(ms(0)), 25);
        rig.device.rate = RATE as f64 * 1.001;
        rig.clock.anchor_at_first_frame(rig.wall, ms(0));
        for _ in 0..60 {
            rig.tick(1_000, true);
        }
        let t = rig.now().unwrap();
        let wall_s = 60.0;
        let device_s = t.as_secs_f64();
        assert!((device_s - wall_s * 1.001).abs() < 0.02, "{device_s}");
    }

    #[test]
    fn the_device_latency_the_host_reports_is_removed_from_the_position() {
        let mut rig = Rig::new(Some(ms(0)), 25);
        rig.device.latency = ms(120);
        rig.device.callback(RATE);
        assert_eq!(rig.now(), Some(ms(880)));
    }

    #[test]
    fn pause_freezes_the_clock_and_resume_continues_from_the_same_media_time() {
        let mut rig = Rig::new(Some(ms(5_000)), 25);
        rig.clock.anchor_at_first_frame(rig.wall, ms(5_000));
        rig.tick(500, true);
        let at = rig.now().unwrap();
        rig.clock.pause(rig.wall, rig.device.reading());
        rig.tick(3_000, false);
        assert_eq!(rig.now(), Some(at));
        rig.clock.resume(rig.wall);
        rig.tick(100, true);
        let later = rig.now().unwrap();
        assert!(later >= at);
    }

    #[test]
    fn a_seek_restarts_on_the_wall_until_the_device_reports_again() {
        let mut rig = Rig::new(Some(ms(5_000)), 25);
        rig.tick(500, true);
        rig.now();
        assert_eq!(rig.clock.source(rig.device.reading()), ClockSource::Device);
        rig.device = FakeDevice::new(None);
        rig.clock.seek(rig.wall, ms(90_000), false);
        assert_eq!(rig.now(), Some(ms(90_000)));
        assert_eq!(rig.clock.source(rig.device.reading()), ClockSource::Wall);
        rig.tick(200, false);
        assert_eq!(rig.now(), Some(ms(90_200)));
        rig.device = FakeDevice::new(Some(ms(90_000)));
        rig.tick(40, true);
        let t = rig.now().unwrap();
        assert!(
            t.abs_diff(ms(90_040)) <= tolerance(ms(40), rig.period),
            "{t:?}"
        );
    }

    #[test]
    fn the_gate_shows_when_the_clock_reaches_the_pts_skips_a_late_one_and_waits_for_an_early_one() {
        let period = ms(40);
        let clock = ms(1_000);
        assert_eq!(
            frame_gate(ms(1_000), Some(ms(1_040)), clock),
            FrameGate::Show
        );
        assert_eq!(frame_gate(ms(960), Some(ms(1_000)), clock), FrameGate::Skip);
        assert_eq!(
            frame_gate(ms(1_000) + period, Some(ms(1_080)), clock),
            FrameGate::Wait
        );
        assert_eq!(frame_gate(ms(800), None, clock), FrameGate::Show);
    }

    #[test]
    fn frames_in_presentation_order_with_reordering_are_each_shown_once() {
        let pts = [0u64, 80, 40, 160, 120, 200];
        let mut order: Vec<u64> = pts.to_vec();
        order.sort_unstable();
        let mut queue: std::collections::VecDeque<Duration> =
            order.iter().map(|p| ms(*p)).collect();
        let mut shown = Vec::new();
        for step in 0..=6u64 {
            let clock = ms(step * 40);
            while let Some(&head) = queue.front() {
                match frame_gate(head, queue.get(1).copied(), clock) {
                    FrameGate::Wait => break,
                    FrameGate::Skip => {
                        queue.pop_front();
                    }
                    FrameGate::Show => {
                        shown.push(head.as_millis() as u64);
                        queue.pop_front();
                    }
                }
            }
        }
        assert_eq!(shown, order);
    }

    #[test]
    fn a_burst_of_late_frames_shows_only_the_newest_due_frame() {
        let mut queue: std::collections::VecDeque<Duration> = (0..50).map(|i| ms(i * 40)).collect();
        let clock = ms(1_000);
        let mut shown = 0;
        while let Some(&head) = queue.front() {
            match frame_gate(head, queue.get(1).copied(), clock) {
                FrameGate::Wait => break,
                FrameGate::Skip => {
                    queue.pop_front();
                }
                FrameGate::Show => {
                    shown += 1;
                    queue.pop_front();
                }
            }
        }
        assert_eq!(shown, 1);
    }

    #[test]
    fn a_33_bit_wrap_in_the_timestamps_is_one_continuous_timeline() {
        let wrap = Duration::from_micros((1u64 << 33) * 1_000_000 / 90_000);
        let start = wrap - ms(200);
        let mut c = PtsContinuity::default();
        let mut out = Vec::new();
        for i in 0..10u64 {
            let raw = (start + ms(i * 40)).as_micros() as u64 % wrap.as_micros() as u64;
            out.push(c.map(Duration::from_micros(raw), 4));
        }
        for w in out.windows(2) {
            assert_eq!(w[1] - w[0], ms(40), "{out:?}");
        }
        assert_eq!(c.jumps(), 1);
    }

    #[test]
    fn a_jump_forward_beyond_the_frames_in_flight_is_a_discontinuity() {
        let mut c = PtsContinuity::default();
        let mut out = Vec::new();
        for i in 0..5u64 {
            out.push(c.map(ms(i * 40), 4));
        }
        for i in 0..5u64 {
            out.push(c.map(ms(500_000 + i * 40), 4));
        }
        for w in out.windows(2) {
            assert_eq!(w[1] - w[0], ms(40), "{out:?}");
        }
        assert_eq!(c.jumps(), 1);
    }

    #[test]
    fn reordered_frames_inside_the_reorder_depth_are_not_discontinuities() {
        let mut c = PtsContinuity::default();
        for p in [0u64, 40, 80, 120, 200, 160, 240, 280] {
            c.map(ms(p), 4);
        }
        assert_eq!(c.jumps(), 0);
    }

    #[test]
    fn a_start_at_4492_s_is_not_a_discontinuity() {
        let mut c = PtsContinuity::default();
        for i in 0..20u64 {
            c.map(ms(4_492_000 + i * 42), 4);
        }
        assert_eq!(c.jumps(), 0);
    }
}
