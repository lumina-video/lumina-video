use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::audio::AudioHandle;
use crate::frame_queue::FrameQueue;
use crate::media_clock::{frame_gate, FrameGate, MediaClock};
use crate::sync_metrics::{StallType, SyncMetrics};
use crate::video::VideoFrame;

const RECOVERY_FRAME_THRESHOLD: u32 = 30;
const SEEK_GRACE_SAMPLES: u64 = 30;

pub struct FrameScheduler {
    clock: MediaClock,
    epoch: Instant,
    current_position: Duration,
    current_frame: Option<Arc<VideoFrame>>,
    frame_serial: u64,
    delivered_serial: u64,
    playback_requested: bool,
    stalled: bool,
    sync_metrics: SyncMetrics,
    audio_handle: Option<AudioHandle>,
    frames_since_recovery: u32,
    rate: f32,
}

impl FrameScheduler {
    pub fn new() -> Self {
        Self {
            clock: MediaClock::new(),
            epoch: Instant::now(),
            current_position: Duration::ZERO,
            current_frame: None,
            frame_serial: 0,
            delivered_serial: 0,
            playback_requested: false,
            stalled: false,
            sync_metrics: SyncMetrics::new(),
            audio_handle: None,
            frames_since_recovery: 0,
            rate: 1.0,
        }
    }

    pub fn with_audio_handle(audio_handle: AudioHandle) -> Self {
        let mut s = Self::new();
        s.set_audio_handle(audio_handle);
        s
    }

    pub fn set_audio_handle(&mut self, audio_handle: AudioHandle) {
        self.audio_handle = Some(audio_handle);
        self.sync_metrics.set_using_audio_clock(true);
    }

    pub fn clear_audio_handle(&mut self) {
        self.audio_handle = None;
        self.sync_metrics.set_using_audio_clock(false);
    }

    pub fn set_rate(&mut self, rate: f32) -> bool {
        if !rate.is_finite() {
            return false;
        }
        let rate = rate.clamp(0.25, 4.0);
        self.clock.set_rate(self.wall(), rate);
        self.rate = rate;
        true
    }

    pub fn rate(&self) -> f32 {
        self.rate
    }

    pub fn sync_metrics(&self) -> &SyncMetrics {
        &self.sync_metrics
    }

    fn wall(&self) -> Duration {
        self.epoch.elapsed()
    }

    fn device(&self) -> Option<crate::media_clock::DeviceReading> {
        self.audio_handle.as_ref().and_then(|a| a.device_reading())
    }

    pub fn start(&mut self) {
        self.start_at(self.wall());
    }

    pub fn start_at(&mut self, wall: Duration) {
        self.playback_requested = true;
        self.stalled = false;
        self.clock.resume(wall);
        if let Some(frame) = &self.current_frame {
            self.clock.anchor_at_first_frame(wall, frame.pts);
            self.open_audio();
        }
    }

    fn open_audio(&self) {
        if let Some(audio) = self.audio_handle.as_ref().filter(|a| a.is_available()) {
            if audio.playback_epoch().is_none() {
                audio.start_playback_epoch();
            }
        }
    }

    pub fn pause(&mut self) {
        self.pause_at(self.wall());
    }

    pub fn pause_at(&mut self, wall: Duration) {
        let device = self.device();
        self.clock.pause(wall, device);
        self.playback_requested = false;
        self.stalled = false;
        if let Some(now) = self.clock.now(wall, device) {
            self.current_position = now;
        }
    }

    pub fn seek(&mut self, position: Duration) {
        self.seek_at(self.wall(), position);
    }

    pub fn seek_at(&mut self, wall: Duration, position: Duration) {
        self.current_position = position;
        self.current_frame = None;
        self.stalled = false;
        self.clock.seek(wall, position, !self.playback_requested);
        self.sync_metrics.reset();
        self.sync_metrics.set_grace_period(SEEK_GRACE_SAMPLES);
        if let Some(audio) = self.audio_handle.as_ref() {
            audio.clear_playback_epoch();
            audio.clear_native_position();
            audio.reset_samples_played();
            audio.clear_audio_base_pts();
            if self.playback_requested && audio.is_available() && self.current_frame.is_some() {
                audio.start_playback_epoch();
            }
        }
    }

    pub fn position(&self) -> Duration {
        self.position_at(self.wall())
    }

    pub fn position_at(&self, wall: Duration) -> Duration {
        self.clock
            .now(wall, self.device())
            .unwrap_or(self.current_position)
    }

    pub fn is_playing(&self) -> bool {
        self.clock.is_running()
    }

    pub fn is_playback_requested(&self) -> bool {
        self.playback_requested
    }

    pub fn is_stalled(&self) -> bool {
        self.stalled
    }

    pub fn is_audio_stall(&self) -> bool {
        self.playback_requested
            && self
                .audio_handle
                .as_ref()
                .is_some_and(|a| a.is_audio_stalled())
    }

    pub fn current_frame(&self) -> Option<&VideoFrame> {
        self.current_frame.as_deref()
    }

    pub fn frame_serial(&self) -> u64 {
        self.frame_serial
    }

    pub fn get_next_frame(&mut self, queue: &FrameQueue) -> Option<Arc<VideoFrame>> {
        self.get_next_frame_at(queue, self.wall())
    }

    pub fn get_next_frame_at(
        &mut self,
        queue: &FrameQueue,
        wall: Duration,
    ) -> Option<Arc<VideoFrame>> {
        if self.current_frame.is_none() {
            let frame = queue.pop()?;
            if self.playback_requested {
                self.clock.anchor_at_first_frame(wall, frame.pts);
                self.open_audio();
            }
            return Some(self.show(frame, wall));
        }
        if !self.playback_requested {
            return self.current_frame.clone();
        }
        self.open_audio();
        self.clock.observe(wall, self.device());
        let Some(now) = self.clock.now(wall, self.device()) else {
            return self.current_frame.clone();
        };
        if queue.is_empty() {
            self.enter_stall();
            return self.current_frame.clone();
        }
        self.stalled = false;
        let mut shown = None;
        while let Some(head) = queue.peek_pts() {
            match frame_gate(head, queue.peek_pts_at(1), now) {
                FrameGate::Wait => break,
                FrameGate::Skip => {
                    queue.pop();
                }
                FrameGate::Show => {
                    let Some(frame) = queue.pop() else { break };
                    shown = Some(self.show(frame, wall));
                    break;
                }
            }
        }
        shown.or_else(|| self.current_frame.clone())
    }

    pub fn next_new_frame(&mut self, queue: &FrameQueue) -> Option<Arc<VideoFrame>> {
        let frame = self.get_next_frame(queue)?;
        if self.frame_serial == self.delivered_serial {
            return None;
        }
        self.delivered_serial = self.frame_serial;
        Some(frame)
    }

    fn show(&mut self, frame: VideoFrame, wall: Duration) -> Arc<VideoFrame> {
        self.current_position = frame.pts;
        let frame = Arc::new(frame);
        self.current_frame = Some(frame.clone());
        self.frame_serial += 1;
        self.stalled = false;
        if let Some(device) = self.device() {
            self.sync_metrics.set_sync_externally_managed(
                self.audio_handle
                    .as_ref()
                    .is_some_and(|a| a.is_using_native_position()),
            );
            self.sync_metrics.record_frame(frame.pts, device.position);
        }
        self.track_recovery_frame();
        let _ = wall;
        frame
    }

    fn enter_stall(&mut self) {
        if self.stalled {
            return;
        }
        self.stalled = true;
        self.sync_metrics.record_underrun();
        self.sync_metrics.record_stall(StallType::Decode);
        self.sync_metrics.start_recovery();
        self.frames_since_recovery = 0;
    }

    fn track_recovery_frame(&mut self) {
        if !self.sync_metrics.is_in_recovery() {
            return;
        }
        self.frames_since_recovery += 1;
        if self.frames_since_recovery >= RECOVERY_FRAME_THRESHOLD {
            self.sync_metrics.end_recovery();
            self.frames_since_recovery = 0;
        }
    }
}

impl Default for FrameScheduler {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video::{CpuFrame, DecodedFrame, PixelFormat, Plane};

    const RATE: u64 = 48_000;
    const STEP: Duration = Duration::from_millis(40);

    fn frame(pts: Duration) -> VideoFrame {
        let plane = Plane {
            data: vec![128; 100],
            stride: 10,
        };
        VideoFrame::new(
            pts,
            DecodedFrame::Cpu(CpuFrame::new(PixelFormat::Yuv420p, 10, 10, vec![plane])),
        )
    }

    fn ms(v: u64) -> Duration {
        Duration::from_millis(v)
    }

    struct Rig {
        scheduler: FrameScheduler,
        queue: FrameQueue,
        audio: AudioHandle,
        wall: Duration,
        next_pts: Duration,
    }

    impl Rig {
        fn new(first_video: Duration, audio_start: Option<Duration>) -> Rig {
            let audio = AudioHandle::new();
            audio.set_available(true);
            audio.set_audio_format(RATE as u32, 2);
            if let Some(start) = audio_start {
                audio.set_audio_base_pts(start);
            }
            let mut scheduler = FrameScheduler::new();
            scheduler.set_audio_handle(audio.clone());
            let wall = Duration::from_secs(500);
            scheduler.start_at(wall);
            Rig {
                scheduler,
                queue: FrameQueue::new(4096),
                audio,
                wall,
                next_pts: first_video,
            }
        }

        fn decode(&mut self, frames: usize) {
            for _ in 0..frames {
                self.queue.push(frame(self.next_pts));
                self.next_pts += STEP;
            }
        }

        fn advance(&mut self, d: Duration, device_runs: bool) {
            self.wall += d;
            if device_runs {
                self.audio
                    .add_samples_played((d.as_secs_f64() * RATE as f64) as u64 * 2);
            }
        }

        fn present(&mut self) -> Option<Duration> {
            self.scheduler
                .get_next_frame_at(&self.queue, self.wall)
                .map(|f| f.pts)
        }

        fn clock(&self) -> Duration {
            self.scheduler.position_at(self.wall)
        }
    }

    fn worst_offset(rig: &mut Rig, ticks: usize, tick: Duration) -> Duration {
        let mut worst = Duration::ZERO;
        for _ in 0..ticks {
            rig.advance(tick, true);
            let shown = rig.present().unwrap();
            worst = worst.max(rig.clock().abs_diff(shown));
        }
        worst
    }

    #[test]
    fn audio_first_frames_follow_the_device_within_one_frame_period() {
        let mut rig = Rig::new(Duration::ZERO, Some(Duration::ZERO));
        rig.decode(60);
        assert_eq!(rig.present(), Some(Duration::ZERO));
        rig.advance(ms(10), true);
        let worst = worst_offset(&mut rig, 100, Duration::from_micros(16_667));
        assert!(worst <= STEP + Duration::from_micros(16_667), "{worst:?}");
    }

    #[test]
    fn resume_at_4492_s_with_the_audio_starting_a_beat_after_the_video_follows_the_device() {
        let start = ms(4_492_000);
        let mut rig = Rig::new(start, Some(start));
        rig.decode(120);
        assert_eq!(rig.present(), Some(start));
        let wall_lead = ms(600);
        for _ in 0..30 {
            rig.advance(ms(20), false);
            rig.present();
        }
        rig.advance(ms(20), true);
        let mut held = Duration::ZERO;
        while rig.clock() + STEP < rig.present().unwrap() {
            rig.advance(ms(20), true);
            held += ms(20);
            assert!(held <= wall_lead + ms(100), "held {held:?}");
        }
        let worst = worst_offset(&mut rig, 200, ms(20));
        assert!(worst <= STEP + ms(20), "{worst:?}");
        let shown = rig.present().unwrap();
        assert!(shown > start + ms(3_000), "{shown:?}");
    }

    #[test]
    fn audio_that_has_not_reported_a_sample_does_not_hold_the_video_and_does_not_race_it() {
        let first = ms(36_000);
        let mut rig = Rig::new(first, None);
        rig.decode(200);
        assert_eq!(rig.present(), Some(first));
        let mut last = first;
        for _ in 0..50 {
            rig.advance(ms(20), false);
            last = rig.present().unwrap();
        }
        assert!(last >= first + ms(900), "video held at {last:?}");
        assert!(last <= first + ms(1_000), "video raced to {last:?}");
    }

    #[test]
    fn audio_joined_2600_ms_late_hands_the_clock_to_the_device_without_a_burst() {
        let first = ms(36_000);
        let mut rig = Rig::new(first, None);
        rig.decode(300);
        rig.present();
        let mut shown = std::collections::BTreeSet::new();
        for _ in 0..130 {
            rig.advance(ms(20), false);
            shown.insert(rig.present().unwrap());
        }
        rig.audio.set_audio_base_pts(first + ms(2_600));
        let mut per_window = 0usize;
        let mut worst_window = 0usize;
        let mut recent: std::collections::VecDeque<usize> = Default::default();
        for _ in 0..200 {
            rig.advance(ms(20), true);
            let before = rig.scheduler.frame_serial();
            rig.present();
            let n = (rig.scheduler.frame_serial() - before) as usize;
            recent.push_back(n);
            per_window += n;
            if recent.len() > 5 {
                per_window -= recent.pop_front().unwrap_or(0);
            }
            worst_window = worst_window.max(per_window);
        }
        assert!(worst_window <= 3, "{worst_window} frames inside 100 ms");
        let shown = rig.present().unwrap();
        assert!(
            rig.clock().abs_diff(shown) <= STEP + ms(20),
            "{shown:?} against {:?}",
            rig.clock()
        );
    }

    #[test]
    fn a_live_join_with_video_ahead_waits_for_the_device_then_stays_in_sync() {
        let lead = ms(6_700);
        let mut rig = Rig::new(lead, Some(Duration::ZERO));
        rig.decode(400);
        assert_eq!(rig.present(), Some(lead));
        rig.advance(ms(20), true);
        let mut held = Duration::ZERO;
        while rig.clock() + STEP < lead {
            rig.advance(ms(20), true);
            held += ms(20);
            assert_eq!(rig.present(), Some(lead));
            assert!(held <= lead + ms(100), "never caught up");
        }
        let worst = worst_offset(&mut rig, 100, ms(20));
        assert!(worst <= STEP + ms(20), "{worst:?}");
    }

    #[test]
    fn a_ui_that_stops_calling_for_two_seconds_shows_one_frame_not_a_burst() {
        let mut rig = Rig::new(Duration::ZERO, Some(Duration::ZERO));
        rig.decode(200);
        rig.present();
        rig.advance(ms(100), true);
        rig.present();
        rig.advance(ms(2_000), true);
        let before = rig.scheduler.frame_serial();
        let shown = rig.present().unwrap();
        assert_eq!(rig.scheduler.frame_serial() - before, 1);
        assert!(rig.clock().abs_diff(shown) <= STEP, "{shown:?}");
    }

    #[test]
    fn a_starved_device_holds_the_picture_and_the_position() {
        let mut rig = Rig::new(Duration::ZERO, Some(Duration::ZERO));
        rig.decode(300);
        rig.present();
        for _ in 0..50 {
            rig.advance(ms(20), true);
            rig.present();
        }
        let at = rig.clock();
        let shown = rig.present();
        for _ in 0..100 {
            rig.advance(ms(20), false);
            assert_eq!(rig.present(), shown);
        }
        assert_eq!(rig.clock(), at);
    }

    #[test]
    fn pause_and_resume_keep_the_media_time() {
        let mut rig = Rig::new(Duration::ZERO, Some(Duration::ZERO));
        rig.decode(300);
        rig.present();
        for _ in 0..50 {
            rig.advance(ms(20), true);
            rig.present();
        }
        rig.scheduler.pause_at(rig.wall);
        let paused = rig.clock();
        let shown = rig.present();
        rig.advance(ms(3_000), false);
        assert_eq!(rig.clock(), paused);
        assert_eq!(rig.present(), shown);
        rig.scheduler.start_at(rig.wall);
        assert!(rig.clock().abs_diff(paused) <= STEP);
        let worst = worst_offset(&mut rig, 50, ms(20));
        assert!(worst <= STEP + ms(20), "{worst:?}");
    }

    #[test]
    fn audio_does_not_start_before_the_first_picture_after_a_seek() {
        let mut rig = Rig::new(Duration::ZERO, Some(Duration::ZERO));
        rig.decode(10);
        rig.present();
        rig.queue.flush();
        rig.scheduler.seek_at(rig.wall, ms(90_000));
        assert!(rig.audio.playback_epoch().is_none());
        rig.advance(ms(400), false);
        assert!(rig.present().is_none());
        assert!(
            rig.audio.playback_epoch().is_none(),
            "audio opened before any picture"
        );
        rig.next_pts = ms(90_000);
        rig.decode(5);
        assert_eq!(rig.present(), Some(ms(90_000)));
        assert!(rig.audio.playback_epoch().is_some());
    }

    #[test]
    fn a_seek_shows_the_first_frame_at_once_and_follows_the_device_after() {
        let mut rig = Rig::new(Duration::ZERO, Some(Duration::ZERO));
        rig.decode(100);
        rig.present();
        rig.queue.flush();
        rig.scheduler.seek_at(rig.wall, ms(90_000));
        rig.next_pts = ms(90_240);
        rig.decode(200);
        assert_eq!(rig.present(), Some(ms(90_240)));
        rig.audio.set_audio_base_pts(ms(90_000));
        rig.advance(ms(300), true);
        let worst = worst_offset(&mut rig, 100, ms(20));
        assert!(worst <= STEP + ms(20), "{worst:?}");
    }

    #[test]
    fn frames_arriving_in_presentation_order_are_each_shown_or_skipped_never_repeated() {
        let mut rig = Rig::new(Duration::ZERO, Some(Duration::ZERO));
        rig.decode(250);
        let mut last = None;
        for _ in 0..400 {
            rig.advance(ms(16), true);
            if let Some(pts) = rig.present() {
                if let Some(prev) = last {
                    assert!(pts >= prev, "{pts:?} after {prev:?}");
                }
                last = Some(pts);
            }
        }
    }

    #[test]
    fn a_double_speed_device_keeps_the_video_at_the_device_pace() {
        let mut rig = Rig::new(Duration::ZERO, Some(Duration::ZERO));
        rig.audio.set_speed(2.0);
        rig.decode(400);
        rig.present();
        rig.advance(ms(20), true);
        let worst = worst_offset(&mut rig, 200, ms(20));
        assert!(worst <= STEP + ms(20), "{worst:?}");
        assert!(rig.clock() > ms(3_000));
    }
}
