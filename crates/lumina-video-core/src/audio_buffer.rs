use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub fn is_server_host(name: &str) -> bool {
    matches!(name, "PulseAudio" | "PipeWire" | "JACK")
}

pub const P99_DENOMINATOR: usize = 100;
pub const TAIL_EVENTS_NEEDED: usize = 50;
pub const REFILLS_NEEDED: usize = TAIL_EVENTS_NEEDED * P99_DENOMINATOR;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefillGap {
    pub p99: Duration,
    pub span: Duration,
}

#[derive(Debug, Default)]
pub struct GapTracker {
    last: Option<Duration>,
    gaps: VecDeque<Duration>,
}

impl GapTracker {
    pub fn note(&mut self, now: Duration) {
        if let Some(last) = self.last {
            if self.gaps.len() == REFILLS_NEEDED {
                self.gaps.pop_front();
            }
            self.gaps.push_back(now.saturating_sub(last));
        }
        self.last = Some(now);
    }

    pub fn measured(&self) -> Option<RefillGap> {
        if self.gaps.len() < REFILLS_NEEDED {
            return None;
        }
        let mut sorted: Vec<Duration> = self.gaps.iter().copied().collect();
        sorted.sort();
        let p99 = sorted[sorted.len() * (P99_DENOMINATOR - 1) / P99_DENOMINATOR];
        Some(RefillGap {
            p99,
            span: self.gaps.iter().sum(),
        })
    }
}

pub fn settle_window(period: Option<Duration>, gap: RefillGap) -> Duration {
    gap.span.max(period.unwrap_or_default() * P99_DENOMINATOR as u32)
}

pub fn first_window_floor(prefill_samples: usize, channels: u16) -> u32 {
    (prefill_samples / usize::from(channels.max(1))).min(u32::MAX as usize) as u32
}

pub fn frames_covering(gap: Duration, rate: u32) -> u32 {
    ((gap.as_micros() * u128::from(rate)).div_ceil(1_000_000)).min(u128::from(u32::MAX)) as u32
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferChoice {
    DeviceDefault,
    Fixed(u32),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferDecision {
    pub choice: BufferChoice,
    pub reason: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Trial {
    pub frames: u32,
    pub underruns: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BufferHistory {
    pub devices: BTreeMap<String, Vec<Trial>>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Refusals {
    pub sizes: Vec<(u32, String)>,
    pub accepted_range: Option<(u32, u32)>,
    pub default_refused: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct AudioBufferPolicy {
    pub history: BufferHistory,
    pub history_path: Option<PathBuf>,
    pub forced: Option<BufferChoice>,
    pub callback_frames: Arc<AtomicUsize>,
    pub refusals: Arc<Mutex<BTreeMap<String, Refusals>>>,
    pub server_floor: Option<u32>,
    pub learned: Arc<Mutex<BufferHistory>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TuneVerdict {
    Wait,
    Settled { choice: BufferChoice, underruns: u64 },
    StepUp { choice: BufferChoice, underruns: u64, reason: String },
}

#[derive(Debug, Clone)]
pub struct BufferTuner {
    choice: BufferChoice,
    period: Option<Duration>,
    ring_span: Duration,
    began: Option<(Duration, u64)>,
    done: bool,
}

impl BufferTuner {
    pub fn new(choice: BufferChoice, rate: u32, ring_span: Duration) -> Self {
        let period = match choice {
            BufferChoice::Fixed(frames) if rate > 0 => {
                Some(Duration::from_micros(u64::from(frames) * 1_000_000 / u64::from(rate)))
            }
            _ => None,
        };
        Self {
            choice,
            period,
            ring_span,
            began: None,
            done: false,
        }
    }

    pub fn is_done(&self) -> bool {
        self.done
    }

    pub fn finish(&mut self) {
        self.done = true;
    }

    pub fn window(&self, gap: RefillGap) -> Duration {
        settle_window(self.period, gap)
    }

    pub fn observe(
        &mut self,
        now: Duration,
        underruns: u64,
        refill_gap: Option<RefillGap>,
    ) -> TuneVerdict {
        if self.done {
            return TuneVerdict::Wait;
        }
        let (start, base) = *self.began.get_or_insert((now, underruns));
        let elapsed = now.saturating_sub(start);
        let heard = underruns.saturating_sub(base);
        if heard > 0 && elapsed >= self.ring_span.max(self.period.unwrap_or_default()) {
            return TuneVerdict::StepUp {
                choice: self.choice,
                underruns: heard,
                reason: format!(
                    "{:?} underran {heard} times in {} ms of playback",
                    self.choice,
                    elapsed.as_millis()
                ),
            };
        }
        let Some(gap) = refill_gap else {
            return TuneVerdict::Wait;
        };
        if heard == 0 && elapsed >= self.window(gap) {
            self.done = true;
            return TuneVerdict::Settled {
                choice: self.choice,
                underruns: 0,
            };
        }
        TuneVerdict::Wait
    }
}

#[derive(Debug, Clone, Copy)]
pub struct StreamTiming {
    pub rate: u32,
    pub ring_span: Duration,
}

pub struct TuningSession<S> {
    device: String,
    range: Option<(u32, u32)>,
    rate: u32,
    ring_span: Duration,
    policy: AudioBufferPolicy,
    tuner: BufferTuner,
    choice: BufferChoice,
    sink: S,
    build: Box<dyn FnMut(BufferChoice) -> Result<S, String> + Send>,
}

impl<S> TuningSession<S> {
    pub fn new(
        device: &str,
        range: Option<(u32, u32)>,
        timing: StreamTiming,
        policy: AudioBufferPolicy,
        choice: BufferChoice,
        sink: S,
        build: Box<dyn FnMut(BufferChoice) -> Result<S, String> + Send>,
    ) -> Self {
        let StreamTiming { rate, ring_span } = timing;
        Self {
            device: device.to_string(),
            range,
            rate,
            ring_span,
            policy,
            tuner: BufferTuner::new(choice, rate, ring_span),
            choice,
            sink,
            build,
        }
    }

    pub fn sink(&self) -> &S {
        &self.sink
    }

    pub fn choice(&self) -> BufferChoice {
        self.choice
    }

    pub fn is_settled(&self) -> bool {
        self.tuner.is_done()
    }

    pub fn tick(
        &mut self,
        now: Duration,
        underruns: u64,
        gap: Option<RefillGap>,
    ) -> Option<String> {
        if let (Some(g), Some(floor)) = (gap, self.policy.server_floor.as_mut()) {
            *floor = frames_covering(g.p99, self.rate);
        }
        match self.tuner.observe(now, underruns, gap) {
            TuneVerdict::Wait => None,
            TuneVerdict::Settled { choice, underruns } => {
                self.policy.record_trial(&self.device, choice, underruns);
                let window = gap.map(|g| self.tuner.window(g).as_millis()).unwrap_or(0);
                Some(format!(
                    "{}: {choice:?} ran {window} ms without an underrun and is kept",
                    self.device
                ))
            }
            TuneVerdict::StepUp {
                choice,
                underruns,
                reason,
            } => {
                self.policy.record_trial(&self.device, choice, underruns);
                match choice {
                    BufferChoice::Fixed(frames) => {
                        self.policy.note_refused(&self.device, frames, &reason)
                    }
                    BufferChoice::DeviceDefault => {
                        self.policy.note_default_refused(&self.device, &reason)
                    }
                }
                let next = self.policy.choose(&self.device, self.range).choice;
                if next == choice {
                    self.tuner.finish();
                    return Some(format!(
                        "{}: {reason}, and no other size is left to try",
                        self.device
                    ));
                }
                match (self.build)(next) {
                    Ok(sink) => {
                        self.sink = sink;
                        self.choice = next;
                        self.tuner = BufferTuner::new(next, self.rate, self.ring_span);
                        Some(format!(
                            "{}: {reason}, stepping to {next:?}",
                            self.device
                        ))
                    }
                    Err(e) => {
                        if let BufferChoice::Fixed(frames) = next {
                            self.policy.note_refused(&self.device, frames, &e);
                        }
                        self.tuner.finish();
                        Some(format!(
                            "{}: {reason}, but {next:?} could not be built ({e}), staying",
                            self.device
                        ))
                    }
                }
            }
        }
    }
}

pub fn accepted_range_in(error: &str) -> Option<(u32, u32)> {
    let tail = error.split("supported range").nth(1)?;
    let (min, max) = tail.trim().split_once("..=")?;
    let digits = |s: &str| {
        s.chars()
            .take_while(|c| c.is_ascii_digit())
            .collect::<String>()
            .parse::<u32>()
            .ok()
    };
    let max_digits: String = max.chars().take_while(|c| c.is_ascii_digit()).collect();
    Some((digits(min)?, max_digits.parse().ok()?))
}

pub fn plan(
    device: &str,
    range: Option<(u32, u32)>,
    history: &BufferHistory,
    refusals: &Refusals,
) -> Vec<BufferDecision> {
    plan_hosted(device, range, history, refusals, None)
}

fn default_failed(device: &str, history: &BufferHistory, refusals: &Refusals) -> bool {
    refusals.default_refused.is_some()
        || history
            .devices
            .get(device)
            .is_some_and(|t| t.iter().any(|t| t.frames == 0 && t.underruns > 0))
}

pub fn plan_hosted(
    device: &str,
    range: Option<(u32, u32)>,
    history: &BufferHistory,
    refusals: &Refusals,
    server_floor: Option<u32>,
) -> Vec<BufferDecision> {
    let default = |reason: String| BufferDecision {
        choice: BufferChoice::DeviceDefault,
        reason,
    };
    let mut out: Vec<BufferDecision> = Vec::new();
    let Some((reported_min, reported_max)) = range else {
        out.push(default(format!(
            "{device} reports no buffer range, using its default buffer"
        )));
        return out;
    };
    let (min, max) = match refusals.accepted_range {
        Some((lo, hi)) => (reported_min.max(lo), reported_max.min(hi)),
        None => (reported_min, reported_max),
    };
    let min = match server_floor {
        Some(floor) => min.max(floor),
        None => min,
    };
    let refused = |frames: u32| {
        refusals.sizes.iter().any(|(f, _)| *f == frames)
            || history
                .devices
                .get(device)
                .is_some_and(|t| t.iter().any(|t| t.frames == frames && t.underruns > 0))
    };
    if min <= max {
        let mut candidates = Vec::new();
        let measured = decide(device, Some((min, max)), history);
        if server_floor.is_none() || history.devices.contains_key(device) {
            candidates.push(measured);
        }
        candidates.extend(ladder(min, max).into_iter().map(|frames| BufferDecision {
            choice: BufferChoice::Fixed(frames),
            reason: match server_floor {
                Some(floor) => format!(
                    "{device}: {frames} frames, a sound server's own default buffer can hold seconds of audio, so the ladder starts at the larger of the device minimum and the measured refill gap ({floor} frames)"
                ),
                None => format!("{device}: {frames} frames is the next size in its range"),
            },
        }));
        for c in candidates {
            let skip = match c.choice {
                BufferChoice::Fixed(frames) => {
                    refused(frames) || out.iter().any(|o| o.choice == c.choice)
                }
                BufferChoice::DeviceDefault => true,
            };
            if !skip {
                out.push(c);
            }
        }
    }
    if !default_failed(device, history, refusals) || out.is_empty() {
        out.push(default(format!(
            "{device}: every fixed size was refused or none is offered, using its default buffer"
        )));
    }
    out
}

impl AudioBufferPolicy {
    pub fn from_history_file(path: Option<&Path>) -> Self {
        Self {
            history: load_history(path),
            history_path: path.map(Path::to_path_buf),
            ..Self::default()
        }
    }

    pub fn with_server_floor(&self, floor: Option<u32>) -> Self {
        Self {
            server_floor: floor,
            ..self.clone()
        }
    }

    pub fn merged_history(&self) -> BufferHistory {
        let mut all = self.history.clone();
        let learned = self.learned.lock().unwrap_or_else(|e| e.into_inner());
        for (device, trials) in &learned.devices {
            all.devices.entry(device.clone()).or_default().extend(trials.iter().copied());
        }
        all
    }

    pub fn record_trial(&self, device: &str, choice: BufferChoice, underruns: u64) {
        let frames = match choice {
            BufferChoice::Fixed(f) => f,
            BufferChoice::DeviceDefault => 0,
        };
        self.learned
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .devices
            .entry(device.to_string())
            .or_default()
            .push(Trial { frames, underruns });
        if let Some(path) = &self.history_path {
            if let Err(e) = save_history(path, &self.merged_history()) {
                tracing::warn!("audio buffer history not saved: {e}");
            }
        }
    }

    pub fn note_default_refused(&self, device: &str, reason: &str) {
        self.refusals
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(device.to_string())
            .or_default()
            .default_refused = Some(reason.to_string());
    }

    pub fn from_environment() -> Self {
        let path = std::env::var_os("LUMINA_AUDIO_HISTORY").map(PathBuf::from);
        Self::from_history_file(path.as_deref())
    }

    pub fn forcing(choice: BufferChoice) -> Self {
        Self {
            forced: Some(choice),
            ..Self::default()
        }
    }

    pub fn choose(&self, device: &str, range: Option<(u32, u32)>) -> BufferDecision {
        match self.forced {
            Some(choice) => BufferDecision {
                choice,
                reason: format!("{device}: the size was set by the caller"),
            },
            None => self.plan_for(device, range).remove(0),
        }
    }

    pub fn refusals_of(&self, device: &str) -> Refusals {
        self.refusals
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(device)
            .cloned()
            .unwrap_or_default()
    }

    pub fn plan_for(&self, device: &str, range: Option<(u32, u32)>) -> Vec<BufferDecision> {
        plan_hosted(
            device,
            range,
            &self.merged_history(),
            &self.refusals_of(device),
            self.server_floor,
        )
    }

    pub fn describe_plan(&self, device: &str, range: Option<(u32, u32)>) -> Vec<String> {
        let refusals = self.refusals_of(device);
        let mut lines: Vec<String> = self
            .plan_for(device, range)
            .iter()
            .map(|d| format!("{:?}: {}", d.choice, d.reason))
            .collect();
        for (frames, why) in &refusals.sizes {
            lines.push(format!("rejected Fixed({frames}): {why}"));
        }
        if let Some(why) = &refusals.default_refused {
            lines.push(format!("rejected DeviceDefault: {why}"));
        }
        lines
    }

    pub fn note_refused(&self, device: &str, frames: u32, error: &str) {
        let mut all = self.refusals.lock().unwrap_or_else(|e| e.into_inner());
        let entry = all.entry(device.to_string()).or_default();
        if !entry.sizes.iter().any(|(f, _)| *f == frames) {
            entry.sizes.push((frames, error.to_string()));
        }
        if let Some(range) = accepted_range_in(error) {
            entry.accepted_range = Some(range);
        }
    }

    pub fn note_callback_frames(&self, frames: usize) {
        self.callback_frames.fetch_max(frames, Ordering::Relaxed);
    }

    pub fn take_callback_frames(&self) -> usize {
        self.callback_frames.swap(0, Ordering::Relaxed)
    }
}

pub fn output_accepted(written: usize, still_queued: usize) -> bool {
    written > 0 && still_queued < written
}

pub fn ladder(min: u32, max: u32) -> Vec<u32> {
    let mut out = Vec::new();
    let mut frames = min.max(1);
    while frames <= max {
        out.push(frames);
        let next = frames.saturating_mul(2);
        if next == frames {
            break;
        }
        frames = next;
    }
    out
}

pub fn decide(
    device: &str,
    range: Option<(u32, u32)>,
    history: &BufferHistory,
) -> BufferDecision {
    let Some((min, max)) = range else {
        return BufferDecision {
            choice: BufferChoice::DeviceDefault,
            reason: format!("{device} reports no buffer range, using its default buffer"),
        };
    };
    let Some(trials) = history.devices.get(device) else {
        return BufferDecision {
            choice: BufferChoice::Fixed(min.max(1)),
            reason: format!(
                "{device} has no measured history, starting at the smallest size it reports ({}) because its default buffer can hold seconds of audio",
                min.max(1)
            ),
        };
    };
    let best = trials
        .iter()
        .filter(|t| t.underruns == 0 && t.frames >= min && t.frames <= max)
        .map(|t| t.frames)
        .min();
    match best {
        Some(frames) => BufferDecision {
            choice: BufferChoice::Fixed(frames),
            reason: format!("{device}: the smallest measured size with no underruns is {frames} frames"),
        },
        None => BufferDecision {
            choice: BufferChoice::Fixed(min.max(1)),
            reason: format!(
                "{device}: no measured size in {min} to {max} frames ran without underruns, starting at the smallest size it reports ({}) because its default buffer can hold seconds of audio",
                min.max(1)
            ),
        },
    }
}

pub fn parse_history(text: &str) -> BufferHistory {
    let mut history = BufferHistory::default();
    for line in text.lines() {
        let mut parts = line.rsplitn(3, '\t');
        let (Some(under), Some(frames), Some(device)) = (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        let (Ok(frames), Ok(underruns)) = (frames.parse(), under.parse()) else {
            continue;
        };
        history
            .devices
            .entry(device.to_string())
            .or_default()
            .push(Trial { frames, underruns });
    }
    history
}

pub fn render_history(history: &BufferHistory) -> String {
    let mut out = String::new();
    for (device, trials) in &history.devices {
        for t in trials {
            out.push_str(&format!("{device}\t{}\t{}\n", t.frames, t.underruns));
        }
    }
    out
}

pub fn load_history(path: Option<&Path>) -> BufferHistory {
    path.and_then(|p| std::fs::read_to_string(p).ok())
        .map(|t| parse_history(&t))
        .unwrap_or_default()
}

pub fn save_history(path: &Path, history: &BufferHistory) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    std::fs::write(path, render_history(history)).map_err(|e| e.to_string())
}

#[cfg(all(feature = "device-audio", target_os = "linux"))]
pub fn measure_device(
    device: cpal::Device,
    seconds_per_size: u64,
    mut progress: impl FnMut(Trial),
) -> Result<Vec<Trial>, String> {
    use cpal::traits::DeviceTrait;
    let config = device
        .default_output_config()
        .map_err(|e| format!("no default output config: {e}"))?;
    let range = config.buffer_size();
    let (min, max) = match range {
        cpal::SupportedBufferSize::Range { min, max } => (*min, *max),
        cpal::SupportedBufferSize::Unknown => {
            return Err("the device reports no buffer range, nothing to measure".into())
        }
    };
    let mut trials = Vec::new();
    for frames in ladder(min, max) {
        if let Ok(t) = run_trial(device.clone(), frames, seconds_per_size) {
            progress(t);
            trials.push(t);
        }
    }
    Ok(trials)
}

#[cfg(all(feature = "device-audio", target_os = "linux"))]
fn run_trial(device: cpal::Device, frames: u32, seconds: u64) -> Result<Trial, String> {
    use crate::audio::{AudioHandle, AudioPlayer};
    use crate::audio_ring_buffer::RingBufferConfig;
    use std::time::{Duration, Instant};
    let handle = AudioHandle::new();
    let policy = AudioBufferPolicy::forcing(BufferChoice::Fixed(frames));
    let (mut player, producer) = AudioPlayer::new_ring_buffer_on_device(
        device,
        RingBufferConfig::for_vod(48_000, 2),
        Some(handle.clone()),
        None,
        2,
        &policy,
    )?;
    let rate = player.device_sample_rate();
    let channels = player.channels();
    handle.set_audio_format(rate, u32::from(channels));
    handle.set_audio_base_pts(Duration::ZERO);
    handle.start_playback_epoch();
    let chunk = crate::audio_output::tone(0.02, 440.0, 0.05, rate, channels);
    let per_second = (rate as usize) * usize::from(channels);
    let mut written = 0usize;
    while written < per_second / 4 {
        producer.write(&chunk);
        written += chunk.len();
    }
    player.play();
    let end = Instant::now() + Duration::from_secs(seconds);
    while Instant::now() < end {
        if producer.fill_level() < per_second / 4 {
            producer.write(&chunk);
        } else {
            std::thread::sleep(Duration::from_millis(2));
        }
    }
    player.pause();
    let delivered = policy.take_callback_frames();
    if delivered > (frames as usize).saturating_mul(2).max(frames as usize + 64) {
        return Err(format!(
            "asked for {frames} frames but the device delivered {delivered} per callback, the request was not honoured"
        ));
    }
    Ok(Trial {
        frames,
        underruns: handle.underruns(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_ring_buffer::RingBufferConfig;

    fn history(device: &str, trials: &[(u32, u64)]) -> BufferHistory {
        let mut h = BufferHistory::default();
        h.devices.insert(
            device.into(),
            trials
                .iter()
                .map(|(frames, underruns)| Trial {
                    frames: *frames,
                    underruns: *underruns,
                })
                .collect(),
        );
        h
    }

    #[test]
    fn the_window_covers_every_refill_the_estimate_used_and_as_many_callbacks_as_refills() {
        let ms = Duration::from_millis;
        let gap = |p99, span| RefillGap { p99: ms(p99), span: ms(span) };
        assert_eq!(settle_window(Some(ms(3)), gap(20, 20_000)), ms(20_000));
        assert_eq!(settle_window(Some(ms(3_000)), gap(68, 20_000)), ms(300_000));
        assert_eq!(settle_window(None, gap(20, 25_000)), ms(25_000));
        assert_eq!(frames_covering(ms(68), 48_000), 3_264);
        assert_eq!(frames_covering(ms(0), 48_000), 0);
    }

    #[test]
    fn nothing_is_measured_until_the_tracker_holds_the_derived_number_of_refills() {
        let mut g = GapTracker::default();
        let mut t = Duration::ZERO;
        assert!(g.measured().is_none());
        for i in 0..=REFILLS_NEEDED {
            assert!(g.measured().is_none() || i == REFILLS_NEEDED, "measured too early at {i}");
            t += if i % 50 == 0 { Duration::from_millis(68) } else { Duration::from_millis(20) };
            g.note(t);
        }
        let m = g.measured().unwrap();
        assert_eq!(m.p99, Duration::from_millis(68));
        assert!(m.span > Duration::from_secs(20));
        let mut t2 = BufferTuner::new(BufferChoice::Fixed(128), 48_000, Duration::from_millis(500));
        assert_eq!(t2.observe(Duration::from_secs(1_000), 0, None), TuneVerdict::Wait);
        let mut t3 = BufferTuner::new(BufferChoice::Fixed(128), 48_000, Duration::from_millis(500));
        assert_eq!(t3.observe(Duration::ZERO, 0, None), TuneVerdict::Wait);
        assert!(matches!(
            t3.observe(Duration::from_millis(600), 7, None),
            TuneVerdict::StepUp { underruns: 7, .. }
        ));
    }

    struct Lcg(u64);

    impl Lcg {
        fn unit(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    fn modelled_p99_spread(refills: usize, windows: usize, period: Duration) -> Duration {
        let mut rng = Lcg(0x9e37_79b9_7f4a_7c15);
        let mut p99s = Vec::new();
        for _ in 0..windows {
            let mut g = GapTracker::default();
            let mut now = Duration::ZERO;
            g.note(now);
            let mut sorted: Vec<Duration> = Vec::new();
            for _ in 0..refills {
                let stall = if rng.unit() < 0.03 { period.mul_f64(4.0 * rng.unit()) } else { Duration::ZERO };
                let gap = period + stall;
                now += gap;
                sorted.push(gap);
            }
            sorted.sort();
            p99s.push(sorted[sorted.len() * (P99_DENOMINATOR - 1) / P99_DENOMINATOR]);
            let _ = g;
        }
        *p99s.iter().max().unwrap() - *p99s.iter().min().unwrap()
    }

    #[test]
    fn the_refill_count_is_the_smallest_where_the_p99_holds_still_to_one_producer_period() {
        let period = Duration::from_micros(21_333);
        let spread = |n| modelled_p99_spread(n, 200, period);
        let few = spread(P99_DENOMINATOR);
        let derived = spread(REFILLS_NEEDED);
        let fewer_tail_events = spread(REFILLS_NEEDED / 2);
        assert!(few > period, "{few:?} with {P99_DENOMINATOR} refills");
        assert!(derived <= period, "{derived:?} with {REFILLS_NEEDED} refills");
        assert!(fewer_tail_events > period, "{fewer_tail_events:?} with {} refills", REFILLS_NEEDED / 2);
    }

    #[test]
    fn print_spreads() {
        let period = Duration::from_micros(21_333);
        for n in [100usize, 300, 1_000, 3_000, 10_000, 30_000, 100_000] {
            eprintln!("SPREAD {n} {:?}", modelled_p99_spread(n, 200, period));
        }
    }

    #[test]
    fn a_server_host_never_starts_on_its_own_default_buffer_and_keeps_it_as_the_last_candidate() {
        let ring = RingBufferConfig::for_vod(48_000, 2);
        let floor = first_window_floor(ring.prefill_samples, 2);
        assert_eq!(floor, 2_400);
        let policy = AudioBufferPolicy::default().with_server_floor(Some(floor));
        let range = Some((1, 100_000));
        let plan = policy.plan_for("pulse sink", range);
        assert_eq!(plan[0].choice, BufferChoice::Fixed(2_400));
        assert!(plan[0].reason.contains("can hold seconds"), "{}", plan[0].reason);
        assert_eq!(plan.last().unwrap().choice, BufferChoice::DeviceDefault);
        assert_eq!(
            plan.iter().filter(|d| d.choice == BufferChoice::DeviceDefault).count(),
            1
        );
        let measured = AudioBufferPolicy::default()
            .with_server_floor(Some(frames_covering(Duration::from_millis(68), 48_000)));
        assert_eq!(measured.choose("pulse sink", range).choice, BufferChoice::Fixed(3_264));
        assert_eq!(
            measured.plan_for("pulse sink", range).last().unwrap().choice,
            BufferChoice::DeviceDefault
        );
        policy.note_default_refused("pulse sink", "underran");
        let after = policy.plan_for("pulse sink", range);
        assert!(after.iter().all(|d| d.choice != BufferChoice::DeviceDefault));
        assert!(policy
            .describe_plan("pulse sink", range)
            .iter()
            .any(|l| l.contains("rejected DeviceDefault")));
        let hardware = AudioBufferPolicy::default().plan_for("alsa", range);
        assert_eq!(hardware[0].choice, BufferChoice::Fixed(1));
    }

    fn fake_session(
        threshold: u32,
        policy: &AudioBufferPolicy,
        builds: Arc<Mutex<Vec<BufferChoice>>>,
    ) -> TuningSession<BufferChoice> {
        let range = Some((128, 4096));
        let first = policy.choose("tv", range).choice;
        let log = builds.clone();
        TuningSession::new(
            "tv",
            range,
            StreamTiming { rate: 48_000, ring_span: Duration::from_millis(500) },
            policy.clone(),
            first,
            first,
            Box::new(move |c| {
                log.lock().unwrap().push(c);
                let _ = threshold;
                Ok(c)
            }),
        )
    }

    fn run_fake(
        session: &mut TuningSession<BufferChoice>,
        threshold: u32,
        seconds: u64,
    ) -> Vec<String> {
        let mut notes = Vec::new();
        let mut underruns = 0u64;
        for step in 0..seconds * 10 {
            let now = Duration::from_millis(step * 100);
            let below = match session.choice() {
                BufferChoice::Fixed(f) => f < threshold,
                BufferChoice::DeviceDefault => true,
            };
            if below {
                underruns += 3;
            }
            if let Some(n) = session.tick(
                now,
                underruns,
                Some(RefillGap { p99: Duration::from_millis(20), span: Duration::from_secs(8) }),
            ) {
                notes.push(n);
            }
        }
        notes
    }

    #[test]
    fn a_sink_that_underruns_below_a_threshold_is_rebuilt_one_rung_up_until_it_settles() {
        let dir = std::env::temp_dir().join(format!("lumina-tune-{}", std::process::id()));
        let file = dir.join("h.tsv");
        let policy = AudioBufferPolicy::from_history_file(Some(&file));
        let builds = Arc::new(Mutex::new(Vec::new()));
        let mut session = fake_session(512, &policy, builds.clone());
        let notes = run_fake(&mut session, 512, 80);
        assert_eq!(
            *builds.lock().unwrap(),
            vec![BufferChoice::Fixed(256), BufferChoice::Fixed(512)]
        );
        assert_eq!(session.choice(), BufferChoice::Fixed(512));
        assert!(session.is_settled());
        assert!(notes.iter().any(|n| n.contains("stepping to Fixed(256)")), "{notes:?}");
        assert!(notes.iter().any(|n| n.contains("is kept")), "{notes:?}");
        let saved = load_history(Some(&file));
        let trials = &saved.devices["tv"];
        assert!(trials.contains(&Trial { frames: 128, underruns: 3 * 20 }) || trials.iter().any(|t| t.frames == 128 && t.underruns > 0));
        assert!(trials.contains(&Trial { frames: 512, underruns: 0 }));
        let next_boot = AudioBufferPolicy::from_history_file(Some(&file));
        assert_eq!(next_boot.choose("tv", Some((128, 4096))).choice, BufferChoice::Fixed(512));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_settled_device_is_not_stepped_again_and_a_failed_build_stays_put() {
        let policy = AudioBufferPolicy::default();
        let builds = Arc::new(Mutex::new(Vec::new()));
        let mut session = fake_session(0, &policy, builds.clone());
        let notes = run_fake(&mut session, 0, 40);
        assert!(session.is_settled());
        assert_eq!(session.choice(), BufferChoice::Fixed(128));
        assert_eq!(notes.len(), 1, "{notes:?}");
        assert!(builds.lock().unwrap().is_empty());
        let range = Some((128, 4096));
        let first = policy.choose("bad", range).choice;
        let mut broken = TuningSession::new(
            "bad",
            range,
            StreamTiming { rate: 48_000, ring_span: Duration::from_millis(500) },
            policy.clone(),
            first,
            first,
            Box::new(|_| Err("stream refused".to_string())),
        );
        let notes = run_fake(&mut broken, 1_000_000, 30);
        assert!(broken.is_settled());
        assert_eq!(broken.choice(), first);
        assert!(notes.iter().any(|n| n.contains("could not be built")), "{notes:?}");
    }

    #[test]
    fn a_range_the_builder_refuses_is_replanned_from_the_accepted_range_and_remembered() {
        let policy = AudioBufferPolicy::default();
        let reported = Some((2, 4096));
        assert_eq!(policy.choose("tv", reported).choice, BufferChoice::Fixed(2));
        let error = "Failed to build cpal stream: Buffer size 2 is not in the supported range 128..=256";
        assert_eq!(accepted_range_in(error), Some((128, 256)));
        policy.note_refused("tv", 2, error);
        let plan = policy.plan_for("tv", reported);
        let choices: Vec<_> = plan.iter().map(|d| d.choice).collect();
        assert_eq!(
            choices,
            vec![
                BufferChoice::Fixed(128),
                BufferChoice::Fixed(256),
                BufferChoice::DeviceDefault
            ]
        );
        assert_eq!(policy.choose("tv", reported).choice, BufferChoice::Fixed(128));
        assert_eq!(policy.choose("other", reported).choice, BufferChoice::Fixed(2));
        let lines = policy.describe_plan("tv", reported);
        assert!(lines.iter().any(|l| l.contains("rejected Fixed(2)") && l.contains("128..=256")));
    }

    #[test]
    fn a_refusal_without_a_range_drops_only_that_size_and_the_default_is_always_last() {
        let policy = AudioBufferPolicy::default();
        policy.note_refused("tv", 128, "Buffer size 128 not accepted");
        let plan = policy.plan_for("tv", Some((128, 512)));
        let choices: Vec<_> = plan.iter().map(|d| d.choice).collect();
        assert_eq!(
            choices,
            vec![
                BufferChoice::Fixed(256),
                BufferChoice::Fixed(512),
                BufferChoice::DeviceDefault
            ]
        );
        policy.note_refused("tv", 256, "x");
        policy.note_refused("tv", 512, "x");
        let plan = policy.plan_for("tv", Some((128, 512)));
        assert_eq!(plan.len(), 1);
        assert_eq!(plan[0].choice, BufferChoice::DeviceDefault);
    }

    #[test]
    fn a_device_with_no_history_starts_at_the_smallest_size_it_reports_and_says_so() {
        let d = decide("fresh", Some((1, 4096)), &BufferHistory::default());
        assert_eq!(d.choice, BufferChoice::Fixed(1));
        assert!(d.reason.contains("smallest size it reports"), "{}", d.reason);
        let d = decide("fresh", Some((128, 256)), &BufferHistory::default());
        assert_eq!(d.choice, BufferChoice::Fixed(128));
        let none_clean = history("sink", &[(64, 5), (128, 2)]);
        let d = decide("sink", Some((1, 4096)), &none_clean);
        assert_eq!(d.choice, BufferChoice::Fixed(1));
    }

    #[test]
    fn output_accepts_samples_when_the_ring_drained_even_if_none_are_audible_yet() {
        assert!(output_accepted(96_000, 0));
        assert!(output_accepted(96_000, 40_000));
        assert!(!output_accepted(96_000, 96_000));
        assert!(!output_accepted(0, 0));
    }

    #[test]
    fn the_ladder_doubles_from_the_device_minimum_inside_its_range() {
        assert_eq!(ladder(1, 2097152).len(), 22);
        assert_eq!(ladder(128, 256), vec![128, 256]);
        assert_eq!(ladder(100, 150), vec![100]);
        assert!(ladder(512, 256).is_empty());
    }

    #[test]
    fn the_smallest_size_without_underruns_wins() {
        let h = history("sink", &[(64, 12), (128, 3), (256, 0), (512, 0)]);
        let d = decide("sink", Some((1, 4096)), &h);
        assert_eq!(d.choice, BufferChoice::Fixed(256));
        assert!(d.reason.contains("256"));
    }

    #[test]
    fn a_device_with_no_clean_size_or_no_history_or_no_range_uses_its_default_and_says_why() {
        let none_clean = history("sink", &[(64, 5), (128, 2)]);
        let d = decide("sink", Some((1, 4096)), &none_clean);
        assert_eq!(d.choice, BufferChoice::Fixed(1));
        assert!(d.reason.contains("without underruns"));
        let d = decide("other", Some((1, 4096)), &none_clean);
        assert_eq!(d.choice, BufferChoice::Fixed(1));
        assert!(d.reason.contains("smallest size it reports"));
        let d = decide("sink", None, &none_clean);
        assert_eq!(d.choice, BufferChoice::DeviceDefault);
        assert!(d.reason.contains("no buffer range"));
    }

    #[test]
    fn a_measured_size_outside_the_current_range_is_ignored() {
        let h = history("sink", &[(64, 0)]);
        let d = decide("sink", Some((128, 256)), &h);
        assert_eq!(d.choice, BufferChoice::Fixed(128));
        assert!(d.reason.contains("without underruns"), "{}", d.reason);
    }

    #[test]
    fn the_history_file_round_trips_device_names_with_spaces_and_commas() {
        let h = history("Focusrite Scarlett 2i2, Pro", &[(128, 0), (256, 1)]);
        assert_eq!(parse_history(&render_history(&h)), h);
        assert_eq!(parse_history("garbage\n\t\t\nx\t1"), BufferHistory::default());
    }

    #[test]
    fn two_policies_never_see_each_others_forced_size_or_history() {
        let forced = AudioBufferPolicy::forcing(BufferChoice::Fixed(384));
        let measured = AudioBufferPolicy {
            history: history("sink", &[(256, 0)]),
            ..AudioBufferPolicy::default()
        };
        let plain = AudioBufferPolicy::default();
        assert_eq!(forced.choose("sink", Some((1, 8192))).choice, BufferChoice::Fixed(384));
        assert_eq!(measured.choose("sink", Some((1, 8192))).choice, BufferChoice::Fixed(256));
        assert_eq!(plain.choose("sink", Some((1, 8192))).choice, BufferChoice::Fixed(1));
    }

    #[test]
    fn a_history_file_is_loaded_from_the_path_it_is_given_and_a_missing_one_is_empty() {
        let dir = std::env::temp_dir().join(format!("lumina-hist-{}", std::process::id()));
        let file = dir.join("h.tsv");
        let h = history("sink", &[(512, 0)]);
        save_history(&file, &h).unwrap();
        assert_eq!(load_history(Some(&file)), h);
        assert_eq!(load_history(Some(&dir.join("absent.tsv"))), BufferHistory::default());
        assert_eq!(load_history(None), BufferHistory::default());
        let _ = std::fs::remove_dir_all(dir);
    }
}
