use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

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
}

#[derive(Debug, Clone, Default)]
pub struct AudioBufferPolicy {
    pub history: BufferHistory,
    pub forced: Option<BufferChoice>,
    pub callback_frames: Arc<AtomicUsize>,
    pub refusals: Arc<Mutex<BTreeMap<String, Refusals>>>,
}

pub const SETTLE_WINDOW: std::time::Duration = std::time::Duration::from_secs(4);
pub const MAX_UNDERRUNS_IN_WINDOW: u64 = 2;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TuneVerdict {
    Wait,
    Settled { frames: u32 },
    StepUp { frames: u32, reason: String },
}

#[derive(Debug, Clone)]
pub struct BufferTuner {
    frames: Option<u32>,
    began: Option<(std::time::Duration, u64)>,
    done: bool,
}

impl BufferTuner {
    pub fn new(choice: BufferChoice) -> Self {
        let frames = match choice {
            BufferChoice::Fixed(f) => Some(f),
            BufferChoice::DeviceDefault => None,
        };
        Self {
            frames,
            began: None,
            done: frames.is_none(),
        }
    }

    pub fn is_done(&self) -> bool {
        self.done
    }

    pub fn observe(&mut self, now: std::time::Duration, underruns: u64) -> TuneVerdict {
        let Some(frames) = self.frames.filter(|_| !self.done) else {
            return TuneVerdict::Wait;
        };
        let (start, base) = *self.began.get_or_insert((now, underruns));
        let elapsed = now.saturating_sub(start);
        if elapsed < SETTLE_WINDOW {
            return TuneVerdict::Wait;
        }
        let in_window = underruns.saturating_sub(base);
        if in_window <= MAX_UNDERRUNS_IN_WINDOW {
            self.done = true;
            return TuneVerdict::Settled { frames };
        }
        TuneVerdict::StepUp {
            frames,
            reason: format!(
                "{frames} frames underran {in_window} times in {} ms of playback",
                elapsed.as_millis()
            ),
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
    let default = |reason: String| BufferDecision {
        choice: BufferChoice::DeviceDefault,
        reason,
    };
    let Some((reported_min, reported_max)) = range else {
        return vec![default(format!(
            "{device} reports no buffer range, using its default buffer"
        ))];
    };
    let (min, max) = match refusals.accepted_range {
        Some((lo, hi)) => (reported_min.max(lo), reported_max.min(hi)),
        None => (reported_min, reported_max),
    };
    let refused = |frames: u32| refusals.sizes.iter().any(|(f, _)| *f == frames);
    let mut out: Vec<BufferDecision> = Vec::new();
    if min <= max {
        let first = decide(device, Some((min, max)), history);
        let mut candidates = vec![first];
        candidates.extend(ladder(min, max).into_iter().map(|frames| BufferDecision {
            choice: BufferChoice::Fixed(frames),
            reason: format!("{device}: {frames} frames is the next size in its range"),
        }));
        for c in candidates {
            let skip = match c.choice {
                BufferChoice::Fixed(frames) => refused(frames) || out.iter().any(|o| o.choice == c.choice),
                BufferChoice::DeviceDefault => true,
            };
            if !skip {
                out.push(c);
            }
        }
    }
    out.push(default(format!(
        "{device}: every fixed size was refused or none is offered, using its default buffer"
    )));
    out
}

impl AudioBufferPolicy {
    pub fn from_history_file(path: Option<&Path>) -> Self {
        Self {
            history: load_history(path),
            ..Self::default()
        }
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
        plan(device, range, &self.history, &self.refusals_of(device))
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
    fn a_size_that_underruns_is_stepped_up_the_ladder_until_the_device_keeps_up() {
        use std::time::Duration;
        let policy = AudioBufferPolicy::default();
        let range = Some((128, 2048));
        let threshold = 512u32;
        let mut chosen = Vec::new();
        let mut choice = policy.choose("tv", range).choice;
        for _ in 0..8 {
            let BufferChoice::Fixed(frames) = choice else { break };
            chosen.push(frames);
            let mut tuner = BufferTuner::new(choice);
            let mut underruns = 0u64;
            let mut verdict = TuneVerdict::Wait;
            for second in 0..=8u64 {
                if frames < threshold {
                    underruns += 32;
                }
                verdict = tuner.observe(Duration::from_secs(second), underruns);
                if verdict != TuneVerdict::Wait {
                    break;
                }
            }
            match verdict {
                TuneVerdict::Settled { frames } => {
                    assert!(frames >= threshold);
                    break;
                }
                TuneVerdict::StepUp { frames, reason } => {
                    assert!(reason.contains("underran"), "{reason}");
                    policy.note_refused("tv", frames, &reason);
                    choice = policy.choose("tv", range).choice;
                }
                TuneVerdict::Wait => panic!("no verdict in 8 s"),
            }
        }
        assert_eq!(chosen, vec![128, 256, 512]);
        assert!(policy
            .describe_plan("tv", range)
            .iter()
            .any(|l| l.contains("rejected Fixed(256)") && l.contains("underran")));
    }

    #[test]
    fn a_device_default_buffer_and_a_clean_run_are_never_stepped() {
        use std::time::Duration;
        let mut t = BufferTuner::new(BufferChoice::DeviceDefault);
        assert!(t.is_done());
        assert_eq!(t.observe(Duration::from_secs(60), 9_999), TuneVerdict::Wait);
        let mut t = BufferTuner::new(BufferChoice::Fixed(256));
        assert_eq!(t.observe(Duration::from_secs(0), 5), TuneVerdict::Wait);
        assert_eq!(
            t.observe(Duration::from_secs(5), 7),
            TuneVerdict::Settled { frames: 256 }
        );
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
