#![cfg(all(feature = "ffmpeg", feature = "device-audio", target_os = "linux"))]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant};

use lumina_video_core::audio::AudioHandle;
use lumina_video_core::ffmpeg_media::{FfmpegAudioProvider, FfmpegDemuxerProvider};
use lumina_video_core::media_backend::{
    AudioDecoderProvider, AudioOutput, DemuxerProvider, Packet, StreamKind,
};
use lumina_video_core::packet_audio::{PacketAudio, OUTPUT_CHANNELS, OUTPUT_RATE};
use lumina_video_core::packet_player::{Offer, PacketEvent, PacketPlayer, PacketSink, SinkEvent};

mod common;

struct StampSink {
    stream: usize,
    time_base: (i32, i32),
    origin_us: i64,
    offered: usize,
    started: bool,
}

impl PacketSink for StampSink {
    fn stream(&self) -> usize {
        self.stream
    }
    fn offer(&mut self, packet: &Packet) -> Result<Offer, String> {
        let ticks = packet.pts.or(packet.dts).ok_or("no pts")?;
        let us = ticks * 1_000_000 * i64::from(self.time_base.0) / i64::from(self.time_base.1);
        self.offered += 1;
        Ok(Offer::Taken {
            pts_us: us - self.origin_us,
        })
    }
    fn set_clock(&mut self, _clock_us: Option<i64>) {}
    fn set_paused(&mut self, _paused: bool) {}
    fn finish(&mut self) -> Result<(), String> {
        Ok(())
    }
    fn reset(&mut self) -> Result<(), String> {
        Ok(())
    }
    fn poll(&mut self) -> Result<Vec<SinkEvent>, String> {
        if self.offered > 0 && !self.started {
            self.started = true;
            return Ok(vec![SinkEvent::Started, SinkEvent::FirstPresented { pts_us: 0 }]);
        }
        Ok(Vec::new())
    }
    fn close(&mut self) {}
}

fn late_audio_ts(dir: &Path, first_pts: u32, audio_delay: &str) -> Option<PathBuf> {
    let out = dir.join("late-audio.ts");
    Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=8"])
        .args(["-itsoffset", audio_delay])
        .args(["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=8"])
        .args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "25", "-bf", "0"])
        .args(["-c:a", "ac3", "-b:a", "96k"])
        .args(["-output_ts_offset", &first_pts.to_string(), "-f", "mpegts"])
        .arg(&out)
        .status()
        .ok()
        .filter(|s| s.success())
        .map(|_| out)
}

fn run_clock(path: &Path, seconds: f64) -> Vec<(f64, f64)> {
    let mut d = Arc::new(FfmpegDemuxerProvider)
        .open(path.to_str().unwrap())
        .unwrap();
    let info = d.info().clone();
    let video = info.best(StreamKind::Video).unwrap().clone();
    let audio = info.best(StreamKind::Audio).unwrap().clone();
    let decoder = FfmpegAudioProvider
        .open(
            &audio,
            AudioOutput {
                sample_rate: OUTPUT_RATE,
                channels: OUTPUT_CHANNELS,
            },
        )
        .unwrap();
    let handle = AudioHandle::new();
    let packet_audio = PacketAudio::open_null(decoder, handle, 1.0);
    let sink = StampSink {
        stream: video.index,
        time_base: video.time_base,
        origin_us: info.origin().as_micros() as i64,
        offered: 0,
        started: false,
    };
    let mut player = PacketPlayer::new(
        std::mem::replace(&mut d, Box::new(NoDemuxer)),
        0,
        Some(sink),
        Some((audio.index, packet_audio)),
    );
    let began = Instant::now();
    let mut samples = Vec::new();
    while began.elapsed() < Duration::from_secs_f64(seconds) {
        for e in player.poll().unwrap() {
            if let PacketEvent::Position(p) = e {
                samples.push((began.elapsed().as_secs_f64(), p));
            }
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    samples
}

struct NoDemuxer;

impl lumina_video_core::media_backend::Demuxer for NoDemuxer {
    fn info(&self) -> &lumina_video_core::media_backend::ContainerInfo {
        unreachable!()
    }
    fn read(&mut self) -> Result<Option<Packet>, lumina_video_core::media_backend::MediaError> {
        Ok(None)
    }
    fn seek(&mut self, _p: Duration) -> Result<(), lumina_video_core::media_backend::MediaError> {
        Ok(())
    }
    fn set_active_streams(
        &mut self,
        _s: &[usize],
    ) -> Result<(), lumina_video_core::media_backend::MediaError> {
        Ok(())
    }
}

fn run_core_player_clock(path: &Path, seconds: f64) -> Vec<(f64, f64)> {
    use lumina_video_core::player::CorePlayer;
    use lumina_video_core::video::VideoState;
    lumina_video_core::audio_output::set_null_output(true);
    std::env::set_var("LUMINA_VIDEO_BACKEND", "ffmpeg");
    let mut player = CorePlayer::new(format!("file://{}", path.display()));
    player.init_decoder();
    let deadline = Instant::now() + Duration::from_secs(30);
    while !player.check_init_complete() {
        assert!(Instant::now() < deadline, "init timed out");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(!matches!(player.state(), VideoState::Error(_)));
    player.play();
    let began = Instant::now();
    let mut samples = Vec::new();
    while began.elapsed() < Duration::from_secs_f64(seconds) {
        if player.poll_frame().is_some() {
            samples.push((began.elapsed().as_secs_f64(), player.position().as_secs_f64()));
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    samples
}

fn assert_late_audio_clock(path: &str, samples: &[(f64, f64)]) {
    assert!(samples.len() > 20, "{path}: {} position events", samples.len());
    let first = samples.first().unwrap().1;
    assert!(first.abs() < 0.5, "{path}: the first position was {first} s");
    for (wall, position) in samples {
        assert!(
            *position >= -0.1 && *position <= wall + 1.0,
            "{path}: position {position} s after {wall} s of wall time: {samples:?}"
        );
    }
    let backwards = samples.windows(2).filter(|w| w[1].1 + 0.05 < w[0].1).count();
    assert_eq!(backwards, 0, "{path}: the position went backwards {backwards} times");
    let (w0, p0) = samples[samples.len() / 3];
    let (w1, p1) = *samples.last().unwrap();
    let pace = (p1 - p0) / (w1 - w0);
    let sparse: Vec<_> = samples.iter().step_by(samples.len() / 12 + 1).collect();
    assert!(
        (0.8..=1.2).contains(&pace),
        "{path}: pace {pace} s per wall second: {sparse:?}"
    );
}

type ClockPath = fn(&Path, f64) -> Vec<(f64, f64)>;

struct PathEntry {
    name: &'static str,
    feed_owner: &'static str,
    run: ClockPath,
}

const CLOCK_PATHS: [PathEntry; 2] = [
    PathEntry {
        name: "packet player",
        feed_owner: "src/packet_audio.rs",
        run: run_clock,
    },
    PathEntry {
        name: "core player",
        feed_owner: "src/frame_queue.rs",
        run: run_core_player_clock,
    },
];

fn production_feed_owners() -> Vec<String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut owners = Vec::new();
    let mut stack = vec![root.clone()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            if path.extension().and_then(|e| e.to_str()) != Some("rs") {
                continue;
            }
            let text = std::fs::read_to_string(&path).unwrap();
            let production = text.split("#[cfg(test)]").next().unwrap_or("");
            if production.contains("RingFeed::new(") && !path.ends_with("ring_feed.rs") {
                let relative = path.strip_prefix(root.parent().unwrap()).unwrap();
                owners.push(relative.to_string_lossy().into_owned());
            }
        }
    }
    owners.sort();
    owners
}

#[test]
fn every_file_that_builds_an_audio_feed_has_a_clock_path_in_this_test() {
    let mut listed: Vec<String> = CLOCK_PATHS.iter().map(|p| p.feed_owner.to_string()).collect();
    listed.sort();
    assert_eq!(
        production_feed_owners(),
        listed,
        "a production file builds a RingFeed that no CLOCK_PATHS entry runs, or an entry names a file that no longer does; add the path to CLOCK_PATHS"
    );
}

#[test]
fn a_live_channel_with_a_large_first_pts_and_audio_starting_2600_ms_late_starts_at_zero_and_keeps_wall_pace_on_every_path() {
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("live-clock-late");
    let Some(ts) = late_audio_ts(&dir, 4096, "2.6") else {
        common::fixture_failed("late audio transport stream");
        return;
    };
    let mut failures = Vec::new();
    for path in CLOCK_PATHS {
        let (name, run) = (path.name, path.run);
        let samples = run(&ts, 7.0);
        let outcome = std::panic::catch_unwind(|| assert_late_audio_clock(name, &samples));
        if let Err(e) = outcome {
            let text = e
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            failures.push(text);
        }
    }
    let _ = std::fs::remove_dir_all(dir);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn the_core_player_harness_itself_keeps_wall_pace_when_the_audio_is_on_time() {
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("live-clock-ontime-core");
    let Some(ts) = late_audio_ts(&dir, 4096, "0") else {
        common::fixture_failed("on time audio transport stream");
        return;
    };
    assert_late_audio_clock("core player", &run_core_player_clock(&ts, 7.0));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_live_channel_with_a_large_first_pts_and_late_audio_keeps_the_position_near_zero() {
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("live-clock");
    let Some(ts) = late_audio_ts(&dir, 4096, "0.4") else {
        common::fixture_failed("late audio transport stream");
        return;
    };
    let samples = run_clock(&ts, 3.0);
    assert!(samples.len() > 20, "{} position events", samples.len());
    for (wall, position) in &samples {
        assert!(
            *position >= -0.1 && *position <= wall + 1.0,
            "position {position} s after {wall} s of wall time"
        );
    }
    let backwards = samples.windows(2).filter(|w| w[1].1 + 0.05 < w[0].1).count();
    assert_eq!(backwards, 0, "the position went backwards {backwards} times");
    let _ = std::fs::remove_dir_all(dir);
}
