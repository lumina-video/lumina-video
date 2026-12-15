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

#[test]
fn a_live_channel_with_a_large_first_pts_and_audio_starting_2600_ms_late_starts_at_zero_and_keeps_wall_pace() {
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("live-clock-late");
    let Some(ts) = late_audio_ts(&dir, 4096, "2.6") else {
        common::fixture_failed("late audio transport stream");
        return;
    };
    let samples = run_clock(&ts, 7.0);
    assert!(samples.len() > 20, "{} position events", samples.len());
    let first = samples.first().unwrap().1;
    assert!(first.abs() < 0.5, "the first position was {first} s");
    for (wall, position) in &samples {
        assert!(
            *position >= -0.1 && *position <= wall + 1.0,
            "position {position} s after {wall} s of wall time: {samples:?}"
        );
    }
    let backwards = samples.windows(2).filter(|w| w[1].1 + 0.05 < w[0].1).count();
    assert_eq!(backwards, 0, "the position went backwards {backwards} times");
    let (w0, p0) = samples[samples.len() / 3];
    let (w1, p1) = *samples.last().unwrap();
    let pace = (p1 - p0) / (w1 - w0);
    assert!((0.8..=1.2).contains(&pace), "pace {pace} s per wall second");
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
