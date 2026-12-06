#![cfg(any(target_os = "linux", target_os = "macos"))]

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use lumina_video_core::mkv;
use matroska_demuxer::{Frame, TrackType};

fn build(name: &str, vcodec: &[&str]) -> Option<PathBuf> {
    if !common::ffmpeg_available() {
        eprintln!("ffmpeg missing, skipping");
        return None;
    }
    let dir = common::scratch_dir("mkv-seek");
    let out = dir.join(name);
    let ok = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "lavfi", "-i", "testsrc=s=160x120:r=25:d=30"])
        .args(["-f", "lavfi", "-i", "sine=frequency=440:duration=30"])
        .args(vcodec)
        .args(["-g", "25", "-c:a", "libopus"])
        .arg(&out)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    ok.then_some(out)
}

fn video_track(file: &mkv::MkvFile) -> u64 {
    mkv::first_track(
        file,
        TrackType::Video,
        &["V_VP9", "V_VP8", "V_MPEG4/ISO/AVC"],
    )
    .unwrap()
    .track_number()
    .get()
}

fn check_seeks(path: &Path) {
    let mut file = mkv::open(path.to_str().unwrap()).unwrap();
    let track = video_track(&file);
    let scale = file.info().timestamp_scale().get();
    let mut frame = Frame::default();
    for secs in [20.0, 5.5, 28.0, 0.0, 13.3, 27.9, 1.0] {
        let ticks = mkv::duration_to_ticks(Duration::from_secs_f64(secs), scale);
        file.seek_keyframe(ticks).unwrap();
        assert!(mkv::next_frame_of(&mut file, track, &mut frame).unwrap());
        let got = mkv::ticks_to_duration(frame.timestamp, scale).as_secs_f64();
        assert!(
            got <= secs + 0.01 && secs - got < 2.1,
            "seek {secs} landed at {got}"
        );
        assert_eq!(
            frame.is_keyframe,
            Some(true),
            "seek {secs} not on a keyframe"
        );
    }
}

#[test]
fn vp9_webm_repeated_seeks_land_on_keyframes() {
    if let Some(p) = build("v.webm", &["-c:v", "libvpx-vp9", "-b:v", "300k"]) {
        check_seeks(&p);
    }
}

#[test]
fn vp8_webm_repeated_seeks_land_on_keyframes() {
    if let Some(p) = build("v8.webm", &["-c:v", "libvpx", "-b:v", "300k"]) {
        check_seeks(&p);
    }
}

#[test]
fn h264_mkv_repeated_seeks_land_on_keyframes() {
    if let Some(p) = build("h.mkv", &["-c:v", "libx264", "-pix_fmt", "yuv420p"]) {
        check_seeks(&p);
    }
}
