#![cfg(any(target_os = "linux", target_os = "macos"))]

mod common;

use std::path::{Path, PathBuf};
use std::time::Duration;

use lumina_video_core::mkv;
use matroska_demuxer::{Frame, TrackType};

const VIDEO_CODECS: &[&str] = &["V_VP9", "V_VP8", "V_MPEG4/ISO/AVC"];

fn build(name: &str, vcodec: &[&str]) -> Option<PathBuf> {
    let dir = common::scratch_dir("mkv-seek");
    let mut args = vec![
        "-f",
        "lavfi",
        "-i",
        "testsrc=s=160x120:r=25:d=30",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=30",
    ];
    args.extend_from_slice(vcodec);
    args.extend_from_slice(&["-g", "25", "-c:a", "libopus"]);
    common::ffmpeg_fixture(&dir, name, &args)
}

fn video_track(file: &mkv::MkvFile) -> u64 {
    mkv::first_track(file, TrackType::Video, VIDEO_CODECS)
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
        file.seek_keyframe(track, ticks).unwrap();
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

fn mixed_cue_file() -> Option<PathBuf> {
    let dir = common::scratch_dir("mkv-cues");
    common::ffmpeg_fixture(
        &dir,
        "cues.mkv",
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc=s=160x120:r=25:d=10",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=10",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "50",
            "-keyint_min",
            "50",
            "-sc_threshold",
            "0",
            "-c:a",
            "libopus",
            "-cluster_time_limit",
            "1000",
            "-cues_to_front",
            "1",
        ],
    )
}

#[test]
fn seek_never_lands_on_an_audio_cue() {
    let Some(path) = mixed_cue_file() else { return };
    let mut file = mkv::open(path.to_str().unwrap()).unwrap();
    let track = video_track(&file);
    let scale = file.info().timestamp_scale().get();
    let mut frame = Frame::default();
    for secs in [3.9, 5.9, 7.5, 9.1, 2.2] {
        let ticks = mkv::duration_to_ticks(Duration::from_secs_f64(secs), scale);
        file.seek_keyframe(track, ticks).unwrap();
        assert!(mkv::next_frame_of(&mut file, track, &mut frame).unwrap());
        assert_eq!(frame.is_keyframe, Some(true), "seek {secs}");
        let got = mkv::ticks_to_duration(frame.timestamp, scale).as_secs_f64();
        assert!(got <= secs && secs - got < 2.1, "seek {secs} landed {got}");
    }
}

#[test]
fn seek_without_cues_lands_on_a_video_keyframe() {
    let dir = common::scratch_dir("mkv-nocues");
    let Some(path) = common::ffmpeg_fixture(
        &dir,
        "nocues.mkv",
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc=s=160x120:r=25:d=10",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=10",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "50",
            "-keyint_min",
            "50",
            "-sc_threshold",
            "0",
            "-c:a",
            "libopus",
            "-live",
            "1",
        ],
    ) else {
        return;
    };
    let raw = std::fs::read(&path).unwrap();
    let cues_id = [0x1C, 0x53, 0xBB, 0x6B];
    assert!(
        !raw.windows(4).any(|w| w == cues_id),
        "fixture still has a Cues element"
    );
    let mut file = mkv::open(path.to_str().unwrap()).unwrap();
    let track = video_track(&file);
    let scale = file.info().timestamp_scale().get();
    let mut frame = Frame::default();
    for secs in [3.9, 6.1, 9.0] {
        let ticks = mkv::duration_to_ticks(Duration::from_secs_f64(secs), scale);
        file.seek_keyframe(track, ticks).unwrap();
        assert!(mkv::next_frame_of(&mut file, track, &mut frame).unwrap());
        assert_eq!(frame.is_keyframe, Some(true), "seek {secs} not a keyframe");
        let got = mkv::ticks_to_duration(frame.timestamp, scale).as_secs_f64();
        assert!(got <= secs && secs - got < 2.1, "seek {secs} landed {got}");
    }
}
