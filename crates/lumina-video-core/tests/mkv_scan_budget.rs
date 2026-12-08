#![cfg(any(target_os = "linux", target_os = "macos"))]

mod common;

use std::path::PathBuf;
use std::time::Duration;

use lumina_video_core::mkv;
use matroska_demuxer::{Frame, TrackType};

fn cueless_file() -> Option<PathBuf> {
    let dir = common::scratch_dir("mkv-nocues-budget");
    common::ffmpeg_fixture(
        &dir,
        "nocues.mkv",
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc=s=160x120:r=25:d=10",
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
            "-live",
            "1",
        ],
    )
}

fn video_track(file: &mkv::MkvFile) -> u64 {
    mkv::playback_track(file, TrackType::Video)
        .unwrap()
        .track_number()
        .get()
}

#[test]
fn a_cueless_keyframe_scan_gives_up_at_its_time_budget() {
    let Some(path) = cueless_file() else { return };
    let mut file = mkv::open(path.to_str().unwrap()).unwrap();
    let track = video_track(&file);
    let scale = file.info().timestamp_scale().get();
    file.set_keyframe_scan_budget(Duration::ZERO);
    let ticks = mkv::duration_to_ticks(Duration::from_secs(9), scale);
    let error = file.seek_keyframe(track, ticks).unwrap_err();
    assert!(error.0.contains("time budget"), "{error}");
    file.set_keyframe_scan_budget(Duration::from_secs(10));
    file.seek_keyframe(track, ticks).unwrap();
    let mut frame = Frame::default();
    assert!(mkv::next_frame_of(&mut file, track, &mut frame).unwrap());
    assert_eq!(frame.is_keyframe, Some(true));
}

#[test]
fn a_second_cueless_seek_reuses_the_keyframes_already_found() {
    let Some(path) = cueless_file() else { return };
    let mut file = mkv::open(path.to_str().unwrap()).unwrap();
    let track = video_track(&file);
    let scale = file.info().timestamp_scale().get();
    let late = mkv::duration_to_ticks(Duration::from_secs(9), scale);
    file.seek_keyframe(track, late).unwrap();
    file.set_keyframe_scan_budget(Duration::ZERO);
    let early = mkv::duration_to_ticks(Duration::from_secs(3), scale);
    file.seek_keyframe(track, early)
        .expect("an earlier target is already covered by the first scan");
}
