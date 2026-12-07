#![cfg(any(target_os = "linux", target_os = "macos"))]

mod common;

use lumina_video_core::mkv;
use lumina_video_core::stream_info::{
    reorder_bound, vp9_config_from_keyframe, ReorderTracker, Vp9Config,
};
use matroska_demuxer::{Frame, TrackType};

fn video(path: &std::path::Path) -> (mkv::MkvFile, matroska_demuxer::TrackEntry) {
    let file = mkv::open(path.to_str().unwrap()).unwrap();
    let track = mkv::playback_track(&file, TrackType::Video).unwrap();
    (file, track)
}

fn required_depth(path: &std::path::Path) -> usize {
    let (mut file, track) = video(path);
    let number = track.track_number().get();
    let mut frame = Frame::default();
    let mut seen: Vec<u64> = Vec::new();
    let mut depth = 0;
    while mkv::next_frame_of(&mut file, number, &mut frame).unwrap() {
        depth = depth.max(seen.iter().filter(|p| **p > frame.timestamp).count());
        seen.push(frame.timestamp);
    }
    depth
}

fn bound(path: &std::path::Path) -> usize {
    let (mut file, track) = video(path);
    let number = track.track_number().get();
    let mut tracker = ReorderTracker::new(track.codec_id(), track.codec_private().unwrap_or(&[]));
    let mut frame = Frame::default();
    let mut seen: Vec<u64> = Vec::new();
    while mkv::next_frame_of(&mut file, number, &mut frame).unwrap() {
        let depth = tracker.observe(&frame.data);
        let ahead = seen.iter().filter(|p| **p > frame.timestamp).count();
        assert!(
            depth >= ahead,
            "frame at {} needs {ahead} but the tracker allows {depth}",
            frame.timestamp
        );
        seen.push(frame.timestamp);
    }
    tracker.depth()
}

fn x264(name: &str, extra: &[&str]) -> Option<std::path::PathBuf> {
    let dir = common::scratch_dir("stream-info");
    let mut args = vec![
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=160x120:r=25:d=8",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
    ];
    args.extend_from_slice(extra);
    common::ffmpeg_fixture(&dir, name, &args)
}

#[test]
fn h264_bound_covers_deep_bframe_pyramids() {
    let Some(path) = x264(
        "deep.mkv",
        &[
            "-bf",
            "7",
            "-b_strategy",
            "2",
            "-refs",
            "5",
            "-x264-params",
            "bframes=7:b-pyramid=normal:keyint=100:min-keyint=100",
        ],
    ) else {
        return;
    };
    assert!(required_depth(&path) >= 2);
    assert!(bound(&path) >= required_depth(&path));
}

#[test]
fn h264_bound_covers_a_later_gop_that_reorders_deeper_than_the_first() {
    let dir = common::scratch_dir("stream-info-concat");
    let Some(shallow) = common::ffmpeg_fixture(
        &dir,
        "a.mkv",
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=160x120:r=25:d=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-x264-params",
            "bframes=0:keyint=50:min-keyint=50:scenecut=0",
        ],
    ) else {
        return;
    };
    let deep = common::ffmpeg_fixture(
        &dir,
        "b.mkv",
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=160x120:r=25:d=4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-x264-params",
            "bframes=6:b-pyramid=normal:keyint=50:min-keyint=50:scenecut=0",
        ],
    )
    .unwrap();
    let list = dir.join("list.txt");
    std::fs::write(
        &list,
        format!("file '{}'\nfile '{}'\n", shallow.display(), deep.display()),
    )
    .unwrap();
    let joined = common::ffmpeg_fixture(
        &dir,
        "joined.mkv",
        &[
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            list.to_str().unwrap(),
            "-c",
            "copy",
        ],
    )
    .unwrap();
    let first_gop = {
        let (mut file, track) = video(&joined);
        let number = track.track_number().get();
        let first_sps = reorder_bound_of(&track);
        let _ = (&mut file, number);
        first_sps
    };
    let whole = required_depth(&joined);
    assert!(
        whole > first_gop,
        "fixture must reorder deeper later: first {first_gop} whole {whole}"
    );
    assert!(bound(&joined) >= whole);
}

fn reorder_bound_of(track: &matroska_demuxer::TrackEntry) -> usize {
    lumina_video_core::stream_info::reorder_bound(
        track.codec_id(),
        track.codec_private().unwrap_or(&[]),
    )
}

#[test]
fn hevc_bound_covers_bframes() {
    let dir = common::scratch_dir("stream-info-hevc");
    let Some(path) = common::ffmpeg_fixture(
        &dir,
        "h.mkv",
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=160x120:r=25:d=6",
            "-c:v",
            "libx265",
            "-pix_fmt",
            "yuv420p",
            "-x265-params",
            "bframes=6:keyint=50:min-keyint=50:log-level=none",
        ],
    ) else {
        return;
    };
    assert!(bound(&path) >= required_depth(&path));
}

#[test]
fn vp9_profile_two_reports_ten_bit() {
    let dir = common::scratch_dir("stream-info-vp9");
    let Some(path) = common::ffmpeg_fixture(
        &dir,
        "p2.webm",
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=160x120:r=25:d=1",
            "-c:v",
            "libvpx-vp9",
            "-pix_fmt",
            "yuv420p10le",
            "-profile:v",
            "2",
        ],
    ) else {
        return;
    };
    let (mut file, track) = video(&path);
    let number = track.track_number().get();
    let mut frame = Frame::default();
    assert!(mkv::next_frame_of(&mut file, number, &mut frame).unwrap());
    assert_eq!(
        vp9_config_from_keyframe(&frame.data),
        Some(Vp9Config {
            profile: 2,
            bit_depth: 10,
            chroma_subsampling: 1
        })
    );
}

#[test]
fn vp9_profile_zero_reports_eight_bit() {
    let dir = common::scratch_dir("stream-info-vp9-p0");
    let Some(path) = common::ffmpeg_fixture(
        &dir,
        "p0.webm",
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=160x120:r=25:d=1",
            "-c:v",
            "libvpx-vp9",
            "-pix_fmt",
            "yuv420p",
        ],
    ) else {
        return;
    };
    let (mut file, track) = video(&path);
    let number = track.track_number().get();
    let mut frame = Frame::default();
    assert!(mkv::next_frame_of(&mut file, number, &mut frame).unwrap());
    let config = vp9_config_from_keyframe(&frame.data).unwrap();
    assert_eq!((config.profile, config.bit_depth), (0, 8));
}
