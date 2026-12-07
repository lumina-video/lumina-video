#![cfg(target_os = "macos")]

mod common;

use std::time::Duration;

use lumina_video_core::matroska_route::open_matroska_video;
use lumina_video_core::mkv_video::MkvVideoDecoder;
use lumina_video_core::video::{VideoDecoderBackend, VideoError};

fn drain(decoder: &mut dyn VideoDecoderBackend) -> Vec<Duration> {
    let mut pts = Vec::new();
    while let Some(frame) = decoder.decode_next().unwrap() {
        pts.push(frame.pts);
    }
    pts
}

#[test]
fn later_gop_with_deeper_reordering_still_outputs_in_order() {
    let dir = common::scratch_dir("mkv-video-reorder");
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
    let mut decoder = MkvVideoDecoder::new(joined.to_str().unwrap()).unwrap();
    let pts = drain(&mut decoder);
    assert!(pts.len() >= 140, "got {}", pts.len());
    assert!(
        pts.windows(2).all(|w| w[0] < w[1]),
        "frames left the decoder out of order"
    );
}

#[test]
fn playback_starts_at_the_original_position_when_the_first_cue_is_later() {
    let dir = common::scratch_dir("mkv-video-start");
    let Some(path) = common::ffmpeg_fixture(
        &dir,
        "late.mkv",
        &[
            "-itsoffset",
            "1",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=160x120:r=25:d=6",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-x264-params",
            "keyint=100:min-keyint=100:scenecut=0:bframes=0",
        ],
    ) else {
        return;
    };
    let mut decoder = MkvVideoDecoder::new(path.to_str().unwrap()).unwrap();
    let first = decoder.decode_next().unwrap().unwrap();
    assert!(
        first.pts >= Duration::from_millis(900) && first.pts <= Duration::from_millis(1100),
        "playback began at {:?}",
        first.pts
    );
    let mut count = 1;
    while decoder.decode_next().unwrap().is_some() {
        count += 1;
    }
    assert_eq!(count, 150, "the opening frames were skipped");
}

#[test]
fn every_packet_rejected_is_a_decode_error_not_a_clean_end() {
    let dir = common::scratch_dir("mkv-video-garbage");
    let Some(path) = common::ffmpeg_fixture(
        &dir,
        "ok.mkv",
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
            "keyint=250:min-keyint=250:scenecut=0",
        ],
    ) else {
        return;
    };
    let mut bytes = std::fs::read(&path).unwrap();
    let cluster_id = [0x1F, 0x43, 0xB6, 0x75];
    let first_cluster = bytes
        .windows(4)
        .position(|w| w == cluster_id)
        .expect("a Cluster");
    for b in bytes[first_cluster..].iter_mut().skip(64).step_by(7) {
        *b = 0xFF;
    }
    let broken = dir.join("broken.mkv");
    std::fs::write(&broken, bytes).unwrap();
    let mut decoder = match open_matroska_video(broken.to_str().unwrap()) {
        Ok(d) => d,
        Err(_) => return,
    };
    let mut frames = 0;
    let outcome = loop {
        match decoder.decode_next() {
            Ok(Some(_)) => frames += 1,
            Ok(None) => break Ok(frames),
            Err(e) => break Err(e),
        }
    };
    match outcome {
        Err(VideoError::DecodeFailed(_)) => {}
        Ok(count) => assert!(count > 0, "clean end of stream with no frames decoded"),
        Err(other) => panic!("unexpected error {other:?}"),
    }
}
