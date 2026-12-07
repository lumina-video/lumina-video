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
    let Some(joined) = common::shallow_then_deep_bframe_mkv(&dir) else {
        return;
    };
    let mut decoder = MkvVideoDecoder::new(joined.to_str().unwrap()).unwrap();
    let pts = drain(&mut decoder);
    assert!(pts.len() >= 140, "got {}", pts.len());
    let first_bad = pts.windows(2).position(|w| w[0] >= w[1]);
    assert!(
        first_bad.is_none(),
        "out of order at frame {:?}: {:?}",
        first_bad,
        first_bad.map(|i| &pts[i.saturating_sub(2)..(i + 4).min(pts.len())])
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
    let mut file = lumina_video_core::mkv::open(path.to_str().unwrap()).unwrap();
    let track = lumina_video_core::mkv::playback_track(&file, matroska_demuxer::TrackType::Video)
        .unwrap()
        .track_number()
        .get();
    let mut packet = matroska_demuxer::Frame::default();
    let mut payloads: Vec<Vec<u8>> = Vec::new();
    while lumina_video_core::mkv::next_frame_of(&mut file, track, &mut packet).unwrap() {
        payloads.push(packet.data.clone());
    }
    assert!(payloads.len() >= 90);
    let mut cursor = 0;
    for payload in &payloads {
        let at = bytes[cursor..]
            .windows(payload.len().min(32))
            .position(|w| w == &payload[..payload.len().min(32)])
            .expect("payload in file");
        let start = cursor + at;
        for b in &mut bytes[start..start + payload.len()] {
            *b = 0xFF;
        }
        cursor = start + payload.len();
    }
    let broken = dir.join("broken.mkv");
    std::fs::write(&broken, bytes).unwrap();
    let mut decoder = open_matroska_video(broken.to_str().unwrap()).unwrap();
    let mut frames = 0;
    let outcome = loop {
        match decoder.decode_next() {
            Ok(Some(_)) => frames += 1,
            Ok(None) => break Ok(frames),
            Err(e) => break Err(e),
        }
    };
    eprintln!("outcome {outcome:?}");
    match outcome {
        Err(VideoError::DecodeFailed(_)) => {}
        other => panic!("expected a decode error, got {other:?}"),
    }
}
