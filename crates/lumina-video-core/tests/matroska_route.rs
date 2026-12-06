#![cfg(any(target_os = "linux", target_os = "macos"))]

mod common;

use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;

use lumina_video_core::av1_video::Av1Decoder;
use lumina_video_core::matroska_route::{open_matroska_video, unsupported_codec_error};
use lumina_video_core::video::{VideoDecoderBackend, VideoError};

fn build(name: &str, vcodec: &[&str]) -> Option<PathBuf> {
    if !common::ffmpeg_available() {
        eprintln!("ffmpeg missing, skipping");
        return None;
    }
    let dir = common::scratch_dir("matroska-route");
    let out = dir.join(name);
    Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "lavfi", "-i", "testsrc=s=320x240:r=25:d=4"])
        .args(["-f", "lavfi", "-i", "sine=frequency=440:duration=4"])
        .args(vcodec)
        .args(["-g", "10", "-c:a", "libopus"])
        .arg(&out)
        .status()
        .ok()?
        .success()
        .then_some(out)
}

#[test]
fn vp8_is_refused_with_the_documented_error() {
    let Some(path) = build("vp8.webm", &["-c:v", "libvpx", "-b:v", "300k"]) else {
        return;
    };
    let err = open_matroska_video(path.to_str().unwrap())
        .err()
        .expect("vp8 must not open");
    match err {
        VideoError::UnsupportedFormat(msg) => {
            assert!(msg.contains("VP8"), "{msg}");
            assert!(msg.contains("not supported"), "{msg}");
        }
        other => panic!("wrong error {other:?}"),
    }
}

#[test]
fn unsupported_error_names_the_codec() {
    let msg = unsupported_codec_error("V_VP8").to_string();
    assert!(msg.contains("VP8"));
    let msg = unsupported_codec_error("V_MPEG2").to_string();
    assert!(msg.contains("MPEG-2"));
}

#[test]
fn av1_in_mkv_decodes_every_frame_in_order() {
    let Some(path) = build(
        "av1.mkv",
        &["-c:v", "libsvtav1", "-preset", "12", "-crf", "40"],
    ) else {
        return;
    };
    let mut decoder = Av1Decoder::new(path.to_str().unwrap()).unwrap();
    assert_eq!(decoder.metadata().width, 320);
    let mut frames = 0;
    let mut last = Duration::ZERO;
    while let Some(frame) = decoder.decode_next().unwrap() {
        assert!(frame.pts >= last, "pts went backwards");
        last = frame.pts;
        frames += 1;
    }
    assert_eq!(frames, 100);
    decoder.seek(Duration::from_secs(2)).unwrap();
    let frame = decoder.decode_next().unwrap().unwrap();
    assert!(frame.pts >= Duration::from_millis(1500) && frame.pts <= Duration::from_millis(2100));
}
