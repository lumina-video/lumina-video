#![cfg(any(target_os = "linux", target_os = "macos"))]

mod common;

use std::path::PathBuf;
use std::time::Duration;

use lumina_video_core::av1_video::Av1Decoder;
use lumina_video_core::matroska_route::{
    is_matroska_url, open_matroska_video, routed_codec, unsupported_codec_error,
};
use lumina_video_core::mkv;
use lumina_video_core::video::{VideoDecoderBackend, VideoError};

fn build(name: &str, vcodec: &[&str]) -> Option<PathBuf> {
    let dir = common::scratch_dir("matroska-route");
    let mut args = vec![
        "-f",
        "lavfi",
        "-i",
        "testsrc=s=320x240:r=25:d=4",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=4",
    ];
    args.extend_from_slice(vcodec);
    args.extend_from_slice(&["-g", "10", "-c:a", "libopus"]);
    common::ffmpeg_fixture(&dir, name, &args)
}

fn two_video_tracks(name: &str, first_codec: &[&str], second_codec: &[&str]) -> Option<PathBuf> {
    let dir = common::scratch_dir("matroska-two-video");
    let mut args = vec![
        "-f",
        "lavfi",
        "-i",
        "testsrc=s=320x240:r=25:d=2",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=320x240:r=25:d=2",
        "-map",
        "0:v",
        "-map",
        "1:v",
    ];
    args.extend_from_slice(first_codec);
    args.extend_from_slice(second_codec);
    args.extend_from_slice(&["-g", "10"]);
    common::ffmpeg_fixture(&dir, name, &args)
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

const SVT_AV1: &[&str] = &["-c:v", "libsvtav1", "-preset", "12", "-crf", "40"];

#[test]
fn ten_bit_av1_decodes_to_the_matching_eight_bit_levels() {
    let dir = common::scratch_dir("matroska-av1-10bit");
    let Some(path) = common::ffmpeg_fixture(
        &dir,
        "ten.mkv",
        &[
            "-f",
            "lavfi",
            "-i",
            "color=c=0x808080:s=320x240:r=25:d=1",
            "-c:v",
            "libsvtav1",
            "-preset",
            "12",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p10le",
        ],
    ) else {
        return;
    };
    let mut decoder = Av1Decoder::new(path.to_str().unwrap()).unwrap();
    let frame = decoder.decode_next().unwrap().unwrap();
    let lumina_video_core::video::DecodedFrame::Cpu(cpu) = &frame.frame else {
        panic!("expected a CPU frame");
    };
    let luma = &cpu.planes[0].data;
    assert_eq!(luma.len(), 320 * 240);
    let mean = luma.iter().map(|v| *v as u32).sum::<u32>() / luma.len() as u32;
    assert!(
        (100..140).contains(&mean),
        "a mid grey 10 bit frame came out as level {mean}"
    );
}

#[test]
fn av1_in_mkv_decodes_every_frame_in_order() {
    let Some(path) = build("av1.mkv", SVT_AV1) else {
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

#[test]
fn an_unsupported_default_audio_track_falls_back_to_a_supported_one() {
    let dir = common::scratch_dir("matroska-audio-fallback");
    let Some(path) = common::ffmpeg_fixture(
        &dir,
        "two-audio.mka",
        &[
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=880:sample_rate=48000:duration=2",
            "-map",
            "0:a",
            "-map",
            "1:a",
            "-c:a:0",
            "wmav2",
            "-c:a:1",
            "libopus",
            "-disposition:a:0",
            "default",
            "-disposition:a:1",
            "0",
        ],
    ) else {
        return;
    };
    let file = mkv::open(path.to_str().unwrap()).unwrap();
    assert_eq!(file.tracks()[0].codec_id(), "A_MS/ACM");
    let chosen = mkv::first_track(&file, matroska_demuxer::TrackType::Audio, &["A_OPUS"]).unwrap();
    assert_eq!(chosen.codec_id(), "A_OPUS");
    let video = mkv::first_track(&file, matroska_demuxer::TrackType::Video, &["V_VP9"]);
    assert!(video.is_none());
}

#[test]
fn disabled_first_track_does_not_decide_the_route() {
    let Some(path) = two_video_tracks(
        "disabled.mkv",
        &["-c:v:0", "libvpx", "-b:v:0", "300k"],
        &["-c:v:1", "libsvtav1", "-preset:v:1", "12", "-crf:v:1", "40"],
    ) else {
        return;
    };
    let mut bytes = std::fs::read(&path).unwrap();
    common::matroska_patch::disable_first_track(&mut bytes);
    std::fs::write(&path, &bytes).unwrap();
    let file = mkv::open(path.to_str().unwrap()).unwrap();
    assert_eq!(file.tracks()[0].codec_id(), "V_VP8");
    let flags: Vec<(String, bool, bool)> = file
        .tracks()
        .iter()
        .map(|t| (t.codec_id().to_string(), t.flag_enabled(), t.flag_default()))
        .collect();
    assert!(!file.tracks()[0].flag_enabled(), "{flags:?}");
    assert_eq!(routed_codec(&file).unwrap(), "V_AV1");
    drop(file);
    let mut decoder = open_matroska_video(path.to_str().unwrap()).unwrap();
    assert!(decoder.decode_next().unwrap().is_some());
}

#[test]
fn default_track_wins_over_an_earlier_non_default_track() {
    let Some(path) = two_video_tracks(
        "default.mkv",
        &[
            "-c:v:0",
            "libvpx",
            "-b:v:0",
            "300k",
            "-disposition:v:0",
            "0",
        ],
        &[
            "-c:v:1",
            "libx264",
            "-pix_fmt:v:1",
            "yuv420p",
            "-disposition:v:1",
            "default",
        ],
    ) else {
        return;
    };
    let file = mkv::open(path.to_str().unwrap()).unwrap();
    assert_eq!(routed_codec(&file).unwrap(), "V_MPEG4/ISO/AVC");
    let track = mkv::playback_track(&file, matroska_demuxer::TrackType::Video).unwrap();
    assert_eq!(track.codec_id(), "V_MPEG4/ISO/AVC");
}

#[test]
fn matroska_without_extension_is_recognised_by_content() {
    let Some(path) = build("clip.mkv", SVT_AV1) else {
        return;
    };
    let renamed = path.with_file_name("clip");
    std::fs::rename(&path, &renamed).unwrap();
    assert!(is_matroska_url(renamed.to_str().unwrap()));
    let not_video = path.with_file_name("notes.txt");
    std::fs::write(&not_video, b"plain text").unwrap();
    assert!(!is_matroska_url(not_video.to_str().unwrap()));
    let mut decoder = open_matroska_video(renamed.to_str().unwrap()).unwrap();
    assert!(decoder.decode_next().unwrap().is_some());
}
