#![cfg(any(target_os = "linux", target_os = "macos"))]

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use lumina_video_core::rust_audio::RustAudioDecoder;

fn make(dir: &Path, name: &str, codec: &str, rate: u32, vcodec: &str) -> Option<PathBuf> {
    if !common::ffmpeg_available() {
        eprintln!("ffmpeg missing, skipping");
        return None;
    }
    let out = dir.join(name);
    let ok = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "lavfi", "-i", "testsrc=s=160x120:r=25:d=4"])
        .args(["-f", "lavfi", "-i"])
        .arg(format!("sine=frequency=440:sample_rate={rate}:duration=4"))
        .args(["-c:v", vcodec, "-g", "10", "-c:a", codec])
        .arg(&out)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !ok {
        eprintln!("ffmpeg cannot build {name}, skipping");
        return None;
    }
    Some(out)
}

fn drain(decoder: &mut RustAudioDecoder, limit: usize) -> (usize, Vec<f32>, Duration) {
    let mut frames = 0;
    let mut samples = Vec::new();
    let mut first_pts = Duration::ZERO;
    for i in 0..limit {
        match decoder.decode_next().unwrap() {
            Some(s) => {
                if i == 0 {
                    first_pts = s.pts;
                }
                assert_eq!(s.channels, 2);
                assert_eq!(s.sample_rate, 48_000);
                frames += s.data.len() / 2;
                samples.extend(s.data.iter().step_by(2).copied());
            }
            None => break,
        }
    }
    (frames, samples, first_pts)
}

fn dominant_hz(left: &[f32], rate: f32) -> f32 {
    let mid = &left[left.len() / 4..left.len() * 3 / 4];
    let crossings = mid.windows(2).filter(|w| w[0] <= 0.0 && w[1] > 0.0).count();
    crossings as f32 / (mid.len() as f32 / rate)
}

fn check(codec: &str, name: &str, rate: u32) {
    check_with(codec, name, rate, "libvpx")
}

fn check_with(codec: &str, name: &str, rate: u32, vcodec: &str) {
    let dir = common::scratch_dir("rust-audio");
    let Some(path) = make(&dir, name, codec, rate, vcodec) else {
        return;
    };
    let mut decoder = RustAudioDecoder::new(path.to_str().unwrap(), 48_000).unwrap();
    assert_eq!(decoder.metadata().codec, codec_name(codec));
    let (frames, samples, first_pts) = drain(&mut decoder, usize::MAX);
    let seconds = frames as f32 / 48_000.0;
    assert!((3.8..4.2).contains(&seconds), "{codec}: {seconds}s decoded");
    assert!(first_pts < Duration::from_millis(100));
    let hz = dominant_hz(&samples, 48_000.0);
    assert!((425.0..455.0).contains(&hz), "{codec}: tone at {hz} Hz");

    decoder.seek(Duration::from_secs(2)).unwrap();
    let s = decoder.decode_next().unwrap().unwrap();
    assert!(
        s.pts >= Duration::from_millis(1500) && s.pts <= Duration::from_millis(2600),
        "{codec}: pts after seek {:?}",
        s.pts
    );
    let (rest, _, _) = drain(&mut decoder, usize::MAX);
    let remaining = (rest as f32 + (s.data.len() / 2) as f32) / 48_000.0;
    assert!(
        (1.5..2.5).contains(&remaining),
        "{codec}: {remaining}s after seek"
    );
    let _ = std::fs::remove_dir_all(dir);
}

fn codec_name(codec: &str) -> &'static str {
    match codec {
        "libopus" => "opus",
        "libvorbis" => "vorbis",
        "flac" => "flac",
        "libmp3lame" => "mp3",
        "pcm_s16le" => "pcm",
        _ => "aac",
    }
}

#[test]
fn flac_in_mkv_decodes_and_seeks() {
    check_with("flac", "c.mkv", 48_000, "libx264");
}

#[test]
fn mp3_in_mkv_resamples_and_seeks() {
    check_with("libmp3lame", "d.mkv", 44_100, "libx264");
}

#[test]
fn pcm_in_mkv_decodes_and_seeks() {
    check_with("pcm_s16le", "e.mkv", 48_000, "libx264");
}

#[test]
fn opus_in_webm_decodes_and_seeks() {
    check("libopus", "a.webm", 48_000);
}

#[test]
fn vorbis_in_webm_resamples_and_seeks() {
    check("libvorbis", "b.webm", 44_100);
}
