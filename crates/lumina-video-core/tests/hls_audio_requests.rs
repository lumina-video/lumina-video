#![cfg(all(
    feature = "ffmpeg",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]

mod common;

use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

use lumina_video_core::media_backend::{default_providers, AudioOutput};
use lumina_video_core::media_decoder::MediaAudioDecoder;

#[test]
fn the_audio_side_of_a_muxed_hls_stream_downloads_only_the_lowest_variant() {
    if !common::ffmpeg_available() {
        eprintln!("ffmpeg missing, skipping");
        return;
    }
    let dir = common::scratch_dir("hls-audio-requests");
    assert!(
        common::build_hls_for(&dir, 6),
        "could not build the fixture"
    );
    let stop = Arc::new(AtomicBool::new(false));
    let (port, log) = common::serve_logged(dir.clone(), Arc::clone(&stop));
    let url = format!("http://127.0.0.1:{port}/master.m3u8");

    let mut audio = MediaAudioDecoder::open(
        &url,
        Arc::new(default_providers().expect("ffmpeg backend")),
        AudioOutput {
            sample_rate: 48_000,
            channels: 2,
        },
        true,
    )
    .expect("open audio");
    let after_open = log.lock().expect("log").len();
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut frames = 0usize;
    while frames < 100 && Instant::now() < deadline {
        match audio.decode_next() {
            Ok(Some(_)) => frames += 1,
            Ok(None) => break,
            Err(e) => panic!("audio decode failed: {e}"),
        }
    }
    drop(audio);
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    assert!(frames > 0, "no audio was decoded");

    let requests: Vec<String> = log.lock().expect("log")[after_open..].to_vec();
    let segments_of = |variant: &str| {
        requests
            .iter()
            .filter(|p| p.starts_with(&format!("s_{variant}_")))
            .count()
    };
    let top = segments_of("0");
    let lowest = segments_of("1");
    assert!(
        lowest > 0 && top == 0,
        "audio fetched {top} segments of the top variant and {lowest} of the lowest after opening; requests: {requests:?}"
    );
}
