#![cfg(all(target_os = "linux", feature = "gstreamer"))]

mod common;

use std::time::{Duration, Instant};

use lumina_video_core::player::CorePlayer;
use lumina_video_core::video::VideoState;

fn clip(dir: &std::path::Path) -> Option<std::path::PathBuf> {
    if !common::ffmpeg_available() {
        return None;
    }
    let out = dir.join("pace.mkv");
    let ok = std::process::Command::new("ffmpeg")
        .args(["-loglevel", "error", "-y"])
        .args(["-f", "lavfi", "-i", "testsrc2=s=640x360:r=24:d=6"])
        .args(["-f", "lavfi", "-i", "sine=frequency=440:duration=6"])
        .args([
            "-c:v", "libx264", "-g", "96", "-pix_fmt", "yuv420p", "-c:a", "aac",
        ])
        .arg(&out)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    ok.then_some(out)
}

#[test]
fn native_audio_clock_drives_the_scheduler_so_frames_arrive_at_the_frame_rate() {
    let dir = std::env::temp_dir().join(format!("lumina-pace-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let Some(path) = clip(&dir) else {
        eprintln!("ffmpeg missing, skipping");
        return;
    };
    std::env::set_var("EGUI_VID_FAKE_AUDIO", "1");
    let mut player = CorePlayer::new(format!("file://{}", path.display()));
    player.init_decoder();
    let deadline = Instant::now() + Duration::from_secs(30);
    while !player.check_init_complete() {
        assert!(Instant::now() < deadline, "init timed out");
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(!matches!(player.state(), VideoState::Error(_)));
    player.play();
    let mut first = None;
    let until = Instant::now() + Duration::from_secs(10);
    while first.is_none() && Instant::now() < until {
        if let Some(f) = player.poll_new_frame() {
            first = Some(f.pts);
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(first.is_some(), "no first frame");
    let start = Instant::now();
    let mut delivered = 0u32;
    while start.elapsed() < Duration::from_secs(3) {
        if player.poll_new_frame().is_some() {
            delivered += 1;
        }
        std::thread::sleep(Duration::from_micros(16_667));
    }
    let fps = f64::from(delivered) / start.elapsed().as_secs_f64();
    assert!(
        player.audio_handle().is_using_native_position(),
        "the decoder position never reached the audio clock"
    );
    assert!(
        fps >= 22.5,
        "delivered {fps:.1} fps, expected the clip rate of 24"
    );
    std::fs::remove_dir_all(dir).ok();
}
