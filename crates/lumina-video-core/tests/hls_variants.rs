#![cfg(all(target_os = "linux", feature = "gstreamer"))]

mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::{build_hls, serve};
use lumina_video_core::player::CorePlayer;
use lumina_video_core::video::VideoState;

#[test]
fn hls_master_variants_are_listed_and_selectable() {
    if !common::ffmpeg_available() {
        eprintln!("ffmpeg missing, skipping");
        return;
    }
    let dir = common::scratch_dir("hls");
    if !build_hls(&dir) {
        eprintln!("ffmpeg cannot build hls, skipping");
        return;
    }
    let stop = Arc::new(AtomicBool::new(false));
    let port = serve(dir.clone(), Arc::clone(&stop));

    std::env::set_var("EGUI_VID_FAKE_AUDIO", "1");
    let mut player = CorePlayer::new(format!("http://127.0.0.1:{port}/master.m3u8"));
    player.init_decoder();
    let deadline = Instant::now() + Duration::from_secs(40);
    while !player.check_init_complete() {
        assert!(Instant::now() < deadline, "init timed out");
        std::thread::sleep(Duration::from_millis(25));
    }
    assert!(
        !matches!(player.state(), VideoState::Error(_)),
        "{:?}",
        player.state()
    );

    let info = player.media_info();
    assert_eq!(info.variants.len(), 2, "{info:?}");
    assert_eq!(info.variants[0].height, Some(360));
    assert_eq!(info.variants[1].height, Some(180));
    assert!(info.variants[0].bitrate > info.variants[1].bitrate);
    assert_eq!(info.selected_variant, None);

    player.select_variant(Some(1));
    let until = Instant::now() + Duration::from_secs(10);
    while player.media_info().selected_variant != Some(1) {
        assert!(Instant::now() < until, "variant selection not applied");
        std::thread::sleep(Duration::from_millis(25));
    }
    player.select_variant(None);
    let until = Instant::now() + Duration::from_secs(10);
    while player.media_info().selected_variant.is_some() {
        assert!(Instant::now() < until, "variant reset not applied");
        std::thread::sleep(Duration::from_millis(25));
    }
    stop.store(true, Ordering::Relaxed);
    std::fs::remove_dir_all(dir).ok();
}
