#![cfg(all(feature = "ffmpeg", target_os = "linux"))]

mod common;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::{build_hls_for, serve_with_rate};
use lumina_video_core::media_backend::default_providers;
use lumina_video_core::media_decoder::MediaVideoDecoder;
use lumina_video_core::video::VideoDecoderBackend;

struct Run {
    decoder: MediaVideoDecoder,
    last: Duration,
    max_gap: Duration,
    frames: u64,
}

impl Run {
    fn pump_until(&mut self, what: &str, limit: Duration, done: impl Fn(Option<u32>) -> bool) {
        let started = Instant::now();
        loop {
            let active = self.decoder.media_info().unwrap().snapshot().active_variant;
            if done(active) {
                return;
            }
            assert!(
                started.elapsed() < limit,
                "timed out waiting for {what}, active {active:?}, frames {}",
                self.frames
            );
            match self.decoder.decode_next().expect("decode") {
                Some(f) => {
                    if self.frames > 0 && f.pts < self.last {
                        eprintln!(
                            "BACK {:?} -> {:?} active {active:?} frame {}",
                            self.last, f.pts, self.frames
                        );
                    }
                    if self.frames > 0 {
                        assert!(
                            f.pts >= self.last,
                            "pts went back {:?} -> {:?}",
                            self.last,
                            f.pts
                        );
                        self.max_gap = self.max_gap.max(f.pts - self.last);
                    }
                    self.last = f.pts;
                    self.frames += 1;
                }
                None => panic!("stream ended while waiting for {what}"),
            }
        }
    }
}

#[test]
fn the_variant_follows_the_bandwidth_up_and_down() {
    if !common::ffmpeg_available() {
        eprintln!("ffmpeg missing, skipping");
        return;
    }
    let dir = common::scratch_dir("abr");
    if !build_hls_for(&dir, 90) {
        eprintln!("ffmpeg cannot build hls, skipping");
        return;
    }
    let stop = Arc::new(AtomicBool::new(false));
    let rate = Arc::new(AtomicUsize::new(0));
    let port = serve_with_rate(dir.clone(), Arc::clone(&stop), Arc::clone(&rate));
    let url = format!("http://127.0.0.1:{port}/master.m3u8");
    let providers = Arc::new(default_providers().expect("ffmpeg backend"));
    let decoder = MediaVideoDecoder::open(&url, providers).expect("open");
    let info = decoder.media_info().unwrap().snapshot();
    assert_eq!(info.variants.len(), 2);
    assert_eq!(info.variants[0].height, Some(360));
    assert_eq!(info.active_variant, Some(1), "starts on the lowest variant");
    let mut run = Run {
        decoder,
        last: Duration::ZERO,
        max_gap: Duration::ZERO,
        frames: 0,
    };

    run.pump_until("climb on a fast link", Duration::from_secs(60), |a| {
        a == Some(0)
    });

    rate.store(110_000, Ordering::Relaxed);
    run.pump_until("step down on a slow link", Duration::from_secs(80), |a| {
        a == Some(1)
    });

    rate.store(0, Ordering::Relaxed);
    run.pump_until("climb after recovery", Duration::from_secs(80), |a| {
        a == Some(0)
    });

    assert!(
        run.max_gap < Duration::from_millis(1500),
        "playback gap of {:?} across switches",
        run.max_gap
    );
    stop.store(true, Ordering::Relaxed);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn a_pinned_variant_is_not_overridden_by_the_bandwidth() {
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("abr-pin");
    if !build_hls_for(&dir, 30) {
        return;
    }
    let stop = Arc::new(AtomicBool::new(false));
    let rate = Arc::new(AtomicUsize::new(0));
    let port = serve_with_rate(dir.clone(), Arc::clone(&stop), rate);
    let url = format!("http://127.0.0.1:{port}/master.m3u8");
    let providers = Arc::new(default_providers().expect("ffmpeg backend"));
    let mut decoder = MediaVideoDecoder::open(&url, providers).expect("open");
    decoder.select_variant(Some(1)).unwrap();
    let started = Instant::now();
    let mut frames = 0;
    while started.elapsed() < Duration::from_secs(8) && frames < 150 {
        if decoder.decode_next().expect("decode").is_some() {
            frames += 1;
        }
    }
    let info = decoder.media_info().unwrap().snapshot();
    assert_eq!(info.selected_variant, Some(1));
    assert_eq!(info.active_variant, Some(1));
    decoder.select_variant(None).unwrap();
    assert_eq!(
        decoder.media_info().unwrap().snapshot().selected_variant,
        None
    );
    stop.store(true, Ordering::Relaxed);
    std::fs::remove_dir_all(dir).ok();
}
