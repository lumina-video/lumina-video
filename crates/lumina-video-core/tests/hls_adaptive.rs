#![cfg(all(
    feature = "ffmpeg",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]

mod common;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::serve_with_rate;
use lumina_video_core::media_backend::default_providers;
use lumina_video_core::media_decoder::MediaVideoDecoder;
use lumina_video_core::video::VideoDecoderBackend;

fn build_long_hls(dir: &std::path::Path) -> bool {
    std::process::Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "lavfi", "-i", "testsrc2=s=640x360:r=25:d=40"])
        .args([
            "-filter_complex",
            "[0:v]split=2[a][b];[b]scale=320:180[small]",
        ])
        .args(["-map", "[a]", "-map", "[small]"])
        .args([
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "25",
            "-sc_threshold",
            "0",
        ])
        .args([
            "-b:v:0",
            "1500k",
            "-maxrate:v:0",
            "1500k",
            "-bufsize:v:0",
            "1500k",
        ])
        .args([
            "-b:v:1",
            "300k",
            "-maxrate:v:1",
            "300k",
            "-bufsize:v:1",
            "300k",
        ])
        .args(["-f", "hls", "-hls_time", "2", "-hls_playlist_type", "vod"])
        .args(["-master_pl_name", "master.m3u8"])
        .args(["-var_stream_map", "v:0 v:1"])
        .arg("-hls_segment_filename")
        .arg(dir.join("s_%v_%d.ts"))
        .arg(dir.join("v_%v.m3u8"))
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

struct Fixture {
    url: String,
    rate: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

fn fixture() -> Option<Fixture> {
    if !common::ffmpeg_available() {
        eprintln!("ffmpeg missing, skipping");
        return None;
    }
    let dir = common::scratch_dir("abr");
    if !build_long_hls(&dir) {
        common::fixture_failed("ffmpeg cannot build hls");
        return None;
    }
    let stop = Arc::new(AtomicBool::new(false));
    let rate = Arc::new(AtomicUsize::new(0));
    let port = serve_with_rate(dir, Arc::clone(&stop), Arc::clone(&rate));
    Some(Fixture {
        url: format!("http://127.0.0.1:{port}/master.m3u8"),
        rate,
        stop,
    })
}

#[derive(Default)]
struct Cadence {
    last: Option<Duration>,
    max_gap: Duration,
    frames: u64,
}

impl Cadence {
    fn see(&mut self, pts: Duration) {
        if let Some(prev) = self.last {
            assert!(pts >= prev, "pts went back {prev:?} -> {pts:?}");
            self.max_gap = self.max_gap.max(pts - prev);
        }
        self.last = Some(pts);
        self.frames += 1;
    }
}

fn decode_until(
    d: &mut MediaVideoDecoder,
    cadence: &mut Cadence,
    what: &str,
    seconds: u64,
    mut done: impl FnMut(&mut MediaVideoDecoder) -> bool,
) {
    let deadline = Instant::now() + Duration::from_secs(seconds);
    while !done(d) {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        match d.decode_next().unwrap() {
            Some(frame) => cadence.see(frame.pts),
            None if d.is_eof() => panic!("stream ended while waiting for {what}"),
            None => {}
        }
    }
}

fn open(f: &Fixture) -> MediaVideoDecoder {
    MediaVideoDecoder::open(&f.url, Arc::new(default_providers().unwrap())).expect("open")
}

#[test]
fn bandwidth_changes_switch_the_variant_down_and_up_without_a_gap() {
    let Some(f) = fixture() else { return };
    let mut d = open(&f);
    let info = d.media_info().unwrap();
    assert_eq!(info.snapshot().variants.len(), 2);
    let top = 0u32;
    let low = 1u32;
    let mut cadence = Cadence::default();
    assert_eq!(info.snapshot().active_variant, Some(low));

    f.rate.store(0, Ordering::Relaxed);
    decode_until(&mut d, &mut cadence, "the climb on a fast link", 30, |d| {
        d.active_variant() == Some(top)
    });
    assert_eq!(d.metadata().height, 360);

    f.rate.store(60_000, Ordering::Relaxed);
    decode_until(
        &mut d,
        &mut cadence,
        "a step down on a throttled link",
        60,
        |d| d.active_variant() == Some(low),
    );
    assert_eq!(info.snapshot().active_variant, Some(low));
    assert_eq!(d.metadata().height, 180);

    f.rate.store(0, Ordering::Relaxed);
    decode_until(
        &mut d,
        &mut cadence,
        "a step back up on a fast link",
        60,
        |d| d.active_variant() == Some(top),
    );
    assert_eq!(d.metadata().height, 360);
    assert!(cadence.frames > 100);
    assert!(
        cadence.max_gap < Duration::from_millis(1500),
        "playback gap of {:?} across the switches",
        cadence.max_gap
    );
}

#[test]
fn a_switch_resumes_at_the_next_frame_not_the_start() {
    let Some(f) = fixture() else { return };
    let mut d = open(&f);
    let mut cadence = Cadence::default();
    f.rate.store(0, Ordering::Relaxed);
    decode_until(&mut d, &mut cadence, "the top variant", 30, |d| {
        d.active_variant() == Some(0)
    });
    let mut before = Duration::ZERO;
    for _ in 0..30 {
        if let Some(frame) = d.decode_next().unwrap() {
            before = frame.pts;
        }
    }
    d.select_variant(Some(1)).unwrap();
    let mut after = Vec::new();
    for _ in 0..20 {
        if let Some(frame) = d.decode_next().unwrap() {
            after.push(frame.pts);
        }
    }
    assert_eq!(d.active_variant(), Some(1));
    assert_eq!(d.metadata().height, 180);
    assert!(
        after.iter().all(|p| *p > before),
        "frames repeated after the switch: before {before:?}, after {after:?}"
    );
    let first_after = *after.first().expect("a frame after the switch");
    let frame_interval = Duration::from_millis(40);
    let gap = first_after.saturating_sub(before);
    assert!(
        gap <= frame_interval * 3,
        "gap of {gap:?} at the switch, one frame is {frame_interval:?}"
    );
}

#[test]
fn pinning_stops_the_automatic_switching_and_auto_resumes_it() {
    let Some(f) = fixture() else { return };
    let mut d = open(&f);
    d.select_variant(Some(1)).unwrap();
    assert_eq!(d.media_info().unwrap().snapshot().selected_variant, Some(1));
    f.rate.store(0, Ordering::Relaxed);
    for _ in 0..300 {
        d.decode_next().unwrap();
        assert_eq!(d.active_variant(), Some(1), "pinned variant moved");
    }
    d.select_variant(None).unwrap();
    assert_eq!(d.media_info().unwrap().snapshot().selected_variant, None);
    decode_until(
        &mut d,
        &mut Cadence::default(),
        "automatic climb after unpinning",
        30,
        |d| d.active_variant() == Some(0),
    );
}

#[test]
fn a_non_adaptive_file_refuses_variant_selection() {
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("abr-plain");
    let mkv = common::rich_mkv(&dir);
    let mut d = MediaVideoDecoder::open(
        mkv.to_str().unwrap(),
        Arc::new(default_providers().unwrap()),
    )
    .unwrap();
    assert!(d.select_variant(Some(0)).is_err());
    assert_eq!(d.active_variant(), None);
}
