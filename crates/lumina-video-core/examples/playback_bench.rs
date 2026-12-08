use std::time::{Duration, Instant};

use lumina_video_core::player::CorePlayer;
use lumina_video_core::video::VideoState;

fn proc_cpu_seconds() -> f64 {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let after = stat.rsplit(')').next().unwrap_or("");
    let fields: Vec<&str> = after.split_whitespace().collect();
    let utime: f64 = fields.get(11).and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let stime: f64 = fields.get(12).and_then(|v| v.parse().ok()).unwrap_or(0.0);
    (utime + stime) / 100.0
}

fn peak_rss_kb() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .unwrap_or_default()
        .lines()
        .find_map(|l| l.strip_prefix("VmHWM:"))
        .and_then(|v| v.split_whitespace().next().and_then(|n| n.parse().ok()))
        .unwrap_or(0)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("file");
    let seconds: u64 = args.next().and_then(|v| v.parse().ok()).unwrap_or(20);
    std::env::set_var("EGUI_VID_FAKE_AUDIO", "1");

    let t0 = Instant::now();
    let cpu0 = proc_cpu_seconds();
    let mut player = CorePlayer::new(format!("file://{path}"));
    player.init_decoder();
    while !player.check_init_complete() {
        if t0.elapsed() > Duration::from_secs(30) {
            eprintln!("init timed out");
            std::process::exit(2);
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    if let VideoState::Error(e) = player.state() {
        eprintln!("error {e:?}");
        std::process::exit(3);
    }
    let init_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let fps = player.metadata().map(|m| m.frame_rate).unwrap_or(30.0);
    let frame_dur = Duration::from_secs_f64(1.0 / fps as f64);
    player.play_with_muted(true);
    let play_at = Instant::now();
    let mut first_frame_ms = None;
    let mut shown = 0u64;
    let mut skipped = 0u64;
    let mut last_pts: Option<Duration> = None;
    let run_until = play_at + Duration::from_secs(seconds);
    while Instant::now() < run_until {
        if let Some(f) = player.poll_frame() {
            if first_frame_ms.is_none() {
                first_frame_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
            }
            shown += 1;
            if let Some(prev) = last_pts {
                if f.pts > prev {
                    let steps = (f.pts - prev).as_secs_f64() / frame_dur.as_secs_f64();
                    let missed = steps.round() as i64 - 1;
                    if missed > 0 {
                        skipped += missed as u64;
                    }
                }
            }
            last_pts = Some(f.pts);
        }
        std::thread::sleep(Duration::from_millis(4));
    }
    let wall = play_at.elapsed().as_secs_f64();
    let ah = player.audio_handle();
    eprintln!(
        "audio available={} position={:?} samples_played={} base={:?} stalled={} rate={}",
        ah.is_available(),
        ah.position(),
        ah.samples_played(),
        ah.audio_base_pts(),
        ah.is_audio_stalled(),
        player.scheduler().rate()
    );
    let cpu = proc_cpu_seconds() - cpu0;
    println!(
        "init_ms={:.1} first_frame_ms={:.1} cpu_s={:.3} cpu_pct={:.1} shown={} skipped={} rss_kb={} media_s={:.2} wall_s={:.2}",
        init_ms,
        first_frame_ms.unwrap_or(-1.0),
        cpu,
        cpu / wall * 100.0,
        shown,
        skipped,
        peak_rss_kb(),
        last_pts.map(|p| p.as_secs_f64()).unwrap_or(0.0),
        wall
    );
}
