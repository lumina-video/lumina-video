use std::time::{Duration, Instant};

use lumina_video_core::player::CorePlayer;
use lumina_video_core::video::VideoState;

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let i = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted.get(i).copied().unwrap_or(f64::NAN)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(url) = args.next() else {
        eprintln!("usage: clock_probe <file or url> [seconds] [start_seconds]");
        std::process::exit(1);
    };
    let url = if url.contains("://") {
        url
    } else {
        format!("file://{url}")
    };
    let seconds: f64 = args.next().and_then(|s| s.parse().ok()).unwrap_or(10.0);
    let start: f64 = args.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);

    let mut player = CorePlayer::new(url);
    player.init_decoder();
    let opened = Instant::now();
    while !player.check_init_complete() {
        if opened.elapsed() > Duration::from_secs(60) {
            eprintln!("init timed out");
            std::process::exit(2);
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    if let VideoState::Error(e) = player.state() {
        eprintln!("open failed: {e:?}");
        std::process::exit(3);
    }
    let source_fps = player.frame_rate().unwrap_or(0.0) as f64;
    if start > 0.0 {
        player.seek(Duration::from_secs_f64(start));
    }
    player.play();
    let began = Instant::now();
    let mut shown: Vec<f64> = Vec::new();
    let mut offsets_ms: Vec<f64> = Vec::new();
    let mut first_ms = f64::NAN;
    let mut last_pts = Duration::ZERO;
    let mut pts_backwards = 0u32;
    let mut audio_first_ms: Option<f64> = None;
    let mut last_tick = Instant::now();
    while began.elapsed() < Duration::from_secs_f64(seconds) {
        if audio_first_ms.is_none() && player.audio_handle().samples_played() > 0 {
            audio_first_ms = Some(began.elapsed().as_secs_f64() * 1000.0);
        }
        if std::env::var_os("PROBE_TICK").is_some() && last_tick.elapsed() >= Duration::from_secs(1)
        {
            last_tick = Instant::now();
            eprintln!(
                "t={:.0}s queue={} shown={} position={:.2} played={}",
                began.elapsed().as_secs_f64(),
                player.frame_queue().len(),
                shown.len(),
                player.position().as_secs_f64(),
                player.audio_handle().samples_played()
            );
        }
        if let Some(frame) = player.poll_new_frame() {
            let t = began.elapsed().as_secs_f64();
            if shown.is_empty() {
                first_ms = t * 1000.0;
            }
            if frame.pts < last_pts {
                pts_backwards += 1;
            }
            last_pts = frame.pts;
            shown.push(t);
            let clock = player.audio_handle().position_for_sync();
            if std::env::var_os("PROBE_FRAMES").is_some() {
                eprintln!(
                    "frame t_ms={:.1} pts_ms={:.1} audio_clock_ms={:.1} played={} queue={} raw_ms={:.1} base={:?} played_ms={} offset_us={} delay={:?} lead={:?}",
                    t * 1000.0,
                    frame.pts.as_secs_f64() * 1000.0,
                    clock.as_secs_f64() * 1000.0,
                    player.audio_handle().samples_played(),
                    player.frame_queue().len(),
                    player.audio_handle().position().as_secs_f64() * 1000.0,
                    player.audio_handle().audio_base_pts(),
                    player.audio_handle().samples_played_duration().as_millis(),
                    player.audio_handle().stream_pts_offset_us(),
                    player.audio_handle().output_delay(),
                    player.audio_handle().audio_lead()
                );
            }
            if !clock.is_zero() {
                offsets_ms.push(frame.pts.as_secs_f64() * 1000.0 - clock.as_secs_f64() * 1000.0);
            }
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    let wall = began.elapsed().as_secs_f64();
    let handle = player.audio_handle();
    let status = handle.status();
    eprintln!(
        "audio available={} played={} base={:?} epoch={} error={:?} ended={} codec={:?}",
        handle.is_available(),
        handle.samples_played(),
        handle.audio_base_pts(),
        handle.playback_epoch().is_some(),
        status.error,
        status.ended,
        status.codec
    );
    let active = if shown.len() > 1 {
        shown.last().copied().unwrap_or(0.0) - shown.first().copied().unwrap_or(0.0)
    } else {
        0.0
    };
    let shown_fps = if active > 0.0 {
        (shown.len() as f64 - 1.0) / active
    } else {
        0.0
    };
    let mut burst = 0usize;
    let mut lo = 0usize;
    for hi in 0..shown.len() {
        while shown[hi] - shown[lo] >= 0.1 {
            lo += 1;
        }
        burst = burst.max(hi - lo + 1);
    }
    let mut gaps: Vec<f64> = shown.windows(2).map(|w| (w[1] - w[0]) * 1000.0).collect();
    gaps.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut abs: Vec<f64> = offsets_ms.iter().map(|o| o.abs()).collect();
    abs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mean = if offsets_ms.is_empty() {
        f64::NAN
    } else {
        offsets_ms.iter().sum::<f64>() / offsets_ms.len() as f64
    };
    println!(
        "audio_clock_first_ms={} frames={} source_fps={source_fps:.2} shown_fps={shown_fps:.2} first_frame_ms={first_ms:.0} max_frames_in_100ms={burst} gap_p50_ms={:.1} gap_p99_ms={:.1} gap_max_ms={:.1} offset_samples={} offset_mean_ms={mean:.1} offset_abs_p50_ms={:.1} offset_abs_p95_ms={:.1} offset_abs_max_ms={:.1} pts_backwards={pts_backwards} wall_s={wall:.1}",
        audio_first_ms.map_or("never".to_string(), |v| format!("{v:.0}")),
        shown.len(),
        percentile(&gaps, 0.5),
        percentile(&gaps, 0.99),
        gaps.last().copied().unwrap_or(f64::NAN),
        offsets_ms.len(),
        percentile(&abs, 0.5),
        percentile(&abs, 0.95),
        abs.last().copied().unwrap_or(f64::NAN),
    );
}
