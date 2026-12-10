use std::time::{Duration, Instant};

use lumina_video_core::player::CorePlayer;
use lumina_video_core::video::VideoState;

#[cfg(unix)]
fn cpu_and_peak_rss() -> Option<(f64, u64)> {
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: usage is a valid, zeroed rusage and RUSAGE_SELF is a valid target.
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
    let cpu = usage.ru_utime.tv_sec as f64
        + usage.ru_utime.tv_usec as f64 / 1e6
        + usage.ru_stime.tv_sec as f64
        + usage.ru_stime.tv_usec as f64 / 1e6;
    let peak_kb = if cfg!(target_os = "macos") {
        usage.ru_maxrss as u64 / 1024
    } else {
        usage.ru_maxrss as u64
    };
    Some((cpu, peak_kb))
}

#[cfg(all(windows, feature = "windows-native-video"))]
fn cpu_and_peak_rss() -> Option<(f64, u64)> {
    use windows::Win32::Foundation::FILETIME;
    use windows::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    let ticks =
        |t: FILETIME| ((t.dwHighDateTime as u64) << 32 | t.dwLowDateTime as u64) as f64 / 1e7;
    let mut created = FILETIME::default();
    let mut exited = FILETIME::default();
    let mut kernel = FILETIME::default();
    let mut user = FILETIME::default();
    let mut counters = PROCESS_MEMORY_COUNTERS::default();
    // SAFETY: the pseudo handle from GetCurrentProcess is always valid and every out pointer is a live local.
    unsafe {
        let process = GetCurrentProcess();
        let _ = GetProcessTimes(process, &mut created, &mut exited, &mut kernel, &mut user);
        let _ = GetProcessMemoryInfo(
            process,
            &mut counters,
            std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        );
    }
    Some((
        ticks(kernel) + ticks(user),
        counters.PeakWorkingSetSize as u64 / 1024,
    ))
}

#[cfg(not(any(unix, all(windows, feature = "windows-native-video"))))]
fn cpu_and_peak_rss() -> Option<(f64, u64)> {
    None
}

fn resource_fields(before: Option<(f64, u64)>, after: Option<(f64, u64)>, wall: f64) -> String {
    match (before, after) {
        (Some((cpu_before, _)), Some((cpu_after, peak_kb))) => format!(
            "cpu_s_per_s={:.4} peak_rss_mb={:.1}",
            (cpu_after - cpu_before) / wall,
            peak_kb as f64 / 1024.0
        ),
        _ => "cpu_s_per_s=unavailable peak_rss_mb=unavailable".to_string(),
    }
}

#[cfg(target_os = "macos")]
fn pump(d: Duration) {
    // SAFETY: kCFRunLoopDefaultMode is a valid mode constant and the call is made on the main thread.
    unsafe {
        if let Some(mode) = objc2_core_foundation::kCFRunLoopDefaultMode {
            objc2_core_foundation::CFRunLoop::run_in_mode(Some(mode), 0.0, false);
        }
    }
    std::thread::sleep(d);
}

#[cfg(not(target_os = "macos"))]
fn pump(d: Duration) {
    std::thread::sleep(d);
}

fn main() {
    let mut args = std::env::args().skip(1);
    let url = args.next().expect("usage: playback_bench <url> [seconds]");
    let url = if url.contains("://") {
        url
    } else {
        format!("file://{url}")
    };
    let seconds: f64 = args.next().and_then(|s| s.parse().ok()).unwrap_or(20.0);

    let t0 = Instant::now();
    let mut player = CorePlayer::new(url);
    player.init_decoder();
    while !player.check_init_complete() {
        if t0.elapsed() > Duration::from_secs(60) {
            eprintln!("init timed out");
            std::process::exit(2);
        }
        pump(Duration::from_millis(2));
    }
    if let VideoState::Error(e) = player.state() {
        eprintln!("open failed: {e:?}");
        std::process::exit(3);
    }
    let init_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let fps = player.frame_rate().unwrap_or(30.0) as f64;

    player.play_with_muted(true);
    let play_start = Instant::now();
    let cpu_before = cpu_and_peak_rss();
    let mut first_frame_ms = None;
    let mut frames = 0u64;
    let mut first_pts = None;
    let mut last_pts = Duration::ZERO;
    let mut max_gap = Duration::ZERO;
    let end = Duration::from_secs_f64(seconds);
    while play_start.elapsed() < end {
        if let Some(f) = player.poll_frame() {
            if first_frame_ms.is_none() {
                first_frame_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
            }
            if first_pts.is_none() {
                first_pts = Some(f.pts);
            } else if f.pts != last_pts {
                max_gap = max_gap.max(f.pts.saturating_sub(last_pts));
            }
            if f.pts != last_pts || frames == 0 {
                frames += 1;
            }
            last_pts = f.pts;
        }
        pump(Duration::from_millis(4));
    }
    let wall = play_start.elapsed().as_secs_f64();
    eprintln!("decode_path={:?}", player.decode_path());
    let cpu_after = cpu_and_peak_rss();
    let first = first_frame_ms.unwrap_or(f64::NAN);
    let span = last_pts
        .saturating_sub(first_pts.unwrap_or(Duration::ZERO))
        .as_secs_f64();
    let expected = span * fps + 1.0;
    let dropped = (expected - frames as f64).max(0.0);
    println!(
        "first_frame_ms={first:.1} init_ms={init_ms:.1} {} frames={frames} pts_span_s={span:.2} dropped={dropped:.0} max_pts_gap_ms={:.1} fps={fps:.2} wall_s={wall:.2}",
        resource_fields(cpu_before, cpu_after, wall),
        max_gap.as_secs_f64() * 1000.0,
    );
}

#[cfg(test)]
mod tests {
    use super::resource_fields;

    #[test]
    fn unavailable_resource_counters_are_not_reported_as_zero() {
        let line = resource_fields(None, None, 10.0);
        assert_eq!(line, "cpu_s_per_s=unavailable peak_rss_mb=unavailable");
        assert!(!line.contains("0.0"));
    }

    #[test]
    fn available_resource_counters_are_formatted() {
        let line = resource_fields(Some((1.0, 0)), Some((6.0, 2048)), 10.0);
        assert_eq!(line, "cpu_s_per_s=0.5000 peak_rss_mb=2.0");
    }
}
