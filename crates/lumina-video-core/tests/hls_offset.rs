#![cfg(feature = "gstreamer")]

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use lumina_video_core::player::CorePlayer;
use lumina_video_core::video::VideoState;

mod common;

fn build_offset_hls(dir: &Path, offset_secs: u32) -> bool {
    Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=12"])
        .args([
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=12",
        ])
        .args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "25"])
        .args(["-c:a", "aac"])
        .args(["-output_ts_offset", &offset_secs.to_string()])
        .args(["-f", "hls", "-hls_time", "3", "-hls_playlist_type", "vod"])
        .arg("-hls_segment_filename")
        .arg(dir.join("seg%d.ts"))
        .arg(dir.join("index.m3u8"))
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn serve(root: PathBuf, stop: Arc<AtomicBool>) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        while !stop.load(Ordering::Relaxed) {
            let Ok((mut stream, _)) = listener.accept() else {
                std::thread::sleep(Duration::from_millis(10));
                continue;
            };
            let root = root.clone();
            std::thread::spawn(move || {
                stream.set_nonblocking(false).ok();
                let mut buf = [0u8; 2048];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]).to_string();
                let path = req
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or("/")
                    .trim_start_matches('/')
                    .split('?')
                    .next()
                    .unwrap_or("")
                    .to_string();
                match std::fs::read(root.join(&path)) {
                    Ok(body) => {
                        let ctype = if path.ends_with(".m3u8") {
                            "application/vnd.apple.mpegurl"
                        } else {
                            "video/mp2t"
                        };
                        let head = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(head.as_bytes());
                        let _ = stream.write_all(&body);
                    }
                    Err(_) => {
                        let _ = stream.write_all(
                            b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                        );
                    }
                }
            });
        }
    });
    port
}

#[test]
fn hls_frames_carry_playlist_time_not_the_mpegts_clock() {
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("hls-offset");
    if !build_offset_hls(&dir, 62) {
        return;
    }
    let stop = Arc::new(AtomicBool::new(false));
    let port = serve(dir.clone(), Arc::clone(&stop));
    std::env::set_var("EGUI_VID_FAKE_AUDIO", "1");
    let mut player = CorePlayer::new(format!("http://127.0.0.1:{port}/index.m3u8"));
    player.init_decoder();
    let deadline = Instant::now() + Duration::from_secs(40);
    while !player.check_init_complete() {
        assert!(Instant::now() < deadline, "init timed out");
        std::thread::sleep(Duration::from_millis(25));
    }
    assert!(!matches!(player.state(), VideoState::Error(_)));
    player.play();
    let mut first = None;
    let until = Instant::now() + Duration::from_secs(20);
    while first.is_none() && Instant::now() < until {
        if let Some(f) = player.poll_frame() {
            first = Some(f.pts);
        }
        std::thread::sleep(Duration::from_millis(15));
    }
    stop.store(true, Ordering::Relaxed);
    std::fs::remove_dir_all(dir).ok();
    let first = first.expect("a frame");
    assert!(
        first < Duration::from_secs(5),
        "first frame pts {first:?}, expected near the start of the playlist"
    );
}
