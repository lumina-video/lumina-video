#![cfg(all(
    feature = "ffmpeg",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]

mod common;

use std::io::{Read, Write};
use std::net::TcpListener;
use std::process::Command;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use lumina_video_core::player::CorePlayer;

fn stalling_server(body: Vec<u8>, send: usize) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut socket) = stream else { continue };
            let body = body.clone();
            std::thread::spawn(move || {
                let mut request = [0u8; 4096];
                let _ = socket.read(&mut request);
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: video/mp4\r\nContent-Length: {}\r\n\r\n",
                    body.len()
                );
                let _ = socket.write_all(head.as_bytes());
                let _ = socket.write_all(&body[..send.min(body.len())]);
                std::thread::sleep(Duration::from_secs(120));
            });
        }
    });
    port
}

fn faststart_mp4(dir: &std::path::Path) -> Option<std::path::PathBuf> {
    if !common::ffmpeg_available() {
        return None;
    }
    let out = dir.join("stall.mp4");
    let status = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "lavfi", "-i", "testsrc2=s=640x360:r=25:d=20"])
        .args([
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=20",
        ])
        .args([
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
        ])
        .args(["-c:a", "aac", "-movflags", "+faststart"])
        .arg(&out)
        .status()
        .ok()?;
    status.success().then_some(out)
}

#[test]
fn dropping_a_player_whose_network_read_stalls_returns_quickly() {
    if cfg!(any(target_os = "windows", target_os = "macos")) {
        std::env::set_var("LUMINA_VIDEO_BACKEND", "ffmpeg");
    }
    let dir = common::scratch_dir("stall");
    let Some(mp4) = faststart_mp4(&dir) else {
        common::fixture_failed("ffmpeg cannot make the stall fixture");
        return;
    };
    let body = std::fs::read(mp4).expect("read fixture");
    let port = stalling_server(body.clone(), body.len() / 10);
    let url = format!("http://127.0.0.1:{port}/stall.mp4");
    let (ready_tx, ready_rx) = mpsc::channel();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut player = CorePlayer::new(url);
        player.init_decoder();
        let deadline = Instant::now() + Duration::from_secs(20);
        while !player.check_init_complete() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        player.play_with_muted(true);
        let play_until = Instant::now() + Duration::from_secs(5);
        let mut frames = 0;
        while Instant::now() < play_until {
            if player.poll_frame().is_some() {
                frames += 1;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        ready_tx.send(frames).ok();
        let started = Instant::now();
        drop(player);
        tx.send(started.elapsed()).ok();
    });
    let frames = ready_rx
        .recv_timeout(Duration::from_secs(40))
        .expect("the player never finished its playback phase");
    let took = rx
        .recv_timeout(Duration::from_secs(25))
        .expect("dropping the player did not return within 25 s of a stalled read");
    assert!(frames > 0, "the player never reached the stalled read");
    assert!(
        took < Duration::from_secs(3),
        "drop took {took:?} with a stalled read"
    );
}
