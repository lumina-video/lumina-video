#![cfg(any(target_os = "linux", target_os = "macos"))]

mod common;

use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use lumina_video_core::mkv;
use matroska_demuxer::{Frame, TrackType};

struct Server {
    port: u16,
    stop: Arc<AtomicBool>,
    ranges: Arc<AtomicUsize>,
}

impl Server {
    fn start(body: Vec<u8>, honour_ranges: bool) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let ranges = Arc::new(AtomicUsize::new(0));
        let (s, r) = (Arc::clone(&stop), Arc::clone(&ranges));
        let body = Arc::new(body);
        std::thread::spawn(move || {
            while !s.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((conn, _)) => {
                        let body = Arc::clone(&body);
                        let r = Arc::clone(&r);
                        std::thread::spawn(move || serve(conn, &body, honour_ranges, &r));
                    }
                    Err(_) => std::thread::sleep(Duration::from_millis(5)),
                }
            }
        });
        Self { port, stop, ranges }
    }

    fn url(&self, name: &str) -> String {
        format!("http://127.0.0.1:{}/{name}", self.port)
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

fn serve(mut conn: TcpStream, body: &[u8], honour_ranges: bool, ranges: &AtomicUsize) {
    conn.set_nonblocking(false).unwrap();
    let mut reader = BufReader::new(conn.try_clone().unwrap());
    loop {
        let mut range = None;
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            return;
        }
        loop {
            let mut h = String::new();
            if reader.read_line(&mut h).unwrap_or(0) == 0 {
                return;
            }
            if h == "\r\n" {
                break;
            }
            if let Some(v) = h.to_ascii_lowercase().strip_prefix("range: bytes=") {
                let (a, b) = v.trim().split_once('-').unwrap();
                range = Some((a.parse::<usize>().unwrap(), b.parse::<usize>().unwrap()));
            }
        }
        match range {
            Some((a, b)) if honour_ranges => {
                ranges.fetch_add(1, Ordering::Relaxed);
                let b = b.min(body.len() - 1);
                let part = &body[a..=b];
                let head = format!(
                    "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {a}-{b}/{}\r\nContent-Length: {}\r\n\r\n",
                    body.len(),
                    part.len()
                );
                if conn.write_all(head.as_bytes()).is_err() || conn.write_all(part).is_err() {
                    return;
                }
            }
            _ => {
                let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", body.len());
                if conn.write_all(head.as_bytes()).is_err() || conn.write_all(body).is_err() {
                    return;
                }
            }
        }
    }
}

fn build() -> Option<PathBuf> {
    if !common::ffmpeg_available() {
        eprintln!("ffmpeg missing, skipping");
        return None;
    }
    let dir = common::scratch_dir("mkv-http");
    let out = dir.join("v.webm");
    Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "lavfi", "-i", "testsrc=s=160x120:r=25:d=20"])
        .args(["-f", "lavfi", "-i", "sine=frequency=440:duration=20"])
        .args([
            "-c:v",
            "libvpx-vp9",
            "-b:v",
            "300k",
            "-g",
            "25",
            "-c:a",
            "libopus",
        ])
        .arg(&out)
        .status()
        .ok()?
        .success()
        .then_some(out)
}

fn video_track(file: &mkv::MkvFile) -> u64 {
    mkv::first_track(file, TrackType::Video, &["V_VP9"])
        .unwrap()
        .track_number()
        .get()
}

fn count_frames_after_seek(url: &str, secs: f64) -> (usize, f64) {
    let mut file = mkv::open(url).unwrap();
    let track = video_track(&file);
    let scale = file.info().timestamp_scale().get();
    let ticks = mkv::duration_to_ticks(Duration::from_secs_f64(secs), scale);
    file.seek_keyframe(track, ticks).unwrap();
    let mut frame = Frame::default();
    assert!(mkv::next_frame_of(&mut file, track, &mut frame).unwrap());
    let landed = mkv::ticks_to_duration(frame.timestamp, scale).as_secs_f64();
    let mut n = 1;
    while mkv::next_frame_of(&mut file, track, &mut frame).unwrap() {
        n += 1;
    }
    (n, landed)
}

#[test]
fn range_server_matches_local_file_and_seeks_with_ranges() {
    let Some(path) = build() else { return };
    let body = std::fs::read(&path).unwrap();
    let server = Server::start(body, true);
    let url = server.url("v.webm");
    let local = path.to_str().unwrap();
    for secs in [0.0, 7.2, 15.0] {
        let (http_frames, http_land) = count_frames_after_seek(&url, secs);
        let (file_frames, file_land) = count_frames_after_seek(local, secs);
        assert_eq!(http_frames, file_frames, "seek {secs}");
        assert_eq!(http_land, file_land, "seek {secs}");
    }
    assert!(server.ranges.load(Ordering::Relaxed) > 3);
}

#[test]
fn seek_over_http_reads_far_less_than_the_whole_file() {
    let Some(path) = build() else { return };
    let body = std::fs::read(&path).unwrap();
    let total = body.len();
    let server = Server::start(body, true);
    let mut file = mkv::open(&server.url("v.webm")).unwrap();
    let track = video_track(&file);
    let scale = file.info().timestamp_scale().get();
    file.seek_keyframe(
        track,
        mkv::duration_to_ticks(Duration::from_secs(15), scale),
    )
    .unwrap();
    let mut frame = Frame::default();
    assert!(mkv::next_frame_of(&mut file, track, &mut frame).unwrap());
    assert!(
        server.ranges.load(Ordering::Relaxed) * 256 * 1024 < total * 2 + 4 * 256 * 1024,
        "too many range requests for one seek"
    );
}

#[test]
fn server_without_range_support_still_plays() {
    let Some(path) = build() else { return };
    let body = std::fs::read(&path).unwrap();
    let server = Server::start(body, false);
    let (http_frames, _) = count_frames_after_seek(&server.url("v.webm"), 7.2);
    let (file_frames, _) = count_frames_after_seek(path.to_str().unwrap(), 7.2);
    assert_eq!(http_frames, file_frames);
    assert_eq!(server.ranges.load(Ordering::Relaxed), 0);
}
