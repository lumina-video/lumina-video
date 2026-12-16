#![allow(dead_code)]

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

pub fn build_hls(dir: &Path) -> bool {
    build_hls_for(dir, 6)
}

pub fn build_hls_for(dir: &Path, seconds: u32) -> bool {
    let video_source = format!("testsrc=s=640x360:r=25:d={seconds}");
    let audio_source = format!("sine=frequency=440:sample_rate=48000:duration={seconds}");
    Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "lavfi", "-i", &video_source])
        .args(["-f", "lavfi", "-i", &audio_source])
        .args([
            "-filter_complex",
            "[0:v]split=2[a][b];[b]scale=320:180[small]",
        ])
        .args([
            "-map", "[a]", "-map", "[small]", "-map", "1:a", "-map", "1:a",
        ])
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
        .args(["-b:v:0", "1500k", "-b:v:1", "400k", "-c:a", "aac"])
        .args(["-f", "hls", "-hls_time", "2", "-hls_playlist_type", "vod"])
        .args(["-master_pl_name", "master.m3u8"])
        .args(["-var_stream_map", "v:0,a:0 v:1,a:1"])
        .arg("-hls_segment_filename")
        .arg(dir.join("s_%v_%d.ts"))
        .arg(dir.join("v_%v.m3u8"))
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

pub fn serve(root: PathBuf, stop: Arc<AtomicBool>) -> u16 {
    serve_with_rate(root, stop, Arc::new(AtomicUsize::new(0)))
}

pub fn serve_logged(
    root: PathBuf,
    stop: Arc<AtomicBool>,
) -> (u16, Arc<std::sync::Mutex<Vec<String>>>) {
    let log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let port = serve_inner(
        root,
        stop,
        Arc::new(AtomicUsize::new(0)),
        Some(Arc::clone(&log)),
    );
    (port, log)
}

pub fn serve_with_rate(
    root: PathBuf,
    stop: Arc<AtomicBool>,
    bytes_per_second: Arc<AtomicUsize>,
) -> u16 {
    serve_inner(root, stop, bytes_per_second, None)
}

pub fn serve_ranged(
    path: PathBuf,
    stop: Arc<AtomicBool>,
    starts: Arc<std::sync::Mutex<Vec<usize>>>,
    sent: Arc<AtomicUsize>,
) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let port = listener.local_addr().unwrap().port();
    let body = Arc::new(std::fs::read(&path).unwrap());
    std::thread::spawn(move || {
        while !stop.load(Ordering::Relaxed) {
            let Ok((mut stream, _)) = listener.accept() else {
                std::thread::sleep(Duration::from_millis(5));
                continue;
            };
            let body = Arc::clone(&body);
            let starts = Arc::clone(&starts);
            let sent = Arc::clone(&sent);
            std::thread::spawn(move || {
                stream.set_nonblocking(false).ok();
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]).to_lowercase();
                let start = req
                    .lines()
                    .find_map(|l| l.strip_prefix("range: bytes="))
                    .and_then(|r| r.split('-').next())
                    .and_then(|s| s.trim().parse::<usize>().ok())
                    .unwrap_or(0)
                    .min(body.len());
                if let Ok(mut s) = starts.lock() {
                    s.push(start);
                }
                let total = body.len();
                let head = if start > 0 {
                    format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Type: video/x-matroska\r\nAccept-Ranges: bytes\r\nContent-Range: bytes {start}-{}/{total}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        total - 1,
                        total - start
                    )
                } else {
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: video/x-matroska\r\nAccept-Ranges: bytes\r\nContent-Length: {total}\r\nConnection: close\r\n\r\n"
                    )
                };
                if stream.write_all(head.as_bytes()).is_err() {
                    return;
                }
                for part in body.get(start..).unwrap_or(&[]).chunks(16 * 1024) {
                    if stream.write_all(part).is_err() {
                        break;
                    }
                    sent.fetch_add(part.len(), Ordering::Relaxed);
                }
            });
        }
    });
    port
}

fn serve_inner(
    root: PathBuf,
    stop: Arc<AtomicBool>,
    bytes_per_second: Arc<AtomicUsize>,
    log: Option<Arc<std::sync::Mutex<Vec<String>>>>,
) -> u16 {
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
            let rate = Arc::clone(&bytes_per_second);
            let log = log.clone();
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
                if let Some(log) = &log {
                    if let Ok(mut entries) = log.lock() {
                        entries.push(path.clone());
                    }
                }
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
                        let limit = rate.load(Ordering::Relaxed);
                        if limit == 0 || path.ends_with(".m3u8") {
                            let _ = stream.write_all(&body);
                        } else {
                            let chunk = (limit / 20).max(1);
                            for part in body.chunks(chunk) {
                                if stream.write_all(part).is_err() {
                                    break;
                                }
                                std::thread::sleep(Duration::from_millis(50));
                            }
                        }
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

pub fn ffmpeg_available() -> bool {
    let missing = missing_fixture_encoder();
    if let Some(encoder) = &missing {
        assert!(
            !fixtures_required(),
            "LUMINA_REQUIRE_FIXTURES is set but the `ffmpeg` program on PATH has no `{encoder}` encoder (or there is no such program), so the fixture tests would be skipped. Put a full FFmpeg build with libx264 and aac first on PATH for the tests; it is used only to make fixtures and is never linked or shipped."
        );
    }
    missing.is_none()
}

pub fn fixtures_required() -> bool {
    std::env::var("LUMINA_REQUIRE_FIXTURES").is_ok_and(|v| v == "1")
}

pub fn fixture_failed(what: &str) {
    assert!(
        !fixtures_required(),
        "LUMINA_REQUIRE_FIXTURES is set and {what}, so the test would pass without running"
    );
    eprintln!("{what}, skipping");
}

fn missing_fixture_encoder() -> Option<&'static str> {
    let Ok(output) = Command::new("ffmpeg")
        .args(["-hide_banner", "-encoders"])
        .output()
    else {
        return Some("libx264");
    };
    if !output.status.success() {
        return Some("libx264");
    }
    let listing = String::from_utf8_lossy(&output.stdout);
    ["libx264", "aac"].into_iter().find(|encoder| {
        !listing
            .lines()
            .any(|line| line.split_whitespace().nth(1) == Some(*encoder))
    })
}

pub struct TestBits {
    pub bytes: Vec<u8>,
    used: u32,
}

impl TestBits {
    pub fn new() -> Self {
        Self {
            bytes: Vec::new(),
            used: 0,
        }
    }

    pub fn put(&mut self, value: u32, n: u32) {
        for i in (0..n).rev() {
            if self.used == 0 {
                self.bytes.push(0);
            }
            let bit = ((value >> i) & 1) as u8;
            if let Some(last) = self.bytes.last_mut() {
                *last |= bit << (7 - self.used);
            }
            self.used = (self.used + 1) % 8;
        }
    }
}

pub fn hdr10_plus_sei_nal() -> Vec<u8> {
    let mut w = TestBits::new();
    w.put(4, 8);
    w.put(1, 8);
    w.put(1, 2);
    w.put(1000, 27);
    w.put(0, 1);
    w.put(5000, 17);
    w.put(4000, 17);
    w.put(3000, 17);
    w.put(1234, 17);
    w.put(2, 4);
    w.put(50, 7);
    w.put(900, 17);
    w.put(99, 7);
    w.put(8000, 17);
    w.put(100, 10);
    w.put(0, 1);
    w.put(1, 1);
    w.put(2048, 12);
    w.put(1024, 12);
    w.put(2, 4);
    w.put(512, 10);
    w.put(1023, 10);
    let mut payload = vec![0xB5, 0x00, 0x3C, 0x00, 0x01];
    payload.extend_from_slice(&w.bytes);
    let mut body = vec![4u8, payload.len() as u8];
    body.extend(payload);
    body.push(0x80);
    let mut nal = vec![39u8 << 1, 1];
    let mut zeros = 0;
    for b in body {
        if zeros >= 2 && b <= 3 {
            nal.push(3);
            zeros = 0;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
        nal.push(b);
    }
    nal
}

fn annex_b_nals(data: &[u8]) -> Vec<&[u8]> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            starts.push(i + 3);
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut out = Vec::new();
    for (k, s) in starts.iter().enumerate() {
        let mut end = starts.get(k + 1).map(|n| n - 3).unwrap_or(data.len());
        while end > *s && data[end - 1] == 0 {
            end -= 1;
        }
        out.push(&data[*s..end]);
    }
    out
}

pub fn hdr10_plus_mkv(dir: &Path) -> Option<PathBuf> {
    hdr10_plus_mkv_tagging(dir, usize::MAX)
}

pub fn hdr10_plus_mkv_tagging(dir: &Path, tagged_frames: usize) -> Option<PathBuf> {
    let raw = dir.join("plain.hevc");
    let ok = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i"])
        .arg("testsrc=s=128x64:r=10:d=1")
        .args(["-c:v", "libx265", "-pix_fmt", "yuv420p10le", "-x265-params"])
        .arg("log-level=none:repeat-headers=1:bframes=0:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc")
        .args(["-f", "hevc"])
        .arg(&raw)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !ok {
        return None;
    }
    let data = std::fs::read(&raw).ok()?;
    let sei = hdr10_plus_sei_nal();
    let mut out = Vec::new();
    let mut frames = 0;
    for nal in annex_b_nals(&data) {
        let nal_type = (nal[0] >> 1) & 0x3F;
        if nal_type < 32 {
            if frames < tagged_frames {
                out.extend_from_slice(&[0, 0, 0, 1]);
                out.extend_from_slice(&sei);
            }
            frames += 1;
        }
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(nal);
    }
    let tagged = dir.join("hdr10plus.hevc");
    std::fs::write(&tagged, out).ok()?;
    let mkv = dir.join("hdr10plus.mkv");
    let ok = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            "10",
            "-i",
        ])
        .arg(&tagged)
        .args(["-c", "copy"])
        .arg(&mkv)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    ok.then_some(mkv)
}

pub fn bump_sizes_and_insert(data: &mut Vec<u8>, path: &[&[u8; 4]], extra: &[u8]) -> bool {
    let mut start = 0usize;
    let mut end = data.len();
    let mut chain: Vec<usize> = Vec::new();
    let mut insert_at = 0usize;
    for (depth, kind) in path.iter().enumerate() {
        let mut at = start;
        let mut found = None;
        while at + 8 <= end {
            let size =
                u32::from_be_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]) as usize;
            if size < 8 || at + size > end {
                return false;
            }
            if &data[at + 4..at + 8] == *kind {
                found = Some((at, size));
                break;
            }
            at += size;
        }
        let Some((box_at, size)) = found else {
            return false;
        };
        chain.push(box_at);
        let body = box_at + 8;
        let skip = match &kind[..] {
            b"stsd" => 8,
            b"hvc1" | b"hev1" => 78,
            _ => 0,
        };
        start = body + skip;
        end = box_at + size;
        if depth + 1 == path.len() {
            insert_at = end;
        }
    }
    data.splice(insert_at..insert_at, extra.iter().copied());
    for at in chain {
        let size = u32::from_be_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]);
        data[at..at + 4].copy_from_slice(&(size + extra.len() as u32).to_be_bytes());
    }
    true
}

pub fn dolby_vision_mp4(dir: &Path, profile: u8, compat: u8, el: bool) -> Option<PathBuf> {
    let transfer = if compat == 4 {
        "arib-std-b67"
    } else {
        "smpte2084"
    };
    let plain = dir.join(format!("plain{profile}_{compat}.mp4"));
    let ok = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
        ])
        .arg("testsrc=s=128x64:r=10:d=1")
        .args([
            "-c:v",
            "libx265",
            "-pix_fmt",
            "yuv420p10le",
            "-tag:v",
            "hvc1",
        ])
        .args([
            "-x265-params",
            &format!("log-level=none:colorprim=bt2020:transfer={transfer}:colormatrix=bt2020nc"),
        ])
        .arg(&plain)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !ok {
        return None;
    }
    let mut data = std::fs::read(&plain).ok()?;
    let word: u16 = ((profile as u16) << 9) | (6 << 3) | 0b100 | if el { 0b010 } else { 0 } | 0b001;
    let mut record = vec![1u8, 0];
    record.extend_from_slice(&word.to_be_bytes());
    record.push(compat << 4);
    record.extend_from_slice(&[0u8; 19]);
    let mut dvcc = ((record.len() + 8) as u32).to_be_bytes().to_vec();
    dvcc.extend_from_slice(b"dvcC");
    dvcc.extend(record);
    let path = [
        b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd", b"hvc1",
    ];
    if !bump_sizes_and_insert(&mut data, &path, &dvcc) {
        return None;
    }
    let out = dir.join(format!("dv{profile}_{compat}.mp4"));
    std::fs::write(&out, data).ok()?;
    Some(out)
}

pub fn scratch_dir(name: &str) -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("lumina-{name}-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

pub fn two_audio_formats_mp4(dir: &Path, languages: [&str; 2]) -> PathBuf {
    let out = dir.join(format!("audio-{}-{}.mp4", languages[0], languages[1]));
    let status = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "lavfi", "-i", "testsrc=s=320x240:r=25:d=2"])
        .args([
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=2",
        ])
        .args([
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=880:sample_rate=44100:duration=2",
        ])
        .args(["-map", "0:v", "-map", "2:a", "-map", "1:a"])
        .args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac"])
        .args(["-ac:a:0", "2", "-ac:a:1", "1"])
        .args(["-metadata:s:a:0", &format!("language={}", languages[0])])
        .args(["-metadata:s:a:1", &format!("language={}", languages[1])])
        .args(["-disposition:a:1", "default"])
        .arg(&out)
        .status()
        .expect("run ffmpeg");
    assert!(status.success(), "ffmpeg failed to build the audio fixture");
    out
}

pub fn rich_mkv(dir: &Path) -> PathBuf {
    rich_container(dir, "mkv", "srt")
}

pub fn rich_mp4(dir: &Path) -> PathBuf {
    rich_container(dir, "mp4", "mov_text")
}

fn rich_container(dir: &Path, ext: &str, sub_codec: &str) -> PathBuf {
    let srt_en = dir.join("en.srt");
    let srt_fr = dir.join("fr.srt");
    std::fs::write(
        &srt_en,
        "1\n00:00:00,500 --> 00:00:03,500\nHello there\n\n2\n00:00:04,000 --> 00:00:07,000\nSecond line\n",
    )
    .unwrap();
    std::fs::write(
        &srt_fr,
        "1\n00:00:00,500 --> 00:00:03,500\nBonjour\n\n2\n00:00:04,000 --> 00:00:07,000\nDeuxieme ligne\n",
    )
    .unwrap();
    let meta = dir.join("meta.txt");
    std::fs::write(
        &meta,
        ";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=4000\ntitle=Opening\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=4000\nEND=8000\ntitle=Middle\n",
    )
    .unwrap();
    let out = dir.join(format!("rich.{ext}"));
    let status = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "lavfi", "-i", "testsrc=s=320x240:r=25:d=8"])
        .args([
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=8",
        ])
        .args([
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=880:sample_rate=48000:duration=8",
        ])
        .arg("-i")
        .arg(&srt_en)
        .arg("-i")
        .arg(&srt_fr)
        .arg("-i")
        .arg(&meta)
        .args([
            "-map", "0:v", "-map", "1:a", "-map", "2:a", "-map", "3:s", "-map", "4:s",
        ])
        .args(["-map_metadata", "5", "-map_chapters", "5"])
        .args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "10"])
        .args(["-c:a", "aac", "-c:s", sub_codec])
        .args([
            "-metadata:s:a:0",
            "language=eng",
            "-metadata:s:a:0",
            "title=English Stereo",
        ])
        .args([
            "-metadata:s:a:1",
            "language=fra",
            "-metadata:s:a:1",
            "title=Francais",
        ])
        .args([
            "-metadata:s:s:0",
            "language=eng",
            "-metadata:s:s:0",
            "title=English",
        ])
        .args([
            "-metadata:s:s:1",
            "language=fra",
            "-metadata:s:s:1",
            "title=Francais Forced",
        ])
        .args(["-disposition:a:0", "default", "-disposition:s:1", "forced"])
        .arg(&out)
        .status()
        .expect("run ffmpeg");
    assert!(status.success(), "ffmpeg failed to build the test video");
    out
}
