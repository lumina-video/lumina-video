#![allow(dead_code)]

pub mod matroska_patch;
pub mod mkv_writer;

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

pub fn build_hls(dir: &Path) -> bool {
    Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "lavfi", "-i", "testsrc=s=640x360:r=25:d=6"])
        .args([
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=6",
        ])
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

pub fn ffmpeg_available() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

pub fn shallow_then_deep_bframe_mkv(dir: &Path) -> Option<PathBuf> {
    let segment = |name: &str, seconds: &str, params: &str| {
        let mp4 = ffmpeg_fixture(
            dir,
            &format!("{name}.mp4"),
            &[
                "-f",
                "lavfi",
                "-i",
                &format!("testsrc2=s=160x120:r=25:d={seconds}"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-x264-params",
                params,
            ],
        )?;
        ffmpeg_fixture(
            dir,
            &format!("{name}.ts"),
            &[
                "-i",
                mp4.to_str().unwrap(),
                "-c",
                "copy",
                "-bsf:v",
                "h264_mp4toannexb",
                "-f",
                "mpegts",
            ],
        )
    };
    let shallow = segment(
        "shallow",
        "2",
        "bframes=0:keyint=50:min-keyint=50:scenecut=0",
    )?;
    let deep = segment(
        "deep",
        "4",
        "bframes=6:b-pyramid=normal:keyint=50:min-keyint=50:scenecut=0",
    )?;
    let joined = format!("concat:{}|{}", shallow.display(), deep.display());
    ffmpeg_fixture(dir, "joined.mkv", &["-i", &joined, "-c", "copy"])
}

pub fn vorbis_encoder() -> &'static str {
    let output = Command::new("ffmpeg")
        .args(["-hide_banner", "-encoders"])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default();
    if output.contains("libvorbis") {
        "libvorbis"
    } else {
        "vorbis"
    }
}

pub fn ffmpeg_fixture(dir: &Path, name: &str, args: &[&str]) -> Option<PathBuf> {
    if !ffmpeg_available() {
        eprintln!("ffmpeg missing, skipping {name}");
        return None;
    }
    let out = dir.join(name);
    let output = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(args)
        .arg(&out)
        .output()
        .expect("run ffmpeg");
    assert!(
        output.status.success(),
        "ffmpeg could not build fixture {name}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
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
