#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

pub fn ffmpeg_available() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

pub fn scratch_dir(name: &str) -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("lumina-{name}-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

pub fn rich_mp4(dir: &Path) -> PathBuf {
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
    let out = dir.join("rich.mp4");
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
        .args(["-c:a", "aac", "-c:s", "mov_text"])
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
    let out = dir.join("rich.mkv");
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
        .args(["-c:a", "aac", "-c:s", "srt"])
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
