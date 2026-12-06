use super::common;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use lumina_video_core::macos_video::MacOSVideoDecoder;
use lumina_video_core::media_info::{MediaInfo, SubtitleKind};
use lumina_video_core::video::VideoDecoderBackend;
use objc2_foundation::{NSDate, NSRunLoop};

fn pump(decoder: &mut MacOSVideoDecoder) {
    let _ = decoder.decode_next();
    let until = NSDate::dateWithTimeIntervalSinceNow(0.02);
    NSRunLoop::currentRunLoop().runUntilDate(&until);
}

fn wait_for<T>(
    decoder: &mut MacOSVideoDecoder,
    what: &str,
    mut f: impl FnMut(&mut MacOSVideoDecoder) -> Option<T>,
) -> T {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Some(v) = f(decoder) {
            return v;
        }
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        pump(decoder);
    }
}

fn open(url: &str) -> MacOSVideoDecoder {
    MacOSVideoDecoder::new(url).expect("decoder opens")
}

fn info_with_tracks(decoder: &mut MacOSVideoDecoder) -> MediaInfo {
    let media = decoder.media_info().expect("media info handle");
    wait_for(decoder, "track list", |_| {
        let i = media.snapshot();
        (!i.audio_tracks.is_empty() && !i.subtitle_tracks.is_empty() && !i.chapters.is_empty())
            .then_some(i)
    })
}

fn tracks_and_chapters_are_listed(mov: &Path) {
    let mut decoder = open(&format!("file://{}", mov.display()));
    let info = info_with_tracks(&mut decoder);

    assert_eq!(info.audio_tracks.len(), 2, "{info:?}");
    assert_eq!(info.audio_tracks[0].language.as_deref(), Some("en"));
    assert_eq!(info.audio_tracks[1].language.as_deref(), Some("fr"));
    assert_eq!(info.audio_tracks[0].title.as_deref(), Some("English"));
    assert_eq!(info.audio_tracks[0].channels, Some(1));
    assert_eq!(info.audio_tracks[0].sample_rate, Some(48000));
    assert_eq!(info.audio_tracks[0].codec.as_deref(), Some("aac"));
    assert!(info.audio_tracks[0].default);
    assert_eq!(info.selected_audio, Some(0));

    assert_eq!(info.subtitle_tracks.len(), 4, "{info:?}");
    assert!(info
        .subtitle_tracks
        .iter()
        .all(|t| t.kind == SubtitleKind::Text));
    assert!(!info.subtitle_tracks[0].forced);
    assert!(info.subtitle_tracks[1].forced);
    assert_eq!(info.subtitle_tracks[1].language.as_deref(), Some("en"));
    assert_eq!(info.subtitle_tracks[2].language.as_deref(), Some("fr"));
    assert!(info.subtitle_tracks[3].forced);
    assert_eq!(info.selected_subtitle, None);

    assert_eq!(info.chapters.len(), 2, "{info:?}");
    assert_eq!(info.chapters[0].title.as_deref(), Some("Opening"));
    assert_eq!(info.chapters[1].start, Duration::from_secs(4));
    assert_eq!(info.chapters[1].title.as_deref(), Some("Middle"));
    assert!(info.variants.is_empty());
    assert_eq!(info.speed, 1.0);
}

fn selection_changes_selected_tracks(mov: &Path) {
    let mut decoder = open(&format!("file://{}", mov.display()));
    info_with_tracks(&mut decoder);
    let media = decoder.media_info().expect("handle");

    decoder.select_audio_track(1).expect("audio 1");
    assert_eq!(media.snapshot().selected_audio, Some(1));
    assert!(decoder.select_audio_track(9).is_err());
    assert_eq!(media.snapshot().selected_audio, Some(1));

    decoder.select_subtitle_track(Some(0)).expect("subtitle 0");
    assert_eq!(media.snapshot().selected_subtitle, Some(0));
    assert!(decoder.select_subtitle_track(Some(9)).is_err());
    assert_eq!(media.snapshot().selected_subtitle, Some(0));
    decoder.select_subtitle_track(None).expect("subtitles off");
    assert_eq!(media.snapshot().selected_subtitle, None);
}

fn selected_subtitle_yields_cues(mov: &Path) {
    let mut decoder = open(&format!("file://{}", mov.display()));
    info_with_tracks(&mut decoder);
    let media = decoder.media_info().expect("handle");
    decoder.set_muted(true).ok();

    decoder.select_subtitle_track(Some(0)).expect("subtitle 0");
    decoder.resume().expect("play");
    let text = wait_for(&mut decoder, "english cue", |_| {
        media.cue_at(Duration::from_millis(1500))
    });
    assert_eq!(text, "Hello there");

    decoder.select_subtitle_track(None).expect("off");
    assert_eq!(media.cue_at(Duration::from_millis(1500)), None);
    decoder.pause().ok();
}

fn speed_is_validated_and_kept_across_seek(mov: &Path) {
    let mut decoder = open(&format!("file://{}", mov.display()));
    info_with_tracks(&mut decoder);
    let media = decoder.media_info().expect("handle");
    decoder.set_muted(true).ok();

    assert!(decoder.set_speed(f32::NAN).is_err());
    assert!(decoder.set_speed(f32::INFINITY).is_err());
    assert!(decoder.set_speed(0.0).is_err());
    assert!(decoder.set_speed(8.0).is_err());
    assert_eq!(media.snapshot().speed, 1.0);

    decoder.set_speed(2.0).expect("2x while paused");
    assert_eq!(media.snapshot().speed, 2.0);
    assert_eq!(decoder.playback_rate(), 0.0, "paused state must be kept");

    assert!(decoder.set_speed(-1.0).is_err());
    assert_eq!(media.snapshot().speed, 2.0);

    decoder.resume().expect("play");
    wait_for(&mut decoder, "rate 2", |d| {
        (d.playback_rate() == 2.0).then_some(())
    });

    decoder.seek(Duration::from_secs(3)).expect("seek");
    for _ in 0..40 {
        pump(&mut decoder);
    }
    assert_eq!(decoder.playback_rate(), 2.0, "seek must keep the rate");
    assert_eq!(media.snapshot().speed, 2.0);

    decoder.set_speed(0.5).expect("0.5x while playing");
    assert_eq!(decoder.playback_rate(), 0.5);
    decoder.pause().ok();
    assert_eq!(decoder.playback_rate(), 0.0);
    decoder.resume().expect("play again");
    wait_for(&mut decoder, "rate 0.5 after resume", |d| {
        (d.playback_rate() == 0.5).then_some(())
    });
    decoder.pause().ok();
}

fn build_hls(dir: &Path) -> bool {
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
        .args(["-hls_segment_type", "fmp4"])
        .args(["-master_pl_name", "master.m3u8"])
        .args(["-var_stream_map", "v:0,a:0 v:1,a:1"])
        .arg("-hls_segment_filename")
        .arg(dir.join("s_%v_%d.m4s"))
        .arg(dir.join("v_%v.m3u8"))
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn is_plain_relative(path: &str) -> bool {
    Path::new(path)
        .components()
        .all(|c| matches!(c, std::path::Component::Normal(_)))
}

fn serve(root: PathBuf, stop: Arc<AtomicBool>) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    listener.set_nonblocking(true).expect("nonblocking");
    let port = listener.local_addr().expect("addr").port();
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
                let served = is_plain_relative(&path)
                    .then(|| std::fs::read(root.join(&path)).ok())
                    .flatten();
                match served {
                    Some(body) => {
                        let ctype = if path.ends_with(".m3u8") {
                            "application/vnd.apple.mpegurl"
                        } else {
                            "video/mp4"
                        };
                        let head = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(head.as_bytes());
                        let _ = stream.write_all(&body);
                    }
                    None => {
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

fn hls_variants_are_listed_and_selectable(dir: &Path) {
    let hls = dir.join("hls");
    std::fs::create_dir_all(&hls).expect("hls dir");
    assert!(build_hls(&hls), "ffmpeg cannot build hls");
    let stop = Arc::new(AtomicBool::new(false));
    let port = serve(hls, Arc::clone(&stop));

    let mut decoder = open(&format!("http://127.0.0.1:{port}/master.m3u8"));
    let media = decoder.media_info().expect("handle");
    let info = wait_for(&mut decoder, "variants", |_| {
        let i = media.snapshot();
        (!i.variants.is_empty()).then_some(i)
    });
    assert_eq!(info.variants.len(), 2, "{info:?}");
    assert_eq!(info.variants[0].height, Some(360));
    assert_eq!(info.variants[1].height, Some(180));
    assert!(info.variants[0].bitrate > info.variants[1].bitrate);
    assert_eq!(info.selected_variant, None);

    decoder.select_variant(Some(1)).expect("variant 1");
    assert_eq!(media.snapshot().selected_variant, Some(1));
    assert!(decoder.select_variant(Some(7)).is_err());
    assert_eq!(media.snapshot().selected_variant, Some(1));
    decoder.select_variant(None).expect("automatic");
    assert_eq!(media.snapshot().selected_variant, None);
    stop.store(true, Ordering::Relaxed);
}

fn fixture_server_refuses_paths_outside_root() {
    assert!(is_plain_relative("master.m3u8"));
    assert!(is_plain_relative("s_0_1.m4s"));
    assert!(!is_plain_relative("../secret"));
    assert!(!is_plain_relative("a/../../secret"));
    assert!(!is_plain_relative("/etc/passwd"));
}

fn audio_options_report_their_own_technical_fields(dir: &Path) {
    let mp4 = common::two_audio_formats_mp4(dir, ["fra", "eng"]);
    let mut decoder = open(&format!("file://{}", mp4.display()));
    let media = decoder.media_info().expect("handle");
    let info = wait_for(&mut decoder, "audio list", |_| {
        let i = media.snapshot();
        (i.audio_tracks.len() == 2).then_some(i)
    });
    let by_language = |tag: &str| {
        info.audio_tracks
            .iter()
            .find(|t| t.language.as_deref() == Some(tag))
            .unwrap_or_else(|| panic!("no {tag} track in {info:?}"))
    };
    let fr = by_language("fr");
    let en = by_language("en");
    assert_eq!(
        (fr.channels, fr.sample_rate),
        (Some(2), Some(44100)),
        "{info:?}"
    );
    assert_eq!(
        (en.channels, en.sample_rate),
        (Some(1), Some(48000)),
        "{info:?}"
    );

    let twin = common::two_audio_formats_mp4(dir, ["eng", "eng"]);
    let mut decoder = open(&format!("file://{}", twin.display()));
    let media = decoder.media_info().expect("handle");
    let info = wait_for(&mut decoder, "twin audio list", |_| {
        let i = media.snapshot();
        (i.audio_tracks.len() == 2).then_some(i)
    });
    for track in &info.audio_tracks {
        assert_eq!(
            (track.channels, track.sample_rate, track.bitrate),
            (None, None, None),
            "{info:?}"
        );
    }
}

fn plain_file_has_no_variants(mov: &Path) {
    let mut decoder = open(&format!("file://{}", mov.display()));
    info_with_tracks(&mut decoder);
    assert!(decoder.select_variant(Some(0)).is_err());
    assert_eq!(
        decoder
            .media_info()
            .expect("handle")
            .snapshot()
            .selected_variant,
        None
    );
}

type Case = (&'static str, Box<dyn Fn()>);

pub fn main() {
    if !common::ffmpeg_available() {
        eprintln!("ffmpeg missing, skipping");
        return;
    }
    let dir = common::scratch_dir("apple-media");
    let mov = common::rich_mp4(&dir);
    let filter = std::env::args().skip(1).find(|a| !a.starts_with('-'));

    let cases: Vec<Case> = vec![
        ("tracks_and_chapters_are_listed", {
            let m = mov.clone();
            Box::new(move || tracks_and_chapters_are_listed(&m))
        }),
        ("selection_changes_selected_tracks", {
            let m = mov.clone();
            Box::new(move || selection_changes_selected_tracks(&m))
        }),
        ("selected_subtitle_yields_cues", {
            let m = mov.clone();
            Box::new(move || selected_subtitle_yields_cues(&m))
        }),
        ("speed_is_validated_and_kept_across_seek", {
            let m = mov.clone();
            Box::new(move || speed_is_validated_and_kept_across_seek(&m))
        }),
        ("fixture_server_refuses_paths_outside_root", {
            Box::new(fixture_server_refuses_paths_outside_root)
        }),
        ("audio_options_report_their_own_technical_fields", {
            let d = dir.clone();
            Box::new(move || audio_options_report_their_own_technical_fields(&d))
        }),
        ("plain_file_has_no_variants", {
            let m = mov.clone();
            Box::new(move || plain_file_has_no_variants(&m))
        }),
        ("hls_variants_are_listed_and_selectable", {
            let d = dir.clone();
            Box::new(move || hls_variants_are_listed_and_selectable(&d))
        }),
    ];

    let mut failed = 0;
    for (name, case) in cases {
        if filter.as_deref().is_some_and(|f| !name.contains(f)) {
            continue;
        }
        let ok = catch_unwind(AssertUnwindSafe(case)).is_ok();
        println!("test {name} ... {}", if ok { "ok" } else { "FAILED" });
        if !ok {
            failed += 1;
        }
    }
    std::fs::remove_dir_all(&dir).ok();
    println!("result: {}", if failed == 0 { "ok" } else { "FAILED" });
    std::process::exit(if failed == 0 { 0 } else { 1 });
}
