#![cfg(all(
    feature = "ffmpeg",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use lumina_video_core::media_backend::AudioOutput;
use lumina_video_core::media_backend::{default_providers, StreamKind};
use lumina_video_core::media_decoder::{MediaAudioDecoder, MediaVideoDecoder};
use lumina_video_core::video::VideoDecoderBackend;

fn serve_fixture(dir: PathBuf) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let dir = dir.clone();
            std::thread::spawn(move || {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut request = String::new();
                if reader.read_line(&mut request).is_err() {
                    return;
                }
                let mut line = String::new();
                while reader.read_line(&mut line).map(|n| n > 2).unwrap_or(false) {
                    line.clear();
                }
                let path = request.split_whitespace().nth(1).unwrap_or("/");
                let path = path.split('?').next().unwrap().trim_start_matches('/');
                let response = match std::fs::read(dir.join(path)) {
                    Ok(body) => {
                        let mime = if path.ends_with(".m3u8") {
                            "application/vnd.apple.mpegurl"
                        } else {
                            "video/mp4"
                        };
                        let mut r = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: {mime}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        )
                        .into_bytes();
                        r.extend(body);
                        r
                    }
                    Err(_) => {
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                            .to_vec()
                    }
                };
                let _ = stream.write_all(&response);
            });
        }
    });
    port
}

fn fixture_url() -> String {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/split_av_hls");
    let port = serve_fixture(dir);
    format!("http://127.0.0.1:{port}/live.m3u8")
}

#[test]
fn split_rendition_fmp4_hls_with_large_decode_time_keeps_playing() {
    let url = fixture_url();
    let mut decoder =
        MediaVideoDecoder::open(&url, Arc::new(default_providers().unwrap())).expect("open");
    let deadline = Instant::now() + Duration::from_secs(15);
    let mut frames = 0;
    let mut first = None;
    let mut last = Duration::ZERO;
    while Instant::now() < deadline && frames < 45 {
        match decoder.decode_next() {
            Ok(Some(f)) => {
                first.get_or_insert(f.pts);
                assert!(f.pts >= last, "pts went back: {:?} after {last:?}", f.pts);
                last = f.pts;
                frames += 1;
            }
            Ok(None) => {}
            Err(e) => panic!("decode error after {frames} frames: {e}"),
        }
    }
    assert!(frames >= 45, "only {frames} frames decoded");
    let first = first.unwrap();
    let expected_gap = Duration::from_secs_f64(9483.4 - 9104.832);
    assert!(
        first.abs_diff(expected_gap) < Duration::from_millis(100),
        "first video pts {first:?}, expected the video to start {expected_gap:?} after the audio"
    );
    assert_eq!(decoder.buffering_percent(), 100);
}

#[test]
fn the_separate_audio_rendition_decodes_next_to_the_video() {
    let url = fixture_url();
    let providers = Arc::new(default_providers().unwrap());
    let demux = providers.demuxer.open(&url).expect("open");
    let info = demux.info();
    assert!(info.best(StreamKind::Video).is_some());
    assert!(
        info.best(StreamKind::Audio).is_some(),
        "the audio rendition listed in the master playlist is not exposed: {:?}",
        info.streams
            .iter()
            .map(|s| (s.kind, &s.codec))
            .collect::<Vec<_>>()
    );
    drop(demux);

    let mut audio = MediaAudioDecoder::open(
        &url,
        providers,
        AudioOutput {
            sample_rate: 48_000,
            channels: 2,
        },
        true,
    )
    .expect("audio decoder");
    let mut samples = 0usize;
    let mut first_audio = None;
    let deadline = Instant::now() + Duration::from_secs(15);
    while samples < 48_000 && Instant::now() < deadline {
        match audio.decode_next() {
            Ok(Some(s)) => {
                first_audio.get_or_insert(s.pts);
                samples += s.data.len() / 2;
            }
            Ok(None) => break,
            Err(e) => panic!("audio decode error after {samples} samples: {e}"),
        }
    }
    assert!(samples >= 48_000, "only {samples} audio frames decoded");
    assert!(
        first_audio.unwrap() < Duration::from_millis(200),
        "audio starts at {first_audio:?} on the shared timeline"
    );
}
