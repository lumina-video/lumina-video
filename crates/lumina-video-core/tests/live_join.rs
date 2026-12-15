#![cfg(all(feature = "ffmpeg", feature = "device-audio", target_os = "linux"))]

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use lumina_video_core::player::CorePlayer;
use lumina_video_core::video::VideoState;

mod common;

const SECONDS: u32 = 10;
const JOIN_STEP_SECONDS: u32 = 3;
const POLL_INTERVAL: Duration = Duration::from_millis(5);

fn broadcast_ts(dir: &Path) -> Option<PathBuf> {
    broadcast_ts_with(dir, "aac")
}

fn broadcast_ts_with(dir: &Path, audio_codec: &str) -> Option<PathBuf> {
    let out = dir.join(format!("broadcast-{audio_codec}.ts"));
    Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "lavfi", "-i", &format!("testsrc=s=320x180:r=25:d={SECONDS}")])
        .args(["-f", "lavfi", "-i", &format!("sine=frequency=440:sample_rate=48000:duration={SECONDS}")])
        .args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "25", "-b:v", "300k"])
        .args(["-minrate", "300k", "-maxrate", "300k", "-bufsize", "300k"])
        .args(["-c:a", audio_codec, "-b:a", "96k"])
        .args(["-muxrate", "600k", "-output_ts_offset", "36000", "-f", "mpegts"])
        .arg(&out)
        .status()
        .ok()
        .filter(|s| s.success())
        .map(|_| out)
}

fn serve_joining_later(body: Vec<u8>, stop: Arc<AtomicBool>) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let port = listener.local_addr().unwrap().port();
    let body = Arc::new(body);
    let joins = Arc::new(AtomicUsize::new(0));
    std::thread::spawn(move || {
        while !stop.load(Ordering::Relaxed) {
            let Ok((mut stream, _)) = listener.accept() else {
                std::thread::sleep(Duration::from_millis(5));
                continue;
            };
            let (body, joins) = (body.clone(), joins.clone());
            std::thread::spawn(move || {
                stream.set_nonblocking(false).ok();
                let mut buf = [0u8; 2048];
                let _ = stream.read(&mut buf);
                let join = joins.fetch_add(1, Ordering::Relaxed);
                let per_second = body.len() / SECONDS as usize;
                let start = (join * JOIN_STEP_SECONDS as usize * per_second / 188 * 188).min(body.len());
                let _ = stream.write_all(b"HTTP/1.0 200 OK\r\nContent-Type: video/mp2t\r\n\r\n");
                let _ = stream.write_all(&body[start..]);
            });
        }
    });
    port
}

#[test]
fn audio_joined_later_on_a_live_stream_shares_the_video_timeline() {
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("live-join");
    let Some(ts) = broadcast_ts(&dir) else {
        common::fixture_failed("the broadcast fixture could not be made");
        return;
    };
    let stop = Arc::new(AtomicBool::new(false));
    let port = serve_joining_later(std::fs::read(&ts).unwrap(), stop.clone());
    lumina_video_core::audio_output::set_null_output(true);
    std::env::set_var("LUMINA_VIDEO_BACKEND", "ffmpeg");
    let mut player = CorePlayer::new(format!("http://127.0.0.1:{port}/?src=1&freq=10847"));
    player.init_decoder();
    let deadline = Instant::now() + Duration::from_secs(30);
    while !player.check_init_complete() {
        assert!(Instant::now() < deadline, "init timed out");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(!matches!(player.state(), VideoState::Error(_)));
    player.play();
    let until = Instant::now() + Duration::from_secs(20);
    let mut first_video = None;
    let mut clock: Vec<(Duration, Duration)> = Vec::new();
    let began = Instant::now();
    while Instant::now() < until {
        if let Some(f) = player.poll_frame() {
            first_video.get_or_insert(f.pts);
        }
        if player.audio_handle().audio_base_pts().is_some() {
            clock.push((began.elapsed(), player.audio_handle().position()));
        }
        if first_video.is_some() && clock.len() > 60 {
            break;
        }
        std::thread::sleep(POLL_INTERVAL);
    }
    stop.store(true, Ordering::Relaxed);
    std::fs::remove_dir_all(dir).ok();
    let first_video = first_video.expect("a video frame");
    let audio_base = player.audio_handle().audio_base_pts().expect("audio started");
    let lead = player.audio_handle().audio_lead();
    let first_real_sample = audio_base + lead;
    let joined_later_by = first_real_sample.saturating_sub(first_video);
    let step = Duration::from_secs(u64::from(JOIN_STEP_SECONDS));
    assert!(
        joined_later_by > step / 2 && joined_later_by < step * 2,
        "the audio connection joined the broadcast about {step:?} after the video one, so its first real sample must sit that far along the video timeline: first video {first_video:?}, audio base {audio_base:?} plus padded lead {lead:?}"
    );
    let sample_period = Duration::from_secs_f64(1.0 / 48_000.0);
    assert!(
        lead.abs_diff(first_real_sample.saturating_sub(audio_base)) <= sample_period,
        "the padded lead {lead:?} and the base {audio_base:?} must give the first real sample {first_real_sample:?} to within one sample period {sample_period:?}"
    );
    assert!(
        clock.windows(2).all(|w| w[1].1 >= w[0].1),
        "the audio clock stepped backwards: {clock:?}"
    );
    let callback = lumina_video_core::packet_audio::NULL_OUTPUT_PERIOD;
    let read_interval = POLL_INTERVAL;
    let worst_step = clock
        .windows(2)
        .map(|w| w[1].1.saturating_sub(w[0].1).saturating_sub(w[1].0.saturating_sub(w[0].0)))
        .max()
        .unwrap_or_default();
    assert!(
        worst_step <= callback + read_interval + lead,
        "the audio clock jumped by {worst_step:?} beyond the wall time between two reads, more than the null output's callback period {callback:?} plus this test's read interval {read_interval:?} plus the padded lead {lead:?}"
    );
}

#[test]
fn a_passthrough_reader_joined_later_adopts_the_video_origin() {
    use lumina_video_core::audio_passthrough::BitstreamReader;
    use lumina_video_core::media_backend::default_providers;
    use lumina_video_core::media_decoder::MediaVideoDecoder;
    use lumina_video_core::video::VideoDecoderBackend;
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("live-join-bitstream");
    let Some(ts) = broadcast_ts_with(&dir, "ac3") else {
        common::fixture_failed("the AC-3 broadcast fixture could not be made");
        return;
    };
    let stop = Arc::new(AtomicBool::new(false));
    let port = serve_joining_later(std::fs::read(&ts).unwrap(), stop.clone());
    let url = format!("http://127.0.0.1:{port}/?src=1&freq=10847");
    let providers = Arc::new(default_providers().expect("providers"));
    let video = MediaVideoDecoder::open_with(&url, providers.clone(), true).expect("video open");
    let origin = video.timeline_origin().expect("the video decoder names its origin");
    let mut reader = BitstreamReader::open(&url, &providers, true).expect("bitstream open");
    reader.adopt_origin(origin);
    let first = reader.read().expect("read").and_then(|f| f.pts).expect("a timed frame");
    stop.store(true, Ordering::Relaxed);
    std::fs::remove_dir_all(dir).ok();
    let step = Duration::from_secs(u64::from(JOIN_STEP_SECONDS));
    assert!(
        first > step / 2 && first < step * 2,
        "the bitstream connection joined about {step:?} after the video one, its first frame sits at {first:?} on the video timeline"
    );
}
