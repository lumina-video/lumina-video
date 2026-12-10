#![cfg(all(target_os = "windows", feature = "windows-native-video"))]

mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use lumina_video_core::media_info::{MediaInfo, MediaInfoHandle};
use lumina_video_core::player::CorePlayer;
use lumina_video_core::video::{VideoDecoderBackend, VideoState};
use lumina_video_core::windows_video::WindowsVideoDecoder;

fn wait_for<T>(what: &str, mut f: impl FnMut() -> Option<T>) -> T {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Some(v) = f() {
            return v;
        }
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(25));
    }
}

fn open_player(url: String) -> CorePlayer {
    let mut player = CorePlayer::new(url);
    player.init_decoder();
    wait_for("init", || player.check_init_complete().then_some(()));
    assert!(
        !matches!(player.state(), VideoState::Error(_)),
        "{:?}",
        player.state()
    );
    player
}

fn file_url(path: &std::path::Path) -> String {
    path.to_string_lossy().into_owned()
}

fn tone_hz(decoder: &mut WindowsVideoDecoder, frames: usize) -> f64 {
    let mut crossings = 0u64;
    let mut seconds = 0.0f64;
    let mut collected = 0;
    let mut guard = 0;
    while collected < frames && guard < 400 {
        guard += 1;
        let Some(frame) = decoder.read_audio_sample().unwrap() else {
            continue;
        };
        collected += 1;
        if collected <= 3 {
            continue;
        }
        let channels = frame.channels as usize;
        let mono: Vec<i16> = frame.data.iter().step_by(channels).copied().collect();
        crossings += mono.windows(2).filter(|w| (w[0] < 0) != (w[1] < 0)).count() as u64;
        seconds += mono.len() as f64 / frame.sample_rate as f64;
    }
    assert!(seconds > 0.0, "no audio decoded");
    crossings as f64 / 2.0 / seconds
}

fn rich(ext: &str) -> Option<(std::path::PathBuf, std::path::PathBuf)> {
    if !common::ffmpeg_available() {
        eprintln!("ffmpeg missing, skipping");
        return None;
    }
    let dir = common::scratch_dir("win-media");
    let file = if ext == "mp4" {
        common::rich_mp4(&dir)
    } else {
        common::rich_mkv(&dir)
    };
    Some((dir, file))
}

fn assert_two_audio_tracks(info: &MediaInfo) {
    assert_eq!(info.audio_tracks.len(), 2, "{info:?}");
    assert_eq!(info.audio_tracks[0].language.as_deref(), Some("en"));
    assert_eq!(info.audio_tracks[1].language.as_deref(), Some("fr"));
    assert_eq!(info.audio_tracks[0].channels, Some(1));
    assert_eq!(info.audio_tracks[0].sample_rate, Some(48000));
    assert_eq!(info.audio_tracks[0].codec.as_deref(), Some("aac"));
    assert_eq!(info.audio_tracks[0].index, 0);
    assert_eq!(info.audio_tracks[1].index, 1);
    assert_eq!(info.selected_audio, Some(0));
    assert_eq!(info.selected_subtitle, None);
    assert_eq!(info.selected_variant, None);
    assert!((info.speed - 1.0).abs() < f32::EPSILON);
}

#[test]
fn mp4_lists_audio_tracks_and_reports_what_media_foundation_hides() {
    let Some((dir, file)) = rich("mp4") else {
        return;
    };
    let player = open_player(file_url(&file));
    let info = player.media_info();
    assert_two_audio_tracks(&info);
    assert!(info.subtitle_tracks.is_empty(), "{info:?}");
    assert!(info.chapters.is_empty(), "{info:?}");
    assert!(info.variants.is_empty());
    drop(player);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn mkv_lists_audio_tracks_and_reports_what_media_foundation_hides() {
    let Some((dir, file)) = rich("mkv") else {
        return;
    };
    let player = open_player(file_url(&file));
    let info = player.media_info();
    assert_two_audio_tracks(&info);
    assert!(info.subtitle_tracks.is_empty(), "{info:?}");
    assert!(info.chapters.is_empty(), "{info:?}");
    drop(player);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn selecting_audio_track_switches_the_decoded_tone() {
    let Some((dir, file)) = rich("mp4") else {
        return;
    };
    let mut decoder = WindowsVideoDecoder::open(&file_url(&file)).unwrap();
    let info = decoder.media_info().unwrap();

    let first = tone_hz(&mut decoder, 12);
    assert!((first - 440.0).abs() < 25.0, "first track tone {first}");

    decoder.select_audio_track(1).unwrap();
    assert_eq!(info.snapshot().selected_audio, Some(1));
    let second = tone_hz(&mut decoder, 12);
    assert!((second - 880.0).abs() < 40.0, "second track tone {second}");

    decoder.select_audio_track(0).unwrap();
    assert_eq!(info.snapshot().selected_audio, Some(0));
    let back = tone_hz(&mut decoder, 12);
    assert!((back - 440.0).abs() < 25.0, "first track again {back}");

    assert!(decoder.select_audio_track(7).is_err());
    assert_eq!(info.snapshot().selected_audio, Some(0));
    drop(decoder);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn audio_selection_keeps_the_playback_position() {
    let Some((dir, file)) = rich("mp4") else {
        return;
    };
    let mut decoder = WindowsVideoDecoder::open(&file_url(&file)).unwrap();
    decoder.seek(Duration::from_secs(4)).unwrap();
    while decoder.decode_next().unwrap().is_none() {}
    decoder.select_audio_track(1).unwrap();
    let frame = loop {
        if let Some(f) = decoder.read_audio_sample().unwrap() {
            break f;
        }
    };
    assert!(
        frame.pts >= Duration::from_millis(3500),
        "restarted at {:?}",
        frame.pts
    );
    drop(decoder);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn subtitle_selection_is_refused_and_off_is_accepted() {
    let Some((dir, file)) = rich("mp4") else {
        return;
    };
    let mut decoder = WindowsVideoDecoder::open(&file_url(&file)).unwrap();
    let info: MediaInfoHandle = decoder.media_info().unwrap();
    assert!(decoder.select_subtitle_track(Some(0)).is_err());
    assert_eq!(info.snapshot().selected_subtitle, None);
    assert!(decoder.select_subtitle_track(None).is_ok());
    assert_eq!(info.snapshot().selected_subtitle, None);
    drop(decoder);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn speed_is_confirmed_validated_and_survives_a_seek() {
    let Some((dir, file)) = rich("mp4") else {
        return;
    };
    let mut decoder = WindowsVideoDecoder::open(&file_url(&file)).unwrap();
    let info = decoder.media_info().unwrap();

    decoder.set_speed(2.0).unwrap();
    assert_eq!(info.snapshot().speed, 2.0);

    for bad in [f32::NAN, f32::INFINITY, 0.0, -1.0, 0.1, 9.0] {
        assert!(decoder.set_speed(bad).is_err(), "{bad} accepted");
        assert_eq!(info.snapshot().speed, 2.0, "speed changed by {bad}");
    }

    decoder.seek(Duration::from_secs(3)).unwrap();
    assert_eq!(info.snapshot().speed, 2.0);
    assert_eq!(rate_of(&decoder), Some(2.0));
    drop(decoder);
    std::fs::remove_dir_all(dir).ok();
}

fn rate_of(decoder: &WindowsVideoDecoder) -> Option<f32> {
    decoder.current_rate()
}

#[test]
fn player_speed_reaches_the_decoder_and_a_seek_keeps_it() {
    let Some((dir, file)) = rich("mp4") else {
        return;
    };
    let mut player = open_player(file_url(&file));
    player.play_with_muted(true);
    wait_for("first frame", || player.poll_frame());
    player.set_speed(2.0);
    wait_for("speed in info", || {
        player.poll_frame();
        ((player.media_info().speed - 2.0).abs() < f32::EPSILON
            && (player.scheduler().rate() - 2.0).abs() < f32::EPSILON)
            .then_some(())
    });
    assert!((player.scheduler().rate() - 2.0).abs() < f32::EPSILON);

    player.seek(Duration::from_secs(2));
    wait_for("frame after seek", || {
        player
            .poll_frame()
            .filter(|f| f.pts >= Duration::from_secs(1))
    });
    assert!((player.media_info().speed - 2.0).abs() < f32::EPSILON);
    assert!((player.scheduler().rate() - 2.0).abs() < f32::EPSILON);
    drop(player);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn hls_variants_are_listed_selected_and_reset_at_the_same_position() {
    if !common::ffmpeg_available() {
        eprintln!("ffmpeg missing, skipping");
        return;
    }
    let dir = common::scratch_dir("win-hls");
    if !common::build_hls(&dir) {
        common::fixture_failed("ffmpeg cannot build hls");
        return;
    }
    let stop = Arc::new(AtomicBool::new(false));
    let port = common::serve(dir.clone(), Arc::clone(&stop));
    let master = format!("http://127.0.0.1:{port}/master.m3u8");

    let mut decoder = WindowsVideoDecoder::open(&master).unwrap();
    let handle = decoder.media_info().unwrap();
    let info = handle.snapshot();
    assert_eq!(info.variants.len(), 2, "{info:?}");
    assert_eq!(info.variants[0].height, Some(360));
    assert_eq!(info.variants[1].height, Some(180));
    assert!(info.variants[0].uri.is_some());
    assert_eq!(info.selected_variant, None);
    assert!((360..=368).contains(&decoder.metadata().height));

    decoder.seek(Duration::from_secs(2)).unwrap();
    wait_for("frame at 2s", || {
        decoder
            .decode_next()
            .unwrap()
            .filter(|f| f.pts >= Duration::from_millis(1500))
    });

    decoder.select_variant(Some(1)).unwrap();
    assert_eq!(handle.snapshot().selected_variant, Some(1));
    let frame = wait_for("frame on small variant", || decoder.decode_next().unwrap());
    assert!(frame.pts >= Duration::from_millis(1500), "{:?}", frame.pts);
    assert!(decoder.metadata().height < 360);

    decoder.select_variant(None).unwrap();
    assert_eq!(handle.snapshot().selected_variant, None);
    wait_for("frame on master", || decoder.decode_next().unwrap());
    assert!((360..=368).contains(&decoder.metadata().height));
    assert!(decoder.select_variant(Some(9)).is_err());
    assert_eq!(handle.snapshot().selected_variant, None);

    stop.store(true, Ordering::Relaxed);
    drop(decoder);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn a_plain_file_has_no_variants_and_refuses_selection() {
    let Some((dir, file)) = rich("mp4") else {
        return;
    };
    let mut decoder = WindowsVideoDecoder::open(&file_url(&file)).unwrap();
    assert!(decoder.select_variant(Some(0)).is_err());
    assert!(decoder.media_info().unwrap().snapshot().variants.is_empty());
    drop(decoder);
    std::fs::remove_dir_all(dir).ok();
}
