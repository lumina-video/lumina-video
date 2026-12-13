#![cfg(target_os = "linux")]

mod common;

use std::time::{Duration, Instant};

use lumina_video_core::media_info::{MediaInfo, SubtitleKind};
use lumina_video_core::player::CorePlayer;
use lumina_video_core::video::VideoState;

fn open(path: &std::path::Path) -> CorePlayer {
    let mut player = CorePlayer::new(format!("file://{}", path.display()));
    player.init_decoder();
    let deadline = Instant::now() + Duration::from_secs(30);
    while !player.check_init_complete() {
        assert!(Instant::now() < deadline, "init timed out");
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(
        !matches!(player.state(), VideoState::Error(_)),
        "{:?}",
        player.state()
    );
    player
}

fn wait_for<T>(what: &str, mut f: impl FnMut() -> Option<T>) -> T {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        if let Some(v) = f() {
            return v;
        }
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(25));
    }
}

fn fixture() -> Option<(std::path::PathBuf, std::path::PathBuf)> {
    if !common::ffmpeg_available() {
        eprintln!("ffmpeg missing, skipping");
        return None;
    }
    let dir = common::scratch_dir("media-info");
    let mkv = common::rich_mkv(&dir);
    Some((dir, mkv))
}

fn info_with_tracks(player: &CorePlayer) -> MediaInfo {
    wait_for("track list", || {
        let i = player.media_info();
        (!i.audio_tracks.is_empty() && !i.subtitle_tracks.is_empty() && !i.chapters.is_empty())
            .then_some(i)
    })
}

#[test]
fn container_tracks_and_chapters_are_listed() {
    let Some((dir, mkv)) = fixture() else { return };
    let player = open(&mkv);
    let info = info_with_tracks(&player);

    assert_eq!(info.audio_tracks.len(), 2);
    assert_eq!(info.audio_tracks[0].language.as_deref(), Some("en"));
    assert_eq!(info.audio_tracks[1].language.as_deref(), Some("fr"));
    assert_eq!(info.audio_tracks[0].channels, Some(1));
    assert_eq!(info.selected_audio, Some(0));

    assert_eq!(info.subtitle_tracks.len(), 2);
    assert!(info
        .subtitle_tracks
        .iter()
        .all(|t| t.kind == SubtitleKind::Text));
    assert!(info.subtitle_tracks[1].forced);
    assert!(!info.subtitle_tracks[0].forced);
    assert_eq!(info.selected_subtitle, None);

    assert_eq!(info.chapters.len(), 2);
    assert_eq!(info.chapters[0].title.as_deref(), Some("Opening"));
    assert_eq!(info.chapters[1].start, Duration::from_secs(4));
    assert_eq!(info.chapters[1].title.as_deref(), Some("Middle"));
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn selecting_subtitle_track_yields_cues_for_that_language() {
    let Some((dir, mkv)) = fixture() else { return };
    let mut player = open(&mkv);
    info_with_tracks(&player);

    player.select_subtitle_track(Some(1));
    player.play_with_muted(true);
    let text = wait_for("french cue", || {
        player.poll_frame();
        player.embedded_subtitle_at(Duration::from_millis(1500))
    });
    assert_eq!(text, "Bonjour");
    assert_eq!(player.media_info().selected_subtitle, Some(1));

    player.select_subtitle_track(Some(0));
    wait_for("selection to settle", || {
        (player.media_info().selected_subtitle == Some(0)).then_some(())
    });
    player.select_subtitle_track(None);
    wait_for("subtitles off", || {
        (player.media_info().selected_subtitle.is_none()).then_some(())
    });
    assert_eq!(
        player.embedded_subtitle_at(Duration::from_millis(1500)),
        None
    );
    std::fs::remove_dir_all(dir).ok();
}

#[cfg(feature = "device-audio")]
#[test]
fn selecting_audio_track_updates_selection_and_keeps_playing() {
    if lumina_video_core::audio::AudioPlayer::query_device_sample_rate().is_err() {
        eprintln!("no audio output device, so the audio worker drops the selection, skipping");
        return;
    }
    let Some((dir, mkv)) = fixture() else { return };
    let mut player = open(&mkv);
    info_with_tracks(&player);
    player.play_with_muted(true);
    wait_for("first frame", || player.poll_frame());

    player.select_audio_track(1);
    wait_for("audio selection", || {
        (player.media_info().selected_audio == Some(1)).then_some(())
    });
    let before = player.position();
    wait_for("playback to advance", || {
        player.poll_frame();
        (player.position() > before + Duration::from_millis(300)).then_some(())
    });
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn seek_keeps_playback_rate() {
    let Some((dir, mkv)) = fixture() else { return };
    let mut player = open(&mkv);
    player.play_with_muted(true);
    wait_for("first frame", || player.poll_frame());
    player.set_speed(2.0);
    wait_for("speed in info", || {
        player.poll_frame();
        ((player.media_info().speed - 2.0).abs() < f32::EPSILON).then_some(())
    });
    player.seek(Duration::from_millis(500));
    let first = wait_for("frame after seek", || {
        player
            .poll_frame()
            .map(|f| f.pts)
            .filter(|p| *p >= Duration::from_millis(400))
    });
    let started = Instant::now();
    let mut last = first;
    while started.elapsed() < Duration::from_millis(1500) {
        if let Some(f) = player.poll_frame() {
            last = f.pts;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let advanced = last.saturating_sub(first).as_secs_f64();
    let wall = started.elapsed().as_secs_f64();
    assert!(
        advanced > wall * 1.6,
        "media advanced {advanced}s in {wall}s wall, expected about 2x"
    );
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn speed_change_is_reported_and_scales_clock() {
    let Some((dir, mkv)) = fixture() else { return };
    let mut player = open(&mkv);
    player.play_with_muted(true);
    wait_for("first frame", || player.poll_frame());
    player.set_speed(2.0);
    wait_for("speed accepted", || {
        player.poll_frame();
        (player.speed() == 2.0).then_some(())
    });
    wait_for("speed in info", || {
        player.poll_frame();
        ((player.media_info().speed - 2.0).abs() < f32::EPSILON).then_some(())
    });
    assert!((player.scheduler().rate() - 2.0).abs() < f32::EPSILON);
    std::fs::remove_dir_all(dir).ok();
}
