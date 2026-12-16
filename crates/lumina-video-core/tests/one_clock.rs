use std::path::{Path, PathBuf};

const CLOCK_USERS: [&str; 2] = ["src/frame_scheduler.rs", "src/packet_player.rs"];

const RETIRED_TIME_DECISIONS: [&str; 12] = [
    "video_pts_bias",
    "offset_rebase",
    "reject window",
    "MAX_VIDEO_PTS_BIAS",
    "AUDIO_CLOCK_START_GRACE",
    "falling back to wall-clock",
    "clock_drift_correction",
    "deferred_epoch_pts",
    "frame_pacing_interval",
    "fn pacing_wait",
    "struct AudioSync",
    "set_audio_handle_metrics_only",
];

fn production_sources() -> Vec<(PathBuf, String)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut stack = vec![root.join("src")];
    let mut out = Vec::new();
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                let text = std::fs::read_to_string(&path).unwrap();
                let production = text.split("#[cfg(test)]").next().unwrap_or("").to_string();
                out.push((path.strip_prefix(root).unwrap().to_path_buf(), production));
            }
        }
    }
    out
}

fn is_player_path(text: &str) -> bool {
    text.contains("impl<S: PacketSink> PacketPlayer")
        || text.contains("pub fn get_next_frame")
        || text.contains("fn set_clock(&mut self")
}

#[test]
fn every_player_path_reads_the_one_media_clock() {
    let sources = production_sources();
    let mut players: Vec<String> = sources
        .iter()
        .filter(|(path, text)| {
            let name = path.to_string_lossy();
            is_player_path(text) && !name.ends_with("media_clock.rs")
        })
        .map(|(path, _)| path.to_string_lossy().into_owned())
        .collect();
    players.sort();
    let mut listed: Vec<String> = CLOCK_USERS.iter().map(|s| s.to_string()).collect();
    listed.sort();
    assert_eq!(
        players, listed,
        "a file implements a player path that is not in CLOCK_USERS, or an entry no longer does"
    );
    for (path, text) in &sources {
        let name = path.to_string_lossy();
        if CLOCK_USERS.iter().any(|u| name.ends_with(u)) {
            assert!(
                text.contains("MediaClock"),
                "{name} is a player path and decides time without the MediaClock"
            );
        }
    }
}

#[test]
fn no_retired_time_decision_comes_back() {
    for (path, text) in production_sources() {
        for token in RETIRED_TIME_DECISIONS {
            assert!(
                !text.contains(token),
                "{} brings back a retired time decision: {token}",
                path.display()
            );
        }
    }
}

#[test]
fn only_the_media_clock_and_its_users_read_the_wall_for_media_time() {
    for (path, text) in production_sources() {
        let name = path.to_string_lossy().into_owned();
        let decides =
            text.contains("playback_start_time") || text.contains("playback_start_position");
        assert!(!decides, "{name} keeps its own playback start anchor");
    }
}
