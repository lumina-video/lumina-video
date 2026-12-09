mod common;

use std::process::Command;

fn run_self(env: &[(&str, &str)], path: Option<&str>) -> bool {
    let exe = std::env::current_exe().expect("test exe");
    let mut cmd = Command::new(exe);
    cmd.args([
        "--exact",
        "probe_for_the_fixture_encoder",
        "--nocapture",
        "--ignored",
    ]);
    cmd.env_remove("LUMINA_REQUIRE_FIXTURES");
    for (k, v) in env {
        cmd.env(k, v);
    }
    if let Some(path) = path {
        cmd.env("PATH", path);
    }
    cmd.status().map(|s| s.success()).unwrap_or(false)
}

#[test]
#[ignore]
fn probe_for_the_fixture_encoder() {
    let _ = common::ffmpeg_available();
}

#[test]
fn a_missing_fixture_encoder_skips_by_default() {
    let empty = std::env::temp_dir();
    assert!(run_self(&[], empty.to_str()));
}

#[test]
fn a_missing_fixture_encoder_fails_when_fixtures_are_required() {
    let empty = std::env::temp_dir();
    assert!(!run_self(
        &[("LUMINA_REQUIRE_FIXTURES", "1")],
        empty.to_str()
    ));
}
