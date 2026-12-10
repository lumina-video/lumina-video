mod common;

use std::process::Command;

fn run_self(env: &[(&str, &str)], path: Option<&str>) -> Option<bool> {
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
    let output = cmd.output().ok()?;
    let ran =
        String::from_utf8_lossy(&output.stdout).contains("test probe_for_the_fixture_encoder");
    ran.then_some(output.status.success())
}

fn empty_dir(name: &str) -> String {
    let dir = std::env::temp_dir().join(format!("lumina-no-ffmpeg-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("empty dir");
    dir.to_string_lossy().into_owned()
}

#[test]
#[ignore]
fn probe_for_the_fixture_encoder() {
    let _ = common::ffmpeg_available();
}

#[test]
fn a_missing_fixture_encoder_skips_by_default() {
    let empty = empty_dir("optional");
    assert_eq!(run_self(&[], Some(&empty)), Some(true));
    std::fs::remove_dir_all(empty).ok();
}

#[test]
fn a_missing_fixture_encoder_fails_when_fixtures_are_required() {
    let empty = empty_dir("required");
    assert_eq!(
        run_self(&[("LUMINA_REQUIRE_FIXTURES", "1")], Some(&empty)),
        Some(false)
    );
    std::fs::remove_dir_all(empty).ok();
}
