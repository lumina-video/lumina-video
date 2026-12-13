#![cfg(all(
    feature = "ffmpeg",
    feature = "device-audio",
    target_os = "linux",
    not(feature = "pulse-audio")
))]

mod common;

use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

use lumina_video_core::audio_passthrough::{AudioOutputCaps, ChannelLayout};
use lumina_video_core::frame_queue::AudioThread;

fn surround_file(dir: &Path) -> std::path::PathBuf {
    let out = dir.join("surround.mkv");
    let exprs: Vec<String> = (0..6)
        .map(|k| format!("{}*sin(2*PI*440*t)", 0.1 * (k + 1) as f64))
        .collect();
    let ok = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
        ])
        .arg(format!("aevalsrc={}:s=48000:d=3:c=5.1", exprs.join("|")))
        .args(["-c:a", "flac"])
        .arg(&out)
        .status()
        .is_ok_and(|s| s.success());
    assert!(ok);
    out
}

fn alsa_config(dir: &Path, raw: &Path) -> std::path::PathBuf {
    let conf = dir.join("asound.conf");
    std::fs::write(
        &conf,
        format!(
            "pcm.!default {{\n type file\n slave {{ pcm {{ type null }} }}\n file \"{}\"\n format \"raw\"\n}}\nctl.!default {{\n type hw\n card 0\n}}\n",
            raw.display()
        ),
    )
    .unwrap();
    conf
}

#[test]
fn a_surround_output_plays_six_channels_through_alsa() {
    if !common::ffmpeg_available() || !Path::new("/usr/share/alsa/alsa.conf").exists() {
        return;
    }
    let dir = common::scratch_dir("pcm-device");
    let media = surround_file(&dir);
    let raw = dir.join("out.raw");
    std::env::set_var("ALSA_CONFIG_PATH", alsa_config(&dir, &raw));

    let caps = AudioOutputCaps {
        pcm_layouts: vec![ChannelLayout::Stereo, ChannelLayout::Surround51],
        ..AudioOutputCaps::default()
    };
    let thread = AudioThread::with_output(media.to_str().unwrap(), None, None, caps).unwrap();
    let handle = thread.handle();
    handle.enable_playback_epoch();
    thread.play();
    let start = Instant::now();
    while handle.position() < Duration::from_millis(1_500)
        && start.elapsed() < Duration::from_secs(10)
    {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(handle.channels(), 6, "the player did not open six channels");
    drop(thread);

    let bytes = std::fs::read(&raw).unwrap();
    assert!(
        bytes.len() > 48_000,
        "only {} bytes reached ALSA",
        bytes.len()
    );
    let as_f32 = bytes.len().is_multiple_of(24) && {
        let v: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        v.iter().all(|x| x.is_finite() && x.abs() <= 1.0)
    };
    let samples: Vec<f32> = if as_f32 {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    } else {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from(i16::from_le_bytes(*b)) / 32768.0)
            .collect()
    };
    let frames = samples.len() / 6;
    let peaks: Vec<f32> = (0..6)
        .map(|c| {
            samples
                .iter()
                .skip(c)
                .step_by(6)
                .take(frames)
                .fold(0.0f32, |m, v| m.max(v.abs()))
        })
        .collect();
    for (k, peak) in peaks.iter().enumerate() {
        let want = 0.1 * (k + 1) as f32;
        assert!((peak - want).abs() < 0.02, "channel {k}: {peaks:?}");
    }
}
