#![cfg(all(
    feature = "ffmpeg",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use lumina_video_core::audio_decoder::AudioDecoder;
use lumina_video_core::audio_passthrough::{
    plan_audio, AudioOutputCaps, AudioPlan, BitstreamCodec, ChannelLayout,
};

fn levels_file(dir: &Path, layout: &str, channels: usize) -> PathBuf {
    let out = dir.join(format!("levels-{channels}.mkv"));
    let exprs: Vec<String> = (0..channels)
        .map(|k| format!("{}*sin(2*PI*440*t)", 0.05 * (k + 1) as f64))
        .collect();
    let source = format!("aevalsrc={}:s=48000:d=1:c={layout}", exprs.join("|"));
    let ok = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "lavfi", "-i", &source])
        .args(["-c:a", "flac"])
        .arg(&out)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    assert!(ok, "ffmpeg could not make {out:?}");
    out
}

fn decode_all(path: &Path, channels: Option<u16>) -> (u16, Vec<f32>) {
    let mut a = AudioDecoder::new(path.to_str().unwrap(), 48_000).expect("audio open");
    if let Some(c) = channels {
        a.set_output_channels(c);
    }
    let mut data = Vec::new();
    let mut seen = None;
    while let Some(s) = a.decode_next().unwrap() {
        assert_eq!(s.data.len() % usize::from(s.channels), 0);
        if let Some(prev) = seen {
            assert_eq!(prev, s.channels);
        }
        seen = Some(s.channels);
        data.extend_from_slice(&s.data);
    }
    (seen.expect("no samples"), data)
}

fn rms_per_channel(data: &[f32], channels: usize) -> Vec<f32> {
    let frames = data.len() / channels;
    (0..channels)
        .map(|c| {
            let sum: f64 = data
                .iter()
                .skip(c)
                .step_by(channels)
                .map(|v| f64::from(*v) * f64::from(*v))
                .sum();
            (sum / frames as f64).sqrt() as f32
        })
        .collect()
}

fn amplitude(rms: f32) -> f32 {
    rms * std::f32::consts::SQRT_2
}

#[test]
fn surround_51_decodes_to_six_channels_in_order() {
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("pcm-51");
    let file = levels_file(&dir, "5.1", 6);
    let (channels, data) = decode_all(&file, Some(6));
    assert_eq!(channels, 6);
    let levels: Vec<f32> = rms_per_channel(&data, 6)
        .into_iter()
        .map(amplitude)
        .collect();
    for (k, level) in levels.iter().enumerate() {
        let want = 0.05 * (k + 1) as f32;
        assert!((level - want).abs() < 0.005, "channel {k}: {levels:?}");
    }
    assert!((data.len() / 6) as i64 - 48_000 < 1_200);
}

#[test]
fn surround_71_decodes_to_eight_channels_in_order() {
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("pcm-71");
    let file = levels_file(&dir, "7.1", 8);
    let (channels, data) = decode_all(&file, Some(8));
    assert_eq!(channels, 8);
    let levels: Vec<f32> = rms_per_channel(&data, 8)
        .into_iter()
        .map(amplitude)
        .collect();
    for (k, level) in levels.iter().enumerate() {
        let want = 0.05 * (k + 1) as f32;
        assert!((level - want).abs() < 0.005, "channel {k}: {levels:?}");
    }
}

#[test]
fn surround_71_downmixes_to_51_when_the_output_says_so() {
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("pcm-71-51");
    let file = levels_file(&dir, "7.1", 8);
    let (channels, data) = decode_all(&file, Some(6));
    assert_eq!(channels, 6);
    let levels = rms_per_channel(&data, 6);
    assert!(levels.iter().all(|l| *l > 0.01), "{levels:?}");
}

#[test]
fn surround_51_downmixes_to_stereo_by_default() {
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("pcm-51-2");
    let file = levels_file(&dir, "5.1", 6);
    let (channels, data) = decode_all(&file, None);
    assert_eq!(channels, 2);
    let levels = rms_per_channel(&data, 2);
    assert!(levels.iter().all(|l| *l > 0.01), "{levels:?}");
}

#[test]
fn stereo_is_never_upmixed() {
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("pcm-2-8");
    let file = levels_file(&dir, "stereo", 2);
    let mut a = AudioDecoder::new(file.to_str().unwrap(), 48_000).unwrap();
    let caps = AudioOutputCaps {
        pcm_layouts: vec![ChannelLayout::Stereo, ChannelLayout::Surround71],
        ..AudioOutputCaps::default()
    };
    let AudioPlan::Pcm { layout, .. } = plan_audio(&a.source(), &caps) else {
        panic!("not pcm");
    };
    assert_eq!(layout, ChannelLayout::Stereo);
    a.set_output_channels(layout.channels());
    assert_eq!(a.decode_next().unwrap().unwrap().channels, 2);
}

#[test]
fn the_plan_reads_the_source_from_the_decoder() {
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("pcm-plan");
    let file = levels_file(&dir, "7.1", 8);
    let a = AudioDecoder::new(file.to_str().unwrap(), 48_000).unwrap();
    let source = a.source();
    assert_eq!(source.channels, 8);
    assert_eq!(source.sample_rate, 48_000);
    assert_eq!(source.codec, None);
    let caps = AudioOutputCaps {
        pcm_layouts: vec![ChannelLayout::Stereo, ChannelLayout::Surround51],
        passthrough: vec![BitstreamCodec::Ac3],
        ..AudioOutputCaps::default()
    };
    assert_eq!(
        plan_audio(&source, &caps),
        AudioPlan::Pcm {
            layout: ChannelLayout::Surround51,
            sample_rate: 48_000
        }
    );
}
