#![cfg(all(target_os = "linux", feature = "ffmpeg"))]

use std::process::Command;

use lumina_video_core::capabilities::GpuSelection;
use lumina_video_core::probe::{caps, check, plan, CheckOptions, ProbeOptions};

fn lavapipe() {
    std::env::set_var("VK_ICD_FILENAMES", "/usr/share/vulkan/icd.d/lvp_icd.json");
    std::env::set_var("__EGL_VENDOR_LIBRARY_FILENAMES", "/nonexistent");
}

fn hdr10_clip(tag: &str) -> Option<std::path::PathBuf> {
    let path = std::env::temp_dir().join(format!("lumina-probe-hdr10-{tag}-{}.mkv", std::process::id()));
    let ok = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i"])
        .arg("testsrc2=s=320x180:r=25:d=1")
        .args(["-c:v", "libx265", "-pix_fmt", "yuv420p10le", "-x265-params"])
        .arg("colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,1):max-cll=1000,400:log-level=error")
        .arg(&path)
        .status()
        .ok()?
        .success();
    ok.then_some(path)
}

fn masked() -> ProbeOptions {
    ProbeOptions {
        selection: GpuSelection {
            pci_bus: None,
            masked: wgpu::Features::TEXTURE_FORMAT_16BIT_NORM,
        },
        ..ProbeOptions::default()
    }
}

#[test]
fn caps_reports_every_section_and_what_could_not_be_read() {
    lavapipe();
    let report = caps(&masked());
    let j = &report.json;
    for key in ["gpus", "video_decoders", "displays", "audio", "unread"] {
        assert!(j.get(key).is_some(), "{key} missing: {j}");
    }
    let gpus = j["gpus"].as_array().unwrap();
    assert!(!gpus.is_empty());
    assert!(gpus.iter().all(|g| g["texture_format_16bit_norm"] == false));
    assert!(gpus
        .iter()
        .all(|g| g["max_texture_dimension_2d"].as_u64().unwrap() > 0));
    assert!(j["video_decoders"]["software"].as_array().is_some());
    assert!(report.text().contains("gpus:"));
}

#[test]
fn plan_on_a_masked_device_takes_half_float_planes_and_lists_the_rejected_option() {
    lavapipe();
    let Some(clip) = hdr10_clip("plan") else {
        return;
    };
    let report = plan(clip.to_str().unwrap(), &masked()).expect("plan");
    let video = &report.json["plan"]["video"];
    assert_eq!(video["colour_path"], "TenBitInHalfFloat");
    assert_eq!(video["planes"], "[R16Float, Rg16Float]");
    let rejected = report.json["plan"]["rejected"].as_array().unwrap();
    assert!(rejected
        .iter()
        .any(|r| r["stage"] == "texture" && r["option"] == "16 bit normalised planes"));
    let _ = std::fs::remove_file(clip);
}

#[test]
fn check_of_an_hdr10_clip_on_a_masked_device_shows_half_floats_tone_mapping_and_no_errors() {
    lavapipe();
    let Some(clip) = hdr10_clip("check") else {
        return;
    };
    let report = check(
        clip.to_str().unwrap(),
        &CheckOptions {
            probe: masked(),
            seconds: 1.0,
            null_audio: true,
            software: true,
        },
    )
    .expect("check");
    let j = &report.json;
    assert_eq!(j["ten_bit_in_half_float_planes"], true, "{j}");
    assert_eq!(j["gpu_validation_errors"].as_array().unwrap().len(), 0, "{j}");
    assert!(j["failure"].is_null(), "{j}");
    assert!(j["video"]["frames_shown"].as_u64().unwrap() > 0, "{j}");
    assert!(j["video"]["frames_held"].is_u64());
    assert!(j["av_sync"]["samples"].is_u64());
    assert!(j["audio"]["underruns"].is_u64());
    assert_eq!(j["audio"]["null_output"], true);
    assert_eq!(j["decode_path"], "Some(Software)");
    assert_eq!(j["plan"]["video"]["colour_path"], "TenBitInHalfFloat");
    let _ = std::fs::remove_file(clip);
}

fn surround_clip() -> Option<std::path::PathBuf> {
    let path = std::env::temp_dir().join(format!("lumina-probe-51-{}.mkv", std::process::id()));
    Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i"])
        .arg("testsrc2=s=320x180:r=25:d=1")
        .args(["-f", "lavfi", "-i", "anullsrc=channel_layout=5.1:sample_rate=48000"])
        .args(["-t", "1", "-c:v", "libx264", "-c:a", "ac3", "-b:a", "384k"])
        .arg(&path)
        .status()
        .ok()?
        .success()
        .then_some(path)
}

#[test]
fn plan_follows_the_modes_and_channel_limit_the_app_hands_it() {
    lavapipe();
    let Some(clip) = surround_clip() else {
        return;
    };
    let options = ProbeOptions {
        refresh_for: Some(lumina_video_core::probe::RefreshPolicy(std::sync::Arc::new(|_, _| vec![50_000]))),
        sink_max_channels: Some(2),
        ..masked()
    };
    let report = plan(clip.to_str().unwrap(), &options).expect("plan");
    assert_eq!(report.json["plan"]["video"]["refresh_mhz"], 50_000);
    assert_eq!(report.json["plan"]["audio"]["channels"], 2);
    let _ = std::fs::remove_file(clip);
}
