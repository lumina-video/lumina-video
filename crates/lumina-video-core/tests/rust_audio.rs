#![cfg(any(target_os = "linux", target_os = "macos"))]

mod common;

use std::path::{Path, PathBuf};
use std::time::Duration;

use lumina_video_core::rust_audio::{downmix_to_stereo, RustAudioDecoder};

fn make(dir: &Path, name: &str, codec: &str, rate: u32) -> Option<PathBuf> {
    let mut args = vec!["-f", "lavfi", "-i", "", "-c:a", codec];
    let source = format!("sine=frequency=440:sample_rate={rate}:duration=4");
    args[3] = &source;
    if codec == "vorbis" {
        args.extend_from_slice(&["-strict", "-2", "-ac", "2"]);
    }
    common::ffmpeg_fixture(dir, name, &args)
}

fn drain(decoder: &mut RustAudioDecoder, limit: usize) -> (usize, Vec<f32>, Duration) {
    let mut frames = 0;
    let mut samples = Vec::new();
    let mut first_pts = Duration::ZERO;
    for i in 0..limit {
        match decoder.decode_next().unwrap() {
            Some(s) => {
                if i == 0 {
                    first_pts = s.pts;
                }
                assert_eq!(s.channels, 2);
                assert_eq!(s.sample_rate, 48_000);
                frames += s.data.len() / 2;
                samples.extend(s.data.iter().step_by(2).copied());
            }
            None => break,
        }
    }
    (frames, samples, first_pts)
}

fn dominant_hz(left: &[f32], rate: f32) -> f32 {
    let mid = &left[left.len() / 4..left.len() * 3 / 4];
    let crossings = mid.windows(2).filter(|w| w[0] <= 0.0 && w[1] > 0.0).count();
    crossings as f32 / (mid.len() as f32 / rate)
}

fn check(codec: &str, name: &str, rate: u32) {
    let dir = common::scratch_dir("rust-audio");
    let Some(path) = make(&dir, name, codec, rate) else {
        return;
    };
    let mut decoder = RustAudioDecoder::new(path.to_str().unwrap(), 48_000).unwrap();
    assert_eq!(decoder.metadata().codec, codec_name(codec));
    let (frames, samples, first_pts) = drain(&mut decoder, usize::MAX);
    let seconds = frames as f32 / 48_000.0;
    assert!((3.8..4.2).contains(&seconds), "{codec}: {seconds}s decoded");
    assert!(first_pts < Duration::from_millis(100));
    let hz = dominant_hz(&samples, 48_000.0);
    assert!((425.0..455.0).contains(&hz), "{codec}: tone at {hz} Hz");

    decoder.seek(Duration::from_secs(2)).unwrap();
    let s = decoder.decode_next().unwrap().unwrap();
    assert!(
        s.pts >= Duration::from_millis(1500) && s.pts <= Duration::from_millis(2600),
        "{codec}: pts after seek {:?}",
        s.pts
    );
    let (rest, _, _) = drain(&mut decoder, usize::MAX);
    let remaining = (rest as f32 + (s.data.len() / 2) as f32) / 48_000.0;
    assert!(
        (1.5..2.5).contains(&remaining),
        "{codec}: {remaining}s after seek"
    );
    let _ = std::fs::remove_dir_all(dir);
}

fn codec_name(codec: &str) -> &'static str {
    match codec {
        "libopus" => "opus",
        "libvorbis" | "vorbis" => "vorbis",
        "flac" => "flac",
        "libmp3lame" => "mp3",
        "pcm_s16le" => "pcm",
        _ => "aac",
    }
}

#[test]
fn flac_in_mkv_decodes_and_seeks() {
    check("flac", "c.mka", 48_000);
}

#[test]
fn mp3_in_mkv_resamples_and_seeks() {
    check("libmp3lame", "d.mka", 44_100);
}

#[test]
fn pcm_in_mkv_decodes_and_seeks() {
    check("pcm_s16le", "e.mka", 48_000);
}

#[test]
fn opus_in_webm_decodes_and_seeks() {
    check("libopus", "a.webm", 48_000);
}

#[test]
fn vorbis_in_webm_resamples_and_seeks() {
    check(common::vorbis_encoder(), "b.webm", 44_100);
}

#[test]
fn aac_in_mkv_decodes_and_seeks() {
    check("aac", "f.mka", 48_000);
}

fn six_channel_pcm(dir: &Path) -> Option<PathBuf> {
    common::ffmpeg_fixture(
        dir,
        "surround.mka",
        &[
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=0.5*sin(2*PI*440*t)|0|0|0|0|0:channel_layout=5.1:sample_rate=48000:duration=2",
            "-c:a",
            "pcm_s16le",
        ],
    )
}

#[test]
fn five_one_pcm_keeps_its_timeline_and_mixes_the_front_left() {
    let dir = common::scratch_dir("rust-audio-51");
    let Some(path) = six_channel_pcm(&dir) else {
        return;
    };
    let mut decoder = RustAudioDecoder::new(path.to_str().unwrap(), 48_000).unwrap();
    let (frames, samples, _) = drain(&mut decoder, usize::MAX);
    let seconds = frames as f32 / 48_000.0;
    assert!(
        (1.9..2.1).contains(&seconds),
        "6 channel PCM played for {seconds}s"
    );
    let hz = dominant_hz(&samples, 48_000.0);
    assert!((425.0..455.0).contains(&hz), "tone at {hz} Hz");
    let peak = samples.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(peak > 0.1 && peak < 0.5, "front left level {peak}");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn downmix_matches_the_itu_coefficients() {
    let mut out = Vec::new();
    downmix_to_stereo(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], 6, &mut out);
    let gain = 1.0 / (1.0 + 2.0 * std::f32::consts::FRAC_1_SQRT_2);
    assert!((out[0] - gain).abs() < 1e-6 && out[1].abs() < 1e-6);
    out.clear();
    downmix_to_stereo(&[0.0, 0.0, 1.0, 0.0, 0.0, 0.0], 6, &mut out);
    let centre = std::f32::consts::FRAC_1_SQRT_2 * gain;
    assert!((out[0] - centre).abs() < 1e-6 && (out[1] - centre).abs() < 1e-6);
    out.clear();
    downmix_to_stereo(&[0.25, 0.75], 2, &mut out);
    assert_eq!(out, vec![0.25, 0.75]);
    out.clear();
    downmix_to_stereo(&[0.5], 1, &mut out);
    assert_eq!(out, vec![0.5, 0.5]);
}

#[test]
fn downmix_keeps_the_side_channels_of_seven_and_eight_channel_layouts() {
    let mut out = Vec::new();
    let mut seven = [0.0f32; 7];
    seven[6] = 1.0;
    downmix_to_stereo(&seven, 7, &mut out);
    assert!(
        out[0] > 0.1 && out[1] > 0.1,
        "side centre vanished: {out:?}"
    );
    out.clear();
    let mut eight = [0.0f32; 8];
    eight[6] = 1.0;
    downmix_to_stereo(&eight, 8, &mut out);
    assert!(out[0] > 0.1 && out[1].abs() < 1e-6, "side left: {out:?}");
    out.clear();
    let mut eight = [0.0f32; 8];
    eight[7] = 1.0;
    downmix_to_stereo(&eight, 8, &mut out);
    assert!(out[1] > 0.1 && out[0].abs() < 1e-6, "side right: {out:?}");
}

#[test]
fn contiguous_audio_through_the_resampler_gets_no_silence_inserted() {
    let dir = common::scratch_dir("rust-audio-nogap");
    let packet: Vec<i16> = (0..4810)
        .flat_map(|i| {
            let v = ((i as f32 * 2.0 * std::f32::consts::PI * 440.0 / 48_100.0).sin() * 12_000.0)
                as i16;
            [v, v]
        })
        .collect();
    let packets: Vec<(u64, Vec<i16>)> = (0..15).map(|i| (i * 100, packet.clone())).collect();
    let bytes = common::mkv_writer::pcm_mka_with_gap(48_100, &packets);
    let path = dir.join("nogap.mka");
    std::fs::write(&path, bytes).unwrap();
    let mut decoder = RustAudioDecoder::new(path.to_str().unwrap(), 48_000).unwrap();
    let (frames, samples, _) = drain(&mut decoder, usize::MAX);
    let seconds = frames as f32 / 48_000.0;
    assert!(
        (1.45..1.55).contains(&seconds),
        "fifteen contiguous 100 ms packets at 48.1 kHz played for {seconds}s, metadata {:?}",
        decoder.metadata()
    );
    let silent_at = samples
        .windows(3000)
        .enumerate()
        .skip(4800)
        .take(samples.len().saturating_sub(4800 + 9600 + 3000))
        .find(|(_, w)| w.iter().all(|v| v.abs() < 1e-2))
        .map(|(i, _)| i);
    assert!(
        silent_at.is_none(),
        "silence inserted into contiguous audio at sample {silent_at:?} of {}, around it {:?}",
        samples.len(),
        silent_at.map(|i| samples[i.saturating_sub(8)..i + 8].to_vec())
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn legacy_aac_lc_without_codec_private_decodes() {
    let dir = common::scratch_dir("rust-audio-lc");
    let Some(adts) = common::ffmpeg_fixture(
        &dir,
        "lc.aac",
        &[
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=2",
            "-c:a",
            "aac",
            "-f",
            "adts",
        ],
    ) else {
        return;
    };
    let Some(path) = common::ffmpeg_fixture(
        &dir,
        "legacy.mka",
        &[
            "-i",
            adts.to_str().unwrap(),
            "-c:a",
            "copy",
            "-bsf:a",
            "aac_adtstoasc",
        ],
    ) else {
        return;
    };
    let mut bytes = std::fs::read(&path).unwrap();
    common::matroska_patch::void_first_track_child(&mut bytes, &[0x63, 0xA2]);
    let legacy = dir.join("legacy-patched.mka");
    std::fs::write(&legacy, &bytes).unwrap();
    let mut decoder = RustAudioDecoder::new(legacy.to_str().unwrap(), 48_000).unwrap();
    assert_eq!(decoder.metadata().codec, "aac");
    let (frames, _, _) = drain(&mut decoder, usize::MAX);
    assert!(frames as f32 / 48_000.0 > 1.8);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn seeking_to_zero_after_the_end_replays_from_the_start() {
    let dir = common::scratch_dir("rust-audio-rewind");
    let Some(path) = common::ffmpeg_fixture(
        &dir,
        "rewind.mkv",
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc=s=160x120:r=25:d=6",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=6",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "25",
            "-c:a",
            common::vorbis_encoder(),
            "-strict",
            "-2",
            "-ac",
            "2",
        ],
    ) else {
        return;
    };
    let mut decoder = RustAudioDecoder::new(path.to_str().unwrap(), 48_000).unwrap();
    let (first_pass, _, _) = drain(&mut decoder, usize::MAX);
    assert!(first_pass > 0);
    for round in 0..3 {
        decoder.seek(Duration::ZERO).unwrap();
        let (again, _, first_pts) = drain(&mut decoder, usize::MAX);
        assert!(
            again * 10 > first_pass * 9,
            "round {round}: first pass {first_pass} frames, after rewind {again}"
        );
        assert!(first_pts < Duration::from_millis(100));
    }
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn decoding_to_the_end_then_seeking_to_zero_plays_again() {
    for (codec, rate, name) in [
        (common::vorbis_encoder(), 44_100, "loop-vorbis.mka"),
        ("libopus", 48_000, "loop-opus.mka"),
        ("aac", 44_100, "loop-aac.mka"),
    ] {
        let dir = common::scratch_dir("rust-audio-loop");
        let Some(path) = make(&dir, name, codec, rate) else {
            continue;
        };
        let mut decoder = RustAudioDecoder::new(path.to_str().unwrap(), 48_000).unwrap();
        let (first_pass, _, _) = drain(&mut decoder, usize::MAX);
        assert!(first_pass > 0);
        assert!(decoder.decode_next().unwrap().is_none());
        decoder.seek(Duration::ZERO).unwrap();
        let (second_pass, _, _) = drain(&mut decoder, usize::MAX);
        assert!(
            second_pass * 10 > first_pass * 9,
            "{codec}: first pass {first_pass} frames, after seek to zero {second_pass}"
        );
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[test]
fn audio_seek_works_when_only_the_video_track_has_cues() {
    let dir = common::scratch_dir("rust-audio-videocues");
    let Some(path) = common::ffmpeg_fixture(
        &dir,
        "av.mkv",
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc=s=160x120:r=25:d=20",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=20",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "25",
            "-c:a",
            "libopus",
        ],
    ) else {
        return;
    };
    let mut decoder = RustAudioDecoder::new(path.to_str().unwrap(), 48_000).unwrap();
    for secs in [12.0, 3.0, 17.5, 8.2] {
        decoder.seek(Duration::from_secs_f64(secs)).unwrap();
        let first = decoder
            .decode_next()
            .unwrap()
            .unwrap_or_else(|| panic!("no audio after seeking to {secs}"));
        assert!(
            first.pts <= Duration::from_secs_f64(secs + 0.5)
                && Duration::from_secs_f64(secs) < first.pts + Duration::from_secs(3),
            "seek {secs} gave pts {:?}",
            first.pts
        );
    }
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_gap_between_packets_is_kept_as_silence() {
    let dir = common::scratch_dir("rust-audio-gap");
    let tone: Vec<i16> = (0..1920)
        .flat_map(|i| {
            let v = ((i as f32 * 2.0 * std::f32::consts::PI * 440.0 / 48_000.0).sin() * 12_000.0)
                as i16;
            [v, v]
        })
        .collect();
    let bytes = common::mkv_writer::pcm_mka_with_gap(
        48_000,
        &[(0, tone.clone()), (40, tone.clone()), (240, tone)],
    );
    let path = dir.join("gap.mka");
    std::fs::write(&path, bytes).unwrap();
    let mut decoder = RustAudioDecoder::new(path.to_str().unwrap(), 48_000).unwrap();
    let (frames, samples, _) = drain(&mut decoder, usize::MAX);
    let seconds = frames as f32 / 48_000.0;
    assert!(
        (0.27..0.30).contains(&seconds),
        "three 40 ms packets with a 160 ms hole should span 0.28 s, got {seconds}"
    );
    let third_starts = (0.24 * 48_000.0) as usize;
    let hole = &samples[(0.09 * 48_000.0) as usize..(0.20 * 48_000.0) as usize];
    assert!(hole.iter().all(|v| v.abs() < 1e-3), "the gap is not silent");
    let after: f32 = samples[third_starts + 100..third_starts + 1000]
        .iter()
        .fold(0.0, |m, v| m.max(v.abs()));
    assert!(after > 0.1, "the packet after the gap landed too early");
    let _ = std::fs::remove_dir_all(dir);
}
