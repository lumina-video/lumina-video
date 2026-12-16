#![cfg(all(
    feature = "ffmpeg",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]

mod common;

use std::sync::Arc;
use std::time::Duration;

use lumina_video_core::audio_decoder::AudioDecoder;
use lumina_video_core::colour::{DolbyVisionBase, DolbyVisionProfile, Matrix, Primaries, Transfer};
use lumina_video_core::decode_path::{
    DecodePath, DecodePathReason, DecoderFactory, FallbackDecoder, HardwareProbe, StreamParams,
};
use lumina_video_core::media_backend::{default_providers, AudioOutput, MediaProviders};
use lumina_video_core::media_decoder::{MediaAudioDecoder, MediaVideoDecoder};
use lumina_video_core::media_info::SubtitleKind;
use lumina_video_core::video::{PixelFormat, VideoDecoderBackend, VideoError};

fn providers() -> Arc<MediaProviders> {
    Arc::new(default_providers().expect("ffmpeg backend"))
}

fn fixture() -> Option<(std::path::PathBuf, std::path::PathBuf)> {
    if !common::ffmpeg_available() {
        eprintln!("ffmpeg missing, skipping");
        return None;
    }
    let dir = common::scratch_dir("ffmpeg-media");
    let mkv = common::rich_mkv(&dir);
    Some((dir, mkv))
}

fn open(path: &std::path::Path) -> MediaVideoDecoder {
    MediaVideoDecoder::open_with(path.to_str().unwrap(), providers(), true).expect("open")
}

#[test]
fn software_decode_yields_planar_frames_from_zero() {
    let Some((_dir, mkv)) = fixture() else { return };
    let mut d = open(&mkv);
    assert_eq!(d.metadata().width, 320);
    assert_eq!(d.metadata().height, 240);
    let first = d.decode_next().unwrap().unwrap();
    assert_eq!(first.pts, Duration::ZERO);
    let cpu = first.frame.as_cpu().unwrap();
    assert_eq!(cpu.format, PixelFormat::Yuv420p);
    assert_eq!(cpu.planes.len(), 3);
    assert_eq!(cpu.planes[0].data.len(), 320 * 240);
    let mut count = 1;
    let mut last = first.pts;
    while let Some(f) = d.decode_next().unwrap() {
        assert!(f.pts >= last);
        last = f.pts;
        count += 1;
    }
    assert_eq!(count, 200);
    assert!(d.is_eof());
}

#[test]
fn tracks_chapters_and_subtitles_come_from_the_container() {
    let Some((_dir, mkv)) = fixture() else { return };
    let d = open(&mkv);
    let info = d.media_info().unwrap().snapshot();
    assert_eq!(info.audio_tracks.len(), 2);
    assert_eq!(info.audio_tracks[0].language.as_deref(), Some("en"));
    assert_eq!(info.audio_tracks[1].language.as_deref(), Some("fr"));
    assert_eq!(
        info.audio_tracks[0].title.as_deref(),
        Some("English Stereo")
    );
    assert_eq!(info.subtitle_tracks.len(), 2);
    assert!(info.subtitle_tracks[1].forced);
    assert_eq!(info.subtitle_tracks[0].kind, SubtitleKind::Text);
    assert_eq!(info.chapters.len(), 2);
    assert_eq!(info.chapters[0].title.as_deref(), Some("Opening"));
    assert_eq!(info.chapters[1].start, Duration::from_secs(4));
    assert_eq!(info.speed, 1.0);
}

#[test]
fn an_audio_layout_the_decoder_cannot_produce_is_rounded_down_at_open() {
    let Some((_dir, mkv)) = fixture() else { return };
    for (asked, produced) in [(6u16, 6u16), (3, 2), (7, 6)] {
        let mut decoder = MediaAudioDecoder::open(
            mkv.to_str().unwrap(),
            providers(),
            AudioOutput {
                sample_rate: 48_000,
                channels: asked,
            },
            true,
        )
        .expect("open");
        let samples = decoder.decode_next().unwrap().expect("samples");
        assert_eq!(samples.channels, produced, "asked for {asked}");
    }
}

#[test]
fn full_range_video_is_not_decoded_as_limited_range() {
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("ffmpeg-fullrange");
    std::fs::create_dir_all(&dir).expect("dir");
    let mkv = dir.join("full.mkv");
    let status = std::process::Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "lavfi", "-i", "color=c=white:s=64x64:r=10:d=1"])
        .args([
            "-vf",
            "format=yuvj420p",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuvj420p",
        ])
        .args(["-color_range", "pc"])
        .arg(&mkv)
        .status()
        .expect("run ffmpeg");
    assert!(
        status.success(),
        "ffmpeg could not make the full range fixture"
    );
    let mut d = open(&mkv);
    let frame = d.decode_next().unwrap().unwrap();
    let cpu = frame.frame.as_cpu().unwrap();
    match cpu.format {
        PixelFormat::Rgba => {
            let p = &cpu.planes[0].data;
            assert!(p[0] >= 254 && p[1] >= 254 && p[2] >= 254, "{:?}", &p[..4]);
        }
        PixelFormat::Yuv420p => panic!(
            "full range video was handed over as limited range Yuv420p, so white would render as 235 and shadows would clip"
        ),
        other => panic!("unexpected format {other:?}"),
    }
}

#[test]
fn an_escaped_less_than_in_a_subtitle_is_not_stripped_as_a_tag() {
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("ffmpeg-sub-heart");
    std::fs::create_dir_all(&dir).expect("dir");
    let srt = dir.join("heart.srt");
    std::fs::write(&srt, "1\n00:00:00,500 --> 00:00:03,500\nI &lt;3 you\n").expect("srt");
    let mkv = dir.join("heart.mkv");
    let status = std::process::Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "lavfi", "-i", "testsrc=s=320x240:r=25:d=4"])
        .arg("-i")
        .arg(&srt)
        .args([
            "-map", "0:v", "-map", "1:s", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        ])
        .args(["-c:s", "srt"])
        .arg(&mkv)
        .status()
        .expect("run ffmpeg");
    assert!(
        status.success(),
        "ffmpeg could not make the subtitle fixture"
    );
    let mut d = open(&mkv);
    d.select_subtitle_track(Some(0)).unwrap();
    while d.decode_next().unwrap().is_some() {}
    let media = d.media_info().unwrap();
    assert_eq!(
        media.cue_at(Duration::from_secs(1)).as_deref(),
        Some("I <3 you")
    );
}

#[test]
fn selecting_a_subtitle_track_produces_cues() {
    let Some((_dir, mkv)) = fixture() else { return };
    let mut d = open(&mkv);
    d.select_subtitle_track(Some(1)).unwrap();
    while d.decode_next().unwrap().is_some() {}
    let media = d.media_info().unwrap();
    assert_eq!(
        media.cue_at(Duration::from_secs(1)).as_deref(),
        Some("Bonjour")
    );
    assert_eq!(media.snapshot().selected_subtitle, Some(1));
}

#[test]
fn seek_lands_on_the_requested_frame_not_the_keyframe() {
    let Some((_dir, mkv)) = fixture() else { return };
    let mut d = open(&mkv);
    d.seek(Duration::from_millis(5_000)).unwrap();
    let f = d.decode_next().unwrap().unwrap();
    assert!(f.pts >= Duration::from_millis(5_000));
    assert!(f.pts < Duration::from_millis(5_080));
    d.seek(Duration::ZERO).unwrap();
    assert_eq!(d.decode_next().unwrap().unwrap().pts, Duration::ZERO);
}

#[test]
fn an_audio_only_seek_over_http_jumps_by_the_index_instead_of_reading_the_file() {
    use lumina_video_core::media_backend::StreamKind;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("audio-seek-http");
    let mkv = dir.join("long.mkv");
    let made = std::process::Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=120"])
        .args([
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=120",
        ])
        .args([
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-g",
            "50",
            "-b:v",
            "800k",
        ])
        .args(["-c:a", "aac", "-b:a", "64k"])
        .arg(&mkv)
        .status()
        .is_ok_and(|s| s.success());
    if !made {
        common::fixture_failed("long mkv");
        return;
    }
    let size = std::fs::metadata(&mkv).unwrap().len() as usize;
    let stop = Arc::new(AtomicBool::new(false));
    let starts = Arc::new(std::sync::Mutex::new(Vec::new()));
    let sent = Arc::new(AtomicUsize::new(0));
    let port = common::serve_ranged(mkv.clone(), stop.clone(), starts.clone(), sent.clone());
    let url = format!("http://127.0.0.1:{port}/long.mkv");
    let mut demuxer = providers().demuxer.open(&url).expect("open");
    let audio = demuxer
        .info()
        .best(StreamKind::Audio)
        .expect("audio")
        .clone();
    demuxer.set_active_streams(&[audio.index]).unwrap();
    let opened = starts.lock().unwrap().len();
    std::thread::sleep(Duration::from_millis(200));
    let before = sent.load(Ordering::Relaxed);
    demuxer.seek(Duration::from_secs(110)).unwrap();
    let packet = demuxer.read().unwrap().expect("a packet after the seek");
    std::thread::sleep(Duration::from_millis(200));
    let read = sent.load(Ordering::Relaxed) - before;
    stop.store(true, Ordering::Relaxed);
    let after: Vec<usize> = starts
        .lock()
        .unwrap()
        .iter()
        .skip(opened)
        .copied()
        .collect();
    let _ = std::fs::remove_dir_all(dir);
    assert_eq!(
        packet.stream, audio.index,
        "a discarded stream came back after the seek"
    );
    assert!(
        read < size / 2,
        "the seek to 110 of 120 s streamed {read} of {size} bytes (range starts {after:?}), it walked the file instead of using the index"
    );
}

#[test]
fn speed_is_validated_and_recorded() {
    let Some((_dir, mkv)) = fixture() else { return };
    let mut d = open(&mkv);
    assert!(d.set_speed(0.1).is_err());
    assert!(d.set_speed(f32::NAN).is_err());
    d.set_speed(2.0).unwrap();
    assert_eq!(d.media_info().unwrap().snapshot().speed, 2.0);
}

#[test]
fn audio_decoder_resamples_to_stereo_f32_on_mkv_and_mp4() {
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("ffmpeg-audio");
    let mkv = common::rich_mkv(&dir);
    let mp4 = common::rich_mp4(&dir);
    for path in [&mkv, &mp4] {
        let mut a = AudioDecoder::new(path.to_str().unwrap(), 44_100).expect("audio open");
        assert_eq!(a.metadata().sample_rate, 48_000);
        let mut frames = 0usize;
        let mut total = 0usize;
        while let Some(s) = a.decode_next().unwrap() {
            assert_eq!(s.channels, 2);
            assert_eq!(s.sample_rate, 44_100);
            assert_eq!(s.data.len() % 2, 0);
            total += s.data.len() / 2;
            frames += 1;
        }
        assert!(frames > 10);
        let seconds = total as f64 / 44_100.0;
        assert!((seconds - 8.0).abs() < 0.3, "{path:?}: {seconds}");
    }
}

#[test]
fn audio_resampled_to_a_new_rate_keeps_its_tail() {
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("ffmpeg-audio-tail");
    std::fs::create_dir_all(&dir).expect("dir");
    let src = dir.join("tail.flac");
    let status = std::process::Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args([
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=1",
        ])
        .args(["-c:a", "flac"])
        .arg(&src)
        .status()
        .expect("run ffmpeg");
    assert!(status.success(), "ffmpeg could not make the tail fixture");
    let mut a = AudioDecoder::new(src.to_str().unwrap(), 48_000).expect("audio open");
    let mut frames = 0usize;
    while let Some(s) = a.decode_next().unwrap() {
        frames += s.data.len() / 2;
    }
    let missing = 48_000usize.saturating_sub(frames);
    assert!(
        missing <= 2,
        "resampled 1 s of 44.1 kHz audio to {frames} frames at 48 kHz, {missing} lost at the end"
    );
}

#[test]
fn audio_metadata_follows_the_selected_track() {
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("ffmpeg-audio-meta");
    let mp4 = common::two_audio_formats_mp4(&dir, ["en", "fr"]);
    let mut a = AudioDecoder::new(mp4.to_str().unwrap(), 48_000).expect("audio open");
    a.select_track(0).expect("select first");
    assert_eq!(
        (a.metadata().sample_rate, a.metadata().channels),
        (44_100, 2)
    );
    a.select_track(1).expect("select second");
    assert_eq!(
        (a.metadata().sample_rate, a.metadata().channels),
        (48_000, 1)
    );
    assert!(a.select_track(9).is_err());
    assert_eq!(
        (a.metadata().sample_rate, a.metadata().channels),
        (48_000, 1)
    );
}

#[test]
fn the_ffmpeg_build_has_the_https_protocol_compiled_in() {
    let p = providers();
    let err = p
        .demuxer
        .open("https://127.0.0.1:9/never.m3u8")
        .err()
        .expect("nothing listens on port 9");
    let text = err.to_string().to_ascii_lowercase();
    assert!(
        !text.contains("protocol not found"),
        "this FFmpeg build cannot open https urls: {text}"
    );
}

#[test]
fn the_decoder_only_sees_the_provider_traits() {
    let Some((_dir, mkv)) = fixture() else { return };
    let p = providers();
    assert_eq!(p.demuxer.name(), "ffmpeg");
    assert_eq!(p.software_video.name(), "ffmpeg-software");
    let demux = p.demuxer.open(mkv.to_str().unwrap()).unwrap();
    let video = demux
        .info()
        .best(lumina_video_core::media_backend::StreamKind::Video)
        .unwrap()
        .clone();
    assert!(p.software_video.supports(&video).is_ok());
    assert_eq!(video.codec, "h264");
}

#[test]
fn audio_resampling_follows_the_requested_rate_for_speed() {
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("ffmpeg-speed");
    let mkv = common::rich_mkv(&dir);
    let count = |rate: u32| -> usize {
        let mut a = AudioDecoder::new(mkv.to_str().unwrap(), 48_000).expect("audio open");
        a.set_output_rate(rate);
        let mut total = 0usize;
        while let Some(s) = a.decode_next().unwrap() {
            assert_eq!(s.sample_rate, rate);
            total += s.data.len() / 2;
        }
        total
    };
    let normal = count(48_000);
    let double = count(24_000);
    let half = count(96_000);
    let ratio = |a: usize, b: usize| a as f64 / b as f64;
    assert!(
        (ratio(double, normal) - 0.5).abs() < 0.03,
        "{double} {normal}"
    );
    assert!((ratio(half, normal) - 2.0).abs() < 0.06, "{half} {normal}");
}

fn avcc_stream_fixture() -> Option<(std::path::PathBuf, std::path::PathBuf)> {
    if !common::ffmpeg_available() {
        return None;
    }
    let dir = common::scratch_dir("raw-h264");
    let mp4 = dir.join("raw.mp4");
    let status = std::process::Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "lavfi", "-i", "testsrc2=s=320x240:r=25:d=2"])
        .args([
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
        ])
        .args(["-g", "25", "-bf", "0"])
        .arg(&mp4)
        .status()
        .ok()?;
    if !status.success() {
        common::fixture_failed("ffmpeg cannot make the raw H.264 fixture");
        return None;
    }
    Some((dir, mp4))
}

#[test]
fn raw_access_units_decode_with_catalog_extradata_and_no_reorder_delay() {
    use lumina_video_core::media_backend::{RawCodec, RawVideoSpec, Receive, StreamKind};
    let Some((_dir, mp4)) = avcc_stream_fixture() else {
        return;
    };
    let p = providers();
    assert!(p.software_video.supports_raw(RawCodec::H264).is_ok());
    let mut demux = p.demuxer.open(mp4.to_str().unwrap()).unwrap();
    let video = demux.info().best(StreamKind::Video).unwrap().clone();
    assert!(!video.extradata.is_empty());
    let mut raw = p
        .software_video
        .open_raw(&RawVideoSpec {
            codec: RawCodec::H264,
            extradata: video.extradata.clone(),
            width: video.width,
            height: video.height,
            low_latency: true,
        })
        .unwrap();
    let mut frames = Vec::new();
    let mut sent = 0u64;
    while let Some(packet) = demux.read().unwrap() {
        if packet.stream != video.index {
            continue;
        }
        let pts_us = sent * 40_000;
        let au = raw.packets.packet(packet.bytes(), pts_us, packet.keyframe);
        raw.decoder.send(&au).unwrap();
        sent += 1;
        while let Receive::Item(f) = raw.decoder.receive().unwrap() {
            frames.push(f.pts);
        }
        assert_eq!(
            frames.len() as u64,
            sent,
            "low latency decode must return a frame for every access unit"
        );
    }
    assert_eq!(sent, 50);
    assert_eq!(frames[0], Duration::ZERO);
    assert_eq!(frames[49], Duration::from_millis(1960));
    assert!(frames.windows(2).all(|w| w[1] > w[0]));
}

struct Never;

impl HardwareProbe for Never {
    fn probe(&self, _p: &StreamParams) -> Result<String, String> {
        Err("capability query says no hardware for this stream".to_string())
    }
}

#[test]
fn no_hardware_plays_the_real_file_through_ffmpeg() {
    let Some((_dir, mkv)) = fixture() else { return };
    let url = mkv.to_str().unwrap().to_string();
    let params = open(&mkv).stream_params();
    assert_eq!(params.codec, "h264");
    assert_eq!(params.bit_depth, 8);
    let software: DecoderFactory = Box::new(move |_| {
        MediaVideoDecoder::open_with(&url, providers(), true)
            .map(|d| Box::new(d) as Box<dyn VideoDecoderBackend + Send>)
    });
    let mut d = FallbackDecoder::open(&params, &Never, false, None, software).unwrap();
    let info = d.decode_path();
    assert_eq!(info.path, DecodePath::Software);
    assert!(matches!(info.reason, DecodePathReason::CapabilityQuery(_)));
    let mut n = 0;
    while d.decode_next().unwrap().is_some() {
        n += 1;
    }
    assert_eq!(n, 200);
}

struct FailsAfter {
    inner: MediaVideoDecoder,
    left: u32,
}

impl VideoDecoderBackend for FailsAfter {
    fn open(_url: &str) -> Result<Self, VideoError> {
        Err(VideoError::Generic("unused".into()))
    }

    fn decode_next(&mut self) -> Result<Option<lumina_video_core::video::VideoFrame>, VideoError> {
        if self.left == 0 {
            return Err(VideoError::DecodeFailed("device removed".into()));
        }
        self.left -= 1;
        self.inner.decode_next()
    }

    fn seek(&mut self, p: Duration) -> Result<(), VideoError> {
        self.inner.seek(p)
    }

    fn metadata(&self) -> &lumina_video_core::video::VideoMetadata {
        self.inner.metadata()
    }
}

struct Yes;

impl HardwareProbe for Yes {
    fn probe(&self, _p: &StreamParams) -> Result<String, String> {
        Ok("fake-hw".to_string())
    }
}

#[test]
fn hardware_failing_mid_stream_hands_over_to_ffmpeg_with_continuous_pts() {
    let Some((_dir, mkv)) = fixture() else { return };
    let url = mkv.to_str().unwrap().to_string();
    let params = open(&mkv).stream_params();
    let hw_url = url.clone();
    let hardware: DecoderFactory = Box::new(move |_| {
        Ok(Box::new(FailsAfter {
            inner: MediaVideoDecoder::open(&hw_url, providers())?,
            left: 50,
        }))
    });
    let software: DecoderFactory = Box::new(move |_| {
        MediaVideoDecoder::open_with(&url, providers(), true)
            .map(|d| Box::new(d) as Box<dyn VideoDecoderBackend + Send>)
    });
    let mut d = FallbackDecoder::open(&params, &Yes, false, Some(hardware), software).unwrap();
    assert_eq!(
        d.decode_path().path,
        DecodePath::Hardware {
            backend: "fake-hw".into()
        }
    );
    let mut pts = Vec::new();
    while let Some(f) = d.decode_next().unwrap() {
        pts.push(f.pts);
    }
    assert_eq!(pts.len(), 200);
    assert!(pts.windows(2).all(|w| w[1] > w[0]));
    let info = d.decode_path();
    assert_eq!(info.path, DecodePath::Software);
    assert_eq!(info.switched_at, Some(Duration::from_millis(1_960)));
    assert!(matches!(
        info.reason,
        DecodePathReason::HardwareFailedDuringPlayback(ref s) if s.contains("device removed")
    ));
}

#[test]
fn dolby_vision_configuration_is_read_from_the_container() {
    if !common::ffmpeg_available() {
        eprintln!("ffmpeg missing, skipping");
        return;
    }
    let dir = common::scratch_dir("dovi-config");
    let cases = [
        (
            5u8,
            0u8,
            false,
            DolbyVisionProfile::P5,
            DolbyVisionBase::NoCompatibleBase,
        ),
        (7, 6, true, DolbyVisionProfile::P7, DolbyVisionBase::Hdr10),
        (8, 1, false, DolbyVisionProfile::P8, DolbyVisionBase::Hdr10),
        (8, 2, false, DolbyVisionProfile::P8, DolbyVisionBase::Sdr),
        (8, 4, false, DolbyVisionProfile::P8, DolbyVisionBase::Hlg),
    ];
    for (profile, compat, el, want_profile, want_base) in cases {
        let Some(path) = common::dolby_vision_mp4(&dir, profile, compat, el) else {
            common::fixture_failed("an HDR test file could not be made with ffmpeg and libx265");
            return;
        };
        let d = open(&path);
        let dv = d
            .colour()
            .and_then(|c| c.dolby_vision)
            .unwrap_or_else(|| panic!("profile {profile}.{compat} not detected"));
        assert_eq!(dv.profile, want_profile);
        assert_eq!(dv.bl_compatibility_id, compat);
        assert_eq!(dv.el_present, el);
        assert!(dv.rpu_present && dv.bl_present && !dv.inferred);
        assert_eq!(dv.base(), want_base);
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn hdr10_plus_sei_in_the_stream_reaches_the_frame_metadata() {
    if !common::ffmpeg_available() {
        eprintln!("ffmpeg missing, skipping");
        return;
    }
    let dir = common::scratch_dir("hdr10plus");
    let Some(path) = common::hdr10_plus_mkv(&dir) else {
        common::fixture_failed("an HDR test file could not be made with ffmpeg and libx265");
        return;
    };
    let mut d = open(&path);
    assert!(d.colour().unwrap().dynamic.is_none());
    let mut seen = 0;
    while let Some(frame) = d.decode_next().unwrap() {
        let _ = frame;
        let dynamic = d.colour().unwrap().dynamic;
        let h = dynamic.expect("every frame carries the SEI");
        assert_eq!(h.application_version, 1);
        assert_eq!(h.targeted_peak_nits, 1000.0);
        assert!((h.average_maxrgb - 123.4).abs() < 0.01);
        assert_eq!(h.percentiles.len(), 2);
        assert_eq!(h.bezier_anchors.len(), 2);
        seen += 1;
    }
    assert_eq!(seen, 10);
    let plain = common::dolby_vision_mp4(&dir, 8, 1, false).unwrap();
    let mut d = open(&plain);
    d.decode_next().unwrap().unwrap();
    assert!(d.colour().unwrap().dynamic.is_none());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn hdr10_plus_metadata_does_not_outlive_the_frames_that_carry_it() {
    if !common::ffmpeg_available() {
        eprintln!("ffmpeg missing, skipping");
        return;
    }
    let dir = common::scratch_dir("hdr10plus-stale");
    let Some(path) = common::hdr10_plus_mkv_tagging(&dir, 3) else {
        common::fixture_failed("an HDR10+ HEVC file from libx265");
        return;
    };
    let mut d = open(&path);
    let mut tagged = Vec::new();
    while d.decode_next().unwrap().is_some() {
        tagged.push(d.colour().unwrap().dynamic.is_some());
    }
    assert_eq!(tagged.len(), 10);
    assert_eq!(&tagged[..3], &[true, true, true]);
    assert!(tagged[3..].iter().all(|t| !t), "{tagged:?}");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn hdr10_stream_reports_colour_info_after_the_first_frame() {
    if !common::ffmpeg_available() {
        eprintln!("ffmpeg missing, skipping");
        return;
    }
    let dir = common::scratch_dir("hdr10-colour");
    let path = dir.join("hdr10.mkv");
    let ok = std::process::Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i"])
        .arg("testsrc=s=128x64:r=10:d=1")
        .args(["-c:v", "libx265", "-pix_fmt", "yuv420p10le", "-x265-params"])
        .arg("log-level=none:hdr10=1:master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,50):max-cll=1000,400:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc")
        .arg(&path)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !ok {
        eprintln!("no libx265, skipping");
        return;
    }
    let mut d = open(&path);
    let before = d.colour().expect("video stream");
    assert_eq!(before.transfer, Transfer::Pq);
    assert_eq!(before.primaries, Primaries::Bt2020);
    assert_eq!(before.matrix, Matrix::Bt2020NonConstant);
    assert_eq!(before.bit_depth, 10);
    d.decode_next().unwrap().unwrap();
    let after = d.colour().expect("video stream");
    let m = after.mastering.expect("mastering display from the frame");
    assert!((m.max_nits - 1000.0).abs() < 0.01, "{}", m.max_nits);
    assert!((m.min_nits - 0.005).abs() < 1e-4);
    assert!((m.red.0 - 0.68).abs() < 1e-4);
    let c = after.content_light.expect("content light from the frame");
    assert_eq!((c.max_cll, c.max_fall), (1000, 400));
    assert!(after.dolby_vision.is_none());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn ten_bit_hevc_is_delivered_without_scaling_to_rgba() {
    if !common::ffmpeg_available() {
        eprintln!("ffmpeg missing, skipping");
        return;
    }
    let dir = common::scratch_dir("ten-bit");
    let path = dir.join("ramp10.mkv");
    let status = std::process::Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
        ])
        .arg("gradients=s=128x64:r=10:d=1:c0=black:c1=white:x0=0:y0=0:x1=128:y1=0:nb_colors=2")
        .args(["-c:v", "libx265", "-pix_fmt", "yuv420p10le"])
        .args(["-x265-params", "log-level=none:lossless=1"])
        .args(["-color_primaries", "bt2020", "-color_trc", "smpte2084"])
        .args(["-colorspace", "bt2020nc"])
        .arg(&path)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !status {
        eprintln!("no libx265, skipping");
        return;
    }
    let mut d = open(&path);
    let first = d.decode_next().unwrap().unwrap();
    let cpu = first.frame.as_cpu().unwrap();
    assert_eq!(cpu.format, PixelFormat::Yuv420p10);
    assert_eq!(cpu.planes.len(), 3);
    assert_eq!(cpu.planes[0].stride, 128 * 2);
    assert_eq!(cpu.planes[0].data.len(), 128 * 64 * 2);
    let luma: Vec<u16> = cpu.planes[0]
        .data
        .chunks(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    assert!(luma.iter().all(|v| *v <= 1023));
    assert!(
        luma.iter().any(|v| *v > 255),
        "samples were reduced to 8 bit"
    );
    let distinct: std::collections::BTreeSet<u16> = luma.iter().copied().collect();
    assert!(
        distinct.iter().any(|v| v % 4 != 0),
        "codes are multiples of 4, so the low bits were dropped"
    );
    std::fs::remove_dir_all(&dir).ok();
}
