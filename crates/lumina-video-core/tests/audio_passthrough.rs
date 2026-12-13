#![cfg(all(
    feature = "ffmpeg",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use lumina_video_core::audio_decoder::AudioDecoder;
use lumina_video_core::audio_passthrough::{
    plan_audio, AudioOutputCaps, AudioPlan, BitstreamCodec, BitstreamReader, Carrier,
    ChannelLayout, Iec61937Packer, PassthroughError, PassthroughPlayer, PassthroughSink, Pump,
    SinkError,
};
use lumina_video_core::media_backend::default_providers;

#[derive(Default)]
struct FakeSink {
    carriers: Vec<Carrier>,
    bytes: Vec<u8>,
    writes: Vec<usize>,
    open: bool,
}

impl PassthroughSink for FakeSink {
    fn open(&mut self, carrier: Carrier) -> Result<(), SinkError> {
        self.carriers.push(carrier);
        self.open = true;
        Ok(())
    }

    fn write(&mut self, bytes: &[u8]) -> Result<(), SinkError> {
        assert!(self.open, "write to a closed sink");
        let frame = usize::from(self.carriers.last().unwrap().channels) * 2;
        assert_eq!(bytes.len() % frame, 0, "write is not whole carrier frames");
        self.bytes.extend_from_slice(bytes);
        self.writes.push(bytes.len());
        Ok(())
    }

    fn close(&mut self) {
        self.open = false;
    }
}

fn receiver() -> AudioOutputCaps {
    AudioOutputCaps {
        pcm_layouts: vec![
            ChannelLayout::Stereo,
            ChannelLayout::Surround51,
            ChannelLayout::Surround71,
        ],
        pcm_rates: vec![48_000],
        passthrough: vec![
            BitstreamCodec::Ac3,
            BitstreamCodec::Eac3,
            BitstreamCodec::Dts,
            BitstreamCodec::DtsHd,
            BitstreamCodec::TrueHd,
        ],
        max_carrier_rate: 192_000,
        hbr: true,
    }
}

fn encode(dir: &Path, name: &str, args: &[&str]) -> PathBuf {
    let out = dir.join(name);
    let ok = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "lavfi", "-i", "sine=f=440:r=48000:d=1"])
        .args(["-f", "lavfi", "-i", "sine=f=660:r=48000:d=1"])
        .args(args)
        .args(["-strict", "-2"])
        .arg(&out)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    assert!(ok, "ffmpeg could not make {out:?}");
    out
}

fn single(dir: &Path, codec: &str, container: &str) -> PathBuf {
    encode(
        dir,
        &format!("{codec}.{container}"),
        &["-map", "0:a", "-ac", "6", "-c:a", codec],
    )
}

fn reference_spdif(input: &Path, extra: &[&str]) -> Vec<u8> {
    let out = input.with_extension("spdif");
    let ok = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y", "-i"])
        .arg(input)
        .args(["-map", "0:a:0", "-c", "copy", "-f", "spdif"])
        .args(extra)
        .arg(&out)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    assert!(ok, "ffmpeg spdif muxer failed for {input:?}");
    std::fs::read(out).unwrap()
}

fn reader(path: &Path) -> BitstreamReader {
    let providers = default_providers().expect("ffmpeg backend");
    BitstreamReader::open(path.to_str().unwrap(), &providers, true).expect("open")
}

fn play_all(path: &Path) -> (PassthroughPlayer<FakeSink>, FakeSink) {
    let mut player =
        PassthroughPlayer::open(reader(path), &receiver(), FakeSink::default()).expect("plan");
    while player.pump().unwrap() == Pump::Wrote {}
    let sink = FakeSink {
        carriers: player.sink().carriers.clone(),
        bytes: player.sink().bytes.clone(),
        writes: player.sink().writes.clone(),
        open: player.sink().open,
    };
    (player, sink)
}

fn assert_same_bursts(mine: &[u8], reference: &[u8]) {
    if let Some(at) = mine.iter().zip(reference).position(|(a, b)| a != b) {
        panic!("first differing byte at {at} of {}", mine.len());
    }
    assert_eq!(mine.len(), reference.len(), "burst stream length");
}

fn ffmpeg_has_encoder(name: &str) -> bool {
    Command::new("ffmpeg")
        .args(["-hide_banner", "-encoders"])
        .output()
        .map(|o| {
            String::from_utf8_lossy(&o.stdout)
                .lines()
                .any(|l| l.split_whitespace().nth(1) == Some(name))
        })
        .unwrap_or(false)
}

fn bitstream_case(codec: &str, container: &str, want: BitstreamCodec, carrier: Carrier) {
    if !common::ffmpeg_available() || !ffmpeg_has_encoder(codec) {
        return;
    }
    let dir = common::scratch_dir(&format!("pt-{codec}-{container}"));
    let file = single(&dir, codec, container);
    let (player, sink) = play_all(&file);
    assert_eq!(player.codec(), want);
    assert_eq!(sink.carriers, vec![carrier]);
    assert_same_bursts(&sink.bytes, &reference_spdif(&file, &[]));
    let played = player.position().unwrap();
    assert!(
        played >= Duration::from_millis(990) && played <= Duration::from_millis(1_100),
        "{played:?}"
    );
}

const STEREO_48K: Carrier = Carrier {
    sample_rate: 48_000,
    channels: 2,
};
const STEREO_192K: Carrier = Carrier {
    sample_rate: 192_000,
    channels: 2,
};
const HBR: Carrier = Carrier {
    sample_rate: 192_000,
    channels: 8,
};

#[test]
fn ac3_in_matroska_matches_the_reference_bursts() {
    bitstream_case("ac3", "mkv", BitstreamCodec::Ac3, STEREO_48K);
}

#[test]
fn ac3_in_mp4_matches_the_reference_bursts() {
    bitstream_case("ac3", "mp4", BitstreamCodec::Ac3, STEREO_48K);
}

#[test]
fn eac3_in_matroska_matches_the_reference_bursts() {
    bitstream_case("eac3", "mkv", BitstreamCodec::Eac3, STEREO_192K);
}

#[test]
fn eac3_in_mp4_matches_the_reference_bursts() {
    bitstream_case("eac3", "mp4", BitstreamCodec::Eac3, STEREO_192K);
}

#[test]
fn dts_in_matroska_matches_the_reference_bursts() {
    bitstream_case("dca", "mkv", BitstreamCodec::Dts, STEREO_48K);
}

#[test]
fn truehd_in_matroska_matches_the_reference_mat_bursts() {
    if !common::ffmpeg_available() || !ffmpeg_has_encoder("truehd") {
        return;
    }
    let dir = common::scratch_dir("pt-truehd");
    let file = single(&dir, "truehd", "mkv");
    let (player, sink) = play_all(&file);
    assert_eq!(player.codec(), BitstreamCodec::TrueHd);
    assert_eq!(sink.carriers, vec![HBR]);
    let mut units = 0;
    let mut r = reader(&file);
    while let Some(frame) = r.read().unwrap() {
        let mut rest = frame.data();
        while rest.len() >= 2 {
            let len = ((usize::from(rest[0] & 0x0f) << 8) | usize::from(rest[1])) * 2;
            rest = &rest[len.min(rest.len())..];
            units += 1;
        }
    }
    assert_eq!(units % 24, 0);
    assert_eq!(sink.bytes.len(), units / 24 * 61_440);
    let reference = reference_spdif(&file, &[]);
    assert_eq!(reference.len() + 61_440, sink.bytes.len());
    assert_same_bursts(&sink.bytes[..reference.len()], &reference);
    let last = &sink.bytes[reference.len()..];
    assert_eq!(&last[..8], &reference[..8]);
}

#[test]
fn dts_frames_as_dts_hd_match_the_reference_hd_bursts() {
    if !common::ffmpeg_available() || !ffmpeg_has_encoder("dca") {
        return;
    }
    let dir = common::scratch_dir("pt-dtshd");
    let file = single(&dir, "dca", "mkv");
    let mut r = reader(&file);
    let mut packer = Iec61937Packer::new(BitstreamCodec::DtsHd, 48_000).unwrap();
    let mut out = Vec::new();
    while let Some(frame) = r.read().unwrap() {
        packer.push(frame.data(), &mut out).unwrap();
    }
    assert_same_bursts(
        &out,
        &reference_spdif(
            &file,
            &["-dtshd_rate", "768000", "-dtshd_fallback_time", "-1"],
        ),
    );
}

#[test]
fn a_sink_without_passthrough_is_refused_and_gets_pcm() {
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("pt-refuse");
    let file = single(&dir, "ac3", "mkv");
    let caps = AudioOutputCaps::default();
    match PassthroughPlayer::open(reader(&file), &caps, FakeSink::default()) {
        Err(PassthroughError::NotPassthrough(AudioPlan::Pcm { layout, .. })) => {
            assert_eq!(layout, ChannelLayout::Stereo)
        }
        Err(e) => panic!("{e}"),
        Ok(_) => panic!("passthrough to a stereo only sink"),
    }
}

fn is_pause_burst(burst: &[u8]) -> bool {
    burst.get(..6) == Some(&[0x72, 0xf8, 0x1f, 0x4e, 0x03, 0x00][..])
}

#[test]
fn a_seek_sends_pause_bursts_then_data_from_the_new_position() {
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("pt-seek");
    let file = single(&dir, "ac3", "mkv");
    let mut player =
        PassthroughPlayer::open(reader(&file), &receiver(), FakeSink::default()).unwrap();
    for _ in 0..5 {
        player.pump().unwrap();
    }
    let before = player.sink().bytes.len();
    player.seek(Duration::from_millis(500)).unwrap();
    let pause = player.sink().bytes[before..].to_vec();
    assert!(pause.len() >= 1536 * 4, "pause shorter than 32 ms");
    assert!(pause.chunks(12).all(is_pause_burst));
    assert_eq!(player.position(), None);
    player.pump().unwrap();
    let resumed = player.position().unwrap();
    assert!(
        resumed >= Duration::from_millis(450) && resumed <= Duration::from_millis(520),
        "{resumed:?}"
    );
    let data = &player.sink().bytes[before + pause.len()..];
    assert_eq!(&data[4..6], &[0x01, 0x00]);
}

#[test]
fn muting_writes_pause_bursts_of_the_same_length() {
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("pt-mute");
    let file = single(&dir, "ac3", "mkv");
    let mut player =
        PassthroughPlayer::open(reader(&file), &receiver(), FakeSink::default()).unwrap();
    player.pump().unwrap();
    let first = player.sink().bytes.len();
    player.set_muted(true);
    player.pump().unwrap();
    let muted = &player.sink().bytes[first..];
    assert_eq!(muted.len(), first);
    assert!(muted.chunks(12).all(is_pause_burst));
}

#[test]
fn a_track_change_to_another_carrier_reopens_the_sink() {
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("pt-switch");
    let file = encode(
        &dir,
        "two.mkv",
        &[
            "-map", "0:a", "-map", "1:a", "-ac", "6", "-c:a:0", "ac3", "-c:a:1", "eac3",
        ],
    );
    let caps = receiver();
    let mut player = PassthroughPlayer::open(reader(&file), &caps, FakeSink::default()).unwrap();
    for _ in 0..10 {
        player.pump().unwrap();
    }
    let plan = player.select_track(1, &caps).unwrap();
    assert_eq!(
        plan,
        AudioPlan::Passthrough {
            codec: BitstreamCodec::Eac3,
            carrier: STEREO_192K
        }
    );
    assert_eq!(player.sink().carriers, vec![STEREO_48K, STEREO_192K]);
    let after = player.sink().bytes.len();
    while player.pump().unwrap() == Pump::Wrote {}
    let tail = &player.sink().bytes[after..];
    assert_eq!(&tail[4..6], &[21, 0]);
    let resumed = player.position().unwrap();
    assert!(resumed >= Duration::from_millis(900), "{resumed:?}");
}

#[test]
fn a_track_change_to_a_codec_the_sink_refuses_closes_it_for_pcm() {
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("pt-switch-pcm");
    let file = encode(
        &dir,
        "two.mkv",
        &[
            "-map", "0:a", "-map", "1:a", "-ac", "6", "-c:a:0", "ac3", "-c:a:1", "eac3",
        ],
    );
    let caps = AudioOutputCaps {
        passthrough: vec![BitstreamCodec::Ac3],
        ..receiver()
    };
    let mut player = PassthroughPlayer::open(reader(&file), &caps, FakeSink::default()).unwrap();
    player.pump().unwrap();
    let plan = player.select_track(1, &caps).unwrap();
    assert_eq!(
        plan,
        AudioPlan::Pcm {
            layout: ChannelLayout::Surround51,
            sample_rate: 48_000
        }
    );
    assert!(!player.sink().open);
}

#[derive(Clone, Default)]
struct SharedSink(std::sync::Arc<std::sync::Mutex<FakeSink>>);

impl PassthroughSink for SharedSink {
    fn open(&mut self, carrier: Carrier) -> Result<(), SinkError> {
        self.0.lock().unwrap().open(carrier)
    }

    fn write(&mut self, bytes: &[u8]) -> Result<(), SinkError> {
        self.0.lock().unwrap().write(bytes)
    }

    fn close(&mut self) {
        self.0.lock().unwrap().close()
    }
}

#[cfg(any(
    all(target_os = "linux", feature = "device-audio"),
    target_os = "macos",
    target_os = "windows"
))]
#[test]
fn the_audio_thread_sends_bursts_and_drives_the_clock_in_passthrough() {
    use lumina_video_core::audio_passthrough::PassthroughOutput;
    use lumina_video_core::frame_queue::AudioThread;
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("pt-thread");
    let file = single(&dir, "ac3", "mkv");
    let sink = SharedSink::default();
    let thread = AudioThread::with_passthrough(
        file.to_str().unwrap(),
        None,
        None,
        receiver(),
        Some(PassthroughOutput {
            sink: Box::new(sink.clone()),
            lip_sync_offset: Duration::ZERO,
        }),
        lumina_video_core::audio_buffer::AudioBufferPolicy::default(),
    )
    .unwrap();
    let handle = thread.handle();
    let wait = |what: &dyn Fn() -> bool| {
        let start = std::time::Instant::now();
        while !what() && start.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(10));
        }
    };
    wait(&|| !handle.volume_applies());
    assert!(!handle.volume_applies(), "passthrough did not start");
    wait(&|| !sink.0.lock().unwrap().bytes.is_empty());
    let idle = sink.0.lock().unwrap().bytes.clone();
    assert!(!idle.is_empty() && idle.chunks(12).all(is_pause_burst));
    assert_eq!(handle.position(), Duration::ZERO);

    handle.enable_playback_epoch();
    thread.play();
    wait(&|| handle.position() >= Duration::from_millis(300));
    let at = handle.position();
    assert!(at >= Duration::from_millis(300), "{at:?}");
    assert!(at <= Duration::from_millis(1_100), "{at:?}");
    let bytes = sink.0.lock().unwrap().bytes.clone();
    let data_bursts = bytes
        .chunks(1536 * 4)
        .filter(|b| b.get(4..6) == Some(&[0x01, 0x00][..]))
        .count();
    assert!(data_bursts > 5, "{data_bursts} AC-3 bursts");
    drop(thread);
    assert!(!sink.0.lock().unwrap().open);
}

#[test]
fn a_speed_change_after_a_paused_seek_resumes_pcm_at_the_seek_target() {
    use lumina_video_core::audio::AudioHandle;
    use lumina_video_core::audio_passthrough::{
        PassthroughExit, PassthroughOutput, PassthroughThread,
    };
    use lumina_video_core::frame_queue::DecodeCommand;
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("pt-paused-seek");
    let file = single(&dir, "ac3", "mkv");
    let providers = default_providers().expect("providers");
    let handle = AudioHandle::new();
    let (tx, rx) = crossbeam_channel::unbounded();
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let caps = receiver();
    tx.send(DecodeCommand::Seek(Duration::from_millis(600)))
        .unwrap();
    tx.send(DecodeCommand::SetSpeed(1.5)).unwrap();
    let exit = PassthroughThread {
        url: file.to_str().unwrap(),
        providers: &providers,
        caps: &caps,
        handle: &handle,
        commands: &rx,
        stop: &stop,
    }
    .run(PassthroughOutput {
        sink: Box::new(SharedSink::default()),
        lip_sync_offset: Duration::ZERO,
    });
    assert_eq!(
        exit,
        PassthroughExit::Pcm {
            track: None,
            position: Duration::from_millis(600),
            speed: 1.5,
            playing: false,
        }
    );
}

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
    let frames = (data.len() / 6) as i64;
    assert!((frames - 48_000).abs() < 1_200, "{frames} frames");
}

#[test]
fn a_track_change_keeps_six_channel_output() {
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("pcm-51-switch");
    let file = levels_file(&dir, "5.1", 6);
    let mut a = AudioDecoder::new(file.to_str().unwrap(), 48_000).unwrap();
    a.set_output_channels(6);
    a.select_track(0)
        .expect("a 5.1 track change keeps the 5.1 output");
    assert_eq!(a.decode_next().unwrap().unwrap().channels, 6);
}

#[test]
fn the_resampler_tail_of_a_six_channel_decode_is_not_dropped() {
    if !common::ffmpeg_available() {
        return;
    }
    let dir = common::scratch_dir("pcm-51-tail");
    let file = levels_file(&dir, "5.1", 6);
    let frames = |channels: u16| {
        let mut a = AudioDecoder::new(file.to_str().unwrap(), 44_100).unwrap();
        a.set_output_channels(channels);
        let mut frames = 0;
        while let Some(s) = a.decode_next().unwrap() {
            assert_eq!(s.channels, channels);
            frames += s.data.len() / usize::from(channels);
        }
        frames
    };
    assert_eq!(frames(6), frames(2));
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
