use std::env;
use std::time::{Duration, Instant};

use lumina_video_core::audio_decoder::FfmpegAudioDecoder as FfmpegAudio;
use lumina_video_core::rust_audio::RustAudioDecoder;
use lumina_video_core::video::VideoDecoderBackend;
use lumina_video_core::video_decoder::FfmpegDecoder;

#[repr(C)]
struct Timespec {
    sec: i64,
    nsec: i64,
}

extern "C" {
    fn clock_gettime(clock: u32, ts: *mut Timespec) -> i32;
}

fn cpu_seconds() -> f64 {
    let mut ts = Timespec { sec: 0, nsec: 0 };
    unsafe { clock_gettime(12, &mut ts) };
    ts.sec as f64 + ts.nsec as f64 / 1e9
}

fn emit(metric: &str, value: f64, unit: &str) {
    println!("RESULT {metric} {value:.4} {unit}");
}

fn open_video(rust: bool, path: &str) -> Box<dyn VideoDecoderBackend + Send> {
    if rust {
        lumina_video_core::matroska_route::open_matroska_video(path).expect("rust video open")
    } else {
        Box::new(FfmpegDecoder::new(path).expect("ffmpeg video open"))
    }
}

enum Audio {
    Rust(Box<RustAudioDecoder>),
    Ffmpeg(Box<FfmpegAudio>),
}

impl Audio {
    fn open(rust: bool, path: &str) -> Self {
        if rust {
            Audio::Rust(Box::new(
                RustAudioDecoder::new(path, 48_000).expect("rust audio"),
            ))
        } else {
            Audio::Ffmpeg(Box::new(
                FfmpegAudio::new(path, 48_000).expect("ffmpeg audio"),
            ))
        }
    }

    fn next(&mut self) -> Option<usize> {
        match self {
            Audio::Rust(d) => d.decode_next().ok().flatten().map(|s| s.data.len() / 2),
            Audio::Ffmpeg(d) => d.decode_next().ok().flatten().map(|s| s.data.len() / 2),
        }
    }

    fn next_samples(&mut self) -> Option<Vec<f32>> {
        match self {
            Audio::Rust(d) => d.decode_next().ok().flatten().map(|s| s.data),
            Audio::Ffmpeg(d) => d.decode_next().ok().flatten().map(|s| s.data),
        }
    }

    fn seek(&mut self, p: Duration) {
        match self {
            Audio::Rust(d) => d.seek(p).expect("seek"),
            Audio::Ffmpeg(d) => d.seek(p).expect("seek"),
        }
    }
}

fn first_frame(rust: bool, path: &str) {
    let t = Instant::now();
    let mut d = open_video(rust, path);
    let open = t.elapsed();
    while d.decode_next().expect("decode").is_none() {}
    emit("first_frame_ms", t.elapsed().as_secs_f64() * 1e3, "ms");
    emit("open_ms", open.as_secs_f64() * 1e3, "ms");
}

fn audio_cpu(rust: bool, path: &str) {
    let mut a = Audio::open(rust, path);
    let cpu0 = cpu_seconds();
    let mut frames = 0usize;
    while let Some(n) = a.next() {
        frames += n;
    }
    let cpu = cpu_seconds() - cpu0;
    let seconds = frames as f64 / 48_000.0;
    emit("audio_seconds", seconds, "s");
    emit("audio_cpu_ms_per_s", cpu * 1e3 / seconds.max(1e-9), "ms/s");
}

fn demux(rust: bool, path: &str) {
    let bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0) as f64;
    let t = Instant::now();
    let mut packets = 0u64;
    if rust {
        let mut f = lumina_video_core::mkv::open(path).expect("open");
        let mut frame = matroska_demuxer::Frame::default();
        while f.next_frame(&mut frame).expect("read") {
            packets += 1;
        }
    } else {
        let mut input = ffmpeg_next::format::input(&path).expect("open");
        for _ in input.packets() {
            packets += 1;
        }
    }
    let secs = t.elapsed().as_secs_f64();
    emit("demux_mb_per_s", bytes / 1e6 / secs, "MB/s");
    emit("demux_packets", packets as f64, "n");
}

fn seek(rust: bool, path: &str) {
    let mut d = open_video(rust, path);
    while d.decode_next().expect("decode").is_none() {}
    let targets = [41.0, 12.5, 55.0, 27.3, 3.2, 48.8, 20.1, 33.3];
    let mut samples = Vec::new();
    for s in targets {
        let t = Instant::now();
        d.seek(Duration::from_secs_f64(s)).expect("seek");
        while d.decode_next().expect("decode").is_none() {}
        samples.push(t.elapsed().as_secs_f64() * 1e3);
    }
    samples.sort_by(f64::total_cmp);
    emit("seek_ms_median", samples[samples.len() / 2], "ms");
    let mut a = Audio::open(rust, path);
    let mut audio = Vec::new();
    for s in targets {
        let t = Instant::now();
        a.seek(Duration::from_secs_f64(s));
        while a.next() == Some(0) {}
        audio.push(t.elapsed().as_secs_f64() * 1e3);
    }
    audio.sort_by(f64::total_cmp);
    emit("audio_seek_ms_median", audio[audio.len() / 2], "ms");
}

fn decode_rate(rust: bool, path: &str) {
    let mut d = open_video(rust, path);
    let cpu0 = cpu_seconds();
    let t = Instant::now();
    let mut n = 0u64;
    while let Some(_frame) = d.decode_next().expect("decode") {
        n += 1;
    }
    let secs = t.elapsed().as_secs_f64();
    emit("decode_fps", n as f64 / secs, "fps");
    emit(
        "decode_cpu_s_per_frame_ms",
        (cpu_seconds() - cpu0) * 1e3 / n.max(1) as f64,
        "ms",
    );
}

fn output_run(rust: bool, path: &str, seconds: f64) {
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    use lumina_video_core::audio::{AudioHandle, AudioPlayer};
    use lumina_video_core::audio_ring_buffer::RingBufferConfig;

    let device_rate = AudioPlayer::query_device_sample_rate().expect("device rate");
    let (min_buf, max_buf) = {
        let host = cpal::default_host();
        let device = host.default_output_device().expect("device");
        let cfg = device.default_output_config().expect("config");
        match cfg.buffer_size() {
            cpal::SupportedBufferSize::Range { min, max } => (*min, *max),
            cpal::SupportedBufferSize::Unknown => (0, 0),
        }
    };
    let period_frames = {
        let host = cpal::default_host();
        let device = host.default_output_device().expect("device");
        let cfg = device.default_output_config().expect("config");
        let stream_cfg = cpal::StreamConfig {
            channels: cfg.channels(),
            sample_rate: cfg.sample_rate(),
            buffer_size: cpal::BufferSize::Default,
        };
        let sizes = std::sync::Arc::new(std::sync::Mutex::new(Vec::<usize>::new()));
        let sink = std::sync::Arc::clone(&sizes);
        let ch = cfg.channels() as usize;
        let stream = device
            .build_output_stream(
                &stream_cfg,
                move |data: &mut [f32], _| {
                    data.fill(0.0);
                    if let Ok(mut s) = sink.lock() {
                        s.push(data.len() / ch.max(1));
                    }
                },
                |_| {},
                None,
            )
            .expect("probe stream");
        stream.play().expect("probe play");
        std::thread::sleep(Duration::from_millis(500));
        drop(stream);
        let mut v = sizes.lock().map(|s| s.clone()).unwrap_or_default();
        v.sort_unstable();
        v.get(v.len() / 2).copied().unwrap_or(512)
    };
    let period = Duration::from_secs_f64(period_frames as f64 / device_rate as f64);
    emit("device_rate", device_rate as f64, "Hz");
    emit("device_period_frames", period_frames as f64, "frames");
    emit("device_period_ms", period.as_secs_f64() * 1e3, "ms");
    emit("device_period_min_frames", min_buf as f64, "frames");
    emit("device_period_max_frames", max_buf as f64, "frames");

    let handle = AudioHandle::new();
    handle.set_available(true);
    handle.set_audio_format(device_rate, 2);
    let (mut player, producer) = AudioPlayer::new_ring_buffer(
        RingBufferConfig::for_vod(device_rate, 2),
        Some(handle.clone()),
        None,
    )
    .expect("player");
    handle.start_playback_epoch();
    player.play();

    let mut a = Audio::open(rust, path);
    let cpu0 = cpu_seconds();
    let start = Instant::now();
    let mut decode_times: Vec<f64> = Vec::new();
    let mut produced_frames = 0u64;
    let mut worst_gap = Duration::ZERO;
    let mut last_write = Instant::now();
    while start.elapsed().as_secs_f64() < seconds {
        let t = Instant::now();
        let Some(samples) = a.next_samples() else {
            a.seek(Duration::ZERO);
            continue;
        };
        let dt = t.elapsed();
        decode_times.push(dt.as_secs_f64());
        produced_frames += (samples.len() / 2) as u64;
        producer.write(&samples);
        worst_gap = worst_gap.max(last_write.elapsed());
        last_write = Instant::now();
        let fill = producer.fill_level();
        let cap = producer.capacity();
        if fill > cap / 2 {
            std::thread::sleep(Duration::from_millis(20));
        } else if fill > cap / 4 {
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    let wall = start.elapsed().as_secs_f64();
    let cpu = cpu_seconds() - cpu0;
    let metrics = producer.metrics();
    decode_times.sort_by(f64::total_cmp);
    let median = decode_times[decode_times.len() / 2];
    let worst = decode_times.last().copied().unwrap_or(0.0);
    let chunk_frames = produced_frames as f64 / decode_times.len().max(1) as f64;
    let periods_per_chunk = chunk_frames / period_frames as f64;
    emit("underruns", metrics.stall_count as f64, "n");
    emit("overflows", metrics.overflow_count as f64, "n");
    emit("output_wall_s", wall, "s");
    emit("output_cpu_percent", cpu / wall * 100.0, "%");
    emit("chunk_frames", chunk_frames, "frames");
    emit(
        "decode_per_period_median",
        median / periods_per_chunk / period.as_secs_f64(),
        "x period",
    );
    emit(
        "decode_per_period_worst",
        worst / periods_per_chunk / period.as_secs_f64(),
        "x period",
    );
    emit("worst_producer_gap_ms", worst_gap.as_secs_f64() * 1e3, "ms");
    drop(player);
}

fn seek_periods(rust: bool, path: &str) {
    let device_rate =
        lumina_video_core::audio::AudioPlayer::query_device_sample_rate().unwrap_or(48_000);
    let mut a = Audio::open(rust, path);
    let targets = [41.0, 12.5, 55.0, 27.3, 3.2, 48.8, 20.1, 33.3];
    let mut samples = Vec::new();
    for s in targets {
        let t = Instant::now();
        a.seek(Duration::from_secs_f64(s));
        let mut produced = 0usize;
        while produced < 1 {
            produced = a.next().unwrap_or(0);
        }
        samples.push(t.elapsed().as_secs_f64());
    }
    samples.sort_by(f64::total_cmp);
    let median = samples[samples.len() / 2];
    emit("seek_to_first_buffer_ms", median * 1e3, "ms");
    emit("seek_to_first_buffer_device_rate", device_rate as f64, "Hz");
}

fn play(rust: bool, path: &str, seconds: f64) {
    let mut d = open_video(rust, path);
    let start = Instant::now();
    let mut first_pts: Option<Duration> = None;
    let mut late = 0u64;
    let mut backwards = 0u64;
    let mut last_pts = Duration::ZERO;
    let mut total = 0u64;
    let mut worst = 0.0f64;
    let cpu0 = cpu_seconds();
    loop {
        let Some(frame) = d.decode_next().expect("decode") else {
            break;
        };
        let base = *first_pts.get_or_insert(frame.pts);
        if frame.pts < last_pts {
            backwards += 1;
        }
        last_pts = frame.pts;
        let due = frame.pts.saturating_sub(base);
        if due.as_secs_f64() > seconds {
            break;
        }
        let now = start.elapsed();
        total += 1;
        if now > due + Duration::from_millis(33) {
            late += 1;
            worst = worst.max((now - due).as_secs_f64() * 1e3);
        } else if due > now {
            std::thread::sleep(due - now);
        }
    }
    emit("play_frames", total as f64, "n");
    emit("play_dropped", late as f64, "n");
    emit("play_backwards", backwards as f64, "n");
    emit("play_worst_late_ms", worst, "ms");
    emit(
        "play_cpu_percent",
        (cpu_seconds() - cpu0) / start.elapsed().as_secs_f64() * 100.0,
        "%",
    );
}

pub fn run() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: ffmpeg_gate <ffmpeg|rust> <metric> <file> [seconds]");
        std::process::exit(2);
    }
    let rust = args[1] == "rust";
    let path = &args[3];
    match args[2].as_str() {
        "first" => first_frame(rust, path),
        "audio" => audio_cpu(rust, path),
        "demux" => demux(rust, path),
        "seek" => seek(rust, path),
        "output" => output_run(
            rust,
            path,
            args.get(4).and_then(|s| s.parse().ok()).unwrap_or(60.0),
        ),
        "seekperiod" => seek_periods(rust, path),
        "decode" => decode_rate(rust, path),
        "play" => play(
            rust,
            path,
            args.get(4).and_then(|s| s.parse().ok()).unwrap_or(60.0),
        ),
        other => {
            eprintln!("unknown metric {other}");
            std::process::exit(2);
        }
    }
}
