use std::time::{Duration, Instant};

use lumina_video_core::gpu_video::VideoRenderer;
use lumina_video_core::hwmedia_video::HwmediaDecoder;
use lumina_video_core::linux_video::ZeroCopyGStreamerDecoder;
use lumina_video_core::video::{DecodedFrame, VideoDecoderBackend};

const TARGET: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const MAX_FRAMES: usize = 240;
const GPU1_BUS: &str = "0000:21:00.0";

fn stats(samples: &[Duration]) -> String {
    if samples.is_empty() {
        return "0,0,0".into();
    }
    let mut ms: Vec<f64> = samples.iter().map(|d| d.as_secs_f64() * 1e3).collect();
    ms.sort_by(|a, b| a.total_cmp(b));
    let mean = ms.iter().sum::<f64>() / ms.len() as f64;
    let at = |q: f64| ms[((ms.len() - 1) as f64 * q).round() as usize];
    format!("{mean:.3},{:.3},{:.3}", at(0.5), at(0.99))
}

fn cpu_seconds() -> f64 {
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
    let tv = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 / 1e6;
    tv(usage.ru_utime) + tv(usage.ru_stime)
}

fn gpu_device() -> (wgpu::Device, wgpu::Queue, String) {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN));
    let adapter = adapters
        .into_iter()
        .find(|a| {
            a.get_info()
                .device_pci_bus_id
                .eq_ignore_ascii_case(GPU1_BUS)
        })
        .expect("GPU1 adapter");
    let name = adapter.get_info().name;
    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
            .expect("device");
    (device, queue, name)
}

fn run(route: &str, url: &str, device: &wgpu::Device, queue: &wgpu::Queue) {
    let renderer = VideoRenderer::new(device, TARGET).expect("renderer");
    let mut gst: Option<ZeroCopyGStreamerDecoder> = None;
    let mut hw: Option<HwmediaDecoder> = None;
    let (dec, mode): (&mut dyn VideoDecoderBackend, String) = match route {
        "hwmedia" => {
            let mut d = HwmediaDecoder::open(url).expect("hwmedia open");
            d.record_timings();
            (hw.insert(d), "nvdec-cpu-nv12".into())
        }
        _ => {
            let uri = format!("file://{url}");
            let d = ZeroCopyGStreamerDecoder::new(&uri).expect("gst open");
            let mode = format!("{:?}", d.mode());
            d.set_unsynced();
            (gst.insert(d), mode)
        }
    };
    let mut decode = Vec::new();
    let mut deep_clone = Vec::new();
    let mut import = Vec::new();
    let mut texture = None;
    let mut order_breaks = 0usize;
    let cpu0 = cpu_seconds();
    let wall = Instant::now();
    let mut frames = 0usize;
    let mut last_pts = Duration::ZERO;
    let mut bytes = 0usize;
    let mut misses = 0;
    dec.resume().expect("resume");
    while frames < MAX_FRAMES {
        let t = Instant::now();
        let Some(frame) = dec.decode_next().expect("decode") else {
            misses += 1;
            if dec.is_eof() || misses > 50 {
                break;
            }
            continue;
        };
        decode.push(t.elapsed());
        order_breaks += usize::from(frames > 0 && frame.pts <= last_pts);
        last_pts = frame.pts;
        if let DecodedFrame::Cpu(cpu) = &frame.frame {
            let t = Instant::now();
            let copy: Vec<_> = cpu.planes.iter().cloned().collect();
            bytes = copy.iter().map(|p| p.data.len()).sum();
            std::hint::black_box(&copy);
            deep_clone.push(t.elapsed());
        }
        let t = Instant::now();
        let tex = renderer
            .import_frame(device, queue, &frame.frame, texture.take())
            .expect("import");
        queue.submit([]);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        import.push(t.elapsed());
        texture = Some(tex);
        frames += 1;
    }
    let wall_s = wall.elapsed().as_secs_f64();
    let cpu_s = cpu_seconds() - cpu0;
    let (submit, poll, map) = match route {
        "hwmedia" => {
            let t = hw
                .as_mut()
                .and_then(|d| d.take_timings())
                .unwrap_or_default();
            (stats(&t.submit), stats(&t.poll), stats(&t.map))
        }
        _ => ("0,0,0".into(), "0,0,0".into(), "0,0,0".into()),
    };
    println!(
        "RESULT route={route} mode={mode} frames={frames} order_breaks={order_breaks} fps={:.2} cpu_pct={:.1} frame_bytes={bytes} decode={} submit={submit} poll={poll} map={map} clone={} import={}",
        frames as f64 / wall_s,
        cpu_s / wall_s * 100.0,
        stats(&decode),
        stats(&deep_clone),
        stats(&import),
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (route, url) = (&args[1], &args[2]);
    let (device, queue, name) = gpu_device();
    eprintln!("adapter {name}");
    run(route, url, &device, &queue);
}
