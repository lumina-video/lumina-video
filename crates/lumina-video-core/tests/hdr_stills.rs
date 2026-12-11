#![cfg(target_os = "linux")]

use lumina_video_core::colour::{OutputEncoding, Transfer};
use lumina_video_core::gpu_video::{ColorParams, VideoRenderer};
use lumina_video_core::tonemap::{pq_inverse_eotf, ToneParams};
use lumina_video_core::video::{CpuFrame, DecodedFrame, PixelFormat, Plane};

const TARGET: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

fn headless_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    std::env::set_var("VK_ICD_FILENAMES", "/usr/share/vulkan/icd.d/lvp_icd.json");
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .ok()?;
    assert!(adapter.get_info().name.to_lowercase().contains("llvmpipe"));
    if !adapter
        .features()
        .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
    {
        return None;
    }
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::TEXTURE_FORMAT_16BIT_NORM,
        ..Default::default()
    }))
    .ok()
}

fn plane16(values: &[u16], width: usize) -> Plane {
    Plane {
        data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        stride: width * 2,
    }
}

fn bars_frame(w: u32, h: u32) -> CpuFrame {
    let mut luma = vec![0u16; (w * h) as usize];
    let mut uv = vec![512u16 << 6; ((w / 2) * (h / 2) * 2) as usize];
    let ramp_rows = h / 2;
    for y in 0..ramp_rows {
        for x in 0..w {
            let nits = 10000.0 * (x as f32 / (w - 1) as f32).powi(3);
            let code = pq_inverse_eotf(nits);
            luma[(y * w + x) as usize] = ((64.0 + 876.0 * code).round() as u16) << 6;
        }
    }
    let colours: [[f32; 3]; 8] = [
        [1.0, 1.0, 1.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 1.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.5, 0.5, 0.5],
    ];
    for x in 0..w {
        let bar = ((x * 8) / w) as usize;
        let c = colours[bar];
        let code = pq_inverse_eotf(203.0 * 2.0);
        let (r, g, b) = (c[0] * code, c[1] * code, c[2] * code);
        let y = 0.2627 * r + 0.6780 * g + 0.0593 * b;
        let cb = (b - y) / 1.8814;
        let cr = (r - y) / 1.4746;
        for row in ramp_rows..h {
            luma[(row * w + x) as usize] = ((64.0 + 876.0 * y).round() as u16) << 6;
            if row % 2 == 0 && x % 2 == 0 {
                let at = (((row / 2) * (w / 2) + x / 2) * 2) as usize;
                uv[at] = ((512.0 + 896.0 * cb).round() as u16) << 6;
                uv[at + 1] = ((512.0 + 896.0 * cr).round() as u16) << 6;
            }
        }
    }
    CpuFrame::new(
        PixelFormat::P010,
        w,
        h,
        vec![plane16(&luma, w as usize), plane16(&uv, w as usize)],
    )
}

fn render(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    frame: &CpuFrame,
    tone: Option<ToneParams>,
) -> Vec<u8> {
    let (w, h) = (frame.width, frame.height);
    let renderer = VideoRenderer::new(device, TARGET).expect("renderer");
    renderer.set_color_params(
        queue,
        ColorParams {
            bt2020: true,
            tone,
            ..ColorParams::default()
        },
    );
    let tex = renderer
        .import_frame(device, queue, &DecodedFrame::Cpu(frame.clone()), None)
        .expect("import");
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: TARGET,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let padded = (w * 4).div_ceil(256) * 256;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (padded * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        renderer.draw(&mut pass, &tex);
    }
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &target,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([enc.finish()]);
    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        tx.send(r).unwrap();
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    rx.recv().unwrap().unwrap();
    let data = slice.get_mapped_range().expect("mapped");
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h as usize {
        out.extend_from_slice(&data[y * padded as usize..y * padded as usize + (w * 4) as usize]);
    }
    out
}

fn sdr_tone() -> ToneParams {
    ToneParams {
        source: Transfer::Pq,
        output: OutputEncoding::Srgb,
        tone_map: true,
        gamut: true,
        source_peak: 10000.0,
        source_min: 0.0,
        target_peak: 100.0,
        target_min: 0.0,
        sdr_white: 203.0,
        hlg_gamma: 1.2,
    }
}

fn px(data: &[u8], w: u32, x: u32, y: u32) -> [u8; 3] {
    let at = ((y * w + x) * 4) as usize;
    [data[at], data[at + 1], data[at + 2]]
}

#[test]
fn stills_at_desktop_and_phone_size_show_a_monotonic_ramp_and_distinct_bars() {
    let Some((device, queue)) = headless_device() else {
        eprintln!("no lavapipe adapter with 16 bit textures, skipping");
        return;
    };
    for (w, h) in [(1280u32, 720u32), (390, 844)] {
        let frame = bars_frame(w, h);
        let tone = render(&device, &queue, &frame, Some(sdr_tone()));
        let mut last = 0u32;
        for x in 0..w {
            let p = px(&tone, w, x, h / 4);
            let l = p[0] as u32 + p[1] as u32 + p[2] as u32;
            assert!(l + 6 >= last, "ramp not monotonic at {x} for {w}x{h}");
            last = l;
        }
        assert!(px(&tone, w, 0, h / 4)[0] < 8);
        assert!(px(&tone, w, w - 1, h / 4)[0] > 240);
        let bar = |i: u32| px(&tone, w, (i * w) / 8 + w / 16, h * 3 / 4);
        let (white, yellow, cyan, green, magenta, red, blue) =
            (bar(0), bar(1), bar(2), bar(3), bar(4), bar(5), bar(6));
        assert!(white.iter().all(|c| *c > 200), "{white:?}");
        assert!(yellow[2] < 80 && yellow[0] > 200 && yellow[1] > 200);
        assert!(cyan[0] < 80 && cyan[1] > 200 && cyan[2] > 200);
        assert!(green[0] < 80 && green[1] > 200 && green[2] < 80);
        assert!(magenta[1] < 80 && magenta[0] > 150 && magenta[2] > 150);
        assert!(red[0] > 200 && red[1] < 80 && red[2] < 80);
        assert!(blue[2] > 100 && blue[0] < 80 && blue[1] < 80);
        if let Ok(dir) = std::env::var("LUMINA_STILLS_DIR") {
            let path = std::path::Path::new(&dir);
            for (name, data) in [
                ("tonemapped", &tone),
                ("untonemapped", &render(&device, &queue, &frame, None)),
            ] {
                let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
                ppm.extend(data.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
                std::fs::write(path.join(format!("{name}_{w}x{h}.ppm")), ppm).expect("still");
            }
        }
    }
}
