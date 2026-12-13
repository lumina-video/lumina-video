#![cfg(any(target_os = "linux", target_os = "macos"))]

use lumina_video_core::colour::{OutputEncoding, Transfer};
use lumina_video_core::gpu_video::{ColorParams, VideoRenderer};
use lumina_video_core::tonemap::{pq_inverse_eotf, ToneParams};
use lumina_video_core::video::{CpuFrame, DecodedFrame, PixelFormat, Plane};

mod common;

const TARGET: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

fn headless_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    #[cfg(target_os = "linux")]
    std::env::set_var("VK_ICD_FILENAMES", "/usr/share/vulkan/icd.d/lvp_icd.json");
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .ok()?;
    #[cfg(target_os = "linux")]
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
    render_to(device, queue, frame, tone, TARGET, 4)
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x3ff) as f32;
    match exp {
        0 => sign * frac * 2f32.powi(-24),
        31 => sign * f32::INFINITY,
        _ => sign * (1.0 + frac / 1024.0) * 2f32.powi(exp - 15),
    }
}

fn render_to(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    frame: &CpuFrame,
    tone: Option<ToneParams>,
    target_format: wgpu::TextureFormat,
    bytes_per_pixel: u32,
) -> Vec<u8> {
    let params = ColorParams {
        bt2020: true,
        tone,
        ..ColorParams::default()
    };
    render_with(device, queue, frame, params, target_format, bytes_per_pixel)
}

fn render_with(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    frame: &CpuFrame,
    params: ColorParams,
    target_format: wgpu::TextureFormat,
    bytes_per_pixel: u32,
) -> Vec<u8> {
    let (w, h) = (frame.width, frame.height);
    let renderer = VideoRenderer::new(device, target_format).expect("renderer");
    renderer.set_color_params(queue, params);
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
        format: target_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let padded = (w * bytes_per_pixel).div_ceil(256) * 256;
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
    let mut out = Vec::with_capacity((w * h * bytes_per_pixel) as usize);
    for y in 0..h as usize {
        out.extend_from_slice(
            &data[y * padded as usize..y * padded as usize + (w * bytes_per_pixel) as usize],
        );
    }
    out
}

#[test]
fn pq_to_scrgb_float_target_matches_the_cpu_reference_at_known_nits() {
    let Some((device, queue)) = headless_device() else {
        eprintln!("no lavapipe adapter with 16 bit textures, skipping");
        return;
    };
    let (w, h) = (64u32, 64u32);
    let tone = ToneParams {
        source: Transfer::Pq,
        output: OutputEncoding::ScrgbLinear,
        tone_map: false,
        gamut: true,
        source_peak: 1000.0,
        source_min: 0.0,
        target_peak: 1000.0,
        target_min: 0.0,
        sdr_white: 203.0,
        hlg_gamma: 1.2,
    };
    let levels = [0.0f32, 10.0, 100.0, 203.0, 400.0, 1000.0];
    let mut luma = vec![0u16; (w * h) as usize];
    let uv = vec![512u16 << 6; ((w / 2) * (h / 2) * 2) as usize];
    for x in 0..w {
        let nits = levels[(x as usize * levels.len()) / w as usize];
        let code = pq_inverse_eotf(nits);
        for y in 0..h {
            luma[(y * w + x) as usize] = ((64.0 + 876.0 * code).round() as u16) << 6;
        }
    }
    let frame = CpuFrame::new(
        PixelFormat::P010,
        w,
        h,
        vec![plane16(&luma, w as usize), plane16(&uv, w as usize)],
    );
    let data = render_to(
        &device,
        &queue,
        &frame,
        Some(tone),
        wgpu::TextureFormat::Rgba16Float,
        8,
    );
    for (i, nits) in levels.iter().enumerate() {
        let x = (i as u32 * w) / levels.len() as u32 + 2;
        let at = ((32 * w + x) * 8) as usize;
        let got: Vec<f32> = (0..3)
            .map(|c| f16_to_f32(u16::from_le_bytes([data[at + c * 2], data[at + c * 2 + 1]])))
            .collect();
        let want = nits / 80.0;
        let tolerance = (want * 0.02).max(0.01);
        for g in &got {
            assert!(
                (g - want).abs() <= tolerance,
                "{nits} nits: scRGB {g}, want {want}"
            );
        }
    }
}

#[test]
fn pq_above_the_mastering_peak_never_exceeds_the_target_peak_on_a_pq_target() {
    let Some((device, queue)) = headless_device() else {
        eprintln!("no lavapipe adapter with 16 bit textures, skipping");
        return;
    };
    let (w, h) = (64u32, 16u32);
    let tone = ToneParams {
        source: Transfer::Pq,
        output: OutputEncoding::Pq,
        tone_map: true,
        gamut: false,
        source_peak: 1000.0,
        source_min: 0.0001,
        target_peak: 400.0,
        target_min: 0.0,
        sdr_white: 203.0,
        hlg_gamma: 1.2,
    };
    let levels = [1000.0f32, 2000.0, 4000.0, 10000.0];
    let mut luma = vec![0u16; (w * h) as usize];
    let uv = vec![512u16 << 6; ((w / 2) * (h / 2) * 2) as usize];
    for x in 0..w {
        let code = pq_inverse_eotf(levels[(x as usize * levels.len()) / w as usize]);
        for y in 0..h {
            luma[(y * w + x) as usize] = ((64.0 + 876.0 * code).round() as u16) << 6;
        }
    }
    let frame = CpuFrame::new(
        PixelFormat::P010,
        w,
        h,
        vec![plane16(&luma, w as usize), plane16(&uv, w as usize)],
    );
    let data = render_to(
        &device,
        &queue,
        &frame,
        Some(tone),
        wgpu::TextureFormat::Rgba16Float,
        8,
    );
    let ceiling = pq_inverse_eotf(400.0) + 0.002;
    for (i, nits) in levels.iter().enumerate() {
        let x = (i as u32 * w) / levels.len() as u32 + 4;
        let at = ((h / 2 * w + x) * 8) as usize;
        let got = f16_to_f32(u16::from_le_bytes([data[at], data[at + 1]]));
        assert!(
            got <= ceiling,
            "{nits} nits came out at PQ {got} ({} nits), above the 400 nit target",
            lumina_video_core::tonemap::pq_eotf(got)
        );
    }
}

#[cfg(feature = "ffmpeg")]
fn code10(plane: &Plane, index: usize) -> u16 {
    let at = index * 2;
    u16::from_le_bytes([plane.data[at], plane.data[at + 1]])
}

#[cfg(feature = "ffmpeg")]
fn flat_chroma_pixels(frame: &CpuFrame) -> Vec<(u32, u32, [u16; 3])> {
    let (w, h) = (frame.width as usize, frame.height as usize);
    let cw = w / 2;
    let ch = h / 2;
    let mut out = Vec::new();
    for y in 2..h - 2 {
        for x in 2..w - 2 {
            let (cx, cy) = (x / 2, y / 2);
            if cx == 0 || cy == 0 || cx + 1 >= cw || cy + 1 >= ch {
                continue;
            }
            let u0 = code10(&frame.planes[1], cy * cw + cx);
            let v0 = code10(&frame.planes[2], cy * cw + cx);
            let mut flat = true;
            for dy in [-1i32, 0, 1] {
                for dx in [-1i32, 0, 1] {
                    let i = ((cy as i32 + dy) as usize) * cw + (cx as i32 + dx) as usize;
                    flat &= code10(&frame.planes[1], i) == u0 && code10(&frame.planes[2], i) == v0;
                }
            }
            if flat {
                out.push((
                    x as u32,
                    y as u32,
                    [code10(&frame.planes[0], y * w + x), u0, v0],
                ));
            }
        }
    }
    out
}

#[cfg(feature = "ffmpeg")]
fn reference_rgb(yuv: [u16; 3], tone: &ToneParams) -> [f32; 3] {
    let y = (yuv[0] as f32 - 64.0) / 876.0;
    let cb = (yuv[1] as f32 - 512.0) / 896.0;
    let cr = (yuv[2] as f32 - 512.0) / 896.0;
    let rgb = [
        (y + 1.4746 * cr).clamp(0.0, 1.0),
        (y - 0.16455 * cb - 0.57135 * cr).clamp(0.0, 1.0),
        (y + 1.8814 * cb).clamp(0.0, 1.0),
    ];
    lumina_video_core::tonemap::convert(rgb, tone)
}

#[cfg(feature = "ffmpeg")]
fn first_cpu_frame(path: &std::path::Path) -> (CpuFrame, lumina_video_core::colour::ColourInfo) {
    use lumina_video_core::media_backend::default_providers;
    use lumina_video_core::media_decoder::MediaVideoDecoder;
    use lumina_video_core::video::VideoDecoderBackend;
    let mut d = MediaVideoDecoder::open(
        path.to_str().unwrap(),
        std::sync::Arc::new(default_providers().unwrap()),
    )
    .unwrap();
    let frame = d.decode_next().unwrap().unwrap();
    let DecodedFrame::Cpu(cpu) = frame.frame else {
        panic!("expected a cpu frame");
    };
    (cpu, d.colour().unwrap())
}

#[cfg(feature = "ffmpeg")]
#[test]
fn dolby_vision_profile_8_4_hlg_renders_like_the_cpu_reference_on_sdr_and_hdr_targets() {
    use lumina_video_core::colour::{DisplayCaps, DolbyVisionProfile, Transfer as T};
    let Some((device, queue)) = headless_device() else {
        eprintln!("no lavapipe adapter with 16 bit textures, skipping");
        return;
    };
    if !common::ffmpeg_available() {
        eprintln!("ffmpeg missing, skipping");
        return;
    }
    let dir = common::scratch_dir("dv84");
    let Some(path) = common::dolby_vision_mp4(&dir, 8, 4, false) else {
        common::fixture_failed("an HDR test file could not be made with ffmpeg and libx265");
        return;
    };
    let (frame, colour) = first_cpu_frame(&path);
    assert_eq!(frame.format, PixelFormat::Yuv420p10);
    assert_eq!(colour.transfer, T::Hlg);
    let dv = colour.dolby_vision.expect("profile 8.4");
    assert_eq!(dv.profile, DolbyVisionProfile::P8);
    assert_eq!(dv.bl_compatibility_id, 4);
    let pixels = flat_chroma_pixels(&frame);
    assert!(pixels.len() > 500, "only {} flat pixels", pixels.len());
    let mut distinct = std::collections::BTreeSet::new();

    let sdr = ColorParams::from_colour(&colour, &DisplayCaps::sdr()).expect("sdr plan");
    let tone = sdr.tone.expect("tone");
    assert!(tone.tone_map && tone.gamut && tone.source == T::Hlg);
    let data = render_with(&device, &queue, &frame, sdr, TARGET, 4);
    let mut worst = 0;
    for (x, y, yuv) in &pixels {
        let want = reference_rgb(*yuv, &tone).map(|v| (v.clamp(0.0, 1.0) * 255.0).round());
        let got = px(&data, frame.width, *x, *y);
        distinct.insert(got);
        for i in 0..3 {
            let d = (got[i] as i32 - want[i] as i32).abs();
            worst = worst.max(d);
            assert!(
                d <= 3,
                "sdr at {x},{y} yuv {yuv:?} ch {i}: gpu {} cpu {}",
                got[i],
                want[i]
            );
        }
    }
    assert!(
        distinct.len() > 6,
        "flat render: {} colours",
        distinct.len()
    );
    eprintln!("hlg to sdr worst difference: {worst} codes");
    if let Ok(dir) = std::env::var("LUMINA_STILLS_DIR") {
        let mut ppm = format!("P6\n{} {}\n255\n", frame.width, frame.height).into_bytes();
        ppm.extend(data.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
        std::fs::write(std::path::Path::new(&dir).join("hlg_to_sdr.ppm"), ppm).expect("still");
    }

    let hlg_caps = DisplayCaps::hlg(1000.0);
    let hlg = ColorParams::from_colour(&colour, &hlg_caps).expect("hlg plan");
    let tone = hlg.tone.expect("tone");
    assert!(!tone.tone_map);
    let data = render_with(&device, &queue, &frame, hlg, TARGET, 4);
    for (x, y, yuv) in &pixels {
        let want = reference_rgb(*yuv, &tone).map(|v| (v.clamp(0.0, 1.0) * 255.0).round());
        let got = px(&data, frame.width, *x, *y);
        for i in 0..3 {
            assert!(
                (got[i] as i32 - want[i] as i32).abs() <= 3,
                "hlg passthrough at {x},{y}"
            );
        }
    }

    let pq = ColorParams::from_colour(&colour, &DisplayCaps::hdr10(1000.0)).expect("pq plan");
    let tone = pq.tone.expect("tone");
    assert!(tone.tone_map && tone.output == OutputEncoding::Pq);
    let data = render_with(
        &device,
        &queue,
        &frame,
        pq,
        wgpu::TextureFormat::Rgba16Float,
        8,
    );
    let mut brightest = 0.0f32;
    for (x, y, yuv) in &pixels {
        let want = reference_rgb(*yuv, &tone);
        let at = ((y * frame.width + x) * 8) as usize;
        for (i, w) in want.iter().enumerate() {
            let got = f16_to_f32(u16::from_le_bytes([data[at + i * 2], data[at + i * 2 + 1]]));
            brightest = brightest.max(got);
            assert!(
                (got - w).abs() <= 0.01,
                "hlg to pq at {x},{y} ch {i}: gpu {got} cpu {w}"
            );
        }
    }
    assert!(brightest > 0.3, "pq output never rose above {brightest}");
    std::fs::remove_dir_all(&dir).ok();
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
