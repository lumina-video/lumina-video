#![cfg(any(target_os = "linux", target_os = "macos"))]

use std::process::Command;
use std::time::{Duration, Instant};

use lumina_video_core::gpu_video::{ColorParams, Placement, VideoRenderer};
use lumina_video_core::media_info::AspectMode;
use lumina_video_core::player::CorePlayer;
use lumina_video_core::video::{CpuFrame, DecodedFrame, PixelFormat, Plane, VideoState};

const TARGET: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const SIZE: u32 = 64;

mod common;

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
    assert!(
        adapter.get_info().name.to_lowercase().contains("llvmpipe"),
        "test must run on lavapipe, got {}",
        adapter.get_info().name
    );
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: adapter.features() & wgpu::Features::TEXTURE_FORMAT_16BIT_NORM,
        ..Default::default()
    }))
    .ok()
}

fn render_pixel(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &VideoRenderer,
    texture: &lumina_video_core::gpu_video::VideoTexture,
) -> [u8; 4] {
    let data = render_target(device, queue, |pass| renderer.draw(pass, texture));
    pixel_at(&data, SIZE / 2, SIZE / 2)
}

fn pixel_at(data: &[u8], x: u32, y: u32) -> [u8; 4] {
    let at = ((y * SIZE + x) * 4) as usize;
    [data[at], data[at + 1], data[at + 2], data[at + 3]]
}

fn render_target(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    draw: impl FnOnce(&mut wgpu::RenderPass<'_>),
) -> Vec<u8> {
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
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
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (SIZE * 4 * SIZE) as u64,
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
        draw(&mut pass);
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
                bytes_per_row: Some(SIZE * 4),
                rows_per_image: Some(SIZE),
            },
        },
        wgpu::Extent3d {
            width: SIZE,
            height: SIZE,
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
    data.to_vec()
}

fn close(a: [u8; 4], want: [u8; 3], tol: i32) -> bool {
    (0..3).all(|i| (a[i] as i32 - want[i] as i32).abs() <= tol)
}

fn device_without_sixteen_bit_textures() -> Option<(wgpu::Device, wgpu::Queue)> {
    std::env::set_var("VK_ICD_FILENAMES", "/usr/share/vulkan/icd.d/lvp_icd.json");
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .ok()?;
    assert!(adapter.get_info().name.to_lowercase().contains("llvmpipe"));
    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()?;
    assert!(!device
        .features()
        .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM));
    Some((device, queue))
}

#[test]
fn a_device_without_sixteen_bit_textures_renders_ten_bit_like_the_sixteen_bit_path_without_validation_errors() {
    let Some((narrow_device, narrow_queue)) = device_without_sixteen_bit_textures() else {
        eprintln!("no lavapipe adapter, skipping");
        return;
    };
    let Some((device, queue)) = headless_device() else {
        return;
    };
    if !device
        .features()
        .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
    {
        return;
    }
    let full = VideoRenderer::new(&device, TARGET).expect("renderer");
    let narrow = VideoRenderer::new(&narrow_device, TARGET).expect("renderer");
    assert!(narrow.ten_bit_in_half_float_planes());
    assert!(!full.ten_bit_in_half_float_planes());
    let tone = pq_to_sdr_params();
    let mut worst = [0i32; 3];
    for format in [PixelFormat::Yuv420p10, PixelFormat::P010] {
        for code in (64u16..=940).step_by(3) {
            let frame = DecodedFrame::Cpu(ten_bit_frame(format, code, 512, 512, 64, 64));
            let render = |device: &wgpu::Device, queue: &wgpu::Queue, r: &VideoRenderer| {
                r.set_color_params(
                    queue,
                    ColorParams {
                        bt2020: true,
                        tone: Some(tone),
                        ..ColorParams::default()
                    },
                );
                let tex = r.import_frame(device, queue, &frame, None).expect("import");
                let data = render_target(device, queue, |pass| r.draw(pass, &tex));
                pixel_at(&data, SIZE / 2, SIZE / 2)
            };
            let scope = narrow_device.push_error_scope(wgpu::ErrorFilter::Validation);
            let b = render(&narrow_device, &narrow_queue, &narrow);
            let error = pollster::block_on(scope.pop());
            assert!(error.is_none(), "{format:?} {code}: {error:?}");
            let a = render(&device, &queue, &full);
            for i in 0..3 {
                if (a[i] as i32 - b[i] as i32).abs() > 1 && worst[i] == 0 {
                    eprintln!("first difference {format:?} code {code}: full {a:?} half {b:?}");
                }
                worst[i] = worst[i].max((a[i] as i32 - b[i] as i32).abs());
            }
        }
    }
    eprintln!("half float planes against 16 bit planes, worst output code difference {worst:?}");
    assert!(worst.iter().all(|d| *d <= 1), "{worst:?}");
}

fn plane16(values: &[u16], width: usize) -> Plane {
    Plane {
        data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        stride: width * 2,
    }
}

fn ten_bit_frame(format: PixelFormat, y: u16, u: u16, v: u16, w: u32, h: u32) -> CpuFrame {
    let shift = if format == PixelFormat::P010 { 6 } else { 0 };
    let luma = plane16(&vec![y << shift; (w * h) as usize], w as usize);
    let chroma_count = ((w / 2) * (h / 2)) as usize;
    if format == PixelFormat::P010 {
        let mut uv = Vec::new();
        for _ in 0..chroma_count {
            uv.push(u << shift);
            uv.push(v << shift);
        }
        CpuFrame::new(format, w, h, vec![luma, plane16(&uv, w as usize)])
    } else {
        CpuFrame::new(
            format,
            w,
            h,
            vec![
                luma,
                plane16(&vec![u; chroma_count], (w / 2) as usize),
                plane16(&vec![v; chroma_count], (w / 2) as usize),
            ],
        )
    }
}

fn read_plane16(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
    channels: u32,
) -> Vec<u16> {
    let row = width * channels * 2;
    let padded = row.div_ceil(256) * 256;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (padded * height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([enc.finish()]);
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        tx.send(r).unwrap();
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    rx.recv().unwrap().unwrap();
    let data = slice.get_mapped_range().expect("mapped");
    let mut out = Vec::new();
    for y in 0..height as usize {
        let line = &data[y * padded as usize..y * padded as usize + row as usize];
        out.extend(line.chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])));
    }
    out
}

#[test]
fn ten_bit_frames_keep_their_code_values_in_the_planes() {
    let Some((device, queue)) = headless_device() else {
        eprintln!("no lavapipe adapter, skipping");
        return;
    };
    if !device
        .features()
        .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
    {
        eprintln!("no 16 bit normalised textures, skipping");
        return;
    }
    let renderer = VideoRenderer::new(&device, TARGET).expect("renderer");
    let (w, h) = (16u32, 16u32);
    for format in [PixelFormat::Yuv420p10, PixelFormat::P010] {
        let frame = DecodedFrame::Cpu(ten_bit_frame(format, 1023, 512, 77, w, h));
        let tex = renderer
            .import_frame(&device, &queue, &frame, None)
            .expect("import");
        let shift = if format == PixelFormat::P010 { 6 } else { 0 };
        let luma = read_plane16(&device, &queue, &tex.planes()[0], w, h, 1);
        assert!(luma.iter().all(|v| *v == 1023 << shift), "{format:?} luma");
        if format == PixelFormat::P010 {
            let uv = read_plane16(&device, &queue, &tex.planes()[1], w / 2, h / 2, 2);
            assert!(uv.chunks(2).all(|p| p == [512 << 6, 77 << 6]));
        } else {
            let u = read_plane16(&device, &queue, &tex.planes()[1], w / 2, h / 2, 1);
            let v = read_plane16(&device, &queue, &tex.planes()[2], w / 2, h / 2, 1);
            assert!(u.iter().all(|x| *x == 512));
            assert!(v.iter().all(|x| *x == 77));
        }
    }
}

#[test]
fn ten_bit_frames_render_the_same_colour_as_eight_bit() {
    let Some((device, queue)) = headless_device() else {
        eprintln!("no lavapipe adapter, skipping");
        return;
    };
    if !device
        .features()
        .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
    {
        eprintln!("no 16 bit normalised textures, skipping");
        return;
    }
    let renderer = VideoRenderer::new(&device, TARGET).expect("renderer");
    let cases: [([u16; 3], [u8; 3]); 4] = [
        ([940, 512, 512], [255, 255, 255]),
        ([64, 512, 512], [0, 0, 0]),
        ([252, 409, 960], [255, 0, 0]),
        ([502, 512, 512], [128, 128, 128]),
    ];
    for format in [PixelFormat::Yuv420p10, PixelFormat::P010] {
        for (yuv, want) in cases {
            let frame = DecodedFrame::Cpu(ten_bit_frame(format, yuv[0], yuv[1], yuv[2], 64, 64));
            let tex = renderer
                .import_frame(&device, &queue, &frame, None)
                .expect("import");
            let px = render_pixel(&device, &queue, &renderer, &tex);
            assert!(close(px, want, 4), "{format:?} {yuv:?} got {px:?}");
        }
    }
}

fn bt2020_yuv10(rgb: [f32; 3]) -> [u16; 3] {
    let y = 0.2627 * rgb[0] + 0.6780 * rgb[1] + 0.0593 * rgb[2];
    let cb = (rgb[2] - y) / 1.8814;
    let cr = (rgb[0] - y) / 1.4746;
    [
        (64.0 + 876.0 * y).round() as u16,
        (512.0 + 896.0 * cb).round() as u16,
        (512.0 + 896.0 * cr).round() as u16,
    ]
}

fn expected_from_yuv10(yuv: [u16; 3], p: &lumina_video_core::tonemap::ToneParams) -> [f32; 3] {
    let y = (yuv[0] as f32 - 64.0) / 876.0;
    let cb = (yuv[1] as f32 - 512.0) / 896.0;
    let cr = (yuv[2] as f32 - 512.0) / 896.0;
    let rgb = [
        (y + 1.4746 * cr).clamp(0.0, 1.0),
        (y - 0.16455 * cb - 0.57135 * cr).clamp(0.0, 1.0),
        (y + 1.8814 * cb).clamp(0.0, 1.0),
    ];
    lumina_video_core::tonemap::convert(rgb, p)
}

type YuvSample = ([u32; 2], [u16; 3]);

fn pq_bars_and_ramp_frame() -> (CpuFrame, Vec<YuvSample>) {
    use lumina_video_core::tonemap::pq_inverse_eotf;
    let (w, h) = (64u32, 64u32);
    let mut luma = vec![0u16; (w * h) as usize];
    let mut uv = vec![512u16 << 6; (w * h / 2) as usize];
    let mut samples = Vec::new();
    for x in 0..w {
        let code = 64 + (x as f32 * 876.0 / 63.0).round() as u16;
        for y in 0..h / 2 {
            luma[(y * w + x) as usize] = code << 6;
        }
        samples.push(([x, 8], [code, 512, 512]));
    }
    let nits = [10.0f32, 100.0, 203.0, 400.0, 1000.0];
    let colours: [[f32; 3]; 8] = [
        [1.0, 1.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 1.0],
        [1.0, 0.0, 1.0],
        [0.5, 0.5, 0.5],
    ];
    for (bar, c) in colours.iter().enumerate() {
        let n = nits[bar % nits.len()];
        let code = pq_inverse_eotf(n);
        let rgb = [c[0] * code, c[1] * code, c[2] * code];
        let yuv = bt2020_yuv10(rgb);
        for x in (bar as u32 * 8)..(bar as u32 * 8 + 8) {
            for y in h / 2..h {
                luma[(y * w + x) as usize] = yuv[0] << 6;
                if y % 2 == 0 && x % 2 == 0 {
                    let at = ((y / 2) * (w / 2) + x / 2) as usize * 2;
                    uv[at] = yuv[1] << 6;
                    uv[at + 1] = yuv[2] << 6;
                }
            }
        }
        samples.push(([bar as u32 * 8 + 3, 48], yuv));
    }
    let frame = CpuFrame::new(
        PixelFormat::P010,
        w,
        h,
        vec![plane16(&luma, w as usize), plane16(&uv, w as usize)],
    );
    (frame, samples)
}

fn render_pq_to_sdr(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &VideoRenderer,
    frame: &CpuFrame,
    tone: lumina_video_core::tonemap::ToneParams,
) -> Vec<u8> {
    renderer.set_color_params(
        queue,
        ColorParams {
            bt2020: true,
            tone: Some(tone),
            ..ColorParams::default()
        },
    );
    let tex = renderer
        .import_frame(device, queue, &DecodedFrame::Cpu(frame.clone()), None)
        .expect("import");
    render_target(device, queue, |pass| renderer.draw(pass, &tex))
}

fn pq_to_sdr_params() -> lumina_video_core::tonemap::ToneParams {
    use lumina_video_core::colour::{OutputEncoding, Transfer};
    lumina_video_core::tonemap::ToneParams {
        source: Transfer::Pq,
        output: OutputEncoding::Srgb,
        tone_map: true,
        gamut: true,
        source_peak: 1000.0,
        source_min: 0.0,
        target_peak: 100.0,
        target_min: 0.0,
        sdr_white: 203.0,
        hlg_gamma: 1.2,
    }
}

const GOLDEN_TOLERANCE: i32 = 3;

#[test]
fn pq_tone_map_render_matches_the_cpu_reference_within_the_aa_tolerance() {
    let Some((device, queue)) = headless_device() else {
        eprintln!("no lavapipe adapter, skipping");
        return;
    };
    if !device
        .features()
        .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
    {
        eprintln!("no 16 bit normalised textures, skipping");
        return;
    }
    let renderer = VideoRenderer::new(&device, TARGET).expect("renderer");
    let (frame, samples) = pq_bars_and_ramp_frame();
    let tone = pq_to_sdr_params();
    let first = render_pq_to_sdr(&device, &queue, &renderer, &frame, tone);
    let second = render_pq_to_sdr(&device, &queue, &renderer, &frame, tone);
    assert_eq!(
        first, second,
        "A/A render differs, so the tolerance floor is not zero"
    );
    let mut worst = 0;
    for (at, yuv) in samples {
        let want = expected_from_yuv10(yuv, &tone).map(|v| (v.clamp(0.0, 1.0) * 255.0).round());
        let got = pixel_at(&first, at[0], at[1]);
        for i in 0..3 {
            let d = (got[i] as i32 - want[i] as i32).abs();
            worst = worst.max(d);
            assert!(
                d <= GOLDEN_TOLERANCE,
                "at {at:?} yuv {yuv:?} channel {i}: gpu {} cpu {}",
                got[i],
                want[i]
            );
        }
    }
    eprintln!("worst gpu to cpu difference: {worst} codes");
    if let Ok(dir) = std::env::var("LUMINA_STILLS_DIR") {
        write_png(&std::path::Path::new(&dir).join("pq_to_sdr.png"), &first);
    }
}

#[test]
fn pq_tone_map_on_a_device_without_16_bit_textures_matches_the_cpu_reference() {
    let Some((device, queue)) = device_without_sixteen_bit_textures() else {
        eprintln!("no lavapipe adapter, skipping");
        return;
    };
    let renderer = VideoRenderer::new(&device, TARGET).expect("renderer");
    assert!(renderer.ten_bit_in_half_float_planes());
    let (frame, samples) = pq_bars_and_ramp_frame();
    let tone = pq_to_sdr_params();
    let got = render_pq_to_sdr(&device, &queue, &renderer, &frame, tone);
    let mut mid_grey_checked = false;
    for (at, yuv) in samples {
        let want = expected_from_yuv10(yuv, &tone).map(|v| (v.clamp(0.0, 1.0) * 255.0).round());
        let px = pixel_at(&got, at[0], at[1]);
        for i in 0..3 {
            let d = (px[i] as i32 - want[i] as i32).abs();
            assert!(
                d <= GOLDEN_TOLERANCE,
                "at {at:?} yuv {yuv:?} channel {i}: gpu {} cpu {}",
                px[i],
                want[i]
            );
        }
        mid_grey_checked |= want[0] > 40.0 && want[0] < 215.0 && want[0] == want[1] && want[1] == want[2];
    }
    assert!(mid_grey_checked, "no mid grey patch in the sample set");
}

fn write_png(path: &std::path::Path, rgba: &[u8]) {
    let ppm: Vec<u8> = rgba.chunks(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
    let mut out = format!("P6\n{SIZE} {SIZE}\n255\n").into_bytes();
    out.extend(ppm);
    std::fs::write(path.with_extension("ppm"), out).expect("write still");
}

#[test]
fn bt2020_matrix_changes_the_decoded_colour() {
    let Some((device, queue)) = headless_device() else {
        eprintln!("no lavapipe adapter, skipping");
        return;
    };
    if !device
        .features()
        .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
    {
        return;
    }
    let renderer = VideoRenderer::new(&device, TARGET).expect("renderer");
    renderer.set_color_params(
        &queue,
        ColorParams {
            bt2020: true,
            ..ColorParams::default()
        },
    );
    let frame = DecodedFrame::Cpu(ten_bit_frame(PixelFormat::P010, 502, 409, 960, 64, 64));
    let tex = renderer
        .import_frame(&device, &queue, &frame, None)
        .expect("import");
    let px = render_pixel(&device, &queue, &renderer, &tex);
    assert!(
        px[0] > 200 && px[1] > 40,
        "bt2020 matrix not applied: {px:?}"
    );
}

#[test]
fn cpu_nv12_frame_renders_expected_colour_on_callers_device() {
    let Some((device, queue)) = headless_device() else {
        eprintln!("no lavapipe adapter, skipping");
        return;
    };
    let renderer = VideoRenderer::new(&device, TARGET).expect("renderer");
    renderer.set_color_params(
        &queue,
        ColorParams {
            full_range: false,
            bt601: true,
            ..ColorParams::default()
        },
    );
    let (w, h) = (64u32, 64u32);
    let y = Plane {
        data: vec![81; (w * h) as usize],
        stride: w as usize,
    };
    let mut uv = vec![0u8; (w * h / 2) as usize];
    for p in uv.chunks_mut(2) {
        p[0] = 90;
        p[1] = 240;
    }
    let uv = Plane {
        data: uv,
        stride: w as usize,
    };
    let frame = DecodedFrame::Cpu(CpuFrame::new(PixelFormat::Nv12, w, h, vec![y, uv]));
    let tex = renderer
        .import_frame(&device, &queue, &frame, None)
        .expect("import");
    let px = render_pixel(&device, &queue, &renderer, &tex);
    assert!(close(px, [255, 0, 0], 12), "got {px:?}");
}

#[test]
fn srgb_target_is_refused() {
    let Some((device, _queue)) = headless_device() else {
        eprintln!("no lavapipe adapter, skipping");
        return;
    };
    assert!(VideoRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb).is_err());
    assert!(VideoRenderer::new(&device, wgpu::TextureFormat::Bgra8UnormSrgb).is_err());
    assert!(VideoRenderer::new(&device, wgpu::TextureFormat::Bgra8Unorm).is_ok());
}

#[test]
fn two_placed_draws_in_one_submission_keep_their_own_crops() {
    let Some((device, queue)) = headless_device() else {
        eprintln!("no lavapipe adapter, skipping");
        return;
    };
    let renderer = VideoRenderer::new(&device, TARGET).expect("renderer");
    let (w, h) = (64u32, 64u32);
    let mut data = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        let rgba: [u8; 4] = match y {
            0..=15 => [255, 0, 0, 255],
            16..=47 => [0, 0, 255, 255],
            _ => [0, 255, 0, 255],
        };
        for x in 0..w {
            let at = ((y * w + x) * 4) as usize;
            data[at..at + 4].copy_from_slice(&rgba);
        }
    }
    let plane = Plane {
        data,
        stride: (w * 4) as usize,
    };
    let frame = DecodedFrame::Cpu(CpuFrame::new(PixelFormat::Rgba, w, h, vec![plane]));
    let tex = renderer
        .import_frame(&device, &queue, &frame, None)
        .expect("import");
    let placement = |mode| Placement {
        mode,
        pixel_aspect: 1.0,
        target_width: 64.0,
        target_height: 32.0,
    };
    let data = render_target(&device, &queue, |pass| {
        renderer.draw_placed(
            &queue,
            pass,
            &tex,
            ColorParams::default(),
            placement(AspectMode::Fill),
        );
        renderer.draw_placed(
            &queue,
            pass,
            &tex,
            ColorParams::default(),
            placement(AspectMode::Fit),
        );
    });
    let outside = pixel_at(&data, 2, 2);
    let inside_top = pixel_at(&data, 32, 2);
    let inside_bottom = pixel_at(&data, 32, 29);
    assert!(close(outside, [0, 0, 255], 6), "fill region {outside:?}");
    assert!(close(inside_top, [255, 0, 0], 6), "fit top {inside_top:?}");
    assert!(
        close(inside_bottom, [0, 255, 0], 6),
        "fit bottom {inside_bottom:?}"
    );
}

fn generate(path: &std::path::Path, colour: &str) -> bool {
    Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
        ])
        .arg(format!("color=c={colour}:s=320x240:r=25:d=2"))
        .args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "5"])
        .arg(path)
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

#[test]
fn decoded_video_reaches_texture_on_callers_device() {
    let Some((device, queue)) = headless_device() else {
        eprintln!("no lavapipe adapter, skipping");
        return;
    };
    let dir = std::env::temp_dir().join(format!("lumina-gpu-video-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("green.mp4");
    if !generate(&path, "0x00ff00") {
        eprintln!("ffmpeg not available, skipping");
        return;
    }
    let renderer = VideoRenderer::new(&device, TARGET).expect("renderer");
    renderer.set_color_params(
        &queue,
        ColorParams {
            full_range: false,
            bt601: true,
            ..ColorParams::default()
        },
    );

    let mut player = CorePlayer::new(format!("file://{}", path.display()));
    player.init_decoder();
    let deadline = Instant::now() + Duration::from_secs(20);
    while !player.check_init_complete() {
        assert!(Instant::now() < deadline, "init timed out");
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(
        !matches!(player.state(), VideoState::Error(_)),
        "{:?}",
        player.state()
    );
    player.play_with_muted(true);

    let mut texture = None;
    while texture.is_none() {
        assert!(Instant::now() < deadline, "no frame decoded");
        if let Some(frame) = player.poll_frame() {
            texture = Some(
                renderer
                    .import_frame(&device, &queue, &frame.frame, None)
                    .expect("import frame"),
            );
        } else {
            std::thread::sleep(Duration::from_millis(10));
        }
    }
    let texture = texture.unwrap();
    assert_eq!(texture.dimensions(), (320, 240));
    let px = render_pixel(&device, &queue, &renderer, &texture);
    assert!(close(px, [0, 255, 0], 14), "got {px:?}");
    std::fs::remove_dir_all(&dir).ok();
}

#[cfg(feature = "ffmpeg")]
fn first_frame_of(
    player: &mut CorePlayer,
    path: &std::path::Path,
) -> std::sync::Arc<lumina_video_core::video::VideoFrame> {
    *player = CorePlayer::new(format!("file://{}", path.display()));
    player.init_decoder();
    let deadline = Instant::now() + Duration::from_secs(20);
    while !player.check_init_complete() {
        assert!(Instant::now() < deadline, "init timed out");
        std::thread::sleep(Duration::from_millis(20));
    }
    player.play_with_muted(true);
    loop {
        assert!(Instant::now() < deadline, "no frame decoded");
        if let Some(frame) = player.poll_frame() {
            return frame;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[cfg(feature = "ffmpeg")]
#[test]
fn dolby_vision_base_layers_play_through_the_plan_and_profile_five_is_refused() {
    use lumina_video_core::colour::{
        ColourInfo, DisplayCaps, DolbyVisionInfo, DolbyVisionProfile, PlanStatus,
    };
    let Some((device, queue)) = headless_device() else {
        eprintln!("no lavapipe adapter with 16 bit textures, skipping");
        return;
    };
    if !device
        .features()
        .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
    {
        eprintln!("no 16 bit normalised textures, skipping");
        return;
    }
    if !common::ffmpeg_available() {
        eprintln!("ffmpeg missing, skipping");
        return;
    }
    let dir = common::scratch_dir("dv-gpu");
    let renderer = VideoRenderer::new(&device, TARGET).expect("renderer");
    let mut player = CorePlayer::new(String::new());
    for (profile, compat, el) in [(8u8, 1u8, false), (7, 6, true), (5, 0, false)] {
        let Some(path) = common::dolby_vision_mp4(&dir, profile, compat, el) else {
            common::fixture_failed("an HDR test file could not be made with ffmpeg and libx265");
            return;
        };
        let frame = first_frame_of(&mut player, &path);
        let DecodedFrame::Cpu(cpu) = &frame.frame else {
            panic!("expected a cpu frame");
        };
        assert_eq!(cpu.format, PixelFormat::Yuv420p10);
        let mut colour: ColourInfo = lumina_video_core::media_decoder::MediaVideoDecoder::open(
            path.to_str().unwrap(),
            std::sync::Arc::new(lumina_video_core::media_backend::default_providers().unwrap()),
        )
        .unwrap()
        .colour()
        .unwrap();
        assert_eq!(
            colour.dolby_vision.map(|d: DolbyVisionInfo| d.profile),
            Some(DolbyVisionProfile::from_number(profile))
        );
        colour.mastering = Some(lumina_video_core::colour::MasteringDisplay {
            max_nits: 1000.0,
            min_nits: 0.005,
            ..Default::default()
        });
        let sdr = ColorParams::from_colour(&colour, &DisplayCaps::sdr());
        if profile == 5 {
            assert_eq!(sdr.unwrap_err(), PlanStatus::RefusedProfile5);
            let caps = DisplayCaps {
                allow_profile5_reshaping: true,
                ..DisplayCaps::sdr()
            };
            assert_eq!(
                ColorParams::from_colour(&colour, &caps).unwrap_err(),
                PlanStatus::RenderAfterProfile5Reshaping
            );
            continue;
        }
        let params = sdr.expect("base layer plan");
        assert!(params.bt2020 && params.tone.is_some_and(|t| t.tone_map && t.gamut));
        renderer.set_color_params(&queue, params);
        let tex = renderer
            .import_frame(&device, &queue, &frame.frame, None)
            .expect("import");
        let data = render_target(&device, &queue, |pass| renderer.draw(pass, &tex));
        let distinct: std::collections::BTreeSet<[u8; 4]> =
            data.chunks(4).map(|p| [p[0], p[1], p[2], p[3]]).collect();
        assert!(
            distinct.len() > 8,
            "profile {profile} rendered a flat image"
        );
    }
    std::fs::remove_dir_all(&dir).ok();
}
