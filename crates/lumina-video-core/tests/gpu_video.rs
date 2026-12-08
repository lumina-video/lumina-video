#![cfg(target_os = "linux")]

#[cfg(feature = "gstreamer")]
use std::process::Command;
#[cfg(feature = "gstreamer")]
use std::time::{Duration, Instant};

use lumina_video_core::gpu_video::{ColorParams, Placement, VideoRenderer};
use lumina_video_core::media_info::AspectMode;
#[cfg(feature = "gstreamer")]
use lumina_video_core::player::CorePlayer;
#[cfg(feature = "gstreamer")]
use lumina_video_core::video::VideoState;
use lumina_video_core::video::{CpuFrame, DecodedFrame, PixelFormat, Plane};

const TARGET: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const SIZE: u32 = 64;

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
    assert!(
        adapter.get_info().name.to_lowercase().contains("llvmpipe"),
        "test must run on lavapipe, got {}",
        adapter.get_info().name
    );
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()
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

#[cfg(feature = "gstreamer")]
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

#[cfg(feature = "gstreamer")]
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
