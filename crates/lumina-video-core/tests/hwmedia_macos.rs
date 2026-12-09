#![cfg(all(target_os = "macos", feature = "hwmedia", feature = "ffmpeg"))]

use std::path::PathBuf;
use std::sync::Arc;

use lumina_video_core::decode_path::DecodePath;
use lumina_video_core::gpu_video::{ColorParams, VideoRenderer};
use lumina_video_core::media_backend::default_providers;
use lumina_video_core::media_decoder::MediaVideoDecoder;
use lumina_video_core::video::{DecodedFrame, VideoDecoderBackend};

const W: u32 = 320;
const H: u32 = 240;
const TARGET: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

fn fixture(name: &str) -> String {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
        .to_string_lossy()
        .into_owned()
}

fn counter(px: &[u8]) -> usize {
    (0..8).fold(0, |n, bit| {
        let x = bit * 40 + 20;
        n | (usize::from(px[((16 * W + x) * 4) as usize] > 128) << bit)
    })
}

fn render(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &VideoRenderer,
    tex: &lumina_video_core::gpu_video::VideoTexture,
) -> Vec<u8> {
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: W,
            height: H,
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
    let stride = (W * 4).next_multiple_of(256);
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(stride * H),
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
        renderer.draw(&mut pass, tex);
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
                bytes_per_row: Some(stride),
                rows_per_image: Some(H),
            },
        },
        wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([enc.finish()]);
    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    let data = slice.get_mapped_range().expect("mapped");
    let mut out = Vec::with_capacity((W * 4 * H) as usize);
    for row in 0..H {
        let start = (row * stride) as usize;
        out.extend_from_slice(&data[start..start + (W * 4) as usize]);
    }
    out
}

#[test]
fn videotoolbox_frames_reach_wgpu_through_the_iosurface_without_a_cpu_copy() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .expect("adapter");
    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
            .expect("device");
    let renderer = VideoRenderer::new(&device, TARGET).expect("renderer");
    renderer.set_color_params(
        &queue,
        ColorParams {
            full_range: false,
            bt601: false,
            ..ColorParams::default()
        },
    );
    for name in ["counter_h264.mkv", "counter_hevc.mkv"] {
        let providers = Arc::new(default_providers().expect("providers"));
        let mut dec = MediaVideoDecoder::open(&fixture(name), providers).expect("open");
        let path = dec.decode_path().path;
        assert!(
            matches!(&path, DecodePath::Hardware { backend } if backend == "hwmedia:apple"),
            "{name}: {path:?}"
        );
        let mut seen = Vec::new();
        let mut zero_copy = 0;
        while let Some(frame) = dec.decode_next().expect("decode") {
            assert!(
                matches!(frame.frame, DecodedFrame::MacOS(_)),
                "{name} expected an IOSurface frame"
            );
            let tex = renderer
                .import_frame(&device, &queue, &frame.frame, None)
                .expect("import");
            zero_copy += usize::from(tex.is_zero_copy());
            seen.push(counter(&render(&device, &queue, &renderer, &tex)));
        }
        assert_eq!(zero_copy, 30, "{name} every frame imported zero copy");
        assert_eq!(
            seen,
            (0..30).collect::<Vec<_>>(),
            "{name} counter from pixels"
        );
    }
}
