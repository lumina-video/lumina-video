use std::sync::Arc;
use std::time::{Duration, Instant};

use lumina_video_core::colour::{
    ColourInfo, ContentLight, DisplayCaps, MasteringDisplay, Matrix, Primaries, Range, Transfer,
};
use lumina_video_core::display_probe::{
    connector_pci_bus, display_caps, output_hdr_metadata, parse_edid_hdr, read_connector_edid,
};
use lumina_video_core::gpu_video::{ColorParams, Placement, VideoRenderer, VideoTexture};
use lumina_video_core::hdr_surface::{
    open_device_with_hdr_metadata, set_hdr_metadata, surface_format_for, surface_hdr,
};
use lumina_video_core::media_info::AspectMode;
use lumina_video_core::tonemap::{hlg_oetf, pq_inverse_eotf};
use lumina_video_core::video::{CpuFrame, DecodedFrame, PixelFormat, Plane, VideoDecoderBackend};
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Fullscreen, Window, WindowId};

const CHART_W: u32 = 1920;
const CHART_H: u32 = 1080;
pub const PQ_STEPS: [f32; 12] = [
    0.0, 0.1, 1.0, 10.0, 50.0, 100.0, 203.0, 400.0, 1000.0, 2000.0, 4000.0, 10000.0,
];
pub const HLG_STEPS: [f32; 11] = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.9, 1.0];

struct Options {
    source: Source,
    caps: Option<DisplayCaps>,
    seconds: f32,
    connector: String,
    dump: Option<String>,
}

enum Source {
    PqChart,
    HlgChart,
    Clip(String),
}

fn parse_args() -> Options {
    let mut o = Options {
        source: Source::PqChart,
        caps: None,
        seconds: 6.0,
        connector: "DP-1".to_owned(),
        dump: None,
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let value = args.get(i + 1).cloned().unwrap_or_default();
        match args.get(i).map(String::as_str) {
            Some("--chart") => {
                o.source = if value == "hlg" {
                    Source::HlgChart
                } else {
                    Source::PqChart
                };
                i += 1;
            }
            Some("--clip") => {
                o.source = Source::Clip(value);
                i += 1;
            }
            Some("--caps") => {
                o.caps = match value.split_once(':') {
                    Some(("hdr10", peak)) => peak.parse().ok().map(DisplayCaps::hdr10),
                    Some(("hlg", peak)) => peak.parse().ok().map(DisplayCaps::hlg),
                    Some(("scrgb", peak)) => peak.parse().ok().map(DisplayCaps::scrgb),
                    _ if value == "sdr" => Some(DisplayCaps::sdr()),
                    _ => None,
                };
                i += 1;
            }
            Some("--seconds") => {
                o.seconds = value.parse().unwrap_or(o.seconds);
                i += 1;
            }
            Some("--connector") => {
                o.connector = value;
                i += 1;
            }
            Some("--dump") => {
                o.dump = Some(value);
                i += 1;
            }
            other => eprintln!("ignored argument {other:?}"),
        }
        i += 1;
    }
    o
}

fn ycbcr10(rgb: [f32; 3]) -> [u16; 3] {
    let y = 0.2627 * rgb[0] + 0.6780 * rgb[1] + 0.0593 * rgb[2];
    let cb = (rgb[2] - y) / 1.8814;
    let cr = (rgb[0] - y) / 1.4746;
    [
        (64.0 + 876.0 * y).round() as u16,
        (512.0 + 896.0 * cb).round() as u16,
        (512.0 + 896.0 * cr).round() as u16,
    ]
}

pub fn chart_regions(hlg: bool) -> Vec<(u32, u32, u32, u32, [f32; 3])> {
    let mut out = Vec::new();
    let encode = |nits: f32| pq_inverse_eotf(nits);
    let steps: Vec<f32> = if hlg {
        HLG_STEPS.to_vec()
    } else {
        PQ_STEPS.iter().map(|n| encode(*n)).collect()
    };
    let n = steps.len() as u32;
    for (i, e) in steps.iter().enumerate() {
        let i = i as u32;
        out.push((
            i * CHART_W / n,
            0,
            (i + 1) * CHART_W / n,
            CHART_H / 3,
            [*e; 3],
        ));
    }
    let white = if hlg { 0.75 } else { encode(203.0) };
    let bright = if hlg { 1.0 } else { encode(1000.0) };
    let patches = [
        [white, 0.0, 0.0],
        [0.0, white, 0.0],
        [0.0, 0.0, white],
        [white; 3],
        [bright; 3],
    ];
    for (i, c) in patches.iter().enumerate() {
        let i = i as u32;
        out.push((
            i * CHART_W / 5,
            CHART_H / 3,
            (i + 1) * CHART_W / 5,
            2 * CHART_H / 3,
            *c,
        ));
    }
    let ramp_y = 2 * CHART_H / 3;
    for x in (0..CHART_W).step_by(2) {
        let t = x as f32 / (CHART_W - 1) as f32;
        let e = if hlg {
            hlg_oetf(t * t)
        } else {
            encode(10000.0 * t.powi(4))
        };
        out.push((x, ramp_y, x + 2, CHART_H, [e; 3]));
    }
    out
}

fn chart_frame(hlg: bool) -> CpuFrame {
    let (w, h) = (CHART_W as usize, CHART_H as usize);
    let mut luma = vec![64u16 << 6; w * h];
    let mut uv = vec![512u16 << 6; w * h / 2];
    for (x0, y0, x1, y1, rgb) in chart_regions(hlg) {
        let [y, cb, cr] = ycbcr10(rgb);
        for row in y0..y1 {
            for col in x0..x1 {
                if let Some(p) = luma.get_mut(row as usize * w + col as usize) {
                    *p = y << 6;
                }
                if row % 2 == 0 && col % 2 == 0 {
                    let at = (row as usize / 2) * w + col as usize;
                    if let Some(p) = uv.get_mut(at) {
                        *p = cb << 6;
                    }
                    if let Some(p) = uv.get_mut(at + 1) {
                        *p = cr << 6;
                    }
                }
            }
        }
    }
    let plane = |v: &[u16]| Plane {
        data: v.iter().flat_map(|s| s.to_le_bytes()).collect(),
        stride: w * 2,
    };
    CpuFrame::new(
        PixelFormat::P010,
        CHART_W,
        CHART_H,
        vec![plane(&luma), plane(&uv)],
    )
}

fn chart_colour(hlg: bool) -> ColourInfo {
    ColourInfo {
        primaries: Primaries::Bt2020,
        transfer: if hlg { Transfer::Hlg } else { Transfer::Pq },
        matrix: Matrix::Bt2020NonConstant,
        range: Range::Limited,
        bit_depth: 10,
        mastering: (!hlg).then_some(MasteringDisplay {
            red: (0.708, 0.292),
            green: (0.170, 0.797),
            blue: (0.131, 0.046),
            white: (0.3127, 0.3290),
            max_nits: 1000.0,
            min_nits: 0.0001,
        }),
        content_light: (!hlg).then_some(ContentLight {
            max_cll: 1000,
            max_fall: 400,
        }),
        width: CHART_W,
        ..Default::default()
    }
}

struct Gpu {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    renderer: VideoRenderer,
    params: ColorParams,
    display: DisplayCaps,
    texture: Option<VideoTexture>,
}

struct App {
    opts: Options,
    instance: wgpu::Instance,
    gpu: Option<Gpu>,
    frames: Vec<(CpuFrame, Duration)>,
    colour: ColourInfo,
    chart: Option<bool>,
    started: Option<Instant>,
    presented: u64,
    dumped: bool,
    exit_code: i32,
}

fn report(key: &str, value: impl std::fmt::Display) {
    println!("{key}: {value}");
}

impl App {
    fn setup(&mut self, event_loop: &ActiveEventLoop) -> Result<Gpu, String> {
        let attrs = Window::default_attributes()
            .with_title("lumina hdr display check")
            .with_fullscreen(Some(Fullscreen::Borderless(None)));
        let window = Arc::new(event_loop.create_window(attrs).map_err(|e| e.to_string())?);
        let surface = self
            .instance
            .create_surface(window.clone())
            .map_err(|e| e.to_string())?;
        let bus = connector_pci_bus(&self.opts.connector);
        let adapters = pollster::block_on(self.instance.enumerate_adapters(wgpu::Backends::VULKAN));
        let adapter = adapters
            .into_iter()
            .filter(|a| a.is_surface_supported(&surface))
            .find(|a| {
                let info = a.get_info();
                bus.as_deref()
                    .is_none_or(|b| info.device_pci_bus_id.eq_ignore_ascii_case(b))
            })
            .ok_or("no Vulkan adapter for the display's GPU")?;
        let info = adapter.get_info();
        report(
            "adapter",
            format!(
                "{} {} bus {}",
                info.name, info.driver_info, info.device_pci_bus_id
            ),
        );
        let caps = surface.get_capabilities(&adapter);
        for f in &caps.format_capabilities {
            report(
                "surface format",
                format!("{:?} {:?}", f.format, f.color_spaces),
            );
        }
        let edid = read_connector_edid(&self.opts.connector);
        let edid_hdr = edid.as_deref().and_then(parse_edid_hdr);
        report("edid hdr", format!("{edid_hdr:?}"));
        let probed = display_caps(edid_hdr.as_ref(), surface_hdr(&caps));
        report("probed caps", format!("{probed:?}"));
        let display = self.opts.caps.unwrap_or(probed);
        report("using caps", format!("{display:?}"));
        let (format, color_space) =
            surface_format_for(&display, &caps).ok_or("surface has no format for these caps")?;
        let desc = wgpu::DeviceDescriptor {
            required_features: wgpu::Features::TEXTURE_FORMAT_16BIT_NORM,
            ..Default::default()
        };
        let (device, queue) = match open_device_with_hdr_metadata(&adapter, &desc) {
            Some(pair) => {
                report("VK_EXT_hdr_metadata", "enabled");
                pair
            }
            None => {
                report("VK_EXT_hdr_metadata", "not available");
                pollster::block_on(adapter.request_device(&desc)).map_err(|e| e.to_string())?
            }
        };
        let size = window.inner_size();
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            format,
            color_space,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: wgpu::CompositeAlphaMode::Opaque,
            view_formats: vec![],
        };
        surface.configure(&device, &config);
        report(
            "asked swapchain",
            format!(
                "{format:?} {color_space:?} {}x{}",
                config.width, config.height
            ),
        );
        let meta = output_hdr_metadata(&self.colour, &display);
        report("output hdr metadata", format!("{meta:?}"));
        if let Some(m) = &meta {
            report(
                "vkSetHdrMetadataEXT",
                set_hdr_metadata(&device, &surface, m),
            );
        }
        let renderer = VideoRenderer::new(&device, format).map_err(|e| e.to_string())?;
        let params = ColorParams::from_colour(&self.colour, &display)
            .map_err(|status| format!("plan refused: {status:?}"))?;
        report(
            "plan",
            format!(
                "{:?}",
                lumina_video_core::colour::plan(&self.colour, &display)
            ),
        );
        report("tone params", format!("{:?}", params.tone));
        Ok(Gpu {
            window,
            surface,
            device,
            queue,
            config,
            renderer,
            params,
            display,
            texture: None,
        })
    }

    fn frame_at(&self, elapsed: Duration) -> Option<&CpuFrame> {
        let total = self.frames.last()?.1;
        let t = if total.is_zero() {
            Duration::ZERO
        } else {
            Duration::from_secs_f64(elapsed.as_secs_f64() % total.as_secs_f64().max(0.001))
        };
        self.frames
            .iter()
            .rev()
            .find(|(_, pts)| *pts <= t)
            .or(self.frames.first())
            .map(|(f, _)| f)
    }

    fn draw(&mut self) -> Result<(), String> {
        let elapsed = self.started.get_or_insert_with(Instant::now).elapsed();
        let frame = self.frame_at(elapsed).cloned();
        let Some(gpu) = self.gpu.as_mut() else {
            return Ok(());
        };
        if let Some(frame) = frame {
            let reuse = gpu.texture.take();
            gpu.texture = Some(
                gpu.renderer
                    .import_frame(&gpu.device, &gpu.queue, &DecodedFrame::Cpu(frame), reuse)
                    .map_err(|e| e.to_string())?,
            );
        }
        let surface_texture = match gpu.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t)
            | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            other => {
                eprintln!("surface: {other:?}, reconfiguring");
                gpu.surface.configure(&gpu.device, &gpu.config);
                return Ok(());
            }
        };
        let view = surface_texture.texture.create_view(&Default::default());
        let mut enc = gpu.device.create_command_encoder(&Default::default());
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
            if let Some(tex) = &gpu.texture {
                gpu.renderer.draw_placed(
                    &gpu.queue,
                    &mut pass,
                    tex,
                    gpu.params,
                    Placement {
                        mode: AspectMode::Fit,
                        pixel_aspect: 1.0,
                        target_width: gpu.config.width as f32,
                        target_height: gpu.config.height as f32,
                    },
                );
            }
        }
        let dump = if !self.dumped && elapsed > Duration::from_secs(1) {
            self.dumped = true;
            Some(readback(&gpu.device, &mut enc, &surface_texture.texture))
        } else {
            None
        };
        gpu.queue.submit([enc.finish()]);
        if let Some((buffer, padded)) = dump {
            let texels = finish_readback(&gpu.device, &buffer, padded, &gpu.config);
            let chart = self.chart.map(|hlg| (hlg, gpu.params));
            print_samples(&texels, &gpu.config, self.opts.dump.as_deref(), chart);
        }
        gpu.window.pre_present_notify();
        gpu.queue.present(surface_texture);
        self.presented += 1;
        Ok(())
    }
}

fn readback(
    device: &wgpu::Device,
    enc: &mut wgpu::CommandEncoder,
    texture: &wgpu::Texture,
) -> (wgpu::Buffer, u32) {
    let bpp = texture.format().target_pixel_byte_cost().unwrap_or(4);
    let padded = (texture.width() * bpp).div_ceil(256) * 256;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("swapchain readback"),
        size: padded as u64 * texture.height() as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    enc.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: None,
            },
        },
        texture.size(),
    );
    (buffer, padded)
}

fn finish_readback(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    padded: u32,
    config: &wgpu::SurfaceConfiguration,
) -> Vec<[f32; 3]> {
    let slice = buffer.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    if device.poll(wgpu::PollType::wait_indefinitely()).is_err() {
        return Vec::new();
    }
    let Ok(data) = slice.get_mapped_range() else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity((config.width * config.height) as usize);
    for y in 0..config.height as usize {
        for x in 0..config.width as usize {
            let at = y * padded as usize;
            out.push(decode_texel(&data, at, x, config.format));
        }
    }
    out
}

fn decode_texel(data: &[u8], row: usize, x: usize, format: wgpu::TextureFormat) -> [f32; 3] {
    match format {
        wgpu::TextureFormat::Rgb10a2Unorm => {
            let at = row + x * 4;
            let Some(b) = data.get(at..at + 4) else {
                return [0.0; 3];
            };
            let v = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            [
                (v & 0x3ff) as f32 / 1023.0,
                ((v >> 10) & 0x3ff) as f32 / 1023.0,
                ((v >> 20) & 0x3ff) as f32 / 1023.0,
            ]
        }
        wgpu::TextureFormat::Bgra8Unorm => {
            let at = row + x * 4;
            let Some(b) = data.get(at..at + 4) else {
                return [0.0; 3];
            };
            [
                b[2] as f32 / 255.0,
                b[1] as f32 / 255.0,
                b[0] as f32 / 255.0,
            ]
        }
        _ => {
            let at = row + x * 4;
            let Some(b) = data.get(at..at + 4) else {
                return [0.0; 3];
            };
            [
                b[0] as f32 / 255.0,
                b[1] as f32 / 255.0,
                b[2] as f32 / 255.0,
            ]
        }
    }
}

fn print_samples(
    texels: &[[f32; 3]],
    config: &wgpu::SurfaceConfiguration,
    dump: Option<&str>,
    chart: Option<(bool, ColorParams)>,
) {
    let (w, h) = (config.width as f32, config.height as f32);
    let scale = (w / CHART_W as f32).min(h / CHART_H as f32);
    let (ox, oy) = (
        (w - CHART_W as f32 * scale) / 2.0,
        (h - CHART_H as f32 * scale) / 2.0,
    );
    let at = |cx: f32, cy: f32| {
        let x = (ox + cx * scale) as usize;
        let y = (oy + cy * scale) as usize;
        texels
            .get(y * config.width as usize + x)
            .copied()
            .unwrap_or([0.0; 3])
    };
    let row = CHART_H as f32 / 6.0;
    let regions = chart.map(|(hlg, params)| (chart_regions(hlg), params));
    let expected = |cx: f32, cy: f32| -> Option<[f32; 3]> {
        let (regions, params) = regions.as_ref()?;
        let (x, y) = (cx as u32, cy as u32);
        let (.., rgb) = regions
            .iter()
            .find(|(x0, y0, x1, y1, _)| x >= *x0 && x < *x1 && y >= *y0 && y < *y1)?;
        let [yy, cb, cr] = ycbcr10(*rgb);
        let y = (yy as f32 - 64.0) / 876.0;
        let cb = (cb as f32 - 512.0) / 896.0;
        let cr = (cr as f32 - 512.0) / 896.0;
        let decoded = [
            (y + 1.4746 * cr).clamp(0.0, 1.0),
            (y - 0.16455 * cb - 0.57135 * cr).clamp(0.0, 1.0),
            (y + 1.8814 * cb).clamp(0.0, 1.0),
        ];
        let tone = params
            .tone
            .unwrap_or_else(lumina_video_core::tonemap::ToneParams::identity);
        Some(lumina_video_core::tonemap::convert(decoded, &tone))
    };
    let mut worst = 0.0f32;
    let mut line = |label: String, cx: f32, cy: f32| {
        let v = at(cx, cy);
        let want = expected(cx, cy);
        let diff = want.map(|w| {
            (0..3)
                .map(|i| ((v[i] - w[i].clamp(0.0, 1.0)) * 1023.0).abs())
                .fold(0.0f32, f32::max)
        });
        if let Some(d) = diff {
            worst = worst.max(d);
        }
        let nits = v.map(lumina_video_core::tonemap::pq_eotf);
        println!(
            "sample {label}: 10 bit {} {} {} (as PQ {:.1} {:.1} {:.1} nits) cpu reference {} diff {:.1} codes",
            (v[0] * 1023.0).round(),
            (v[1] * 1023.0).round(),
            (v[2] * 1023.0).round(),
            nits[0],
            nits[1],
            nits[2],
            want.map(|w| format!("{:.0} {:.0} {:.0}", w[0] * 1023.0, w[1] * 1023.0, w[2] * 1023.0))
                .unwrap_or_default(),
            diff.unwrap_or(0.0)
        );
    };
    let steps = if chart.is_some_and(|(hlg, _)| hlg) {
        HLG_STEPS.len()
    } else {
        PQ_STEPS.len()
    };
    for i in 0..steps {
        let cx = (i as f32 + 0.5) * CHART_W as f32 / steps as f32;
        line(format!("step {i}"), cx, row);
    }
    for (i, name) in ["red", "green", "blue", "white", "bright"]
        .iter()
        .enumerate()
    {
        let cx = (i as f32 + 0.5) * CHART_W as f32 / 5.0;
        line(format!("patch {name}"), cx, CHART_H as f32 / 2.0);
    }
    for i in 0..8 {
        let cx = (i as f32 + 0.5) * CHART_W as f32 / 8.0;
        line(format!("ramp {i}"), cx, CHART_H as f32 * 5.0 / 6.0);
    }
    if regions.is_some() {
        println!("worst difference from the cpu reference: {worst:.1} codes of 1023");
    }
    if let Some(path) = dump {
        let mut ppm = format!("P6\n{} {}\n65535\n", config.width, config.height).into_bytes();
        for t in texels {
            for c in t {
                ppm.extend(((c.clamp(0.0, 1.0) * 65535.0).round() as u16).to_be_bytes());
            }
        }
        if let Err(e) = std::fs::write(path, ppm) {
            eprintln!("dump {path}: {e}");
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }
        match self.setup(event_loop) {
            Ok(gpu) => {
                gpu.window.request_redraw();
                self.gpu = Some(gpu);
            }
            Err(e) => {
                eprintln!("setup failed: {e}");
                self.exit_code = 1;
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(gpu) = self.gpu.as_mut() {
                    gpu.config.width = size.width.max(1);
                    gpu.config.height = size.height.max(1);
                    gpu.surface.configure(&gpu.device, &gpu.config);
                    report("resized", format!("{}x{}", size.width, size.height));
                    if let Some(m) = output_hdr_metadata(&self.colour, &gpu.display) {
                        set_hdr_metadata(&gpu.device, &gpu.surface, &m);
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                if let Err(e) = self.draw() {
                    eprintln!("draw failed: {e}");
                    self.exit_code = 1;
                    event_loop.exit();
                    return;
                }
                let done = self
                    .started
                    .is_some_and(|s| s.elapsed().as_secs_f32() >= self.opts.seconds);
                if done {
                    report("presented frames", self.presented);
                    event_loop.exit();
                } else if let Some(gpu) = &self.gpu {
                    gpu.window.request_redraw();
                }
            }
            _ => {}
        }
    }
}

fn load_clip(path: &str) -> Result<(Vec<(CpuFrame, Duration)>, ColourInfo), String> {
    use lumina_video_core::media_backend::default_providers;
    use lumina_video_core::media_decoder::MediaVideoDecoder;
    let providers = default_providers().ok_or("no media providers")?;
    let mut d =
        MediaVideoDecoder::open_with(path, Arc::new(providers), true).map_err(|e| e.to_string())?;
    let mut frames = Vec::new();
    while frames.len() < 240 {
        match d.decode_next() {
            Ok(Some(f)) => {
                if let DecodedFrame::Cpu(cpu) = f.frame {
                    frames.push((cpu, f.pts));
                }
            }
            Ok(None) => break,
            Err(e) => return Err(e.to_string()),
        }
    }
    let colour = d.colour().ok_or("clip has no colour info")?;
    if let Some((first, _)) = frames.first() {
        report(
            "clip",
            format!(
                "{path}: {} frames {:?} {}x{}",
                frames.len(),
                first.format,
                first.width,
                first.height
            ),
        );
    }
    Ok((frames, colour))
}

pub fn run() {
    let opts = parse_args();
    let (frames, colour) = match &opts.source {
        Source::PqChart => (
            vec![(chart_frame(false), Duration::ZERO)],
            chart_colour(false),
        ),
        Source::HlgChart => (
            vec![(chart_frame(true), Duration::ZERO)],
            chart_colour(true),
        ),
        Source::Clip(path) => match load_clip(path) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("clip: {e}");
                std::process::exit(1);
            }
        },
    };
    report("source colour", format!("{colour:?}"));
    let event_loop = match EventLoop::new() {
        Ok(l) => l,
        Err(e) => {
            eprintln!("event loop: {e}");
            std::process::exit(1);
        }
    };
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_with_display_handle(Box::new(
            event_loop.owned_display_handle(),
        ))
    });
    let chart = match &opts.source {
        Source::PqChart => Some(false),
        Source::HlgChart => Some(true),
        Source::Clip(_) => Some(colour.transfer == Transfer::Hlg),
    };
    let mut app = App {
        opts,
        instance,
        gpu: None,
        frames,
        colour,
        chart,
        started: None,
        presented: 0,
        dumped: false,
        exit_code: 0,
    };
    if let Err(e) = event_loop.run_app(&mut app) {
        eprintln!("event loop: {e}");
        app.exit_code = 1;
    }
    let code = app.exit_code;
    drop(app);
    std::process::exit(code);
}
