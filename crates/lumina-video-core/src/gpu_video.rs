use std::borrow::Cow;

use crate::video::{CpuFrame, DecodedFrame, PixelFormat, Plane};

const COPY_ALIGN: u32 = 256;

#[derive(Debug)]
pub enum GpuVideoError {
    Unsupported(String),
    Import(String),
}

impl std::fmt::Display for GpuVideoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GpuVideoError::Unsupported(m) => write!(f, "unsupported frame: {m}"),
            GpuVideoError::Import(m) => write!(f, "frame import failed: {m}"),
        }
    }
}

impl std::error::Error for GpuVideoError {}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColorParams {
    pub full_range: bool,
    pub bt601: bool,
    pub bt2020: bool,
    pub tone: Option<crate::tonemap::ToneParams>,
    pub crop: [f32; 4],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Placement {
    pub mode: crate::media_info::AspectMode,
    pub pixel_aspect: f32,
    pub target_width: f32,
    pub target_height: f32,
}

impl Default for ColorParams {
    fn default() -> Self {
        Self {
            full_range: false,
            bt601: false,
            bt2020: false,
            tone: None,
            crop: [1.0, 1.0, 0.0, 0.0],
        }
    }
}

impl ColorParams {
    pub fn from_colour(
        colour: &crate::colour::ColourInfo,
        caps: &crate::colour::DisplayCaps,
    ) -> Result<Self, crate::colour::PlanStatus> {
        use crate::colour::{Matrix, PlanStatus};
        let plan = crate::colour::plan(colour, caps);
        match plan.status {
            PlanStatus::Render => {}
            other => return Err(other),
        }
        let resolved = colour.resolved();
        let matrix = match colour.dolby_vision.map(|d| d.base()) {
            Some(crate::colour::DolbyVisionBase::Hdr10)
            | Some(crate::colour::DolbyVisionBase::Hlg) => Matrix::Bt2020NonConstant,
            _ => resolved.matrix,
        };
        let source_min = colour.mastering.map(|m| m.min_nits).unwrap_or(0.0);
        Ok(Self {
            full_range: resolved.range == crate::colour::Range::Full,
            bt601: matrix == Matrix::Bt601,
            bt2020: matches!(matrix, Matrix::Bt2020NonConstant | Matrix::Bt2020Constant),
            tone: Some(crate::tonemap::ToneParams::from_plan(
                &plan,
                source_min,
                caps.min_nits,
            )),
            ..Self::default()
        })
    }

    fn bytes(self) -> [u8; 96] {
        let t = self
            .tone
            .unwrap_or_else(crate::tonemap::ToneParams::identity);
        let source = match t.source {
            crate::colour::Transfer::Pq => 1.0f32,
            crate::colour::Transfer::Hlg => 2.0,
            _ => 0.0,
        };
        let output = match t.output {
            crate::colour::OutputEncoding::Srgb => 0.0f32,
            crate::colour::OutputEncoding::Pq => 1.0,
            crate::colour::OutputEncoding::Hlg => 2.0,
            crate::colour::OutputEncoding::ScrgbLinear => 3.0,
        };
        let words = [
            if self.full_range { 1.0f32 } else { 0.0 },
            if self.bt601 { 1.0f32 } else { 0.0 },
            if self.bt2020 { 1.0f32 } else { 0.0 },
            0.0,
            self.crop[0],
            self.crop[1],
            self.crop[2],
            self.crop[3],
            source,
            output,
            if t.tone_map { 1.0 } else { 0.0 },
            if t.gamut { 1.0 } else { 0.0 },
            t.source_peak,
            t.source_min,
            t.target_peak,
            t.target_min,
            t.sdr_white,
            t.hlg_gamma,
            0.0,
            0.0,
            crate::tonemap::pq_inverse_eotf(t.source_peak),
            crate::tonemap::pq_inverse_eotf(t.source_min),
            crate::tonemap::pq_inverse_eotf(t.target_peak),
            crate::tonemap::pq_inverse_eotf(t.target_min),
        ];
        let mut out = [0u8; 96];
        for (i, w) in words.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_ne_bytes());
        }
        out
    }
}

pub struct VideoTexture {
    planes: [wgpu::Texture; 3],
    bind_group: wgpu::BindGroup,
    width: u32,
    height: u32,
    format: PixelFormat,
    zero_copy: bool,
    keepalive: Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>,
}

impl VideoTexture {
    pub fn holds_surface_owner(&self) -> bool {
        self.keepalive.is_some()
    }

    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn format(&self) -> PixelFormat {
        self.format
    }

    pub fn is_zero_copy(&self) -> bool {
        self.zero_copy
    }

    pub fn planes(&self) -> &[wgpu::Texture; 3] {
        &self.planes
    }
}

pub struct VideoRenderer {
    device: wgpu::Device,
    sixteen_bit_planes: bool,
    pipeline_yuv420p: wgpu::RenderPipeline,
    pipeline_nv12: wgpu::RenderPipeline,
    pipeline_yuv420p10: wgpu::RenderPipeline,
    pipeline_p010: wgpu::RenderPipeline,
    pipeline_rgb: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    params: wgpu::Buffer,
    dummy: wgpu::Texture,
}

fn plane_sizes(format: PixelFormat, w: u32, h: u32) -> [(u32, u32); 3] {
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    match format {
        PixelFormat::Yuv420p => [(w, h), (cw, ch), (cw, ch)],
        PixelFormat::Yuv420p10 => [(w, h), (cw, ch), (cw, ch)],
        PixelFormat::Nv12 | PixelFormat::P010 => [(w, h), (cw, ch), (1, 1)],
        _ => [(w, h), (1, 1), (1, 1)],
    }
}

pub fn plane_formats(format: PixelFormat, float_planes: bool) -> [wgpu::TextureFormat; 3] {
    use crate::playback_plan::{ten_bit_layout, PlaneFormat as P};
    use wgpu::TextureFormat as F;
    let wgpu_of = |p: P| match p {
        P::R8 => F::R8Unorm,
        P::Rg8 => F::Rg8Unorm,
        P::R16Unorm => F::R16Unorm,
        P::Rg16Unorm => F::Rg16Unorm,
        P::R16Float => F::R16Float,
        P::Rg16Float => F::Rg16Float,
    };
    let [luma, chroma] = ten_bit_layout(!float_planes).1.map(wgpu_of);
    match format {
        PixelFormat::Yuv420p => [F::R8Unorm, F::R8Unorm, F::R8Unorm],
        PixelFormat::Nv12 => [F::R8Unorm, F::Rg8Unorm, F::R8Unorm],
        PixelFormat::Yuv420p10 => [luma, luma, luma],
        PixelFormat::P010 => [luma, chroma, luma],
        PixelFormat::Bgra => [F::Bgra8Unorm, F::R8Unorm, F::R8Unorm],
        PixelFormat::Rgba | PixelFormat::Rgb24 => [F::Rgba8Unorm, F::R8Unorm, F::R8Unorm],
    }
}

fn half_bits_of_ten_bit_code(code: u16) -> u16 {
    let value = ((code as u32) << 6) as f32 / 65535.0;
    if value == 0.0 {
        return 0;
    }
    let bits = value.to_bits();
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = bits & 0x7f_ffff;
    let rounded = mantissa + 0xfff + ((mantissa >> 13) & 1);
    let (exponent, mantissa) = if rounded & 0x80_0000 != 0 {
        (exponent + 1, 0)
    } else {
        (exponent, rounded >> 13)
    };
    ((exponent as u16) << 10) | mantissa as u16
}

fn ten_bit_as_half_float(frame: &CpuFrame) -> Option<CpuFrame> {
    let shift = match frame.format {
        PixelFormat::Yuv420p10 => 0,
        PixelFormat::P010 => 6,
        _ => return None,
    };
    let table: Vec<u16> = (0..1024u16).map(half_bits_of_ten_bit_code).collect();
    let sizes = plane_sizes(frame.format, frame.width, frame.height);
    let samples_per_texel = |i: usize| {
        if frame.format == PixelFormat::P010 && i == 1 {
            2
        } else {
            1
        }
    };
    let planes = frame
        .planes
        .iter()
        .enumerate()
        .map(|(i, plane)| {
            let row_samples = sizes[i].0 as usize * samples_per_texel(i);
            let rows = sizes[i].1 as usize;
            let mut data = vec![0u8; row_samples * rows * 2];
            for r in 0..rows {
                let Some(row) = plane.data.get(r * plane.stride..) else {
                    break;
                };
                let out = &mut data[r * row_samples * 2..(r + 1) * row_samples * 2];
                let (src, _) = row.as_chunks::<2>();
                let (dst, _) = out.as_chunks_mut::<2>();
                for (pair, dst) in src.iter().zip(dst.iter_mut()) {
                    let code = (u16::from_le_bytes(*pair) >> shift) & 1023;
                    *dst = table[code as usize].to_le_bytes();
                }
            }
            Plane {
                data,
                stride: row_samples * 2,
            }
        })
        .collect();
    Some(CpuFrame::new(frame.format, frame.width, frame.height, planes))
}

fn pad_rows(data: &[u8], stride: usize, row_bytes: usize, rows: u32) -> (u32, Cow<'_, [u8]>) {
    let aligned = (row_bytes as u32).div_ceil(COPY_ALIGN) * COPY_ALIGN;
    if stride == aligned as usize && data.len() >= stride * rows as usize {
        return (aligned, Cow::Borrowed(data));
    }
    let mut out = vec![0u8; aligned as usize * rows as usize];
    for r in 0..rows as usize {
        let start = r * stride;
        if start >= data.len() {
            break;
        }
        let end = (start + row_bytes).min(data.len());
        let dst = r * aligned as usize;
        out[dst..dst + (end - start)].copy_from_slice(&data[start..end]);
    }
    (aligned, Cow::Owned(out))
}

fn rgb24_to_rgba(data: &[u8], stride: usize, w: u32, h: u32) -> Vec<u8> {
    let mut out = vec![255u8; w as usize * h as usize * 4];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let s = y * stride + x * 3;
            let d = (y * w as usize + x) * 4;
            if s + 2 < data.len() {
                out[d] = data[s];
                out[d + 1] = data[s + 1];
                out[d + 2] = data[s + 2];
            } else {
                out[d] = 0;
                out[d + 1] = 0;
                out[d + 2] = 0;
            }
        }
    }
    out
}

impl VideoRenderer {
    /// Builds the renderer for a colour target.
    ///
    /// Shaders write gamma encoded values, so `*Srgb` targets would be encoded twice.
    /// They are refused with [`GpuVideoError::Unsupported`]; render to the matching
    /// non sRGB format (or a view of it) instead.
    pub fn new(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
    ) -> Result<Self, GpuVideoError> {
        if target_format.is_srgb() {
            return Err(GpuVideoError::Unsupported(format!(
                "sRGB target {target_format:?}: shaders write gamma encoded values, use {:?}",
                target_format.remove_srgb_suffix()
            )));
        }
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lumina_video_shader"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(include_str!("video.wgsl"))),
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("lumina_video_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lumina_video_params"),
            size: 96,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tex_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lumina_video_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(96),
                    },
                    count: None,
                },
                tex_entry(1),
                tex_entry(2),
                tex_entry(3),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("lumina_video_pipeline_layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let make = |entry: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target_format,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let dummy = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("lumina_video_dummy"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let sixteen_bit_planes = device
            .features()
            .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM);
        Ok(Self {
            device: device.clone(),
            pipeline_yuv420p: make("fs_yuv420p"),
            pipeline_nv12: make("fs_nv12"),
            pipeline_yuv420p10: make(if sixteen_bit_planes {
                "fs_yuv420p10"
            } else {
                "fs_yuv420p10_half"
            }),
            pipeline_p010: make("fs_p010"),
            pipeline_rgb: make("fs_rgb"),
            layout,
            sampler,
            params,
            dummy,
            sixteen_bit_planes,
        })
    }

    pub fn ten_bit_in_half_float_planes(&self) -> bool {
        !self.sixteen_bit_planes
    }

    pub fn set_color_params(&self, queue: &wgpu::Queue, params: ColorParams) {
        queue.write_buffer(&self.params, 0, &params.bytes());
    }

    fn bind(&self, device: &wgpu::Device, planes: &[wgpu::Texture; 3]) -> wgpu::BindGroup {
        self.bind_with(device, planes, &self.params)
    }

    fn bind_with(
        &self,
        device: &wgpu::Device,
        planes: &[wgpu::Texture; 3],
        params: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let view = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor::default());
        let (y, u, v) = (view(&planes[0]), view(&planes[1]), view(&planes[2]));
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lumina_video_bind_group"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&y),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&u),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&v),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        })
    }

    fn with_planes(
        &self,
        device: &wgpu::Device,
        planes: [wgpu::Texture; 3],
        width: u32,
        height: u32,
        format: PixelFormat,
        zero_copy: bool,
    ) -> VideoTexture {
        let bind_group = self.bind(device, &planes);
        VideoTexture {
            planes,
            bind_group,
            width,
            height,
            format,
            zero_copy,
            keepalive: None,
        }
    }

    fn allocate(
        &self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        format: PixelFormat,
    ) -> VideoTexture {
        let sizes = plane_sizes(format, width, height);
        let formats = plane_formats(format, !self.sixteen_bit_planes);
        let planes: [wgpu::Texture; 3] = std::array::from_fn(|i| {
            if i >= format.num_planes().max(1) {
                return self.dummy.clone();
            }
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("lumina_video_plane"),
                size: wgpu::Extent3d {
                    width: sizes[i].0.max(1),
                    height: sizes[i].1.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: formats[i],
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        });
        self.with_planes(device, planes, width, height, format, false)
    }

    fn upload_cpu(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &CpuFrame,
        reuse: Option<VideoTexture>,
    ) -> VideoTexture {
        let converted = (!self.sixteen_bit_planes)
            .then(|| ten_bit_as_half_float(frame))
            .flatten();
        let frame = converted.as_ref().unwrap_or(frame);
        let reusable = reuse.filter(|t| {
            !t.zero_copy
                && t.width == frame.width
                && t.height == frame.height
                && t.format == frame.format
        });
        let tex = reusable
            .unwrap_or_else(|| self.allocate(device, frame.width, frame.height, frame.format));
        let sizes = plane_sizes(frame.format, frame.width, frame.height);
        let bytes_per_texel = |i: usize| match (frame.format, i) {
            (PixelFormat::Nv12, 1) => 2usize,
            (PixelFormat::P010, 1) => 4,
            (PixelFormat::P010 | PixelFormat::Yuv420p10, _) => 2,
            (PixelFormat::Rgba | PixelFormat::Bgra | PixelFormat::Rgb24, 0) => 4,
            _ => 1,
        };
        let rgb24_converted: Option<Vec<u8>> = (frame.format == PixelFormat::Rgb24)
            .then(|| frame.plane(0))
            .flatten()
            .map(|p| rgb24_to_rgba(&p.data, p.stride, frame.width, frame.height));
        for (i, &(w, h)) in sizes.iter().enumerate().take(frame.format.num_planes()) {
            let Some(plane) = frame.plane(i) else {
                continue;
            };
            let (stride, data): (usize, &[u8]) = match &rgb24_converted {
                Some(rgba) => (w as usize * 4, rgba),
                None => (plane.stride, &plane.data),
            };
            let row_bytes = w as usize * bytes_per_texel(i);
            let (bpr, padded) = pad_rows(data, stride, row_bytes, h);
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex.planes[i],
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &padded,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bpr),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
        }
        tex
    }

    pub fn import_frame(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &DecodedFrame,
        reuse: Option<VideoTexture>,
    ) -> Result<VideoTexture, GpuVideoError> {
        match frame {
            DecodedFrame::Cpu(cpu) => Ok(self.upload_cpu(device, queue, cpu, reuse)),
            #[cfg(target_os = "linux")]
            DecodedFrame::Linux(surface) => match self.import_dmabuf(device, surface) {
                Ok(t) => Ok(t),
                Err(e) => match &surface.cpu_fallback {
                    Some(cpu) => {
                        tracing::debug!("dmabuf import failed, using cpu copy: {e}");
                        Ok(self.upload_cpu(device, queue, cpu, reuse))
                    }
                    None => Err(e),
                },
            },
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            DecodedFrame::MacOS(surface) => match self.import_iosurface(device, surface) {
                Ok(t) => Ok(t),
                Err(e) => match &surface.cpu_fallback {
                    Some(cpu) => {
                        tracing::debug!("iosurface import failed, using cpu copy: {e}");
                        Ok(self.upload_cpu(device, queue, cpu, reuse))
                    }
                    None => Err(e),
                },
            },
            #[allow(unreachable_patterns)]
            _ => Err(GpuVideoError::Unsupported(
                "no importer for this surface on this platform".into(),
            )),
        }
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn import_iosurface(
        &self,
        device: &wgpu::Device,
        surface: &crate::video::MacOSGpuSurface,
    ) -> Result<VideoTexture, GpuVideoError> {
        use crate::zero_copy::macos as zc;
        let err = |e: crate::zero_copy::ZeroCopyError| GpuVideoError::Import(e.to_string());
        let dummy = || self.dummy.clone();
        let planes: [wgpu::Texture; 3] = match surface.format {
            PixelFormat::Bgra => {
                // SAFETY: the surface's owner keeps the IOSurface alive.
                let t = unsafe {
                    zc::import_iosurface(
                        device,
                        surface.io_surface,
                        surface.width,
                        surface.height,
                        wgpu::TextureFormat::Bgra8Unorm,
                    )
                }
                .map_err(err)?;
                [t, dummy(), dummy()]
            }
            PixelFormat::Nv12 => {
                let (w, h) = (surface.width, surface.height);
                // SAFETY: the surface's owner keeps the IOSurface alive.
                let y = unsafe {
                    zc::import_iosurface_plane(
                        device,
                        surface.io_surface,
                        0,
                        w,
                        h,
                        wgpu::TextureFormat::R8Unorm,
                    )
                }
                .map_err(err)?;
                // SAFETY: the surface's owner keeps the IOSurface alive.
                let uv = unsafe {
                    zc::import_iosurface_plane(
                        device,
                        surface.io_surface,
                        1,
                        w.div_ceil(2),
                        h.div_ceil(2),
                        wgpu::TextureFormat::Rg8Unorm,
                    )
                }
                .map_err(err)?;
                [y, uv, dummy()]
            }
            other => {
                return Err(GpuVideoError::Unsupported(format!(
                    "iosurface format {other:?}"
                )))
            }
        };
        let mut texture = self.with_planes(
            device,
            planes,
            surface.width,
            surface.height,
            surface.format,
            true,
        );
        texture.keepalive = Some(surface.owner());
        Ok(texture)
    }

    #[cfg(target_os = "linux")]
    fn import_dmabuf(
        &self,
        device: &wgpu::Device,
        surface: &crate::video::LinuxGpuSurface,
    ) -> Result<VideoTexture, GpuVideoError> {
        use crate::zero_copy::linux as zc;
        let err = |e: crate::zero_copy::ZeroCopyError| GpuVideoError::Import(e.to_string());
        let modifier = if surface.modifier == zc::drm_modifiers::DRM_FORMAT_MOD_INVALID {
            zc::drm_modifiers::DRM_FORMAT_MOD_LINEAR
        } else {
            surface.modifier
        };
        let handles: Vec<_> = surface
            .planes
            .iter()
            .map(|p| zc::DmaBufPlaneHandle {
                fd: p.fd,
                offset: p.offset,
                stride: p.stride,
                size: p.size,
            })
            .collect();
        let dummy = || self.dummy.clone();
        let planes: [wgpu::Texture; 3] = match surface.format {
            PixelFormat::Rgba | PixelFormat::Bgra => {
                let fmt = if surface.format == PixelFormat::Rgba {
                    wgpu::TextureFormat::Rgba8Unorm
                } else {
                    wgpu::TextureFormat::Bgra8Unorm
                };
                let handle = zc::DmaBufHandle::single_plane(
                    surface.primary_fd(),
                    surface.primary_size(),
                    surface.primary_offset(),
                    surface.primary_stride(),
                    surface.modifier,
                );
                let t = unsafe {
                    zc::import_dmabuf(device, handle, surface.width, surface.height, fmt)
                }
                .map_err(err)?;
                [t, dummy(), dummy()]
            }
            PixelFormat::Nv12 | PixelFormat::Yuv420p => {
                let textures = if surface.is_single_fd {
                    unsafe {
                        zc::import_dmabuf_single_fd_multi_plane(
                            device,
                            surface.primary_fd(),
                            &handles,
                            surface.width,
                            surface.height,
                            surface.format,
                            modifier,
                        )
                    }
                } else {
                    let handle = zc::DmaBufHandle::new(handles, modifier);
                    unsafe {
                        zc::import_dmabuf_multi_plane(
                            device,
                            handle,
                            surface.width,
                            surface.height,
                            surface.format,
                        )
                    }
                }
                .map_err(err)?;
                let mut it = textures.into_iter();
                match (surface.format, it.next(), it.next(), it.next()) {
                    (PixelFormat::Nv12, Some(y), Some(uv), _) => [y, uv, dummy()],
                    (PixelFormat::Yuv420p, Some(y), Some(u), Some(v)) => [y, u, v],
                    _ => return Err(GpuVideoError::Import("missing planes".into())),
                }
            }
            PixelFormat::Rgb24 => {
                return Err(GpuVideoError::Unsupported("rgb24 dmabuf".into()));
            }
            PixelFormat::P010 | PixelFormat::Yuv420p10 => {
                return Err(GpuVideoError::Unsupported("10 bit dmabuf import".into()));
            }
        };
        let mut texture = self.with_planes(
            device,
            planes,
            surface.width,
            surface.height,
            surface.format,
            true,
        );
        texture.keepalive = Some(surface.owner());
        Ok(texture)
    }

    pub fn draw_placed(
        &self,
        _queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'_>,
        texture: &VideoTexture,
        color: ColorParams,
        placement: Placement,
    ) {
        let Placement {
            mode,
            pixel_aspect,
            target_width,
            target_height,
        } = placement;
        let (rect, crop) = crate::media_info::place_video(
            texture.width,
            texture.height,
            pixel_aspect,
            target_width,
            target_height,
            mode,
        );
        let params = wgpu::util::DeviceExt::create_buffer_init(
            &self.device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("lumina_video_draw_params"),
                contents: &ColorParams { crop, ..color }.bytes(),
                usage: wgpu::BufferUsages::UNIFORM,
            },
        );
        let bind_group = self.bind_with(&self.device, &texture.planes, &params);
        pass.set_viewport(rect.x, rect.y, rect.width, rect.height, 0.0, 1.0);
        self.draw_with(pass, texture, &bind_group);
        pass.set_viewport(0.0, 0.0, target_width, target_height, 0.0, 1.0);
    }

    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, texture: &VideoTexture) {
        self.draw_with(pass, texture, &texture.bind_group);
    }

    fn draw_with(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        texture: &VideoTexture,
        bind_group: &wgpu::BindGroup,
    ) {
        let pipeline = match texture.format {
            PixelFormat::Yuv420p => &self.pipeline_yuv420p,
            PixelFormat::Nv12 => &self.pipeline_nv12,
            PixelFormat::Yuv420p10 => &self.pipeline_yuv420p10,
            PixelFormat::P010 => &self.pipeline_p010,
            PixelFormat::Rgb24 | PixelFormat::Rgba | PixelFormat::Bgra => &self.pipeline_rgb,
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.draw(0..6, 0..1);
    }
}
