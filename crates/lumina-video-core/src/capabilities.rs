#[cfg(any(feature = "hwmedia", feature = "ffmpeg"))]
use crate::playback_plan::DecoderCaps;

pub const UNBOUNDED: u32 = u32::MAX;

#[cfg(any(
    target_os = "linux",
    target_os = "macos",
    target_os = "android",
    target_os = "ios"
))]
pub fn gpu_caps(adapter: &wgpu::Adapter, device: &wgpu::Device) -> crate::playback_plan::GpuCaps {
    let features = device.features();
    let rgb10 = adapter
        .get_texture_format_features(wgpu::TextureFormat::Rgb10a2Unorm)
        .allowed_usages
        .contains(wgpu::TextureUsages::RENDER_ATTACHMENT);
    crate::playback_plan::GpuCaps {
        name: adapter.get_info().name,
        texture_format_16bit_norm: features.contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM),
        rgb10a2_surface: rgb10,
        max_texture_dimension: device.limits().max_texture_dimension_2d,
    }
}

#[cfg(any(
    target_os = "linux",
    target_os = "macos",
    target_os = "android",
    target_os = "ios"
))]
pub fn wanted_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    adapter.features() & wgpu::Features::TEXTURE_FORMAT_16BIT_NORM
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[derive(Debug, Clone, Default)]
pub struct GpuSelection {
    pub pci_bus: Option<String>,
    pub masked: wgpu::Features,
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
pub fn open_gpu(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'_>>,
    selection: &GpuSelection,
) -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue), String> {
    let masked = selection.masked;
    let adapter = match selection.pci_bus.as_deref().filter(|b| !b.is_empty()) {
        Some(bus) => pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN))
            .into_iter()
            .find(|a| a.get_info().device_pci_bus_id.eq_ignore_ascii_case(bus))
            .ok_or_else(|| format!("no adapter at pci {bus}"))?,
        None => pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            force_fallback_adapter: false,
            compatible_surface: surface,
            apply_limit_buckets: false,
        }))
        .map_err(|e| format!("no adapter: {e}"))?,
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("lumina"),
        required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
        required_features: wanted_features(&adapter) - masked,
        ..Default::default()
    }))
    .map_err(|e| format!("no device: {e}"))?;
    note_opened(&adapter, &device);
    Ok((adapter, device, queue))
}

static OPENED: std::sync::Mutex<Option<crate::playback_plan::GpuCaps>> = std::sync::Mutex::new(None);

#[cfg(any(
    target_os = "linux",
    target_os = "macos",
    target_os = "android",
    target_os = "ios"
))]
pub fn note_opened(adapter: &wgpu::Adapter, device: &wgpu::Device) {
    *OPENED.lock().unwrap_or_else(|e| e.into_inner()) = Some(gpu_caps(adapter, device));
}

pub fn opened_gpu() -> Option<crate::playback_plan::GpuCaps> {
    OPENED.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

pub fn ten_bit_native() -> bool {
    opened_gpu().is_none_or(|g| g.texture_format_16bit_norm)
}

#[cfg(feature = "hwmedia")]
pub fn hardware_decoders(caps: &hwmedia::Capabilities) -> Vec<DecoderCaps> {
    caps.entries
        .iter()
        .filter(|e| {
            e.media == hwmedia::Media::Video
                && e.direction == hwmedia::Direction::Decode
                && e.implementation == hwmedia::Implementation::Hardware
        })
        .map(|e| DecoderCaps {
            name: format!("{} {}", e.provider, e.codec.name()),
            hardware: true,
            codec: e.codec.name().to_string(),
            max_width: if e.max_width == 0 { UNBOUNDED } else { e.max_width },
            max_height: if e.max_height == 0 { UNBOUNDED } else { e.max_height },
            bit_depths: e.bit_depths.clone(),
        })
        .collect()
}

#[cfg(feature = "ffmpeg")]
pub fn software_decoders() -> Vec<DecoderCaps> {
    use ffmpeg_next as ffmpeg;
    let ids = [
        ("h264", ffmpeg::codec::Id::H264),
        ("hevc", ffmpeg::codec::Id::HEVC),
        ("av1", ffmpeg::codec::Id::AV1),
        ("vp8", ffmpeg::codec::Id::VP8),
        ("vp9", ffmpeg::codec::Id::VP9),
        ("mpeg2", ffmpeg::codec::Id::MPEG2VIDEO),
    ];
    ids.into_iter()
        .filter_map(|(name, id)| {
            let codec = ffmpeg::decoder::find(id)?;
            let mut depths: Vec<u8> = codec
                .video()
                .ok()
                .and_then(|v| v.formats())
                .map(|formats| formats.map(|f| f.descriptor().map(|d| depth_of_format_name(d.name())).unwrap_or(8)).collect())
                .unwrap_or_default();
            depths.sort_unstable();
            depths.dedup();
            Some(DecoderCaps {
                name: format!("software {name}"),
                hardware: false,
                codec: name.to_string(),
                max_width: UNBOUNDED,
                max_height: UNBOUNDED,
                bit_depths: depths,
            })
        })
        .collect()
}

pub fn depth_of_format_name(name: &str) -> u8 {
    let deep = |d: &str| {
        ["le", "be"].iter().any(|e| name.contains(&format!("{d}{e}")))
            || name.contains(&format!("p0{d}"))
    };
    if deep("12") {
        12
    } else if deep("10") {
        10
    } else {
        8
    }
}

#[cfg(all(feature = "hwmedia", feature = "ffmpeg"))]
pub fn video_decoders(caps: &hwmedia::Capabilities) -> Vec<DecoderCaps> {
    let mut out = hardware_decoders(caps);
    out.extend(software_decoders());
    out
}

#[cfg(feature = "device-audio")]
pub fn sink_range(
    device: &cpal::Device,
) -> Result<crate::playback_plan::SinkRange, String> {
    use cpal::traits::DeviceTrait;
    let configs: Vec<_> = device
        .supported_output_configs()
        .map_err(|e| format!("{e}"))?
        .collect();
    if configs.is_empty() {
        return Err("the device lists no output configs".into());
    }
    let range = |v: Option<u32>| v.ok_or_else(|| "the configs carry no range".to_string());
    let min_rate = range(configs.iter().map(|c| c.min_sample_rate()).min())?;
    let max_rate = range(configs.iter().map(|c| c.max_sample_rate()).max())?;
    let max_channels = range(configs.iter().map(|c| u32::from(c.channels())).max())?;
    let buffer_frames = configs.iter().find_map(|c| match c.buffer_size() {
        cpal::SupportedBufferSize::Range { min, max } => Some((*min, *max)),
        cpal::SupportedBufferSize::Unknown => None,
    });
    Ok(crate::playback_plan::SinkRange {
        name: crate::audio_output::device_name_of(device),
        caps: crate::audio_policy::SinkCaps::pcm(max_channels),
        rates: Some((min_rate, max_rate)),
        buffer_frames,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "hwmedia")]
    fn entry(
        codec: hwmedia::Codec,
        implementation: hwmedia::Implementation,
        depths: &[u8],
    ) -> hwmedia::CodecCaps {
        let mut e = hwmedia::CodecCaps::new(
            hwmedia::Media::Video,
            hwmedia::Direction::Decode,
            codec,
            implementation,
        );
        e.provider = "fake".into();
        e.bit_depths = depths.to_vec();
        e
    }

    #[cfg(feature = "hwmedia")]
    #[test]
    fn only_hardware_video_decode_entries_become_hardware_decoders() {
        let mut caps = hwmedia::Capabilities::empty("fake");
        caps.entries
            .push(entry(hwmedia::Codec::Hevc, hwmedia::Implementation::Hardware, &[8, 10]));
        caps.entries
            .push(entry(hwmedia::Codec::H264, hwmedia::Implementation::NotHardware, &[8]));
        let found = hardware_decoders(&caps);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].codec, "hevc");
        assert!(found[0].hardware);
        assert_eq!(found[0].bit_depths, vec![8, 10]);
        assert_eq!(found[0].max_width, UNBOUNDED);
    }

    #[cfg(all(feature = "hwmedia", feature = "ffmpeg"))]
    #[test]
    fn a_hardware_only_hevc_set_still_plays_h264_through_the_builds_software_decoder() {
        use crate::colour::ColourInfo;
        use crate::playback_plan::*;
        let mut caps = hwmedia::Capabilities::empty("fake");
        caps.entries
            .push(entry(hwmedia::Codec::Hevc, hwmedia::Implementation::Hardware, &[8, 10]));
        let decoders = video_decoders(&caps);
        let inputs = PlaybackInputs {
            video: Some(VideoSource {
                codec: "h264".into(),
                width: 1920,
                height: 1080,
                frame_rate: 25.0,
                interlaced: false,
                colour: ColourInfo {
                    bit_depth: 8,
                    ..Default::default()
                },
            }),
            audio: None,
            video_decoders: decoders,
            audio_decoders: vec![],
            gpu: GpuCaps {
                name: "test".into(),
                texture_format_16bit_norm: false,
                rgb10a2_surface: false,
                max_texture_dimension: 8192,
            },
            display: DisplayModes {
                caps: crate::colour::DisplayCaps::sdr(),
                surface: Some(Default::default()),
                refresh_mhz: vec![],
                link_bit_depths: vec![8],
            },
            sink: SinkRange {
                name: "test sink".into(),
                caps: crate::audio_policy::SinkCaps::pcm(2),
                rates: None,
                buffer_frames: None,
            },
            sink_unread: None,
            preference: Default::default(),
            preferred_language: None,
            buffer_history: Default::default(),
        };
        let chosen = plan(&inputs, &[]).video.unwrap().unwrap().decoder;
        assert!(!chosen.hardware);
        assert_eq!(chosen.codec, "h264");
    }

    #[cfg(feature = "ffmpeg")]
    #[test]
    fn the_build_lists_its_software_decoders_with_their_bit_depths() {
        let found = software_decoders();
        assert!(found.iter().all(|d| !d.hardware));
        assert!(found.iter().any(|d| d.codec == "h264" && d.accepts_depth(8)));
    }

    #[test]
    fn a_device_opened_by_lumina_reports_its_own_features_in_the_gpu_caps() {
        let instance = wgpu::Instance::default();
        let Ok((adapter, device, _queue)) = open_gpu(&instance, None, &GpuSelection::default()) else {
            return;
        };
        let caps = gpu_caps(&adapter, &device);
        assert_eq!(
            caps.texture_format_16bit_norm,
            device.features().contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM)
        );
        assert_eq!(
            caps.max_texture_dimension,
            device.limits().max_texture_dimension_2d
        );
        assert_eq!(wanted_features(&adapter) & !adapter.features(), wgpu::Features::empty());
    }

    #[test]
    fn a_masked_device_reports_no_16_bit_textures_and_the_plan_takes_half_float_planes() {
        let instance = wgpu::Instance::default();
        let Ok((adapter, device, _queue)) = open_gpu(
            &instance,
            None,
            &GpuSelection {
                pci_bus: None,
                masked: wgpu::Features::TEXTURE_FORMAT_16BIT_NORM,
            },
        ) else {
            return;
        };
        let caps = gpu_caps(&adapter, &device);
        assert!(!caps.texture_format_16bit_norm);
        let (path, planes) = crate::playback_plan::ten_bit_layout(caps.texture_format_16bit_norm);
        assert_eq!(path, crate::playback_plan::ColourPath::TenBitInHalfFloat);
        assert_eq!(
            planes,
            [
                crate::playback_plan::PlaneFormat::R16Float,
                crate::playback_plan::PlaneFormat::Rg16Float
            ]
        );
    }

    #[test]
    fn a_sink_with_no_buffer_history_is_planned_at_its_smallest_reported_size_and_says_so() {
        let d = crate::audio_buffer::decide("x", Some((128, 256)), &Default::default());
        assert_eq!(d.choice, crate::audio_buffer::BufferChoice::Fixed(128));
        assert!(d.reason.contains("smallest size it reports"));
    }

    #[test]
    fn bit_depth_is_read_from_the_pixel_format_name() {
        assert_eq!(depth_of_format_name("yuv420p"), 8);
        assert_eq!(depth_of_format_name("nv12"), 8);
        assert_eq!(depth_of_format_name("yuv420p10le"), 10);
        assert_eq!(depth_of_format_name("p010le"), 10);
        assert_eq!(depth_of_format_name("yuv420p12le"), 12);
    }
}
