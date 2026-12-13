use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::audio_policy::{AudioCodec, OutputPreference, SinkCaps, TrackDesc};
use crate::capabilities::{
    gpu_caps, open_gpu, software_decoders, GpuSelection, UNBOUNDED,
};
use crate::colour::{DisplayCaps, DisplayKind};
use crate::display_probe::{connected_displays, display_caps, ConnectedDisplay, SurfaceHdr};
use crate::media_backend::{default_providers, StreamKind};
use crate::playback_plan::{
    plan as negotiate, AudioSource, DecoderCaps, DisplayModes, GpuCaps, PlaybackInputs,
    PlaybackPlan, SinkRange, VideoSource,
};
use crate::video::VideoDecoderBackend;

#[derive(Debug, Clone, Default)]
pub struct ProbeOptions {
    pub selection: GpuSelection,
    pub preference: OutputPreference,
    pub preferred_language: Option<String>,
    pub drm_dir: Option<std::path::PathBuf>,
}

pub struct Report {
    pub json: Value,
}

impl Report {
    pub fn text(&self) -> String {
        let mut out = String::new();
        render_text(&self.json, 0, &mut out);
        out
    }
}

fn render_text(v: &Value, depth: usize, out: &mut String) {
    let pad = "  ".repeat(depth);
    match v {
        Value::Object(map) => {
            for (k, v) in map {
                match v {
                    Value::Object(_) | Value::Array(_) if !is_scalar_list(v) => {
                        out.push_str(&format!("{pad}{k}:\n"));
                        render_text(v, depth + 1, out);
                    }
                    _ => out.push_str(&format!("{pad}{k}: {}\n", scalar(v))),
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                match item {
                    Value::Object(_) => {
                        out.push_str(&format!("{pad}-\n"));
                        render_text(item, depth + 1, out);
                    }
                    _ => out.push_str(&format!("{pad}- {}\n", scalar(item))),
                }
            }
        }
        _ => out.push_str(&format!("{pad}{}\n", scalar(v))),
    }
}

fn is_scalar_list(v: &Value) -> bool {
    matches!(v, Value::Array(a) if a.iter().all(|i| !i.is_object() && !i.is_array()))
}

fn scalar(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(a) => a.iter().map(scalar).collect::<Vec<_>>().join(", "),
        other => other.to_string(),
    }
}

fn dec_json(d: &DecoderCaps) -> Value {
    let size = |v: u32| if v == UNBOUNDED { Value::Null } else { json!(v) };
    json!({
        "name": d.name,
        "hardware": d.hardware,
        "codec": d.codec,
        "bit_depths": d.bit_depths,
        "max_width": size(d.max_width),
        "max_height": size(d.max_height),
    })
}

fn gpu_json(a: &wgpu::Adapter, selection: &GpuSelection) -> Value {
    let info = a.get_info();
    let features = a.features();
    let usable = features - selection.masked;
    let limits = a.limits();
    let formats = [
        wgpu::TextureFormat::R8Unorm,
        wgpu::TextureFormat::Rg8Unorm,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureFormat::Bgra8Unorm,
        wgpu::TextureFormat::Rgb10a2Unorm,
        wgpu::TextureFormat::Rgba16Float,
        wgpu::TextureFormat::R16Unorm,
        wgpu::TextureFormat::Rg16Unorm,
        wgpu::TextureFormat::R16Float,
        wgpu::TextureFormat::Rg16Float,
    ];
    let format_rows: Vec<Value> = formats
        .iter()
        .map(|f| {
            let caps = a.get_texture_format_features(*f);
            json!({
                "format": format!("{f:?}"),
                "usages": format!("{:?}", caps.allowed_usages),
            })
        })
        .collect();
    json!({
        "name": info.name,
        "backend": format!("{:?}", info.backend),
        "type": format!("{:?}", info.device_type),
        "driver": info.driver,
        "pci_bus": info.device_pci_bus_id,
        "texture_format_16bit_norm": usable.contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM),
        "masked": format!("{:?}", selection.masked),
        "rgb10a2_render_target": a
            .get_texture_format_features(wgpu::TextureFormat::Rgb10a2Unorm)
            .allowed_usages
            .contains(wgpu::TextureUsages::RENDER_ATTACHMENT),
        "max_texture_dimension_2d": limits.max_texture_dimension_2d,
        "features": format!("{features:?}").split(" | ").collect::<Vec<_>>(),
        "formats": format_rows,
    })
}

fn display_json(d: &ConnectedDisplay) -> Value {
    json!({
        "connector": d.connector,
        "edid_bytes": d.edid_bytes,
        "hdr": d.hdr.map(|h| json!({
            "sdr": h.eotf_sdr,
            "pq": h.eotf_pq,
            "hlg": h.eotf_hlg,
            "hdr_gamma": h.eotf_hdr_gamma,
            "static_metadata_type1": h.type1_metadata,
            "bt2020_rgb": h.bt2020_rgb,
            "ycbcr422": h.ycbcr422,
            "ycbcr420": h.ycbcr420,
            "max_nits": h.max_nits,
            "max_frame_average_nits": h.max_frame_average_nits,
            "min_nits": h.min_nits,
        })),
        "refresh_mhz": d.refresh_mhz,
    })
}

fn eld_rows(asound: &Path) -> Vec<Value> {
    let Ok(cards) = std::fs::read_dir(asound) else {
        return Vec::new();
    };
    let mut files: Vec<std::path::PathBuf> = cards
        .flatten()
        .filter(|c| c.file_name().to_string_lossy().starts_with("card"))
        .flat_map(|c| std::fs::read_dir(c.path()).into_iter().flatten().flatten())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .is_some_and(|n| n.to_string_lossy().starts_with("eld#"))
        })
        .collect();
    files.sort();
    files
        .into_iter()
        .filter_map(|path| {
            let text = std::fs::read_to_string(&path).ok()?;
            let eld = crate::audio_passthrough::Eld::parse_proc_text(&text);
            Some(json!({
                "file": path.display().to_string(),
                "connected": eld.connected,
                "monitor": eld.monitor_name,
                "formats": eld
                    .descriptors()
                    .iter()
                    .map(|s| json!({
                        "format": s.format.label(),
                        "max_channels": s.max_channels,
                        "rates_hz": s.rates_hz,
                    }))
                    .collect::<Vec<_>>(),
            }))
        })
        .collect()
}

#[cfg(feature = "device-audio")]
fn sinks_json(unread: &mut Vec<String>) -> Vec<Value> {
    use cpal::traits::HostTrait;
    let host = cpal::default_host();
    let Ok(devices) = host.output_devices() else {
        unread.push("audio sinks: the cpal host lists no output devices".into());
        return Vec::new();
    };
    devices
        .map(|d| {
            let name = crate::audio_output::device_name_of(&d);
            match crate::capabilities::sink_range(&d) {
                Some(r) => json!({
                    "name": name,
                    "channels_max": r.caps.max_channels,
                    "rate_min": r.rates.map(|x| x.0),
                    "rate_max": r.rates.map(|x| x.1),
                    "buffer_min_frames": r.buffer_frames.map(|x| x.0),
                    "buffer_max_frames": r.buffer_frames.map(|x| x.1),
                }),
                None => {
                    unread.push(format!("audio sink {name}: no supported output configs"));
                    json!({ "name": name })
                }
            }
        })
        .collect()
}

#[cfg(not(feature = "device-audio"))]
fn sinks_json(unread: &mut Vec<String>) -> Vec<Value> {
    unread.push("audio sinks: built without device audio".into());
    Vec::new()
}

fn software_json() -> Vec<Value> {
    software_decoders().iter().map(dec_json).collect()
}

#[cfg(feature = "hwmedia")]
fn hardware_json() -> Vec<Value> {
    crate::capabilities::hardware_decoders(&hwmedia::default_backend().capabilities())
        .iter()
        .map(dec_json)
        .collect()
}

#[cfg(not(feature = "hwmedia"))]
fn hardware_json() -> Vec<Value> {
    Vec::new()
}

pub fn caps(options: &ProbeOptions) -> Report {
    let mut unread: Vec<String> = Vec::new();
    let instance = wgpu::Instance::default();
    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
    if adapters.is_empty() {
        unread.push("gpu: no wgpu adapter found".into());
    }
    let gpus: Vec<Value> = adapters
        .iter()
        .map(|a| gpu_json(a, &options.selection))
        .collect();
    let drm = options
        .drm_dir
        .clone()
        .unwrap_or_else(|| "/sys/class/drm".into());
    let displays = connected_displays(&drm);
    if displays.is_empty() {
        unread.push(format!(
            "displays: no connected output with an EDID under {}",
            drm.display()
        ));
    }
    let elds = eld_rows(Path::new("/proc/asound"));
    if elds.is_empty() {
        unread.push("passthrough: no ELD under /proc/asound".into());
    }
    let sinks = sinks_json(&mut unread);
    Report {
        json: json!({
            "gpus": gpus,
            "video_decoders": {
                "hardware": hardware_json(),
                "software": software_json(),
            },
            "displays": displays.iter().map(display_json).collect::<Vec<_>>(),
            "audio": { "sinks": sinks, "eld": elds },
            "unread": unread,
        }),
    }
}

pub struct Probed {
    pub inputs: PlaybackInputs,
    pub colour: Option<crate::colour::ColourInfo>,
    pub notes: Vec<String>,
}

fn url_of(source: &str) -> String {
    if source.contains("://") {
        source.to_string()
    } else {
        format!("file://{source}")
    }
}

fn pick_display(
    options: &ProbeOptions,
    gpu: &GpuCaps,
    notes: &mut Vec<String>,
) -> DisplayModes {
    let drm = options
        .drm_dir
        .clone()
        .unwrap_or_else(|| "/sys/class/drm".into());
    let shown = connected_displays(&drm).into_iter().next();
    let surface = SurfaceHdr {
        pq: gpu.rgb10a2_surface,
        hlg: gpu.rgb10a2_surface,
        scrgb: false,
    };
    notes.push(
        "window surface: not opened headless, a 10 bit target is assumed to be offered when the adapter can render to one"
            .into(),
    );
    match shown {
        Some(d) => {
            notes.push(format!("display: {}", d.connector));
            DisplayModes {
                caps: display_caps(d.hdr.as_ref(), surface),
                surface,
                refresh_mhz: d.refresh_mhz.clone(),
                link_bit_depths: Vec::new(),
            }
        }
        None => {
            notes.push("display: none connected, planning for SDR".into());
            DisplayModes {
                caps: DisplayCaps::sdr(),
                surface,
                refresh_mhz: Vec::new(),
                link_bit_depths: Vec::new(),
            }
        }
    }
}

fn pick_sink(notes: &mut Vec<String>) -> SinkRange {
    #[cfg(feature = "device-audio")]
    {
        let host = cpal::default_host();
        if let Some(r) = crate::audio_output::open_output_device(&host)
            .ok()
            .and_then(|d| crate::capabilities::sink_range(&d))
        {
            return r;
        }
    }
    notes.push("audio sink: none readable, planning for stereo PCM with no range limits".into());
    SinkRange {
        caps: SinkCaps::pcm(2),
        rates: None,
        buffer_frames: None,
    }
}

pub fn probe_source(source: &str, options: &ProbeOptions) -> Result<Probed, String> {
    let mut notes = Vec::new();
    let providers = default_providers().ok_or("this build has no media backend")?;
    let demuxer = providers
        .demuxer
        .open(&url_of(source))
        .map_err(|e| format!("open {source}: {e:?}"))?;
    let info = demuxer.info().clone();
    let video_stream = info.best(StreamKind::Video);
    let colour = video_stream.and_then(crate::ffmpeg_media::stream_colour);
    let video = video_stream.map(|s| VideoSource {
        codec: s.codec.clone(),
        width: s.width,
        height: s.height,
        frame_rate: s.frame_rate.unwrap_or(0.0),
        interlaced: false,
        colour: colour.clone().unwrap_or_default(),
    });
    if video.is_some() {
        notes.push("interlace: the container does not say, planned as progressive".into());
    }
    let tracks: Vec<TrackDesc> = info
        .streams_of(StreamKind::Audio)
        .map(|s| TrackDesc {
            index: s.index as u32,
            codec: AudioCodec::classify(&s.codec),
            channels: s.channels,
            language: s.language.clone(),
            default: s.default,
        })
        .collect();
    let rate = info
        .best(StreamKind::Audio)
        .map(|s| s.sample_rate)
        .unwrap_or(0);
    let audio = (!tracks.is_empty()).then_some(AudioSource {
        tracks,
        sample_rate: rate,
    });
    let instance = wgpu::Instance::default();
    let (adapter, device, _queue) = open_gpu(&instance, None, &options.selection)
        .map_err(|e| format!("gpu: {e}"))?;
    let gpu = gpu_caps(&adapter, &device);
    let display = pick_display(options, &gpu, &mut notes);
    let sink = pick_sink(&mut notes);
    #[cfg(feature = "hwmedia")]
    let decoders = crate::capabilities::video_decoders(&hwmedia::default_backend().capabilities());
    #[cfg(not(feature = "hwmedia"))]
    let decoders = software_decoders();
    let audio_decoders = [
        AudioCodec::Aac,
        AudioCodec::Ac3,
        AudioCodec::Eac3,
        AudioCodec::Dts,
        AudioCodec::DtsHd,
        AudioCodec::TrueHd,
        AudioCodec::Opus,
        AudioCodec::Flac,
        AudioCodec::Mp3,
        AudioCodec::Vorbis,
        AudioCodec::Pcm,
    ]
    .into_iter()
    .filter(|c| {
        providers.audio.supports(&crate::media_backend::StreamInfo {
            codec: format!("{c:?}").to_lowercase(),
            ..audio_probe_stream()
        })
        .is_ok()
    })
    .collect();
    Ok(Probed {
        inputs: PlaybackInputs {
            video,
            audio,
            video_decoders: decoders,
            audio_decoders,
            gpu,
            display,
            sink,
            preference: options.preference,
            preferred_language: options.preferred_language.clone(),
            wanted_buffer_frames: 1,
        },
        colour,
        notes,
    })
}

fn audio_probe_stream() -> crate::media_backend::StreamInfo {
    crate::media_backend::StreamInfo {
        index: 0,
        kind: StreamKind::Audio,
        codec: String::new(),
        extradata: Vec::new(),
        native: Default::default(),
        profile: None,
        bit_depth: None,
        language: None,
        title: None,
        default: false,
        forced: false,
        hearing_impaired: false,
        bitmap_subtitle: false,
        width: 0,
        height: 0,
        frame_rate: None,
        pixel_aspect_ratio: None,
        channels: 2,
        sample_rate: 48_000,
        bit_rate: 0,
        time_base: (1, 1000),
        start_time: None,
    }
}

fn plan_json(p: &PlaybackPlan) -> Value {
    json!({
        "video": p.video.as_ref().map(|v| match v {
            Ok(v) => json!({
                "decoder": dec_json(&v.decoder),
                "deinterlace": v.deinterlace,
                "planes": format!("{:?}", v.planes),
                "texture_bit_depth": v.texture_bit_depth,
                "colour_path": format!("{:?}", v.colour_path),
                "render": format!("{:?}", v.render),
                "refresh_mhz": v.refresh_mhz,
            }),
            Err(r) => json!({ "refused": { "stage": r.stage, "reason": r.reason } }),
        }),
        "audio": p.audio.as_ref().map(|a| match a {
            Ok(a) => json!({
                "route": format!("{:?}", a.choice),
                "rate": a.rate,
                "channels": a.channels,
                "buffer_frames": a.buffer_frames,
            }),
            Err(r) => json!({ "refused": { "stage": r.stage, "reason": r.reason } }),
        }),
        "rejected": p.rejected.iter().map(|r| json!({
            "stage": r.stage,
            "option": r.option,
            "reason": r.reason,
        })).collect::<Vec<_>>(),
    })
}

pub fn plan(source: &str, options: &ProbeOptions) -> Result<Report, String> {
    let probed = probe_source(source, options)?;
    let result = negotiate(&probed.inputs, &[]);
    Ok(Report {
        json: json!({
            "source": source,
            "gpu": probed.inputs.gpu.name,
            "plan": plan_json(&result),
            "notes": probed.notes,
        }),
    })
}

#[derive(Debug, Clone)]
pub struct CheckOptions {
    pub probe: ProbeOptions,
    pub seconds: f64,
    pub null_audio: bool,
    pub software: bool,
}

fn display_kind_label(k: DisplayKind) -> String {
    format!("{k:?}")
}

pub fn check(source: &str, options: &CheckOptions) -> Result<Report, String> {
    use crate::gpu_video::{ColorParams, VideoRenderer};
    let probed = probe_source(source, &options.probe)?;
    let planned = negotiate(&probed.inputs, &[]);
    let instance = wgpu::Instance::default();
    let (_adapter, device, queue) = open_gpu(&instance, None, &options.probe.selection)
        .map_err(|e| format!("gpu: {e}"))?;
    let errors: Arc<Mutex<Vec<String>>> = Arc::default();
    let sink = errors.clone();
    device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
        sink.lock().unwrap_or_else(|p| p.into_inner()).push(e.to_string());
    }));
    let providers = Arc::new(default_providers().ok_or("this build has no media backend")?);
    let started = Instant::now();
    let hardware_disabled = options.software
        || !matches!(&planned.video, Some(Ok(v)) if v.decoder.hardware);
    let mut decoder = crate::media_decoder::MediaVideoDecoder::open_with(
        &url_of(source),
        providers,
        hardware_disabled,
    )
    .map_err(|e| format!("open: {e:?}"))?;
    let path = decoder.decode_path();
    let opened_ms = started.elapsed().as_secs_f64() * 1000.0;
    let renderer =
        VideoRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm).map_err(|e| e.to_string())?;
    let display = probed.inputs.display.caps;
    let params = probed
        .colour
        .as_ref()
        .and_then(|c| ColorParams::from_colour(c, &display).ok());
    if let Some(p) = params {
        renderer.set_color_params(&queue, p);
    }
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("probe target"),
        size: wgpu::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 64 * 4 * 64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let limit = Duration::from_secs_f64(options.seconds);
    let deadline = Instant::now() + limit + Duration::from_secs(30);
    let (mut decoded, mut shown, mut last_pts, mut max_gap) =
        (0u64, 0u64, Duration::ZERO, Duration::ZERO);
    let mut first_frame_ms: Option<f64> = None;
    let mut failure: Option<String> = None;
    let mut centre: Option<[u8; 4]> = None;
    let mut reuse = None;
    loop {
        if Instant::now() > deadline {
            failure = Some("deadline passed before the clip ended".into());
            break;
        }
        match decoder.decode_next() {
            Ok(Some(frame)) => {
                decoded += 1;
                if first_frame_ms.is_none() {
                    first_frame_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                }
                max_gap = max_gap.max(frame.pts.saturating_sub(last_pts));
                last_pts = frame.pts;
                match renderer.import_frame(&device, &queue, &frame.frame, reuse.take()) {
                    Ok(tex) => {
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
                                    bytes_per_row: Some(64 * 4),
                                    rows_per_image: Some(64),
                                },
                            },
                            wgpu::Extent3d {
                                width: 64,
                                height: 64,
                                depth_or_array_layers: 1,
                            },
                        );
                        queue.submit([enc.finish()]);
                        shown += 1;
                        centre = read_centre(&device, &readback);
                        reuse = Some(tex);
                    }
                    Err(e) => {
                        failure = Some(format!("render: {e}"));
                        break;
                    }
                }
                if frame.pts >= limit {
                    break;
                }
            }
            Ok(None) => break,
            Err(e) => {
                failure = Some(format!("decode: {e:?}"));
                break;
            }
        }
    }
    let audio = audio_check(source, options);
    let validation = errors.lock().unwrap_or_else(|p| p.into_inner()).clone();
    Ok(Report {
        json: json!({
            "source": source,
            "plan": plan_json(&planned),
            "opened_ms": opened_ms,
            "hardware_disabled": hardware_disabled,
            "decode_path": format!("{:?}", path.path),
            "decode_path_reason": format!("{:?}", path.reason),
            "frames_decoded": decoded,
            "frames_rendered": shown,
            "first_frame_ms": first_frame_ms,
            "max_pts_gap_ms": max_gap.as_secs_f64() * 1000.0,
            "last_pts_s": last_pts.as_secs_f64(),
            "ten_bit_in_half_float_planes": renderer.ten_bit_in_half_float_planes(),
            "tone_mapped": params.and_then(|p| p.tone).map(|t| t.tone_map),
            "display": display_kind_label(display.kind),
            "centre_pixel_rgba": centre,
            "gpu_validation_errors": validation,
            "failure": failure,
            "audio": audio,
            "notes": probed.notes,
        }),
    })
}

fn read_centre(device: &wgpu::Device, readback: &wgpu::Buffer) -> Option<[u8; 4]> {
    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
    rx.recv().ok()?.ok()?;
    let data = slice.get_mapped_range().ok()?;
    let at = (32 * 64 + 32) * 4;
    let px = [data[at], data[at + 1], data[at + 2], data[at + 3]];
    drop(data);
    readback.unmap();
    Some(px)
}

fn audio_check(source: &str, options: &CheckOptions) -> Value {
    use crate::media_backend::AudioOutput;
    let Some(providers) = default_providers() else {
        return json!({ "error": "no media backend" });
    };
    let sink_note = if options.null_audio {
        "null sink, samples decoded and dropped"
    } else {
        "no sink opened, samples decoded and dropped"
    };
    let opened = crate::media_decoder::MediaAudioDecoder::open(
        &url_of(source),
        Arc::new(providers),
        AudioOutput {
            sample_rate: 48_000,
            channels: 2,
        },
        false,
    );
    let mut decoder = match opened {
        Ok(d) => d,
        Err(e) => return json!({ "opened": false, "reason": format!("{e:?}"), "sink": sink_note }),
    };
    let limit = Duration::from_secs_f64(options.seconds);
    let (mut blocks, mut samples, mut last) = (0u64, 0u64, Duration::ZERO);
    while let Ok(Some(s)) = decoder.decode_next() {
        blocks += 1;
        samples += s.data.len() as u64 / u64::from(s.channels.max(1));
        last = s.pts;
        if s.pts >= limit {
            break;
        }
    }
    json!({
        "opened": true,
        "sink": sink_note,
        "blocks": blocks,
        "frames": samples,
        "last_pts_s": last.as_secs_f64(),
    })
}
