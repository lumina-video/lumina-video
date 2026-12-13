use crate::audio_policy::{
    plan_audio, AudioCodec, Candidate, Decoders, OutputPreference, SinkCaps, TrackDesc,
};
use crate::colour::{
    plan as plan_colour, ColourInfo, DisplayCaps, DisplayKind, OutputEncoding, RenderPlan,
};
use crate::display_probe::SurfaceHdr;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlaneFormat {
    R8,
    Rg8,
    R16Unorm,
    Rg16Unorm,
    R16Float,
    Rg16Float,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GpuCaps {
    pub name: String,
    pub texture_format_16bit_norm: bool,
    pub rgb10a2_surface: bool,
    pub max_texture_dimension: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecoderCaps {
    pub name: String,
    pub hardware: bool,
    pub codec: String,
    pub max_width: u32,
    pub max_height: u32,
    pub bit_depths: Vec<u8>,
}

impl DecoderCaps {
    pub fn accepts_depth(&self, depth: u8) -> bool {
        self.bit_depths.is_empty() || self.bit_depths.contains(&depth)
    }

    pub fn refusal_for(&self, codec: &str, depth: u8, width: u32, height: u32) -> Option<String> {
        if !self.codec.eq_ignore_ascii_case(codec) {
            Some(format!("decodes {}, source is {codec}", self.codec))
        } else if !self.accepts_depth(depth) {
            Some(format!("no {depth} bit support"))
        } else if width > self.max_width || height > self.max_height {
            Some(format!(
                "{width}x{height} exceeds {}x{}",
                self.max_width, self.max_height
            ))
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SurfaceOffer {
    pub hdr: SurfaceHdr,
    pub formats: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DisplayModes {
    pub caps: DisplayCaps,
    pub surface: Option<SurfaceOffer>,
    pub refresh_mhz: Vec<u32>,
    pub link_bit_depths: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SinkRange {
    pub name: String,
    pub caps: SinkCaps,
    pub rates: Option<(u32, u32)>,
    pub buffer_frames: Option<(u32, u32)>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VideoSource {
    pub codec: String,
    pub width: u32,
    pub height: u32,
    pub frame_rate: f32,
    pub interlaced: bool,
    pub colour: ColourInfo,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AudioSource {
    pub tracks: Vec<TrackDesc>,
    pub sample_rate: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PlaybackInputs {
    pub video: Option<VideoSource>,
    pub audio: Option<AudioSource>,
    pub video_decoders: Vec<DecoderCaps>,
    pub audio_decoders: Vec<AudioCodec>,
    pub gpu: GpuCaps,
    pub display: DisplayModes,
    pub sink: SinkRange,
    pub sink_unread: Option<String>,
    pub preference: OutputPreference,
    pub preferred_language: Option<String>,
    pub buffer_history: crate::audio_buffer::BufferHistory,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColourPath {
    PassThrough,
    TenBitInHalfFloat,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rejected {
    pub stage: &'static str,
    pub option: String,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refusal {
    pub stage: &'static str,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VideoPlan {
    pub decoder: DecoderCaps,
    pub deinterlace: bool,
    pub planes: [PlaneFormat; 2],
    pub texture_bit_depth: u8,
    pub colour_path: ColourPath,
    pub render: RenderPlan,
    pub refresh_mhz: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioPlan {
    pub choice: Candidate,
    pub rate: u32,
    pub channels: u32,
    pub buffer: crate::audio_buffer::BufferChoice,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PlaybackPlan {
    pub video: Option<Result<VideoPlan, Refusal>>,
    pub audio: Option<Result<AudioPlan, Refusal>>,
    pub rejected: Vec<Rejected>,
}

pub fn plan(inputs: &PlaybackInputs, removed: &[String]) -> PlaybackPlan {
    let mut rejected = Vec::new();
    let video = inputs
        .video
        .as_ref()
        .map(|v| plan_video(v, inputs, removed, &mut rejected));
    let audio = inputs
        .audio
        .as_ref()
        .map(|a| plan_audio_stage(a, inputs, &mut rejected));
    PlaybackPlan {
        video,
        audio,
        rejected,
    }
}

fn unknown_peak_from_source(inputs: &PlaybackInputs, rejected: &mut Vec<Rejected>) -> DisplayCaps {
    let mut caps = inputs.display.caps;
    if caps.kind == DisplayKind::Sdr || caps.peak_nits > 0.0 {
        return caps;
    }
    let source_peak = inputs
        .video
        .as_ref()
        .map(|v| v.colour.source_peak_nits())
        .filter(|p| *p > 0.0);
    match source_peak {
        Some(peak) => {
            rejected.push(Rejected {
                stage: "output",
                option: "display peak luminance".into(),
                reason: format!("the display reports none, using the source peak {peak} nits so nothing is tone mapped away"),
            });
            caps.peak_nits = peak;
        }
        None => {
            rejected.push(Rejected {
                stage: "output",
                option: "display peak luminance".into(),
                reason: "neither the display nor the source reports a peak, HDR output is not promised".into(),
            });
            return DisplayCaps::sdr();
        }
    }
    caps
}

fn effective_display(inputs: &PlaybackInputs, rejected: &mut Vec<Rejected>) -> DisplayCaps {
    let caps = unknown_peak_from_source(inputs, rejected);
    let needs_deep = matches!(caps.target, OutputEncoding::Pq | OutputEncoding::Hlg);
    let deep_link = inputs.display.link_bit_depths.iter().any(|d| *d >= 10);
    if caps.kind != DisplayKind::Sdr && needs_deep && !deep_link {
        rejected.push(Rejected {
            stage: "output",
            option: format!("{:?} output", caps.target),
            reason: "the display link carries no more than 8 bits".to_string(),
        });
        return DisplayCaps::sdr();
    }
    let Some(offer) = inputs.display.surface.as_ref() else {
        if caps.kind != DisplayKind::Sdr {
            rejected.push(Rejected {
                stage: "output",
                option: format!("{:?} output", caps.target),
                reason: "the window surface was not read, so no HDR output is promised".to_string(),
            });
            return DisplayCaps::sdr();
        }
        return caps;
    };
    output_for_surface(caps, offer, &inputs.gpu, rejected)
}

pub fn output_for_surface(
    caps: DisplayCaps,
    offer: &SurfaceOffer,
    gpu: &GpuCaps,
    rejected: &mut Vec<Rejected>,
) -> DisplayCaps {
    if caps.kind == DisplayKind::Sdr {
        return caps;
    }
    let surface = offer.hdr;
    let surface_offers = match caps.target {
        OutputEncoding::Pq => surface.pq,
        OutputEncoding::Hlg => surface.hlg,
        OutputEncoding::ScrgbLinear => surface.scrgb,
        OutputEncoding::Srgb => true,
    };
    if !surface_offers {
        rejected.push(Rejected {
            stage: "output",
            option: format!("{:?} output", caps.target),
            reason: format!(
                "the window surface offers no such colour space, it offers: {}",
                offer.formats.join(", ")
            ),
        });
        return DisplayCaps::sdr();
    }
    let needs_deep = matches!(caps.target, OutputEncoding::Pq | OutputEncoding::Hlg);
    if needs_deep && !gpu.rgb10a2_surface {
        rejected.push(Rejected {
            stage: "output",
            option: format!("{:?} output", caps.target),
            reason: format!("{} offers no 10 bit surface", gpu.name),
        });
        return DisplayCaps::sdr();
    }
    caps
}

pub fn ten_bit_layout(texture_format_16bit_norm: bool) -> (ColourPath, [PlaneFormat; 2]) {
    if texture_format_16bit_norm {
        (
            ColourPath::PassThrough,
            [PlaneFormat::R16Unorm, PlaneFormat::Rg16Unorm],
        )
    } else {
        (
            ColourPath::TenBitInHalfFloat,
            [PlaneFormat::R16Float, PlaneFormat::Rg16Float],
        )
    }
}

fn plan_video(
    v: &VideoSource,
    inputs: &PlaybackInputs,
    removed: &[String],
    rejected: &mut Vec<Rejected>,
) -> Result<VideoPlan, Refusal> {
    let depth = v.colour.bit_depth.max(8);
    let decoder = pick_decoder(v, depth, inputs, removed, rejected)?;
    let display = effective_display(inputs, rejected);
    let render = plan_colour(&v.colour, &display);
    let (texture_bit_depth, colour_path, planes) = if depth <= 8 {
        (8, ColourPath::PassThrough, [PlaneFormat::R8, PlaneFormat::Rg8])
    } else {
        let (path, planes) = ten_bit_layout(inputs.gpu.texture_format_16bit_norm);
        if path == ColourPath::TenBitInHalfFloat {
            rejected.push(Rejected {
                stage: "texture",
                option: "16 bit normalised planes".into(),
                reason: format!("{} lacks 16 bit normalised textures", inputs.gpu.name),
            });
        }
        (16, path, planes)
    };
    let limit = inputs.gpu.max_texture_dimension;
    if v.width > limit || v.height > limit {
        return Err(Refusal {
            stage: "texture",
            reason: format!(
                "{}x{} frames exceed the {limit} texture size of {}, no renderer path scales them down",
                v.width, v.height, inputs.gpu.name
            ),
        });
    }
    let refresh_mhz = pick_refresh(v.frame_rate, &inputs.display.refresh_mhz, rejected);
    Ok(VideoPlan {
        decoder,
        deinterlace: v.interlaced,
        planes,
        texture_bit_depth,
        colour_path,
        render,
        refresh_mhz,
    })
}

fn pick_decoder(
    v: &VideoSource,
    depth: u8,
    inputs: &PlaybackInputs,
    removed: &[String],
    rejected: &mut Vec<Rejected>,
) -> Result<DecoderCaps, Refusal> {
    let mut ranked: Vec<&DecoderCaps> = inputs.video_decoders.iter().collect();
    ranked.sort_by_key(|d| !d.hardware);
    let mut chosen: Option<DecoderCaps> = None;
    for d in ranked {
        let reason = if removed.contains(&d.name) {
            Some("failed at open, removed from the plan".to_string())
        } else if let Some(why) = d.refusal_for(&v.codec, depth, v.width, v.height) {
            Some(why)
        } else if chosen.is_some() {
            Some("a better ranked decoder was chosen".to_string())
        } else {
            None
        };
        match reason {
            Some(reason) => rejected.push(Rejected {
                stage: "decoder",
                option: d.name.clone(),
                reason,
            }),
            None => chosen = Some(d.clone()),
        }
    }
    chosen.ok_or_else(|| Refusal {
        stage: "decoder",
        reason: format!(
            "no decoder offers {} at {depth} bit {}x{}",
            v.codec, v.width, v.height
        ),
    })
}

fn pick_refresh(fps: f32, modes: &[u32], rejected: &mut Vec<Rejected>) -> Option<u32> {
    if fps <= 0.0 || modes.is_empty() {
        return None;
    }
    let fps_mhz = fps * 1000.0;
    let mut best: Option<(u32, u32)> = None;
    for &m in modes {
        let ratio = m as f32 / fps_mhz;
        let n = ratio.round();
        if n >= 1.0 && (ratio - n).abs() / n < 0.005 {
            let n = n as u32;
            if best.is_none_or(|(bn, _)| n < bn) {
                best = Some((n, m));
            }
        } else {
            rejected.push(Rejected {
                stage: "refresh",
                option: format!("{m} mHz"),
                reason: format!("not a whole multiple of {fps} fps"),
            });
        }
    }
    best.map(|(_, m)| m)
}

fn plan_audio_stage(
    a: &AudioSource,
    inputs: &PlaybackInputs,
    rejected: &mut Vec<Rejected>,
) -> Result<AudioPlan, Refusal> {
    let native = |t: &TrackDesc| inputs.audio_decoders.contains(&t.codec);
    let other = |_: &TrackDesc| false;
    let decoders = Decoders {
        native: &native,
        other: &other,
    };
    let sink = match &inputs.sink_unread {
        Some(why) => {
            rejected.push(Rejected {
                stage: "audio sink",
                option: "sink ranges".into(),
                reason: format!("could not read the sink ({why}); the source rate and channels are kept and passthrough is not considered"),
            });
            let widest = a.tracks.iter().map(|t| t.channels).max().unwrap_or_default();
            SinkRange {
                name: inputs.sink.name.clone(),
                caps: SinkCaps::pcm(widest),
                rates: None,
                buffer_frames: None,
            }
        }
        None => inputs.sink.clone(),
    };
    let candidates = plan_audio(
        &a.tracks,
        &sink.caps,
        &decoders,
        inputs.preference,
        inputs.preferred_language.as_deref(),
    );
    let Some(choice) = candidates.first().cloned() else {
        return Err(Refusal {
            stage: "audio route",
            reason: "no track can be passed through or decoded".into(),
        });
    };
    for c in candidates.iter().skip(1) {
        rejected.push(Rejected {
            stage: "audio route",
            option: format!("track {} {:?} {:?}", c.track, c.codec, c.route),
            reason: "ranked below the chosen route".into(),
        });
    }
    let rate = match sink.rates {
        Some((lo, hi)) => {
            let r = a.sample_rate.clamp(lo, hi.max(lo));
            if r != a.sample_rate {
                rejected.push(Rejected {
                    stage: "audio rate",
                    option: format!("{} Hz", a.sample_rate),
                    reason: format!("sink accepts {lo} to {hi} Hz, resampling to {r}"),
                });
            }
            r
        }
        None => a.sample_rate,
    };
    let channels = sink.caps.output_channels(choice.channels);
    if channels != choice.channels {
        rejected.push(Rejected {
            stage: "audio channels",
            option: format!("{} channels", choice.channels),
            reason: format!("sink takes {channels}, downmixing"),
        });
    }
    let decision = crate::audio_buffer::decide(&sink.name, sink.buffer_frames, &inputs.buffer_history);
    let buffer = decision.choice;
    rejected.push(Rejected {
        stage: "audio buffer",
        option: "buffer size".into(),
        reason: decision.reason,
    });
    Ok(AudioPlan {
        choice,
        rate,
        channels,
        buffer,
    })
}
