use lumina_video_core::audio_buffer::{BufferChoice, BufferHistory, Trial};
use lumina_video_core::audio_policy::{AudioCodec, OutputPreference, Route, SinkCaps, TrackDesc};
use lumina_video_core::colour::{
    ColourInfo, DisplayCaps, DisplayKind, OutputEncoding, Primaries, ToneMap, Transfer,
};
use lumina_video_core::display_probe::SurfaceHdr;
use lumina_video_core::playback_plan::SurfaceOffer;
use lumina_video_core::playback_plan::{
    plan, AudioSource, ColourPath, DecoderCaps, DisplayModes, GpuCaps, PlaneFormat,
    PlaybackInputs, SinkRange, VideoSource,
};

const CODECS: [&str; 3] = ["h264", "hevc", "av1"];
const DEPTHS: [u8; 3] = [8, 10, 12];
const SIZES: [(u32, u32); 3] = [(1920, 1080), (3840, 2160), (7680, 4320)];
const RATES: [f32; 3] = [24.0, 25.0, 59.94];

fn colours(depth: u8) -> Vec<ColourInfo> {
    let sdr = ColourInfo {
        primaries: Primaries::Bt709,
        transfer: Transfer::Bt709,
        bit_depth: depth,
        ..Default::default()
    };
    let pq = ColourInfo {
        primaries: Primaries::Bt2020,
        transfer: Transfer::Pq,
        bit_depth: depth,
        width: 3840,
        ..Default::default()
    };
    let hlg = ColourInfo {
        transfer: Transfer::Hlg,
        ..pq.clone()
    };
    vec![sdr, pq, hlg]
}

fn sources() -> Vec<VideoSource> {
    let mut out = Vec::new();
    for codec in CODECS {
        for depth in DEPTHS {
            for (width, height) in SIZES {
                for interlaced in [false, true] {
                    for colour in colours(depth) {
                        for frame_rate in RATES {
                            out.push(VideoSource {
                                codec: codec.into(),
                                width,
                                height,
                                frame_rate,
                                interlaced,
                                colour: colour.clone(),
                            });
                        }
                    }
                }
            }
        }
    }
    out
}

fn decoder(name: &str, hardware: bool, codec: &str, depths: &[u8], side: u32) -> DecoderCaps {
    DecoderCaps {
        name: name.into(),
        hardware,
        codec: codec.into(),
        max_width: side,
        max_height: side,
        bit_depths: depths.to_vec(),
    }
}

fn software_all() -> Vec<DecoderCaps> {
    CODECS
        .iter()
        .map(|c| decoder(&format!("software {c}"), false, c, &[8, 10, 12], 8192))
        .collect()
}

fn decoder_sets() -> Vec<(&'static str, Vec<DecoderCaps>, bool)> {
    let mut hw_hevc10 = vec![decoder("hw hevc", true, "hevc", &[8, 10], 4096)];
    hw_hevc10.extend(software_all());
    let mut hw_h264 = vec![decoder("hw h264", true, "h264", &[8], 4096)];
    hw_h264.extend(software_all());
    vec![
        ("software only", software_all(), true),
        ("hw hevc and software", hw_hevc10, true),
        ("hw h264 8 bit and software", hw_h264, true),
        ("hw hevc only", vec![decoder("hw hevc", true, "hevc", &[8, 10], 4096)], false),
        ("none", vec![], false),
    ]
}

fn gpus() -> Vec<GpuCaps> {
    let mut out = Vec::new();
    for norm16 in [false, true] {
        for rgb10 in [false, true] {
            for side in [2048, 16384] {
                out.push(GpuCaps {
                    name: format!("gpu norm16={norm16} rgb10={rgb10} side={side}"),
                    texture_format_16bit_norm: norm16,
                    rgb10a2_surface: rgb10,
                    max_texture_dimension: side,
                });
            }
        }
    }
    out
}

fn displays() -> Vec<DisplayModes> {
    let mut out = Vec::new();
    for caps in [
        DisplayCaps::sdr(),
        DisplayCaps::hdr10(600.0),
        DisplayCaps::hlg(600.0),
    ] {
        for refresh in [vec![], vec![60000, 50000, 120000, 24000]] {
            for deep in [vec![8], vec![8, 10, 12]] {
                for surface in [
                    None,
                    Some(SurfaceOffer::default()),
                    Some(SurfaceOffer {
                        hdr: SurfaceHdr {
                            pq: true,
                            hlg: true,
                            scrgb: false,
                        },
                        formats: vec!["Rgb10a2Unorm".into()],
                    }),
                ] {
                    out.push(DisplayModes {
                        caps,
                        surface,
                        refresh_mhz: refresh.clone(),
                        link_bit_depths: deep.clone(),
                    });
                }
            }
        }
    }
    out
}

fn sink_for_audio() -> SinkRange {
    SinkRange {
        name: "matrix sink".into(),
        caps: SinkCaps::pcm(2),
        rates: None,
        buffer_frames: None,
    }
}

fn base(video: Option<VideoSource>) -> PlaybackInputs {
    PlaybackInputs {
        video,
        audio: None,
        video_decoders: vec![],
        audio_decoders: vec![],
        gpu: gpus().remove(0),
        display: displays().remove(0),
        sink: sink_for_audio(),
        sink_unread: None,
        preference: OutputPreference::Auto,
        preferred_language: None,
        buffer_history: Default::default(),
    }
}

#[test]
fn every_video_cell_has_a_route_or_a_reasoned_refusal_and_never_a_value_not_offered() {
    let sources = sources();
    let mut cells = 0usize;
    let mut refused = 0usize;
    for dec in decoder_sets() {
        for gpu in gpus() {
            for display in displays() {
                for v in &sources {
                    cells += 1;
                    let mut inputs = base(Some(v.clone()));
                    inputs.video_decoders = dec.1.clone();
                    inputs.gpu = gpu.clone();
                    inputs.display = display.clone();
                    let full = plan(&inputs, &[]);
                    let depth = v.colour.bit_depth;
                    match full.video.unwrap() {
                        Err(r) => {
                            refused += 1;
                            assert!(!r.reason.is_empty());
                            if r.stage == "texture" {
                                assert!(v.width > gpu.max_texture_dimension);
                                continue;
                            }
                            assert!(
                                !dec.2 || false,
                                "{} refused {:?}: {}",
                                dec.0,
                                v,
                                r.reason
                            );
                            assert!(!inputs.video_decoders.iter().any(|d| {
                                d.codec == v.codec
                                    && d.bit_depths.contains(&depth)
                                    && d.max_width >= v.width
                                    && d.max_height >= v.height
                            }));
                        }
                        Ok(p) => {
                            assert!(inputs.video_decoders.contains(&p.decoder));
                            assert!(p.decoder.bit_depths.contains(&depth));
                            assert!(p.decoder.max_width >= v.width);
                            if !p.decoder.hardware {
                                assert!(!inputs.video_decoders.iter().any(|d| {
                                    d.hardware
                                        && d.codec == v.codec
                                        && d.bit_depths.contains(&depth)
                                        && d.max_width >= v.width
                                        && d.max_height >= v.height
                                }));
                            }
                            if depth == 8 {
                                assert_eq!(p.planes, [PlaneFormat::R8, PlaneFormat::Rg8]);
                            } else if gpu.texture_format_16bit_norm {
                                assert_eq!(p.colour_path, ColourPath::PassThrough);
                                assert_eq!(p.planes, [PlaneFormat::R16Unorm, PlaneFormat::Rg16Unorm]);
                            } else {
                                assert_eq!(p.colour_path, ColourPath::TenBitInHalfFloat);
                                assert_eq!(p.planes, [PlaneFormat::R16Float, PlaneFormat::Rg16Float]);
                                assert!(full.rejected.iter().any(|r| r.stage == "texture"));
                            }
                            if matches!(p.render.output, OutputEncoding::Pq | OutputEncoding::Hlg) {
                                assert!(gpu.rgb10a2_surface);
                                assert!(display.surface.as_ref().is_some_and(|s| s.hdr.pq || s.hdr.hlg));
                                assert!(display.link_bit_depths.iter().any(|d| *d >= 10));
                                assert_ne!(display.caps.kind, DisplayKind::Sdr);
                            }
                            let hdr = matches!(
                                v.colour.resolved().transfer,
                                Transfer::Pq | Transfer::Hlg
                            );
                            if hdr && p.render.output == OutputEncoding::Srgb {
                                assert!(matches!(
                                    p.render.tone_map,
                                    ToneMap::Bt2390 { .. } | ToneMap::HlgOotf { .. }
                                ));
                            }
                            if let Some(m) = p.refresh_mhz {
                                assert!(display.refresh_mhz.contains(&m));
                            }
                            assert_eq!(p.deinterlace, v.interlaced);
                            assert!(v.width <= gpu.max_texture_dimension);
                        }
                    }
                    for r in &full.rejected {
                        assert!(!r.reason.is_empty() && !r.option.is_empty());
                    }
                }
            }
        }
    }
    assert_eq!(cells, 5 * 8 * 36 * 486);
    assert!(refused > 0);
}

#[test]
fn a_decoder_that_failed_at_open_is_removed_and_the_next_is_chosen() {
    let v = sources().into_iter().find(|v| v.codec == "hevc" && v.colour.bit_depth == 10).unwrap();
    let mut inputs = base(Some(VideoSource { width: 1920, height: 1080, ..v }));
    inputs.video_decoders = decoder_sets().remove(1).1;
    let first = plan(&inputs, &[]).video.unwrap().unwrap().decoder;
    assert_eq!(first.name, "hw hevc");
    let full = plan(&inputs, &["hw hevc".to_string()]);
    assert_eq!(full.video.unwrap().unwrap().decoder.name, "software hevc");
    assert!(full
        .rejected
        .iter()
        .any(|r| r.option == "hw hevc" && r.reason.contains("failed at open")));
}

#[test]
fn hdr10_on_an_sdr_display_without_16_bit_textures_is_tone_mapped_on_half_float_planes() {
    let v = sources()
        .into_iter()
        .find(|v| v.codec == "hevc" && v.colour.bit_depth == 10 && v.colour.transfer == Transfer::Pq && !v.interlaced && v.width == 3840)
        .unwrap();
    let mut inputs = base(Some(v));
    inputs.video_decoders = software_all();
    inputs.gpu = gpus()
        .into_iter()
        .find(|g| !g.texture_format_16bit_norm && g.max_texture_dimension >= 16384)
        .unwrap();
    let p = plan(&inputs, &[]).video.unwrap().unwrap();
    assert_eq!(p.colour_path, ColourPath::TenBitInHalfFloat);
    assert!(matches!(p.render.tone_map, ToneMap::Bt2390 { .. }));
    assert_eq!(p.planes, [PlaneFormat::R16Float, PlaneFormat::Rg16Float]);
}

#[test]
fn an_unread_sink_is_named_in_the_plan_and_keeps_the_source_format() {
    let mut inputs = base(None);
    inputs.sink_unread = Some("the device lists no output configs".into());
    inputs.audio_decoders = vec![AudioCodec::Aac];
    inputs.audio = Some(AudioSource {
        tracks: vec![track_of(AudioCodec::Aac, 6)],
        sample_rate: 44100,
    });
    let full = plan(&inputs, &[]);
    let a = full.audio.unwrap().unwrap();
    assert_eq!((a.rate, a.channels, a.buffer), (44100, 6, BufferChoice::DeviceDefault));
    assert!(full
        .rejected
        .iter()
        .any(|r| r.stage == "audio sink" && r.reason.contains("could not read the sink")));
}

#[test]
fn a_surface_offering_only_bgra8_srgb_plans_sdr_and_names_what_it_offers() {
    let v = sources()
        .into_iter()
        .find(|v| v.colour.transfer == Transfer::Pq && v.colour.bit_depth == 10)
        .unwrap();
    let mut inputs = base(Some(v));
    inputs.video_decoders = software_all();
    inputs.display = DisplayModes {
        caps: DisplayCaps::hdr10(600.0),
        surface: Some(SurfaceOffer {
            hdr: SurfaceHdr::default(),
            formats: vec!["Bgra8Unorm SRGB".into()],
        }),
        refresh_mhz: vec![],
        link_bit_depths: vec![10],
    };
    let full = plan(&inputs, &[]);
    assert_eq!(full.video.unwrap().unwrap().render.output, OutputEncoding::Srgb);
    let row = full
        .rejected
        .iter()
        .find(|r| r.stage == "output")
        .expect("the output stage names why");
    assert!(row.reason.contains("Bgra8Unorm SRGB"), "{}", row.reason);
}

#[test]
fn an_unread_surface_never_promises_hdr_output() {
    let v = sources()
        .into_iter()
        .find(|v| v.colour.transfer == Transfer::Pq && v.colour.bit_depth == 10)
        .unwrap();
    let mut inputs = base(Some(v));
    inputs.video_decoders = software_all();
    inputs.display = DisplayModes {
        caps: DisplayCaps::hdr10(600.0),
        surface: None,
        refresh_mhz: vec![],
        link_bit_depths: vec![10],
    };
    let full = plan(&inputs, &[]);
    assert_eq!(full.video.unwrap().unwrap().render.output, OutputEncoding::Srgb);
    assert!(full
        .rejected
        .iter()
        .any(|r| r.stage == "output" && r.reason.contains("not read")));
}

fn track_of(codec: AudioCodec, channels: u32) -> TrackDesc {
    TrackDesc {
        index: 0,
        codec,
        channels,
        language: None,
        default: true,
    }
}

fn tracks() -> Vec<TrackDesc> {
    let mut out = Vec::new();
    for codec in [
        AudioCodec::Aac,
        AudioCodec::Ac3,
        AudioCodec::Eac3,
        AudioCodec::Dts,
        AudioCodec::DtsHd,
        AudioCodec::TrueHd,
        AudioCodec::Opus,
        AudioCodec::Flac,
        AudioCodec::Pcm,
    ] {
        for channels in [1, 2, 6, 8] {
            out.push(TrackDesc {
                index: 0,
                codec,
                channels,
                language: None,
                default: true,
            });
        }
    }
    out
}

fn sinks() -> Vec<SinkRange> {
    let mut out = Vec::new();
    for max_channels in [2, 6, 8] {
        for rates in [None, Some((44100, 48000)), Some((32000, 192000))] {
            for buffer_frames in [None, Some((128, 256)), Some((1, 8192)), Some((2048, 4096))] {
                for passthrough in [
                    vec![],
                    vec![AudioCodec::Ac3, AudioCodec::Eac3],
                    vec![AudioCodec::Ac3, AudioCodec::Eac3, AudioCodec::Dts, AudioCodec::TrueHd, AudioCodec::DtsHd],
                ] {
                    out.push(SinkRange {
                        name: "matrix sink".into(),
                        caps: SinkCaps {
                            max_channels,
                            passthrough,
                        },
                        rates,
                        buffer_frames,
                    });
                }
            }
        }
    }
    out
}

fn histories() -> Vec<BufferHistory> {
    let trials = |list: &[(u32, u64)]| {
        let mut h = BufferHistory::default();
        h.devices.insert(
            "matrix sink".into(),
            list.iter()
                .map(|(frames, underruns)| Trial {
                    frames: *frames,
                    underruns: *underruns,
                })
                .collect(),
        );
        h
    };
    vec![
        BufferHistory::default(),
        trials(&[(64, 9), (128, 0), (256, 0)]),
        trials(&[(128, 4), (512, 2)]),
        trials(&[(2048, 0), (4096, 0)]),
    ]
}

#[test]
fn every_audio_cell_has_a_route_and_stays_inside_the_sink_ranges() {
    let all_decoders = vec![
        AudioCodec::Aac,
        AudioCodec::Ac3,
        AudioCodec::Eac3,
        AudioCodec::Dts,
        AudioCodec::DtsHd,
        AudioCodec::TrueHd,
        AudioCodec::Opus,
        AudioCodec::Flac,
        AudioCodec::Pcm,
    ];
    let mut cells = 0usize;
    for sink in sinks() {
        for t in tracks() {
            for rate in [22050u32, 44100, 48000, 96000] {
                for history in histories() {
                    cells += 1;
                    let mut inputs = base(None);
                    inputs.sink = sink.clone();
                    inputs.audio_decoders = all_decoders.clone();
                    inputs.buffer_history = history.clone();
                    inputs.audio = Some(AudioSource {
                        tracks: vec![t.clone()],
                        sample_rate: rate,
                    });
                    let full = plan(&inputs, &[]);
                    let a = full.audio.unwrap().unwrap_or_else(|r| {
                        panic!("{:?} {:?}: {}", sink, t, r.reason)
                    });
                    if a.choice.route == Route::Passthrough {
                        assert!(sink.caps.passthrough.contains(&t.codec));
                    }
                    assert!(a.channels >= 1 && a.channels <= sink.caps.max_channels);
                    if let Some((lo, hi)) = sink.rates {
                        assert!(a.rate >= lo && a.rate <= hi);
                    }
                    match (a.buffer, sink.buffer_frames) {
                        (BufferChoice::Fixed(b), Some((lo, hi))) => {
                            assert!(b >= lo && b <= hi);
                            let clean: Vec<u32> = history
                                .devices
                                .get("matrix sink")
                                .map(|m| {
                                    m.iter()
                                        .filter(|t| t.underruns == 0 && t.frames >= lo && t.frames <= hi)
                                        .map(|t| t.frames)
                                        .collect()
                                })
                                .unwrap_or_default();
                            if clean.is_empty() {
                                assert_eq!(b, lo.max(1));
                            } else {
                                assert!(clean.contains(&b));
                                assert!(clean.iter().all(|f| *f >= b));
                            }
                        }
                        (BufferChoice::Fixed(_), None) => panic!("a size picked with no range"),
                        (BufferChoice::DeviceDefault, range) => assert_eq!(range, None),
                    }
                    assert!(full.rejected.iter().any(|r| r.stage == "audio buffer"));
                    for r in &full.rejected {
                        assert!(!r.reason.is_empty());
                    }
                }
            }
        }
    }
    assert_eq!(cells, 108 * 36 * 4 * 4);
}

#[test]
fn a_track_nothing_can_decode_or_pass_through_is_refused_with_a_reason() {
    let mut inputs = base(None);
    inputs.audio = Some(AudioSource {
        tracks: vec![TrackDesc {
            index: 0,
            codec: AudioCodec::TrueHd,
            channels: 8,
            language: None,
            default: true,
        }],
        sample_rate: 48000,
    });
    let r = plan(&inputs, &[]).audio.unwrap().unwrap_err();
    assert_eq!(r.stage, "audio route");
}
