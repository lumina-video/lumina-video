use crate::colour::{plan, ColourInfo, DisplayCaps, OutputEncoding, PlanStatus, ToneMap, Transfer};

const CTA_EXTENSION: u8 = 0x02;
const EXTENDED_TAG: u8 = 7;
const COLORIMETRY: u8 = 5;
const HDR_STATIC_METADATA: u8 = 6;

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct EdidHdr {
    pub eotf_sdr: bool,
    pub eotf_pq: bool,
    pub eotf_hlg: bool,
    pub bt2020_rgb: bool,
    pub max_nits: Option<f32>,
    pub max_frame_average_nits: Option<f32>,
    pub min_nits: Option<f32>,
}

fn luminance_code(cv: u8) -> f32 {
    50.0 * 2f32.powf(cv as f32 / 32.0)
}

pub fn parse_edid_hdr(edid: &[u8]) -> Option<EdidHdr> {
    let mut out = EdidHdr::default();
    let mut found = false;
    for block in edid.as_chunks::<128>().0.iter().skip(1) {
        if block.first() != Some(&CTA_EXTENSION) {
            continue;
        }
        let end = (*block.get(2)? as usize).min(block.len());
        let mut i = 4;
        while i < end {
            let header = *block.get(i)?;
            let len = (header & 0x1f) as usize;
            let payload = block.get(i + 1..(i + 1 + len).min(end))?;
            if header >> 5 == EXTENDED_TAG {
                match (payload.first(), payload.get(1..)) {
                    (Some(&HDR_STATIC_METADATA), Some(body)) => {
                        found = true;
                        let eotf = body.first().copied().unwrap_or(0);
                        out.eotf_sdr = eotf & 0x01 != 0;
                        out.eotf_pq = eotf & 0x04 != 0;
                        out.eotf_hlg = eotf & 0x08 != 0;
                        out.max_nits = body.get(2).filter(|v| **v != 0).map(|v| luminance_code(*v));
                        out.max_frame_average_nits =
                            body.get(3).filter(|v| **v != 0).map(|v| luminance_code(*v));
                        out.min_nits = match (out.max_nits, body.get(4)) {
                            (Some(max), Some(cv)) => {
                                Some(max * (*cv as f32 / 255.0).powi(2) / 100.0)
                            }
                            _ => None,
                        };
                    }
                    (Some(&COLORIMETRY), Some(body)) => {
                        out.bt2020_rgb = body.first().is_some_and(|b| b & 0x80 != 0);
                    }
                    _ => {}
                }
            }
            i += 1 + len;
        }
    }
    found.then_some(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SurfaceHdr {
    pub pq: bool,
    pub hlg: bool,
    pub scrgb: bool,
}

pub const UNKNOWN_PEAK_NITS: f32 = 1000.0;

pub fn display_caps(edid: Option<&EdidHdr>, surface: SurfaceHdr) -> DisplayCaps {
    let Some(edid) = edid else {
        return DisplayCaps::sdr();
    };
    let peak = edid.max_nits.unwrap_or(UNKNOWN_PEAK_NITS);
    let mut caps = if surface.pq && edid.eotf_pq {
        DisplayCaps::hdr10(peak)
    } else if surface.hlg && edid.eotf_hlg {
        DisplayCaps::hlg(peak)
    } else {
        return DisplayCaps::sdr();
    };
    caps.min_nits = edid.min_nits.unwrap_or(0.0);
    caps
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OutputHdrMetadata {
    pub red: (f32, f32),
    pub green: (f32, f32),
    pub blue: (f32, f32),
    pub white: (f32, f32),
    pub max_nits: f32,
    pub min_nits: f32,
    pub max_cll: f32,
    pub max_fall: f32,
}

const BT2020_RED: (f32, f32) = (0.708, 0.292);
const BT2020_GREEN: (f32, f32) = (0.170, 0.797);
const BT2020_BLUE: (f32, f32) = (0.131, 0.046);
const D65: (f32, f32) = (0.3127, 0.3290);

pub fn output_hdr_metadata(colour: &ColourInfo, caps: &DisplayCaps) -> Option<OutputHdrMetadata> {
    if !matches!(caps.target, OutputEncoding::Pq | OutputEncoding::Hlg) {
        return None;
    }
    let p = plan(colour, caps);
    if !matches!(
        p.status,
        PlanStatus::Render | PlanStatus::RenderAfterProfile5Reshaping
    ) {
        return None;
    }
    let mastering = colour.mastering;
    let (red, green, blue, white) = match mastering {
        Some(m) if m.has_primaries() => (m.red, m.green, m.blue, m.white),
        _ => (BT2020_RED, BT2020_GREEN, BT2020_BLUE, D65),
    };
    let max_nits = match (p.source_transfer, p.tone_map) {
        (_, ToneMap::Bt2390 { target_peak, .. }) => target_peak,
        (_, ToneMap::HlgOotf { display_peak }) => display_peak,
        (Transfer::Pq, ToneMap::None) => colour.source_peak_nits(),
        (Transfer::Hlg, ToneMap::None) => caps.peak_nits,
        _ => caps.sdr_white_nits,
    };
    let min_nits = match p.tone_map {
        ToneMap::None if p.source_transfer == Transfer::Pq => mastering
            .filter(|m| m.max_nits > 0.0)
            .map(|m| m.min_nits)
            .unwrap_or(caps.min_nits),
        _ => caps.min_nits,
    };
    let light = colour.content_light.filter(|c| c.max_cll > 0);
    let max_cll = light
        .map(|c| (c.max_cll as f32).min(max_nits))
        .unwrap_or(max_nits);
    let max_fall = light
        .filter(|c| c.max_fall > 0)
        .map(|c| (c.max_fall as f32).min(max_cll))
        .unwrap_or(max_cll);
    Some(OutputHdrMetadata {
        red,
        green,
        blue,
        white,
        max_nits,
        min_nits,
        max_cll,
        max_fall,
    })
}

#[cfg(target_os = "linux")]
pub fn read_connector_edid(connector: &str) -> Option<Vec<u8>> {
    let dir = std::fs::read_dir("/sys/class/drm").ok()?;
    for entry in dir.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let Some((card, port)) = name.split_once('-') else {
            continue;
        };
        if port != connector || !card.starts_with("card") {
            continue;
        }
        let status = std::fs::read_to_string(entry.path().join("status")).unwrap_or_default();
        if status.trim() != "connected" {
            continue;
        }
        let edid = std::fs::read(entry.path().join("edid")).ok()?;
        if !edid.is_empty() {
            return Some(edid);
        }
    }
    None
}

#[cfg(target_os = "linux")]
pub fn connector_pci_bus(connector: &str) -> Option<String> {
    let dir = std::fs::read_dir("/sys/class/drm").ok()?;
    for entry in dir.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let Some((card, port)) = name.split_once('-') else {
            continue;
        };
        if port != connector || !card.starts_with("card") {
            continue;
        }
        let device = std::fs::canonicalize(format!("/sys/class/drm/{card}/device")).ok()?;
        return device.file_name().map(|n| n.to_string_lossy().into_owned());
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::colour::{ContentLight, MasteringDisplay, Matrix, Primaries, Range};

    const ODYSSEY_G95SD_CTA: &str = "020330f144903f04032309070783010000e305c3016d1a0000020730f0000460024b02e6060501604a00e5018b849039565e00a0a0a0295030203500a9504100001a6fc200a0a0a0555030203500a9504100001a34e98018713833406c203500a9504100001a476b0018f1381f4030203a00a9504100001a000000000000000e";

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
            .collect()
    }

    fn odyssey_edid() -> Vec<u8> {
        let mut edid = vec![0u8; 128];
        edid.extend(hex(ODYSSEY_G95SD_CTA));
        edid
    }

    fn hdr10_source(max: f32) -> ColourInfo {
        ColourInfo {
            primaries: Primaries::Bt2020,
            transfer: Transfer::Pq,
            matrix: Matrix::Bt2020NonConstant,
            range: Range::Limited,
            bit_depth: 10,
            mastering: Some(MasteringDisplay {
                red: (0.68, 0.32),
                green: (0.265, 0.69),
                blue: (0.15, 0.06),
                white: (0.3127, 0.329),
                max_nits: max,
                min_nits: 0.005,
            }),
            content_light: Some(ContentLight {
                max_cll: 1000,
                max_fall: 400,
            }),
            width: 3840,
            ..Default::default()
        }
    }

    #[test]
    fn odyssey_edid_reports_pq_at_400_nits_and_no_hlg() {
        let hdr = parse_edid_hdr(&odyssey_edid()).expect("hdr block");
        assert!(hdr.eotf_sdr && hdr.eotf_pq && !hdr.eotf_hlg);
        assert!(hdr.bt2020_rgb);
        assert_eq!(hdr.max_nits, Some(400.0));
        let fall = hdr.max_frame_average_nits.expect("fall");
        assert!((fall - 248.6).abs() < 0.5, "{fall}");
        assert_eq!(hdr.min_nits, Some(0.0));
    }

    #[test]
    fn edid_without_a_cta_hdr_block_is_none() {
        assert_eq!(parse_edid_hdr(&[0u8; 256]), None);
        assert_eq!(parse_edid_hdr(&[]), None);
        let mut cut = odyssey_edid();
        cut.truncate(200);
        assert_eq!(parse_edid_hdr(&cut), None);
    }

    #[test]
    fn hostile_edid_lengths_do_not_panic() {
        let mut edid = odyssey_edid();
        for i in 128..edid.len() {
            let keep = edid[i];
            for v in [0u8, 0x1f, 0xe0, 0xff] {
                edid[i] = v;
                let _ = parse_edid_hdr(&edid);
            }
            edid[i] = keep;
        }
    }

    #[test]
    fn pq_surface_on_a_pq_panel_gives_hdr10_at_the_edid_peak() {
        let hdr = parse_edid_hdr(&odyssey_edid());
        let surface = SurfaceHdr {
            pq: true,
            hlg: true,
            scrgb: true,
        };
        let caps = display_caps(hdr.as_ref(), surface);
        assert_eq!(caps, DisplayCaps::hdr10(400.0));
    }

    #[test]
    fn sdr_panel_or_sdr_surface_stays_sdr() {
        let hdr = parse_edid_hdr(&odyssey_edid());
        assert_eq!(
            display_caps(hdr.as_ref(), SurfaceHdr::default()),
            DisplayCaps::sdr()
        );
        let all = SurfaceHdr {
            pq: true,
            hlg: true,
            scrgb: true,
        };
        assert_eq!(display_caps(None, all), DisplayCaps::sdr());
        let sdr_panel = EdidHdr {
            eotf_sdr: true,
            ..Default::default()
        };
        assert_eq!(display_caps(Some(&sdr_panel), all), DisplayCaps::sdr());
    }

    #[test]
    fn hlg_only_panel_gets_hlg_caps() {
        let panel = EdidHdr {
            eotf_hlg: true,
            max_nits: Some(600.0),
            ..Default::default()
        };
        let surface = SurfaceHdr {
            pq: true,
            hlg: true,
            scrgb: false,
        };
        assert_eq!(display_caps(Some(&panel), surface), DisplayCaps::hlg(600.0));
    }

    #[test]
    fn metadata_describes_the_tone_mapped_output_not_the_source() {
        let m = output_hdr_metadata(&hdr10_source(1000.0), &DisplayCaps::hdr10(400.0))
            .expect("metadata");
        assert_eq!(m.max_nits, 400.0);
        assert_eq!(m.max_cll, 400.0);
        assert_eq!(m.max_fall, 400.0);
        assert_eq!(m.red, (0.68, 0.32));
    }

    #[test]
    fn a_plan_the_renderer_refuses_sends_no_hdr_metadata() {
        use crate::colour::{DolbyVisionInfo, DolbyVisionProfile};
        let profile5 = |compat: u8, profile: DolbyVisionProfile| ColourInfo {
            dolby_vision: Some(DolbyVisionInfo {
                profile,
                level: 6,
                rpu_present: true,
                el_present: false,
                bl_present: true,
                bl_compatibility_id: compat,
                inferred: false,
            }),
            ..hdr10_source(1000.0)
        };
        let caps = DisplayCaps::hdr10(1000.0);
        assert_eq!(
            output_hdr_metadata(&profile5(0, DolbyVisionProfile::P5), &caps),
            None
        );
        assert!(output_hdr_metadata(&profile5(1, DolbyVisionProfile::P8), &caps).is_some());
    }

    #[test]
    fn mastering_primaries_without_a_peak_still_reach_the_display() {
        let mut source = hdr10_source(0.0);
        if let Some(m) = source.mastering.as_mut() {
            m.min_nits = 0.0;
        }
        let m = output_hdr_metadata(&source, &DisplayCaps::hdr10(4000.0)).expect("metadata");
        assert_eq!(m.red, (0.68, 0.32));
        assert_eq!(m.green, (0.265, 0.69));
        assert_eq!(m.max_nits, 1000.0);
    }

    #[test]
    fn metadata_passes_the_source_through_when_no_tone_mapping_is_needed() {
        let m = output_hdr_metadata(&hdr10_source(1000.0), &DisplayCaps::hdr10(4000.0))
            .expect("metadata");
        assert_eq!(m.max_nits, 1000.0);
        assert_eq!(m.min_nits, 0.005);
        assert_eq!(m.max_cll, 1000.0);
        assert_eq!(m.max_fall, 400.0);
    }

    #[test]
    fn hlg_to_pq_metadata_uses_the_display_peak_and_bt2020() {
        let hlg = ColourInfo {
            transfer: Transfer::Hlg,
            mastering: None,
            content_light: None,
            ..hdr10_source(1000.0)
        };
        let m = output_hdr_metadata(&hlg, &DisplayCaps::hdr10(400.0)).expect("metadata");
        assert_eq!(m.max_nits, 400.0);
        assert_eq!(m.red, BT2020_RED);
        assert_eq!(m.white, D65);
    }

    #[test]
    fn sdr_target_has_no_metadata() {
        assert_eq!(
            output_hdr_metadata(&hdr10_source(1000.0), &DisplayCaps::sdr()),
            None
        );
    }
}
