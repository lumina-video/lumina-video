use crate::colour::{GamutMap, OutputEncoding, RenderPlan, ToneMap, Transfer};

const M1: f32 = 2610.0 / 16384.0;
const M2: f32 = 2523.0 / 4096.0 * 128.0;
const C1: f32 = 3424.0 / 4096.0;
const C2: f32 = 2413.0 / 4096.0 * 32.0;
const C3: f32 = 2392.0 / 4096.0 * 32.0;

pub const PQ_PEAK_NITS: f32 = 10000.0;
pub const SCRGB_WHITE_NITS: f32 = 80.0;

const HLG_A: f32 = 0.178_832_77;
const HLG_B: f32 = 0.284_668_92;
const HLG_C: f32 = 0.559_910_7;

pub fn pq_eotf(e: f32) -> f32 {
    let p = e.clamp(0.0, 1.0).powf(1.0 / M2);
    let num = (p - C1).max(0.0);
    let den = C2 - C3 * p;
    PQ_PEAK_NITS * (num / den).powf(1.0 / M1)
}

pub fn pq_inverse_eotf(nits: f32) -> f32 {
    let y = (nits / PQ_PEAK_NITS).clamp(0.0, 1.0).powf(M1);
    ((C1 + C2 * y) / (1.0 + C3 * y)).powf(M2)
}

pub fn bt2390(e: f32, source_peak: f32, source_min: f32, target_peak: f32, target_min: f32) -> f32 {
    let ew = pq_inverse_eotf(source_peak);
    let eb = pq_inverse_eotf(source_min);
    let etw = pq_inverse_eotf(target_peak);
    let etb = pq_inverse_eotf(target_min);
    let range = (ew - eb).max(1e-6);
    let e1 = ((e - eb) / range).min(1.0);
    let max_lum = (etw - eb) / range;
    let min_lum = (etb - eb) / range;
    let ks = 1.5 * max_lum - 0.5;
    let e2 = if e1 < ks || ks >= 1.0 {
        e1
    } else {
        let t = (e1 - ks) / (1.0 - ks);
        let t2 = t * t;
        let t3 = t2 * t;
        (2.0 * t3 - 3.0 * t2 + 1.0) * ks
            + (t3 - 2.0 * t2 + t) * (1.0 - ks)
            + (-2.0 * t3 + 3.0 * t2) * max_lum
    };
    let inv = 1.0 - e2;
    let inv2 = inv * inv;
    let e3 = e2 + min_lum * inv2 * inv2;
    e3.max(0.0) * range + eb
}

pub fn hlg_inverse_oetf(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    if x <= 0.5 {
        x * x / 3.0
    } else {
        (((x - HLG_C) / HLG_A).exp() + HLG_B) / 12.0
    }
}

pub fn hlg_oetf(e: f32) -> f32 {
    let e = e.clamp(0.0, 1.0);
    if e <= 1.0 / 12.0 {
        (3.0 * e).sqrt()
    } else {
        HLG_A * (12.0 * e - HLG_B).ln() + HLG_C
    }
}

pub fn hlg_system_gamma(display_peak_nits: f32) -> f32 {
    1.2 + 0.42 * (display_peak_nits.clamp(400.0, 4000.0) / 1000.0).log10()
}

pub fn bt2020_luma(rgb: [f32; 3]) -> f32 {
    0.2627 * rgb[0] + 0.6780 * rgb[1] + 0.0593 * rgb[2]
}

pub fn hlg_ootf(scene: [f32; 3], gamma: f32) -> [f32; 3] {
    let ys = bt2020_luma(scene).max(0.0);
    let k = if ys > 0.0 { ys.powf(gamma - 1.0) } else { 0.0 };
    [scene[0] * k, scene[1] * k, scene[2] * k]
}

pub fn hlg_inverse_ootf(display: [f32; 3], gamma: f32) -> [f32; 3] {
    let yd = bt2020_luma(display).max(0.0);
    let k = if yd > 0.0 {
        yd.powf((1.0 - gamma) / gamma)
    } else {
        0.0
    };
    [display[0] * k, display[1] * k, display[2] * k]
}

pub fn bt2020_to_bt709(rgb: [f32; 3]) -> [f32; 3] {
    let [r, g, b] = rgb;
    [
        1.660_491 * r - 0.587_641_1 * g - 0.072_849_86 * b,
        -0.124_550_48 * r + 1.132_899_9 * g - 0.008_349_42 * b,
        -0.018_150_76 * r - 0.100_578_9 * g + 1.118_729_7 * b,
    ]
}

pub fn srgb_encode(l: f32) -> f32 {
    let l = l.clamp(0.0, 1.0);
    if l <= 0.003_130_8 {
        12.92 * l
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    }
}

pub fn srgb_decode(e: f32) -> f32 {
    let e = e.clamp(0.0, 1.0);
    if e <= 0.040_45 {
        e / 12.92
    } else {
        ((e + 0.055) / 1.055).powf(2.4)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToneParams {
    pub source: Transfer,
    pub output: OutputEncoding,
    pub tone_map: bool,
    pub gamut: bool,
    pub source_peak: f32,
    pub source_min: f32,
    pub target_peak: f32,
    pub target_min: f32,
    pub sdr_white: f32,
    pub hlg_gamma: f32,
}

impl ToneParams {
    pub fn identity() -> Self {
        Self {
            source: Transfer::Srgb,
            output: OutputEncoding::Srgb,
            tone_map: false,
            gamut: false,
            source_peak: 100.0,
            source_min: 0.0,
            target_peak: 100.0,
            target_min: 0.0,
            sdr_white: 203.0,
            hlg_gamma: 1.2,
        }
    }

    pub fn from_plan(plan: &RenderPlan, source_min: f32, target_min: f32) -> Self {
        let mut p = Self::identity();
        p.source = plan.source_transfer;
        p.output = plan.output;
        p.gamut = plan.gamut == GamutMap::Bt2020ToBt709;
        p.sdr_white = plan.sdr_white_nits;
        p.source_min = source_min;
        p.target_min = target_min;
        match plan.tone_map {
            ToneMap::None => {}
            ToneMap::Bt2390 {
                source_peak,
                target_peak,
                ..
            } => {
                p.tone_map = true;
                p.source_peak = source_peak;
                p.target_peak = target_peak;
            }
            ToneMap::HlgOotf { display_peak } => {
                p.tone_map = true;
                p.target_peak = display_peak;
                p.hlg_gamma = hlg_system_gamma(display_peak);
            }
        }
        p
    }

    pub fn is_identity(&self) -> bool {
        let sdr_to_sdr = matches!(
            self.source,
            Transfer::Srgb | Transfer::Bt709 | Transfer::Unspecified
        ) && self.output == OutputEncoding::Srgb;
        let hlg_passthrough =
            self.source == Transfer::Hlg && self.output == OutputEncoding::Hlg && !self.tone_map;
        let pq_passthrough =
            self.source == Transfer::Pq && self.output == OutputEncoding::Pq && !self.tone_map;
        (sdr_to_sdr || hlg_passthrough || pq_passthrough) && !self.gamut
    }
}

fn encode_output(nits: [f32; 3], p: &ToneParams) -> [f32; 3] {
    match p.output {
        OutputEncoding::Srgb => {
            let peak = p.target_peak.max(1.0);
            [
                srgb_encode(nits[0] / peak),
                srgb_encode(nits[1] / peak),
                srgb_encode(nits[2] / peak),
            ]
        }
        OutputEncoding::Pq => [
            pq_inverse_eotf(nits[0]),
            pq_inverse_eotf(nits[1]),
            pq_inverse_eotf(nits[2]),
        ],
        OutputEncoding::Hlg => {
            let peak = p.target_peak.max(1.0);
            let norm = [nits[0] / peak, nits[1] / peak, nits[2] / peak];
            let scene = hlg_inverse_ootf(norm, p.hlg_gamma);
            [hlg_oetf(scene[0]), hlg_oetf(scene[1]), hlg_oetf(scene[2])]
        }
        OutputEncoding::ScrgbLinear => [
            nits[0] / SCRGB_WHITE_NITS,
            nits[1] / SCRGB_WHITE_NITS,
            nits[2] / SCRGB_WHITE_NITS,
        ],
    }
}

pub fn convert(rgb: [f32; 3], p: &ToneParams) -> [f32; 3] {
    if p.is_identity() {
        return rgb;
    }
    let mut nits = match p.source {
        Transfer::Pq => {
            let mapped = if p.tone_map {
                rgb.map(|e| bt2390(e, p.source_peak, p.source_min, p.target_peak, p.target_min))
            } else {
                rgb
            };
            mapped.map(pq_eotf)
        }
        Transfer::Hlg => {
            let scene = rgb.map(hlg_inverse_oetf);
            let peak = if p.target_peak > 0.0 {
                p.target_peak
            } else {
                1000.0
            };
            hlg_ootf(scene, p.hlg_gamma).map(|v| v * peak)
        }
        _ => {
            let white = if p.output == OutputEncoding::Srgb {
                p.target_peak.max(1.0)
            } else {
                p.sdr_white
            };
            rgb.map(|e| srgb_decode(e) * white)
        }
    };
    if p.gamut {
        nits = bt2020_to_bt709(nits);
    }
    encode_output(nits, p)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn pq_matches_the_st2084_table() {
        let table = [
            (0.0f32, 0.0f32),
            (0.1, 0.062_5),
            (1.0, 0.150_8),
            (10.0, 0.30),
            (100.0, 0.508_08),
            (203.0, 0.580_69),
            (1000.0, 0.751_83),
            (10000.0, 1.0),
        ];
        for (nits, code) in table {
            let e = pq_inverse_eotf(nits);
            assert!(close(e, code, 0.004), "{nits} nits gave {e}, want {code}");
        }
    }

    #[test]
    fn pq_round_trips() {
        for i in 0..=100 {
            let e = i as f32 / 100.0;
            let back = pq_inverse_eotf(pq_eotf(e));
            assert!(close(back, e, 2e-4), "{e} -> {back}");
        }
        assert!(close(pq_eotf(1.0), 10000.0, 1.0));
        assert_eq!(pq_eotf(0.0), 0.0);
    }

    #[test]
    fn bt2390_clips_signal_above_the_mastering_peak_to_the_target_peak() {
        let (sp, sm, tp, tm) = (1000.0, 0.0001, 400.0, 0.0);
        let target = pq_inverse_eotf(tp);
        let mut last = 0.0;
        for nits in [1000.0f32, 1500.0, 2000.0, 4000.0, 10000.0] {
            let m = bt2390(pq_inverse_eotf(nits), sp, sm, tp, tm);
            assert!(
                m <= target + 1e-4,
                "{nits} nits mapped to {} nits, above the {tp} nit target",
                pq_eotf(m)
            );
            assert!(m >= last - 1e-6, "not monotonic at {nits} nits");
            last = m;
        }
    }

    #[test]
    fn bt2390_invariants() {
        let (sp, sm, tp, tm) = (1000.0, 0.005, 100.0, 0.0);
        let ew = pq_inverse_eotf(sp);
        let mapped_peak = bt2390(ew, sp, sm, tp, tm);
        assert!(close(mapped_peak, pq_inverse_eotf(tp), 1e-3));
        let mut last = -1.0;
        for i in 0..=200 {
            let e = ew * i as f32 / 200.0;
            let m = bt2390(e, sp, sm, tp, tm);
            assert!(m >= last - 1e-6, "not monotonic at {i}");
            last = m;
        }
        let low = pq_inverse_eotf(5.0);
        assert!(close(bt2390(low, sp, 0.0, tp, 0.0), low, 1e-5));
        let same = bt2390(0.5, 1000.0, 0.0, 1000.0, 0.0);
        assert!(close(same, 0.5, 1e-5));
        assert!(bt2390(0.0, sp, 0.0, tp, 0.0).abs() < 1e-5);
    }

    #[test]
    fn hlg_reference_points() {
        assert!(close(hlg_inverse_oetf(0.5), 1.0 / 12.0, 1e-6));
        assert!(close(hlg_inverse_oetf(1.0), 1.0, 1e-4));
        assert!(close(hlg_oetf(1.0), 1.0, 1e-4));
        assert!(close(hlg_oetf(1.0 / 12.0), 0.5, 1e-6));
        for i in 0..=50 {
            let x = i as f32 / 50.0;
            assert!(close(hlg_oetf(hlg_inverse_oetf(x)), x, 1e-4));
        }
        assert!(close(hlg_system_gamma(1000.0), 1.2, 1e-6));
        assert!(hlg_system_gamma(4000.0) > 1.4);
        assert!(close(
            hlg_system_gamma(100.0),
            hlg_system_gamma(400.0),
            1e-6
        ));
    }

    #[test]
    fn hlg_ootf_round_trips_and_keeps_neutral_grey() {
        let scene = [0.2, 0.2, 0.2];
        let g = 1.2;
        let d = hlg_ootf(scene, g);
        assert!(close(d[0], 0.2f32.powf(1.2), 1e-5));
        let back = hlg_inverse_ootf(d, g);
        for i in 0..3 {
            assert!(close(back[i], scene[i], 1e-5));
        }
        let colour = [0.4, 0.1, 0.05];
        let back = hlg_inverse_ootf(hlg_ootf(colour, 1.2), 1.2);
        for i in 0..3 {
            assert!(close(back[i], colour[i], 1e-5));
        }
    }

    #[test]
    fn gamut_matrix_keeps_white_and_inverts_the_known_primary() {
        let w = bt2020_to_bt709([1.0, 1.0, 1.0]);
        for c in w {
            assert!(close(c, 1.0, 1e-3));
        }
        let red = bt2020_to_bt709([1.0, 0.0, 0.0]);
        assert!(red[0] > 1.6 && red[1] < 0.0);
    }

    #[test]
    fn srgb_round_trips() {
        for i in 0..=100 {
            let e = i as f32 / 100.0;
            assert!(close(srgb_encode(srgb_decode(e)), e, 1e-5));
        }
    }

    fn params(source: Transfer, output: OutputEncoding) -> ToneParams {
        ToneParams {
            source,
            output,
            tone_map: true,
            gamut: false,
            source_peak: 1000.0,
            source_min: 0.0,
            target_peak: 100.0,
            target_min: 0.0,
            sdr_white: 203.0,
            hlg_gamma: 1.2,
        }
    }

    #[test]
    fn pq_to_sdr_maps_the_mastering_peak_to_white() {
        let p = params(Transfer::Pq, OutputEncoding::Srgb);
        let white = convert([pq_inverse_eotf(1000.0); 3], &p);
        assert!(white.iter().all(|v| close(*v, 1.0, 5e-3)), "{white:?}");
        let black = convert([0.0; 3], &p);
        assert!(black.iter().all(|v| v.abs() < 1e-4));
        let mid = convert([pq_inverse_eotf(50.0); 3], &p);
        assert!(mid[0] > 0.5 && mid[0] < 0.9);
    }

    #[test]
    fn pq_passthrough_is_identity() {
        let p = ToneParams {
            tone_map: false,
            target_peak: 1000.0,
            ..params(Transfer::Pq, OutputEncoding::Pq)
        };
        let rgb = [0.1, 0.5, 0.9];
        assert_eq!(convert(rgb, &p), rgb);
    }

    #[test]
    fn hlg_to_sdr_is_monotonic_and_bounded() {
        let p = params(Transfer::Hlg, OutputEncoding::Srgb);
        let mut last = -1.0;
        for i in 0..=100 {
            let x = i as f32 / 100.0;
            let out = convert([x; 3], &p)[0];
            assert!(out >= last && out <= 1.0001);
            last = out;
        }
        assert!(close(convert([1.0; 3], &p)[0], 1.0, 1e-3));
    }

    #[test]
    fn hlg_to_pq_then_back_matches_display_light() {
        let p = ToneParams {
            hlg_gamma: hlg_system_gamma(1000.0),
            target_peak: 1000.0,
            ..params(Transfer::Hlg, OutputEncoding::Pq)
        };
        let out = convert([1.0; 3], &p);
        assert!(close(pq_eotf(out[0]), 1000.0, 10.0));
    }

    #[test]
    fn sdr_to_scrgb_places_white_at_the_sdr_white_level() {
        let p = ToneParams {
            tone_map: false,
            ..params(Transfer::Srgb, OutputEncoding::ScrgbLinear)
        };
        let out = convert([1.0; 3], &p);
        assert!(close(out[0], 203.0 / 80.0, 1e-4));
    }

    #[test]
    fn plan_to_params_carries_the_peaks() {
        use crate::colour::{
            plan, ColourInfo, DisplayCaps, MasteringDisplay, Matrix, Primaries, Range,
        };
        let colour = ColourInfo {
            primaries: Primaries::Bt2020,
            transfer: Transfer::Pq,
            matrix: Matrix::Bt2020NonConstant,
            range: Range::Limited,
            bit_depth: 10,
            mastering: Some(MasteringDisplay {
                max_nits: 4000.0,
                min_nits: 0.005,
                ..Default::default()
            }),
            ..Default::default()
        };
        let plan = plan(&colour, &DisplayCaps::sdr());
        let p = ToneParams::from_plan(&plan, 0.005, 0.0);
        assert!(p.tone_map && p.gamut);
        assert_eq!(p.source_peak, 4000.0);
        assert_eq!(p.target_peak, 100.0);
        assert!(!ToneParams::identity().tone_map);
        assert!(ToneParams::identity().is_identity());
    }
}
