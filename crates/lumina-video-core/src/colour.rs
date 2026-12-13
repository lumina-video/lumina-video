#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Primaries {
    Bt709,
    Bt601,
    Bt2020,
    DisplayP3,
    #[default]
    Unspecified,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Transfer {
    Srgb,
    Bt709,
    Pq,
    Hlg,
    Linear,
    #[default]
    Unspecified,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Matrix {
    Bt709,
    Bt601,
    Bt2020NonConstant,
    Bt2020Constant,
    Identity,
    Ipt,
    #[default]
    Unspecified,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Range {
    Limited,
    Full,
    #[default]
    Unspecified,
}

impl Primaries {
    pub fn from_h273(code: u8) -> Self {
        match code {
            1 => Primaries::Bt709,
            5 | 6 => Primaries::Bt601,
            9 => Primaries::Bt2020,
            12 => Primaries::DisplayP3,
            _ => Primaries::Unspecified,
        }
    }
}

impl Transfer {
    pub fn from_h273(code: u8) -> Self {
        match code {
            1 | 6 | 14 | 15 => Transfer::Bt709,
            8 => Transfer::Linear,
            13 => Transfer::Srgb,
            16 => Transfer::Pq,
            18 => Transfer::Hlg,
            _ => Transfer::Unspecified,
        }
    }
}

impl Matrix {
    pub fn from_h273(code: u8) -> Self {
        match code {
            0 => Matrix::Identity,
            1 => Matrix::Bt709,
            5 | 6 => Matrix::Bt601,
            9 => Matrix::Bt2020NonConstant,
            10 => Matrix::Bt2020Constant,
            15 => Matrix::Ipt,
            _ => Matrix::Unspecified,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MasteringDisplay {
    pub red: (f32, f32),
    pub green: (f32, f32),
    pub blue: (f32, f32),
    pub white: (f32, f32),
    pub max_nits: f32,
    pub min_nits: f32,
}

impl MasteringDisplay {
    pub fn has_primaries(&self) -> bool {
        self.red != (0.0, 0.0) && self.white != (0.0, 0.0)
    }

    pub fn is_present(&self) -> bool {
        self.has_primaries() || self.max_nits > 0.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ContentLight {
    pub max_cll: u16,
    pub max_fall: u16,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Hdr10Plus {
    pub application_version: u8,
    pub targeted_peak_nits: f32,
    pub maxscl: [f32; 3],
    pub average_maxrgb: f32,
    pub percentiles: Vec<(u8, f32)>,
    pub knee_point: Option<(f32, f32)>,
    pub bezier_anchors: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DolbyVisionProfile {
    P4,
    P5,
    P7,
    P8,
    P9,
    P10,
    Unknown(u8),
}

impl DolbyVisionProfile {
    pub fn from_number(n: u8) -> Self {
        match n {
            4 => Self::P4,
            5 => Self::P5,
            7 => Self::P7,
            8 => Self::P8,
            9 => Self::P9,
            10 => Self::P10,
            other => Self::Unknown(other),
        }
    }

    pub fn number(self) -> u8 {
        match self {
            Self::P4 => 4,
            Self::P5 => 5,
            Self::P7 => 7,
            Self::P8 => 8,
            Self::P9 => 9,
            Self::P10 => 10,
            Self::Unknown(n) => n,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DolbyVisionBase {
    NoCompatibleBase,
    Hdr10,
    Sdr,
    Hlg,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DolbyVisionInfo {
    pub profile: DolbyVisionProfile,
    pub level: u8,
    pub rpu_present: bool,
    pub el_present: bool,
    pub bl_present: bool,
    pub bl_compatibility_id: u8,
    pub inferred: bool,
}

impl DolbyVisionInfo {
    pub fn base(&self) -> DolbyVisionBase {
        match self.profile {
            DolbyVisionProfile::P5 => DolbyVisionBase::NoCompatibleBase,
            DolbyVisionProfile::P7 => DolbyVisionBase::Hdr10,
            DolbyVisionProfile::P4 | DolbyVisionProfile::P9 => DolbyVisionBase::Sdr,
            DolbyVisionProfile::P8 | DolbyVisionProfile::P10 => match self.bl_compatibility_id {
                0 => DolbyVisionBase::NoCompatibleBase,
                1 | 6 => DolbyVisionBase::Hdr10,
                2 => DolbyVisionBase::Sdr,
                4 => DolbyVisionBase::Hlg,
                _ => DolbyVisionBase::Unknown,
            },
            DolbyVisionProfile::Unknown(_) => DolbyVisionBase::Unknown,
        }
    }

    pub fn label(&self) -> String {
        match self.profile {
            DolbyVisionProfile::P8 | DolbyVisionProfile::P10 => format!(
                "Dolby Vision profile {}.{}",
                self.profile.number(),
                self.bl_compatibility_id
            ),
            p => format!("Dolby Vision profile {}", p.number()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct ColourInfo {
    pub primaries: Primaries,
    pub transfer: Transfer,
    pub matrix: Matrix,
    pub range: Range,
    pub bit_depth: u8,
    pub mastering: Option<MasteringDisplay>,
    pub content_light: Option<ContentLight>,
    pub dynamic: Option<Hdr10Plus>,
    pub dolby_vision: Option<DolbyVisionInfo>,
    pub width: u32,
}

impl ColourInfo {
    pub fn has_hdr_metadata(&self) -> bool {
        self.mastering.is_some() || self.content_light.is_some() || self.dynamic.is_some()
    }

    pub fn resolved(&self) -> ColourInfo {
        let mut out = self.clone();
        let untagged = self.primaries == Primaries::Unspecified
            && self.transfer == Transfer::Unspecified
            && self.matrix == Matrix::Unspecified;
        if untagged && self.bit_depth >= 10 && self.width >= 3840 && self.has_hdr_metadata() {
            out.primaries = Primaries::Bt2020;
            out.transfer = Transfer::Pq;
            out.matrix = Matrix::Bt2020NonConstant;
        }
        if out.primaries == Primaries::Unspecified {
            out.primaries = if out.matrix == Matrix::Bt2020NonConstant {
                Primaries::Bt2020
            } else if out.matrix == Matrix::Bt601 {
                Primaries::Bt601
            } else {
                Primaries::Bt709
            };
        }
        if out.transfer == Transfer::Unspecified {
            out.transfer = Transfer::Srgb;
        }
        if out.matrix == Matrix::Unspecified {
            out.matrix = match out.primaries {
                Primaries::Bt2020 => Matrix::Bt2020NonConstant,
                Primaries::Bt601 => Matrix::Bt601,
                _ => Matrix::Bt709,
            };
        }
        if out.range == Range::Unspecified {
            out.range = Range::Limited;
        }
        if out.bit_depth == 0 {
            out.bit_depth = 8;
        }
        out
    }

    pub fn source_peak_nits(&self) -> f32 {
        if let Some(m) = &self.mastering {
            if m.max_nits > 0.0 {
                return m.max_nits;
            }
        }
        if let Some(c) = &self.content_light {
            if c.max_cll > 0 {
                return c.max_cll as f32;
            }
        }
        1000.0
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct FrameColour {
    pub mastering: Option<MasteringDisplay>,
    pub content_light: Option<ContentLight>,
    pub hdr10_plus: Option<Hdr10Plus>,
    pub dolby_vision_rpu: Option<crate::colour_parse::RpuHeader>,
}

impl FrameColour {
    pub fn is_empty(&self) -> bool {
        self.mastering.is_none()
            && self.content_light.is_none()
            && self.hdr10_plus.is_none()
            && self.dolby_vision_rpu.is_none()
    }
}

impl ColourInfo {
    pub fn with_frame(&self, side: &FrameColour) -> ColourInfo {
        let mut out = self.clone();
        if side.mastering.is_some() {
            out.mastering = side.mastering;
        }
        if side.content_light.is_some() {
            out.content_light = side.content_light;
        }
        if side.hdr10_plus.is_some() {
            out.dynamic = side.hdr10_plus.clone();
        }
        if let (Some(rpu), None) = (&side.dolby_vision_rpu, &out.dolby_vision) {
            out.dolby_vision = Some(crate::colour_parse::infer_dolby_vision(
                rpu,
                false,
                out.transfer == Transfer::Pq,
                out.transfer == Transfer::Hlg,
                out.matrix == Matrix::Ipt,
            ));
        }
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DisplayKind {
    #[default]
    Sdr,
    Hdr10,
    Hlg,
    Scrgb,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OutputEncoding {
    #[default]
    Srgb,
    Pq,
    Hlg,
    ScrgbLinear,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DisplayCaps {
    pub kind: DisplayKind,
    pub peak_nits: f32,
    pub min_nits: f32,
    pub sdr_white_nits: f32,
    pub dolby_vision_native: bool,
    pub allow_profile5_reshaping: bool,
    pub target: OutputEncoding,
}

impl Default for DisplayCaps {
    fn default() -> Self {
        Self::sdr()
    }
}

impl DisplayCaps {
    pub fn sdr() -> Self {
        Self {
            kind: DisplayKind::Sdr,
            peak_nits: 100.0,
            min_nits: 0.0,
            sdr_white_nits: 203.0,
            dolby_vision_native: false,
            allow_profile5_reshaping: false,
            target: OutputEncoding::Srgb,
        }
    }

    pub fn hdr10(peak_nits: f32) -> Self {
        Self {
            kind: DisplayKind::Hdr10,
            peak_nits,
            target: OutputEncoding::Pq,
            ..Self::sdr()
        }
    }

    pub fn hlg(peak_nits: f32) -> Self {
        Self {
            kind: DisplayKind::Hlg,
            peak_nits,
            target: OutputEncoding::Hlg,
            ..Self::sdr()
        }
    }

    pub fn scrgb(peak_nits: f32) -> Self {
        Self {
            kind: DisplayKind::Scrgb,
            peak_nits,
            target: OutputEncoding::ScrgbLinear,
            ..Self::sdr()
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ToneMap {
    None,
    Bt2390 {
        source_peak: f32,
        target_peak: f32,
        dynamic: bool,
    },
    HlgOotf {
        display_peak: f32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GamutMap {
    None,
    Bt2020ToBt709,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanStatus {
    Render,
    RenderAfterProfile5Reshaping,
    NativeDolbyVision,
    RefusedProfile5,
    RefusedUnknownDolbyVisionBase,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderPlan {
    pub status: PlanStatus,
    pub source_transfer: Transfer,
    pub tone_map: ToneMap,
    pub gamut: GamutMap,
    pub output: OutputEncoding,
    pub sdr_white_nits: f32,
}

pub(crate) fn plan(colour: &ColourInfo, caps: &DisplayCaps) -> RenderPlan {
    let mut c = colour.resolved();
    let mut status = PlanStatus::Render;
    if let Some(dv) = &colour.dolby_vision {
        if caps.dolby_vision_native {
            status = PlanStatus::NativeDolbyVision;
        }
        match dv.base() {
            DolbyVisionBase::Hdr10 => {
                c.transfer = Transfer::Pq;
                c.primaries = Primaries::Bt2020;
            }
            DolbyVisionBase::Hlg => {
                c.transfer = Transfer::Hlg;
                c.primaries = Primaries::Bt2020;
            }
            DolbyVisionBase::Sdr => {
                if c.transfer == Transfer::Pq || c.transfer == Transfer::Hlg {
                    c.transfer = Transfer::Bt709;
                }
            }
            DolbyVisionBase::NoCompatibleBase => {
                if status == PlanStatus::Render {
                    status = if caps.allow_profile5_reshaping {
                        PlanStatus::RenderAfterProfile5Reshaping
                    } else {
                        PlanStatus::RefusedProfile5
                    };
                }
                c.transfer = Transfer::Pq;
                c.primaries = Primaries::Bt2020;
            }
            DolbyVisionBase::Unknown => {
                if status == PlanStatus::Render {
                    status = PlanStatus::RefusedUnknownDolbyVisionBase;
                }
            }
        }
    }

    let output = caps.target;
    let wide = c.primaries == Primaries::Bt2020 || c.primaries == Primaries::DisplayP3;
    let gamut_for_output = if output == OutputEncoding::Pq || output == OutputEncoding::Hlg {
        GamutMap::None
    } else if wide {
        GamutMap::Bt2020ToBt709
    } else {
        GamutMap::None
    };

    let (tone_map, gamut) = match c.transfer {
        Transfer::Pq => {
            let source_peak = c.source_peak_nits();
            let target_peak = if output == OutputEncoding::Srgb {
                caps.peak_nits.max(1.0)
            } else {
                caps.peak_nits
            };
            if target_peak >= source_peak && output != OutputEncoding::Srgb {
                (ToneMap::None, gamut_for_output)
            } else {
                (
                    ToneMap::Bt2390 {
                        source_peak,
                        target_peak,
                        dynamic: c.dynamic.is_some(),
                    },
                    gamut_for_output,
                )
            }
        }
        Transfer::Hlg => {
            if output == OutputEncoding::Hlg {
                (ToneMap::None, gamut_for_output)
            } else {
                (
                    ToneMap::HlgOotf {
                        display_peak: caps.peak_nits.max(1.0),
                    },
                    gamut_for_output,
                )
            }
        }
        _ => (ToneMap::None, GamutMap::None),
    };

    RenderPlan {
        status,
        source_transfer: c.transfer,
        tone_map,
        gamut,
        output,
        sdr_white_nits: caps.sdr_white_nits,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hdr10() -> ColourInfo {
        ColourInfo {
            primaries: Primaries::Bt2020,
            transfer: Transfer::Pq,
            matrix: Matrix::Bt2020NonConstant,
            range: Range::Limited,
            bit_depth: 10,
            mastering: Some(MasteringDisplay {
                max_nits: 1000.0,
                min_nits: 0.005,
                ..Default::default()
            }),
            width: 3840,
            ..Default::default()
        }
    }

    fn hlg() -> ColourInfo {
        ColourInfo {
            transfer: Transfer::Hlg,
            ..hdr10()
        }
    }

    fn sdr() -> ColourInfo {
        ColourInfo {
            primaries: Primaries::Bt709,
            transfer: Transfer::Bt709,
            matrix: Matrix::Bt709,
            range: Range::Limited,
            bit_depth: 8,
            width: 1920,
            ..Default::default()
        }
    }

    fn dv(profile: DolbyVisionProfile, compat: u8, base: ColourInfo) -> ColourInfo {
        ColourInfo {
            dolby_vision: Some(DolbyVisionInfo {
                profile,
                level: 6,
                rpu_present: true,
                el_present: profile == DolbyVisionProfile::P7,
                bl_present: true,
                bl_compatibility_id: compat,
                inferred: false,
            }),
            ..base
        }
    }

    #[test]
    fn sdr_source_never_tone_maps() {
        for caps in [
            DisplayCaps::sdr(),
            DisplayCaps::hdr10(1000.0),
            DisplayCaps::hlg(1000.0),
            DisplayCaps::scrgb(1000.0),
        ] {
            let p = plan(&sdr(), &caps);
            assert_eq!(p.tone_map, ToneMap::None);
            assert_eq!(p.gamut, GamutMap::None);
            assert_eq!(p.status, PlanStatus::Render);
            assert_eq!(p.output, caps.target);
        }
    }

    #[test]
    fn pq_decision_table() {
        let p = plan(&hdr10(), &DisplayCaps::sdr());
        assert_eq!(
            p.tone_map,
            ToneMap::Bt2390 {
                source_peak: 1000.0,
                target_peak: 100.0,
                dynamic: false
            }
        );
        assert_eq!(p.gamut, GamutMap::Bt2020ToBt709);
        assert_eq!(p.output, OutputEncoding::Srgb);

        let p = plan(&hdr10(), &DisplayCaps::hdr10(1000.0));
        assert_eq!(p.tone_map, ToneMap::None);
        assert_eq!(p.gamut, GamutMap::None);

        let p = plan(&hdr10(), &DisplayCaps::hdr10(600.0));
        assert!(matches!(
            p.tone_map,
            ToneMap::Bt2390 {
                source_peak: 1000.0,
                target_peak: 600.0,
                ..
            }
        ));

        let p = plan(&hdr10(), &DisplayCaps::scrgb(1000.0));
        assert_eq!(p.tone_map, ToneMap::None);
        assert_eq!(p.gamut, GamutMap::Bt2020ToBt709);

        let p = plan(&hdr10(), &DisplayCaps::scrgb(400.0));
        assert!(matches!(p.tone_map, ToneMap::Bt2390 { .. }));
    }

    #[test]
    fn hlg_decision_table() {
        let p = plan(&hlg(), &DisplayCaps::sdr());
        assert_eq!(
            p.tone_map,
            ToneMap::HlgOotf {
                display_peak: 100.0
            }
        );
        assert_eq!(p.gamut, GamutMap::Bt2020ToBt709);
        let p = plan(&hlg(), &DisplayCaps::hlg(1000.0));
        assert_eq!(p.tone_map, ToneMap::None);
        let p = plan(&hlg(), &DisplayCaps::hdr10(1000.0));
        assert_eq!(
            p.tone_map,
            ToneMap::HlgOotf {
                display_peak: 1000.0
            }
        );
        assert_eq!(p.output, OutputEncoding::Pq);
    }

    #[test]
    fn dynamic_metadata_marks_the_tone_map() {
        let mut c = hdr10();
        c.dynamic = Some(Hdr10Plus::default());
        let p = plan(&c, &DisplayCaps::sdr());
        assert!(matches!(p.tone_map, ToneMap::Bt2390 { dynamic: true, .. }));
    }

    #[test]
    fn dolby_vision_base_layer_follows_the_base_row() {
        let p81 = plan(&dv(DolbyVisionProfile::P8, 1, hdr10()), &DisplayCaps::sdr());
        assert_eq!(p81, plan(&hdr10(), &DisplayCaps::sdr()));
        let p7 = plan(&dv(DolbyVisionProfile::P7, 6, hdr10()), &DisplayCaps::sdr());
        assert_eq!(p7, plan(&hdr10(), &DisplayCaps::sdr()));
        let p84 = plan(&dv(DolbyVisionProfile::P8, 4, hlg()), &DisplayCaps::sdr());
        assert_eq!(p84, plan(&hlg(), &DisplayCaps::sdr()));
        let p82 = plan(
            &dv(DolbyVisionProfile::P8, 2, sdr()),
            &DisplayCaps::hdr10(1000.0),
        );
        assert_eq!(p82.tone_map, ToneMap::None);
        assert_eq!(p82.status, PlanStatus::Render);
    }

    #[test]
    fn profile_five_is_refused_unless_reshaping_is_allowed() {
        let c = dv(DolbyVisionProfile::P5, 0, hdr10());
        assert_eq!(
            plan(&c, &DisplayCaps::sdr()).status,
            PlanStatus::RefusedProfile5
        );
        let caps = DisplayCaps {
            allow_profile5_reshaping: true,
            ..DisplayCaps::sdr()
        };
        assert_eq!(
            plan(&c, &caps).status,
            PlanStatus::RenderAfterProfile5Reshaping
        );
    }

    #[test]
    fn native_dolby_vision_display_is_left_alone() {
        let caps = DisplayCaps {
            dolby_vision_native: true,
            ..DisplayCaps::hdr10(1000.0)
        };
        let c = dv(DolbyVisionProfile::P5, 0, hdr10());
        assert_eq!(plan(&c, &caps).status, PlanStatus::NativeDolbyVision);
    }

    #[test]
    fn unknown_compatibility_id_is_refused() {
        let c = dv(DolbyVisionProfile::P8, 9, hdr10());
        assert_eq!(
            plan(&c, &DisplayCaps::sdr()).status,
            PlanStatus::RefusedUnknownDolbyVisionBase
        );
    }

    #[test]
    fn base_table_matches_the_profile_table() {
        let b = |p, id| {
            DolbyVisionInfo {
                profile: DolbyVisionProfile::from_number(p),
                level: 1,
                rpu_present: true,
                el_present: false,
                bl_present: true,
                bl_compatibility_id: id,
                inferred: false,
            }
            .base()
        };
        assert_eq!(b(5, 0), DolbyVisionBase::NoCompatibleBase);
        assert_eq!(b(7, 6), DolbyVisionBase::Hdr10);
        assert_eq!(b(8, 1), DolbyVisionBase::Hdr10);
        assert_eq!(b(8, 2), DolbyVisionBase::Sdr);
        assert_eq!(b(8, 4), DolbyVisionBase::Hlg);
        assert_eq!(b(9, 2), DolbyVisionBase::Sdr);
        assert_eq!(b(10, 0), DolbyVisionBase::NoCompatibleBase);
        assert_eq!(b(10, 1), DolbyVisionBase::Hdr10);
        assert_eq!(b(10, 4), DolbyVisionBase::Hlg);
        assert_eq!(b(42, 1), DolbyVisionBase::Unknown);
    }

    #[test]
    fn labels_name_the_profile_and_compatibility() {
        let info = |p, id| DolbyVisionInfo {
            profile: DolbyVisionProfile::from_number(p),
            level: 1,
            rpu_present: true,
            el_present: false,
            bl_present: true,
            bl_compatibility_id: id,
            inferred: false,
        };
        assert_eq!(info(8, 1).label(), "Dolby Vision profile 8.1");
        assert_eq!(info(5, 0).label(), "Dolby Vision profile 5");
        assert_eq!(info(8, 4).label(), "Dolby Vision profile 8.4");
    }

    #[test]
    fn untagged_rules() {
        let untagged_sdr = ColourInfo {
            bit_depth: 8,
            width: 1280,
            ..Default::default()
        };
        let r = untagged_sdr.resolved();
        assert_eq!(
            (r.primaries, r.transfer, r.matrix, r.range),
            (
                Primaries::Bt709,
                Transfer::Srgb,
                Matrix::Bt709,
                Range::Limited
            )
        );
        let untagged_hdr = ColourInfo {
            bit_depth: 10,
            width: 3840,
            content_light: Some(ContentLight {
                max_cll: 800,
                max_fall: 200,
            }),
            ..Default::default()
        };
        let r = untagged_hdr.resolved();
        assert_eq!((r.primaries, r.transfer), (Primaries::Bt2020, Transfer::Pq));
        let ten_bit_no_metadata = ColourInfo {
            bit_depth: 10,
            width: 3840,
            ..Default::default()
        };
        assert_eq!(ten_bit_no_metadata.resolved().transfer, Transfer::Srgb);
        let bt601 = ColourInfo {
            matrix: Matrix::Bt601,
            ..Default::default()
        };
        assert_eq!(bt601.resolved().primaries, Primaries::Bt601);
    }

    #[test]
    fn h273_code_points() {
        assert_eq!(Transfer::from_h273(16), Transfer::Pq);
        assert_eq!(Transfer::from_h273(18), Transfer::Hlg);
        assert_eq!(Transfer::from_h273(13), Transfer::Srgb);
        assert_eq!(Transfer::from_h273(2), Transfer::Unspecified);
        assert_eq!(Primaries::from_h273(9), Primaries::Bt2020);
        assert_eq!(Matrix::from_h273(9), Matrix::Bt2020NonConstant);
        assert_eq!(Matrix::from_h273(15), Matrix::Ipt);
    }

    #[test]
    fn source_peak_prefers_mastering_then_content_light() {
        let mut c = hdr10();
        assert_eq!(c.source_peak_nits(), 1000.0);
        c.mastering = None;
        c.content_light = Some(ContentLight {
            max_cll: 4000,
            max_fall: 400,
        });
        assert_eq!(c.source_peak_nits(), 4000.0);
        c.content_light = None;
        assert_eq!(c.source_peak_nits(), 1000.0);
    }
}
