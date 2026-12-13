use std::time::Duration;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DecodeDevice {
    pub key: String,
    pub label: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodeCandidate {
    pub backend: String,
    pub factory: String,
    pub device: Option<DecodeDevice>,
    pub hardware: bool,
    pub rank: i32,
}

impl DecodeCandidate {
    pub fn software(backend: &str, rank: i32) -> DecodeCandidate {
        DecodeCandidate {
            backend: backend.into(),
            factory: backend.into(),
            device: None,
            hardware: false,
            rank,
        }
    }

    pub fn hardware(backend: &str, device: Option<DecodeDevice>, rank: i32) -> DecodeCandidate {
        DecodeCandidate {
            backend: backend.into(),
            factory: backend.into(),
            device,
            hardware: true,
            rank,
        }
    }

    pub fn with_factory(mut self, factory: &str) -> DecodeCandidate {
        self.factory = factory.into();
        self
    }

    pub fn identity(&self) -> (String, Option<String>) {
        (
            self.factory.clone(),
            self.device.as_ref().map(|d| d.key.clone()),
        )
    }

    pub fn name(&self) -> String {
        match &self.device {
            Some(d) => format!("{} on {}", self.backend, d.label),
            None => self.backend.clone(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceReport {
    pub key: String,
    pub free_bytes: Option<u64>,
    pub total_bytes: Option<u64>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct DecodeOptions {
    pub candidates: Vec<DecodeCandidate>,
    pub devices: Vec<DeviceReport>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StreamNeed {
    pub codec: String,
    pub profile: Option<String>,
    pub bit_depth: u8,
    pub width: u32,
    pub height: u32,
    pub level: Option<f32>,
}

pub fn normal_codec(codec: &str) -> String {
    match codec.to_lowercase().as_str() {
        "h265" | "hevc" => "hevc".into(),
        "h264" | "avc" | "avc1" => "h264".into(),
        "mpeg2video" | "mpeg2" => "mpeg2".into(),
        other => other.into(),
    }
}

impl StreamNeed {
    pub fn size_class(&self) -> u64 {
        (self.width as u64 * self.height as u64).next_power_of_two()
    }
}

const HEVC_MAX_LUMA_PS: [(u32, u64); 13] = [
    (10, 36_864),
    (20, 122_880),
    (21, 245_760),
    (30, 552_960),
    (31, 983_040),
    (40, 2_228_224),
    (41, 2_228_224),
    (50, 8_912_896),
    (51, 8_912_896),
    (52, 8_912_896),
    (60, 35_651_584),
    (61, 35_651_584),
    (62, 35_651_584),
];

const H264_MAX_DPB_MBS: [(u32, u64); 16] = [
    (10, 396),
    (11, 900),
    (12, 2_376),
    (13, 2_376),
    (20, 2_376),
    (21, 4_752),
    (22, 8_100),
    (30, 8_100),
    (31, 18_000),
    (32, 20_480),
    (40, 32_768),
    (41, 32_768),
    (42, 34_816),
    (50, 110_400),
    (51, 184_320),
    (52, 184_320),
];

fn tenths(level: f32) -> u32 {
    (level * 10.0).round().max(0.0) as u32
}

fn table_value(table: &[(u32, u64)], level: Option<f32>, fits: impl Fn(u64) -> bool) -> u64 {
    let named = level.map(tenths).and_then(|l| {
        table
            .iter()
            .find(|(name, _)| *name == l)
            .map(|(_, value)| *value)
    });
    named
        .or_else(|| {
            table
                .iter()
                .map(|(_, value)| *value)
                .find(|value| fits(*value))
        })
        .unwrap_or_else(|| table.last().map(|(_, v)| *v).unwrap_or(0))
}

pub fn dpb_frames(need: &StreamNeed) -> u64 {
    let luma = need.width as u64 * need.height as u64;
    match need.codec.as_str() {
        "hevc" => {
            let max = table_value(&HEVC_MAX_LUMA_PS, need.level, |v| v >= luma);
            if luma <= max / 4 {
                16
            } else if luma <= max / 2 {
                12
            } else if luma <= max * 3 / 4 {
                8
            } else {
                6
            }
        }
        "h264" => {
            let mbs = need.width.div_ceil(16) as u64 * need.height.div_ceil(16) as u64;
            let max = table_value(&H264_MAX_DPB_MBS, need.level, |v| v >= mbs);
            (max / mbs.max(1)).clamp(1, 16)
        }
        "av1" | "vp9" => 8,
        _ => 4,
    }
}

pub fn surface_bytes(need: &StreamNeed) -> u64 {
    let sample = if need.bit_depth > 8 { 2 } else { 1 };
    need.width as u64 * need.height as u64 * 3 / 2 * sample
}

pub fn estimate_decode_bytes(need: &StreamNeed) -> u64 {
    surface_bytes(need) * (dpb_frames(need) + 1)
}

pub fn gigabytes(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailureKind {
    OutOfMemory,
    NotNegotiated,
    InitFailed,
    NoFirstFrame,
}

pub fn classify(raw: &str) -> FailureKind {
    let lower = raw.to_lowercase();
    if lower.contains("out of memory")
        || lower.contains("out_of_memory")
        || lower.contains("cannot allocate")
        || lower.contains("allocation failed")
    {
        FailureKind::OutOfMemory
    } else if lower.contains("negotiat") {
        FailureKind::NotNegotiated
    } else {
        FailureKind::InitFailed
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum AttemptResult {
    Starting,
    Playing,
    Failed { kind: FailureKind, reason: String },
    Skipped { reason: String },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Attempt {
    pub candidate: DecodeCandidate,
    pub result: AttemptResult,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AttemptRow {
    pub label: String,
    pub value: String,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AttemptsView {
    pub winner: Option<String>,
    pub rows: Vec<AttemptRow>,
    pub verdict: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
struct Failure {
    backend: String,
    device: Option<String>,
    codec: String,
    profile: Option<String>,
    size_class: u64,
    kind: FailureKind,
    reason: String,
    free_at_failure: Option<u64>,
}

#[derive(Debug, Default)]
pub struct FailureMemory {
    entries: Vec<Failure>,
}

impl FailureMemory {
    pub const fn new() -> FailureMemory {
        FailureMemory {
            entries: Vec::new(),
        }
    }

    fn matches(f: &Failure, c: &DecodeCandidate, need: &StreamNeed) -> bool {
        f.backend == c.factory
            && f.device == c.device.as_ref().map(|d| d.key.clone())
            && f.codec == need.codec
            && f.profile == need.profile
            && f.size_class == need.size_class()
    }

    pub fn record(
        &mut self,
        c: &DecodeCandidate,
        need: &StreamNeed,
        kind: FailureKind,
        reason: &str,
        free: Option<u64>,
    ) {
        self.entries.retain(|f| !Self::matches(f, c, need));
        self.entries.push(Failure {
            backend: c.factory.clone(),
            device: c.device.as_ref().map(|d| d.key.clone()),
            codec: need.codec.clone(),
            profile: need.profile.clone(),
            size_class: need.size_class(),
            kind,
            reason: reason.to_string(),
            free_at_failure: free,
        });
    }

    pub fn known(&self, c: &DecodeCandidate, need: &StreamNeed) -> Option<String> {
        self.entries
            .iter()
            .find(|f| Self::matches(f, c, need))
            .map(|f| f.reason.clone())
    }

    pub fn forget_recovered(&mut self, devices: &[DeviceReport], estimate: u64) {
        self.entries.retain(|f| {
            if f.kind != FailureKind::OutOfMemory {
                return true;
            }
            let Some(key) = &f.device else {
                return true;
            };
            let now = devices.iter().find(|d| &d.key == key).and_then(|d| d.free_bytes);
            match (now, f.free_at_failure) {
                (Some(now), Some(then)) => !(now > then && now >= estimate),
                _ => true,
            }
        });
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

pub fn order(
    candidates: &[DecodeCandidate],
    devices: &[DeviceReport],
    estimate: u64,
) -> Vec<DecodeCandidate> {
    let free_of = |c: &DecodeCandidate| -> Option<u64> {
        let key = &c.device.as_ref()?.key;
        devices.iter().find(|d| &d.key == key)?.free_bytes
    };
    let mut seen = Vec::new();
    let mut unique: Vec<DecodeCandidate> = Vec::new();
    for c in candidates {
        let id = c.identity();
        if !seen.contains(&id) {
            seen.push(id);
            unique.push(c.clone());
        }
    }
    unique.sort_by(|a, b| {
        let key = |c: &DecodeCandidate| {
            let free = free_of(c);
            let short = free.is_some_and(|f| f < estimate);
            (
                !c.hardware,
                short,
                std::cmp::Reverse(free.unwrap_or(0)),
                std::cmp::Reverse(c.rank),
            )
        };
        key(a).cmp(&key(b))
    });
    unique
}

#[derive(Debug)]
pub struct Attempts {
    pub need: StreamNeed,
    pub estimate: u64,
    devices: Vec<DeviceReport>,
    pending: Vec<DecodeCandidate>,
    pub log: Vec<Attempt>,
    current: Option<DecodeCandidate>,
    winner: Option<DecodeCandidate>,
}

impl Attempts {
    pub fn plan(
        need: StreamNeed,
        options: DecodeOptions,
        memory: &mut FailureMemory,
    ) -> Attempts {
        let estimate = estimate_decode_bytes(&need);
        memory.forget_recovered(&options.devices, estimate);
        let ordered = order(&options.candidates, &options.devices, estimate);
        let mut log = Vec::new();
        let mut pending = Vec::new();
        for c in ordered {
            match memory.known(&c, &need).filter(|_| c.hardware) {
                Some(reason) => log.push(Attempt {
                    candidate: c,
                    result: AttemptResult::Skipped { reason },
                }),
                None => pending.push(c),
            }
        }
        pending.reverse();
        Attempts {
            need,
            estimate,
            devices: options.devices,
            pending,
            log,
            current: None,
            winner: None,
        }
    }

    pub fn advance(&mut self) -> Option<DecodeCandidate> {
        let c = self.pending.pop()?;
        self.current = Some(c.clone());
        Some(c)
    }

    pub fn current(&self) -> Option<&DecodeCandidate> {
        self.current.as_ref()
    }

    pub fn winner(&self) -> Option<&DecodeCandidate> {
        self.winner.as_ref()
    }

    pub fn has_more(&self) -> bool {
        !self.pending.is_empty()
    }

    pub fn current_is_last(&self) -> bool {
        self.pending.is_empty()
    }

    fn free_for(&self, c: &DecodeCandidate) -> Option<u64> {
        let key = &c.device.as_ref()?.key;
        self.devices.iter().find(|d| &d.key == key)?.free_bytes
    }

    fn reason_for(&self, c: &DecodeCandidate, kind: FailureKind, raw: &str) -> String {
        match kind {
            FailureKind::OutOfMemory => match self.free_for(c) {
                Some(free) => format!(
                    "out of memory, {} free, needs about {}",
                    gigabytes(free),
                    gigabytes(self.estimate)
                ),
                None => format!("out of memory, needs about {}", gigabytes(self.estimate)),
            },
            FailureKind::NotNegotiated => "could not accept this stream".to_string(),
            FailureKind::NoFirstFrame => raw.to_string(),
            FailureKind::InitFailed => {
                let plain = raw.rsplit("Decoder initialization failed: ").next().unwrap_or(raw);
                let short: String = plain.trim().trim_end_matches('.').chars().take(120).collect();
                format!("could not start: {short}")
            }
        }
    }

    pub fn fail(&mut self, kind: FailureKind, raw: &str, memory: &mut FailureMemory) {
        let Some(c) = self.current.take() else {
            return;
        };
        let reason = self.reason_for(&c, kind, raw);
        if c.hardware {
            memory.record(&c, &self.need, kind, &reason, self.free_for(&c));
        }
        self.log.push(Attempt {
            candidate: c,
            result: AttemptResult::Failed { kind, reason },
        });
    }

    pub fn stalled(&mut self, waited: Duration, memory: &mut FailureMemory) {
        let text = format!("no picture after {:.0} s", waited.as_secs_f64());
        self.fail(FailureKind::NoFirstFrame, &text, memory);
    }

    pub fn playing(&mut self) {
        if self.winner.is_some() {
            return;
        }
        let Some(c) = self.current.clone() else {
            return;
        };
        self.winner = Some(c.clone());
        self.log.push(Attempt {
            candidate: c,
            result: AttemptResult::Playing,
        });
    }

    pub fn view(&self) -> AttemptsView {
        AttemptsView {
            winner: self.winner.as_ref().map(|w| {
                if w.hardware {
                    w.name()
                } else {
                    format!("{}, software", w.name())
                }
            }),
            rows: self.rows(),
            verdict: self.verdict(),
        }
    }

    pub fn tried_hardware(&self) -> bool {
        self.log.iter().any(|a| a.candidate.hardware)
    }

    pub fn hardware_reasons(&self) -> Vec<String> {
        self.log
            .iter()
            .filter(|a| a.candidate.hardware)
            .filter_map(|a| match &a.result {
                AttemptResult::Failed { reason, .. } => {
                    Some(format!("{}: {}", a.candidate.name(), reason))
                }
                AttemptResult::Skipped { reason } => Some(format!(
                    "{}: skipped, failed earlier ({})",
                    a.candidate.name(),
                    reason
                )),
                _ => None,
            })
            .collect()
    }

    pub fn software_won_after_hardware(&self) -> bool {
        let software_now = match (&self.winner, &self.current) {
            (Some(w), _) => !w.hardware,
            (None, Some(c)) => !c.hardware,
            (None, None) => false,
        };
        software_now && self.tried_hardware()
    }

    pub fn summary(&self) -> String {
        let mut parts: Vec<String> = self.rows().into_iter().map(|r| r.value_line()).collect();
        if let Some(r) = self.verdict() {
            parts.push(r);
        }
        parts.join("; ")
    }

    pub fn verdict(&self) -> Option<String> {
        if !self.software_won_after_hardware() {
            return None;
        }
        Some(format!(
            "no hardware decoder could start: {}",
            self.hardware_reasons().join("; ")
        ))
    }

    pub fn rows(&self) -> Vec<AttemptRow> {
        let mut rows: Vec<AttemptRow> = self
            .log
            .iter()
            .map(|a| {
                let result = match &a.result {
                    AttemptResult::Starting => "starting".to_string(),
                    AttemptResult::Playing => "playing".to_string(),
                    AttemptResult::Failed { reason, .. } => reason.clone(),
                    AttemptResult::Skipped { reason } => {
                        format!("skipped, failed earlier: {reason}")
                    }
                };
                row_of(&a.candidate, &result)
            })
            .collect();
        if let (Some(c), None) = (&self.current, &self.winner) {
            rows.push(row_of(c, "starting"));
        }
        rows
    }
}

fn row_of(c: &DecodeCandidate, result: &str) -> AttemptRow {
    AttemptRow {
        label: match (&c.device, c.hardware) {
            (Some(d), _) => format!("Tried {}", d.label),
            (None, true) => "Tried hardware".to_string(),
            (None, false) => "Tried software".to_string(),
        },
        value: format!("{}: {}", c.backend, result),
    }
}

impl AttemptRow {
    pub fn value_line(&self) -> String {
        format!("{} {}", self.label, self.value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn need(codec: &str, bits: u8, w: u32, h: u32, level: Option<f32>) -> StreamNeed {
        StreamNeed {
            codec: codec.into(),
            profile: Some("Main 10".into()),
            bit_depth: bits,
            width: w,
            height: h,
            level,
        }
    }

    fn hdr10_uhd() -> StreamNeed {
        need("hevc", 10, 3840, 1604, Some(5.1))
    }

    fn gpu(n: u32) -> DecodeDevice {
        DecodeDevice {
            key: format!("cuda:{n}"),
            label: format!("GPU {n}"),
        }
    }

    fn nv(n: u32) -> DecodeCandidate {
        DecodeCandidate::hardware(
            "nvh265dec",
            Some(gpu(n)),
            257,
        )
        .with_factory(if n == 0 { "nvh265dec" } else { "nvh265device1dec" })
    }

    fn sw() -> DecodeCandidate {
        DecodeCandidate::software("avdec_h265", 256)
    }

    fn report(n: u32, free_gb: f64) -> DeviceReport {
        DeviceReport {
            key: format!("cuda:{n}"),
            free_bytes: Some((free_gb * 1024.0 * 1024.0 * 1024.0) as u64),
            total_bytes: None,
        }
    }

    fn names(v: &[DecodeCandidate]) -> Vec<String> {
        v.iter().map(|c| c.name()).collect()
    }

    #[test]
    fn the_estimate_follows_surface_bytes_times_the_level_dpb() {
        let n = hdr10_uhd();
        assert_eq!(dpb_frames(&n), 8);
        assert_eq!(surface_bytes(&n), 3840 * 1604 * 3 / 2 * 2);
        assert_eq!(estimate_decode_bytes(&n), surface_bytes(&n) * 9);
        let level_free = need("hevc", 10, 3840, 1604, None);
        assert_eq!(dpb_frames(&level_free), 8);
        assert_eq!(dpb_frames(&need("hevc", 8, 1920, 1080, Some(4.0))), 6);
        assert_eq!(dpb_frames(&need("h264", 8, 1920, 1080, Some(4.1))), 4);
        assert_eq!(dpb_frames(&need("av1", 8, 1920, 1080, None)), 8);
    }

    #[test]
    fn a_device_with_enough_free_memory_comes_before_the_one_without_whatever_its_index() {
        let devices = [report(0, 1.8), report(1, 90.0)];
        let est = estimate_decode_bytes(&hdr10_uhd());
        let ordered = order(&[nv(0), nv(1), sw()], &devices, est);
        assert_eq!(names(&ordered)[0], "nvh265dec on GPU 1");
        assert_eq!(names(&ordered)[2], "avdec_h265");
    }

    #[test]
    fn a_device_with_too_little_free_memory_is_ordered_after_one_with_enough() {
        let devices = [report(0, 0.05), report(1, 90.0)];
        let est = estimate_decode_bytes(&hdr10_uhd());
        let ordered = order(&[nv(0), nv(1)], &devices, est);
        assert_eq!(ordered[0], nv(1));
        assert_eq!(ordered[1], nv(0));
        let devices = [report(0, 90.0), report(1, 0.05)];
        let ordered = order(&[nv(1), nv(0)], &devices, est);
        assert_eq!(ordered[0], nv(0));
    }

    #[test]
    fn the_display_device_is_not_special_when_it_has_the_room() {
        let devices = [report(0, 95.0), report(1, 60.0)];
        let est = estimate_decode_bytes(&hdr10_uhd());
        assert_eq!(order(&[nv(1), nv(0)], &devices, est)[0], nv(0));
    }

    #[test]
    fn decoder_rank_decides_between_equal_devices() {
        let devices = [report(1, 50.0)];
        let low = DecodeCandidate::hardware("other", Some(gpu(1)), 100);
        let high = DecodeCandidate::hardware("better", Some(gpu(1)), 300);
        let ordered = order(&[low.clone(), high.clone()], &devices, 1);
        assert_eq!(ordered, vec![high, low]);
    }

    #[test]
    fn the_list_never_repeats_a_candidate() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..300 {
            let mut input = Vec::new();
            for _ in 0..(next() % 12) {
                let dev = (next() % 3) as u32;
                input.push(match next() % 3 {
                    0 => sw(),
                    1 => nv(dev),
                    _ => DecodeCandidate::hardware("va", Some(gpu(dev)), (next() % 400) as i32)
                        .with_factory(&format!("va{}", next() % 2)),
                });
            }
            let devices: Vec<_> = (0..3).map(|n| report(n, (next() % 100) as f64)).collect();
            let out = order(&input, &devices, next() % (50 << 30));
            let mut ids: Vec<_> = out.iter().map(|c| c.identity()).collect();
            let before = ids.len();
            ids.sort();
            ids.dedup();
            assert_eq!(before, ids.len());
            let first_software = out.iter().position(|c| !c.hardware);
            if let Some(p) = first_software {
                assert!(out[p..].iter().all(|c| !c.hardware));
            }
        }
    }

    fn plan_with(devices: Vec<DeviceReport>, memory: &mut FailureMemory) -> Attempts {
        Attempts::plan(
            hdr10_uhd(),
            DecodeOptions {
                candidates: vec![nv(0), nv(1), sw()],
                devices,
            },
            memory,
        )
    }

    #[test]
    fn each_failure_kind_moves_on_to_the_next_candidate_and_keeps_its_reason() {
        let mut m = FailureMemory::new();
        let mut a = plan_with(vec![report(0, 1.8), report(1, 90.0)], &mut m);
        assert_eq!(a.advance().unwrap(), nv(1));
        a.fail(FailureKind::NotNegotiated, "not-negotiated", &mut m);
        assert_eq!(a.advance().unwrap(), nv(0));
        a.fail(classify("CUDA_ERROR_OUT_OF_MEMORY"), "x", &mut m);
        assert_eq!(a.advance().unwrap(), sw());
        a.playing();
        let rows = a.rows();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].label, "Tried GPU 1");
        assert!(rows[0].value.contains("could not accept"));
        assert_eq!(rows[1].label, "Tried GPU 0");
        assert!(rows[1].value.contains("nvh265dec: out of memory, 1.8 GB free, needs about 0.2 GB"), "{}", rows[1].value);
        assert_eq!(rows[2].value, "avdec_h265: playing");
        let verdict = a.verdict().unwrap();
        assert!(verdict.starts_with("no hardware decoder could start: "), "{verdict}");
        assert!(verdict.contains("GPU 0") && verdict.contains("GPU 1"));
        assert!(!a.has_more());
    }

    #[test]
    fn init_failure_and_a_stall_are_both_recorded() {
        let mut m = FailureMemory::new();
        let mut a = plan_with(vec![report(0, 90.0), report(1, 90.0)], &mut m);
        a.advance();
        a.fail(classify("decoder blew up"), "Decoder initialization failed: decoder blew up", &mut m);
        a.advance();
        a.stalled(Duration::from_secs(8), &mut m);
        let rows = a.rows();
        assert!(rows[0].value.contains("could not start: decoder blew up"), "{}", rows[0].value);
        assert!(rows[1].value.contains("no picture after 8 s"));
        assert_eq!(m.len(), 2);
    }

    #[test]
    fn a_known_bad_candidate_is_skipped_on_the_next_plan_and_shown() {
        let mut m = FailureMemory::new();
        let mut a = plan_with(vec![report(0, 90.0), report(1, 90.0)], &mut m);
        let first = a.advance().unwrap();
        a.fail(FailureKind::InitFailed, "boom", &mut m);
        let mut b = plan_with(vec![report(0, 90.0), report(1, 90.0)], &mut m);
        let started: Vec<_> = std::iter::from_fn(|| b.advance()).collect();
        assert!(!started.contains(&first));
        assert!(matches!(b.log[0].result, AttemptResult::Skipped { .. }));
        assert_eq!(b.log[0].candidate, first);
    }

    #[test]
    fn a_memory_failure_is_forgotten_once_the_device_reports_the_room() {
        let mut m = FailureMemory::new();
        let mut a = plan_with(vec![report(0, 0.1), report(1, 0.1)], &mut m);
        a.advance();
        a.fail(FailureKind::OutOfMemory, "oom", &mut m);
        let b = plan_with(vec![report(0, 0.1), report(1, 0.1)], &mut m);
        assert_eq!(b.log.len(), 1);
        let c = plan_with(vec![report(0, 90.0), report(1, 90.0)], &mut m);
        assert!(c.log.is_empty());
        assert!(m.is_empty());
    }

    #[test]
    fn a_software_failure_is_never_remembered() {
        let mut m = FailureMemory::new();
        let mut a = Attempts::plan(
            hdr10_uhd(),
            DecodeOptions {
                candidates: vec![sw()],
                devices: vec![],
            },
            &mut m,
        );
        a.advance();
        a.fail(FailureKind::InitFailed, "nope", &mut m);
        assert!(m.is_empty());
    }

    #[test]
    fn the_summary_names_every_attempt() {
        let mut m = FailureMemory::new();
        let mut a = plan_with(vec![report(0, 1.8), report(1, 90.0)], &mut m);
        a.advance();
        a.fail(FailureKind::InitFailed, "x", &mut m);
        a.advance();
        a.fail(FailureKind::InitFailed, "y", &mut m);
        a.advance();
        a.playing();
        let s = a.summary();
        assert!(s.contains("GPU 1") && s.contains("GPU 0") && s.contains("no hardware decoder could start"), "{s}");
    }
}
