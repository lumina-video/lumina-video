use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use crate::http_range::HttpRangeReader;
use matroska_demuxer::{Frame, MatroskaFile, TrackEntry, TrackType};

const EBML_HEADER: u32 = 0x1A45_DFA3;
const SEGMENT: u32 = 0x1853_8067;
const CUES: u32 = 0x1C53_BB6B;
const CUE_POINT: u32 = 0xBB;
const CUE_TIME: u32 = 0xB3;
const CUE_TRACK_POSITIONS: u32 = 0xB7;
const CUE_CLUSTER_POSITION: u32 = 0xF1;
const CUE_TRACK: u32 = 0xF7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CuePoint {
    track: u64,
    time: u64,
    position: u64,
}

#[derive(Debug)]
pub struct MkvError(pub String);

impl std::fmt::Display for MkvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for MkvError {}

#[derive(Default)]
struct GuardState {
    last_start_seek: AtomicU64,
    first_cluster: AtomicU64,
    redirect_to: AtomicU64,
    armed: AtomicU64,
    source_error: std::sync::Mutex<Option<String>>,
}

impl GuardState {
    fn record(&self, error: &std::io::Error) {
        if let Ok(mut slot) = self.source_error.lock() {
            slot.get_or_insert_with(|| error.to_string());
        }
    }

    fn take(&self) -> Option<String> {
        self.source_error
            .lock()
            .ok()
            .and_then(|mut slot| slot.take())
    }
}

pub enum Source {
    File(File),
    Http(Box<HttpRangeReader>),
}

impl Source {
    fn open(url: &str) -> Result<(Self, u64), MkvError> {
        Self::open_with_deadline(url, None)
    }

    fn open_with_deadline(
        url: &str,
        deadline: Option<std::time::Duration>,
    ) -> Result<(Self, u64), MkvError> {
        if url.starts_with("http://") || url.starts_with("https://") {
            let reader = match deadline {
                Some(deadline) => HttpRangeReader::open_with_deadline(url, deadline),
                None => HttpRangeReader::open(url),
            }
            .map_err(MkvError)?;
            let len = reader.len();
            return Ok((Source::Http(Box::new(reader)), len));
        }
        let path = local_path(url)?;
        let file = File::open(path).map_err(|e| MkvError(format!("open {path}: {e}")))?;
        let len = file
            .metadata()
            .map_err(|e| MkvError(format!("stat {path}: {e}")))?
            .len();
        Ok((Source::File(file), len))
    }
}

impl Read for Source {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Source::File(f) => f.read(buf),
            Source::Http(h) => h.read(buf),
        }
    }
}

impl Seek for Source {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        match self {
            Source::File(f) => f.seek(pos),
            Source::Http(h) => h.seek(pos),
        }
    }
}

struct SeekGuard {
    file: Source,
    len: u64,
    window: Vec<u8>,
    window_start: u64,
    pos: u64,
    state: Arc<GuardState>,
}

const WINDOW: usize = 128 * 1024;

impl Read for SeekGuard {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let result = self.read_inner(buf);
        if let Err(error) = &result {
            self.state.record(error);
        }
        result
    }
}

impl SeekGuard {
    fn read_inner(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if buf.is_empty() || self.pos >= self.len {
            return Ok(0);
        }
        let end = self.window_start + self.window.len() as u64;
        if self.pos < self.window_start || self.pos >= end {
            if buf.len() >= WINDOW {
                self.file.seek(SeekFrom::Start(self.pos))?;
                let n = self.file.read(buf)?;
                self.pos += n as u64;
                return Ok(n);
            }
            self.file.seek(SeekFrom::Start(self.pos))?;
            self.window.resize(WINDOW, 0);
            let n = self.file.read(&mut self.window)?;
            self.window.truncate(n);
            self.window_start = self.pos;
            if n == 0 {
                return Ok(0);
            }
        }
        let offset = (self.pos - self.window_start) as usize;
        let available = &self.window[offset..];
        let n = available.len().min(buf.len());
        buf[..n].copy_from_slice(&available[..n]);
        self.pos += n as u64;
        Ok(n)
    }
}

impl Seek for SeekGuard {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        let mut target = match pos {
            SeekFrom::Start(p) => p,
            SeekFrom::Current(d) => self.pos.saturating_add_signed(d),
            SeekFrom::End(d) => self.len.saturating_add_signed(d),
        };
        if let SeekFrom::Start(_) = pos {
            let _first = self.state.first_cluster.load(Ordering::Relaxed);
            if _first == 0 {
                self.state.last_start_seek.store(target, Ordering::Relaxed);
            } else if self.state.armed.swap(0, Ordering::Relaxed) != 0 {
                target = self.state.redirect_to.load(Ordering::Relaxed);
            }
        }
        self.pos = target;
        Ok(target)
    }
}

pub struct MkvFile {
    file: MatroskaFile<SeekGuard>,
    state: Arc<GuardState>,
    url: String,
    cues: Option<Vec<CuePoint>>,
    scanned_keyframes: Vec<u64>,
    scan_complete: bool,
    scan_budget: Duration,
}

const KEYFRAME_SCAN_BUDGET: Duration = Duration::from_secs(10);

pub fn local_path(url: &str) -> Result<&str, MkvError> {
    Ok(url.strip_prefix("file://").unwrap_or(url))
}

pub fn open(url: &str) -> Result<MkvFile, MkvError> {
    open_with_deadline(url, None)
}

pub fn open_with_deadline(
    url: &str,
    deadline: Option<std::time::Duration>,
) -> Result<MkvFile, MkvError> {
    let (file, len) = Source::open_with_deadline(url, deadline)?;
    let state = Arc::new(GuardState::default());
    let guard = SeekGuard {
        file,
        len,
        window: Vec::new(),
        window_start: 0,
        pos: 0,
        state: Arc::clone(&state),
    };
    let file = MatroskaFile::open(guard).map_err(|e| MkvError(format!("matroska: {e}")))?;
    let first = state.last_start_seek.load(Ordering::Relaxed);
    state.first_cluster.store(first.max(1), Ordering::Relaxed);
    Ok(MkvFile {
        file,
        state,
        url: url.to_string(),
        cues: None,
        scanned_keyframes: Vec::new(),
        scan_complete: false,
        scan_budget: KEYFRAME_SCAN_BUDGET,
    })
}

fn read_id<R: Read>(r: &mut R) -> Option<u32> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).ok()?;
    let len = b[0].leading_zeros() as usize + 1;
    if len > 4 {
        return None;
    }
    let mut id = b[0] as u32;
    for _ in 1..len {
        r.read_exact(&mut b).ok()?;
        id = (id << 8) | b[0] as u32;
    }
    Some(id)
}

fn read_size<R: Read>(r: &mut R) -> Option<u64> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).ok()?;
    let len = b[0].leading_zeros() as usize + 1;
    if len > 8 {
        return None;
    }
    let mut v = (b[0] as u64) & (0xFFu64 >> len);
    let mut all_ones = v == (0xFFu64 >> len);
    for _ in 1..len {
        r.read_exact(&mut b).ok()?;
        all_ones &= b[0] == 0xFF;
        v = (v << 8) | b[0] as u64;
    }
    if all_ones {
        Some(u64::MAX)
    } else {
        Some(v)
    }
}

fn read_uint<R: Read>(r: &mut R, size: u64) -> Option<u64> {
    if size > 8 {
        return None;
    }
    let mut v = 0u64;
    let mut b = [0u8; 1];
    for _ in 0..size {
        r.read_exact(&mut b).ok()?;
        v = (v << 8) | b[0] as u64;
    }
    Some(v)
}

fn parse_cues(url: &str) -> Option<Vec<CuePoint>> {
    let (source, _) = Source::open(url).ok()?;
    let mut f = BufReader::new(source);
    if read_id(&mut f)? != EBML_HEADER {
        return None;
    }
    let size = read_size(&mut f)?;
    f.seek(SeekFrom::Current(size as i64)).ok()?;
    if read_id(&mut f)? != SEGMENT {
        return None;
    }
    read_size(&mut f)?;
    let segment_start = f.stream_position().ok()?;
    loop {
        let id = read_id(&mut f)?;
        let size = read_size(&mut f)?;
        if id == CUES {
            let end = f.stream_position().ok()?.checked_add(size)?;
            return parse_cue_points(&mut f, end, segment_start);
        }
        if size == u64::MAX {
            return None;
        }
        f.seek(SeekFrom::Current(size as i64)).ok()?;
    }
}

fn parse_cue_points<R: Read + Seek>(
    r: &mut R,
    end: u64,
    segment_start: u64,
) -> Option<Vec<CuePoint>> {
    let mut points = Vec::new();
    while r.stream_position().ok()? < end {
        let id = read_id(r)?;
        let size = read_size(r)?;
        let body_end = r.stream_position().ok()? + size;
        if id == CUE_POINT {
            let mut time = None;
            let mut positions: Vec<(u64, u64)> = Vec::new();
            while r.stream_position().ok()? < body_end {
                let cid = read_id(r)?;
                let csize = read_size(r)?;
                let cend = r.stream_position().ok()? + csize;
                match cid {
                    CUE_TIME => time = read_uint(r, csize),
                    CUE_TRACK_POSITIONS => {
                        let mut track = None;
                        let mut position = None;
                        while r.stream_position().ok()? < cend {
                            let tid = read_id(r)?;
                            let tsize = read_size(r)?;
                            match tid {
                                CUE_TRACK => track = read_uint(r, tsize),
                                CUE_CLUSTER_POSITION => position = read_uint(r, tsize),
                                _ => {
                                    r.seek(SeekFrom::Current(tsize as i64)).ok()?;
                                }
                            }
                        }
                        if let (Some(t), Some(p)) = (track, position) {
                            positions.push((t, p));
                        }
                    }
                    _ => {}
                }
                r.seek(SeekFrom::Start(cend)).ok()?;
            }
            if let Some(time) = time {
                for (track, p) in positions {
                    points.push(CuePoint {
                        track,
                        time,
                        position: segment_start + p,
                    });
                }
            }
        }
        r.seek(SeekFrom::Start(body_end)).ok()?;
    }
    points.sort_by_key(|p| p.time);
    Some(points)
}

fn cue_at_or_before(cues: &[CuePoint], track: u64, ticks: u64) -> Option<CuePoint> {
    let mut earliest = None;
    let mut best = None;
    for cue in cues.iter().filter(|c| c.track == track) {
        if earliest.is_none() {
            earliest = Some(*cue);
        }
        if cue.time <= ticks {
            best = Some(*cue);
        }
    }
    best.or(earliest)
}

fn cluster_cue_at_or_before(cues: &[CuePoint], ticks: u64) -> Option<CuePoint> {
    cues.iter()
        .rfind(|c| c.time <= ticks)
        .copied()
        .or_else(|| cues.first().copied())
}

impl MkvFile {
    pub fn set_keyframe_scan_budget(&mut self, budget: Duration) {
        self.scan_budget = budget;
    }

    pub fn reopen(&self) -> Result<MkvFile, MkvError> {
        open(&self.url)
    }

    pub fn tracks(&self) -> &[TrackEntry] {
        self.file.tracks()
    }

    pub fn info(&self) -> &matroska_demuxer::Info {
        self.file.info()
    }

    pub fn chapters(&self) -> Option<&[matroska_demuxer::EditionEntry]> {
        self.file.chapters()
    }

    pub fn next_frame(&mut self, frame: &mut Frame) -> Result<bool, MkvError> {
        let result = self.file.next_frame(frame);
        if let Some(error) = self.state.take() {
            return Err(MkvError(format!("matroska source: {error}")));
        }
        result.map_err(|e| MkvError(format!("matroska read: {e}")))
    }

    pub fn seek(&mut self, track: u64, ticks: u64) -> Result<u64, MkvError> {
        self.seek_with(track, ticks, false)
    }

    pub fn seek_keyframe(&mut self, track: u64, ticks: u64) -> Result<u64, MkvError> {
        self.seek_with(track, ticks, true)
    }

    fn seek_with(&mut self, track: u64, ticks: u64, keyframe: bool) -> Result<u64, MkvError> {
        if self.cues.is_none() {
            self.cues = Some(parse_cues(&self.url).unwrap_or_default());
        }
        let cues = self.cues.as_deref().unwrap_or(&[]);
        let cue = cue_at_or_before(cues, track, ticks).or_else(|| {
            if keyframe {
                None
            } else {
                cluster_cue_at_or_before(cues, ticks)
            }
        });
        let Some(cue) = cue else {
            let target = if keyframe {
                self.keyframe_at_or_before(track, ticks)?
            } else {
                ticks
            };
            return self.demuxer_seek(target).map(|_| target);
        };
        self.state
            .redirect_to
            .store(cue.position, Ordering::Relaxed);
        self.state.armed.store(1, Ordering::Relaxed);
        let target = if keyframe {
            cue.time
        } else {
            ticks.max(cue.time)
        };
        self.demuxer_seek(target).map(|_| target)
    }

    fn demuxer_seek(&mut self, ticks: u64) -> Result<(), MkvError> {
        let result = self.file.seek(ticks);
        self.state.armed.store(0, Ordering::Relaxed);
        if let Some(error) = self.state.take() {
            return Err(MkvError(format!("matroska source: {error}")));
        }
        result.map_err(|e| MkvError(format!("matroska seek: {e}")))
    }

    fn keyframe_at_or_before(&mut self, track: u64, ticks: u64) -> Result<u64, MkvError> {
        let known = self
            .scanned_keyframes
            .iter()
            .rfind(|t| **t <= ticks)
            .copied();
        let covered =
            self.scan_complete || self.scanned_keyframes.last().is_some_and(|t| *t > ticks);
        if covered {
            return Ok(known.unwrap_or(0));
        }
        let deadline = std::time::Instant::now() + self.scan_budget;
        self.demuxer_seek(0)?;
        let mut frame = Frame::default();
        let mut reached_end = true;
        while next_frame_of(self, track, &mut frame)? {
            if frame.is_keyframe == Some(true)
                && self
                    .scanned_keyframes
                    .last()
                    .is_none_or(|t| *t < frame.timestamp)
            {
                self.scanned_keyframes.push(frame.timestamp);
            }
            if frame.timestamp > ticks {
                reached_end = false;
                break;
            }
            if std::time::Instant::now() >= deadline {
                return Err(MkvError(
                    "keyframe scan exceeded its time budget on a file without Cues".into(),
                ));
            }
        }
        self.scan_complete = reached_end;
        let found = self
            .scanned_keyframes
            .iter()
            .rfind(|t| **t <= ticks)
            .copied()
            .unwrap_or(0);
        Ok(found)
    }
}

pub fn playback_track(file: &MkvFile, kind: TrackType) -> Option<TrackEntry> {
    let tracks = file.tracks();
    let default = tracks
        .iter()
        .find(|t| t.track_type() == kind && t.flag_enabled() && t.flag_default());
    let any = tracks
        .iter()
        .find(|t| t.track_type() == kind && t.flag_enabled());
    default.or(any).cloned()
}

pub fn first_track(file: &MkvFile, kind: TrackType, codecs: &[&str]) -> Option<TrackEntry> {
    let track = playback_track(file, kind)?;
    if codecs.contains(&track.codec_id()) {
        return Some(track);
    }
    if kind != TrackType::Audio {
        return None;
    }
    file.tracks()
        .iter()
        .find(|t| t.track_type() == kind && t.flag_enabled() && codecs.contains(&t.codec_id()))
        .cloned()
}

pub fn ticks_to_duration(ticks: u64, timestamp_scale_ns: u64) -> Duration {
    let nanos = (ticks as u128).saturating_mul(timestamp_scale_ns as u128);
    Duration::new(
        (nanos / 1_000_000_000) as u64,
        (nanos % 1_000_000_000) as u32,
    )
}

pub fn duration_to_ticks(position: Duration, timestamp_scale_ns: u64) -> u64 {
    if timestamp_scale_ns == 0 {
        return 0;
    }
    (position.as_nanos() / timestamp_scale_ns as u128) as u64
}

pub fn container_duration(file: &MkvFile) -> Option<Duration> {
    let info = file.info();
    let ticks = info.duration()?;
    if !ticks.is_finite() || ticks <= 0.0 {
        return None;
    }
    let nanos = ticks * info.timestamp_scale().get() as f64;
    Some(Duration::from_nanos(nanos as u64))
}

pub fn next_frame_of(file: &mut MkvFile, track: u64, frame: &mut Frame) -> Result<bool, MkvError> {
    loop {
        if !file.next_frame(frame)? {
            return Ok(false);
        }
        if frame.track == track {
            return Ok(true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cue(track: u64, time: u64) -> CuePoint {
        CuePoint {
            track,
            time,
            position: time * 10,
        }
    }

    #[test]
    fn a_target_before_the_first_cue_uses_the_first_cue() {
        let cues = [cue(1, 3), cue(1, 2000)];
        assert_eq!(cue_at_or_before(&cues, 1, 0).unwrap().time, 3);
        assert_eq!(cluster_cue_at_or_before(&cues, 1).unwrap().time, 3);
        assert!(cue_at_or_before(&cues, 2, 0).is_none());
    }

    #[test]
    fn seek_without_a_keyframe_requirement_may_use_another_tracks_cluster() {
        let cues = [cue(1, 0), cue(1, 2000)];
        assert!(cue_at_or_before(&cues, 2, 1500).is_none());
        let hit = cluster_cue_at_or_before(&cues, 1500).unwrap();
        assert_eq!(hit.time, 0);
    }

    #[test]
    fn video_seek_ignores_audio_cues() {
        let cues = [cue(1, 0), cue(2, 1000), cue(1, 2000)];
        let hit = cue_at_or_before(&cues, 1, 1500).unwrap();
        assert_eq!((hit.track, hit.time), (1, 0));
        let hit = cue_at_or_before(&cues, 2, 1500).unwrap();
        assert_eq!((hit.track, hit.time), (2, 1000));
        assert!(cue_at_or_before(&cues, 3, 1500).is_none());
    }
}
