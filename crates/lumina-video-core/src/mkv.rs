use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use matroska_demuxer::{Frame, MatroskaFile, TrackEntry, TrackType};

const EBML_HEADER: u32 = 0x1A45_DFA3;
const SEGMENT: u32 = 0x1853_8067;
const CUES: u32 = 0x1C53_BB6B;
const CUE_POINT: u32 = 0xBB;
const CUE_TIME: u32 = 0xB3;
const CUE_TRACK_POSITIONS: u32 = 0xB7;
const CUE_CLUSTER_POSITION: u32 = 0xF1;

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
}

struct SeekGuard {
    inner: BufReader<File>,
    state: Arc<GuardState>,
}

impl Read for SeekGuard {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.inner.read(buf)
    }
}

impl Seek for SeekGuard {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        let SeekFrom::Start(mut offset) = pos else {
            return self.inner.seek(pos);
        };
        let first = self.state.first_cluster.load(Ordering::Relaxed);
        if first == 0 {
            self.state.last_start_seek.store(offset, Ordering::Relaxed);
        } else if self.state.armed.load(Ordering::Relaxed) != 0 && offset != first {
            self.state.armed.store(0, Ordering::Relaxed);
            offset = self.state.redirect_to.load(Ordering::Relaxed);
        }
        self.inner.seek(SeekFrom::Start(offset))
    }
}

pub struct MkvFile {
    file: MatroskaFile<SeekGuard>,
    state: Arc<GuardState>,
    path: String,
    cues: Option<Vec<(u64, u64)>>,
}

pub fn local_path(url: &str) -> Result<&str, MkvError> {
    if let Some(path) = url.strip_prefix("file://") {
        return Ok(path);
    }
    if url.starts_with("http://") || url.starts_with("https://") {
        return Err(MkvError(format!(
            "network sources are not supported: {url}"
        )));
    }
    Ok(url)
}

pub fn open(url: &str) -> Result<MkvFile, MkvError> {
    let path = local_path(url)?;
    let file = File::open(path).map_err(|e| MkvError(format!("open {path}: {e}")))?;
    let state = Arc::new(GuardState::default());
    let guard = SeekGuard {
        inner: BufReader::with_capacity(256 * 1024, file),
        state: Arc::clone(&state),
    };
    let file = MatroskaFile::open(guard).map_err(|e| MkvError(format!("matroska: {e}")))?;
    let first = state.last_start_seek.load(Ordering::Relaxed);
    state.first_cluster.store(first.max(1), Ordering::Relaxed);
    Ok(MkvFile {
        file,
        state,
        path: path.to_string(),
        cues: None,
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

fn parse_cues(path: &str) -> Option<Vec<(u64, u64)>> {
    let mut f = BufReader::new(File::open(path).ok()?);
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
) -> Option<Vec<(u64, u64)>> {
    let mut points = Vec::new();
    while r.stream_position().ok()? < end {
        let id = read_id(r)?;
        let size = read_size(r)?;
        let body_end = r.stream_position().ok()? + size;
        if id == CUE_POINT {
            let mut time = None;
            let mut position = None;
            while r.stream_position().ok()? < body_end {
                let cid = read_id(r)?;
                let csize = read_size(r)?;
                let cend = r.stream_position().ok()? + csize;
                match cid {
                    CUE_TIME => time = read_uint(r, csize),
                    CUE_TRACK_POSITIONS => {
                        while r.stream_position().ok()? < cend {
                            let tid = read_id(r)?;
                            let tsize = read_size(r)?;
                            if tid == CUE_CLUSTER_POSITION && position.is_none() {
                                position = read_uint(r, tsize);
                            } else {
                                r.seek(SeekFrom::Current(tsize as i64)).ok()?;
                            }
                        }
                    }
                    _ => {}
                }
                r.seek(SeekFrom::Start(cend)).ok()?;
            }
            if let (Some(t), Some(p)) = (time, position) {
                points.push((t, segment_start + p));
            }
        }
        r.seek(SeekFrom::Start(body_end)).ok()?;
    }
    points.sort_by_key(|p| p.0);
    Some(points)
}

impl MkvFile {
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
        self.file
            .next_frame(frame)
            .map_err(|e| MkvError(format!("matroska read: {e}")))
    }

    pub fn seek(&mut self, ticks: u64) -> Result<(), MkvError> {
        self.seek_with(ticks, false)
    }

    pub fn seek_keyframe(&mut self, ticks: u64) -> Result<(), MkvError> {
        self.seek_with(ticks, true)
    }

    fn seek_with(&mut self, mut ticks: u64, snap_to_cue: bool) -> Result<(), MkvError> {
        if self.cues.is_none() {
            self.cues = Some(parse_cues(&self.path).unwrap_or_default());
        }
        let cues = self.cues.as_deref().unwrap_or(&[]);
        let idx = cues.partition_point(|c| c.0 <= ticks).saturating_sub(1);
        if let Some(&(time, pos)) = cues.get(idx) {
            self.state.redirect_to.store(pos, Ordering::Relaxed);
            self.state.armed.store(1, Ordering::Relaxed);
            if snap_to_cue {
                ticks = time;
            }
        }
        let result = self
            .file
            .seek(ticks)
            .map_err(|e| MkvError(format!("matroska seek: {e}")));
        self.state.armed.store(0, Ordering::Relaxed);
        result
    }
}

pub fn first_track(file: &MkvFile, kind: TrackType, codecs: &[&str]) -> Option<TrackEntry> {
    let tracks = file.tracks();
    let default = tracks.iter().find(|t| {
        t.track_type() == kind
            && t.flag_enabled()
            && codecs.contains(&t.codec_id())
            && t.flag_default()
    });
    let any = tracks
        .iter()
        .find(|t| t.track_type() == kind && t.flag_enabled() && codecs.contains(&t.codec_id()));
    default.or(any).cloned()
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
