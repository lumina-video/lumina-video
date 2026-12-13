use std::sync::mpsc::{channel, sync_channel, Receiver, Sender, SyncSender, TryRecvError};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use crate::media_backend::{ContainerInfo, Demuxer, MediaError, Packet};

pub const READ_AHEAD_PACKETS: usize = 8192;
pub const READ_AHEAD_BYTES: usize = 32 << 20;

enum Cmd {
    Seek(u64, Duration),
    Active(u64, Vec<usize>),
}

type Read = Result<Option<Packet>, MediaError>;
type Item = (u64, Read);

#[derive(Default)]
struct Fill {
    bytes: usize,
    read: u64,
    closed: bool,
}

type Gauge = Arc<(Mutex<Fill>, Condvar)>;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReadAheadFill {
    pub buffered_bytes: u64,
    pub read_bytes: u64,
    pub dry: u64,
}

fn size_of(item: &Read) -> usize {
    match item {
        Ok(Some(p)) => p.bytes().len(),
        _ => 0,
    }
}

fn lock(gauge: &Gauge) -> std::sync::MutexGuard<'_, Fill> {
    gauge.0.lock().unwrap_or_else(|e| e.into_inner())
}

fn wait_for_room(gauge: &Gauge, budget: usize) -> bool {
    let mut fill = lock(gauge);
    while fill.bytes >= budget && !fill.closed {
        fill = gauge
            .1
            .wait_timeout(fill, Duration::from_millis(20))
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
    !fill.closed
}

fn run(
    mut demuxer: Box<dyn Demuxer>,
    cmds: Receiver<Cmd>,
    out: SyncSender<Item>,
    gauge: Gauge,
    budget: usize,
) {
    let mut epoch = 0;
    let mut done = false;
    loop {
        let cmd = if done {
            match cmds.recv() {
                Ok(c) => Some(c),
                Err(_) => return,
            }
        } else {
            match cmds.try_recv() {
                Ok(c) => Some(c),
                Err(TryRecvError::Empty) => None,
                Err(TryRecvError::Disconnected) => return,
            }
        };
        if let Some(cmd) = cmd {
            let (generation, result) = match cmd {
                Cmd::Seek(g, to) => (g, demuxer.seek(to)),
                Cmd::Active(g, streams) => (g, demuxer.set_active_streams(&streams)),
            };
            epoch = generation;
            done = false;
            if let Err(e) = result {
                done = true;
                if out.send((epoch, Err(e))).is_err() {
                    return;
                }
            }
            continue;
        }
        if !wait_for_room(&gauge, budget) {
            return;
        }
        let item = demuxer.read();
        done = !matches!(item, Ok(Some(_)));
        {
            let mut fill = lock(&gauge);
            fill.bytes += size_of(&item);
            fill.read += size_of(&item) as u64;
        }
        if out.send((epoch, item)).is_err() {
            return;
        }
    }
}

pub struct ReadAhead {
    info: ContainerInfo,
    epoch: u64,
    cmds: Sender<Cmd>,
    out: Receiver<Item>,
    gauge: Gauge,
    peeked: Option<Read>,
    ended: bool,
    gone: bool,
    starved: u64,
}

impl ReadAhead {
    pub fn spawn(inner: Box<dyn Demuxer>) -> ReadAhead {
        Self::with_budget(inner, READ_AHEAD_BYTES)
    }

    pub fn with_budget(inner: Box<dyn Demuxer>, budget: usize) -> ReadAhead {
        let info = inner.info().clone();
        let (cmd_tx, cmd_rx) = channel();
        let (out_tx, out_rx) = sync_channel(READ_AHEAD_PACKETS);
        let gauge: Gauge = Arc::new((Mutex::new(Fill::default()), Condvar::new()));
        let shared = gauge.clone();
        let spawned = std::thread::Builder::new()
            .name("demux-read".into())
            .spawn(move || run(inner, cmd_rx, out_tx, shared, budget));
        ReadAhead {
            info,
            epoch: 0,
            cmds: cmd_tx,
            out: out_rx,
            gauge,
            peeked: None,
            ended: false,
            gone: spawned.is_err(),
            starved: 0,
        }
    }

    pub fn fill(&self) -> ReadAheadFill {
        let fill = lock(&self.gauge);
        ReadAheadFill {
            buffered_bytes: fill.bytes as u64,
            read_bytes: fill.read,
            dry: self.starved,
        }
    }

    pub fn try_read(&mut self) -> Option<Read> {
        if self.peeked.is_none() && !self.gone {
            self.peeked = self.take_current(false);
            if self.peeked.is_none() {
                self.starved += 1;
            }
        }
        if self.gone && self.peeked.is_none() {
            return Some(Err(stopped()));
        }
        self.peeked.take()
    }

    pub fn has_packet(&mut self) -> bool {
        if self.peeked.is_some() || self.gone {
            return true;
        }
        self.peeked = self.take_current(false);
        if self.peeked.is_none() {
            self.starved += 1;
        }
        self.peeked.is_some()
    }

    fn release(&self, bytes: usize) {
        let mut fill = lock(&self.gauge);
        fill.bytes = fill.bytes.saturating_sub(bytes);
        self.gauge.1.notify_one();
    }

    fn take_current(&mut self, block: bool) -> Option<Read> {
        if let Some(p) = self.peeked.take() {
            return Some(p);
        }
        if self.ended {
            return Some(Ok(None));
        }
        loop {
            let got = if block {
                self.out.recv().map_err(|_| TryRecvError::Disconnected)
            } else {
                self.out.try_recv()
            };
            match got {
                Ok((generation, item)) => {
                    self.release(size_of(&item));
                    if generation == self.epoch {
                        self.ended = !matches!(item, Ok(Some(_)));
                        return Some(item);
                    }
                }
                Err(TryRecvError::Empty) => return None,
                Err(TryRecvError::Disconnected) => {
                    self.gone = true;
                    return Some(Err(stopped()));
                }
            }
        }
    }

    fn restart(&mut self, cmd: impl FnOnce(u64) -> Cmd) {
        self.epoch += 1;
        self.peeked = None;
        self.ended = false;
        while let Ok((_, item)) = self.out.try_recv() {
            self.release(size_of(&item));
        }
        if self.cmds.send(cmd(self.epoch)).is_err() {
            self.gone = true;
        }
    }
}

fn stopped() -> MediaError {
    MediaError::Decode("the stream reader stopped".into())
}

impl Drop for ReadAhead {
    fn drop(&mut self) {
        lock(&self.gauge).closed = true;
        self.gauge.1.notify_all();
    }
}

impl Demuxer for ReadAhead {
    fn info(&self) -> &ContainerInfo {
        &self.info
    }

    fn read(&mut self) -> Read {
        if self.gone && self.peeked.is_none() {
            return Err(stopped());
        }
        self.take_current(true).unwrap_or(Ok(None))
    }

    fn seek(&mut self, position: Duration) -> Result<(), MediaError> {
        self.restart(|g| Cmd::Seek(g, position));
        Ok(())
    }

    fn set_active_streams(&mut self, streams: &[usize]) -> Result<(), MediaError> {
        let streams = streams.to_vec();
        self.restart(|g| Cmd::Active(g, streams));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_backend::PacketPayload;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Instant;

    struct Bytes(Vec<u8>);

    impl PacketPayload for Bytes {
        fn bytes(&self) -> &[u8] {
            &self.0
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
            self
        }
    }

    struct Counting {
        info: ContainerInfo,
        size: usize,
        left: Option<u64>,
        at: Duration,
        reads: Arc<AtomicU64>,
    }

    impl Counting {
        fn endless(size: usize) -> Counting {
            Counting {
                info: ContainerInfo::default(),
                size,
                left: None,
                at: Duration::ZERO,
                reads: Arc::new(AtomicU64::new(0)),
            }
        }
    }

    impl Demuxer for Counting {
        fn info(&self) -> &ContainerInfo {
            &self.info
        }

        fn read(&mut self) -> Result<Option<Packet>, MediaError> {
            if let Some(left) = self.left.as_mut() {
                if *left == 0 {
                    return Ok(None);
                }
                *left -= 1;
            }
            self.reads.fetch_add(1, Ordering::SeqCst);
            Ok(Some(Packet {
                stream: 0,
                pts: Some(self.at.as_micros() as i64),
                dts: None,
                duration: 0,
                keyframe: true,
                payload: Box::new(Bytes(vec![0; self.size])),
            }))
        }

        fn seek(&mut self, position: Duration) -> Result<(), MediaError> {
            self.at = position;
            Ok(())
        }

        fn set_active_streams(&mut self, _streams: &[usize]) -> Result<(), MediaError> {
            Ok(())
        }
    }

    fn wait_until(mut done: impl FnMut() -> bool) {
        let start = Instant::now();
        while !done() && start.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn reading_ahead_stops_at_the_byte_budget_and_resumes_as_packets_are_taken() {
        let budget = 1 << 20;
        let packet = 64 << 10;
        let mut d = ReadAhead::with_budget(Box::new(Counting::endless(packet)), budget);
        wait_until(|| d.fill().buffered_bytes as usize >= budget);
        std::thread::sleep(Duration::from_millis(50));
        assert!(d.fill().buffered_bytes as usize <= budget + packet);
        for _ in 0..8 {
            assert!(matches!(d.read(), Ok(Some(_))));
        }
        wait_until(|| d.fill().buffered_bytes as usize >= budget);
        let buffered = d.fill().buffered_bytes as usize;
        assert!((budget..=budget + packet).contains(&buffered), "{buffered}");
    }

    #[test]
    fn packets_from_before_a_seek_are_thrown_away() {
        let mut d = ReadAhead::with_budget(Box::new(Counting::endless(1024)), 1 << 20);
        wait_until(|| d.fill().buffered_bytes > 0);
        assert_eq!(d.read().unwrap().unwrap().pts, Some(0));
        d.seek(Duration::from_secs(7)).unwrap();
        for _ in 0..20 {
            let p = d.read().unwrap().unwrap();
            assert_eq!(p.pts, Some(7_000_000));
        }
    }

    #[test]
    fn the_end_of_the_file_arrives_after_the_last_packet() {
        let mut inner = Counting::endless(16);
        inner.left = Some(3);
        let mut d = ReadAhead::spawn(Box::new(inner));
        for _ in 0..3 {
            assert!(matches!(d.read(), Ok(Some(_))));
        }
        assert!(matches!(d.read(), Ok(None)));
    }

    #[test]
    fn reads_after_the_end_keep_returning_the_end_until_a_seek() {
        let mut inner = Counting::endless(16);
        inner.left = Some(1);
        let d = ReadAhead::spawn(Box::new(inner));
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut d = d;
            let first = d.read().map(|p| p.is_some());
            let ends: Vec<bool> = (0..3).map(|_| matches!(d.read(), Ok(None))).collect();
            d.seek(Duration::from_secs(2)).ok();
            let after_seek = d.read().ok().flatten().and_then(|p| p.pts);
            tx.send((first.ok(), ends, after_seek)).ok();
        });
        let (first, ends, after_seek) = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("a read after the end blocked");
        assert_eq!(first, Some(true));
        assert_eq!(ends, vec![true, true, true]);
        assert_eq!(after_seek, None);
    }

    #[test]
    fn a_non_blocking_read_reports_a_dry_buffer_and_counts_it() {
        let mut inner = Counting::endless(16);
        inner.left = Some(0);
        let mut d = ReadAhead::spawn(Box::new(inner));
        let mut got = None;
        wait_until(|| {
            got = d.try_read();
            got.is_some()
        });
        assert!(matches!(got, Some(Ok(None))));
        assert!(d.fill().dry <= 1_000_000);
    }
}
