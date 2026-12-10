use bytes::Bytes;
use lumina_video_core::decode_path::DecodePathInfo;
use lumina_video_core::media_backend::{
    default_providers, MediaError, MediaProviders, PacketFactory, RawCodec, RawVideoSpec, Receive,
    VideoDecode,
};
use lumina_video_core::media_decoder::open_raw_decoder;

use super::video::{VideoError, VideoFrame};

pub(crate) fn raw_codec_of(name: &str) -> Option<RawCodec> {
    let lower = name.to_ascii_lowercase();
    if lower.contains("h264") || lower.contains("avc") {
        Some(RawCodec::H264)
    } else if lower.contains("h265") || lower.contains("hevc") || lower.contains("hvc") {
        Some(RawCodec::H265)
    } else if lower.contains("av1") || lower.contains("av01") {
        Some(RawCodec::Av1)
    } else if lower.contains("vp9") || lower.contains("vp09") {
        Some(RawCodec::Vp9)
    } else {
        None
    }
}

fn annex_b_start(data: &[u8]) -> bool {
    matches!(data, [0, 0, 0, 1, ..] | [0, 0, 1, ..])
}

pub(crate) struct LiveVideoDecoder {
    decoder: Box<dyn VideoDecode>,
    packets: Box<dyn PacketFactory>,
    path: DecodePathInfo,
    codec: RawCodec,
    awaiting_keyframe: bool,
    wait: KeyframeWait,
}

const KEYFRAME_INTERVALS_BEFORE_RESUBSCRIBE: u32 = 2;

#[derive(Default)]
struct KeyframeWait {
    seen_keyframe: bool,
    frames_since_keyframe: u32,
    interval: Option<u32>,
    recovering: bool,
    frames_waiting: u32,
}

impl KeyframeWait {
    fn observe(&mut self, keyframe: bool) {
        if keyframe {
            if self.seen_keyframe {
                self.interval = Some(self.frames_since_keyframe);
            }
            self.seen_keyframe = true;
            self.frames_since_keyframe = 1;
        } else {
            self.frames_since_keyframe = self.frames_since_keyframe.saturating_add(1);
        }
    }

    fn budget(&self) -> u32 {
        self.interval.map_or(1, |i| {
            i.saturating_mul(KEYFRAME_INTERVALS_BEFORE_RESUBSCRIBE)
        })
    }

    fn overdue(&self) -> bool {
        self.recovering && self.frames_waiting >= self.budget()
    }
}

impl LiveVideoDecoder {
    pub(crate) fn open(
        codec: RawCodec,
        extradata: Option<&Bytes>,
        width: u32,
        height: u32,
    ) -> Result<Self, VideoError> {
        let providers = default_providers()
            .ok_or_else(|| VideoError::DecoderInit("no media backend built".into()))?;
        Self::open_with(&providers, codec, extradata, width, height)
    }

    pub(crate) fn open_with(
        providers: &MediaProviders,
        codec: RawCodec,
        extradata: Option<&Bytes>,
        width: u32,
        height: u32,
    ) -> Result<Self, VideoError> {
        let spec = RawVideoSpec {
            codec,
            extradata: extradata.map(|b| b.to_vec()).unwrap_or_default(),
            width,
            height,
            low_latency: true,
        };
        let (raw, path) = open_raw_decoder(providers, &spec, false).map_err(media_error)?;
        tracing::info!("MoQ video decoder path: {path:?}");
        Ok(Self {
            decoder: raw.decoder,
            packets: raw.packets,
            path,
            codec,
            awaiting_keyframe: true,
            wait: KeyframeWait::default(),
        })
    }

    pub(crate) fn path(&self) -> &DecodePathInfo {
        &self.path
    }

    pub(crate) fn keyframe_interval(&self) -> Option<u32> {
        self.wait.interval
    }

    pub(crate) fn recovery_overdue(&self) -> bool {
        self.wait.overdue()
    }

    pub(crate) fn note_recovery_requested(&mut self) {
        self.wait.frames_waiting = 0;
    }

    pub(crate) fn decode(
        &mut self,
        data: &[u8],
        timestamp_us: u64,
        keyframe: bool,
        has_extradata: bool,
    ) -> Result<Option<VideoFrame>, VideoError> {
        self.wait.observe(keyframe);
        if self.awaiting_keyframe {
            if !keyframe {
                if self.wait.recovering {
                    self.wait.frames_waiting = self.wait.frames_waiting.saturating_add(1);
                }
                return Err(VideoError::DecodeFailed(
                    "Waiting for keyframe before decoding".into(),
                ));
            }
            if !has_extradata && !annex_b_start(data) && self.codec == RawCodec::H264 {
                return Err(VideoError::DecodeFailed(
                    "Waiting for keyframe with parameter sets".into(),
                ));
            }
            self.awaiting_keyframe = false;
            self.wait.recovering = false;
            self.wait.frames_waiting = 0;
        }
        let packet = self.packets.fill(data, timestamp_us, keyframe);
        self.decoder.send(packet).map_err(media_error)?;
        match self.decoder.receive().map_err(media_error)? {
            Receive::Item(frame) => Ok(Some(VideoFrame::new(frame.pts, frame.frame))),
            Receive::NeedInput | Receive::Finished => Ok(None),
        }
    }

    pub(crate) fn buffer_allocations(&self) -> u64 {
        self.packets.buffer_allocations()
    }

    pub(crate) fn drain(&mut self) -> Vec<VideoFrame> {
        self.decoder.drain();
        let mut out = Vec::new();
        while let Ok(Receive::Item(frame)) = self.decoder.receive() {
            out.push(VideoFrame::new(frame.pts, frame.frame));
        }
        out
    }

    pub(crate) fn resync(&mut self) {
        self.decoder.flush();
        self.awaiting_keyframe = true;
        self.wait.recovering = true;
        self.wait.frames_waiting = 0;
    }
}

fn media_error(e: MediaError) -> VideoError {
    match e {
        MediaError::Open(s) => VideoError::DecoderInit(s),
        MediaError::Unsupported(s) => VideoError::UnsupportedFormat(s),
        MediaError::Decode(s) => VideoError::DecodeFailed(s),
        MediaError::Seek(s) => VideoError::SeekFailed(s),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn catalog_codec_names_map_to_raw_codecs() {
        assert_eq!(
            raw_codec_of("H264(H264 { profile: 100 })"),
            Some(RawCodec::H264)
        );
        assert_eq!(raw_codec_of("avc1.640028"), Some(RawCodec::H264));
        assert_eq!(raw_codec_of("hvc1.1.6.L93"), Some(RawCodec::H265));
        assert_eq!(raw_codec_of("AV1(AV1 { })"), Some(RawCodec::Av1));
        assert_eq!(raw_codec_of("vp09.00.10.08"), Some(RawCodec::Vp9));
        assert_eq!(raw_codec_of("opus"), None);
    }

    #[test]
    fn annex_b_detection_needs_a_start_code() {
        assert!(annex_b_start(&[0, 0, 0, 1, 0x67]));
        assert!(annex_b_start(&[0, 0, 1, 0x65]));
        assert!(!annex_b_start(&[0, 0, 0, 5, 0x65]));
    }

    pub(crate) type AccessUnit = (Vec<u8>, bool);

    fn fixture_required() -> bool {
        std::env::var("LUMINA_REQUIRE_FIXTURES").is_ok_and(|v| v != "0" && !v.is_empty())
    }

    fn fixture_scratch(tag: &str) -> std::path::PathBuf {
        static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        std::env::temp_dir().join(format!("lumina-moq-live-{}-{tag}-{n}", std::process::id()))
    }

    fn build_access_units(dir: &std::path::Path) -> Result<(Bytes, Vec<AccessUnit>), String> {
        build_access_units_with(dir, 0)
    }

    fn build_access_units_with(
        dir: &std::path::Path,
        bframes: u32,
    ) -> Result<(Bytes, Vec<AccessUnit>), String> {
        std::fs::create_dir_all(dir).map_err(|e| format!("scratch dir: {e}"))?;
        let mp4 = dir.join("live.mp4");
        let status = std::process::Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-y"])
            .args(["-f", "lavfi", "-i", "testsrc2=s=320x240:r=25:d=2"])
            .args([
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
            ])
            .args(["-g", "25", "-bf", &bframes.to_string()])
            .arg(&mp4)
            .status()
            .map_err(|e| format!("run ffmpeg: {e}"))?;
        if !status.success() {
            return Err("ffmpeg could not encode the fixture".into());
        }
        let providers = default_providers().ok_or("no providers")?;
        let mut demux = providers
            .demuxer
            .open(mp4.to_str().ok_or("path")?)
            .map_err(|e| format!("open fixture: {e}"))?;
        let video = demux
            .info()
            .best(lumina_video_core::media_backend::StreamKind::Video)
            .ok_or("no video stream")?
            .clone();
        let extradata = Bytes::from(video.extradata.clone());
        let mut units = Vec::new();
        loop {
            match demux.read() {
                Ok(Some(p)) => {
                    if p.stream == video.index {
                        units.push((p.bytes().to_vec(), p.keyframe));
                    }
                }
                Ok(None) => break,
                Err(e) => return Err(format!("read fixture: {e}")),
            }
        }
        if units.len() != 50 {
            return Err(format!("fixture has {} access units, want 50", units.len()));
        }
        Ok((extradata, units))
    }

    pub(crate) fn h264_access_units() -> Option<(Bytes, Vec<AccessUnit>)> {
        h264_access_units_with(0)
    }

    pub(crate) fn h264_access_units_with(bframes: u32) -> Option<(Bytes, Vec<AccessUnit>)> {
        let dir = fixture_scratch("au");
        let built = build_access_units_with(&dir, bframes);
        std::fs::remove_dir_all(&dir).ok();
        match built {
            Ok(fixture) => Some(fixture),
            Err(why) if fixture_required() => panic!("required MoQ fixture failed: {why}"),
            Err(why) => {
                eprintln!("skipping, {why}");
                None
            }
        }
    }

    #[test]
    fn the_packet_buffer_is_reused_across_access_units() {
        let Some((extradata, units)) = h264_access_units() else {
            return;
        };
        let providers = default_providers().unwrap();
        let mut live =
            LiveVideoDecoder::open_with(&providers, RawCodec::H264, Some(&extradata), 320, 240)
                .unwrap();
        for (i, (data, key)) in units.iter().enumerate() {
            live.decode(data, i as u64 * 40_000, *key, true).unwrap();
        }
        assert!(
            live.buffer_allocations() <= 2,
            "{} buffer allocations for {} access units",
            live.buffer_allocations(),
            units.len()
        );
    }

    #[test]
    fn pictures_held_for_reordering_come_out_when_the_stream_ends() {
        let Some((extradata, units)) = h264_access_units_with(2) else {
            return;
        };
        let providers = default_providers().unwrap();
        let mut live =
            LiveVideoDecoder::open_with(&providers, RawCodec::H264, Some(&extradata), 320, 240)
                .unwrap();
        let mut frames = 0;
        for (i, (data, key)) in units.iter().enumerate() {
            if live
                .decode(data, i as u64 * 40_000, *key, true)
                .unwrap()
                .is_some()
            {
                frames += 1;
            }
        }
        let held = units.len() - frames;
        assert!(held > 0, "the fixture did not reorder, nothing to drain");
        let tail = live.drain();
        assert_eq!(tail.len(), held);
        assert_eq!(frames + tail.len(), units.len());
        assert!(live.drain().is_empty());
    }

    #[test]
    fn a_stream_of_delta_frames_after_an_error_asks_for_a_resubscribe_within_the_group_size() {
        let Some((extradata, units)) = h264_access_units() else {
            return;
        };
        let providers = default_providers().unwrap();
        let mut live =
            LiveVideoDecoder::open_with(&providers, RawCodec::H264, Some(&extradata), 320, 240)
                .unwrap();
        for (i, (data, key)) in units.iter().take(30).enumerate() {
            live.decode(data, i as u64 * 40_000, *key, true).unwrap();
        }
        assert_eq!(live.keyframe_interval(), Some(25));
        live.resync();
        let delta: Vec<_> = units.iter().filter(|(_, key)| !key).collect();
        let mut asked_after = None;
        for (n, (data, _)) in delta.iter().cycle().take(200).enumerate() {
            assert!(live.decode(data, n as u64 * 40_000, false, true).is_err());
            if live.recovery_overdue() {
                asked_after = Some(n + 1);
                break;
            }
        }
        assert_eq!(asked_after, Some(50));
        live.note_recovery_requested();
        assert!(!live.recovery_overdue());
        let (key_data, _) = &units[0];
        assert!(live.decode(key_data, 0, true, true).unwrap().is_some());
        assert!(!live.recovery_overdue());
    }

    #[test]
    fn a_short_wait_for_a_keyframe_after_an_error_does_not_ask_for_a_resubscribe() {
        let Some((extradata, units)) = h264_access_units() else {
            return;
        };
        let providers = default_providers().unwrap();
        let mut live =
            LiveVideoDecoder::open_with(&providers, RawCodec::H264, Some(&extradata), 320, 240)
                .unwrap();
        for (i, (data, key)) in units.iter().take(30).enumerate() {
            live.decode(data, i as u64 * 40_000, *key, true).unwrap();
        }
        live.resync();
        for (i, (data, key)) in units.iter().skip(30).enumerate() {
            let _ = live.decode(data, 1_200_000 + i as u64 * 40_000, *key, true);
            assert!(!live.recovery_overdue());
        }
    }

    #[test]
    fn the_first_wait_for_a_keyframe_at_startup_is_not_a_recovery() {
        let Some((extradata, units)) = h264_access_units() else {
            return;
        };
        let providers = default_providers().unwrap();
        let mut live =
            LiveVideoDecoder::open_with(&providers, RawCodec::H264, Some(&extradata), 320, 240)
                .unwrap();
        let (delta, _) = units.iter().find(|(_, key)| !key).cloned().unwrap();
        for n in 0..200 {
            assert!(live.decode(&delta, n * 40_000, false, true).is_err());
            assert!(!live.recovery_overdue());
        }
    }

    #[test]
    fn a_waiting_decoder_with_no_known_group_size_asks_at_once() {
        let Some((extradata, units)) = h264_access_units() else {
            return;
        };
        let providers = default_providers().unwrap();
        let mut live =
            LiveVideoDecoder::open_with(&providers, RawCodec::H264, Some(&extradata), 320, 240)
                .unwrap();
        assert!(live.decode(&units[0].0, 0, true, true).unwrap().is_some());
        assert_eq!(live.keyframe_interval(), None);
        live.resync();
        let (delta, _) = units.iter().find(|(_, key)| !key).cloned().unwrap();
        assert!(live.decode(&delta, 40_000, false, true).is_err());
        assert!(live.recovery_overdue());
    }

    #[test]
    fn live_decoder_drops_leading_delta_frames_then_decodes_every_access_unit() {
        let Some((extradata, units)) = h264_access_units() else {
            eprintln!("ffmpeg missing, skipping");
            return;
        };
        let providers = default_providers().unwrap();
        let mut live =
            LiveVideoDecoder::open_with(&providers, RawCodec::H264, Some(&extradata), 320, 240)
                .unwrap();
        assert!(live.path().is_software());

        let (delta, _) = units
            .iter()
            .find(|(_, key)| !key)
            .cloned()
            .expect("a delta frame");
        let early = live.decode(&delta, 0, false, true);
        assert!(
            matches!(&early, Err(VideoError::DecodeFailed(m)) if m.contains("Waiting for keyframe")),
            "{early:?}"
        );

        let mut frames = Vec::new();
        for (i, (data, key)) in units.iter().enumerate() {
            let pts_us = i as u64 * 40_000;
            if let Some(f) = live.decode(data, pts_us, *key, true).unwrap() {
                frames.push(f.pts);
            }
        }
        assert_eq!(frames.len(), units.len());
        assert_eq!(frames[0], std::time::Duration::ZERO);
        assert!(frames.windows(2).all(|w| w[1] > w[0]));
    }

    #[test]
    fn a_resync_waits_for_the_next_keyframe() {
        let Some((extradata, units)) = h264_access_units() else {
            return;
        };
        let providers = default_providers().unwrap();
        let mut live =
            LiveVideoDecoder::open_with(&providers, RawCodec::H264, Some(&extradata), 320, 240)
                .unwrap();
        assert!(live.decode(&units[0].0, 0, true, true).unwrap().is_some());
        live.resync();
        let (delta, _) = units.iter().find(|(_, key)| !key).cloned().unwrap();
        assert!(live.decode(&delta, 40_000, false, true).is_err());
        assert!(live
            .decode(&units[0].0, 80_000, true, true)
            .unwrap()
            .is_some());
    }

    #[test]
    fn avc_data_without_parameter_sets_is_not_fed_to_the_decoder() {
        let providers = default_providers().unwrap();
        let mut live =
            LiveVideoDecoder::open_with(&providers, RawCodec::H264, None, 320, 240).unwrap();
        let err = live.decode(&[0, 0, 0, 5, 0x65, 1, 2, 3, 4], 0, true, false);
        assert!(
            matches!(&err, Err(VideoError::DecodeFailed(m)) if m.contains("parameter sets")),
            "{err:?}"
        );
    }
}
