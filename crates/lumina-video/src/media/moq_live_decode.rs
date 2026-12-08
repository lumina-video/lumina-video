use bytes::Bytes;
use lumina_video_core::decode_path::DecodePathInfo;
use lumina_video_core::media_backend::{
    default_providers, MediaError, MediaProviders, Packet, PacketFactory, RawCodec, RawVideoSpec,
    Receive, VideoDecode,
};
use lumina_video_core::media_decoder::open_raw_decoder;

use super::video::{DecodedFrame, VideoError, VideoFrame};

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
        })
    }

    pub(crate) fn path(&self) -> &DecodePathInfo {
        &self.path
    }

    pub(crate) fn decode(
        &mut self,
        data: &[u8],
        timestamp_us: u64,
        keyframe: bool,
        has_extradata: bool,
    ) -> Result<Option<VideoFrame>, VideoError> {
        if self.awaiting_keyframe {
            if !keyframe {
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
        }
        let packet: Packet = self.packets.packet(data, timestamp_us, keyframe);
        self.decoder.send(&packet).map_err(media_error)?;
        match self.decoder.receive().map_err(media_error)? {
            Receive::Item(frame) => Ok(Some(VideoFrame::new(
                frame.pts,
                DecodedFrame::Cpu(frame.frame),
            ))),
            Receive::NeedInput | Receive::Finished => Ok(None),
        }
    }

    pub(crate) fn resync(&mut self) {
        self.decoder.flush();
        self.awaiting_keyframe = true;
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
mod tests {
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

    type AccessUnit = (Vec<u8>, bool);

    fn h264_access_units() -> Option<(Bytes, Vec<AccessUnit>)> {
        let dir = std::env::temp_dir().join(format!("lumina-moq-live-{}", std::process::id()));
        std::fs::create_dir_all(&dir).ok()?;
        let mp4 = dir.join("live.mp4");
        let ok = std::process::Command::new("ffmpeg")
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
            .args(["-g", "25", "-bf", "0"])
            .arg(&mp4)
            .status()
            .ok()?
            .success();
        if !ok {
            return None;
        }
        let providers = default_providers()?;
        let mut demux = providers.demuxer.open(mp4.to_str()?).ok()?;
        let video = demux
            .info()
            .best(lumina_video_core::media_backend::StreamKind::Video)?
            .clone();
        let extradata = Bytes::from(video.extradata.clone());
        let mut units = Vec::new();
        while let Ok(Some(p)) = demux.read() {
            if p.stream == video.index {
                units.push((p.bytes().to_vec(), p.keyframe));
            }
        }
        std::fs::remove_dir_all(dir).ok();
        Some((extradata, units))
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
