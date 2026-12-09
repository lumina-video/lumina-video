#![cfg(all(
    feature = "hwmedia",
    feature = "ffmpeg",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]

use std::path::PathBuf;
use std::sync::Arc;

use lumina_video_core::decode_path::DecodePath;
use lumina_video_core::media_backend::default_providers;
use lumina_video_core::media_decoder::MediaVideoDecoder;
use lumina_video_core::video::{DecodedFrame, VideoDecoderBackend};

fn fixture(name: &str) -> String {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
        .to_string_lossy()
        .into_owned()
}

fn kind(frame: &DecodedFrame) -> &'static str {
    match frame {
        DecodedFrame::Cpu(_) => "cpu",
        #[cfg(target_os = "linux")]
        DecodedFrame::Linux(_) => "dmabuf",
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        DecodedFrame::MacOS(_) => "iosurface",
        #[allow(unreachable_patterns)]
        _ => "native",
    }
}

#[test]
fn provider_decodes_both_streams_in_order_and_names_its_path() {
    for name in ["counter_h264.mkv", "counter_hevc.mkv"] {
        let providers = Arc::new(default_providers().expect("providers"));
        let mut dec = MediaVideoDecoder::open(&fixture(name), providers).expect("open");
        let info = dec.decode_path();
        eprintln!("PATH {name} {info:?}");
        let mut last = None;
        let mut frames = 0;
        let mut first_kind = "";
        while let Some(frame) = dec.decode_next().expect("decode") {
            assert!(
                last.is_none_or(|p| frame.pts > p),
                "{name} pts must increase"
            );
            last = Some(frame.pts);
            if frames == 0 {
                first_kind = kind(&frame.frame);
            }
            frames += 1;
        }
        eprintln!("FRAMES {name} {frames} first_frame_kind={first_kind}");
        assert_eq!(frames, 30, "{name}");
        if let DecodePath::Hardware { backend } = &info.path {
            assert!(backend.starts_with("hwmedia:"), "{backend}");
        }
    }
}
