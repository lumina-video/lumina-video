#![cfg(all(target_arch = "wasm32", feature = "hwmedia"))]

use std::sync::Arc;
use std::time::Duration;

use lumina_video_core::hwmedia_video::{HwmediaDecoder, HwmediaOptions};
use lumina_video_core::video::{DecodedFrame, PixelFormat, VideoDecoderBackend};
use wasm_bindgen_test::*;

wasm_bindgen_test_configure!(run_in_browser);

const H264: &[u8] = include_bytes!("fixtures/counter_h264.mkv");
const W: u32 = 320;
const H: u32 = 240;
const FRAMES: usize = 30;

async fn sleep() {
    let f = js_sys::Function::new_with_args("", "return new Promise(r => setTimeout(r, 2))");
    let p: js_sys::Promise = f.call0(&wasm_bindgen::JsValue::NULL).unwrap().into();
    wasm_bindgen_futures::JsFuture::from(p).await.unwrap();
}

fn counter(rgba: &[u8], stride: usize) -> usize {
    (0..8).fold(0, |n, bit| {
        let x = bit * 40 + 20;
        let at = 16 * stride + x * 4;
        n | (usize::from(rgba[at] > 128) << bit)
    })
}

#[wasm_bindgen_test]
async fn browser_webcodecs_decodes_the_counter_stream_through_hwmedia_decoder() {
    let backend = hwmedia_web::shared_backend();
    backend.probe().await;
    let mut decoder = HwmediaDecoder::open_bytes_with(
        Arc::from(H264),
        &backend,
        HwmediaOptions {
            allow_not_hardware: true,
        },
    )
    .expect("open");
    let mut seen = Vec::new();
    let mut last_pts = None;
    let mut idle = 0;
    while seen.len() < FRAMES && idle < 2000 {
        match decoder.decode_next().expect("decode") {
            Some(frame) => {
                idle = 0;
                assert!(last_pts.is_none_or(|p| frame.pts > p), "pts must increase");
                last_pts = Some(frame.pts);
                let DecodedFrame::Cpu(cpu) = &frame.frame else {
                    panic!("expected a CPU frame");
                };
                assert_eq!((cpu.width, cpu.height), (W, H));
                assert_eq!(cpu.format, PixelFormat::Rgba);
                seen.push(counter(&cpu.planes[0].data, cpu.planes[0].stride));
            }
            None => {
                idle += 1;
                sleep().await;
            }
        }
    }
    assert_eq!(seen, (0..FRAMES).collect::<Vec<_>>());
    assert!(last_pts.unwrap() > Duration::ZERO);
}
