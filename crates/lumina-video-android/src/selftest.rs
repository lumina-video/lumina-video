use std::fmt::Write as _;
use std::sync::Once;
use std::time::{Duration, Instant};

use lumina_video::media::android_video::AndroidVideoDecoder;
use lumina_video::VideoDecoderBackend;
use lumina_video_core::media_info::{MediaInfo, MediaInfoHandle};
use tracing::info;

pub const TRIGGER_PATH: &str = "/data/local/tmp/lumina_selftest.txt";
const REPORT_PATH: &str = "/data/data/com.luminavideo.demo/files/selftest.log";

struct Report {
    text: String,
}

impl Report {
    fn line(&mut self, name: &str, ok: bool, detail: impl std::fmt::Display) {
        let verdict = if ok { "PASS" } else { "FAIL" };
        let _ = writeln!(self.text, "{verdict} {name} {detail}");
        info!("selftest {verdict} {name} {detail}");
        let _ = std::fs::write(REPORT_PATH, &self.text);
    }
}

fn wait_for<T>(
    dec: &mut AndroidVideoDecoder,
    secs: u64,
    mut f: impl FnMut(&AndroidVideoDecoder) -> Option<T>,
) -> Option<T> {
    let deadline = Instant::now() + Duration::from_secs(secs);
    while Instant::now() < deadline {
        let _ = dec.decode_next();
        if let Some(v) = f(dec) {
            return Some(v);
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    None
}

fn media(dec: &AndroidVideoDecoder) -> MediaInfoHandle {
    dec.media_info().unwrap_or_default()
}

fn position(dec: &AndroidVideoDecoder) -> Duration {
    dec.get_position().unwrap_or_default()
}

fn started_cleanly(dec: &mut AndroidVideoDecoder) -> bool {
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if dec.decode_next().is_err() {
            return false;
        }
        if position(dec) >= Duration::from_millis(500) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    false
}

fn open(report: &mut Report, name: &str, url: &str) -> Option<AndroidVideoDecoder> {
    for attempt in 1..=3 {
        let mut dec = match AndroidVideoDecoder::new(url) {
            Ok(d) => d,
            Err(e) => {
                report.line(&format!("{name}.open"), false, e);
                return None;
            }
        };
        if started_cleanly(&mut dec) {
            return Some(dec);
        }
        drop(dec);
        report.line(
            &format!("{name}.player_start_attempt_{attempt}"),
            attempt < 3,
            "player errored during startup",
        );
    }
    None
}

fn run_container(report: &mut Report, url: &str) {
    let Some(mut dec) = open(report, "container", url) else {
        return;
    };
    let listed: Option<MediaInfo> = wait_for(&mut dec, 30, |d| {
        let i = media(d).snapshot();
        (i.audio_tracks.len() >= 2 && i.subtitle_tracks.len() >= 2).then_some(i)
    });
    let Some(info) = listed else {
        report.line("container.tracks_listed", false, "timeout");
        return;
    };
    report.line(
        "container.tracks_listed",
        true,
        format!(
            "audio={:?} subtitles={:?}",
            info.audio_tracks
                .iter()
                .map(|t| (&t.language, &t.title))
                .collect::<Vec<_>>(),
            info.subtitle_tracks
                .iter()
                .map(|t| (&t.language, &t.title, t.forced, t.kind))
                .collect::<Vec<_>>()
        ),
    );
    report.line(
        "container.initial_selection",
        info.selected_audio == Some(0) && info.selected_subtitle.is_none(),
        format!(
            "audio={:?} subtitle={:?} speed={}",
            info.selected_audio, info.selected_subtitle, info.speed
        ),
    );

    let bad_audio = dec.select_audio_track(9).is_err();
    let bad_sub = dec.select_subtitle_track(Some(9)).is_err();
    let nan = dec.set_speed(f32::NAN).is_err();
    let big = dec.set_speed(9.0).is_err();
    report.line(
        "container.rejects_invalid",
        bad_audio && bad_sub && nan && big && media(&dec).snapshot().speed == 1.0,
        format!(
            "audio={bad_audio} sub={bad_sub} nan={nan} range={big} speed={}",
            media(&dec).snapshot().speed
        ),
    );

    let _ = dec.select_audio_track(1);
    let audio_one = wait_for(&mut dec, 10, |d| {
        (media(d).snapshot().selected_audio == Some(1)).then_some(())
    });
    report.line(
        "container.select_audio",
        audio_one.is_some(),
        format!("selected_audio={:?}", media(&dec).snapshot().selected_audio),
    );

    let stale = dec.stale_selection_refused().unwrap_or(false);
    report.line(
        "container.stale_selection_refused",
        stale && media(&dec).snapshot().selected_audio == Some(1),
        format!("bridge_refused={stale}"),
    );

    let _ = dec.select_subtitle_track(Some(0));
    let sub_zero = wait_for(&mut dec, 10, |d| {
        (media(d).snapshot().selected_subtitle == Some(0)).then_some(())
    });
    report.line(
        "container.select_subtitle",
        sub_zero.is_some(),
        format!(
            "selected_subtitle={:?}",
            media(&dec).snapshot().selected_subtitle
        ),
    );
    let _ = dec.seek(Duration::from_millis(500));
    let cue = wait_for(&mut dec, 15, |d| {
        media(d).cue_at(position(d)).filter(|t| !t.is_empty())
    });
    report.line("container.cue_arrives", cue.is_some(), format!("{cue:?}"));

    let _ = dec.select_subtitle_track(Some(1));
    let sub_one = wait_for(&mut dec, 10, |d| {
        (media(d).snapshot().selected_subtitle == Some(1)).then_some(())
    });
    let _ = dec.seek(Duration::from_millis(500));
    let french = wait_for(&mut dec, 15, |d| {
        media(d)
            .cue_at(position(d))
            .filter(|t| t.contains("Bonjour") || t.contains("Deuxieme"))
    });
    report.line(
        "container.switch_subtitle_cues",
        sub_one.is_some() && french.is_some(),
        format!("{french:?}"),
    );

    let _ = dec.select_subtitle_track(None);
    let off = wait_for(&mut dec, 10, |d| {
        media(d)
            .snapshot()
            .selected_subtitle
            .is_none()
            .then_some(())
    });
    report.line(
        "container.subtitles_off",
        off.is_some(),
        format!("cue_at={:?}", media(&dec).cue_at(position(&dec))),
    );

    let _ = dec.set_speed(2.0);
    let two = wait_for(&mut dec, 10, |d| {
        (media(d).snapshot().speed == 2.0).then_some(())
    });
    report.line(
        "container.set_speed_confirmed",
        two.is_some(),
        format!("speed={}", media(&dec).snapshot().speed),
    );

    let before_seek = position(&dec);
    let _ = dec.seek(Duration::from_secs(1));
    let _ = wait_for(&mut dec, 5, |d| {
        let p = position(d);
        (p != before_seek && p >= Duration::from_millis(900) && p < Duration::from_millis(2500))
            .then_some(())
    });
    let p0 = position(&dec);
    let t0 = Instant::now();
    let _ = wait_for::<()>(&mut dec, 3, |_| None);
    let advanced = position(&dec).saturating_sub(p0);
    let wall = t0.elapsed();
    let ratio = advanced.as_secs_f32() / wall.as_secs_f32();
    report.line(
        "container.seek_keeps_speed",
        media(&dec).snapshot().speed == 2.0 && ratio > 1.5,
        format!(
            "speed={} advanced={:?} wall={:?} ratio={:.2}",
            media(&dec).snapshot().speed,
            advanced,
            wall,
            ratio
        ),
    );
}

fn run_chapters(report: &mut Report, url: &str) {
    let Some(mut dec) = open(report, "chapters", url) else {
        return;
    };
    let found = wait_for(&mut dec, 30, |d| {
        let c = media(d).snapshot().chapters;
        (!c.is_empty()).then_some(c)
    });
    report.line(
        "chapters.listed",
        found
            .as_ref()
            .map(|c| c.len() >= 2 && c[0].title.is_some())
            .unwrap_or(false),
        format!("{found:?}"),
    );
}

fn run_hls(report: &mut Report, url: &str) {
    let Some(mut dec) = open(report, "hls", url) else {
        return;
    };
    let listed = wait_for(&mut dec, 30, |d| {
        let i = media(d).snapshot();
        (i.variants.len() >= 2).then_some(i)
    });
    let Some(info) = listed else {
        report.line("hls.variants_listed", false, "timeout");
        return;
    };
    report.line(
        "hls.variants_listed",
        info.selected_variant.is_none(),
        format!(
            "variants={:?} selected={:?}",
            info.variants
                .iter()
                .map(|v| (v.index, v.bitrate, v.width, v.height))
                .collect::<Vec<_>>(),
            info.selected_variant
        ),
    );
    let last = info.variants.last().map(|v| v.index).unwrap_or(0);
    let low_height = info.variants.last().and_then(|v| v.height).unwrap_or(0);
    let bad = dec.select_variant(Some(99)).is_err();
    let _ = dec.select_variant(Some(last));
    let pinned = wait_for(&mut dec, 15, |d| {
        (media(d).snapshot().selected_variant == Some(last)).then_some(())
    });
    let shrunk = wait_for(&mut dec, 30, |d| {
        let (_, h) = d.dimensions();
        (h as u32 == low_height && low_height > 0).then_some(h)
    });
    report.line(
        "hls.select_variant",
        bad && pinned.is_some() && shrunk.is_some(),
        format!(
            "rejects_unknown={bad} selected={:?} dimensions={:?}",
            media(&dec).snapshot().selected_variant,
            dec.dimensions()
        ),
    );
    let _ = dec.select_variant(None);
    let auto = wait_for(&mut dec, 15, |d| {
        media(d).snapshot().selected_variant.is_none().then_some(())
    });
    report.line("hls.variant_auto", auto.is_some(), "");
}

static CONTEXT_INIT: Once = Once::new();

fn initialize_context_once(env: &mut jni::JNIEnv, activity: &jni::objects::JObject) {
    CONTEXT_INIT.call_once(|| {
        let Ok(vm) = env.get_java_vm() else {
            return;
        };
        let global = env
            .call_method(
                activity,
                "getApplicationContext",
                "()Landroid/content/Context;",
                &[],
            )
            .and_then(|v| v.l())
            .and_then(|app| env.new_global_ref(app));
        let Ok(global) = global else {
            return;
        };
        let raw = global.as_obj().as_raw();
        std::mem::forget(global);
        unsafe {
            ndk_context::initialize_android_context(vm.get_java_vm_pointer().cast(), raw.cast());
        }
    });
}

#[no_mangle]
pub extern "system" fn Java_com_luminavideo_demo_SelfTestActivity_nativeRun(
    mut env: jni::JNIEnv,
    this: jni::objects::JObject,
) {
    if !std::path::Path::new(TRIGGER_PATH).exists() {
        return;
    }
    initialize_context_once(&mut env, &this);
    android_logger::init_once(
        android_logger::Config::default()
            .with_max_level(tracing::log::LevelFilter::Debug)
            .with_tag("lumina-video"),
    );
    run_if_requested();
}

pub fn run_if_requested() -> bool {
    let Ok(config) = std::fs::read_to_string(TRIGGER_PATH) else {
        return false;
    };
    let mut report = Report {
        text: String::new(),
    };
    report.line("selftest.start", true, config.trim());
    for line in config.lines() {
        let Some((kind, url)) = line.split_once('=') else {
            continue;
        };
        match kind.trim() {
            "container" => run_container(&mut report, url.trim()),
            "chapters" => run_chapters(&mut report, url.trim()),
            "hls" => run_hls(&mut report, url.trim()),
            _ => {}
        }
    }
    report.line("selftest.done", true, "");
    true
}
