use crate::mkv;
use crate::video::{VideoDecoderBackend, VideoError};
use matroska_demuxer::TrackType;

const HARDWARE_CODECS: &[&str] = &["V_MPEG4/ISO/AVC", "V_MPEGH/ISO/HEVC", "V_VP9"];

pub fn is_matroska_url(url: &str) -> bool {
    let path = url.split('?').next().unwrap_or(url).to_lowercase();
    path.ends_with(".mkv") || path.ends_with(".webm") || path.ends_with(".mka")
}

pub fn video_codec_ids(url: &str) -> Result<Vec<String>, VideoError> {
    let file = mkv::open(url).map_err(|e| VideoError::OpenFailed(e.0))?;
    Ok(file
        .tracks()
        .iter()
        .filter(|t| t.track_type() == TrackType::Video)
        .map(|t| t.codec_id().to_string())
        .collect())
}

pub fn codec_display_name(codec_id: &str) -> &str {
    match codec_id {
        "V_VP8" => "VP8",
        "V_VP9" => "VP9",
        "V_AV1" => "AV1",
        "V_MPEG4/ISO/AVC" => "H.264",
        "V_MPEGH/ISO/HEVC" => "H.265",
        "V_MPEG4/ISO/ASP" => "MPEG-4 Part 2",
        "V_MPEG2" => "MPEG-2",
        other => other,
    }
}

pub fn unsupported_codec_error(codec_id: &str) -> VideoError {
    VideoError::UnsupportedFormat(format!(
        "{} video in MKV or WebM is not supported on this platform",
        codec_display_name(codec_id)
    ))
}

#[cfg(target_os = "macos")]
fn apple_silicon_generation() -> Option<u32> {
    extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            oldp: *mut std::ffi::c_void,
            oldlenp: *mut usize,
            newp: *mut std::ffi::c_void,
            newlen: usize,
        ) -> i32;
    }
    let mut buf = [0u8; 128];
    let mut len = buf.len();
    let status = unsafe {
        sysctlbyname(
            c"machdep.cpu.brand_string".as_ptr(),
            buf.as_mut_ptr().cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if status != 0 {
        return None;
    }
    let brand = std::str::from_utf8(buf.get(..len.saturating_sub(1))?).ok()?;
    let rest = brand.strip_prefix("Apple M")?;
    rest.chars()
        .take_while(char::is_ascii_digit)
        .collect::<String>()
        .parse()
        .ok()
}

#[cfg(target_os = "macos")]
fn hardware_av1_available() -> bool {
    static HW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HW.get_or_init(|| {
        if apple_silicon_generation().is_none_or(|g| g < 3) {
            return false;
        }
        crate::mkv_video::hardware_decode_supported(crate::mkv_video::FOURCC_AV01)
    })
}

pub fn open_matroska_video(url: &str) -> Result<Box<dyn VideoDecoderBackend + Send>, VideoError> {
    let file = mkv::open(url).map_err(|e| VideoError::OpenFailed(e.0))?;
    let first = file
        .tracks()
        .iter()
        .find(|t| t.track_type() == TrackType::Video)
        .map(|t| t.codec_id().to_string())
        .ok_or_else(|| VideoError::UnsupportedFormat("no video track in container".into()))?;
    let first = first.as_str();
    if HARDWARE_CODECS.contains(&first) {
        #[cfg(target_os = "macos")]
        return Ok(Box::new(crate::mkv_video::MkvVideoDecoder::from_file(
            file,
        )?));
    }
    if first == "V_AV1" {
        #[cfg(target_os = "macos")]
        if hardware_av1_available() {
            return Ok(Box::new(crate::mkv_video::MkvVideoDecoder::from_file(
                file,
            )?));
        }
        return Ok(Box::new(crate::av1_video::Av1Decoder::from_file(file)?));
    }
    Err(unsupported_codec_error(first))
}
