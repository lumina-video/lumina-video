use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

const MAX_STORED_CUES: usize = 512;

#[derive(Debug, Clone, PartialEq, Default)]
pub struct AudioTrack {
    pub index: u32,
    pub id: String,
    pub language: Option<String>,
    pub title: Option<String>,
    pub codec: Option<String>,
    pub channels: Option<u32>,
    pub sample_rate: Option<u32>,
    pub bitrate: Option<u32>,
    pub default: bool,
    pub unavailable: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubtitleKind {
    Text,
    Bitmap,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SubtitleTrackInfo {
    pub index: u32,
    pub id: String,
    pub language: Option<String>,
    pub title: Option<String>,
    pub codec: Option<String>,
    pub kind: SubtitleKind,
    pub forced: bool,
    pub sdh: bool,
    pub default: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Chapter {
    pub start: Duration,
    pub end: Option<Duration>,
    pub title: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Variant {
    pub index: u32,
    pub bitrate: u64,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub codecs: Option<String>,
    pub uri: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct MediaInfo {
    pub audio_tracks: Vec<AudioTrack>,
    pub subtitle_tracks: Vec<SubtitleTrackInfo>,
    pub chapters: Vec<Chapter>,
    pub variants: Vec<Variant>,
    pub selected_audio: Option<u32>,
    pub selected_subtitle: Option<u32>,
    pub selected_variant: Option<u32>,
    pub active_variant: Option<u32>,
    pub speed: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddedCue {
    pub start: Duration,
    pub end: Duration,
    pub text: String,
    pub stream: Option<String>,
}

#[derive(Default)]
struct MediaState {
    info: MediaInfo,
    cues: Vec<EmbeddedCue>,
}

#[derive(Clone)]
pub struct MediaInfoHandle {
    inner: Arc<Mutex<MediaState>>,
}

impl Default for MediaInfoHandle {
    fn default() -> Self {
        Self::new()
    }
}

impl MediaInfoHandle {
    fn state(&self) -> MutexGuard<'_, MediaState> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn new() -> Self {
        let mut state = MediaState::default();
        state.info.speed = 1.0;
        Self {
            inner: Arc::new(Mutex::new(state)),
        }
    }

    pub fn snapshot(&self) -> MediaInfo {
        self.state().info.clone()
    }

    pub fn update(&self, f: impl FnOnce(&mut MediaInfo)) {
        f(&mut self.state().info);
    }

    pub fn push_cue(&self, cue: EmbeddedCue) {
        let mut state = self.state();
        if state
            .cues
            .iter()
            .any(|c| c.start == cue.start && c.text == cue.text && c.stream == cue.stream)
        {
            return;
        }
        state.cues.push(cue);
        if state.cues.len() > MAX_STORED_CUES {
            let drop = state.cues.len() - MAX_STORED_CUES;
            state.cues.drain(..drop);
        }
    }

    pub fn clear_cues(&self) {
        self.state().cues.clear();
    }

    pub fn end_cues_at(&self, position: Duration, stream: Option<&str>) {
        for cue in self.state().cues.iter_mut() {
            if cue.start < position && position < cue.end && cue.stream.as_deref() == stream {
                cue.end = position;
            }
        }
    }

    pub fn cue_at(&self, position: Duration) -> Option<String> {
        let state = self.state();
        if state.info.selected_subtitle.is_none() && !state.info.subtitle_tracks.is_empty() {
            return None;
        }
        let selected_id = state
            .info
            .selected_subtitle
            .and_then(|i| state.info.subtitle_tracks.iter().find(|t| t.index == i))
            .map(|t| t.id.as_str());
        let active: Vec<&str> = state
            .cues
            .iter()
            .filter(|c| c.start <= position && position < c.end)
            .filter(|c| match (&c.stream, selected_id) {
                (Some(s), Some(sel)) => s == sel,
                _ => true,
            })
            .map(|c| c.text.as_str())
            .collect();
        if active.is_empty() {
            None
        } else {
            Some(active.join("\n"))
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AspectMode {
    #[default]
    Fit,
    Fill,
    Stretch,
}

impl AspectMode {
    pub fn next(self) -> Self {
        match self {
            AspectMode::Fit => AspectMode::Fill,
            AspectMode::Fill => AspectMode::Stretch,
            AspectMode::Stretch => AspectMode::Fit,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlacedRect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

pub fn fit_rect(
    video_width: u32,
    video_height: u32,
    pixel_aspect: f32,
    dest_width: f32,
    dest_height: f32,
    mode: AspectMode,
) -> PlacedRect {
    let full = PlacedRect {
        x: 0.0,
        y: 0.0,
        width: dest_width,
        height: dest_height,
    };
    if mode == AspectMode::Stretch || video_width == 0 || video_height == 0 || dest_height <= 0.0 {
        return full;
    }
    let par = if pixel_aspect > 0.0 {
        pixel_aspect
    } else {
        1.0
    };
    let video_ratio = video_width as f32 * par / video_height as f32;
    let dest_ratio = dest_width / dest_height;
    let width_limited = match mode {
        AspectMode::Fit => video_ratio >= dest_ratio,
        _ => video_ratio < dest_ratio,
    };
    let (w, h) = if width_limited {
        (dest_width, dest_width / video_ratio)
    } else {
        (dest_height * video_ratio, dest_height)
    };
    PlacedRect {
        x: (dest_width - w) / 2.0,
        y: (dest_height - h) / 2.0,
        width: w,
        height: h,
    }
}

pub fn place_video(
    video_width: u32,
    video_height: u32,
    pixel_aspect: f32,
    dest_width: f32,
    dest_height: f32,
    mode: AspectMode,
) -> (PlacedRect, [f32; 4]) {
    let full = PlacedRect {
        x: 0.0,
        y: 0.0,
        width: dest_width,
        height: dest_height,
    };
    let identity = [1.0, 1.0, 0.0, 0.0];
    match mode {
        AspectMode::Stretch => (full, identity),
        AspectMode::Fit => (
            fit_rect(
                video_width,
                video_height,
                pixel_aspect,
                dest_width,
                dest_height,
                mode,
            ),
            identity,
        ),
        AspectMode::Fill => {
            let placed = fit_rect(
                video_width,
                video_height,
                pixel_aspect,
                dest_width,
                dest_height,
                mode,
            );
            let visible_w = (dest_width / placed.width).min(1.0);
            let visible_h = (dest_height / placed.height).min(1.0);
            (
                full,
                [
                    visible_w,
                    visible_h,
                    (1.0 - visible_w) / 2.0,
                    (1.0 - visible_h) / 2.0,
                ],
            )
        }
    }
}

fn parse_attributes(line: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut rest = line;
    while !rest.is_empty() {
        let Some(eq) = rest.find('=') else { break };
        let key = rest[..eq].trim().trim_start_matches(',').trim().to_string();
        let after = &rest[eq + 1..];
        let (value, remainder) = if let Some(stripped) = after.strip_prefix('"') {
            match stripped.find('"') {
                Some(end) => (stripped[..end].to_string(), &stripped[end + 1..]),
                None => (stripped.to_string(), ""),
            }
        } else {
            match after.find(',') {
                Some(end) => (after[..end].to_string(), &after[end..]),
                None => (after.to_string(), ""),
            }
        };
        out.push((key, value));
        rest = remainder.trim_start_matches(',');
    }
    out
}

fn attribute<'a>(attrs: &'a [(String, String)], name: &str) -> Option<&'a str> {
    attrs
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(name))
        .map(|(_, v)| v.as_str())
}

pub fn finish_variants(mut found: Vec<Variant>) -> Vec<Variant> {
    found.sort_by(|a, b| b.height.cmp(&a.height).then(b.bitrate.cmp(&a.bitrate)));
    found.dedup_by(|a, b| a.bitrate == b.bitrate && a.height == b.height);
    for (i, v) in found.iter_mut().enumerate() {
        v.index = i as u32;
    }
    found
}

pub fn parse_hls_master(playlist: &str) -> Vec<Variant> {
    let mut found = Vec::new();
    let mut lines = playlist.lines();
    while let Some(line) = lines.next() {
        let Some(attrs) = line.trim().strip_prefix("#EXT-X-STREAM-INF:") else {
            continue;
        };
        let uri = lines
            .by_ref()
            .map(str::trim)
            .find(|l| !l.is_empty() && !l.starts_with('#'))
            .map(str::to_string);
        let attrs = parse_attributes(attrs);
        let bitrate = attribute(&attrs, "BANDWIDTH")
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0);
        if bitrate == 0 {
            continue;
        }
        let (width, height) = attribute(&attrs, "RESOLUTION")
            .and_then(|r| r.split_once('x'))
            .map(|(w, h)| (w.parse().ok(), h.parse().ok()))
            .unwrap_or((None, None));
        found.push(Variant {
            index: 0,
            bitrate,
            width,
            height,
            codecs: attribute(&attrs, "CODECS").map(str::to_string),
            uri,
        });
    }
    finish_variants(found)
}

pub fn parse_dash_manifest(mpd: &str) -> Vec<Variant> {
    let mut found = Vec::new();
    let mut rest = mpd;
    while let Some(start) = rest.find("<Representation") {
        let tag_rest = &rest[start + "<Representation".len()..];
        let Some(end) = tag_rest.find('>') else { break };
        let tag = tag_rest[..end].trim_end_matches('/');
        let mut attrs = Vec::new();
        let mut cursor = tag;
        while let Some(eq) = cursor.find("=\"") {
            let key = cursor[..eq].trim().to_string();
            let value_rest = &cursor[eq + 2..];
            let Some(close) = value_rest.find('"') else {
                break;
            };
            attrs.push((key, value_rest[..close].to_string()));
            cursor = &value_rest[close + 1..];
        }
        let width = attribute(&attrs, "width").and_then(|v| v.parse::<u32>().ok());
        let height = attribute(&attrs, "height").and_then(|v| v.parse::<u32>().ok());
        let bitrate = attribute(&attrs, "bandwidth").and_then(|v| v.parse::<u64>().ok());
        if let (Some(_), Some(_), Some(bitrate)) = (width, height, bitrate) {
            found.push(Variant {
                index: 0,
                bitrate,
                width,
                height,
                codecs: attribute(&attrs, "codecs").map(str::to_string),
                uri: None,
            });
        }
        rest = &tag_rest[end..];
    }
    finish_variants(found)
}

pub fn parse_variants(url: &str, body: &str) -> Vec<Variant> {
    let lower = url.to_ascii_lowercase();
    let path = lower.split(['?', '#']).next().unwrap_or("");
    if path.ends_with(".mpd") {
        parse_dash_manifest(body)
    } else {
        let mut variants = parse_hls_master(body);
        if let Ok(base) = url::Url::parse(url) {
            for v in &mut variants {
                v.uri = v
                    .uri
                    .as_deref()
                    .and_then(|u| base.join(u).ok())
                    .map(String::from);
            }
        }
        variants
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HlsPart {
    pub uri: String,
    pub range: Option<(u64, u64)>,
    pub is_init: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct HlsMedia {
    pub parts: Vec<HlsPart>,
    pub ended: bool,
    pub encryption: Option<String>,
}

impl HlsMedia {
    pub fn segment_count(&self) -> usize {
        self.parts.iter().filter(|p| !p.is_init).count()
    }
}

fn parse_byte_range(spec: &str, next_offset: Option<u64>) -> Option<(u64, u64)> {
    let (len, offset) = match spec.split_once('@') {
        Some((len, offset)) => (len.trim().parse::<u64>().ok()?, offset.trim().parse().ok()?),
        None => (spec.trim().parse::<u64>().ok()?, next_offset?),
    };
    Some((offset, len))
}

pub fn parse_hls_media(base_url: &str, body: &str) -> HlsMedia {
    let base = url::Url::parse(base_url).ok();
    let resolve = |raw: &str| -> String {
        base.as_ref()
            .and_then(|b| b.join(raw).ok())
            .map(String::from)
            .unwrap_or_else(|| raw.to_string())
    };
    let mut media = HlsMedia::default();
    let mut current_map: Option<(String, Option<(u64, u64)>)> = None;
    let mut emitted_map: Option<(String, Option<(u64, u64)>)> = None;
    let mut pending_range: Option<String> = None;
    let mut next_offsets: std::collections::HashMap<String, u64> = Default::default();
    for line in body.lines().map(str::trim) {
        if line.is_empty() {
            continue;
        }
        if let Some(attrs) = line.strip_prefix("#EXT-X-MAP:") {
            let attrs = parse_attributes(attrs);
            current_map = attribute(&attrs, "URI").map(|uri| {
                let range = attribute(&attrs, "BYTERANGE").and_then(|r| parse_byte_range(r, None));
                (resolve(uri), range)
            });
        } else if let Some(attrs) = line.strip_prefix("#EXT-X-KEY:") {
            let attrs = parse_attributes(attrs);
            let method = attribute(&attrs, "METHOD").unwrap_or("NONE");
            media.encryption = (!method.eq_ignore_ascii_case("NONE")).then(|| method.to_string());
        } else if let Some(spec) = line.strip_prefix("#EXT-X-BYTERANGE:") {
            pending_range = Some(spec.to_string());
        } else if line.starts_with("#EXT-X-ENDLIST") {
            media.ended = true;
        } else if !line.starts_with('#') {
            if current_map != emitted_map {
                if let Some((uri, range)) = current_map.clone() {
                    media.parts.push(HlsPart {
                        uri,
                        range,
                        is_init: true,
                    });
                }
                emitted_map = current_map.clone();
            }
            let uri = resolve(line);
            let range = pending_range
                .take()
                .and_then(|spec| parse_byte_range(&spec, next_offsets.get(&uri).copied()));
            if let Some((offset, len)) = range {
                next_offsets.insert(uri.clone(), offset + len);
            }
            media.parts.push(HlsPart {
                uri,
                range,
                is_init: false,
            });
        }
    }
    media
}

pub const MIN_SPEED: f32 = 0.25;
pub const MAX_SPEED: f32 = 4.0;

pub fn validate_speed(speed: f32) -> Result<f32, String> {
    if speed.is_finite() && (MIN_SPEED..=MAX_SPEED).contains(&speed) {
        Ok(speed)
    } else {
        Err(format!("speed {speed} out of range"))
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub const VARIANT_FETCH_DEADLINE: Duration = crate::network::VARIANT_FETCH_DEADLINE;

#[cfg(not(target_arch = "wasm32"))]
pub fn fetch_variants(url: &str) -> Vec<Variant> {
    crate::network::fetch_variants(url)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn fetch_variants_within(url: &str, deadline: Duration) -> Vec<Variant> {
    crate::network::fetch_variants_within(url, deadline)
}

pub fn is_adaptive_url(url: &str) -> bool {
    let lower = url.to_ascii_lowercase();
    let path = lower.split(['?', '#']).next().unwrap_or("");
    path.ends_with(".m3u8") || path.ends_with(".mpd")
}

pub fn normalize_language(tag: &str) -> Option<String> {
    let tag = tag.trim().to_ascii_lowercase();
    let primary = tag.split(['-', '_']).next().unwrap_or("");
    if primary.is_empty() || primary == "und" || primary == "zxx" {
        return None;
    }
    if primary.len() == 2 {
        return Some(primary.to_string());
    }
    const THREE_TO_TWO: &[(&str, &str)] = &[
        ("eng", "en"),
        ("fra", "fr"),
        ("fre", "fr"),
        ("deu", "de"),
        ("ger", "de"),
        ("spa", "es"),
        ("ita", "it"),
        ("por", "pt"),
        ("rus", "ru"),
        ("jpn", "ja"),
        ("kor", "ko"),
        ("zho", "zh"),
        ("chi", "zh"),
        ("ara", "ar"),
        ("hin", "hi"),
        ("nld", "nl"),
        ("dut", "nl"),
        ("swe", "sv"),
        ("nor", "no"),
        ("dan", "da"),
        ("fin", "fi"),
        ("pol", "pl"),
        ("tur", "tr"),
        ("ces", "cs"),
        ("cze", "cs"),
        ("ell", "el"),
        ("gre", "el"),
        ("heb", "he"),
        ("hun", "hu"),
        ("ukr", "uk"),
        ("vie", "vi"),
        ("tha", "th"),
        ("ind", "id"),
    ];
    THREE_TO_TWO
        .iter()
        .find(|(three, _)| *three == primary)
        .map(|(_, two)| (*two).to_string())
        .or(Some(primary.to_string()))
}

pub fn subtitle_flags_from_title(title: &str) -> (bool, bool) {
    let lower = title.to_ascii_lowercase();
    let forced = lower.contains("forced");
    let sdh = lower.contains("sdh")
        || lower.contains("hearing impaired")
        || lower.contains("hard of hearing")
        || lower.contains("[cc]");
    (forced, sdh)
}

pub fn strip_markup(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_tag = false;
    for ch in text.chars() {
        match ch {
            '<' => in_tag = true,
            '>' if in_tag => in_tag = false,
            c if !in_tag => out.push(c),
            _ => {}
        }
    }
    out.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .trim()
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    const MASTER: &str = "#EXTM3U\n\
#EXT-X-STREAM-INF:BANDWIDTH=800000,RESOLUTION=640x360,CODECS=\"avc1.4d401e,mp4a.40.2\"\n360p.m3u8\n\
#EXT-X-STREAM-INF:BANDWIDTH=2800000,AVERAGE-BANDWIDTH=2500000,RESOLUTION=1280x720,CODECS=\"avc1.64001f,mp4a.40.2\"\n720p.m3u8\n\
#EXT-X-STREAM-INF:BANDWIDTH=5000000,RESOLUTION=1920x1080\n1080p.m3u8\n";

    #[test]
    fn hls_master_lists_variants_best_first() {
        let v = parse_hls_master(MASTER);
        assert_eq!(v.len(), 3);
        assert_eq!(v[0].height, Some(1080));
        assert_eq!(v[0].index, 0);
        assert_eq!(v[1].bitrate, 2_800_000);
        assert_eq!(v[1].codecs.as_deref(), Some("avc1.64001f,mp4a.40.2"));
        assert_eq!(v[2].width, Some(640));
        assert_eq!(v[2].index, 2);
    }

    #[test]
    fn hls_variants_carry_uris_resolved_against_the_master() {
        let v = parse_variants("http://host/a/master.m3u8?t=1", MASTER);
        assert_eq!(v[0].uri.as_deref(), Some("http://host/a/1080p.m3u8"));
        assert_eq!(v[2].uri.as_deref(), Some("http://host/a/360p.m3u8"));
    }

    #[test]
    fn hls_variant_uri_skips_comment_lines() {
        let body =
            "#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1000\n#EXT-X-MEDIA-SEQUENCE:0\n\nlow.m3u8\n";
        let v = parse_hls_master(body);
        assert_eq!(v[0].uri.as_deref(), Some("low.m3u8"));
    }

    #[test]
    fn language_tags_are_normalised_to_two_letters() {
        assert_eq!(normalize_language("eng").as_deref(), Some("en"));
        assert_eq!(normalize_language("fra").as_deref(), Some("fr"));
        assert_eq!(normalize_language("fre").as_deref(), Some("fr"));
        assert_eq!(normalize_language("en-US").as_deref(), Some("en"));
        assert_eq!(normalize_language("pt_BR").as_deref(), Some("pt"));
        assert_eq!(normalize_language("und"), None);
        assert_eq!(normalize_language(""), None);
        assert_eq!(normalize_language("tlh").as_deref(), Some("tlh"));
    }

    #[test]
    fn hls_media_playlist_lists_resolved_segments_and_end() {
        let body = "#EXTM3U\n#EXT-X-MAP:URI=\"init.mp4\"\n#EXTINF:2.0,\nseg0.m4s\n#EXTINF:2.0,\nhttp://cdn/x/seg1.m4s\n#EXT-X-ENDLIST\n";
        let m = parse_hls_media("http://host/a/v.m3u8", body);
        let uris: Vec<&str> = m.parts.iter().map(|p| p.uri.as_str()).collect();
        assert_eq!(
            uris,
            vec![
                "http://host/a/init.mp4",
                "http://host/a/seg0.m4s",
                "http://cdn/x/seg1.m4s"
            ]
        );
        assert!(m.parts[0].is_init);
        assert_eq!(m.segment_count(), 2);
        assert!(m.ended);
    }

    #[test]
    fn hls_map_changes_stay_in_segment_order() {
        let body = "#EXTM3U\n#EXT-X-MAP:URI=\"a.mp4\"\n#EXTINF:2,\ns0.m4s\n#EXTINF:2,\ns1.m4s\n#EXT-X-DISCONTINUITY\n#EXT-X-MAP:URI=\"b.mp4\"\n#EXTINF:2,\ns2.m4s\n#EXT-X-ENDLIST\n";
        let m = parse_hls_media("http://h/v.m3u8", body);
        let order: Vec<&str> = m
            .parts
            .iter()
            .map(|p| p.uri.rsplit('/').next().unwrap())
            .collect();
        assert_eq!(order, vec!["a.mp4", "s0.m4s", "s1.m4s", "b.mp4", "s2.m4s"]);
    }

    #[test]
    fn hls_byte_ranges_resolve_implicit_offsets() {
        let body = "#EXTM3U\n#EXT-X-BYTERANGE:100@0\n#EXTINF:2,\nf.ts\n#EXT-X-BYTERANGE:50\n#EXTINF:2,\nf.ts\n#EXTINF:2,\ng.ts\n#EXT-X-ENDLIST\n";
        let m = parse_hls_media("http://h/v.m3u8", body);
        assert_eq!(m.parts[0].range, Some((0, 100)));
        assert_eq!(m.parts[1].range, Some((100, 50)));
        assert_eq!(m.parts[2].range, None);
    }

    #[test]
    fn hls_key_method_is_reported_unless_none() {
        let aes =
            "#EXTM3U\n#EXT-X-KEY:METHOD=AES-128,URI=\"k\"\n#EXTINF:2,\ns.ts\n#EXT-X-ENDLIST\n";
        assert_eq!(
            parse_hls_media("http://h/v.m3u8", aes)
                .encryption
                .as_deref(),
            Some("AES-128")
        );
        let none = "#EXTM3U\n#EXT-X-KEY:METHOD=NONE\n#EXTINF:2,\ns.ts\n#EXT-X-ENDLIST\n";
        assert_eq!(parse_hls_media("http://h/v.m3u8", none).encryption, None);
    }

    #[test]
    fn hls_media_playlist_without_endlist_is_live() {
        let m = parse_hls_media("http://host/v.m3u8", "#EXTM3U\n#EXTINF:2,\ns.ts\n");
        assert!(!m.ended);
        assert_eq!(m.segment_count(), 1);
        assert!(m.parts.iter().all(|p| !p.is_init));
    }

    #[test]
    fn hls_without_variants_is_empty() {
        assert!(parse_hls_master("#EXTM3U\n#EXTINF:4,\nseg.ts\n").is_empty());
    }

    #[test]
    fn dash_manifest_lists_video_representations_only() {
        let mpd = r#"<MPD><Period>
<AdaptationSet mimeType="video/mp4">
<Representation id="v1" bandwidth="1000000" width="854" height="480" codecs="avc1.4d401f"/>
<Representation id="v2" bandwidth="4000000" width="1920" height="1080" codecs="avc1.640028"/>
</AdaptationSet>
<AdaptationSet mimeType="audio/mp4">
<Representation id="a1" bandwidth="128000" codecs="mp4a.40.2"/>
</AdaptationSet></Period></MPD>"#;
        let v = parse_dash_manifest(mpd);
        assert_eq!(v.len(), 2);
        assert_eq!(v[0].height, Some(1080));
        assert_eq!(v[1].bitrate, 1_000_000);
    }

    #[test]
    fn variants_pick_parser_by_extension() {
        assert_eq!(parse_variants("http://x/a.m3u8?t=1", MASTER).len(), 3);
        assert!(parse_variants("http://x/a.mpd", MASTER).is_empty());
        assert!(is_adaptive_url("http://x/master.m3u8?api_key=1"));
        assert!(!is_adaptive_url("http://x/movie.mkv"));
    }

    #[test]
    fn aspect_modes_place_video() {
        let fit = fit_rect(1920, 800, 1.0, 1920.0, 1080.0, AspectMode::Fit);
        assert_eq!(fit.width, 1920.0);
        assert!((fit.height - 800.0).abs() < 0.5);
        assert!((fit.y - 140.0).abs() < 0.5);

        let fill = fit_rect(1920, 800, 1.0, 1920.0, 1080.0, AspectMode::Fill);
        assert_eq!(fill.height, 1080.0);
        assert!(fill.width > 1920.0);
        assert!(fill.x < 0.0);

        let stretch = fit_rect(1920, 800, 1.0, 1280.0, 1024.0, AspectMode::Stretch);
        assert_eq!(
            (stretch.x, stretch.width, stretch.height),
            (0.0, 1280.0, 1024.0)
        );

        let pillar = fit_rect(720, 480, 1.0, 1920.0, 1080.0, AspectMode::Fit);
        assert_eq!(pillar.height, 1080.0);
        assert!(pillar.x > 0.0);
    }

    #[test]
    fn pixel_aspect_widens_anamorphic_video() {
        let r = fit_rect(720, 480, 1.2, 1000.0, 1000.0, AspectMode::Fit);
        assert!((r.width - 1000.0).abs() < 0.01);
        assert!((r.height - 1000.0 * 480.0 / (720.0 * 1.2)).abs() < 0.5);
    }

    #[test]
    fn fill_crops_texture_instead_of_leaving_the_viewport() {
        let (rect, crop) = place_video(1920, 800, 1.0, 1920.0, 1080.0, AspectMode::Fill);
        assert_eq!(
            (rect.x, rect.y, rect.width, rect.height),
            (0.0, 0.0, 1920.0, 1080.0)
        );
        assert!((crop[0] - (1920.0 / 1080.0) / 2.4).abs() < 1e-4, "{crop:?}");
        assert!(crop[0] < 1.0 && (crop[1] - 1.0).abs() < 1e-6);
        assert!((crop[2] - (1.0 - crop[0]) / 2.0).abs() < 1e-6);

        let (rect, crop) = place_video(1920, 800, 1.0, 1920.0, 1080.0, AspectMode::Fit);
        assert!(rect.y > 0.0);
        assert_eq!(crop, [1.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn speed_range_is_enforced() {
        assert_eq!(validate_speed(2.0), Ok(2.0));
        assert_eq!(validate_speed(0.25), Ok(0.25));
        assert_eq!(validate_speed(4.0), Ok(4.0));
        assert!(validate_speed(0.0).is_err());
        assert!(validate_speed(4.5).is_err());
        assert!(validate_speed(f32::NAN).is_err());
        assert!(validate_speed(f32::INFINITY).is_err());
    }

    #[test]
    fn aspect_cycles() {
        assert_eq!(AspectMode::Fit.next().next().next(), AspectMode::Fit);
    }

    #[test]
    fn subtitle_title_flags() {
        assert_eq!(subtitle_flags_from_title("English Forced"), (true, false));
        assert_eq!(subtitle_flags_from_title("English SDH"), (false, true));
        assert_eq!(subtitle_flags_from_title("English"), (false, false));
    }

    #[test]
    fn markup_is_stripped() {
        assert_eq!(strip_markup("<i>Hello</i> &amp; bye"), "Hello & bye");
        assert_eq!(strip_markup("<span foreground=\"#fff\">x</span>"), "x");
    }

    #[test]
    fn ending_a_cue_shortens_only_the_open_cue_of_that_stream() {
        let h = MediaInfoHandle::new();
        let cue = |s: u64, e: u64, t: &str, stream: &str| EmbeddedCue {
            start: Duration::from_secs(s),
            end: Duration::from_secs(e),
            text: t.into(),
            stream: Some(stream.into()),
        };
        h.push_cue(cue(1, 9, "one", "a"));
        h.push_cue(cue(1, 9, "other", "b"));
        h.end_cues_at(Duration::from_secs(3), Some("a"));
        assert_eq!(
            h.cue_at(Duration::from_secs(2)).as_deref(),
            Some("one\nother")
        );
        assert_eq!(h.cue_at(Duration::from_secs(4)).as_deref(), Some("other"));
        h.end_cues_at(Duration::from_secs(1), Some("b"));
        assert_eq!(h.cue_at(Duration::from_secs(4)).as_deref(), Some("other"));
    }

    #[test]
    fn cue_store_returns_active_cues_and_dedupes() {
        let h = MediaInfoHandle::new();
        let cue = |s: u64, e: u64, t: &str| EmbeddedCue {
            start: Duration::from_secs(s),
            end: Duration::from_secs(e),
            text: t.into(),
            stream: None,
        };
        h.push_cue(cue(1, 3, "one"));
        h.push_cue(cue(1, 3, "one"));
        h.push_cue(cue(2, 4, "two"));
        assert_eq!(h.cue_at(Duration::from_millis(500)), None);
        assert_eq!(
            h.cue_at(Duration::from_millis(1500)).as_deref(),
            Some("one")
        );
        assert_eq!(
            h.cue_at(Duration::from_millis(2500)).as_deref(),
            Some("one\ntwo")
        );
        assert_eq!(h.cue_at(Duration::from_secs(4)), None);
        h.clear_cues();
        assert_eq!(h.cue_at(Duration::from_millis(2500)), None);
    }

    #[test]
    fn cues_of_unselected_streams_are_hidden() {
        let h = MediaInfoHandle::new();
        let track = |index: u32, id: &str| SubtitleTrackInfo {
            index,
            id: id.into(),
            language: None,
            title: None,
            codec: None,
            kind: SubtitleKind::Text,
            forced: false,
            sdh: false,
            default: false,
        };
        h.update(|m| {
            m.subtitle_tracks = vec![track(0, "a"), track(1, "b")];
            m.selected_subtitle = Some(1);
        });
        let cue = |stream: &str, text: &str| EmbeddedCue {
            start: Duration::ZERO,
            end: Duration::from_secs(5),
            text: text.into(),
            stream: Some(stream.into()),
        };
        h.push_cue(cue("a", "hello"));
        h.push_cue(cue("b", "bonjour"));
        assert_eq!(h.cue_at(Duration::from_secs(1)).as_deref(), Some("bonjour"));
        h.update(|m| m.selected_subtitle = Some(0));
        assert_eq!(h.cue_at(Duration::from_secs(1)).as_deref(), Some("hello"));
    }
}
