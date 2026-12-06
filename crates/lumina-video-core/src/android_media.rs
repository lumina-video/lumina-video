use std::sync::atomic::{AtomicI64, Ordering};
use std::time::Duration;

use crate::media_info::{
    finish_variants, strip_markup, subtitle_flags_from_title, AudioTrack, Chapter, EmbeddedCue,
    MediaInfoHandle, SubtitleKind, SubtitleTrackInfo, Variant,
};
use crate::video::VideoError;

pub const MIN_SPEED: f32 = 0.25;
pub const MAX_SPEED: f32 = 4.0;
const OPEN_ENDED_CUE: Duration = Duration::from_secs(6 * 3600);

fn unescape(field: &str) -> String {
    let mut out = String::with_capacity(field.len());
    let mut chars = field.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('t') => out.push('\t'),
            Some('n') => out.push('\n'),
            Some(other) => out.push(other),
            None => out.push('\\'),
        }
    }
    out
}

struct Fields<'a>(Vec<&'a str>);

impl Fields<'_> {
    fn text(&self, i: usize) -> Option<String> {
        self.0.get(i).filter(|s| !s.is_empty()).map(|s| unescape(s))
    }

    fn num<T: std::str::FromStr>(&self, i: usize) -> Option<T> {
        self.0.get(i).and_then(|s| s.parse().ok())
    }

    fn flag(&self, i: usize) -> bool {
        self.0.get(i).map(|s| *s == "1").unwrap_or(false)
    }
}

pub fn validate_speed(speed: f32) -> Result<f32, VideoError> {
    if !(MIN_SPEED..=MAX_SPEED).contains(&speed) {
        return Err(VideoError::Generic(format!("speed {speed} out of range")));
    }
    Ok(speed)
}

pub fn apply_speed(media: &MediaInfoHandle, speed: f32) {
    if validate_speed(speed).is_ok() {
        media.update(|m| m.speed = speed);
    }
}

pub fn apply_media_payload(media: &MediaInfoHandle, payload: &str) -> Option<i64> {
    let mut generation = None;
    let mut audio = Vec::new();
    let mut subtitles = Vec::new();
    let mut chapters = Vec::new();
    let mut variants = Vec::new();
    let mut selected_audio = None;
    let mut selected_subtitle = None;
    let mut pinned: Option<(u64, u32, u32)> = None;
    let mut has_selection_state = false;
    for line in payload.lines() {
        let fields = Fields(line.split('\t').collect());
        match fields.0.first().copied() {
            Some("A") => {
                let index = fields.num::<u32>(1).unwrap_or(audio.len() as u32);
                if fields.flag(10) {
                    selected_audio = Some(index);
                }
                audio.push(AudioTrack {
                    index,
                    id: fields.text(2).unwrap_or_else(|| index.to_string()),
                    language: fields.text(3),
                    title: fields.text(4),
                    codec: fields.text(5),
                    channels: fields.num(6),
                    sample_rate: fields.num(7),
                    bitrate: fields.num(8),
                    default: fields.flag(9),
                });
            }
            Some("S") => {
                let index = fields.num::<u32>(1).unwrap_or(subtitles.len() as u32);
                let title = fields.text(4);
                let (title_forced, title_sdh) =
                    subtitle_flags_from_title(title.as_deref().unwrap_or(""));
                if fields.flag(10) {
                    selected_subtitle = Some(index);
                }
                subtitles.push(SubtitleTrackInfo {
                    index,
                    id: fields.text(2).unwrap_or_else(|| index.to_string()),
                    language: fields.text(3),
                    title,
                    codec: fields.text(5),
                    kind: if fields.flag(6) {
                        SubtitleKind::Bitmap
                    } else {
                        SubtitleKind::Text
                    },
                    forced: fields.flag(7) || title_forced,
                    sdh: fields.flag(8) || title_sdh,
                    default: fields.flag(9),
                });
            }
            Some("C") => {
                let Some(start) = fields.num::<u64>(1) else {
                    continue;
                };
                let end = fields.num::<u64>(2).filter(|e| *e > start);
                chapters.push(Chapter {
                    start: Duration::from_millis(start),
                    end: end.map(Duration::from_millis),
                    title: fields.text(3),
                });
            }
            Some("V") => {
                let bitrate = fields.num::<u64>(1).unwrap_or(0);
                if bitrate == 0 {
                    continue;
                }
                variants.push(Variant {
                    index: 0,
                    bitrate,
                    width: fields.num::<u32>(2).filter(|w| *w > 0),
                    height: fields.num::<u32>(3).filter(|h| *h > 0),
                    codecs: fields.text(4),
                });
            }
            Some("G") => {
                generation = fields.num::<i64>(1);
            }
            Some("X") => {
                has_selection_state = true;
                pinned = fields.num::<u64>(1).map(|bitrate| {
                    (
                        bitrate,
                        fields.num::<u32>(2).unwrap_or(0),
                        fields.num::<u32>(3).unwrap_or(0),
                    )
                });
            }
            _ => {}
        }
    }
    chapters.sort_by_key(|c| c.start);
    let variants = finish_variants(variants);
    media.update(|m| {
        m.audio_tracks = audio;
        m.subtitle_tracks = subtitles;
        m.selected_audio = selected_audio;
        m.selected_subtitle = selected_subtitle;
        if !chapters.is_empty() {
            m.chapters = chapters;
        }
        if !variants.is_empty() {
            m.variants = variants;
        }
        if has_selection_state {
            m.selected_variant = pinned.and_then(|(bitrate, width, height)| {
                m.variants
                    .iter()
                    .find(|v| {
                        v.bitrate == bitrate
                            && v.width.unwrap_or(0) == width
                            && v.height.unwrap_or(0) == height
                    })
                    .map(|v| v.index)
            });
        }
    });
    generation
}

pub fn push_cue_event(media: &MediaInfoHandle, stream: Option<&str>, start_ms: i64, text: &str) {
    let start = Duration::from_millis(start_ms.max(0) as u64);
    let text = strip_markup(text);
    media.end_cues_at(stream, start);
    if text.is_empty() {
        return;
    }
    media.push_cue(EmbeddedCue {
        start,
        end: start + OPEN_ENDED_CUE,
        text,
        stream: stream.map(str::to_string),
    });
}

pub fn variant_constraint(
    media: &MediaInfoHandle,
    index: Option<u32>,
) -> Result<Option<Variant>, VideoError> {
    match index {
        None => Ok(None),
        Some(i) => media
            .snapshot()
            .variants
            .into_iter()
            .find(|v| v.index == i)
            .map(Some)
            .ok_or_else(|| VideoError::Generic(format!("no variant {i}"))),
    }
}

pub fn checked_selection(
    generation: &AtomicI64,
    validate: impl FnOnce() -> Result<(), VideoError>,
) -> Result<i64, VideoError> {
    let before = generation.load(Ordering::Acquire);
    validate()?;
    let after = generation.load(Ordering::Acquire);
    if before != after {
        return Err(VideoError::Generic(
            "track list changed during selection, retry".into(),
        ));
    }
    Ok(after)
}

pub fn publish_media_payload(media: &MediaInfoHandle, generation: &AtomicI64, payload: &str) {
    if let Some(next) = apply_media_payload(media, payload) {
        generation.store(next, Ordering::Release);
    }
}

pub fn check_audio_index(media: &MediaInfoHandle, index: u32) -> Result<(), VideoError> {
    media
        .snapshot()
        .audio_tracks
        .iter()
        .any(|t| t.index == index)
        .then_some(())
        .ok_or_else(|| VideoError::Generic(format!("no audio track {index}")))
}

pub fn check_subtitle_index(media: &MediaInfoHandle, index: u32) -> Result<(), VideoError> {
    let info = media
        .snapshot()
        .subtitle_tracks
        .into_iter()
        .find(|t| t.index == index)
        .ok_or_else(|| VideoError::Generic(format!("no subtitle track {index}")))?;
    if info.kind == SubtitleKind::Bitmap {
        return Err(VideoError::UnsupportedFormat(
            "bitmap subtitles cannot be drawn as text".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAYLOAD: &str = "A\t0\t1:0\teng\tEnglish Stereo\tmp4a.40.2\t2\t48000\t128000\t1\t1\n\
A\t1\t1:1\tfra\tFrancais\tmp4a.40.2\t2\t48000\t\t0\t0\n\
S\t0\t2:0\teng\tEnglish\tapplication/x-subrip\t0\t0\t0\t0\t0\n\
S\t1\t2:1\tfra\tFrancais Forced\tapplication/x-subrip\t0\t0\t0\t0\t1\n\
S\t2\t2:2\t\t\tapplication/pgs\t1\t0\t0\t0\t0\n\
C\t4000\t8000\tMiddle\n\
C\t0\t4000\tOpening\n\
V\t800000\t640\t360\tavc1.4d401e\n\
V\t2800000\t1280\t720\t\n\
X\t\n";

    #[test]
    fn payload_lists_tracks_chapters_and_variants() {
        let media = MediaInfoHandle::new();
        apply_media_payload(&media, PAYLOAD);
        let info = media.snapshot();
        assert_eq!(info.audio_tracks.len(), 2);
        assert_eq!(info.audio_tracks[0].language.as_deref(), Some("eng"));
        assert_eq!(info.audio_tracks[0].channels, Some(2));
        assert_eq!(info.audio_tracks[1].bitrate, None);
        assert!(info.audio_tracks[0].default);
        assert_eq!(info.selected_audio, Some(0));
        assert_eq!(info.subtitle_tracks.len(), 3);
        assert!(info.subtitle_tracks[1].forced);
        assert_eq!(info.subtitle_tracks[2].kind, SubtitleKind::Bitmap);
        assert_eq!(info.selected_subtitle, Some(1));
        assert_eq!(info.chapters.len(), 2);
        assert_eq!(info.chapters[0].title.as_deref(), Some("Opening"));
        assert_eq!(info.chapters[1].end, Some(Duration::from_secs(8)));
        assert_eq!(info.variants.len(), 2);
        assert_eq!(info.variants[0].height, Some(720));
        assert_eq!(info.selected_variant, None);
    }

    #[test]
    fn pinned_bitrate_selects_matching_variant() {
        let media = MediaInfoHandle::new();
        apply_media_payload(&media, PAYLOAD);
        apply_media_payload(&media, "X\t800000\t640\t360\n");
        let info = media.snapshot();
        assert_eq!(info.selected_variant, Some(1));
        assert_eq!(info.variants.len(), 2);
    }

    #[test]
    fn later_payload_without_chapters_keeps_them() {
        let media = MediaInfoHandle::new();
        apply_media_payload(&media, PAYLOAD);
        apply_media_payload(&media, "A\t0\ta\t\t\t\t\t\t\t1\t1\n");
        let info = media.snapshot();
        assert_eq!(info.chapters.len(), 2);
        assert_eq!(info.audio_tracks.len(), 1);
        assert!(info.subtitle_tracks.is_empty());
    }

    #[test]
    fn escaped_fields_round_trip() {
        let media = MediaInfoHandle::new();
        apply_media_payload(&media, "A\t0\tx\t\ta\\tb\\nc\\\\d\t\t\t\t\t0\t1\n");
        assert_eq!(
            media.snapshot().audio_tracks[0].title.as_deref(),
            Some("a\tb\nc\\d")
        );
    }

    #[test]
    fn speed_rejects_bad_values_and_keeps_previous() {
        let media = MediaInfoHandle::new();
        apply_speed(&media, 2.0);
        for bad in [f32::NAN, f32::INFINITY, 0.0, 0.1, 8.0, -1.0] {
            assert!(validate_speed(bad).is_err());
            apply_speed(&media, bad);
        }
        assert_eq!(media.snapshot().speed, 2.0);
        assert!(validate_speed(0.25).is_ok());
        assert!(validate_speed(4.0).is_ok());
    }

    #[test]
    fn cues_open_then_close_on_empty_group() {
        let media = MediaInfoHandle::new();
        apply_media_payload(&media, PAYLOAD);
        push_cue_event(&media, Some("2:1"), 4000, "<i>Bonjour</i>");
        assert_eq!(
            media.cue_at(Duration::from_millis(5000)).as_deref(),
            Some("Bonjour")
        );
        push_cue_event(&media, Some("2:1"), 7000, "");
        assert_eq!(media.cue_at(Duration::from_millis(7500)), None);
        assert_eq!(
            media.cue_at(Duration::from_millis(6000)).as_deref(),
            Some("Bonjour")
        );
    }

    #[test]
    fn replayed_cue_after_seek_back_is_not_killed() {
        let media = MediaInfoHandle::new();
        push_cue_event(&media, None, 1000, "one");
        push_cue_event(&media, None, 3000, "");
        push_cue_event(&media, None, 1000, "one");
        assert_eq!(
            media.cue_at(Duration::from_millis(2000)).as_deref(),
            Some("one")
        );
        assert_eq!(media.cue_at(Duration::from_millis(3500)), None);
    }

    #[test]
    fn same_bitrate_variants_acknowledge_by_dimensions() {
        let media = MediaInfoHandle::new();
        let payload = "V\t800000\t1280\t720\t\nV\t800000\t640\t360\t\nV\t300000\t320\t180\t\n";
        apply_media_payload(&media, &format!("{payload}X\t\n"));
        let variants = media.snapshot().variants;
        assert_eq!(variants[0].height, Some(720));
        assert_eq!(variants[1].height, Some(360));
        apply_media_payload(&media, "X\t800000\t640\t360\n");
        assert_eq!(media.snapshot().selected_variant, Some(1));
        apply_media_payload(&media, "X\t800000\t1280\t720\n");
        assert_eq!(media.snapshot().selected_variant, Some(0));
        apply_media_payload(&media, "X\t\n");
        assert_eq!(media.snapshot().selected_variant, None);
    }

    #[test]
    fn selection_refused_when_track_list_changes_midway() {
        let media = MediaInfoHandle::new();
        let generation = AtomicI64::new(0);
        publish_media_payload(&media, &generation, "G\t3\nA\t0\t1:0\t\t\t\t\t\t\t1\t1\n");
        assert_eq!(
            checked_selection(&generation, || check_audio_index(&media, 0)).unwrap(),
            3
        );
        let raced = checked_selection(&generation, || {
            publish_media_payload(&media, &generation, "G\t4\nA\t0\t9:0\t\t\t\t\t\t\t1\t1\n");
            Ok(())
        });
        assert!(raced.is_err());
        assert_eq!(generation.load(Ordering::Acquire), 4);
        assert!(checked_selection(&generation, || check_audio_index(&media, 5)).is_err());
    }

    #[test]
    fn selection_checks_reject_unknown_and_bitmap() {
        let media = MediaInfoHandle::new();
        apply_media_payload(&media, PAYLOAD);
        assert!(check_audio_index(&media, 1).is_ok());
        assert!(check_audio_index(&media, 2).is_err());
        assert!(check_subtitle_index(&media, 0).is_ok());
        assert!(check_subtitle_index(&media, 2).is_err());
        assert!(check_subtitle_index(&media, 9).is_err());
        assert!(variant_constraint(&media, Some(5)).is_err());
        assert!(variant_constraint(&media, None).unwrap().is_none());
        assert_eq!(
            variant_constraint(&media, Some(0))
                .unwrap()
                .unwrap()
                .bitrate,
            2_800_000
        );
    }
}
