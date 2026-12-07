use std::time::Duration;

use dispatch2::{DispatchQueue, DispatchRetained};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::{define_class, msg_send, AllocAnyThread, DefinedClass};
use objc2_av_foundation::{
    AVAsset, AVMediaCharacteristicAudible, AVMediaCharacteristicContainsOnlyForcedSubtitles,
    AVMediaCharacteristicDescribesMusicAndSoundForAccessibility, AVMediaCharacteristicLegible,
    AVMediaCharacteristicTranscribesSpokenDialogForAccessibility, AVMediaSelectionGroup,
    AVMediaSelectionOption, AVMediaTypeAudio, AVMetadataCommonKeyTitle, AVPlayerItem,
    AVPlayerItemLegibleOutput, AVPlayerItemLegibleOutputPushDelegate,
    AVPlayerItemOutputPushDelegate,
};
use objc2_core_media::{
    CMAudioFormatDescriptionGetStreamBasicDescription, CMFormatDescription, CMTime,
};
use objc2_foundation::{NSArray, NSAttributedString, NSLocale, NSObject, NSObjectProtocol};

use crate::media_info::{
    subtitle_flags_from_title, AudioTrack, Chapter, EmbeddedCue, MediaInfoHandle, SubtitleKind,
    SubtitleTrackInfo,
};
use crate::video::VideoError;

const OPEN_CUE_LIFETIME: Duration = Duration::from_secs(60);
const BITMAP_SUBTYPES: [&str; 1] = ["subp"];

pub fn fourcc_codec(code: u32) -> String {
    let bytes = code.to_be_bytes();
    let text: String = bytes
        .iter()
        .map(|b| {
            if b.is_ascii_graphic() || *b == b' ' {
                *b as char
            } else {
                '?'
            }
        })
        .collect();
    text.trim().to_string()
}

pub fn is_bitmap_subtype(codec: &str) -> bool {
    BITMAP_SUBTYPES.contains(&codec)
}

fn duration_of(time: CMTime) -> Option<Duration> {
    crate::macos_video::cmtime_to_duration(time)
}

pub fn join_cue_text(parts: impl Iterator<Item = String>) -> String {
    parts
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LanguageKey(pub Option<String>);

pub fn pair_unique_by_language(
    options: &[LanguageKey],
    tracks: &[LanguageKey],
) -> Vec<Option<usize>> {
    options
        .iter()
        .map(|option| {
            let same_option = options.iter().filter(|o| *o == option).count();
            let mut matching = tracks.iter().enumerate().filter(|(_, t)| *t == option);
            let first = matching.next();
            match (same_option, first, matching.next()) {
                (1, Some((i, _)), None) => Some(i),
                _ => None,
            }
        })
        .collect()
}

struct LegibleIvars {
    media: MediaInfoHandle,
}

define_class!(
    #[unsafe(super(NSObject))]
    #[name = "LuminaLegibleOutputDelegate"]
    #[ivars = LegibleIvars]
    struct LegibleDelegate;

    unsafe impl NSObjectProtocol for LegibleDelegate {}

    unsafe impl AVPlayerItemOutputPushDelegate for LegibleDelegate {}

    unsafe impl AVPlayerItemLegibleOutputPushDelegate for LegibleDelegate {
        #[unsafe(method(legibleOutput:didOutputAttributedStrings:nativeSampleBuffers:forItemTime:))]
        fn did_output(
            &self,
            _output: &AVPlayerItemLegibleOutput,
            strings: &NSArray<NSAttributedString>,
            _native: &NSArray,
            item_time: CMTime,
        ) {
            let Some(start) = duration_of(item_time) else {
                return;
            };
            let media = &self.ivars().media;
            let snapshot = media.snapshot();
            let stream = snapshot
                .selected_subtitle
                .and_then(|i| snapshot.subtitle_tracks.iter().find(|t| t.index == i))
                .map(|t| t.id.clone());
            media.end_cues_at(start, stream.as_deref());
            let text = join_cue_text(strings.iter().map(|s| s.string().to_string()));
            if text.is_empty() {
                return;
            }
            media.push_cue(EmbeddedCue {
                start,
                end: start + OPEN_CUE_LIFETIME,
                text,
                stream,
            });
        }
    }
);

impl LegibleDelegate {
    fn new(media: MediaInfoHandle) -> Retained<Self> {
        let this = Self::alloc().set_ivars(LegibleIvars { media });
        unsafe { msg_send![super(this), init] }
    }
}

struct Group {
    group: Retained<AVMediaSelectionGroup>,
    options: Vec<Retained<AVMediaSelectionOption>>,
}

impl Group {
    fn load(asset: &AVAsset, characteristic: &objc2_foundation::NSString) -> Option<Self> {
        #[allow(deprecated)]
        let group = unsafe { asset.mediaSelectionGroupForMediaCharacteristic(characteristic) }?;
        let options = unsafe { group.options() }.to_vec();
        Some(Self { group, options })
    }

    fn position(&self, option: &AVMediaSelectionOption) -> Option<usize> {
        self.options.iter().position(|o| o.isEqual(Some(option)))
    }

    fn selected_index(&self, item: &AVPlayerItem) -> Option<usize> {
        let selected = unsafe {
            item.currentMediaSelection()
                .selectedMediaOptionInMediaSelectionGroup(&self.group)
        }?;
        self.position(&selected)
    }
}

pub struct AppleMediaTracker {
    media: MediaInfoHandle,
    audio: Option<Group>,
    subtitle: Option<Group>,
    legible_output: Option<Retained<AVPlayerItemLegibleOutput>>,
    legible_delegate: Option<Retained<LegibleDelegate>>,
    legible_queue: Option<DispatchRetained<DispatchQueue>>,
}

fn option_codec(option: &AVMediaSelectionOption) -> Option<String> {
    let subtypes = unsafe { option.mediaSubTypes() };
    subtypes
        .iter()
        .next()
        .map(|n| fourcc_codec(n.unsignedIntValue()))
}

fn option_title(option: &AVMediaSelectionOption) -> Option<String> {
    let key = unsafe { AVMetadataCommonKeyTitle }?;
    let items = unsafe { option.commonMetadata() };
    let from_metadata = items.iter().find_map(|item| {
        let common = unsafe { item.commonKey() }?;
        if common.isEqual(Some(key)) {
            unsafe { item.stringValue() }.map(|s| s.to_string())
        } else {
            None
        }
    });
    from_metadata
        .filter(|t| !t.is_empty())
        .or_else(|| Some(unsafe { option.displayName() }.to_string()))
}

fn option_language(option: &AVMediaSelectionOption) -> Option<String> {
    unsafe { option.extendedLanguageTag() }
        .map(|t| t.to_string())
        .filter(|t| !t.is_empty() && t != "und")
}

fn has_characteristic(
    option: &AVMediaSelectionOption,
    characteristic: Option<&'static objc2_foundation::NSString>,
) -> bool {
    characteristic
        .map(|c| unsafe { option.hasMediaCharacteristic(c) })
        .unwrap_or(false)
}

#[derive(Default, Clone)]
struct AudioDetails {
    language: Option<String>,
    channels: Option<u32>,
    sample_rate: Option<u32>,
    bitrate: Option<u32>,
}

fn audio_details(asset: &AVAsset) -> Vec<AudioDetails> {
    let Some(media_type) = (unsafe { AVMediaTypeAudio }) else {
        return Vec::new();
    };
    #[allow(deprecated)]
    let tracks = unsafe { asset.tracksWithMediaType(media_type) };
    tracks
        .iter()
        .map(|track| {
            let bitrate = unsafe { track.estimatedDataRate() };
            let mut details = AudioDetails {
                language: unsafe { track.extendedLanguageTag() }
                    .map(|t| t.to_string())
                    .or_else(|| {
                        unsafe { track.languageCode() }.map(|c| {
                            NSLocale::canonicalLanguageIdentifierFromString(&c).to_string()
                        })
                    })
                    .filter(|t| !t.is_empty() && t != "und"),
                bitrate: (bitrate > 0.0).then_some(bitrate as u32),
                ..Default::default()
            };
            let descriptions = unsafe { track.formatDescriptions() };
            if let Some(first) = descriptions.firstObject() {
                let description =
                    unsafe { &*(Retained::as_ptr(&first) as *const CMFormatDescription) };
                let asbd =
                    unsafe { CMAudioFormatDescriptionGetStreamBasicDescription(description) };
                if let Some(asbd) = unsafe { asbd.as_ref() } {
                    details.channels =
                        (asbd.mChannelsPerFrame > 0).then_some(asbd.mChannelsPerFrame);
                    details.sample_rate =
                        (asbd.mSampleRate > 0.0).then_some(asbd.mSampleRate as u32);
                }
            }
            details
        })
        .collect()
}

fn load_chapters(asset: &AVAsset) -> Vec<Chapter> {
    let locales = unsafe { asset.availableChapterLocales() };
    let Some(first_locale) = locales.firstObject() else {
        return Vec::new();
    };
    let preferred = NSLocale::preferredLanguages();
    #[allow(deprecated)]
    let mut groups =
        unsafe { asset.chapterMetadataGroupsBestMatchingPreferredLanguages(&preferred) };
    if groups.is_empty() {
        #[allow(deprecated)]
        {
            groups = unsafe {
                asset.chapterMetadataGroupsWithTitleLocale_containingItemsWithCommonKeys(
                    &first_locale,
                    None,
                )
            };
        }
    }
    let mut chapters: Vec<Chapter> = groups
        .iter()
        .filter_map(|group| {
            let range = unsafe { group.timeRange() };
            let start = duration_of(range.start)?;
            let end = duration_of(range.duration)
                .filter(|d| !d.is_zero())
                .map(|d| start + d);
            let title = unsafe { group.items() }
                .iter()
                .find_map(|item| unsafe { item.stringValue() })
                .map(|s| s.to_string())
                .filter(|s| !s.is_empty());
            Some(Chapter { start, end, title })
        })
        .collect();
    chapters.sort_by_key(|c| c.start);
    chapters
}

impl AppleMediaTracker {
    pub fn new(media: MediaInfoHandle, item: &AVPlayerItem) -> Self {
        let mut tracker = Self {
            media,
            audio: None,
            subtitle: None,
            legible_output: None,
            legible_delegate: None,
            legible_queue: None,
        };
        tracker.attach_legible_output(item);
        tracker
    }

    pub fn handle(&self) -> &MediaInfoHandle {
        &self.media
    }

    pub fn load(&mut self, item: &AVPlayerItem) {
        let asset = unsafe { item.asset() };
        self.audio = unsafe { AVMediaCharacteristicAudible }
            .and_then(|c| Group::load(&asset, c))
            .filter(|g| !g.options.is_empty());
        self.subtitle = unsafe { AVMediaCharacteristicLegible }
            .and_then(|c| Group::load(&asset, c))
            .filter(|g| !g.options.is_empty());

        let details = audio_details(&asset);
        let audio_tracks = self.audio_tracks(&details);
        let selected_audio = self
            .audio
            .as_ref()
            .and_then(|g| g.selected_index(item))
            .or_else(|| (!audio_tracks.is_empty()).then_some(0))
            .map(|i| i as u32);

        let subtitle_tracks = self.subtitle_tracks();
        let chapters = load_chapters(&asset);

        self.media.update(|m| {
            m.audio_tracks = audio_tracks;
            m.subtitle_tracks = subtitle_tracks;
            m.chapters = chapters;
            m.selected_audio = selected_audio;
            m.selected_subtitle = None;
        });
    }

    fn audio_tracks(&self, details: &[AudioDetails]) -> Vec<AudioTrack> {
        let Some(group) = &self.audio else {
            return Vec::new();
        };
        let default = unsafe { group.group.defaultOption() };
        let option_keys: Vec<LanguageKey> = group
            .options
            .iter()
            .map(|o| LanguageKey(option_language(o)))
            .collect();
        let track_keys: Vec<LanguageKey> = details
            .iter()
            .map(|d| LanguageKey(d.language.clone()))
            .collect();
        let pairing = pair_unique_by_language(&option_keys, &track_keys);
        group
            .options
            .iter()
            .enumerate()
            .map(|(i, option)| {
                let d = pairing
                    .get(i)
                    .copied()
                    .flatten()
                    .and_then(|t| details.get(t).cloned())
                    .unwrap_or_default();
                AudioTrack {
                    index: i as u32,
                    id: format!("audio-{i}"),
                    language: option_language(option),
                    title: option_title(option),
                    codec: option_codec(option),
                    channels: d.channels,
                    sample_rate: d.sample_rate,
                    bitrate: d.bitrate,
                    default: default
                        .as_ref()
                        .map(|o| o.isEqual(Some(option)))
                        .unwrap_or(i == 0),
                    unavailable: None,
                }
            })
            .collect()
    }

    fn subtitle_tracks(&self) -> Vec<SubtitleTrackInfo> {
        let Some(group) = &self.subtitle else {
            return Vec::new();
        };
        let default = unsafe { group.group.defaultOption() };
        group
            .options
            .iter()
            .enumerate()
            .map(|(i, option)| {
                let title = option_title(option);
                let codec = option_codec(option);
                let (title_forced, title_sdh) =
                    subtitle_flags_from_title(title.as_deref().unwrap_or(""));
                let bitmap = codec.as_deref().map(is_bitmap_subtype).unwrap_or(false);
                SubtitleTrackInfo {
                    index: i as u32,
                    id: format!("subtitle-{i}"),
                    language: option_language(option),
                    title,
                    codec,
                    kind: if bitmap {
                        SubtitleKind::Bitmap
                    } else {
                        SubtitleKind::Text
                    },
                    forced: title_forced
                        || has_characteristic(option, unsafe {
                            AVMediaCharacteristicContainsOnlyForcedSubtitles
                        }),
                    sdh: title_sdh
                        || has_characteristic(option, unsafe {
                            AVMediaCharacteristicTranscribesSpokenDialogForAccessibility
                        })
                        || has_characteristic(option, unsafe {
                            AVMediaCharacteristicDescribesMusicAndSoundForAccessibility
                        }),
                    default: default
                        .as_ref()
                        .map(|o| o.isEqual(Some(option)))
                        .unwrap_or(false),
                }
            })
            .collect()
    }

    fn attach_legible_output(&mut self, item: &AVPlayerItem) {
        if self.legible_output.is_some() {
            return;
        }
        let output = unsafe { AVPlayerItemLegibleOutput::init(AVPlayerItemLegibleOutput::alloc()) };
        let delegate = LegibleDelegate::new(self.media.clone());
        let queue = DispatchQueue::new("lumina.legible", None);
        unsafe {
            let proto = ProtocolObject::from_ref(&*delegate);
            output.setSuppressesPlayerRendering(true);
            output.setDelegate_queue(Some(proto), Some(&queue));
            item.addOutput(&output);
        }
        self.legible_output = Some(output);
        self.legible_delegate = Some(delegate);
        self.legible_queue = Some(queue);
    }

    pub fn select_audio(&self, item: &AVPlayerItem, index: u32) -> Result<(), VideoError> {
        let group = self
            .audio
            .as_ref()
            .ok_or_else(|| VideoError::Generic(format!("no audio track {index}")))?;
        let option = group
            .options
            .get(index as usize)
            .ok_or_else(|| VideoError::Generic(format!("no audio track {index}")))?;
        unsafe { item.selectMediaOption_inMediaSelectionGroup(Some(option), &group.group) };
        if group.selected_index(item) != Some(index as usize) {
            return Err(VideoError::Generic(format!(
                "player did not accept audio track {index}"
            )));
        }
        self.media.update(|m| m.selected_audio = Some(index));
        Ok(())
    }

    pub fn select_subtitle(
        &self,
        item: &AVPlayerItem,
        index: Option<u32>,
    ) -> Result<(), VideoError> {
        let group = self
            .subtitle
            .as_ref()
            .ok_or_else(|| VideoError::Generic("no subtitle tracks".to_string()))?;
        match index {
            None => {
                if !unsafe { group.group.allowsEmptySelection() } {
                    return Err(VideoError::UnsupportedFormat(
                        "subtitles cannot be turned off".to_string(),
                    ));
                }
                unsafe { item.selectMediaOption_inMediaSelectionGroup(None, &group.group) };
                if group.selected_index(item).is_some() {
                    return Err(VideoError::Generic(
                        "player did not turn subtitles off".to_string(),
                    ));
                }
            }
            Some(i) => {
                let info = self
                    .media
                    .snapshot()
                    .subtitle_tracks
                    .into_iter()
                    .find(|t| t.index == i)
                    .ok_or_else(|| VideoError::Generic(format!("no subtitle track {i}")))?;
                if info.kind == SubtitleKind::Bitmap {
                    return Err(VideoError::UnsupportedFormat(
                        "bitmap subtitles cannot be drawn as text".into(),
                    ));
                }
                let option = group
                    .options
                    .get(i as usize)
                    .ok_or_else(|| VideoError::Generic(format!("no subtitle track {i}")))?;
                unsafe { item.selectMediaOption_inMediaSelectionGroup(Some(option), &group.group) };
                if group.selected_index(item) != Some(i as usize) {
                    return Err(VideoError::Generic(format!(
                        "player did not accept subtitle track {i}"
                    )));
                }
            }
        }
        self.media.update(|m| m.selected_subtitle = index);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cue_text_keeps_literal_angle_brackets() {
        let text = join_cue_text(
            ["<door closes>", "Use <name> here", "  "]
                .into_iter()
                .map(String::from),
        );
        assert_eq!(text, "<door closes>\nUse <name> here");
    }

    #[test]
    fn audio_details_pair_only_by_unique_language() {
        let key = |l: &str| LanguageKey(Some(l.to_string()));
        let options = [key("en"), key("fr")];
        let tracks = [key("fr"), key("en")];
        assert_eq!(
            pair_unique_by_language(&options, &tracks),
            vec![Some(1), Some(0)]
        );
        let twin_options = [key("en"), key("en")];
        assert_eq!(
            pair_unique_by_language(&twin_options, &[key("en"), key("en")]),
            vec![None, None]
        );
        assert_eq!(
            pair_unique_by_language(&[key("de")], &[key("en")]),
            vec![None]
        );
    }

    #[test]
    fn fourcc_codes_become_codec_names() {
        assert_eq!(fourcc_codec(u32::from_be_bytes(*b"aac ")), "aac");
        assert_eq!(fourcc_codec(u32::from_be_bytes(*b"tx3g")), "tx3g");
        assert_eq!(fourcc_codec(0), "????".to_string());
    }

    #[test]
    fn only_vobsub_is_bitmap() {
        assert!(is_bitmap_subtype("subp"));
        assert!(!is_bitmap_subtype("tx3g"));
        assert!(!is_bitmap_subtype("c608"));
    }
}
