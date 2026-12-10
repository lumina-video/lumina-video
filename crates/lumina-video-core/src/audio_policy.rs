#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AudioCodec {
    Aac,
    Ac3,
    Eac3,
    Dts,
    DtsHd,
    TrueHd,
    Opus,
    Flac,
    Mp3,
    Vorbis,
    Pcm,
    Other,
}

impl AudioCodec {
    pub fn classify(text: &str) -> AudioCodec {
        let t = text.to_lowercase();
        let squeezed: String = t.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
        if squeezed.contains("truehd") || squeezed.contains("mlp") {
            AudioCodec::TrueHd
        } else if squeezed.contains("dtshd")
            || squeezed.contains("dtsma")
            || squeezed.contains("dtsx")
        {
            AudioCodec::DtsHd
        } else if squeezed.contains("eac3")
            || squeezed.contains("enhancedac3")
            || squeezed.contains("ddp")
        {
            AudioCodec::Eac3
        } else if squeezed.contains("ac3")
            || squeezed.contains("dolbydigital")
            || squeezed.contains("a52")
        {
            AudioCodec::Ac3
        } else if squeezed.contains("dts")
            || squeezed.contains("dca")
            || squeezed.contains("coherentacoustics")
        {
            AudioCodec::Dts
        } else if squeezed.contains("aac") || squeezed.contains("mpeg4audio") {
            AudioCodec::Aac
        } else if squeezed.contains("opus") {
            AudioCodec::Opus
        } else if squeezed.contains("flac") {
            AudioCodec::Flac
        } else if squeezed.contains("vorbis") {
            AudioCodec::Vorbis
        } else if squeezed.contains("mp3")
            || squeezed.contains("mpeglayer3")
            || squeezed.contains("mpeg1audio")
        {
            AudioCodec::Mp3
        } else if squeezed.contains("pcm") || squeezed.contains("rawaudio") {
            AudioCodec::Pcm
        } else {
            AudioCodec::Other
        }
    }

    pub fn is_bitstream(self) -> bool {
        matches!(
            self,
            AudioCodec::Ac3
                | AudioCodec::Eac3
                | AudioCodec::Dts
                | AudioCodec::DtsHd
                | AudioCodec::TrueHd
        )
    }

    pub fn display(self) -> &'static str {
        match self {
            AudioCodec::Aac => "AAC",
            AudioCodec::Ac3 => "Dolby Digital",
            AudioCodec::Eac3 => "Dolby Digital Plus",
            AudioCodec::Dts => "DTS",
            AudioCodec::DtsHd => "DTS-HD",
            AudioCodec::TrueHd => "TrueHD",
            AudioCodec::Opus => "Opus",
            AudioCodec::Flac => "FLAC",
            AudioCodec::Mp3 => "MP3",
            AudioCodec::Vorbis => "Vorbis",
            AudioCodec::Pcm => "PCM",
            AudioCodec::Other => "Audio",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SinkCaps {
    pub max_channels: u32,
    pub passthrough: Vec<AudioCodec>,
}

impl SinkCaps {
    pub fn pcm(max_channels: u32) -> SinkCaps {
        SinkCaps {
            max_channels: max_channels.max(1),
            passthrough: Vec::new(),
        }
    }

    pub fn accepts_bitstream(&self, codec: AudioCodec) -> bool {
        self.passthrough.contains(&codec)
    }

    fn limit(&self) -> u32 {
        self.max_channels.max(1)
    }

    pub fn output_channels(&self, source_channels: u32) -> u32 {
        source_channels.clamp(1, self.limit())
    }

    pub fn channel_mask_candidates(&self) -> Vec<u32> {
        let limit = self.limit();
        let mut out = vec![1, 2, 6, 8];
        out.retain(|c| *c <= limit);
        if !out.contains(&limit) && limit > 1 {
            out.push(limit);
        }
        out
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrackDesc {
    pub index: u32,
    pub codec: AudioCodec,
    pub channels: u32,
    pub language: Option<String>,
    pub default: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Playability {
    Playable { downmix: bool },
    Unavailable(String),
}

impl Playability {
    pub fn is_playable(&self) -> bool {
        matches!(self, Playability::Playable { .. })
    }
}

pub fn playability(
    track: &TrackDesc,
    sink: &SinkCaps,
    has_decoder: &dyn Fn(&TrackDesc) -> bool,
) -> Playability {
    let downmix = track.channels > sink.limit();
    let decodable = has_decoder(track);
    let as_is = !downmix && sink.accepts_bitstream(track.codec);
    if !decodable && !as_is {
        if track.codec == AudioCodec::Other {
            return Playability::Unavailable("The format is not recognised".into());
        }
        return Playability::Unavailable(format!(
            "No decoder for {} and the output does not take it as is",
            track.codec.display()
        ));
    }
    Playability::Playable { downmix }
}

fn language_matches(track: &TrackDesc, preferred: Option<&str>) -> bool {
    match (preferred, track.language.as_deref()) {
        (Some(p), Some(l)) => {
            let p = p.to_lowercase();
            let l = l.to_lowercase();
            l == p || l.starts_with(&p) || p.starts_with(&l)
        }
        _ => false,
    }
}

fn score(track: &TrackDesc, sink: &SinkCaps, preferred: Option<&str>, downmix: bool) -> i64 {
    let mut s = 0i64;
    if language_matches(track, preferred) {
        s += 10_000;
    }
    if !downmix {
        s += 2_000;
        s += i64::from(track.channels.min(sink.limit())) * 20;
    } else {
        s -= i64::from(track.channels.saturating_sub(sink.limit())) * 20;
    }
    if matches!(track.codec, AudioCodec::TrueHd | AudioCodec::DtsHd)
        && !sink.accepts_bitstream(track.codec)
    {
        s -= 300;
    }
    if track.default {
        s += 100;
    }
    s
}

pub fn rank_tracks(
    tracks: &[TrackDesc],
    sink: &SinkCaps,
    preferred_language: Option<&str>,
    has_decoder: &dyn Fn(&TrackDesc) -> bool,
) -> Vec<(u32, Playability)> {
    let mut rows: Vec<(i64, u32, Playability)> = tracks
        .iter()
        .map(|t| {
            let p = playability(t, sink, has_decoder);
            let down = matches!(p, Playability::Playable { downmix: true });
            let sc = if p.is_playable() {
                score(t, sink, preferred_language, down)
            } else {
                i64::MIN
            };
            (sc, t.index, p)
        })
        .collect();
    rows.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    rows.into_iter().map(|(_, i, p)| (i, p)).collect()
}

pub fn choose_track(
    tracks: &[TrackDesc],
    sink: &SinkCaps,
    preferred_language: Option<&str>,
    has_decoder: &dyn Fn(&TrackDesc) -> bool,
) -> Option<u32> {
    rank_tracks(tracks, sink, preferred_language, has_decoder)
        .into_iter()
        .find(|(_, p)| p.is_playable())
        .map(|(i, _)| i)
}

pub fn label_suffix(codec: AudioCodec, title: Option<&str>) -> Option<&'static str> {
    let atmos = title.is_some_and(|t| t.to_lowercase().contains("atmos"));
    (codec == AudioCodec::TrueHd && atmos).then_some("Atmos core")
}

pub fn sink_channel_choices(sink: &SinkCaps, source_channels: u32) -> Vec<u32> {
    let want = sink.output_channels(source_channels);
    let mut out = vec![want];
    for c in sink.channel_mask_candidates().into_iter().rev() {
        if c < want && !out.contains(&c) {
            out.push(c);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(index: u32, codec: AudioCodec, channels: u32, lang: &str, default: bool) -> TrackDesc {
        TrackDesc {
            index,
            codec,
            channels,
            language: Some(lang.into()),
            default,
        }
    }

    fn all_decoders(_: &TrackDesc) -> bool {
        true
    }

    fn lib() -> Vec<TrackDesc> {
        vec![
            t(0, AudioCodec::TrueHd, 8, "eng", true),
            t(1, AudioCodec::Ac3, 6, "eng", false),
            t(2, AudioCodec::Aac, 2, "eng", false),
        ]
    }

    #[test]
    fn stereo_sink_skips_the_first_truehd_track() {
        let pick = choose_track(&lib(), &SinkCaps::pcm(2), Some("eng"), &all_decoders);
        assert_eq!(pick, Some(2));
    }

    #[test]
    fn six_channel_sink_prefers_the_five_one_track() {
        let pick = choose_track(&lib(), &SinkCaps::pcm(6), Some("eng"), &all_decoders);
        assert_eq!(pick, Some(1));
    }

    #[test]
    fn a_sink_that_takes_truehd_as_is_may_pick_it_when_it_fits() {
        let sink = SinkCaps {
            max_channels: 8,
            passthrough: vec![AudioCodec::TrueHd],
        };
        let pick = choose_track(&lib(), &sink, Some("eng"), &all_decoders);
        assert_eq!(pick, Some(0));
    }

    #[test]
    fn only_truehd_present_is_picked_and_downmixed() {
        let tracks = vec![t(0, AudioCodec::TrueHd, 8, "eng", true)];
        let sink = SinkCaps::pcm(2);
        assert_eq!(choose_track(&tracks, &sink, None, &all_decoders), Some(0));
        assert_eq!(
            playability(&tracks[0], &sink, &all_decoders),
            Playability::Playable { downmix: true }
        );
        assert_eq!(sink_channel_choices(&sink, 8), vec![2, 1]);
    }

    #[test]
    fn language_beats_channel_count() {
        let tracks = vec![
            t(0, AudioCodec::Ac3, 6, "eng", true),
            t(1, AudioCodec::Aac, 2, "jpn", false),
        ];
        let pick = choose_track(&tracks, &SinkCaps::pcm(6), Some("jpn"), &all_decoders);
        assert_eq!(pick, Some(1));
    }

    #[test]
    fn tracks_without_a_decoder_or_passthrough_are_unavailable_and_never_chosen() {
        let no_truehd = |t: &TrackDesc| t.codec != AudioCodec::TrueHd;
        let tracks = vec![
            t(0, AudioCodec::TrueHd, 8, "eng", true),
            t(1, AudioCodec::Aac, 2, "eng", false),
        ];
        let ranked = rank_tracks(&tracks, &SinkCaps::pcm(2), Some("eng"), &no_truehd);
        assert_eq!(ranked[0].0, 1);
        assert!(matches!(ranked[1].1, Playability::Unavailable(_)));
        let only = vec![tracks[0].clone()];
        assert_eq!(
            choose_track(&only, &SinkCaps::pcm(2), None, &no_truehd),
            None
        );
    }

    #[test]
    fn a_sink_with_zero_channels_never_panics_or_asks_for_zero() {
        let sink = SinkCaps {
            max_channels: 0,
            passthrough: Vec::new(),
        };
        assert_eq!(sink.output_channels(6), 1);
        assert_eq!(sink_channel_choices(&sink, 6), vec![1]);
        assert!(sink.channel_mask_candidates().iter().all(|c| *c >= 1));
        let track = t(0, AudioCodec::Aac, 6, "eng", true);
        assert_eq!(
            playability(&track, &sink, &all_decoders),
            Playability::Playable { downmix: true }
        );
    }

    #[test]
    fn a_downmixed_track_that_the_sink_takes_as_a_bitstream_still_needs_a_decoder() {
        let sink = SinkCaps {
            max_channels: 2,
            passthrough: vec![AudioCodec::TrueHd],
        };
        let track = t(0, AudioCodec::TrueHd, 8, "eng", true);
        let none = |_: &TrackDesc| false;
        assert!(matches!(
            playability(&track, &sink, &none),
            Playability::Unavailable(_)
        ));
        let stereo = t(1, AudioCodec::TrueHd, 2, "eng", true);
        assert!(playability(&stereo, &sink, &none).is_playable());
    }

    #[test]
    fn a_track_with_no_display_category_plays_when_a_decoder_takes_it() {
        let track = t(0, AudioCodec::Other, 2, "eng", true);
        let sink = SinkCaps::pcm(2);
        let takes_other = |t: &TrackDesc| t.codec == AudioCodec::Other;
        assert!(playability(&track, &sink, &takes_other).is_playable());
        let none = |_: &TrackDesc| false;
        assert!(!playability(&track, &sink, &none).is_playable());
    }

    #[test]
    fn requested_sink_channels_never_exceed_what_the_sink_listed() {
        for max in [1u32, 2, 6, 8] {
            let sink = SinkCaps::pcm(max);
            for source in [1u32, 2, 6, 8, 12] {
                for c in sink_channel_choices(&sink, source) {
                    assert!(c <= max, "asked {c} from a {max} channel sink");
                }
            }
        }
        assert_eq!(sink_channel_choices(&SinkCaps::pcm(6), 8), vec![6, 2, 1]);
    }

    #[test]
    fn classify_names_from_tags_and_caps() {
        assert_eq!(AudioCodec::classify("Dolby TrueHD"), AudioCodec::TrueHd);
        assert_eq!(AudioCodec::classify("audio/x-true-hd"), AudioCodec::TrueHd);
        assert_eq!(
            AudioCodec::classify("E-AC-3 (Enhanced AC-3)"),
            AudioCodec::Eac3
        );
        assert_eq!(AudioCodec::classify("AC-3 (ATSC A/52)"), AudioCodec::Ac3);
        assert_eq!(AudioCodec::classify("DTS-HD MA"), AudioCodec::DtsHd);
        assert_eq!(
            AudioCodec::classify("DTS Coherent Acoustics"),
            AudioCodec::Dts
        );
        assert_eq!(AudioCodec::classify("MPEG-4 AAC audio"), AudioCodec::Aac);
        assert_eq!(AudioCodec::classify("Opus"), AudioCodec::Opus);
    }
}
