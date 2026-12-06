use std::sync::Arc;
use std::time::Duration;

use gstreamer as gst;
use gstreamer::prelude::*;
use gstreamer_app as gst_app;
use parking_lot::Mutex;

use crate::media_info::{
    strip_markup, subtitle_flags_from_title, AudioTrack, Chapter, EmbeddedCue, MediaInfoHandle,
    SubtitleKind, SubtitleTrackInfo,
};
use crate::video::VideoError;

#[derive(Debug, Clone)]
struct StreamEntry {
    id: String,
    kind: gst::StreamType,
    index: u32,
}

#[derive(Default)]
struct Selection {
    video: Option<String>,
    audio: Option<String>,
    subtitle: Option<String>,
}

pub struct MediaTracker {
    media: MediaInfoHandle,
    streams: Vec<StreamEntry>,
    selection: Selection,
    collection_seen: bool,
    collection: Option<gst::StreamCollection>,
    toc_pad: Option<gst::Pad>,
}

fn tag_string<'a, T: gst::tags::Tag<'a, TagType = &'a str>>(
    tags: &'a gst::TagList,
) -> Option<String> {
    tags.get::<T>().map(|v| v.get().to_string())
}

fn caps_u32(caps: &gst::Caps, field: &str) -> Option<u32> {
    caps.structure(0)
        .and_then(|s| s.get::<i32>(field).ok())
        .map(|v| v as u32)
}

fn collect_chapters(entry: &gst::TocEntry, out: &mut Vec<Chapter>) {
    if entry.entry_type() == gst::TocEntryType::Chapter {
        if let Some((start, stop)) = entry.start_stop_times() {
            let title = entry
                .tags()
                .and_then(|t| tag_string::<gst::tags::Title>(&t));
            out.push(Chapter {
                start: Duration::from_nanos(start.max(0) as u64),
                end: (stop > start).then(|| Duration::from_nanos(stop as u64)),
                title,
            });
        }
    }
    for sub in entry.sub_entries() {
        collect_chapters(&sub, out);
    }
}

impl MediaTracker {
    pub fn new(media: MediaInfoHandle) -> Self {
        Self {
            media,
            streams: Vec::new(),
            selection: Selection::default(),
            collection_seen: false,
            collection: None,
            toc_pad: None,
        }
    }

    pub fn set_toc_pad(&mut self, pad: Option<gst::Pad>) {
        self.toc_pad = pad;
    }

    pub fn refresh_chapters(&self) {
        if !self.media.snapshot().chapters.is_empty() {
            return;
        }
        let Some(event) = self
            .toc_pad
            .as_ref()
            .and_then(|p| p.sticky_event::<gst::event::Toc>(0))
        else {
            return;
        };
        let (toc, _) = event.toc();
        let mut chapters = Vec::new();
        for entry in toc.entries() {
            collect_chapters(&entry, &mut chapters);
        }
        chapters.sort_by_key(|c| c.start);
        if !chapters.is_empty() {
            self.media.update(|m| m.chapters = chapters);
        }
    }

    pub fn handle(&self) -> &MediaInfoHandle {
        &self.media
    }

    pub fn on_message(&mut self, pipeline: &gst::Pipeline, msg: &gst::Message) {
        self.refresh_chapters();
        match msg.view() {
            gst::MessageView::StreamCollection(c) => {
                let collection = c.stream_collection();
                self.collection = Some(collection.clone());
                self.on_collection(pipeline, &collection);
            }
            gst::MessageView::StreamsSelected(_)
            | gst::MessageView::StreamStart(_)
            | gst::MessageView::Tag(_)
            | gst::MessageView::AsyncDone(_) => {
                if let Some(collection) = self.collection.clone() {
                    self.on_collection(pipeline, &collection);
                }
            }
            gst::MessageView::Toc(t) => {
                let (toc, _) = t.toc();
                let mut chapters = Vec::new();
                for entry in toc.entries() {
                    collect_chapters(&entry, &mut chapters);
                }
                chapters.sort_by_key(|c| c.start);
                if !chapters.is_empty() {
                    self.media.update(|m| m.chapters = chapters);
                }
            }
            _ => {}
        }
    }

    fn on_collection(&mut self, _pipeline: &gst::Pipeline, collection: &gst::StreamCollection) {
        let mut streams = Vec::new();
        let mut audio = Vec::new();
        let mut subs = Vec::new();
        let (mut audio_n, mut sub_n) = (0u32, 0u32);
        let mut first_video: Option<String> = None;
        for stream in collection.iter() {
            let Some(id) = stream.stream_id().map(|s| s.to_string()) else {
                continue;
            };
            let kind = stream.stream_type();
            let tags = stream.tags();
            let caps = stream.caps();
            let language = tags
                .as_ref()
                .and_then(tag_string::<gst::tags::LanguageCode>);
            let title = tags.as_ref().and_then(tag_string::<gst::tags::Title>);
            if kind.contains(gst::StreamType::VIDEO) {
                if first_video.is_none() {
                    first_video = Some(id.clone());
                }
                streams.push(StreamEntry { id, kind, index: 0 });
            } else if kind.contains(gst::StreamType::AUDIO) {
                audio.push(AudioTrack {
                    index: audio_n,
                    id: id.clone(),
                    language,
                    title,
                    codec: tags.as_ref().and_then(tag_string::<gst::tags::AudioCodec>),
                    channels: caps.as_ref().and_then(|c| caps_u32(c, "channels")),
                    sample_rate: caps.as_ref().and_then(|c| caps_u32(c, "rate")),
                    bitrate: tags
                        .as_ref()
                        .and_then(|t| t.get::<gst::tags::Bitrate>().map(|v| v.get())),
                    default: audio_n == 0,
                    unavailable: None,
                });
                streams.push(StreamEntry {
                    id,
                    kind,
                    index: audio_n,
                });
                audio_n += 1;
            } else if kind.contains(gst::StreamType::TEXT) {
                let bitmap = caps
                    .as_ref()
                    .and_then(|c| c.structure(0).map(|s| s.name().starts_with("subpicture/")))
                    .unwrap_or(false);
                let (forced, sdh) = subtitle_flags_from_title(title.as_deref().unwrap_or(""));
                subs.push(SubtitleTrackInfo {
                    index: sub_n,
                    id: id.clone(),
                    language,
                    title,
                    codec: tags
                        .as_ref()
                        .and_then(tag_string::<gst::tags::SubtitleCodec>),
                    kind: if bitmap {
                        SubtitleKind::Bitmap
                    } else {
                        SubtitleKind::Text
                    },
                    forced,
                    sdh,
                    default: false,
                });
                streams.push(StreamEntry {
                    id,
                    kind,
                    index: sub_n,
                });
                sub_n += 1;
            }
        }
        self.streams = streams;
        let first = !self.collection_seen;
        self.collection_seen = true;
        let sink = crate::audio_policy::last_sink_caps();
        let descs: Vec<crate::audio_policy::TrackDesc> = audio
            .iter()
            .map(|a| crate::audio_policy::TrackDesc {
                index: a.index,
                codec: crate::audio_policy::AudioCodec::classify(
                    a.codec.as_deref().unwrap_or_default(),
                ),
                channels: a.channels.unwrap_or(2),
                language: a.language.clone(),
                default: a.default,
            })
            .collect();
        for (a, d) in audio.iter_mut().zip(&descs) {
            a.unavailable = match crate::audio_policy::playability(d, &sink, &decoder_present) {
                crate::audio_policy::Playability::Unavailable(why) => Some(why),
                _ => None,
            };
        }
        if first {
            self.selection.video = first_video;
            let pick = crate::audio_policy::choose_track(&descs, &sink, None, &decoder_present);
            self.selection.audio = pick
                .and_then(|i| audio.iter().find(|a| a.index == i))
                .or_else(|| audio.first())
                .map(|a| a.id.clone());
            self.selection.subtitle = None;
        }
        let selected_audio = selected_audio_index(&audio, self.selection.audio.as_deref());
        self.media.update(|m| {
            m.audio_tracks = audio;
            m.subtitle_tracks = subs;
            if first {
                m.selected_subtitle = None;
            }
            m.selected_audio = selected_audio;
        });
    }

    fn apply_selection(&self, pipeline: &gst::Pipeline) {
        let ids: Vec<&str> = [
            self.selection.video.as_deref(),
            self.selection.audio.as_deref(),
            self.selection.subtitle.as_deref(),
        ]
        .into_iter()
        .flatten()
        .collect();
        if ids.is_empty() {
            return;
        }
        pipeline.send_event(gst::event::SelectStreams::new(ids));
    }

    pub fn select_audio(&mut self, pipeline: &gst::Pipeline, index: u32) -> Result<(), VideoError> {
        let id = self
            .streams
            .iter()
            .find(|s| s.kind.contains(gst::StreamType::AUDIO) && s.index == index)
            .map(|s| s.id.clone())
            .ok_or_else(|| VideoError::Generic(format!("no audio track {index}")))?;
        self.selection.audio = Some(id);
        self.media.update(|m| m.selected_audio = Some(index));
        self.apply_selection(pipeline);
        Ok(())
    }

    pub fn select_subtitle(
        &mut self,
        pipeline: &gst::Pipeline,
        index: Option<u32>,
    ) -> Result<(), VideoError> {
        match index {
            None => self.selection.subtitle = None,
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
                self.selection.subtitle = Some(info.id);
            }
        }
        self.media.update(|m| m.selected_subtitle = index);
        self.apply_selection(pipeline);
        Ok(())
    }
}

fn decoder_present(codec: crate::audio_policy::AudioCodec) -> bool {
    use crate::audio_policy::AudioCodec as C;
    let names: &[&str] = match codec {
        C::TrueHd => &["avdec_truehd"],
        C::Ac3 => &["avdec_ac3", "a52dec"],
        C::Eac3 => &["avdec_eac3"],
        C::Dts | C::DtsHd => &["avdec_dca"],
        C::Aac => &["avdec_aac", "faad"],
        C::Opus => &["opusdec", "avdec_opus"],
        C::Flac => &["flacdec", "avdec_flac"],
        C::Mp3 => &["mpg123audiodec", "avdec_mp3"],
        C::Vorbis => &["vorbisdec", "avdec_vorbis"],
        C::Pcm => return true,
        C::Other => return false,
    };
    names.iter().any(|n| gst::ElementFactory::find(n).is_some())
}

pub fn selected_audio_index(audio: &[AudioTrack], selected_id: Option<&str>) -> Option<u32> {
    let id = selected_id?;
    audio.iter().find(|a| a.id == id).map(|a| a.index)
}

pub fn attach_text_sink(pipeline: &gst::Pipeline, media: MediaInfoHandle) {
    let Some(source) = pipeline.iterate_elements().into_iter().flatten().find(|e| {
        e.factory()
            .map(|f| f.name().starts_with("uridecodebin"))
            .unwrap_or(false)
    }) else {
        return;
    };
    let pipeline_weak = pipeline.downgrade();
    source.connect_pad_added(move |_src, pad| {
        let caps = pad.current_caps().unwrap_or_else(|| pad.query_caps(None));
        let is_text = caps
            .structure(0)
            .map(|s| s.name() == "text/x-raw")
            .unwrap_or(false);
        if !is_text {
            return;
        }
        let Some(pipeline) = pipeline_weak.upgrade() else {
            return;
        };
        let media = media.clone();
        let sink = gst_app::AppSink::builder()
            .caps(&gst::Caps::builder("text/x-raw").build())
            .sync(false)
            .async_(false)
            .callbacks(
                gst_app::AppSinkCallbacks::builder()
                    .new_sample(move |sink| {
                        let sample = sink.pull_sample().map_err(|_| gst::FlowError::Error)?;
                        let Some(buffer) = sample.buffer() else {
                            return Ok(gst::FlowSuccess::Ok);
                        };
                        let (Some(pts), Some(map)) = (buffer.pts(), buffer.map_readable().ok())
                        else {
                            return Ok(gst::FlowSuccess::Ok);
                        };
                        let text = strip_markup(&String::from_utf8_lossy(map.as_slice()));
                        if text.is_empty() {
                            return Ok(gst::FlowSuccess::Ok);
                        }
                        let start = Duration::from_nanos(pts.nseconds());
                        let end = buffer
                            .duration()
                            .map(|d| start + Duration::from_nanos(d.nseconds()))
                            .unwrap_or(start + Duration::from_secs(4));
                        media.push_cue(EmbeddedCue {
                            start,
                            end,
                            text,
                            stream: sink
                                .static_pad("sink")
                                .and_then(|p| p.stream_id())
                                .map(|s| s.to_string()),
                        });
                        Ok(gst::FlowSuccess::Ok)
                    })
                    .build(),
            )
            .build();
        if pipeline.add(&sink).is_err() {
            return;
        }
        let _ = sink.sync_state_with_parent();
        if let Some(sink_pad) = sink.static_pad("sink") {
            if let Err(e) = pad.link(&sink_pad) {
                tracing::warn!("text pad link failed: {e:?}");
            }
        }
    });
}

pub const VARIANT_FETCH_DEADLINE: Duration = Duration::from_secs(5);

pub fn fetch_variants(url: &str) -> Vec<crate::media_info::Variant> {
    fetch_variants_within(url, VARIANT_FETCH_DEADLINE)
}

pub fn fetch_variants_within(url: &str, deadline: Duration) -> Vec<crate::media_info::Variant> {
    if !crate::media_info::is_adaptive_url(url) || !url.starts_with("http") {
        return Vec::new();
    }
    let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    else {
        return Vec::new();
    };
    let fetch = async { tokio::time::timeout(deadline, crate::network::http_req(url)).await };
    match runtime.block_on(fetch) {
        Ok(Ok(resp)) => {
            crate::media_info::parse_variants(url, &String::from_utf8_lossy(&resp.bytes))
        }
        Ok(Err(e)) => {
            tracing::debug!("variant fetch failed: {e}");
            Vec::new()
        }
        Err(_) => {
            tracing::debug!("variant fetch timed out");
            Vec::new()
        }
    }
}

pub fn pin_variant_bitrate(demux: &gst::Element, bitrate: Option<u64>) {
    let (min, max) = match bitrate {
        Some(b) => (b.min(u32::MAX as u64) as u32, b.min(u32::MAX as u64) as u32),
        None => (0, 0),
    };
    for (name, value) in [("min-bitrate", min), ("max-bitrate", max)] {
        if demux.find_property(name).is_some() {
            demux.set_property(name, value);
        }
    }
}

pub fn capture_adaptive_demux(pipeline: &gst::Pipeline, slot: Arc<Mutex<Option<gst::Element>>>) {
    pipeline.connect_deep_element_added(move |_p, _bin, element| {
        let is_adaptive = element
            .factory()
            .map(|f| {
                matches!(
                    f.name().as_str(),
                    "hlsdemux2" | "dashdemux2" | "hlsdemux" | "dashdemux"
                )
            })
            .unwrap_or(false);
        if is_adaptive {
            *slot.lock() = Some(element.clone());
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn track(index: u32, id: &str) -> AudioTrack {
        AudioTrack {
            index,
            id: id.into(),
            language: None,
            title: None,
            codec: None,
            channels: None,
            sample_rate: None,
            bitrate: None,
            default: index == 0,
            unavailable: None,
        }
    }

    #[test]
    fn selected_audio_follows_id_across_reorder() {
        let first = [track(0, "a"), track(1, "b")];
        assert_eq!(selected_audio_index(&first, Some("b")), Some(1));
        let reordered = [track(0, "b"), track(1, "a")];
        assert_eq!(selected_audio_index(&reordered, Some("b")), Some(0));
        assert_eq!(selected_audio_index(&reordered, Some("gone")), None);
        assert_eq!(selected_audio_index(&reordered, None), None);
    }

    #[test]
    fn variant_fetch_gives_up_on_silent_server() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let accepter = std::thread::spawn(move || {
            let held = listener.accept();
            std::thread::sleep(Duration::from_secs(3));
            drop(held);
        });
        let started = std::time::Instant::now();
        let variants = fetch_variants_within(
            &format!("http://127.0.0.1:{port}/master.m3u8"),
            Duration::from_millis(300),
        );
        assert!(variants.is_empty());
        assert!(started.elapsed() < Duration::from_secs(2));
        let _ = accepter.join();
    }
}
