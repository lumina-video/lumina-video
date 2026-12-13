# Packet player, audio feeds and read ahead

How lumina moves packets to a decoder and PCM to a device, which parts are shared, and what has to change to make the two drivers one.

## The two drivers

| | Pull driver (desktop and mobile) | Push driver (`PacketPlayer`, webOS) |
|---|---|---|
| Who owns the clock | `AudioHandle`, fed by the output pump | `AudioHandle`, fed by the same pump |
| Video | `DecodeThread` calls `decode_next`, frames go to `FrameQueue`, `FrameScheduler` picks the one to show | the caller's `PacketSink` takes each packet; the sink may show the picture itself (a TV decoder plane) |
| Audio | `AudioThread` (frame_queue.rs): its own demuxer, `AudioDecoder`, a 10 ms poll loop, commands over a channel | `PacketAudio`: packets pushed by `PacketPlayer` from the one demuxer |
| Demux | one `Demuxer` per consumer (video decoder opens one, `AudioThread` opens a second on the same URL) | one `Demuxer` behind `ReadAhead`, both streams read once |
| Threads | decode thread, audio thread, output callback | read ahead thread, the caller's poll, output callback |

Both drivers share, in one definition each:

| Piece | File | Lines | Used by |
|---|---|---|---|
| Output side of the ring: sample copy, volume, stall detection, position accounting, device delay | `audio_pump.rs` | 177 | `AudioPlayer` (cpal), `NullOutput` |
| Writing decoded PCM into the ring: seed the clock from the first block, write, flush, speed change | `ring_feed.rs` | 73 | `AudioThread`, `PacketAudio` |
| FFmpeg audio decode and resample | `ffmpeg_media.rs` `FfmpegAudioDecode` behind `AudioDecode` | n/a | `MediaAudioDecoder` (pull), `PacketAudio` (push) |
| Container info, origin, stream choice | `media_backend.rs` `ContainerInfo` | n/a | both |
| Annex B conversion and the codec format | `annexb.rs` | 219 | hwmedia route, `PacketPlayer` sinks |
| Send gate and display order pacing for a sink that shows pictures on its own | `presented_pacing.rs` | 51 | a `PacketSink` |

## Why there are still two drivers

`AudioThread` owns a demuxer because the desktop video decoder (`MediaVideoDecoder`) owns another, and each decodes on its own thread at its own pace. The audio thread seeks its demuxer itself on a `Seek` command, and a track change reopens the decoder on that demuxer. `PacketPlayer` has one demuxer and routes packets, so it has no second thread, no second open, and its seek is one `ReadAhead::seek`. The pull driver cannot be replaced by the push driver today because the video decoder's `decode_next` pulls packets from its own demuxer, not from a router.

Read ahead is the same story. `ReadAhead` (392 lines) puts a demuxer on a thread with a 32 MB budget so a network stall never holds the caller. The pull driver does not use it: `DecodeThread` and `AudioThread` are already their own threads, each blocking on its own demuxer (`ffmpeg_media.rs` has no demux thread; its `std::thread::spawn` calls are in a test). So there is one read ahead, used by the one driver that has no thread of its own.

## Steps to one driver

1. Give `MediaVideoDecoder` a packet intake mode: `decode_next` takes packets from a `ReadAhead` handed in at open instead of its own `Demuxer` (the demuxer field is already `Box<dyn Demuxer>`, so `ReadAhead` fits as is).
2. Make `AudioThread` a `PacketAudio` driven by that same `ReadAhead` instead of `AudioDecoder` plus a second open. The commands it takes (play, pause, seek, select track, speed) are already methods of `PacketAudio` and `PacketPlayer`.
3. Delete `AudioDecoder::new_on_video_timeline_cancellable`, the second demuxer open, and `AudioWorkerState`'s empty decode counting (the push driver ends on the demuxer's end of stream).
4. Keep the passthrough thread (`audio_passthrough/thread.rs`): it reads compressed frames and has its own packet path; it moves onto the router in the same change if it takes `Packet`s.

Cost: the audio thread and its command processing in `frame_queue.rs` are 612 lines (790 to 1402) plus the `audio_worker` tests, and `audio_decoder.rs` loses its second open; the desktop opens the container once instead of twice. Risk: every desktop and mobile playback test moves with it, so this is its own issue and its own run on each platform.

## Numbers

Lines of code before the test module: `packet_player.rs` 367 (311 of tests), `packet_audio.rs` 250 (with the null output), `read_ahead.rs` 259, `ring_feed.rs` 73, `presented_pacing.rs` 51, `audio_pump.rs` 177.
