# Audio passthrough and multichannel PCM

This is the design for carrying compressed audio (AC-3, E-AC-3, DTS, DTS-HD, Dolby TrueHD) unchanged to a TV or AV receiver, and for multichannel PCM (5.1, 7.1) when the receiver cannot decode the codec. It says who owns what, what each platform can do, the API, and the order the work lands in.

## 1. Who owns what

| Concern | Owner | Why |
|---|---|---|
| Demux, pick the audio stream, read compressed frames with their timestamps | lumina | It already demuxes every container through the FFmpeg provider traits. |
| Decode to PCM, resample, choose the PCM channel layout | lumina | Same decoder as today, with the layout taken from the plan. |
| IEC 61937 packing of compressed frames into a PCM shaped carrier | lumina | A pure function of the frame bytes and the codec, the same on every platform that takes a carrier. |
| Decide, per stream, passthrough or PCM and which layout | lumina, from the caps the app gives | One decision table, tested once, instead of one per app. |
| Choose and open the output device | the app | lumina must not open a device it was not told about. |
| Know what the output accepts (EDID or ELD, ALSA, WASAPI, CoreAudio, AudioManager) | the app | Reading the display or the HDMI sink is outside a video library. lumina offers optional helpers that turn an ELD into caps, but the app calls them. |
| The user setting (passthrough on or off, which codecs, a lip sync offset) | the app | lumina takes the result as caps and an offset; it ships no settings screen. |

Without caps from the app lumina behaves as it does today: stereo PCM through the default device, no passthrough.

## 2. Platforms

What carries a bitstream, and where the app learns what the sink accepts.

| Platform | Carrier for passthrough | Capability source for the app | lumina part | State |
|---|---|---|---|---|
| Linux, ALSA | `hdmi:` or `iec958:` PCM device opened as S16_LE with the IEC 60958 non audio bit (`AES0=0x06`), stereo at 48 kHz for AC-3 and DTS, stereo at 192 kHz for E-AC-3, 8 channels at 192 kHz (HBR) for TrueHD and DTS-HD MA | The ELD of the HDMI or DisplayPort sink: `/proc/asound/cardN/eld#D.P` (text) or the `ELD` control element of the card. An S/PDIF link has no capability channel: the user says what the receiver takes. | Packing, the plan, an ELD parser in core, and `AlsaPassthroughSink` plus `read_proc_elds` in the `lumina-video-passthrough` crate (features `alsa` and `eld`) | Built. Bytes checked through the real ALSA stack on the `file` and `null` devices; no receiver was attached |
| Linux, PipeWire | A sink node with `iec958.codecs` set; the stream is opened as IEC 61937 S16 | The node's `iec958.codecs` property, set by the user or the session manager from the ELD | Packing and the plan; the app opens the stream | Not built: design only |
| Linux, PulseAudio | `pa_format_info` with `PA_ENCODING_AC3_IEC61937`, `EAC3_IEC61937`, `DTS_IEC61937`; no TrueHD or DTS-HD MA (no HBR) | The sink's format list (`pactl list sinks`, `set-sink-formats`) | Packing and the plan | Not built: design only |
| Windows | WASAPI exclusive mode with `WAVEFORMATEXTENSIBLE_IEC61937`, subformats `IEC61937_DOLBY_DIGITAL`, `_DOLBY_DIGITAL_PLUS`, `_DTS`, `_DTS_HD`, `_DOLBY_MAT20`. The Media Foundation audio renderer decodes, so it is not a passthrough path. | `IAudioClient::IsFormatSupported` in exclusive mode for each subformat | Packing, the plan, `WasapiPassthroughSink` and `wasapi_caps()` in `lumina-video-passthrough` (feature `wasapi`) | Built and run on a Windows 11 box: `wasapi_caps()` read AC-3 and DTS from its default endpoint. No bitstream was played to a receiver |
| macOS | CoreAudio device stream with physical format `kAudioFormat60958AC3`, taken in hog mode | `kAudioStreamPropertyAvailablePhysicalFormats` of the output stream | Packing, the plan and the FFmpeg path run on macOS; an app supplies the CoreAudio sink through `PassthroughSink` | No CoreAudio sink in the repo. The core tests, burst comparisons included, pass on an M1 Mac |
| Android | `AudioTrack` with `ENCODING_AC3`, `ENCODING_E_AC3`, `ENCODING_E_AC3_JOC`, `ENCODING_DTS`, `ENCODING_DTS_HD`, `ENCODING_DOLBY_TRUEHD`, or `ENCODING_IEC61937` with our packing | `AudioDeviceInfo.getEncodings()`, `AudioManager.getDirectProfilesForAttributes` (API 33), the `AudioCapabilities` ExoPlayer reads from the HDMI plug intent | The Android backend plays through ExoPlayer, which owns its own audio sink, so the caps are handed to ExoPlayer as its audio capabilities and it does the passthrough | Design only |
| iOS | None. Apps get PCM only; `AVAudioSession` offers up to 8 channel PCM over HDMI (`maximumOutputNumberOfChannels`). | `AVAudioSession` route and channel count | Multichannel PCM only | Passthrough is not possible |
| webOS | The TV plays the audio itself through NDL DirectMedia (hwmedia `Presented`). Whether the TV passes AC-3 or E-AC-3 on to an eARC receiver is the TV's own sound output setting. | The hwmedia capability list for the codec, plus what the TV presents | Hand the compressed frames to hwmedia when it lists the codec; no IEC 61937 packing | Design only: hwmedia lists AAC and Opus today |

## 3. API

All of this lives in `lumina_video_core::audio_passthrough`. The plan, caps, ELD and packing parts are pure Rust and build on every target, wasm included.

```rust
pub enum BitstreamCodec { Ac3, Eac3, Dts, DtsHd, TrueHd }

pub enum ChannelLayout { Mono, Stereo, Surround51, Surround71 }

pub struct AudioOutputCaps {
    pub pcm_layouts: Vec<ChannelLayout>,
    pub pcm_rates: Vec<u32>,
    pub passthrough: Vec<BitstreamCodec>,
    pub max_carrier_rate: u32,
    pub hbr: bool,
}

pub struct AudioSource { pub codec: Option<BitstreamCodec>, pub channels: u16, pub sample_rate: u32 }

pub enum AudioPlan {
    Pcm { layout: ChannelLayout, sample_rate: u32 },
    Passthrough { codec: BitstreamCodec, carrier: Carrier },
}

pub struct Carrier { pub sample_rate: u32, pub channels: u16 }

pub fn plan_audio(source: &AudioSource, caps: &AudioOutputCaps) -> AudioPlan;
```

`AudioOutputCaps::default()` is stereo PCM at any rate with no passthrough, which is today's behaviour. `AudioOutputCaps::from_short_audio_descriptors(&[u8])` turns the Short Audio Descriptors of an ELD or EDID into caps (coding type 1 LPCM with its channel count, 2 AC-3, 7 DTS, 10 E-AC-3, 11 DTS-HD, 12 MAT). `Eld::parse_proc_text` and `Eld::parse_binary` read an ELD and give its descriptors. The track ranking in `audio_policy` (which track to start) is separate and unchanged: it picks the track, this plan says how that track reaches the output.

### Decision table for `plan_audio`

| Source | Caps | Plan |
|---|---|---|
| AC-3 | lists AC-3 | Passthrough AC-3, carrier 2 ch at the source rate |
| E-AC-3 (with or without Atmos JOC) | lists E-AC-3, carrier rate at least 4 times the source rate | Passthrough E-AC-3, carrier 2 ch at 4 times the source rate |
| E-AC-3 | lists only AC-3 | PCM (no transcode to AC-3) |
| DTS core | lists DTS | Passthrough DTS, carrier 2 ch at the source rate |
| DTS-HD (HRA or MA) | lists DTS-HD and HBR | Passthrough DTS-HD, carrier 8 ch at 192 kHz |
| DTS-HD | lists DTS only, or no HBR | Passthrough DTS: only the core of each frame (its FSIZE bytes) goes out in a type I to III burst |
| TrueHD (with or without Atmos) | lists MAT and HBR | Passthrough TrueHD in MAT framing, carrier 8 ch at 192 kHz |
| TrueHD | no MAT | PCM |
| anything | passthrough list empty, or the codec not listed | PCM |
| PCM plan, source has N channels | largest layout in caps with at most N channels | That layout, no upmix |
| PCM plan, no layout in caps fits | smallest layout in caps | Downmix to it |
| PCM plan, source rate in `pcm_rates` or no rates listed | | Keep the source rate, else the next listed rate above it, else the highest |

A sink that reports no passthrough always gets PCM. The plan never guesses beyond the caps.

### Compressed frame delivery

`BitstreamReader` reads packets of the chosen audio stream from the same demuxer the decoder uses and yields `CompressedFrame { pts, data }`. The packer walks the frames inside each packet by their sync words and sizes (AC-3 and E-AC-3 frame size from the header, TrueHD access unit length), so a packet that carries several frames is split correctly.

`Iec61937Packer::new(codec, source_rate)` takes whole frames and appends finished bursts to a reused `Vec<u8>` of little endian 16 bit words, ready for an S16_LE carrier. Its rules, from IEC 61937 parts 1 to 5 and the published carrier rates. The repetition period counts frames of a 2 channel 16 bit carrier, so 4 bytes each; an 8 channel HBR carrier takes the same bytes 16 at a time.

| Codec | Pc data type | Pd unit | Repetition period | Notes |
|---|---|---|---|---|
| AC-3 | 1, with bsmod in bits 8 to 10 | bits | 1536 frames | |
| E-AC-3 | 21 | bytes | 6144 frames (4 times 1536) | Frames are gathered until 6 audio blocks of the independent stream are in one burst; dependent substreams ride in the same burst |
| DTS type I, II, III | 11, 12, 13 for 512, 1024, 2048 samples | bits | the sample count | A frame that fills the whole period is sent without a burst header |
| DTS-HD type IV | 17, with the period code in bits 8 to 10 | bytes | 512 samples times the carrier ratio (8192 frames at 768 kHz) | The payload starts with the 12 byte DTS-HD start code and size |
| TrueHD MAT | 22 | bytes | 15360 frames (61440 bytes) | 24 access units per MAT frame at 2560 byte spacing, MAT start, middle and end codes |
| Pause | 3 | frames of the gap | the gap | Used on seek, mute and codec change |

Every burst is the 8 byte preamble (Pa 0xF872, Pb 0x4E1F, Pc, Pd), the payload with each pair of bytes swapped into little endian words, a zero byte when the payload is odd, then zero fill to the period. The tests build each case from the tables above and check every byte; the bitstream cases are also compared with the FFmpeg `spdif` muxer output for generated files.

### The sink

```rust
pub trait PassthroughSink: Send {
    fn open(&mut self, carrier: Carrier) -> Result<(), SinkError>;
    fn write(&mut self, bytes: &[u8]) -> Result<(), SinkError>;
    fn delay(&self) -> Option<Duration> { None }
    fn close(&mut self);
}
```

The app builds the sink for the device it chose and hands it to lumina with the caps. lumina only calls the sink it was given.

### Wiring it into a player

```rust
let mut player = CorePlayer::new(url);
player.set_audio_output(caps.clone());
player.set_passthrough_output(caps, PassthroughOutput {
    sink: Box::new(AlsaPassthroughSink::new("hdmi:CARD=1,DEV=0")),
    lip_sync_offset: Duration::from_millis(40),
});
player.init_decoder();
```

`set_audio_output` alone gives multichannel PCM through the default device. `set_passthrough_output` also hands over a sink: the audio thread makes the plan for the stream, and when it says passthrough it packs bursts into the sink and drives the audio clock from them. When the plan says PCM, when the sink refuses to open, or when a track change or a speed other than 1 needs PCM, the same thread falls back to the PCM decoder at the current position. `PassthroughPlayer` is the same machinery without a video player, for apps that want only the audio.

The decision tables above are pinned by the unit tests in `crates/lumina-video-core/src/audio_passthrough/tests.rs` (`plan_decision_table`, the ELD cases and `pcm_output_channels_follow_the_plan_and_the_device`).

## 4. Sync, volume, seek, codec change

**Clock.** The audio clock stays the master. In passthrough there is no decode, so the clock is the first frame pts plus the carrier time of the bursts written (a 1536 frame AC-3 burst is 32 ms at 48 kHz, a 6144 frame E-AC-3 burst 32 ms at 192 kHz, a MAT burst 20 ms), minus `sink.delay()` when the OS reports it, minus the lip sync offset for the receiver's own decode delay. The receiver delay cannot be measured from the source side, so it is the user's offset, set by the app. The audio thread writes no further than 120 ms ahead of wall time, so the clock does not run away from the video.

**Volume.** There is no software volume on a bitstream: scaling the samples would corrupt it. In passthrough `AudioHandle::volume_applies()` is false, so the app hides or disables its volume slider and points the user to the receiver's volume. Mute writes pause bursts of the same length instead of data, so the receiver stays locked and goes silent. Paused playback writes pause bursts too.

**Seek.** The packer drops any half gathered burst, the source seeks, and the sink gets pause bursts covering at least 32 ms before the first new burst, so the receiver mutes cleanly rather than playing a broken frame. The clock restarts from the first frame after the seek.

**Codec or track change mid stream.** A new plan is made for the new stream. If the carrier is the same, pause bursts for at least 100 ms go out, then the new codec. If the carrier changes (AC-3 at 48 kHz to E-AC-3 at 192 kHz, or to 8 channel HBR), the sink is closed and opened again with the new carrier; the receiver relocks after that, which is commonly half a second to a second of silence. A change from passthrough to PCM or back reopens the sink the same way.

## 5. What is not possible

1. DTS:X and TrueHD Atmos cannot be decoded to object audio by lumina. FFmpeg decodes the DTS core with XLL and the TrueHD channel bed, so the PCM fallback of an Atmos or DTS:X track is the channel bed.
2. Atmos in E-AC-3 (JOC) passes through as plain E-AC-3. The object data stays inside the stream and the receiver renders it.
3. TrueHD, with or without Atmos, needs MAT framing on an 8 channel 192 kHz HBR carrier. Without HBR on the link (S/PDIF, PulseAudio) it goes to PCM.
4. DTS:X passes through only as DTS-HD MA framing, and only the receiver can render it.
5. E-AC-3 at 32 kHz needs a 128 kHz carrier, which HDMI does not define, so it goes to PCM.
6. iOS has no passthrough at all.
7. A sink that reports no passthrough always gets PCM.

## 6. Multichannel PCM

The FFmpeg audio decoder takes `AudioOutput { sample_rate, channels }` and resamples into the matching layout: 1 mono, 2 stereo, 6 is FFmpeg `5.1` (FL FR FC LFE SL SR), 8 is `7.1` (FL FR FC LFE BL BR SL SR); other counts round down to the nearest of those. `pcm_output_channels(source, caps, device_channels)` picks the count: the PCM plan's layout, capped by what the default device offers. So a 5.1 source on 7.1 caps stays 5.1, a 7.1 source on 5.1 caps is downmixed by the resampler, a 5.1 source on stereo caps is downmixed to stereo, and stereo is never upmixed. The cpal player opens the device with that many channels when the device offers them at the rate, and falls back to stereo otherwise; the decoder follows the player. A track change keeps the player's channel count.

## 7. What was built and how it was checked

| Slice | Code | Checked by |
|---|---|---|
| Caps, plan, packing | `audio_passthrough/{mod,framing,iec61937,eld}.rs` | Unit tests with synthetic frames built from the header layouts, byte for byte against the burst rules above |
| Multichannel PCM | `ffmpeg_media.rs` audio decoder, `audio.rs` `OutputPump`, `frame_queue.rs` audio thread | `tests/audio_passthrough.rs` decodes generated 5.1 and 7.1 FLAC with a distinct level per channel and checks every channel; `tests/multichannel_device.rs` plays a 5.1 file through the real cpal and ALSA path into an ALSA `file` device and checks the six channel levels in the written bytes |
| Compressed path | `audio_passthrough/bitstream.rs`, `thread.rs` | Bursts for AC-3 and E-AC-3 (Matroska and MP4), DTS, DTS-HD and TrueHD from generated files are compared byte for byte with the FFmpeg `spdif` muxer. TrueHD matches for every whole MAT frame; the packer also flushes the last frame, which that muxer drops. Seek, mute, track change and the audio thread run against a fake sink |
| Linux sink | `lumina-video-passthrough` `alsa.rs`, `eld.rs` | The `file` device receives the bursts unchanged; the `null` device opens at 48 kHz stereo, 192 kHz stereo and 192 kHz 8 channel. The ELD reader parsed this host's DisplayPort monitor (stereo LPCM, no bitstream), which gives a PCM plan |
| Windows sink | `wasapi.rs`, `wave_format.rs` | The format block bytes match the published E-AC-3 example; built, clippy clean and `wasapi_caps` run on a Windows 11 box |

Not checked: any bitstream reaching a real receiver (no receiver or `snd-aloop` on the test hosts), a CoreAudio, Android or webOS sink (none is built), and PipeWire or PulseAudio passthrough.
