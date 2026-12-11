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
| Linux, ALSA | `hdmi:` or `iec958:` PCM device opened as S16_LE with the IEC 60958 non audio bit (`AES0=0x06`), stereo at 48 kHz for AC-3 and DTS, stereo at 192 kHz for E-AC-3, 8 channels at 192 kHz (HBR) for TrueHD and DTS-HD MA | The ELD of the HDMI or DisplayPort sink: `/proc/asound/cardN/eld#D.P` (text) or the `ELD` control element of the card. An S/PDIF link has no capability channel: the user says what the receiver takes. | Packing, the plan, an ELD parser, and the ALSA sink in the separate `lumina-video-passthrough-alsa` crate | Built here, run against the ALSA `null` device (no loopback module on the test host) |
| Linux, PipeWire | A sink node with `iec958.codecs` set; the stream is opened as IEC 61937 S16 | The node's `iec958.codecs` property, set by the user or the session manager from the ELD | Packing and the plan; the app opens the stream | Not built: design only |
| Linux, PulseAudio | `pa_format_info` with `PA_ENCODING_AC3_IEC61937`, `EAC3_IEC61937`, `DTS_IEC61937`; no TrueHD or DTS-HD MA (no HBR) | The sink's format list (`pactl list sinks`, `set-sink-formats`) | Packing and the plan | Not built: design only |
| Windows | WASAPI exclusive mode with `WAVEFORMATEXTENSIBLE_IEC61937`, subformats `IEC61937_DOLBY_DIGITAL`, `_DOLBY_DIGITAL_PLUS`, `_DTS`, `_DTS_HD`, `_DOLBY_MAT20`. The Media Foundation audio renderer decodes, so it is not a passthrough path. | `IAudioClient::IsFormatSupported` in exclusive mode for each subformat | Packing, the plan, and a WASAPI sink behind `cfg(windows)` checked with `cargo check --target x86_64-pc-windows-msvc` | Compiles; run only if the Windows box is free |
| macOS | CoreAudio device stream with physical format `kAudioFormat60958AC3`, taken in hog mode | `kAudioStreamPropertyAvailablePhysicalFormats` of the output stream | Packing and the plan; the sink is design only | Not built: AVFoundation playback decodes to PCM |
| Android | `AudioTrack` with `ENCODING_AC3`, `ENCODING_E_AC3`, `ENCODING_E_AC3_JOC`, `ENCODING_DTS`, `ENCODING_DTS_HD`, `ENCODING_DOLBY_TRUEHD`, or `ENCODING_IEC61937` with our packing | `AudioDeviceInfo.getEncodings()`, `AudioManager.getDirectProfilesForAttributes` (API 33), the `AudioCapabilities` ExoPlayer reads from the HDMI plug intent | The Android backend plays through ExoPlayer, which owns its own audio sink, so the caps are handed to ExoPlayer as its audio capabilities and it does the passthrough | Design only |
| iOS | None. Apps get PCM only; `AVAudioSession` offers up to 8 channel PCM over HDMI (`maximumOutputNumberOfChannels`). | `AVAudioSession` route and channel count | Multichannel PCM only | Passthrough is not possible |
| webOS | The TV plays the audio itself through NDL DirectMedia (hwmedia `Presented`). Whether the TV passes AC-3 or E-AC-3 on to an eARC receiver is the TV's own sound output setting. | The hwmedia capability list for the codec, plus what the TV presents | Hand the compressed frames to hwmedia when it lists the codec; no IEC 61937 packing | Design only: hwmedia lists AAC and Opus today |

## 3. API

All of this lives in `lumina_video_core::audio_passthrough` and is pure Rust, built on every target.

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

pub struct AudioSource { pub codec: SourceCodec, pub channels: u16, pub sample_rate: u32 }

pub enum AudioPlan {
    Pcm { layout: ChannelLayout, sample_rate: u32 },
    Passthrough { codec: BitstreamCodec, carrier: Carrier },
}

pub struct Carrier { pub sample_rate: u32, pub channels: u16 }

pub fn plan_audio(source: &AudioSource, caps: &AudioOutputCaps) -> AudioPlan;
```

`AudioOutputCaps::default()` is stereo PCM at any rate with no passthrough, which is today's behaviour. `AudioOutputCaps::from_eld_sads(&[u8])` turns the Short Audio Descriptors of an ELD or EDID into caps (coding type 1 LPCM with its channel count, 2 AC-3, 7 DTS, 10 E-AC-3, 11 DTS-HD, 12 MAT).

### Decision table for `plan_audio`

| Source | Caps | Plan |
|---|---|---|
| AC-3 | lists AC-3 | Passthrough AC-3, carrier 2 ch at the source rate |
| E-AC-3 (with or without Atmos JOC) | lists E-AC-3, carrier rate at least 4 times the source rate | Passthrough E-AC-3, carrier 2 ch at 4 times the source rate |
| E-AC-3 | lists only AC-3 | PCM (no transcode to AC-3) |
| DTS core | lists DTS | Passthrough DTS, carrier 2 ch at the source rate |
| DTS-HD (HRA or MA) | lists DTS-HD and HBR | Passthrough DTS-HD, carrier 8 ch at 192 kHz |
| DTS-HD | lists DTS only | Passthrough DTS with the core cut out of each frame |
| TrueHD (with or without Atmos) | lists MAT and HBR | Passthrough TrueHD in MAT framing, carrier 8 ch at 192 kHz |
| TrueHD | no MAT | PCM |
| anything | passthrough list empty, or the codec not listed | PCM |
| PCM plan, source has N channels | largest layout in caps with at most N channels | That layout, no upmix |
| PCM plan, no layout in caps fits | smallest layout in caps | Downmix to it |
| PCM plan, source rate in `pcm_rates` | | Keep the source rate, else the first listed rate |

A sink that reports no passthrough always gets PCM. The plan never guesses beyond the caps.

### Compressed frame delivery

`BitstreamSource` reads packets of the chosen audio stream from the same demuxer the decoder uses and yields `CompressedFrame { pts, data }`. A framer cuts the bytes at sync words (AC-3 and E-AC-3 frame size from the header, DTS from FSIZE) so a container that splits frames across packets still gives whole frames.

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
    fn delay(&self) -> Option<Duration>;
    fn close(&mut self);
}
```

The app builds the sink for the device it chose and hands it to lumina with the caps. lumina only calls the sink it was given.

## 4. Sync, volume, seek, codec change

**Clock.** The audio clock stays the master. In passthrough there is no decode, so each burst stands for a known number of source samples (1536 for AC-3 and E-AC-3, the DTS frame size, 960 for a MAT frame at 48 kHz). The clock is the first frame pts plus the samples written, minus `sink.delay()` when the OS reports it, minus a user offset for the receiver's own decode delay. The receiver delay cannot be measured from the source side, so it is the user's lip sync offset, set by the app.

**Volume.** There is no software volume on a bitstream: scaling the samples would corrupt it. In passthrough `AudioHandle::volume_applies()` is false and the app hides or disables its volume slider and tells the user to use the receiver's volume. Mute writes pause bursts instead of data, so the receiver stays locked and goes silent.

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

The FFmpeg audio decoder takes an `AudioOutput { sample_rate, layout }` and resamples into that layout. The layout comes from the plan: a 5.1 source on 7.1 caps stays 5.1, a 7.1 source on 5.1 caps is downmixed to 5.1, a 5.1 source on stereo caps is downmixed to stereo. The channel order is the FFmpeg native order (FL FR FC LFE BL BR, then SL SR for 7.1), which is also the WAVE, ALSA and WASAPI order. The cpal player opens the device with the layout's channel count when the device offers it.

## 7. Slices

1. The caps, plan and packing types with the decision table and byte exact packing tests.
2. Multichannel PCM in the FFmpeg audio decoder, with tests on generated 5.1 and 7.1 files.
3. The compressed frame path through the demuxer for AC-3, E-AC-3, DTS and TrueHD, with a fake sink that checks the burst bytes.
4. The Linux ALSA IEC 958 and HDMI sink as its own crate, with the ELD reader behind a feature, run against the ALSA `null` device.
5. The other platforms behind cfg gates, checked with `cargo check --target` where the target is installed.
