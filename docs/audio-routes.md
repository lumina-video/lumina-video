# Audio routes

A candidate is a track and a route. `plan_audio` in `audio_policy.rs` returns every candidate the sink and the build allow, best first. The player tries them in order.

## Routes

| Route | Meaning | Candidate when |
|---|---|---|
| Passthrough | the compressed bitstream goes to the sink untouched | the sink lists the codec and the track fits its channel limit |
| DecodeNative | the FFmpeg decoder in the build gives PCM | the build has the decoder and the track fits the sink |
| DecodeOther | another decoder we ship gives PCM | that decoder takes the track and it fits the sink |
| DecodeDownmix | decoded, then downmixed to the sink's channel limit | a decoder takes the track and it has more channels than the sink |

`route_refusals` gives the plain reason for each missing route: the output does not accept the codec as a bitstream, the output has fewer channels than the track, or there is no decoder in this build.

## Tiers

Quality first, bitstream highest. The order is data, in `TIER_ORDER`, not a score.

1. Lossless bitstream: TrueHD, DTS-HD MA passed through.
2. Lossy bitstream: E-AC-3, AC-3, DTS and the DTS core passed through.
3. Lossless PCM: a lossless track decoded to multichannel PCM.
4. Lossy PCM: a lossy track decoded to multichannel PCM.
5. Downmix: decoded and folded to the sink limit, stereo last.

Inside a tier the order is: preferred language, more channels up to the sink limit, the default flag, the cheaper route, the lower track index.

`OutputPreference` picks the tier order. Auto and Prefer passthrough put both bitstream tiers first. Prefer decoded PCM puts both PCM tiers before the bitstream tiers. Downmix is last in all three.

## Example plans

Rows are `track route tier`, best first, language English, FFmpeg without TrueHD and DTS-HD decoders.

| Film | Sink | Plan |
|---|---|---|
| TrueHD Atmos 7.1 (0), E-AC-3 5.1 (1), AC-3 5.1 (2) | PCM stereo (TV speakers, desktop) | 1 downmix, 2 downmix |
| same | PCM 5.1 | 1 lossy PCM, 2 lossy PCM |
| same | receiver with bitstream | 0 lossless bitstream, 1 lossy bitstream, 2 lossy bitstream, 1 lossy PCM, 2 lossy PCM |
| DTS-HD MA 7.1 (0), DTS core 5.1 (1) | receiver | 0 lossless bitstream, 1 lossy bitstream |
| same | PCM stereo | 1 downmix |
| TrueHD only | receiver | 0 lossless bitstream |
| TrueHD only | PCM stereo, no decoder | none, the play fails with the list of what was tried |

The tests in `audio_policy.rs` reach every tier and every preference.

## What each platform reports

Desktop and Pi: the sink caps come from the receiver's ELD, read by `audio_passthrough::eld`.

webOS on the LG C4, read on the TV:

- every PulseAudio sink lists `Formats: pcm` only, so no IEC 61937 format exists on the Pulse route. Passthrough is not a candidate through Pulse. Reason: the output does not accept the codec as a bitstream.
- the NDL direct media path takes PCM, MP3 and Opus for the app. Whether it passes AC-3, E-AC-3 or TrueHD to eARC untouched is not documented and not measured. Until a run on the TV shows the receiver reading the codec's own mode, those routes are not candidates on the C4.

The eARC receiver is a ground truth instrument. Its control port answers a status query with the mode it is decoding, so a bitstream route is proven when the query reads the codec's own mode and a PCM route when it reads a decoded or stereo mode.
