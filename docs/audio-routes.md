# Audio routes

| Platform | Route | Reaches the sink as a bitstream | Reason |
|---|---|---|---|
| Desktop and Pi | ALSA with the receiver ELD | yes, for the codecs the ELD lists | caps come from `audio_passthrough::Eld` |
| webOS | PulseAudio | no | every sink lists `pcm` only |
| webOS | NDL direct media | unknown | takes PCM, MP3 and Opus for the app, AC-3, E-AC-3 and TrueHD untouched is not measured |

The candidate order and its reasons are in `audio_policy.rs` (`plan_audio`, `TIER_ORDER`, `route_refusals`).
