# HDR10, HLG and Dolby Vision

This is the design for HDR in lumina-video. Slices are built in the order of the last section, and each section says what is verified and what is not.

## The split

Lumina decodes and describes. The app decides the display.

Lumina does:

1. Deliver frames in their native bit depth (P010 or 10 bit planar), never down converted on the way to the GPU.
2. Attach a complete `ColourInfo` to every stream, and to every frame where it changes.
3. Convert and tone map in its own render path when the app says the display cannot show what the source is.
4. Render into the texture or surface the app gives it, in the format the app chose.

Lumina does not:

1. Read the display (EDID, DRM properties, DXGI output description, EDR headroom, Android display HDR capabilities).
2. Switch the HDMI link, the display mode or the OS HDR state.
3. Choose the swapchain format or colour space.
4. Negotiate anything with the display.

The app reads the display, switches it, and tells lumina the result with `DisplayCaps` and the current target.

For apps that want help with that, `display_probe` and `hdr_surface` in `lumina-video-core` are optional helpers the app calls itself: `parse_edid_hdr` reads the CTA 861 HDR static metadata and colorimetry blocks, `display_caps` turns the EDID and the surface colour spaces into `DisplayCaps`, `surface_format_for` picks the swapchain format and colour space for those caps, `output_hdr_metadata` builds the static metadata for what lumina will write (after tone mapping, not the source's), and on Linux `open_device_with_hdr_metadata` and `set_hdr_metadata` enable `VK_EXT_hdr_metadata` and set it on the app's swapchain. The app still creates and owns the surface.

## ColourInfo

One value per stream, plus a new value on a frame when anything in it changes. It is plain data in `lumina-video-core` (`colour.rs`), with no GPU or FFmpeg types in it.

| Field | Values |
|---|---|
| `primaries` | Bt709, Bt601, Bt2020, DisplayP3, Unspecified |
| `transfer` | Srgb, Bt709, Pq (ST 2084), Hlg (ARIB STD-B67), Linear, Unspecified |
| `matrix` | Bt709, Bt601, Bt2020NonConstant, Bt2020Constant, Identity, Ipt (Dolby Vision profile 5), Unspecified |
| `range` | Limited, Full, Unspecified |
| `bit_depth` | 8, 10, 12 |
| `mastering` | optional: red, green, blue and white point chromaticities, max and min luminance in nits (SMPTE ST 2086, SEI payload 137) |
| `content_light` | optional: MaxCLL and MaxFALL in nits (CTA 861.3, SEI payload 144) |
| `dynamic` | optional HDR10+ (ST 2094-40) metadata for the frame |
| `dolby_vision` | optional `DolbyVisionInfo` (below) |

Unspecified values are resolved by one pure function, `ColourInfo::resolved`, with a documented rule table: 10 bit with no tags and a 3840 or wider picture is treated as BT.2020 limited and a PQ transfer only when a mastering or MaxCLL record says HDR. Everything else untagged is BT.709 limited sRGB, which is what the current shader assumes.

Sources of the data:

| Source | Gives |
|---|---|
| Container colour box (`colr` nclx, Matroska Colour element) | primaries, transfer, matrix, range, mastering, MaxCLL and MaxFALL |
| Codec VUI in the SPS | the same four tags when the container has none |
| SEI 137, 144, 147 (HEVC and H.264) | mastering display, content light, alternative transfer (HLG compatibility) |
| SEI T.35 with country 0xB5, provider 0x003C, application 4 | HDR10+ per frame metadata |
| `dvcC` and `dvvC` boxes, Matroska `DOVIConfiguration` | the Dolby Vision configuration record, once per stream |
| HEVC NAL unit type 62 (RPU), 63 (enhancement layer) | the Dolby Vision RPU, per frame |
| AV1 metadata OBU type T.35 | HDR10+ and Dolby Vision RPU in AV1 |

On the FFmpeg path these come from codec parameters and frame side data (mastering display, content light level, dynamic HDR plus, Dolby Vision RPU and configuration). Native decoders (VideoToolbox, Media Foundation, MediaCodec, GStreamer) report their own subset, and lumina fills the rest by running the same parsers over the container boxes it already reads. The parsers are pure functions over bytes, written from the public bitstream documents (ETSI TS 103 572 for the RPU and the Dolby Vision profiles and levels document for the configuration record, CTA 861.3, SMPTE ST 2086 and ST 2094-40). No GPL code is read or copied, and no crate is added for them.

## DisplayCaps

Passed by the app, and changed by the app when the display changes (window moved to another monitor, HDR switched on in the OS).

| Field | Meaning |
|---|---|
| `kind` | Sdr, Hdr10, Hlg, Scrgb (linear half float, 1.0 is 80 nits) |
| `peak_nits` | peak luminance the app can show |
| `min_nits` | black level |
| `sdr_white_nits` | where the app wants SDR white placed when mixing with HDR (203 by default, BT.2408) |
| `dolby_vision_native` | the app's display path shows Dolby Vision itself (system player, licensed MediaCodec decoder) |
| `target` | `OutputTarget`: the encoding lumina must write into the app's texture (Srgb, Pq, Hlg, ScrgbLinear) and its primaries |

The decision table, a pure function `plan(ColourInfo, DisplayCaps) -> RenderPlan`, is the test surface:

| Source | Display | Plan |
|---|---|---|
| SDR (BT.709 or untagged) | any | convert matrix and range, write in the target encoding, no tone mapping |
| BT.601 SDR | any | same, BT.601 matrix |
| PQ | Sdr | tone map PQ to SDR (BT.2390), BT.2020 to BT.709 gamut map, sRGB encode |
| PQ | Hdr10 | pass through at PQ if the target is PQ; if the target peak is below the mastering peak, tone map PQ to PQ |
| PQ | Scrgb | PQ EOTF to nits, scale to the scRGB scale, tone map to `peak_nits` when it is lower than the source peak |
| HLG | Sdr | HLG OOTF with the system gamma, then sRGB encode |
| HLG | Hlg | pass through |
| HLG | Hdr10 | HLG inverse OETF and OOTF to display light for `peak_nits`, PQ encode |
| Dolby Vision 8.1, 7 (base layer), 8.4 | any | follow the base layer row above (HDR10 or HLG) |
| Dolby Vision 8.2 | any | base layer is SDR, SDR row |
| Dolby Vision 5 | any | see the profile 5 decision |
| Any dynamic metadata (HDR10+) | Hdr10 or Scrgb with tone mapping needed | use the frame's Bezier curve when parsed, else the static path |

## Who owns the swapchain

The app. Lumina never creates a surface and never picks the format.

Today the renderer builds its pipelines against `wgpu_render_state.target_format` (`video_texture.rs`), so the app already chooses the format, and an `Rgba16Float` or `Rgb10a2Unorm` target compiles. What is not possible today is telling the shader how to encode into it: the fragment shaders (`video.wgsl`, and the Vulkan pipeline in `zero_copy.rs`) write BT.709 values as if the target were sRGB, they have no BT.2020 matrix, they sample 8 bit textures only, and `YuvColorSpace` has four variants and no transfer. Changes needed:

1. A small uniform (`ColourUniforms`) carrying the matrix, range, bit depth scaling, transfer, mastering and target peaks, target encoding and the SDR white level, plus pipeline variants keyed on the source texture format.
2. `R16Unorm` and `Rg16Unorm` plane textures for 10 bit sources (values stored in the high bits, so the sampler returns the right fraction with no scaling), or `R16Uint` with explicit scaling where a device lacks the formats.
3. `DisplayCaps` and `set_display_caps` on the player, `ColourInfo` on the frames and on `MediaInfo`.

The wgpu path, the egui callback and the caller device render path all keep their shape. The app that owns the swapchain gives lumina a render pass with the app's format, and lumina writes the encoding named in `DisplayCaps::target`.

## What the app needs from lumina, and what lumina needs from the app

The app needs: `ColourInfo` of the current stream before the first frame (to pick the display mode before the picture appears), the same value again when a frame changes it, the mastering and content light values to put into the HDR output metadata, a way to ask whether lumina will tone map for the caps it is about to set, and a fixed list of target encodings lumina can write.

Lumina needs from the app: `DisplayCaps` before the first frame, a new value when the display changes, and the texture or pass in the format named in the caps. If the app gives nothing, lumina assumes Sdr with an sRGB target, which is today's behaviour and the safe one.

## Dolby Vision

Lumina uses the words Dolby Vision to label what the source file is. There is no logo.

### Detection

From the configuration record (`dvcC` or `dvvC`, 24 bytes): `dv_version_major`, `dv_version_minor`, `dv_profile` (7 bits), `dv_level` (6 bits), `rpu_present_flag`, `el_present_flag`, `bl_present_flag`, `dv_bl_signal_compatibility_id` (4 bits), then reserved bits. From the stream: RPU NAL units (HEVC type 62) and enhancement layer NAL units (type 63). When the configuration record is missing, the profile is inferred from the RPU and the base layer VUI, and the result is marked inferred.

`DolbyVisionInfo` holds the profile, level, `rpu_present`, `el_present`, `bl_compatibility` (the signal compatibility id) and a `Profile` enum with `Unknown(u8)`.

### Profile table

| Profile | Codec | Layers | Base layer | Enhancement | What lumina shows |
|---|---|---|---|---|---|
| 4 | HEVC | dual | SDR compatible | MEL or FEL | not planned, legacy, base layer shown as SDR if it decodes |
| 5 | HEVC | single | IPT-PQ-C2, no HDR10 base | none | not viewable without a Dolby Vision aware path, see below |
| 7 | HEVC | dual (Ultra HD Blu-ray) | HDR10 (PQ, BT.2020) | MEL or FEL | the base layer as HDR10, enhancement layer ignored |
| 8.1 | HEVC | single | HDR10 | none, RPU is optional metadata | HDR10 path, RPU parsed and reported |
| 8.2 | HEVC | single | SDR (BT.709) | none | SDR path |
| 8.4 | HEVC | single | HLG | none | HLG path |
| 9 | AVC | single | SDR | none | SDR path |
| 10.0, 10.1, 10.2, 10.4 | AV1 | single | none, HDR10, SDR, HLG by compatibility id | none | per compatibility id as for 5, 8.1, 8.2, 8.4 |

The compatibility id decides the path where the profile alone does not: 0 no compatible base (profile 5 and 10.0), 1 HDR10, 2 SDR, 4 HLG, and 6 for the Ultra HD Blu-ray HDR10 base of profile 7. The values are taken from the published configuration document and are rechecked against the parser fixtures in slice 1.

Profile 7 with a full enhancement layer (FEL) shows the base layer only. The result is the HDR10 picture the disc authors also ship, and is not the reconstructed 12 bit Dolby Vision picture. Lumina does not decode the enhancement layer. This is stated in `ColourInfo` as `dolby_vision.el_present` and is never hidden from the app.

### Profile 5 decision

Profile 5 has no HDR10 base: the decoded planes are IPT-PQ-C2 and look green and purple if treated as YCbCr. Viewing it needs the RPU reshaping: per component polynomial (and, for chroma, MMR) pivots and coefficients, then the IPT to LMS to RGB matrices, in the public RPU description. The decision, made with numbers:

| Option | Work | Accuracy we can prove |
|---|---|---|
| Show decoded planes as is | none | wrong colour, not acceptable |
| Implement polynomial and MMR reshaping plus the IPT to BT.2020 PQ conversion, then the normal tone mapping | the RPU parser already in slice 1 carries the mapping data; about 150 lines of shader and a CPU reference | tested: the CPU reference against the formulas in the document, round trips on synthetic ramps, determinism between CPU and GPU. Not tested: colour accuracy against Dolby's reference output, because no licensed test stream or reference renderer is available to us |
| Refuse profile 5 with a clear error | none | n/a |

Decision, made on what can be tested: lumina does not implement the profile 5 reshaping. The RPU header is parsed (type, format, profile and level fields, bit depths, range), but the mapping payload (polynomial pivots and coefficients, MMR coefficients, the non linear matrices) is not decoded, and no licensed stream or reference renderer is available to measure colour accuracy against. A guessed reshaping would show wrong colours with a confident label, which is worse than a refusal. So `ColorParams::from_colour` returns `PlanStatus::RefusedProfile5` for profile 5 and for any stream whose base layer is not viewable, never wrong colours. `DisplayCaps::allow_profile5_reshaping` exists so the app can say it accepts a labelled, uncertified reshaping once one is written; today it only changes the status to `RenderAfterProfile5Reshaping`, which still renders nothing. An app that wants profile 5 on screen today should hand the stream to a system player that does Dolby Vision (Apple platforms, a licensed Android decoder, the TV's own player).

### True Dolby Vision output

The display entering its Dolby Vision mode needs Dolby Vision signalling on the link, a licence and certified hardware. Lumina does not do this on any platform. Per platform:

| Platform | True Dolby Vision | Lumina |
|---|---|---|
| Linux DRM or Wayland | not available: no signalling API, no licensed decoder path | HDR10 and HLG output through the app's DRM or compositor path, base layer for DV |
| Windows | only through the OS HDR path with the Dolby Vision extension from the store installed, and the app uses the Media Foundation decoder that the extension provides | detects the extension is absent or present only when the app says so; otherwise HDR10 base layer |
| macOS and iOS | the system does it: AVFoundation hands frames to the display layer, which drives the display | on the native path the frames are the system's; `dolby_vision_native` is true, lumina describes the stream and does not touch the output |
| Android | MediaCodec decoders with the Dolby Vision codec profile when the device has a licensed decoder | selects the decoder by MIME `video/dolby-vision` only when the app sets `dolby_vision_native`, else the HEVC base layer |
| webOS | the TV's own player through NDL decodes and displays Dolby Vision | out of scope for the lumina render path; the app hands the stream to the TV player and lumina only describes it |

## HDR10+ and HLG

HDR10+ (SMPTE ST 2094-40): the SEI is parsed into `Hdr10PlusFrame` (application version, targeted system display peak, the maxscl values, distribution percentiles and the Bezier curve anchors). Two uses: tone mapping on the GPU with the frame's curve when lumina tone maps, and pass through to the app so it can forward the metadata to a display that accepts it. The first slice parses and reports; applying the curve is a measured addition to the tone mapping slice, not a promise.

HLG on an SDR display follows ITU-R BT.2100:

1. Inverse OETF per component: `E = x^2 / 3` for `x <= 0.5`, else `E = (exp((x - c) / a) + b) / 12`, with `a = 0.17883277`, `b = 0.28466892`, `c = 0.55991073`.
2. OOTF: `Ys = 0.2627 R + 0.6780 G + 0.0593 B` on the scene light, display light `F = Ys^(gamma - 1) * E * Lw`, with `gamma = 1.2 + 0.42 log10(Lw / 1000)` (extended for a peak other than 1000 nits) and `Lw` the display peak.
3. Gamut BT.2020 to BT.709, scale to `[0, 1]` on the SDR peak, sRGB encode.

## Tone mapping

PQ to SDR, or to a target peak given by the app: the BT.2390 EETF (the Hermite spline knee) in the PQ domain, applied to each component after the matrix, then the colour is gamut mapped by clipping in linear BT.709. Per component mapping desaturates very bright colours slightly; a luma based variant is the fallback if the stills show it.

Why BT.2390 and not BT.2446 method A:

1. It takes exactly the two inputs the brief names (mastering peak, target peak) plus the black levels, and degrades to the identity when the target is at least the source.
2. It works in the PQ domain, so the cost is two PQ transforms and a cubic, with no luma dependent chroma scaling.
3. BT.2446 A needs the crushed colour correction and a 100 nit reference white assumption, which is the wrong model for a peak chosen by the app. It stays a candidate for an optional mode if golden stills show highlight desaturation.

Formula, with `Lw` and `Lb` the source white and black, `Tw` and `Tb` the target, all passed through the PQ inverse EOTF to `Ew`, `Eb`, `Etw`, `Etb`:

```
e1       = (E' - Eb) / (Ew - Eb)
maxLum   = (Etw - Eb) / (Ew - Eb)
minLum   = (Etb - Eb) / (Ew - Eb)
ks       = 1.5 * maxLum - 0.5
t        = (e1 - ks) / (1 - ks)
p(e1)    = (2t^3 - 3t^2 + 1) ks + (t^3 - 2t^2 + t) (1 - ks) + (-2t^3 + 3t^2) maxLum
e2       = e1 for e1 < ks, else p(e1)
e3       = e2 + minLum (1 - e2)^4
E'out    = e3 (Ew - Eb) + Eb
```

PQ constants (ST 2084): `m1 = 2610/16384`, `m2 = 2523/4096 * 128`, `c1 = 3424/4096`, `c2 = 2413/4096 * 32`, `c3 = 2392/4096 * 32`.

### Cost per frame

Counted from the fragment path in `video.wgsl` for P010 PQ to SDR with gamut mapping (the most expensive plan), one fragment per output pixel. The four PQ peak conversions are done on the CPU once per draw and passed in the uniform, so they are not part of the per pixel count. The counts are read from the shader source, not from a hardware profiler, and no device timing is claimed.

| Item | Per pixel | 1080p (2,073,600 pixels) | 4K (8,294,400 pixels) |
|---|---|---|---|
| Pixels shaded | 1 | 2.07 M | 8.29 M |
| Texture samples (bilinear) | 2 (Y, UV) | 4.15 M | 16.6 M |
| pow calls | 9 (2 in each of 3 PQ EOTF, 1 in each of 3 sRGB encodes) | 18.7 M | 74.6 M |
| Other ALU ops | about 190 (matrix 24, BT.2390 spline 3 x 30, PQ EOTF rest 3 x 8, gamut 15, sRGB rest 3 x 6, selection 15) | 394 M | 1.58 G |

At 4K and 60 frames per second that is about 95 G simple ALU ops and 4.5 G pow calls per second. A modern desktop or phone class GPU does that inside a frame budget, so the shader stays one pass. A lookup table replacement is not built unless a real device misses its budget. The A/A and golden check on lavapipe measured a worst difference of 0 codes between the GPU render and the CPU reference at 8 bit output, so the tolerance in the test is 3 codes (about one code of rounding on each side plus one for the float path) and the test also asserts that two renders of the same frame are byte identical.

### CPU reference and golden tests

`lumina-video-core::tonemap` holds the same functions in Rust as pure `f32` functions (`pq_eotf`, `pq_inverse_eotf`, `bt2390`, `hlg_inverse_oetf`, `hlg_ootf`, `bt2020_to_bt709`, `srgb_encode`). The GPU shader is the same formulas in WGSL. Golden tests:

1. Known points: PQ code values for 0.1, 1, 100, 203, 1000, 10000 nits against the ST 2084 table.
2. Tone mapping invariants: monotonic, identity below the knee, maps source peak to target peak, black preserved.
3. A rendered ramp and colour bars at known nits through lavapipe, compared with the CPU reference. The tolerance is the A/A difference: the same render twice, and the CPU function against the GPU function on a grid of values, plus one code value for quantisation. The number is recorded in the test with its derivation.

## 10 bit frame delivery

New `PixelFormat` values `P010` (two planes, 16 bit little endian words with the value in the high 10 bits) and `Yuv420p10` (three planes, 16 bit words with the value in the low 10 bits). The software path (`ffmpeg_media.rs`) stops converting every other format to RGBA through the scaler for these two and copies planes as they are. The upload path creates `R16Unorm` and `Rg16Unorm` textures and for `Yuv420p10` applies the `65535 / 1023` scale as a uniform. Memory cost: twice the bytes of 8 bit, 6.2 MB for a 1080p P010 frame.

Hardware decode: the refusal of 10 bit video in the hwmedia route is a separate piece of work in this repository. This work does not change hwmedia. It only guarantees that when that route delivers P010 the frame type, the textures and the shaders accept it. The Linux zero copy import already knows the P010 DMABuf fourcc (`linux_video.rs`) and `zero_copy.rs` already lists `G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16`; those import paths get the same `ColourUniforms`.

## Per platform: what is possible and what lumina does

| Platform | Decode | HDR output through the app's swapchain | What lumina does here |
|---|---|---|---|
| Linux | FFmpeg software today, P010 frames; GStreamer VA-API where the driver gives P010 | The app does the DRM part: EDID HDR static metadata block, `HDR_OUTPUT_METADATA` blob, connector `max bpc`, and a PQ capable swapchain (Vulkan `VK_EXT_swapchain_colorspace`, `HDR10_ST2084_EXT`). Documented only, not done by lumina. | Renders into the app's texture in the encoding in `DisplayCaps`. Tone maps to SDR when the app says Sdr. |
| macOS | AVFoundation and VideoToolbox, 10 bit P010 surfaces, FFmpeg fallback | `CAMetalLayer` with `wantsExtendedDynamicRangeContent` and an extended linear colour space; the app reads `maximumExtendedDynamicRangeColorComponentValue` | Writes scRGB style linear values scaled by `sdr_white_nits` when the target is `ScrgbLinear`. Checked on the Mac with the ramp in slice 5. |
| iOS | VideoToolbox | The same EDR layer settings; headroom from `UIScreen` | Same as macOS. Compile check only. |
| Windows | Media Foundation, DXVA2, FFmpeg fallback | DXGI swapchain with `DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020` or `G10_NONE_P709` (scRGB) on an `R10G10B10A2` or `R16G16B16A16_FLOAT` swapchain; the app reads `IDXGIOutput6::GetDesc1` | Writes PQ or scRGB per the caps. Real display check only if the test box has an HDR display, otherwise compile check. |
| Android | MediaCodec, 10 bit through AHardwareBuffer | `Window.setColorMode(COLOR_MODE_HDR)` and the surface data space; the app reads `Display.getHdrCapabilities` | Writes PQ, HLG or SDR per the caps; compile check only. |
| Web | browser | canvas colour space | out of scope |

## Slices

1. `ColourInfo`, `DisplayCaps`, `OutputTarget`, `plan()`, and the parsers (mastering display SEI, content light SEI, HDR10+ SEI, Dolby Vision configuration record, RPU header) with synthetic fixtures made by hand from the specifications and by small x265 encodes of test patterns. Each parser test is a decision table. No copyrighted video is committed.
2. Native 10 bit delivery on the software path: the `PixelFormat` variants, the plane copy, the 16 bit textures, matrix BT.2020. Test: a generated 10 bit ramp survives to the texture with the exact code values.
3. The tone mapping shader and the CPU reference with golden tests, stills of colour bars and a ramp at known nits at 1280x720 and 390x844 in the egui demo, and compile checks of the Android and iOS builds.
4. Dolby Vision detection and base layer play, the profile table above as tests, profile 5 as the measured decision.
5. The per platform surface handoff in the demo, with the Mac and Windows checks named above.

## Status and verification

What exists and what was run. Every row is a test in `crates/lumina-video-core`.

| Piece | Where | Evidence |
|---|---|---|
| `ColourInfo`, `DisplayCaps`, `plan` decision tables | `colour.rs` | 13 unit tests, one per row of the tables above |
| SEI 137, 144, ST 2094-40, DOVI configuration, RPU header parsers | `colour_parse.rs` | decision tables, hostile input tests, a fixed seed loop of 20,000 mutated and random inputs that must not panic and must not return more payload bytes than the input holds |
| Stream level colour and Dolby Vision from the demuxer | `ffmpeg_media::stream_colour` | an x265 HDR10 file (mastering display and content light read from frame side data) and mp4 files with a `dvcC` box for profiles 5, 7, 8.1, 8.2 and 8.4 |
| Native 10 bit frames | `PixelFormat::P010`, `Yuv420p10`, `R16Unorm` and `Rg16Unorm` planes | plane readback keeps exact code values; an x265 10 bit file reaches the frame with codes that are not multiples of 4 |
| Tone mapping | `tonemap.rs`, `video.wgsl` | CPU reference unit tests, GPU against CPU on 64 ramp steps and 8 bars, worst difference 0 codes on lavapipe and on Metal |
| Float target | `Rgba16Float` render of PQ levels 0 to 1000 nits | scRGB value within 2 percent of nits over 80, on lavapipe and Metal |
| Plan to renderer | `ColorParams::from_colour` | Dolby Vision 8.1 and 7 files rendered through the plan, profile 5 refused |
| Stills | `tests/hdr_stills.rs` | 1280x720 and 390x844 bars and ramp, read by eye and asserted monotonic with distinct bars |

Run on: Linux with the lavapipe software renderer (both ICD and EGL variables set), and the Mac over ssh on its Metal GPU, headless, no window.

### Surface handoff per platform, as of this change

Lumina renders into the target format the app created and the encoding in `DisplayCaps::target`. What the app creates:

| Platform | App creates | `DisplayCaps` the app passes | Verified here |
|---|---|---|---|
| Linux | a PQ capable swapchain (`Rgb10a2Unorm` with `Bt2100Pq`), in the app; on Wayland the driver and compositor switch the link | `hdr10(peak)` with target `Pq`, or `sdr()` | on a real HDR display, see below |
| macOS | `CAMetalLayer` with `wantsExtendedDynamicRangeContent` and an extended linear colour space, format `Rgba16Float` | `scrgb(peak)` with `sdr_white_nits` | the `Rgba16Float` render on the Mac's Metal GPU; no window was opened, so the display EDR behaviour is unverified |
| iOS | the same EDR layer on a `CAMetalLayer` | `scrgb(headroom_nits)` | code and compile check only: the iOS target check fails on main as well, in the audio modules, and is unchanged by this work |
| Windows | a DXGI swapchain with `R10G10B10A2` and `DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020`, or `R16G16B16A16_FLOAT` with `G10_NONE_P709` | `hdr10(peak)` or `scrgb(peak)` | code and compile check only: the crate hits the same audio module errors as main on the test box, and no HDR display is attached there (see below) |
| Android | `Window.setColorMode(COLOR_MODE_HDR)` and a surface with the HDR data space | `hdr10(peak)` or `hlg(peak)` | code only: the Android target does not link from the Linux host, so it was not compiled |

### HDR10+ and HLG status

HDR10+ is read from the stream: the ST 2094-40 SEI in HEVC packets (length prefixed or Annex B, prefix and suffix SEI) is parsed and delivered as `ColourInfo::dynamic` on the frame with the same presentation time. The test builds the SEI by hand from the specification and inserts it into an x265 stream, because the x265 in the test environment has HDR10+ encoding compiled out. Applying the curve is not done: the shader tone maps with the static mastering peak, and `ToneMap::Bt2390 { dynamic: true }` only tells the app that per frame metadata is present. HDR10+ in AV1 metadata OBUs and HDR10+ from FFmpeg's side data struct are not read.

HLG, including Dolby Vision profile 8.4, is rendered by a test: a generated HLG stream is played through `ColorParams::from_colour` to an SDR target (system gamma OOTF), to an HLG target (passthrough) and to a PQ float target, and each is compared with the CPU reference on every pixel with flat chroma. The worst difference on the SDR target is 0 codes.

### Windows test box

Read only checks on the box: the NVIDIA GeForce RTX 2060 reports a 3840x1080 desktop, `dxdiag` reports `HDRSupport`, `ColorSpace` and `Luminance` as `Unknown`, there is no `VideoSettings` registry key and no monitor identity from WMI, and the only session is a disconnected RDP session. So no HDR capable display was found attached and enabled. The Windows swapchain path is therefore code and compile check only. No setting was changed and the user session was not touched.

### Verified or not, per platform

| Platform | Status |
|---|---|
| Linux render path | verified with the lavapipe software renderer |
| Linux DRM and compositor HDR output | verified on Hyprland with NVIDIA on a real display, see below |
| macOS render path | verified on the Metal GPU, headless |
| macOS EDR on a real window | code and compile check only |
| iOS | code and compile check only, and the iOS target does not build on main for reasons in the audio modules |
| Windows | code and compile check only, no HDR display attached |
| Android | code only, not compiled from this host |

## What is not covered

1. True Dolby Vision output on any platform.
2. The Dolby Vision enhancement layer (FEL reconstruction).
3. Colour accuracy of profile 5 against a Dolby reference, for lack of licensed streams.
4. HDR output on Linux compositors other than Hyprland, on Mesa drivers, on X11, and on a display that lists HLG.
5. The light that left the panel: no meter was used, so nits below are the signal sent, not measured luminance.
6. HDR through eframe: egui-wgpu 0.36 always configures the surface with the `Auto` colour space and an 8 bit format, so an egui app that embeds lumina stays SDR. The example below creates its own swapchain.

## Real display check on Linux (Hyprland, NVIDIA)

Run on 12 December 2026. Display: Samsung Odyssey G95SD on DisplayPort, 5120x1440 at 120 Hz. Its EDID HDR static metadata block lists SDR and PQ (no HLG), a desired maximum of 400 nits and a frame average of 248 nits, and the colorimetry block lists BT.2020 RGB. GPU: NVIDIA RTX PRO 6000 Blackwell, driver 595.112.07, Vulkan 1.4. Compositor: Hyprland 0.55.2, output configured SDR, `render:cm_enabled = 1` and `render:cm_auto_hdr = 1`. Every run was fullscreen for 5 seconds, one at a time, decode on the CPU.

### How the output reaches HDR

Nothing in Hyprland's configuration was changed. The chain that switches the link, read from `WAYLAND_DEBUG=client` and from the kernel connector properties:

1. The app creates a Vulkan swapchain with `VK_FORMAT_A2B10G10R10_UNORM_PACK32` (wgpu `Rgb10a2Unorm`) and `VK_COLOR_SPACE_HDR10_ST2084_EXT` (wgpu `SurfaceColorSpace::Bt2100Pq`, which enables `VK_EXT_swapchain_colorspace`).
2. The NVIDIA Vulkan driver binds `wp_color_manager_v1` itself and sends a parametric image description for the surface: `set_primaries_named(bt2020)`, `set_tf_named(st2084_pq)`, and the mastering primaries, mastering luminance, MaxCLL and MaxFALL from `vkSetHdrMetadataEXT` when the app set it.
3. With the surface fullscreen, `cm_auto_hdr` switches the connector to `Colorspace = BT2020_RGB` and an `HDR_OUTPUT_METADATA` blob with EOTF PQ. Hyprland fills that blob from the panel's EDID (400 nits, MaxCLL 400, MaxFALL 248), not from the client's metadata.
4. When the window closes, the connector returns to `Colorspace = Default` and no metadata.

The switch needs the surface to be fullscreen. Two later runs, made while another window was open on the same workspace, were placed tiled (1278x1394) instead of fullscreen; the swapchain and image description were the same, and the connector stayed `Default` with no metadata, so the PQ signal was shown through Hyprland's own SDR conversion. That is the `cm_auto_hdr` rule, not a lumina setting.

So on this stack an app needs no Wayland code: the swapchain colour space is the whole request. Before this change lumina had no way to make that request (the `DisplayCaps` side existed, the swapchain side was left to the app with no helper), and with egui's default surface (`Auto` colour space, 8 bit) the output stays SDR.

mpv 0.40 with libplacebo 7.349 and the user's `gpu-next`, `waylandvk`, `target-colorspace-hint` settings asks for the same thing: `Picked surface configuration 30: VK_FORMAT_A2R10G10B10_UNORM_PACK32 + VK_COLOR_SPACE_HDR10_ST2084_EXT`, with `VK_EXT_hdr_metadata` enabled. Its image description from the driver carries the source's values (`set_max_cll(1000)`, `set_mastering_luminance(0, 1000)`); lumina's carries the values after its tone mapping (`set_max_cll(400)`, `set_mastering_luminance(0, 400)`). The connector state was the same for both. The kernel log showed no Xid or DRM error during any run.

### What lumina wrote, read back from the swapchain

The example copies the swapchain image back after one second and compares sample points with the CPU reference in `tonemap.rs`. PQ chart mastered at 1000 nits (MaxCLL 1000), tone mapped by BT.2390 to the 400 nit panel:

| Patch | Source | Written (10 bit PQ code) | As nits |
|---|---|---|---|
| step | 0.1 nits | 63 | 0.1 |
| step | 10 nits | 307 | 10.1 |
| step | 100 nits | 520 | 100.2 |
| step | 203 nits (SDR white) | 594 | 202.9 |
| step | 400 nits | 668 | 401.5 |
| patch | 1000 nits | 668 | 401.5 |
| step | 2000, 4000, 10000 nits | 668 | 401.5 |
| red, green, blue | 203 nits, BT.2020 primaries | 594 on its channel, 2 or 0 on the others | 202.9 |

Worst difference from the CPU reference over all samples: 0.8 codes of 1023. The HDR10 clip (x265 at CRF 4, with mastering display and content light SEI) decoded by FFmpeg gave the same steps and clipped at the same 401.5 nits; its worst difference against the reference of the uncompressed chart was 2.6 codes, and 3.2 for the HLG clip, which is the encoder's loss.

HLG chart on the same panel: the panel does not list HLG, so `display_caps` gives `hdr10(400)` and the plan applies the HLG OOTF for a 400 nit display (system gamma 1.03) and writes PQ. HLG signal 0.5 came out at 30.7 nits, 0.75 (reference white) at 101 nits and 1.0 at 401.5 nits, all within 0.8 codes of the CPU reference.

mpv does it differently for HLG: it asks for `VK_COLOR_SPACE_HDR10_HLG_EXT` (`Picked surface configuration 31`), the driver sends `set_tf_named(hlg)`, and Hyprland converts HLG to PQ for the link itself. Lumina does the same when the app passes `DisplayCaps::hlg(400)` (`--caps hlg:400`): `Rgb10a2Unorm` with `Bt2100Hlg`, the plan is passthrough, the samples match the source codes within 0.8 codes, and the connector state is the same PQ link. Both routes worked; the probe picks the PQ route because the panel's EDID does not list HLG, so lumina's own OOTF for the panel's EDID peak decides the picture instead of the compositor's.

SDR: with `DisplayCaps::sdr()` the example picks `Rgba8Unorm` with `Srgb`; the driver sends an sRGB image description and the connector stayed `Default` with no metadata.

### What the real display showed, and the fix

The first run wrote PQ code 674 (424 nits) for a 2000 nit step and 721 (649 nits) for 4000 nits on a 400 nit panel. The BT.2390 curve was evaluated past the mastering peak, where the Hermite spline rises again. The input is now clamped to the mastering peak before the curve, in `tonemap.rs` and `video.wgsl`. Tests: `bt2390_clips_signal_above_the_mastering_peak_to_the_target_peak` (CPU) and `pq_above_the_mastering_peak_never_exceeds_the_target_peak_on_a_pq_target` (GPU on lavapipe), both failing before the fix.

Effect on SDR output: the SDR golden stills (`tonemapped` and `untonemapped` at 1280x720 and 390x844, and `hlg_to_sdr`) are byte identical to the previous revision on lavapipe. `pq_to_sdr` (a PQ source tone mapped to SDR) differs in 6 of 4096 pixels by at most 2 codes, at the brightest ramp pixels, which were above the 1000 nit mastering peak. SDR sources take the early return in the shader and are untouched.

### Compared with mpv

Both were captured with `grim`. On an HDR output Hyprland gives `grim` an 8 bit sRGB copy that it tone maps itself, so these numbers compare the two apps and are not what the panel showed.

| Patch | lumina | mpv, default | mpv, `--target-peak=400` |
|---|---|---|---|
| 1 nit step | 25 | 11 | 7 |
| 10 nit step | 93 | 62 | 53 |
| 100 nit step | 208 | 161 | 143 |
| 203 nit white patch | 241 255 255 | 199 223 211 | 179 197 188 |
| 400 nit step and above | 255 | 255 from 1000 nits | 236 at 1000, 255 from 4000 |

mpv computes the scene peak from the frame (`hdr-compute-peak`) and uses its own curve, so for this chart it maps more of the range below the panel peak and is darker in the mid tones in this capture. Lumina keeps every level below the BT.2390 knee (about 250 nits here) exactly where the source put it and rolls off only above it. Neither one clips below 400 nits. The two differ in tone curve choice; neither is wrong against the spec. `mpv` reported its target as `primaries bt.2020, gamma pq, max-luma 1000` for the PQ clip and `gamma hlg` for the HLG clip (`target-params` over IPC).

What was not observed: the light from the panel (no meter), and whether the panel itself applies its own tone mapping on top (it receives 400 nit metadata from Hyprland in both cases).

### Running it again

```
cargo run -p lumina-video-core --example hdr_display -- --chart pq --seconds 5
cargo run -p lumina-video-core --example hdr_display -- --chart hlg --seconds 5
cargo run -p lumina-video-core --example hdr_display -- --clip file.mp4 --seconds 5
cargo run -p lumina-video-core --example hdr_display -- --chart pq --caps sdr
python3 scripts/drm_hdr_state.py /dev/dri/card0 DP-1
```

The example prints the probed caps, the swapchain it asked for, the metadata it set, the plan and the sampled codes. `--caps hdr10:1000` or `--caps sdr` overrides the probe. `--connector` names the DRM connector whose EDID is read (default `DP-1`). `scripts/drm_hdr_state.py` prints the connector's `Colorspace` and `HDR_OUTPUT_METADATA` without taking DRM master, so it can run while the compositor owns the card.
