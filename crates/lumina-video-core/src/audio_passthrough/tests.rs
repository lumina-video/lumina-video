use std::time::Duration;

use super::framing::{parse_dolby, parse_dts, DolbyFrame};
use super::*;

fn ac3_frame(bsmod: u8, fill: u8) -> Vec<u8> {
    let mut f = vec![fill; 128];
    f[0] = 0x0b;
    f[1] = 0x77;
    f[2] = 0x12;
    f[3] = 0x34;
    f[4] = 0x00;
    f[5] = (8 << 3) | bsmod;
    f
}

fn eac3_frame(strmtyp: u8, substream: u8, numblkscod: u8, words: usize, fill: u8) -> Vec<u8> {
    let frmsiz = words - 1;
    let mut f = vec![fill; words * 2];
    f[0] = 0x0b;
    f[1] = 0x77;
    f[2] = (strmtyp << 6) | (substream << 3) | ((frmsiz >> 8) as u8 & 0x07);
    f[3] = frmsiz as u8;
    f[4] = numblkscod << 4;
    f[5] = 16 << 3;
    f
}

fn dts_frame(samples: u32, bytes: usize, fill: u8) -> Vec<u8> {
    let nblks = samples / 32 - 1;
    let fsize = bytes - 1;
    let mut f = vec![fill; bytes];
    f[..4].copy_from_slice(&[0x7f, 0xfe, 0x80, 0x01]);
    f[4] = 0xfc | ((nblks >> 6) as u8 & 1);
    f[5] = ((nblks as u8 & 0x3f) << 2) | ((fsize >> 12) as u8 & 0x03);
    f[6] = (fsize >> 4) as u8;
    f[7] = ((fsize as u8 & 0x0f) << 4) | 0x0f;
    f
}

fn truehd_unit(bytes: usize, major: bool, fill: u8) -> Vec<u8> {
    let words = bytes / 2;
    let mut u = vec![fill; bytes];
    u[0] = 0x50 | ((words >> 8) as u8 & 0x0f);
    u[1] = words as u8;
    u[2] = 0;
    u[3] = 0;
    if major {
        u[4..8].copy_from_slice(&[0xf8, 0x72, 0x6f, 0xba]);
    }
    u
}

fn swapped(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for pair in data.chunks(2) {
        match pair {
            [a, b] => out.extend_from_slice(&[*b, *a]),
            [a] => out.extend_from_slice(&[0, *a]),
            _ => {}
        }
    }
    out
}

fn burst(pc: u16, pd: u16, payload: &[u8], period_frames: usize) -> Vec<u8> {
    let mut b = Vec::new();
    for w in [0xf872u16, 0x4e1f, pc, pd] {
        b.extend_from_slice(&w.to_le_bytes());
    }
    b.extend_from_slice(&swapped(payload));
    b.resize(period_frames * 4, 0);
    b
}

#[test]
fn ac3_frame_header_gives_size_rate_and_bsmod() {
    let DolbyFrame::Ac3(info) = parse_dolby(&ac3_frame(5, 0)).unwrap() else {
        panic!("not AC-3");
    };
    assert_eq!(info.bytes, 128);
    assert_eq!(info.sample_rate, 48_000);
    assert_eq!(info.bsmod, 5);
}

#[test]
fn ac3_at_44100_uses_the_odd_frame_size_bit() {
    let mut f = vec![0u8; 2000];
    f[..2].copy_from_slice(&[0x0b, 0x77]);
    f[4] = (1 << 6) | 0x1d;
    f[5] = 8 << 3;
    let DolbyFrame::Ac3(info) = parse_dolby(&f).unwrap() else {
        panic!("not AC-3");
    };
    assert_eq!(info.sample_rate, 44_100);
    assert_eq!(info.bytes, 1672);
}

#[test]
fn reduced_rate_ac3_reports_the_shifted_sample_rate() {
    for (bsid, rate) in [(8u8, 48_000), (9, 24_000), (10, 12_000)] {
        let mut f = ac3_frame(0, 0);
        f[5] = bsid << 3;
        let DolbyFrame::Ac3(info) = parse_dolby(&f).unwrap() else {
            panic!("not AC-3");
        };
        assert_eq!(info.sample_rate, rate, "bsid {bsid}");
        assert_eq!(info.bytes, 128, "bsid {bsid}");
    }
}

#[test]
fn ac3_burst_is_preamble_swapped_payload_and_zero_fill_to_1536_frames() {
    let frame = ac3_frame(2, 0xa5);
    let mut packer = Iec61937Packer::new(BitstreamCodec::Ac3, 48_000).unwrap();
    let mut out = Vec::new();
    packer.push(&frame, &mut out).unwrap();
    assert_eq!(out.len(), 1536 * 4);
    assert_eq!(&out[..8], &[0x72, 0xf8, 0x1f, 0x4e, 0x01, 0x02, 0x00, 0x04]);
    assert_eq!(&out[8..12], &[0x77, 0x0b, 0x34, 0x12]);
    assert_eq!(out, burst(0x0201, 1024, &frame, 1536));
    assert_eq!(packer.duration_of(out.len()), Duration::from_millis(32));
}

#[test]
fn ac3_packer_refuses_a_rate_change() {
    let mut packer = Iec61937Packer::new(BitstreamCodec::Ac3, 44_100).unwrap();
    let err = packer.push(&ac3_frame(0, 0), &mut Vec::new()).unwrap_err();
    assert_eq!(
        err,
        PackError::RateChanged {
            expected: 44_100,
            found: 48_000
        }
    );
}

#[test]
fn ac3_packer_refuses_a_truncated_frame() {
    let frame = ac3_frame(0, 0);
    let mut packer = Iec61937Packer::new(BitstreamCodec::Ac3, 48_000).unwrap();
    let err = packer.push(&frame[..100], &mut Vec::new()).unwrap_err();
    assert_eq!(err, PackError::Framing(FramingError::Truncated));
}

#[test]
fn eac3_gathers_six_blocks_into_one_burst_of_6144_frames_at_four_times_the_rate() {
    let a = eac3_frame(0, 0, 1, 100, 0x11);
    let b = eac3_frame(0, 0, 1, 90, 0x22);
    let c = eac3_frame(0, 0, 1, 80, 0x33);
    let d = eac3_frame(0, 0, 1, 70, 0x44);
    let mut packer = Iec61937Packer::new(BitstreamCodec::Eac3, 48_000).unwrap();
    assert_eq!(
        packer.carrier(),
        Carrier {
            sample_rate: 192_000,
            channels: 2
        }
    );
    let mut out = Vec::new();
    for f in [&a, &b, &c] {
        packer.push(f, &mut out).unwrap();
    }
    assert!(out.is_empty());
    packer.push(&d, &mut out).unwrap();
    let joined = [a.clone(), b.clone(), c.clone()].concat();
    assert_eq!(out, burst(21, joined.len() as u16, &joined, 6144));
    assert_eq!(packer.duration_of(out.len()), Duration::from_millis(32));
    out.clear();
    packer.finish(&mut out).unwrap();
    assert_eq!(out, burst(21, d.len() as u16, &d, 6144));
}

#[test]
fn eac3_dependent_substream_rides_in_the_burst_of_its_independent_frame() {
    let ind = eac3_frame(0, 0, 3, 200, 0x10);
    let dep = eac3_frame(1, 0, 3, 120, 0x20);
    let next = eac3_frame(0, 0, 3, 200, 0x30);
    let mut packer = Iec61937Packer::new(BitstreamCodec::Eac3, 48_000).unwrap();
    let mut out = Vec::new();
    packer
        .push(&[ind.clone(), dep.clone()].concat(), &mut out)
        .unwrap();
    assert!(out.is_empty());
    packer.push(&next, &mut out).unwrap();
    let joined = [ind, dep].concat();
    assert_eq!(out, burst(21, joined.len() as u16, &joined, 6144));
}

#[test]
fn eac3_dependent_frames_without_an_independent_one_cannot_grow_the_gather() {
    let dep = eac3_frame(1, 0, 3, 1000, 0x20);
    let mut packer = Iec61937Packer::new(BitstreamCodec::Eac3, 48_000).unwrap();
    let mut out = Vec::new();
    for _ in 0..64 {
        packer.push(&dep, &mut out).unwrap();
    }
    assert!(out.is_empty());
    let ind = eac3_frame(0, 0, 3, 200, 0x10);
    packer.push(&ind, &mut out).unwrap();
    packer.finish(&mut out).unwrap();
    assert_eq!(out, burst(21, ind.len() as u16, &ind, 6144));
}

#[test]
fn an_eac3_group_larger_than_one_burst_is_refused_before_it_is_gathered() {
    let ind = eac3_frame(0, 0, 0, 2000, 0x10);
    let dep = eac3_frame(1, 0, 0, 2000, 0x20);
    let mut packer = Iec61937Packer::new(BitstreamCodec::Eac3, 48_000).unwrap();
    let mut out = Vec::new();
    packer.push(&ind, &mut out).unwrap();
    let mut refused = false;
    for _ in 0..8 {
        if let Err(e) = packer.push(&dep, &mut out) {
            assert!(matches!(e, PackError::TooLarge { .. }), "{e:?}");
            refused = true;
        }
    }
    assert!(refused, "a 36 kB group was gathered");
    let next = eac3_frame(0, 0, 3, 200, 0x30);
    packer.push(&next, &mut out).unwrap();
    packer.finish(&mut out).unwrap();
    assert_eq!(out, burst(21, next.len() as u16, &next, 6144));
}

#[test]
fn eac3_at_32k_has_no_carrier() {
    assert!(matches!(
        Iec61937Packer::new(BitstreamCodec::Eac3, 32_000),
        Err(PackError::UnsupportedRate(32_000))
    ));
}

#[test]
fn dts_header_gives_samples_and_core_size() {
    let info = parse_dts(&dts_frame(512, 1006, 0)).unwrap();
    assert_eq!(info.samples, 512);
    assert_eq!(info.core_bytes, 1006);
}

#[test]
fn dts_types_one_to_three_take_their_period_from_the_frame_length() {
    for (samples, pc) in [(512u32, 11u16), (1024, 12), (2048, 13)] {
        let frame = dts_frame(samples, 1006, 0x5a);
        let mut packer = Iec61937Packer::new(BitstreamCodec::Dts, 48_000).unwrap();
        let mut out = Vec::new();
        packer.push(&frame, &mut out).unwrap();
        assert_eq!(
            out,
            burst(pc, 1006 * 8, &frame, samples as usize),
            "{samples}"
        );
    }
}

#[test]
fn a_dts_frame_that_fills_the_period_goes_out_without_a_preamble() {
    let frame = dts_frame(512, 2048, 0x5a);
    let mut packer = Iec61937Packer::new(BitstreamCodec::Dts, 48_000).unwrap();
    let mut out = Vec::new();
    packer.push(&frame, &mut out).unwrap();
    assert_eq!(out, swapped(&frame));
}

#[test]
fn dts_hd_burst_carries_the_start_code_and_the_whole_frame_on_an_hbr_carrier() {
    let core = dts_frame(512, 1006, 0x5a);
    let ext = vec![0x64, 0x58, 0x20, 0x25, 1, 2, 3, 4];
    let frame = [core, ext].concat();
    let mut packer = Iec61937Packer::new(BitstreamCodec::DtsHd, 48_000).unwrap();
    assert_eq!(
        packer.carrier(),
        Carrier {
            sample_rate: 192_000,
            channels: 8
        }
    );
    let mut out = Vec::new();
    packer.push(&frame, &mut out).unwrap();
    let mut payload = vec![1, 0, 0, 0, 0, 0, 0, 0, 0xfe, 0xfe];
    payload.extend_from_slice(&(frame.len() as u16).to_be_bytes());
    payload.extend_from_slice(&frame);
    assert_eq!(
        out,
        burst(17 | (4 << 8), payload.len() as u16, &payload, 8192)
    );
    assert_eq!(out.len() % 16, 0);
    assert_eq!(
        packer.duration_of(out.len()),
        Duration::from_nanos(10_666_666)
    );
}

#[test]
fn truehd_units_land_on_the_mat_grid_with_start_middle_and_end_codes() {
    let units: Vec<Vec<u8>> = (0..24)
        .map(|i| truehd_unit(if i == 0 { 200 } else { 40 }, i == 0, i as u8 + 1))
        .collect();
    let mut packer = Iec61937Packer::new(BitstreamCodec::TrueHd, 48_000).unwrap();
    let mut out = Vec::new();
    for (i, u) in units.iter().enumerate() {
        packer.push(u, &mut out).unwrap();
        if i < 23 {
            assert!(out.is_empty(), "burst before unit 24");
        }
    }
    assert_eq!(out.len(), 61_440);
    let mut mat = vec![0u8; 61_424];
    mat[..20].copy_from_slice(&[
        0x07, 0x9e, 0x00, 0x03, 0x84, 0x01, 0x01, 0x01, 0x80, 0x00, 0x56, 0xa5, 0x3b, 0xf4, 0x81,
        0x83, 0x49, 0x80, 0x77, 0xe0,
    ]);
    mat[30_708..30_720].copy_from_slice(&[
        0xc3, 0xc1, 0x42, 0x49, 0x3b, 0xfa, 0x82, 0x83, 0x49, 0x80, 0x77, 0xe0,
    ]);
    mat[61_408..].copy_from_slice(&[
        0xc3, 0xc2, 0xc0, 0xc4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x97, 0x11,
    ]);
    for (i, u) in units.iter().enumerate() {
        let at = if i == 0 { 20 } else { i * 2560 };
        mat[at..at + u.len()].copy_from_slice(u);
    }
    assert_eq!(out, burst(22, 61_424, &mat, 15_360));
}

#[test]
fn a_truehd_unit_that_crosses_the_middle_code_is_split_around_it() {
    let mut packer = Iec61937Packer::new(BitstreamCodec::TrueHd, 48_000).unwrap();
    let mut out = Vec::new();
    for i in 0..11 {
        packer.push(&truehd_unit(40, i == 0, 1), &mut out).unwrap();
    }
    let big = truehd_unit(3_000, false, 0x77);
    packer.push(&big, &mut out).unwrap();
    for _ in 12..24 {
        packer.push(&truehd_unit(40, false, 2), &mut out).unwrap();
    }
    assert_eq!(out.len(), 61_440);
    let payload = swapped(&out[8..8 + 61_424]);
    let first = 30_708 - 28_160;
    assert_eq!(&payload[28_160..30_708], &big[..first]);
    assert_eq!(&payload[30_708..30_712], &[0xc3, 0xc1, 0x42, 0x49]);
    assert_eq!(&payload[30_720..30_720 + big.len() - first], &big[first..]);
}

#[test]
fn finish_flushes_a_partial_mat_frame() {
    let mut packer = Iec61937Packer::new(BitstreamCodec::TrueHd, 48_000).unwrap();
    let mut out = Vec::new();
    packer.push(&truehd_unit(40, true, 1), &mut out).unwrap();
    assert!(out.is_empty());
    packer.finish(&mut out).unwrap();
    assert_eq!(out.len(), 61_440);
    assert_eq!(&out[4..8], &[22, 0, 0xf0, 0xef]);
}

#[test]
fn reset_drops_a_half_gathered_burst() {
    let mut packer = Iec61937Packer::new(BitstreamCodec::Eac3, 48_000).unwrap();
    let mut out = Vec::new();
    packer.push(&eac3_frame(0, 0, 1, 100, 1), &mut out).unwrap();
    packer.reset();
    packer.finish(&mut out).unwrap();
    assert!(out.is_empty());
}

#[test]
fn pause_bursts_cover_the_gap_with_type_3_and_a_gap_length() {
    let mut packer = Iec61937Packer::new(BitstreamCodec::Ac3, 48_000).unwrap();
    let mut out = Vec::new();
    packer.pause(Duration::from_millis(32), &mut out);
    assert_eq!(out.len(), 1536 * 4);
    let first = &out[..12];
    assert_eq!(
        first,
        &[0x72, 0xf8, 0x1f, 0x4e, 0x03, 0x00, 0x20, 0x00, 0x00, 0x06, 0x00, 0x00]
    );
    assert!(out.chunks(12).all(|b| b == first));
}

#[test]
fn pause_bursts_fill_whole_frames_of_an_hbr_carrier() {
    let mut packer = Iec61937Packer::new(BitstreamCodec::TrueHd, 48_000).unwrap();
    let mut out = Vec::new();
    packer.pause(Duration::from_millis(1), &mut out);
    assert_eq!(out.len() % 16, 0);
    assert!(packer.duration_of(out.len()) >= Duration::from_millis(1));
}

fn sad(coding: u8, channels: u8, rates: u8) -> [u8; 3] {
    [(coding << 3) | (channels - 1), rates, 0]
}

#[test]
fn caps_from_short_audio_descriptors() {
    let sads = [
        sad(1, 8, 0x7f),
        sad(2, 6, 0x07),
        sad(10, 8, 0x06),
        sad(7, 6, 0x06),
        sad(12, 8, 0x14),
    ]
    .concat();
    let caps = AudioOutputCaps::from_short_audio_descriptors(&sads);
    assert_eq!(
        caps.pcm_layouts,
        vec![
            ChannelLayout::Stereo,
            ChannelLayout::Surround51,
            ChannelLayout::Surround71
        ]
    );
    assert_eq!(caps.max_carrier_rate, 192_000);
    assert!(caps.hbr);
    assert_eq!(
        caps.passthrough,
        vec![
            BitstreamCodec::Ac3,
            BitstreamCodec::Eac3,
            BitstreamCodec::Dts,
            BitstreamCodec::TrueHd
        ]
    );
}

#[test]
fn a_stereo_only_monitor_gives_stereo_pcm_caps() {
    let caps = AudioOutputCaps::from_short_audio_descriptors(&sad(1, 2, 0x07));
    assert_eq!(caps.pcm_layouts, vec![ChannelLayout::Stereo]);
    assert_eq!(caps.pcm_rates, vec![32_000, 44_100, 48_000]);
    assert!(caps.passthrough.is_empty());
    assert!(!caps.hbr);
}

fn receiver() -> AudioOutputCaps {
    AudioOutputCaps {
        pcm_layouts: vec![
            ChannelLayout::Stereo,
            ChannelLayout::Surround51,
            ChannelLayout::Surround71,
        ],
        pcm_rates: vec![44_100, 48_000, 96_000, 192_000],
        passthrough: vec![
            BitstreamCodec::Ac3,
            BitstreamCodec::Eac3,
            BitstreamCodec::Dts,
            BitstreamCodec::DtsHd,
            BitstreamCodec::TrueHd,
        ],
        max_carrier_rate: 192_000,
        hbr: true,
    }
}

fn src(codec: Option<BitstreamCodec>, channels: u16, rate: u32) -> AudioSource {
    AudioSource {
        codec,
        channels,
        sample_rate: rate,
    }
}

fn pass(codec: BitstreamCodec, rate: u32, channels: u16) -> AudioPlan {
    AudioPlan::Passthrough {
        codec,
        carrier: Carrier {
            sample_rate: rate,
            channels,
        },
    }
}

fn pcm(layout: ChannelLayout, rate: u32) -> AudioPlan {
    AudioPlan::Pcm {
        layout,
        sample_rate: rate,
    }
}

#[test]
fn plan_decision_table() {
    use BitstreamCodec::*;
    use ChannelLayout::*;
    let full = receiver();
    let ac3_only = AudioOutputCaps {
        passthrough: vec![Ac3, Dts],
        max_carrier_rate: 48_000,
        hbr: false,
        ..receiver()
    };
    let no_hbr = AudioOutputCaps {
        hbr: false,
        ..receiver()
    };
    let stereo_tv = AudioOutputCaps::default();
    let cases = [
        (src(Some(Ac3), 6, 48_000), &full, pass(Ac3, 48_000, 2)),
        (src(Some(Eac3), 6, 48_000), &full, pass(Eac3, 192_000, 2)),
        (
            src(Some(Eac3), 6, 48_000),
            &ac3_only,
            pcm(Surround51, 48_000),
        ),
        (src(Some(Eac3), 6, 32_000), &full, pcm(Surround51, 44_100)),
        (src(Some(Dts), 6, 48_000), &full, pass(Dts, 48_000, 2)),
        (src(Some(DtsHd), 8, 48_000), &full, pass(DtsHd, 192_000, 8)),
        (src(Some(DtsHd), 8, 48_000), &ac3_only, pass(Dts, 48_000, 2)),
        (src(Some(DtsHd), 8, 48_000), &no_hbr, pass(Dts, 48_000, 2)),
        (src(Some(DtsHd), 8, 96_000), &no_hbr, pass(Dts, 48_000, 2)),
        (src(Some(DtsHd), 8, 88_200), &no_hbr, pass(Dts, 44_100, 2)),
        (
            src(Some(TrueHd), 8, 48_000),
            &full,
            pass(TrueHd, 192_000, 8),
        ),
        (
            src(Some(TrueHd), 8, 48_000),
            &no_hbr,
            pcm(Surround71, 48_000),
        ),
        (
            src(Some(TrueHd), 8, 96_000),
            &ac3_only,
            pcm(Surround71, 96_000),
        ),
        (src(Some(Ac3), 6, 48_000), &stereo_tv, pcm(Stereo, 48_000)),
        (src(None, 6, 48_000), &full, pcm(Surround51, 48_000)),
        (src(None, 8, 48_000), &full, pcm(Surround71, 48_000)),
        (src(None, 2, 44_100), &full, pcm(Stereo, 44_100)),
        (src(None, 1, 48_000), &full, pcm(Stereo, 48_000)),
        (src(None, 8, 48_000), &stereo_tv, pcm(Stereo, 48_000)),
        (src(None, 2, 22_050), &full, pcm(Stereo, 44_100)),
        (src(None, 2, 384_000), &full, pcm(Stereo, 192_000)),
    ];
    for (source, caps, want) in cases {
        assert_eq!(plan_audio(&source, caps), want, "{source:?}");
    }
}

#[test]
fn codec_names_map_to_bitstream_codecs() {
    assert_eq!(
        BitstreamCodec::from_codec_name("ac3", None),
        Some(BitstreamCodec::Ac3)
    );
    assert_eq!(
        BitstreamCodec::from_codec_name("eac3", None),
        Some(BitstreamCodec::Eac3)
    );
    assert_eq!(
        BitstreamCodec::from_codec_name("dts", Some("DTS")),
        Some(BitstreamCodec::Dts)
    );
    assert_eq!(
        BitstreamCodec::from_codec_name("dts", Some("DTS(HD_MA)")),
        Some(BitstreamCodec::DtsHd)
    );
    assert_eq!(
        BitstreamCodec::from_codec_name("dts", Some("DTS(Default)")),
        Some(BitstreamCodec::Dts)
    );
    assert_eq!(
        BitstreamCodec::from_codec_name("truehd", None),
        Some(BitstreamCodec::TrueHd)
    );
    assert_eq!(BitstreamCodec::from_codec_name("aac", None), None);
}

#[test]
fn pcm_output_channels_follow_the_plan_and_the_device() {
    let six = AudioSource {
        codec: Some(BitstreamCodec::Ac3),
        channels: 6,
        sample_rate: 48_000,
    };
    let eight = AudioSource {
        codec: None,
        channels: 8,
        sample_rate: 48_000,
    };
    let stereo_tv = AudioOutputCaps::default();
    let surround = receiver();
    assert_eq!(pcm_output_channels(&six, &stereo_tv, 8), 2);
    assert_eq!(pcm_output_channels(&six, &surround, 8), 6);
    assert_eq!(pcm_output_channels(&six, &surround, 2), 2);
    assert_eq!(pcm_output_channels(&eight, &surround, 8), 8);
    assert_eq!(pcm_output_channels(&eight, &surround, 6), 6);
    assert_eq!(pcm_output_channels(&eight, &surround, 7), 6);
    assert_eq!(pcm_output_channels(&eight, &surround, 1), 1);
}

const MONITOR_ELD: &str = "monitor_present\t\t1
eld_valid\t\t1
codec_pin_nid\t\t0x4
monitor_name\t\tDP MONITOR
connection_type\t\tDisplayPort
speakers\t\t[0x1] FL/FR
sad_count\t\t1
sad0_coding_type\t[0x1] LPCM
sad0_channels\t\t2
sad0_rates\t\t[0xe0] 32000 44100 48000
sad0_bits\t\t[0xe0000] 16 20 24
";

const RECEIVER_ELD: &str = "monitor_present\t\t1
eld_valid\t\t1
monitor_name\t\tAV RECEIVER
connection_type\t\tHDMI
sad_count\t\t5
sad0_coding_type\t[0x1] LPCM
sad0_channels\t\t8
sad0_rates\t\t[0x1ee0] 32000 44100 48000 88200 96000 176400 192000
sad0_bits\t\t[0xe0000] 16 20 24
sad1_coding_type\t[0x2] AC-3
sad1_channels\t\t6
sad1_rates\t\t[0xe0] 32000 44100 48000
sad1_max_bitrate\t640000
sad2_coding_type\t[0x7] DTS
sad2_channels\t\t6
sad2_rates\t\t[0xc0] 44100 48000
sad3_coding_type\t[0xa] E-AC-3/DD+ (Dolby Digital Plus)
sad3_channels\t\t8
sad3_rates\t\t[0xc0] 44100 48000
sad4_coding_type\t[0xc] MLP (Dolby TrueHD)
sad4_channels\t\t8
sad4_rates\t\t[0x1080] 48000 192000
";

#[test]
fn a_stereo_monitor_eld_from_proc_gives_stereo_pcm_only() {
    let eld = Eld::parse_proc_text(MONITOR_ELD);
    assert!(eld.connected);
    assert_eq!(eld.monitor_name, "DP MONITOR");
    assert_eq!(eld.sads, vec![(1 << 3) | 1, 0x07, 0]);
    let caps = eld.caps().unwrap();
    assert_eq!(caps.pcm_layouts, vec![ChannelLayout::Stereo]);
    assert_eq!(caps.pcm_rates, vec![32_000, 44_100, 48_000]);
    assert!(caps.passthrough.is_empty());
    let source = AudioSource {
        codec: Some(BitstreamCodec::Eac3),
        channels: 6,
        sample_rate: 48_000,
    };
    assert_eq!(
        plan_audio(&source, &caps),
        AudioPlan::Pcm {
            layout: ChannelLayout::Stereo,
            sample_rate: 48_000
        }
    );
}

#[test]
fn a_receiver_eld_from_proc_lists_every_bitstream() {
    let caps = Eld::parse_proc_text(RECEIVER_ELD).caps().unwrap();
    assert_eq!(caps.pcm_layouts.last(), Some(&ChannelLayout::Surround71));
    assert_eq!(caps.max_carrier_rate, 192_000);
    assert!(caps.hbr);
    assert_eq!(
        caps.passthrough,
        vec![
            BitstreamCodec::Ac3,
            BitstreamCodec::Dts,
            BitstreamCodec::Eac3,
            BitstreamCodec::TrueHd
        ]
    );
}

#[test]
fn an_unplugged_port_has_no_caps() {
    let eld = Eld::parse_proc_text("monitor_present\t\t0\neld_valid\t\t0\n");
    assert!(!eld.connected);
    assert_eq!(eld.caps(), None);
}

#[test]
fn a_binary_eld_gives_its_name_and_descriptors() {
    let name = b"AVR";
    let sads = [sad(1, 8, 0x7f), sad(10, 8, 0x06)].concat();
    let mut baseline = vec![0u8; 16];
    baseline[0] = name.len() as u8;
    baseline[1] = ((sads.len() / 3) as u8) << 4;
    baseline.extend_from_slice(name);
    baseline.extend_from_slice(&sads);
    while !baseline.len().is_multiple_of(4) {
        baseline.push(0);
    }
    let mut eld = vec![2 << 3, 0, (baseline.len() / 4) as u8, 0];
    eld.extend_from_slice(&baseline);
    let parsed = Eld::parse_binary(&eld).unwrap();
    assert_eq!(parsed.monitor_name, "AVR");
    assert_eq!(parsed.sads, sads);
    assert_eq!(
        parsed.caps().unwrap().passthrough,
        vec![BitstreamCodec::Eac3]
    );
    assert_eq!(Eld::parse_binary(&eld[..10]), None);
    assert_eq!(Eld::parse_binary(&[0u8; 20]), None);
}

#[test]
fn descriptors_are_typed_with_channels_and_rates() {
    let eld = Eld::parse_proc_text(RECEIVER_ELD);
    let sads = eld.descriptors();
    assert_eq!(sads[0].format, EldFormat::Lpcm);
    assert_eq!(sads[0].max_channels, 8);
    assert_eq!(sads[0].rates_hz.len(), 7);
    assert_eq!(sads[1].format, EldFormat::Ac3);
    assert_eq!(sads[4].format, EldFormat::TrueHd);
    assert_eq!(
        eld.bitstreams(),
        vec![EldFormat::Ac3, EldFormat::Dts, EldFormat::Eac3, EldFormat::TrueHd]
    );
    assert!(eld.accepts(EldFormat::TrueHd));
    assert!(!eld.accepts(EldFormat::DtsHd));
}

#[test]
fn speakers_and_sync_delay_come_from_the_proc_text() {
    let text = "monitor_present\t\t1\neld_valid\t\t1\nmonitor_name\t\tAVR\naudio_sync_delay\t40\nspeakers\t\t[0x4f] FL/FR LFE FC RL/RR RLC/RRC\nsad_count\t\t1\nsad0_coding_type\t[0x1] LPCM\nsad0_channels\t\t8\nsad0_rates\t\t[0xe0] 32000 44100 48000\n";
    let eld = Eld::parse_proc_text(text);
    assert_eq!(eld.audio_sync_delay_ms, 40);
    assert_eq!(eld.speakers, 0x4f);
    assert_eq!(eld.speaker_channels(), 8);
    assert_eq!(eld.layout(), EldLayout::Surround71);
}

#[test]
fn the_pcm_channel_limit_caps_the_layout_and_labels_read_like_the_screen() {
    let eld = Eld::from_descriptors(
        "AVR",
        true,
        0x4f,
        0,
        &[
            EldSad {
                format: EldFormat::Lpcm,
                max_channels: 6,
                rates_hz: vec![48_000],
            },
            EldSad {
                format: EldFormat::Eac3,
                max_channels: 8,
                rates_hz: vec![48_000],
            },
            EldSad {
                format: EldFormat::TrueHd,
                max_channels: 8,
                rates_hz: vec![48_000],
            },
        ],
    );
    assert_eq!(eld.layout(), EldLayout::Surround51);
    assert_eq!(eld.accepts_summary(), "PCM 5.1, DD+, TrueHD");
    assert_eq!(eld.accepts_compact(), "PCM 5.1, DD+, TrueHD");
    assert_eq!(EldFormat::Eac3.label(), "Dolby Digital Plus");
    assert_eq!(EldLayout::from_channels(7), EldLayout::Surround51);
    assert_eq!(EldLayout::Surround71.channels(), 8);
    assert_eq!(EldLayout::Surround71.label(), "7.1");
}

#[test]
fn proc_text_without_a_valid_eld_is_none_and_the_monitor_flag_is_readable() {
    let text = "monitor_present\t\t0\neld_valid\t\t0\n";
    assert_eq!(Eld::parse_proc(text), None);
    assert_eq!(Eld::proc_monitor_present(text), Some(false));
    assert_eq!(Eld::proc_monitor_present(RECEIVER_ELD), Some(true));
    assert!(Eld::parse_proc(RECEIVER_ELD).is_some());
    assert_eq!(Eld::parse_proc(""), None);
}
