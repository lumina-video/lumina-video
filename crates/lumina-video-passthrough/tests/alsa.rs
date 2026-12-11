#![cfg(all(target_os = "linux", feature = "alsa"))]

use std::path::{Path, PathBuf};
use std::process::Command;

use lumina_video_core::audio_passthrough::{
    AudioOutputCaps, BitstreamCodec, BitstreamReader, Carrier, ChannelLayout, Iec61937Packer,
    PassthroughPlayer, PassthroughSink, Pump,
};
use lumina_video_core::media_backend::default_providers;
use lumina_video_passthrough::{iec958_device_name, AlsaPassthroughSink};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("lumina-alsa-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn ffmpeg_present() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .output()
        .is_ok_and(|o| o.status.success())
}

fn ac3_file(dir: &Path) -> PathBuf {
    let out = dir.join("tone.mkv");
    let ok = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-y"])
        .args(["-f", "lavfi", "-i", "sine=f=440:r=48000:d=0.5"])
        .args(["-ac", "6", "-c:a", "ac3"])
        .arg(&out)
        .status()
        .is_ok_and(|s| s.success());
    assert!(ok);
    out
}

fn caps() -> AudioOutputCaps {
    AudioOutputCaps {
        pcm_layouts: vec![ChannelLayout::Stereo],
        pcm_rates: vec![48_000],
        passthrough: vec![BitstreamCodec::Ac3],
        max_carrier_rate: 48_000,
        hbr: false,
    }
}

#[test]
fn device_names_carry_the_non_audio_bit_for_hdmi_and_iec958() {
    let ac3 = Carrier {
        sample_rate: 48_000,
        channels: 2,
    };
    let eac3 = Carrier {
        sample_rate: 192_000,
        channels: 2,
    };
    assert_eq!(
        iec958_device_name("hdmi:CARD=NVidia,DEV=0", ac3),
        "hdmi:CARD=NVidia,DEV=0,AES0=0x06,AES1=0x82,AES2=0x00,AES3=0x02"
    );
    assert_eq!(
        iec958_device_name("iec958", eac3),
        "iec958:AES0=0x06,AES1=0x82,AES2=0x00,AES3=0x0e"
    );
    assert_eq!(iec958_device_name("null", ac3), "null");
    assert_eq!(iec958_device_name("plughw:1,3", ac3), "plughw:1,3");
}

#[test]
fn the_alsa_file_device_receives_the_bursts_unchanged() {
    if !ffmpeg_present() {
        return;
    }
    let dir = scratch("file");
    let media = ac3_file(&dir);
    let raw = dir.join("out.raw");
    let device = format!("file:FILE={},FORMAT=raw", raw.display());
    let providers = default_providers().unwrap();
    let reader = BitstreamReader::open(media.to_str().unwrap(), &providers, true).unwrap();
    let mut player =
        PassthroughPlayer::open(reader, &caps(), AlsaPassthroughSink::new(device)).unwrap();
    while player.pump().unwrap() == Pump::Wrote {}
    let position = player.position().unwrap();
    let (_, sink) = player.into_parts();
    drop(sink);

    let mut expected = Vec::new();
    let mut packer = Iec61937Packer::new(BitstreamCodec::Ac3, 48_000).unwrap();
    let mut again = BitstreamReader::open(media.to_str().unwrap(), &providers, true).unwrap();
    while let Some(frame) = again.read().unwrap() {
        packer.push(frame.data(), &mut expected).unwrap();
    }
    let written = std::fs::read(&raw).unwrap();
    assert_eq!(written.len(), expected.len());
    assert!(written == expected, "bytes changed on the way through ALSA");
    assert!(position.as_millis() >= 490, "{position:?}");
}

#[test]
fn the_null_device_opens_at_every_carrier_and_reports_a_delay() {
    for carrier in [
        Carrier {
            sample_rate: 48_000,
            channels: 2,
        },
        Carrier {
            sample_rate: 192_000,
            channels: 2,
        },
        Carrier {
            sample_rate: 192_000,
            channels: 8,
        },
    ] {
        let mut sink = AlsaPassthroughSink::new("null");
        sink.open(carrier).unwrap();
        let mut packer = Iec61937Packer::new(
            if carrier.channels == 8 {
                BitstreamCodec::TrueHd
            } else {
                BitstreamCodec::Ac3
            },
            48_000,
        )
        .unwrap();
        let mut out = Vec::new();
        packer.pause(std::time::Duration::from_millis(20), &mut out);
        sink.write(&out).unwrap();
        assert!(sink.delay().is_some());
        assert!(sink.write(&out[..out.len() - 2]).is_err());
        sink.close();
        assert!(sink.write(&out).is_err());
    }
}

#[test]
fn a_device_that_does_not_exist_fails_to_open() {
    let mut sink = AlsaPassthroughSink::new("hdmi:CARD=NoSuchCard,DEV=9");
    assert!(sink
        .open(Carrier {
            sample_rate: 48_000,
            channels: 2
        })
        .is_err());
}

#[cfg(feature = "eld")]
#[test]
fn proc_eld_files_are_read_from_a_card_tree() {
    use lumina_video_passthrough::read_proc_elds;
    let root = scratch("proc");
    let card = root.join("card3");
    std::fs::create_dir_all(&card).unwrap();
    std::fs::write(
        card.join("eld#0.0"),
        "monitor_present\t\t1\neld_valid\t\t1\nmonitor_name\t\tAVR\nsad0_coding_type\t[0x1] LPCM\nsad0_channels\t\t8\nsad0_rates\t\t[0x1ee0] 32000\nsad1_coding_type\t[0x2] AC-3\nsad1_channels\t\t6\nsad1_rates\t\t[0xe0] 48000\n",
    )
    .unwrap();
    std::fs::write(
        card.join("eld#0.1"),
        "monitor_present\t\t0\neld_valid\t\t0\n",
    )
    .unwrap();
    std::fs::write(card.join("codec#0"), "not an eld").unwrap();
    let found = read_proc_elds(&root);
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].card, 3);
    assert_eq!(found[0].hdmi_device_hint(), "hdmi:CARD=3");
    let caps = found[0].eld.caps().unwrap();
    assert_eq!(caps.passthrough, vec![BitstreamCodec::Ac3]);
    assert!(caps.hbr);
    assert!(read_proc_elds(&root.join("missing")).is_empty());
}
