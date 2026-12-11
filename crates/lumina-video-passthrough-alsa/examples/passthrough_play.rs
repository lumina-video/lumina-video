#[cfg(target_os = "linux")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::path::Path;

    use lumina_video_core::audio_passthrough::{
        plan_audio, AudioOutputCaps, AudioPlan, BitstreamReader, PassthroughPlayer, Pump,
    };
    use lumina_video_core::media_backend::default_providers;
    use lumina_video_passthrough_alsa::{read_proc_elds, AlsaPassthroughSink};

    let mut args = std::env::args().skip(1);
    let media = args
        .next()
        .ok_or("usage: passthrough_play <media> [alsa device]")?;
    let device = args.next();

    let elds = read_proc_elds(Path::new("/proc/asound"));
    for found in &elds {
        println!(
            "{}: {} {:?}",
            found.path.display(),
            found.eld.monitor_name,
            found.eld.caps()
        );
    }
    let caps = elds
        .first()
        .and_then(|f| f.eld.caps())
        .unwrap_or_else(AudioOutputCaps::default);
    let device = device
        .or_else(|| elds.first().map(|f| f.hdmi_device_hint()))
        .ok_or("no connected HDMI sink and no device given")?;

    let providers = default_providers().ok_or("no media backend built")?;
    let reader = BitstreamReader::open(&media, &providers, true)?;
    let plan = plan_audio(&reader.source(), &caps);
    println!("source {:?} plan {plan:?} device {device}", reader.source());
    let AudioPlan::Passthrough { .. } = plan else {
        println!("the sink takes PCM for this stream; decode it with AudioDecoder instead");
        return Ok(());
    };
    let mut player = PassthroughPlayer::open(reader, &caps, AlsaPassthroughSink::new(device))?;
    while player.pump()? == Pump::Wrote {}
    println!("played {:?}", player.position());
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() {}
