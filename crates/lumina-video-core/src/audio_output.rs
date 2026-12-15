use std::sync::Mutex;

use cpal::traits::{DeviceTrait, HostTrait};

static PREFERRED: Mutex<Option<String>> = Mutex::new(None);
static NULL_OUTPUT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_null_output(on: bool) {
    NULL_OUTPUT.store(on, std::sync::atomic::Ordering::SeqCst);
}

pub fn null_output() -> bool {
    NULL_OUTPUT.load(std::sync::atomic::Ordering::SeqCst)
        || std::env::var_os("LUMINA_NULL_AUDIO").is_some()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputDevice {
    pub id: String,
    pub name: String,
    pub is_default: bool,
}

pub fn set_preferred_output(id: Option<String>) {
    *PREFERRED.lock().unwrap_or_else(|e| e.into_inner()) = id;
}

pub fn preferred_output() -> Option<String> {
    PREFERRED.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

pub fn output_devices() -> Vec<OutputDevice> {
    let host = cpal::default_host();
    let default_id = host
        .default_output_device()
        .and_then(|d| d.id().ok())
        .map(|i| i.to_string());
    let Ok(devices) = host.output_devices() else {
        return Vec::new();
    };
    devices
        .filter_map(|d| {
            let id = d.id().ok()?.to_string();
            let name = d
                .description()
                .map(|desc| desc.name().to_string())
                .unwrap_or_else(|_| id.clone());
            Some(OutputDevice {
                is_default: default_id.as_deref() == Some(id.as_str()),
                id,
                name,
            })
        })
        .collect()
}

pub fn alsa_output_id(pcm: &str) -> String {
    let playable = match pcm.strip_prefix("hw:") {
        Some(rest) => format!("plughw:{rest}"),
        None => pcm.to_string(),
    };
    format!("alsa:{playable}")
}

pub fn find_output_id(needle: &str) -> Option<String> {
    find_in(needle, &output_devices())
}

fn find_in(needle: &str, listed: &[OutputDevice]) -> Option<String> {
    let exact = listed.iter().find(|d| d.id == needle || d.id.ends_with(&format!(":{needle}")));
    exact
        .or_else(|| listed.iter().find(|d| d.id.contains(needle)))
        .map(|d| d.id.clone())
}

pub fn choose_device_id<'a>(wanted: Option<&str>, listed: &'a [OutputDevice]) -> Option<&'a OutputDevice> {
    wanted.and_then(|w| listed.iter().find(|d| d.id == w))
}

pub const PULSE_SOCKET_CANDIDATES: [&str; 2] = ["/var/run/pulse/native", "/run/pulse/native"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PulseChoice {
    FromEnvironment(String),
    Found(std::path::PathBuf),
    Unavailable(Vec<String>),
}

pub fn probe_pulse_socket(path: &std::path::Path) -> Result<(), String> {
    std::os::unix::net::UnixStream::connect(path)
        .map(|_| ())
        .map_err(|e| format!("{}: {e}", path.display()))
}

pub fn choose_pulse_server(
    pulse_server: Option<&str>,
    xdg_runtime_dir: Option<&str>,
    candidates: &[std::path::PathBuf],
    probe: impl Fn(&std::path::Path) -> Result<(), String>,
) -> PulseChoice {
    if let Some(server) = pulse_server.filter(|s| !s.is_empty()) {
        return PulseChoice::FromEnvironment(server.to_string());
    }
    let mut all: Vec<std::path::PathBuf> = Vec::new();
    if let Some(dir) = xdg_runtime_dir.filter(|d| !d.is_empty()) {
        all.push(std::path::Path::new(dir).join("pulse/native"));
    }
    all.extend(candidates.iter().cloned());
    let mut reasons = Vec::new();
    for path in all {
        match probe(&path) {
            Ok(()) => return PulseChoice::Found(path),
            Err(reason) => reasons.push(reason),
        }
    }
    PulseChoice::Unavailable(reasons)
}

pub fn dead_end_warning(host: &str, choice: &PulseChoice) -> Option<String> {
    if host == "ALSA" {
        if let PulseChoice::FromEnvironment(_) | PulseChoice::Found(_) = choice {
            return Some(format!(
                "audio host ALSA chosen while a PulseAudio server is reachable ({choice:?}): sound sent to ALSA may never reach the speakers"
            ));
        }
    }
    None
}

#[cfg(feature = "pulse-audio")]
#[allow(unsafe_code)]
pub fn system_host() -> cpal::Host {
    static CHOSEN: std::sync::OnceLock<cpal::HostId> = std::sync::OnceLock::new();
    let id = *CHOSEN.get_or_init(|| {
        let candidates: Vec<std::path::PathBuf> =
            PULSE_SOCKET_CANDIDATES.iter().map(std::path::PathBuf::from).collect();
        let choice = choose_pulse_server(
            std::env::var("PULSE_SERVER").ok().as_deref(),
            std::env::var("XDG_RUNTIME_DIR").ok().as_deref(),
            &candidates,
            probe_pulse_socket,
        );
        if let PulseChoice::Found(path) = &choice {
            unsafe { std::env::set_var("PULSE_SERVER", format!("unix:{}", path.display())) };
        }
        let hosts = cpal::available_hosts();
        let pulse_listed = hosts.contains(&cpal::HostId::PulseAudio);
        let mut chosen = cpal::default_host().id();
        let mut rejected: Vec<String> = Vec::new();
        if pulse_listed {
            match &choice {
                PulseChoice::Unavailable(reasons) => {
                    rejected.push(format!("PulseAudio: no server socket ({})", reasons.join("; ")));
                }
                _ => match cpal::host_from_id(cpal::HostId::PulseAudio) {
                    Ok(_) => chosen = cpal::HostId::PulseAudio,
                    Err(e) => {
                        let text = e.to_string();
                        tracing::error!("PulseAudio host refused to open: {text}");
                        rejected.push(format!("PulseAudio: server socket found but the host failed to open: {text}"));
                    }
                },
            }
        } else {
            rejected.push("PulseAudio: not built into this binary".to_string());
        }
        let name = chosen.name();
        tracing::info!("Audio host {name} chosen from {hosts:?}, PulseAudio server {choice:?}");
        for r in &rejected {
            tracing::info!("Audio host rejected: {r}");
        }
        if let Some(w) = dead_end_warning(name, &choice) {
            tracing::warn!("{w}");
        }
        chosen
    });
    cpal::host_from_id(id).unwrap_or_else(|_| cpal::default_host())
}

#[cfg(not(feature = "pulse-audio"))]
pub fn system_host() -> cpal::Host {
    cpal::default_host()
}

pub(crate) fn open_output_device(host: &cpal::Host) -> Result<cpal::Device, String> {
    if let Some(wanted) = preferred_output() {
        let found = host.output_devices().ok().and_then(|mut it| {
            it.find(|d| d.id().ok().map(|i| i.to_string()).as_deref() == Some(wanted.as_str()))
        });
        match found {
            Some(d) => return Ok(d),
            None => tracing::warn!("audio output {wanted} not found, using the system default"),
        }
    }
    host.default_output_device()
        .ok_or_else(|| "No audio output device available".to_string())
}

pub fn device_name_of(device: &cpal::Device) -> String {
    device
        .description()
        .map(|d| d.name().to_string())
        .or_else(|_| device.id().map(|i| i.to_string()))
        .unwrap_or_else(|_| "unknown".to_string())
}

pub fn tone(seconds: f32, hz: f32, level: f32, rate: u32, channels: u16) -> Vec<f32> {
    let frames = (seconds * rate as f32) as usize;
    (0..frames)
        .flat_map(|i| {
            let v = (i as f32 * hz * std::f32::consts::TAU / rate as f32).sin() * level;
            std::iter::repeat_n(v, usize::from(channels.max(1)))
        })
        .collect()
}

pub fn play_test_tone(
    device_id: Option<&str>,
    policy: &crate::audio_buffer::AudioBufferPolicy,
) -> Result<(), String> {
    use crate::audio::AudioHandle;
    use crate::audio_ring_buffer::RingBufferConfig;

    let host = cpal::default_host();
    let device = match device_id {
        Some(id) => host
            .output_devices()
            .map_err(|e| e.to_string())?
            .find(|d| d.id().ok().map(|i| i.to_string()).as_deref() == Some(id))
            .ok_or_else(|| format!("{id}: no such audio output"))?,
        None => open_output_device(&host)?,
    };
    let handle = AudioHandle::new();
    let (mut player, producer) = crate::audio::AudioPlayer::new_ring_buffer_on_device(
        device,
        RingBufferConfig::for_vod(48_000, 2),
        Some(handle.clone()),
        None,
        2,
        policy,
    )?;
    let rate = player.device_sample_rate();
    let channels = player.channels();
    handle.set_audio_format(rate, u32::from(channels));
    handle.set_audio_base_pts(std::time::Duration::ZERO);
    handle.start_playback_epoch();
    player.play();
    let samples = tone(1.0, 440.0, 0.3, rate, channels);
    for chunk in samples.chunks(4096) {
        while producer.fill_level() + chunk.len() > producer.capacity() {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        producer.write(chunk);
    }
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while handle.samples_played() < samples.len() as u64 && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    if handle.samples_played() == 0
        && !crate::audio_buffer::output_accepted(samples.len(), producer.fill_level())
    {
        return Err("the output accepted no samples".to_string());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};

    fn pretend_only(live: &'static str) -> impl Fn(&Path) -> Result<(), String> {
        move |p| {
            if p == Path::new(live) {
                Ok(())
            } else {
                Err(format!("{}: no such socket", p.display()))
            }
        }
    }

    #[test]
    fn with_no_pulse_server_in_the_environment_the_system_socket_is_found_and_chosen() {
        let dir = std::env::temp_dir().join(format!("lumina-pulse-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let socket = dir.join("native");
        let listener = std::os::unix::net::UnixListener::bind(&socket).unwrap();
        let candidates = vec![PathBuf::from("/nonexistent/pulse/native"), socket.clone()];
        let choice = choose_pulse_server(None, Some("/tmp/xdg-none"), &candidates, probe_pulse_socket);
        assert_eq!(choice, PulseChoice::Found(socket));
        drop(listener);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn an_environment_server_wins_and_a_missing_socket_lists_every_reason() {
        let candidates = vec![PathBuf::from("/a/native"), PathBuf::from("/b/native")];
        assert_eq!(
            choose_pulse_server(Some("unix:/x"), None, &candidates, pretend_only("/b/native")),
            PulseChoice::FromEnvironment("unix:/x".into())
        );
        assert_eq!(
            choose_pulse_server(None, None, &candidates, pretend_only("/b/native")),
            PulseChoice::Found(PathBuf::from("/b/native"))
        );
        match choose_pulse_server(None, Some("/run/user/1"), &candidates, pretend_only("/nowhere")) {
            PulseChoice::Unavailable(reasons) => assert_eq!(reasons.len(), 3, "{reasons:?}"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn alsa_beside_a_reachable_pulse_server_is_called_a_dead_end() {
        let found = PulseChoice::Found(PathBuf::from("/run/pulse/native"));
        assert!(dead_end_warning("ALSA", &found).is_some());
        assert!(dead_end_warning("PulseAudio", &found).is_none());
        assert!(dead_end_warning("ALSA", &PulseChoice::Unavailable(vec![])).is_none());
    }

    #[test]
    fn the_test_tone_has_one_value_per_channel_and_the_asked_length() {
        let t = tone(0.5, 440.0, 0.3, 48_000, 2);
        assert_eq!(t.len(), 48_000);
        assert!(t.chunks(2).all(|f| f[0] == f[1]));
        assert!(t.iter().any(|s| s.abs() > 0.29));
    }

    fn listed() -> Vec<OutputDevice> {
        vec![
            OutputDevice { id: "alsa:default".into(), name: "Default".into(), is_default: true },
            OutputDevice { id: "alsa:hw:1".into(), name: "HDMI".into(), is_default: false },
        ]
    }

    #[test]
    fn a_chosen_output_is_found_by_id_and_an_unknown_one_is_not() {
        let l = listed();
        assert_eq!(choose_device_id(Some("alsa:hw:1"), &l).map(|d| d.name.as_str()), Some("HDMI"));
        assert!(choose_device_id(Some("alsa:gone"), &l).is_none());
        assert!(choose_device_id(None, &l).is_none());
    }

    #[test]
    fn a_raw_hw_device_is_chosen_through_plughw_so_the_stream_is_converted() {
        assert_eq!(alsa_output_id("hw:CARD=vc4hdmi0,DEV=0"), "alsa:plughw:CARD=vc4hdmi0,DEV=0");
        assert_eq!(alsa_output_id("plughw:CARD=x,DEV=0"), "alsa:plughw:CARD=x,DEV=0");
        assert_eq!(alsa_output_id("default"), "alsa:default");
    }

    #[test]
    fn a_server_node_name_finds_the_device_whose_id_ends_with_it() {
        let l = vec![
            OutputDevice { id: "pipewire:alsa_output.hdmi".into(), name: "HDMI".into(), is_default: false },
            OutputDevice { id: "pipewire:tvb-null".into(), name: "Null".into(), is_default: false },
        ];
        assert_eq!(find_in("tvb-null", &l).as_deref(), Some("pipewire:tvb-null"));
        assert_eq!(find_in("hdmi", &l).as_deref(), Some("pipewire:alsa_output.hdmi"));
        assert_eq!(find_in("gone", &l), None);
    }

    #[test]
    fn the_preference_is_stored_and_cleared() {
        set_preferred_output(Some("alsa:hw:1".into()));
        assert_eq!(preferred_output().as_deref(), Some("alsa:hw:1"));
        set_preferred_output(None);
        assert_eq!(preferred_output(), None);
    }
}
