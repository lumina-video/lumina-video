#[cfg(all(target_os = "linux", feature = "alsa"))]
mod alsa;
#[cfg(all(target_os = "linux", feature = "eld"))]
mod eld;
#[cfg(all(target_os = "windows", feature = "wasapi"))]
mod wasapi;
mod wave_format;

#[cfg(all(target_os = "linux", feature = "alsa"))]
pub use alsa::{iec958_device_name, AlsaPassthroughSink};
#[cfg(all(target_os = "linux", feature = "eld"))]
pub use eld::{read_proc_elds, ProcEld};
#[cfg(all(target_os = "windows", feature = "wasapi"))]
pub use wasapi::{wasapi_caps, WasapiPassthroughSink};
pub use wave_format::{iec61937_wave_format, Iec61937WaveFormat};
