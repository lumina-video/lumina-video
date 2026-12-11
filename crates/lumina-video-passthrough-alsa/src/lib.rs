#[cfg(target_os = "linux")]
mod alsa_sink;
#[cfg(all(target_os = "linux", feature = "eld"))]
mod eld;

#[cfg(target_os = "linux")]
pub use alsa_sink::{iec958_device_name, AlsaPassthroughSink};
#[cfg(all(target_os = "linux", feature = "eld"))]
pub use eld::{read_proc_elds, ProcEld};
