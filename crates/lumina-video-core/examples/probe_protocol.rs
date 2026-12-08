use std::path::PathBuf;

use lumina_video_core::media_backend::default_providers;

fn main() {
    let url = std::env::args().nth(1).expect("usage: probe_protocol <url>");
    let providers = default_providers().expect("ffmpeg backend");
    match providers.demuxer.open(&url) {
        Ok(d) => println!("OPEN-OK streams={}", d.info().streams.len()),
        Err(e) => println!("OPEN-ERR {e}"),
    }
    let _ = PathBuf::new();
}
