#[cfg(target_os = "windows")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let caps = lumina_video_passthrough::wasapi_caps()?;
    println!("{caps:?}");
    Ok(())
}

#[cfg(not(target_os = "windows"))]
fn main() {}
