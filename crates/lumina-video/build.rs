//! Build script for lumina-video
//!
//! ## macOS
//! Requires one-time setup: run `./scripts/setup-macos-ffmpeg.sh`
//! This installs FFmpeg and sets SDKROOT for bindgen.

fn main() {
    #[cfg(target_os = "macos")]
    {
        if std::env::var("SDKROOT").is_err() {
            println!("cargo:warning=SDKROOT not set. Build will fail with 'errno.h not found'.");
            println!("cargo:warning=Run: ./scripts/setup-macos-ffmpeg.sh");
            println!(
                "cargo:warning=Or manually: export SDKROOT=$(xcrun --sdk macosx --show-sdk-path)"
            );
        }
    }

    println!("cargo:rerun-if-env-changed=SDKROOT");
}
