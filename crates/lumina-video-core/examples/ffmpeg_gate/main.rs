#[cfg(not(target_os = "macos"))]
fn main() {}

#[cfg(target_os = "macos")]
mod gate;

#[cfg(target_os = "macos")]
fn main() {
    gate::run();
}
