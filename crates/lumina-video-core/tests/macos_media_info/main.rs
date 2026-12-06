#[cfg(target_os = "macos")]
#[path = "../common/mod.rs"]
mod common;

#[cfg(target_os = "macos")]
mod cases;

#[cfg(target_os = "macos")]
fn main() {
    cases::main();
}

#[cfg(not(target_os = "macos"))]
fn main() {}
