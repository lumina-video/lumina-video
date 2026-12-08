#[cfg(all(target_os = "linux", feature = "gstreamer"))]
mod bench;

#[cfg(all(target_os = "linux", feature = "gstreamer"))]
fn main() -> std::process::ExitCode {
    bench::main();
    std::process::ExitCode::SUCCESS
}

#[cfg(not(all(target_os = "linux", feature = "gstreamer")))]
fn main() -> std::process::ExitCode {
    eprintln!("hwmedia_bench needs Linux and the gstreamer feature");
    std::process::ExitCode::FAILURE
}
