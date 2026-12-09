#[cfg(all(target_os = "linux", feature = "ffmpeg"))]
mod bench;

#[cfg(all(target_os = "linux", feature = "ffmpeg"))]
fn main() -> std::process::ExitCode {
    bench::main();
    std::process::ExitCode::SUCCESS
}

#[cfg(not(all(target_os = "linux", feature = "ffmpeg")))]
fn main() -> std::process::ExitCode {
    eprintln!("hwmedia_bench needs Linux and the ffmpeg feature");
    std::process::ExitCode::FAILURE
}
