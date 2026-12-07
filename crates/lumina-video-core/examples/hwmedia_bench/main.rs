#[cfg(all(target_os = "linux", feature = "gstreamer"))]
mod bench;

#[cfg(all(target_os = "linux", feature = "gstreamer"))]
fn main() {
    bench::main();
}

#[cfg(not(all(target_os = "linux", feature = "gstreamer")))]
fn main() {
    eprintln!("hwmedia_bench needs Linux and the gstreamer feature");
}
