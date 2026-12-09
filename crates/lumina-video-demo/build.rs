fn main() {
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    match target_os.as_str() {
        "linux" => {
            println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN/lib");
            println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN/../lib");
        }
        "macos" => {
            println!("cargo:rustc-link-arg-bins=-Wl,-rpath,@executable_path/../Frameworks");
            println!("cargo:rustc-link-arg-bins=-Wl,-rpath,@executable_path/lib");
        }
        _ => {}
    }
    println!("cargo:rerun-if-changed=build.rs");
}
