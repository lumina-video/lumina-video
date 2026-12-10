# Contributing to lumina-video

Thank you for your interest in contributing to lumina-video! This document provides guidelines and information for contributors.

## Code of Conduct

Be respectful and constructive. We're all here to build great software.

## Getting Started

### Prerequisites

- Rust 1.83+ (stable) — required by egui 0.31 and wgpu 24
- Platform-specific dependencies (see below)

### Setting Up Development Environment

1. **Clone the repository:**
   ```bash
   git clone https://github.com/lumina-video/lumina-video.git
   cd lumina-video
   ```

2. **Install platform dependencies:**

   **macOS** - AVFoundation and VideoToolbox are part of the system (see the FFmpeg note below)

   **Linux** - FFmpeg development libraries (demuxer, audio and software video decode):
   ```bash
   # Ubuntu/Debian
   sudo apt install libavcodec-dev libavformat-dev libavutil-dev libswscale-dev \
                    libswresample-dev libclang-dev libasound2-dev pkg-config

   # Fedora
   sudo dnf install ffmpeg-free-devel clang-devel alsa-lib-devel
   ```
   To build against the same LGPL only FFmpeg the releases ship, run `scripts/build-ffmpeg.sh <prefix>` and set `PKG_CONFIG_PATH=<prefix>/lib/pkgconfig`. A prefix outside the system library directories also needs `LD_LIBRARY_PATH=<prefix>/lib` (`DYLD_LIBRARY_PATH` on macOS) when you run `cargo test` or the binary, because Cargo does not add it to the runtime search path. The script needs `nasm`, `pkg-config`, `libgnutls28-dev`, `libdav1d-dev` and `libxml2-dev` (Debian names) installed first, and a relative prefix is resolved against the directory you run it from.

   **Windows** - FFmpeg is on by default, so the build needs an FFmpeg development package and LLVM:
   ```powershell
   choco install llvm -y
   # Build the LGPL FFmpeg from an MSVC and MSYS2 shell (see .github/workflows/package-ffmpeg.yml),
   # or unpack any shared FFmpeg 7 or 9 development build.
   $env:FFMPEG_DIR = "C:\path\to\ffmpeg"          # contains include\ and lib\
   $env:LIBCLANG_PATH = "C:\Program Files\LLVM\bin"
   $env:PATH = "$env:FFMPEG_DIR\bin;$env:PATH"    # so the tests find the FFmpeg DLLs
   ```
   Windows 11 with Media Foundation is still used for the native decoder (`--features windows-native-video`). Tests that make their own clips also need an `ffmpeg.exe` with libx264 and AAC on `PATH`.

   **macOS** - FFmpeg is on by default too: `brew install ffmpeg pkg-config`, or build the LGPL FFmpeg with `FFMPEG_TARGET_OS=macos scripts/build-ffmpeg.sh <prefix>`.

   **Optional: FFmpeg fallback** (if native decoders are unavailable):
   ```bash
   # macOS
   brew install ffmpeg

   # Ubuntu/Debian
   sudo apt install libavcodec-dev libavformat-dev libavutil-dev libswscale-dev
   ```

3. **Build and test:**
   ```bash
   # Platform-specific native decoders (recommended)
   cargo build --features macos-native-video    # macOS - VideoToolbox
   cargo build --features windows-native-video  # Windows - Media Foundation

   # FFmpeg is on by default in lumina-video-core; to build without it:
   cargo build -p lumina-video-core --no-default-features

   # Run tests
   cargo test
   ```

   **Android** - Cross-compilation (no explicit feature flag needed):
   ```bash
   # Install Android target
   rustup target add aarch64-linux-android

   # Build for Android (MediaCodec decoder is auto-included)
   cargo build --target aarch64-linux-android
   ```

   > **Note**: No features are enabled by default. You must explicitly enable a platform feature (except Android, which is target-based).

## Technical Resources

### Zero-Copy Video Architecture
- **High-level overview**: See `docs/ZERO-COPY.md` for platform-specific implementations
- **Platform guides**: `docs/ANDROID.md`, `docs/PLATFORMS.md`
- **A/V sync details**: `docs/AV-SYNC.md`

### Vulkan Development (Android/Linux Zero-Copy)
If you're working on Android or Linux zero-copy paths, you'll need Vulkan knowledge:

- **Quick reference**: `docs/VULKAN-REFERENCE.md` - Extensions used in this project
- **Official spec**: [Vulkan-Docs](https://github.com/KhronosGroup/Vulkan-Docs) - Full Vulkan specification
- **Extension registry**: [registry.khronos.org/vulkan](https://registry.khronos.org/vulkan/)

**Debugging tools**:
- Vulkan Validation Layers (`VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`)
- [RenderDoc](https://renderdoc.org/) - GPU frame capture
- [Android GPU Inspector](https://gpuinspector.dev/) - Real-time profiling

**Note**: Vulkan is only needed for the zero-copy import layer (android_vulkan.rs, linux_video.rs). The rest of the codebase uses wgpu's abstraction.

## Development Guidelines

### Code Style

We follow the standard Rust style guidelines with some project-specific rules:

1. **No `unwrap()` or `expect()` in production code**
   - Use `let ... else { return }` guards
   - Use proper error handling with `Result`
   - Test code may use `panic!()` with descriptive messages

   ```rust
   // Good
   let Some(frame) = queue.pop() else {
       return None;
   };

   // Bad
   let frame = queue.pop().unwrap();
   ```

2. **Use `parking_lot` instead of `std::sync`**
   - `parking_lot::Mutex` instead of `std::sync::Mutex`
   - `parking_lot::Condvar` instead of `std::sync::Condvar`
   - This eliminates `.lock().unwrap()` patterns

3. **Avoid over-engineering**
   - Only add features that are explicitly requested
   - Keep solutions simple and focused
   - Don't add abstractions for one-time operations

4. **Platform-specific code**
   - Use `#[cfg(target_os = "...")]` attributes
   - Keep platform code in separate files (e.g., `macos_video.rs`, `android_video.rs`)
   - Provide fallback implementations where possible

### Commit Messages

Use conventional commit format:

```
type(scope): description

[optional body]

[optional footer]
```

Types:
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `refactor`: Code refactoring
- `test`: Adding tests
- `chore`: Maintenance tasks

Examples:
```
feat(android): add ExoPlayer JNI bridge for video decoding

fix(frame_queue): prevent deadlock in Condvar wait

docs: update README with hardware acceleration info
```

### Pull Request Process

1. **Create a feature branch:**
   ```bash
   git checkout -b feat/your-feature-name
   ```

2. **Make your changes** following the code style guidelines

3. **Run tests:**
   ```bash
   cargo test
   cargo clippy -- -D warnings
   cargo fmt --check
   ```

4. **Push and create PR:**
   ```bash
   git push origin feat/your-feature-name
   ```

5. **PR Description should include:**
   - Summary of changes
   - Related issue numbers
   - Test plan
   - Screenshots/videos for UI changes

### Testing

- Write tests for new functionality
- Ensure existing tests pass
- Test on multiple platforms when possible

```bash
# Run all tests
cargo test

# Run specific test
cargo test test_frame_queue

# Run tests with output
cargo test -- --nocapture
```

## Architecture Overview

### Module Structure

```
crates/lumina-video/src/media/
├── video.rs             # Core types and traits
├── video_player.rs      # egui widget implementation
├── video_texture.rs     # GPU texture and shader management
├── frame_queue.rs       # Frame buffering and decode thread
├── triple_buffer.rs     # Lock-free triple buffering
├── network.rs           # HTTP streaming
├── audio.rs             # Audio playback
│
├── macos_video.rs       # macOS AVFoundation/VideoToolbox (native)
├── linux_video.rs       # Linux zero-copy metrics types
├── windows_video.rs     # Windows Media Foundation (native)
├── android_video.rs     # Android MediaCodec (native)
│
└── video_decoder.rs     # FFmpeg decoder (optional fallback)
```

### Key Abstractions

1. **`VideoDecoderBackend` trait** - Platform-agnostic decoder interface
2. **`FrameQueue`** - Thread-safe frame buffer
3. **`VideoPlayer`** - Main egui widget
4. **`VideoTexture`** - GPU texture management

### Threading Model

- **UI Thread**: Renders frames, handles user input
- **Decode Thread**: Decodes video frames, fills queue
- **Audio Thread**: Plays audio in sync with video

Communication uses `parking_lot` primitives and channels.

## Platform-Specific Development

### macOS

VideoToolbox integration requires:
- macOS 10.13+
- Xcode command line tools

### Windows

D3D11VA/DXVA2 integration requires:
- Windows 10+
- Visual Studio Build Tools

### Linux

Playback uses FFmpeg (see the install step above). Hardware decode on Linux is separate work (the hwmedia path).

### Android

ExoPlayer integration requires:
- Android NDK
- JNI knowledge
- Kotlin/Java for Android-side code

## Reporting Issues

### Bug Reports

Include:
1. Platform and version
2. Steps to reproduce
3. Expected vs actual behavior
4. Relevant logs or error messages
5. Video format/codec information

### Feature Requests

Include:
1. Use case description
2. Proposed API (if applicable)
3. Platform considerations

## License

By contributing, you agree that your contributions will be dual-licensed under MIT or Apache 2.0.

## Testing Needed

The following functionality is implemented but requires device testing:

### Linux Zero-Copy (DMABuf)

| Component | Validation Needed |
|-----------|-------------------|
| `import_dmabuf_multi_plane()` | VA-API decoded NV12 content |
| NV12 plane separation | Color accuracy vs CPU path |
| Shader YUV→RGB conversion | Visual comparison |

### Windows Zero-Copy

| Component | Validation Needed |
|-----------|-------------------|
| D3D11 shared handle import | NVIDIA, AMD, Intel GPUs |
| Media Foundation integration | Various GPU vendors |
| Fallback path | Edge cases |

### Android Zero-Copy

| Component | Validation Needed |
|-----------|-------------------|
| AHardwareBuffer → Vulkan (RGBA) | Various device GPU drivers |
| AHardwareBuffer YUV extraction | NV12 buffers from MediaCodec |
| Reference counting | Memory leak testing under load |

### General Validation

- 4K video playback performance
- Rapid seek operations
- Background/foreground transitions (Android)
- Multi-video playback

> If you can test on any of these platforms, please open an issue with your results!

## Questions?

Open a discussion or issue on GitHub.
