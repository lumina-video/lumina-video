Name:           lumina-video-demo
Version:        0.1.0
Release:        1%{?dist}
Summary:        Hardware-accelerated video player demo for egui

License:        MIT OR Apache-2.0
URL:            https://github.com/lumina-video/lumina-video
Source0:        %{name}-%{version}.tar.gz

# Fedora Rust packaging macros (required for Koji/mock builds)
BuildRequires:  cargo-rpm-macros >= 24
BuildRequires:  rust-packaging
BuildRequires:  pkg-config
BuildRequires:  cmake
BuildRequires:  ffmpeg-free-devel
BuildRequires:  clang-devel
BuildRequires:  alsa-lib-devel
BuildRequires:  vulkan-headers
BuildRequires:  vulkan-loader-devel
BuildRequires:  wayland-devel
BuildRequires:  libxkbcommon-devel
BuildRequires:  libX11-devel
BuildRequires:  libXcursor-devel
BuildRequires:  libXrandr-devel
BuildRequires:  libXi-devel

# =============================================================================
# Runtime dependencies
# =============================================================================
Requires:       vulkan-loader

%description
lumina-video-demo is a demonstration application showcasing the lumina-video
video player library with zero-copy GPU rendering.

Features:
- FFmpeg video decoding
- Zero-copy GPU rendering on supported platforms
- HLS/m3u8 streaming support
- Subtitle support (SRT, WebVTT)

%prep
%autosetup
%cargo_prep

%build
%cargo_build --package lumina-video-demo

%install
install -D -m 755 target/release/lumina-video-demo %{buildroot}%{_bindir}/lumina-video-demo

%check
# Skip tests - they require display/GPU access not available in mock
# %cargo_test -- --package lumina-video-demo

%files
%license LICENSE
%doc README.md
%{_bindir}/lumina-video-demo

%changelog
* Mon Feb 02 2026 alltheseas <alltheseas@users.noreply.github.com> - 0.1.0-1
- Initial release
- Video playback with zero-copy GPU rendering
- FFmpeg backend for Linux
