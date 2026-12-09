#!/bin/bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
prefix=${1:?usage: build-ffmpeg-windows.sh <install prefix> <deps dir> [work dir]}
deps=${2:?usage: build-ffmpeg-windows.sh <install prefix> <deps dir> [work dir]}
work=${3:-}

triplet=x64-windows-static-md
vcpkg_ref=${VCPKG_REF:-2026.10.16}

export MSYS2_ARG_CONV_EXCL='*'

if ! command -v cl >/dev/null 2>&1; then
    echo "cl.exe is not on the path: run this from an environment set up with vcvars64.bat" >&2
    exit 1
fi

is_msvc_link() {
    local banner
    banner=$(link 2>&1 || true)
    printf '%s' "$banner" | head -n 3 | grep -qi 'microsoft'
}

if ! is_msvc_link; then
    gnu_link=$(command -v link || true)
    if [ -n "$gnu_link" ] && [ -f "$gnu_link" ]; then
        mv "$gnu_link" "${gnu_link%.exe}-gnu.exe"
    fi
    if ! is_msvc_link; then
        echo "link is not the MSVC linker, so FFmpeg would link with the wrong tool" >&2
        exit 1
    fi
fi

mkdir -p "$deps" "$prefix"
deps=$(cd "$deps" && pwd)
native_deps=$(cygpath -m "$deps")

if [ ! -d "$deps/vcpkg" ]; then
    git clone --quiet https://github.com/microsoft/vcpkg.git "$deps/vcpkg"
fi
git -C "$deps/vcpkg" checkout --quiet "$vcpkg_ref"
if [ ! -f "$deps/vcpkg/vcpkg.exe" ]; then
    (cd "$deps/vcpkg" && cmd.exe /d /c bootstrap-vcpkg.bat -disableMetrics < /dev/null)
fi
if [ ! -f "$deps/vcpkg/vcpkg.exe" ]; then
    echo "vcpkg bootstrap did not produce vcpkg.exe" >&2
    exit 1
fi

mkdir -p "$deps/triplets"
{
    printf 'set(VCPKG_TARGET_ARCHITECTURE x64)\n'
    printf 'set(VCPKG_CRT_LINKAGE dynamic)\n'
    printf 'set(VCPKG_LIBRARY_LINKAGE static)\n'
    if [ -n "${VCPKG_MSVC_TOOLSET:-}" ]; then
        printf 'set(VCPKG_PLATFORM_TOOLSET_VERSION %s)\n' "$VCPKG_MSVC_TOOLSET"
    fi
} > "$deps/triplets/$triplet.cmake"

"$deps/vcpkg/vcpkg.exe" install \
    "dav1d" \
    "libxml2[core]" \
    --triplet "$triplet" \
    --overlay-triplets="$native_deps/triplets" \
    --x-install-root="$native_deps/installed"

root=$(cygpath -u "$native_deps/installed/$triplet")
export PKG_CONFIG_PATH="$root/lib/pkgconfig"
export INCLUDE="$(cygpath -w "$root/include");$(cygpath -w "$root/include/libxml2");${INCLUDE:-}"
export LIB="$(cygpath -w "$root/lib");${LIB:-}"

for pc in dav1d libxml-2.0; do
    if ! pkg-config --exists "$pc"; then
        echo "pkg-config cannot find $pc under $PKG_CONFIG_PATH" >&2
        exit 1
    fi
done

FFMPEG_TARGET_OS=windows exec "$here/build-ffmpeg.sh" "$prefix" ${work:+"$work"}
