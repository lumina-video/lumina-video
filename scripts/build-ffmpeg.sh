#!/bin/bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
version=${FFMPEG_VERSION:-7.1.1}
default_sha256=733984395e0dbbe5c046abda2dc49a5544e7e0e1e2366bba849222ae9e3a03b1
if [ "$version" = 7.1.1 ]; then
    FFMPEG_SHA256=${FFMPEG_SHA256:-$default_sha256}
fi
prefix=${1:?usage: build-ffmpeg.sh <install prefix> [work dir]}
work=${2:-$(mktemp -d)}
target_os=${FFMPEG_TARGET_OS:-}

mkdir -p "$work" "$prefix"
prefix=$(cd "$prefix" && pwd)
work=$(cd "$work" && pwd)
cd "$work"

tarball="ffmpeg-${version}.tar.xz"
url="https://ffmpeg.org/releases/${tarball}"
if [ ! -f "$tarball" ]; then
    curl -fsSL -o "$tarball" "$url"
fi
if [ -z "${FFMPEG_SHA256:-}" ]; then
    echo "no SHA-256 is pinned for FFmpeg $version: set FFMPEG_SHA256 so the source is verified" >&2
    exit 1
fi
if command -v sha256sum >/dev/null 2>&1; then
    echo "${FFMPEG_SHA256}  ${tarball}" | sha256sum -c -
else
    echo "${FFMPEG_SHA256}  ${tarball}" | shasum -a 256 -c -
fi
tar xf "$tarball"
cd "ffmpeg-${version}"

configure_args=(
    "--prefix=$prefix"
    --disable-gpl
    --disable-nonfree
    --disable-version3
    --enable-shared
    --disable-static
    --disable-programs
    --disable-doc
    --disable-avdevice
    --disable-avfilter
    --disable-postproc
    --disable-everything
    --enable-swresample
    --enable-swscale
    --enable-pic
    --disable-autodetect
)

if [ "$target_os" = webos ]; then
    configure_args+=(
        --enable-protocol=file,http,tcp,hls,crypto
        --enable-demuxer=mov,matroska,mpegts,hls,ogg,flv,mp3,aac,wav,flac,avi,ac3,eac3,webvtt,srt,ass
        --enable-decoder=aac,aac_latm,mp3,mp3float,mp2,mp2float,opus,vorbis,flac,pcm_s16le,pcm_s24le,pcm_f32le,ac3,eac3,mov_text,subrip,webvtt,ass,ssa,srt,dvdsub,pgssub
        --enable-parser=h264,hevc,vp8,vp9,av1,aac,aac_latm,mpegaudio,opus,vorbis,flac,ac3,dca,mlp,mpeg4video
        --enable-bsf=h264_mp4toannexb,hevc_mp4toannexb,aac_adtstoasc,extract_extradata
        --enable-cross-compile --arch=arm --cpu=armv7-a --target-os=linux --cross-prefix=arm-linux-gnueabi-
    )
else
    configure_args+=(
        --enable-protocol=file,http,https,tcp,tls,crypto,hls
        --enable-demuxer=mov,matroska,mpegts,hls,dash,ogg,flv,mp3,aac,wav,flac,avi,ac3,eac3,webvtt,srt,ass
        --enable-decoder=h264,hevc,vp8,vp9,av1,libdav1d,mpeg4,mpeg2video,aac,aac_latm,mp3,mp3float,mp2,mp2float,opus,vorbis,flac,pcm_s16le,pcm_s24le,pcm_f32le,ac3,eac3,mov_text,subrip,webvtt,ass,ssa,srt,dvdsub,pgssub
        --enable-parser=h264,hevc,vp8,vp9,av1,aac,aac_latm,mpegaudio,opus,vorbis,flac,ac3,mpeg4video
        --enable-bsf=h264_mp4toannexb,hevc_mp4toannexb,aac_adtstoasc,extract_extradata
        --enable-libdav1d
        --enable-libxml2
    )
fi

case "$target_os" in
    webos)
        ;;
    windows)
        configure_args+=(--toolchain=msvc --arch=x86_64 --target-os=win64 --enable-schannel --extra-cflags=-MD)
        ;;
    macos)
        configure_args+=(--enable-securetransport)
        ;;
    *)
        configure_args+=(--enable-gnutls)
        ;;
esac

if [ -n "${FFMPEG_EXTRA_ARGS:-}" ]; then
    echo "FFMPEG_EXTRA_ARGS is not allowed: the build line is fixed" >&2
    exit 1
fi

./configure "${configure_args[@]}"
if [ "$target_os" != webos ]; then
    if ! grep -q '^#define CONFIG_HTTPS_PROTOCOL 1' config_components.h; then
        echo "the https protocol is not enabled: HLS and DASH over https would fail" >&2
        exit 1
    fi
    if ! grep -q '^#define CONFIG_DASH_DEMUXER 1' config_components.h; then
        echo "the dash demuxer is not enabled: libxml2 is missing" >&2
        exit 1
    fi
    if ! grep -q '^#define CONFIG_LIBDAV1D_DECODER 1' config_components.h; then
        echo "libdav1d is not enabled: there would be no software AV1 decoder" >&2
        exit 1
    fi
fi
printf '%s\n' "./configure ${configure_args[*]}" > "$prefix/CONFIGURE_LINE.txt"
make -j"${JOBS:-3}"
make install
if [ "$target_os" = webos ]; then
    rm -f "$prefix/include/libavutil/hwcontext_vulkan.h"
fi

printf '%s\n' "$version" > "$prefix/FFMPEG_VERSION.txt"
printf '%s\n' "$url" > "$prefix/SOURCE_URL.txt"
install -m 644 COPYING.LGPLv2.1 "$prefix/COPYING.LGPLv2.1"
if [ "$target_os" = windows ]; then
    for implib in "$prefix"/bin/*.lib; do
        [ -f "$implib" ] && mv "$implib" "$prefix/lib/"
    done
fi
"$here/check-ffmpeg-license.sh" "$prefix"
