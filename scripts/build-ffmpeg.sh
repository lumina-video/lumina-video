#!/bin/bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
version=${FFMPEG_VERSION:-7.1.1}
prefix=${1:?usage: build-ffmpeg.sh <install prefix> [work dir]}
work=${2:-$(mktemp -d)}
target_os=${FFMPEG_TARGET_OS:-}

mkdir -p "$work" "$prefix"
cd "$work"

tarball="ffmpeg-${version}.tar.xz"
url="https://ffmpeg.org/releases/${tarball}"
if [ ! -f "$tarball" ]; then
    curl -fsSL -o "$tarball" "$url"
fi
if [ -n "${FFMPEG_SHA256:-}" ]; then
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
    --enable-protocol=file,http,https,tcp,tls,crypto,hls
    --enable-demuxer=mov,matroska,mpegts,hls,dash,ogg,flv,mp3,aac,wav,flac,avi,ac3,eac3,webvtt,srt,ass
    --enable-decoder=h264,hevc,vp8,vp9,av1,mpeg4,mpeg2video,aac,aac_latm,mp3,mp3float,opus,vorbis,flac,pcm_s16le,pcm_s24le,pcm_f32le,ac3,eac3,mov_text,subrip,webvtt,ass,ssa,srt,dvdsub,pgssub
    --enable-parser=h264,hevc,vp8,vp9,av1,aac,aac_latm,mpegaudio,opus,vorbis,flac,ac3,mpeg4video
    --enable-bsf=h264_mp4toannexb,hevc_mp4toannexb,aac_adtstoasc,extract_extradata
    --enable-swresample
    --enable-swscale
    --enable-pic
    --disable-autodetect
)

case "$target_os" in
    windows)
        configure_args+=(--toolchain=msvc --arch=x86_64 --target-os=win64 --enable-schannel)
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
if ! grep -q '^#define CONFIG_HTTPS_PROTOCOL 1' config_components.h; then
    echo "the https protocol is not enabled: HLS and DASH over https would fail" >&2
    exit 1
fi
printf '%s\n' "./configure ${configure_args[*]}" > "$prefix/CONFIGURE_LINE.txt"
make -j"${JOBS:-3}"
make install

printf '%s\n' "$version" > "$prefix/FFMPEG_VERSION.txt"
printf '%s\n' "$url" > "$prefix/SOURCE_URL.txt"
"$here/check-ffmpeg-license.sh" "$prefix"
