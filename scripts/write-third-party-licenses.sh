#!/bin/bash
set -euo pipefail

prefix=${1:?usage: write-third-party-licenses.sh <ffmpeg prefix>}

version=$(cat "$prefix/FFMPEG_VERSION.txt")
source_url=$(cat "$prefix/SOURCE_URL.txt")
configure=$(cat "$prefix/CONFIGURE_LINE.txt")

cat <<EOF
Third party licences shipped with lumina-video binaries

FFmpeg $version
---------------
The FFmpeg libraries in this archive (libavcodec, libavformat, libavutil,
libswresample, libswscale) are licensed under the GNU Lesser General Public
License, version 2.1 or later. They were built without --enable-gpl,
--enable-nonfree and --enable-version3.

Source code: $source_url
Build line (also in CONFIGURE_LINE.txt):
$configure

No patches were applied to the FFmpeg sources.

You may replace these libraries with your own build of FFmpeg that provides
the same major library versions. They are loaded dynamically: place the
replacement shared libraries next to the executable (Windows), in the
directory named by the executable's rpath (Linux and macOS), or in the
system library path. Rebuilding the application is not needed.

FFmpeg is a trademark of Fabrice Bellard, originator of the FFmpeg project.
This product includes software developed by the FFmpeg project
(https://ffmpeg.org). The codecs H.264, HEVC and AAC may be covered by
patents in some countries; the FFmpeg licence does not grant patent rights.

lumina-video
------------
lumina-video itself is licensed under MIT OR Apache-2.0. See LICENSE-MIT and
LICENSE-APACHE.
EOF
