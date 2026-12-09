#!/bin/bash
set -euo pipefail

prefix=${1:?usage: check-ffmpeg-license.sh <ffmpeg prefix>}
config="$prefix/CONFIGURE_LINE.txt"
if [ ! -f "$config" ]; then
    echo "no CONFIGURE_LINE.txt in $prefix" >&2
    exit 1
fi

if grep -Eq -- '--enable-(gpl|nonfree|version3|libx264|libx265|libfdk-aac|libxvid)' "$config"; then
    echo "GPL, version3 or nonfree option in the configure line:" >&2
    cat "$config" >&2
    exit 1
fi
for required in --disable-gpl --disable-nonfree; do
    if ! grep -q -- "$required" "$config"; then
        echo "missing $required in the configure line" >&2
        exit 1
    fi
done

checked=0
status=0
for lib in "$prefix"/lib/libavcodec* "$prefix"/lib/libavformat* "$prefix"/bin/avcodec*.dll "$prefix"/bin/avformat*.dll; do
    [ -f "$lib" ] || continue
    case "$lib" in
        *.a|*.lib|*.pc) continue ;;
    esac
    found=$(strings -n 6 "$lib" | grep -E '^lib(avcodec|avformat) license: ' | head -n 1 || true)
    checked=$((checked + 1))
    case "$found" in
        *"license: LGPL version 2.1 or later") ;;
        *)
            echo "$lib does not report LGPL 2.1 or later: '$found'" >&2
            status=1
            ;;
    esac
done

if [ "$checked" -lt 2 ]; then
    echo "found $checked FFmpeg libraries to check in $prefix, expected libavcodec and libavformat" >&2
    exit 1
fi
exit $status
