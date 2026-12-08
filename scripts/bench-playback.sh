#!/bin/bash
set -euo pipefail

bin=${1:?usage: bench-playback.sh <playback_bench binary> <file> [rounds] [seconds]}
file=${2:?file}
rounds=${3:-8}
seconds=${4:-20}

run() {
    local backend=$1
    LUMINA_VIDEO_BACKEND=$backend env -u WAYLAND_DISPLAY -u DISPLAY "$bin" "$file" "$seconds" 2>/dev/null | tail -1
}

echo "backend round load1 metrics"
for i in $(seq 1 "$rounds"); do
    if (( i % 2 )); then order="gstreamer ffmpeg gstreamer"; else order="ffmpeg gstreamer ffmpeg"; fi
    for b in $order; do
        load=$(cut -d' ' -f1 /proc/loadavg)
        echo "$b $i $load $(run "$b")"
    done
done
