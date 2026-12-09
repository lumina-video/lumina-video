#!/bin/bash
set -euo pipefail

bin=${1:?usage: bench-playback.sh <playback_bench binary> <file> [rounds] [seconds] [baseline]}
file=${2:?file}
rounds=${3:-8}
seconds=${4:-20}
baseline=${5:-native}

host_os=${FFMPEG_BENCH_OS:-$(uname -s)}
if [ "$host_os" = Linux ] && [ "$baseline" = native ]; then
    echo "on Linux the native and ffmpeg runs use the same decoder, so this would compare the player with itself; build two binaries and run each, or use macOS or Windows" >&2
    exit 1
fi

run() {
    local backend=$1
    if [ "$backend" = native ]; then
        env -u LUMINA_VIDEO_BACKEND -u WAYLAND_DISPLAY -u DISPLAY "$bin" "$file" "$seconds" 2>/dev/null | tail -1
    else
        LUMINA_VIDEO_BACKEND=$backend env -u WAYLAND_DISPLAY -u DISPLAY "$bin" "$file" "$seconds" 2>/dev/null | tail -1
    fi
}

load1() {
    if [ -r /proc/loadavg ]; then
        cut -d' ' -f1 /proc/loadavg
    else
        uptime | sed 's/.*load averages*: *//' | awk '{print $1}' | tr -d ','
    fi
}

echo "backend round load1 metrics"
for i in $(seq 1 "$rounds"); do
    if (( i % 2 )); then
        order="$baseline ffmpeg $baseline"
    else
        order="ffmpeg $baseline ffmpeg"
    fi
    for b in $order; do
        echo "$b $i $(load1) $(run "$b")"
    done
done
