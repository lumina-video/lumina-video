#!/bin/bash
set -euo pipefail

bin=${1:?usage: bench-playback.sh <playback_bench binary> <file> [rounds] [seconds] [baseline]}
file=${2:?file}
rounds=${3:-8}
seconds=${4:-20}
baseline=${5:-native}

host_os=${FFMPEG_BENCH_OS:-$(uname -s)}
if [ "$host_os" = Linux ] && [ "$baseline" = native ]; then
    echo "on Linux the native and ffmpeg runs use the same decoder, so this would compare the player with itself; build two binaries and run each, or use Windows built with windows-native-video" >&2
    exit 1
fi
if [ "$host_os" = Darwin ] && [ "$baseline" = native ]; then
    echo "on macOS a default build opens the same FFmpeg demuxer for both runs; the ffmpeg run only turns hardware decode off, so this compares hwmedia against software, not AVFoundation" >&2
fi

run() {
    local backend=$1 out
    if [ "$backend" = native ]; then
        out=$(env -u LUMINA_VIDEO_BACKEND -u WAYLAND_DISPLAY -u DISPLAY "$bin" "$file" "$seconds" 2>&1) || {
            echo "playback_bench failed for $backend: $out" >&2
            return 1
        }
    else
        out=$(LUMINA_VIDEO_BACKEND=$backend env -u WAYLAND_DISPLAY -u DISPLAY "$bin" "$file" "$seconds" 2>&1) || {
            echo "playback_bench failed for $backend: $out" >&2
            return 1
        }
    fi
    printf '%s\n' "$out" | tail -1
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
        result=$(run "$b") || exit 1
        echo "$b $i $(load1) $result"
    done
done
