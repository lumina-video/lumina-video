#!/bin/bash
set -euo pipefail
BIN=${BIN:?path to the hwmedia_bench example}
MEDIA=${MEDIA:?directory with the files to decode}
FILES=${FILES:-"h264_1080p.mkv hevc_1632p.mkv hevc_2160p.mkv"}
PAIRS=${PAIRS:-6}
OUT=${OUT:-/tmp/hwmedia_paired.txt}
: > "$OUT"
run() {
  local label=$1 route=$2 file=$3
  echo -n "$label $file load=$(cut -d' ' -f1 /proc/loadavg) cpu_psi=$(sed -n 's/^some avg10=\([0-9.]*\).*/\1/p' /proc/pressure/cpu) " >> "$OUT"
  timeout 120 ~/.agents/bin/gpu-run 1 -- env EGUI_VID_FAKE_AUDIO=1 "$BIN" "$route" "$MEDIA/$file" 2>&1 | grep -E 'RESULT|DECODE_PATH' | tr '\n' ' ' >> "$OUT"
  echo >> "$OUT"
}
for file in $FILES; do
  for i in $(seq "$PAIRS"); do
    run A hwmedia "$file"
    run B software "$file"
    run A2 hwmedia "$file"
    run B2 software "$file"
  done
done
