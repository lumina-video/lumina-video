#!/bin/bash
set -u
cd "${ROOT:-$PWD}"
G=target/release/examples/ffmpeg_gate
OUT=${OUT:-gate-results.txt}
RUNS=${RUNS:-5}
PLAY_SECONDS=${PLAY_SECONDS:-60}

quiet() {
  local la
  la=$(sysctl -n vm.loadavg | tr -d '{}')
  set -- $la
  if pgrep -i simruntime > /dev/null; then echo "no"; return; fi
  local l1 l15
  l1=$1
  l15=$3
  awk -v a="$l1" -v b="$l15" 'BEGIN { print (a < b) ? "yes" : "no" }'
}

wait_quiet() {
  local tries=0
  while [ "$(quiet)" != "yes" ]; do
    tries=$((tries + 1))
    if [ $tries -gt 600 ]; then echo "never quiet" >&2; return 1; fi
    sleep 5
  done
}

run_one() {
  local impl=$1 metric=$2 file=$3 label=$4 extra=${5:-}
  local attempt=0
  while [ $attempt -lt 20 ]; do
    wait_quiet || return 1
    local before after
    before=$(sysctl -n vm.loadavg)
    local result
    result=$($G "$impl" "$metric" "fx/$file" $extra 2>&1 | grep '^RESULT')
    after=$(sysctl -n vm.loadavg)
    if [ "$(quiet)" = "yes" ]; then
      echo "$label $impl $metric $file | $before | $after | $(echo $result | tr '\n' ' ')" >> "$OUT"
      return 0
    fi
    echo "VOID $label $impl $metric $file | $before | $after" >> "$OUT"
    attempt=$((attempt + 1))
  done
  return 1
}

: > "$OUT"
for i in $(seq 1 "$RUNS"); do
  for file in big_h264_aac.mkv big_vp9_opus.webm; do
    for metric in first demux seek audio; do
      run_one ffmpeg $metric $file A
      run_one ffmpeg $metric $file A2
      run_one rust $metric $file B
    done
  done
  run_one ffmpeg audio big_vp8_vorbis.webm A
  run_one ffmpeg audio big_vp8_vorbis.webm A2
  run_one rust audio big_vp8_vorbis.webm B
done
for i in 1 2 3; do
  for file in big_h264_aac.mkv big_vp9_opus.webm; do
    run_one ffmpeg play $file A "$PLAY_SECONDS"
    run_one ffmpeg play $file A2 "$PLAY_SECONDS"
    run_one rust play $file B "$PLAY_SECONDS"
  done
done
echo done >> "$OUT"
