#!/bin/bash
set -u
cd "${ROOT:-$PWD}"
G=target/release/examples/ffmpeg_gate
OUT=${OUT:-gate-results.txt}
RUNS=${RUNS:-5}
PLAY_SECONDS=${PLAY_SECONDS:-60}
OUTPUT_SECONDS=${OUTPUT_SECONDS:-600}
STAGE=${STAGE:-all}

quiet() {
  local la
  la=$(sysctl -n vm.loadavg | tr -d '{}')
  set -- $la
  if pgrep -i simruntime > /dev/null; then echo "no"; return; fi
  awk -v a="$1" -v b="$3" 'BEGIN { print (a < b) ? "yes" : "no" }'
}

wait_quiet() {
  local tries=0
  while [ "$(quiet)" != "yes" ]; do
    tries=$((tries + 1))
    if [ $tries -gt 720 ]; then echo "never quiet" >&2; return 1; fi
    sleep 5
  done
}

run_one() {
  local impl=$1 metric=$2 file=$3 label=$4 extra=${5:-}
  local attempt=0
  while [ $attempt -lt 20 ]; do
    wait_quiet || return 1
    local before after result
    before=$(sysctl -n vm.loadavg)
    result=$(/usr/bin/time -l $G "$impl" "$metric" "fx/$file" $extra 2>&1 | grep -E '^RESULT|maximum resident')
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

if [ "$STAGE" = "av1" ]; then
  : > "$OUT"
  for i in $(seq 1 "$RUNS"); do
    for metric in first decode seek; do
      run_one ffmpeg $metric big_av1_opus.mkv A
      run_one ffmpeg $metric big_av1_opus.mkv A2
      run_one rust $metric big_av1_opus.mkv B
    done
  done
  for i in 1 2 3; do
    run_one ffmpeg play big_av1_opus.mkv A "$PLAY_SECONDS"
    run_one ffmpeg play big_av1_opus.mkv A2 "$PLAY_SECONDS"
    run_one rust play big_av1_opus.mkv B "$PLAY_SECONDS"
  done
  echo done >> "$OUT"
fi

if [ "$STAGE" = "all" ] || [ "$STAGE" = "micro" ]; then
  : > "$OUT"
  VIDEO_FILES="big_h264_aac.mkv big_vp9_opus.webm big_h264_vorbis.mkv"
  for i in $(seq 1 "$RUNS"); do
    for file in $VIDEO_FILES; do
      for metric in first demux seek audio; do
        run_one ffmpeg $metric $file A
        run_one ffmpeg $metric $file A2
        run_one rust $metric $file B
      done
    done
    for metric in first decode seek; do
      run_one ffmpeg $metric big_av1_opus.mkv A
      run_one ffmpeg $metric big_av1_opus.mkv A2
      run_one rust $metric big_av1_opus.mkv B
    done
    for file in v48.mkv a44.mkv; do
      run_one ffmpeg audio $file A
      run_one ffmpeg audio $file A2
      run_one rust audio $file B
    done
  done
  for i in 1 2 3; do
    for file in big_h264_aac.mkv big_vp9_opus.webm big_av1_opus.mkv; do
      run_one ffmpeg play $file A "$PLAY_SECONDS"
      run_one ffmpeg play $file A2 "$PLAY_SECONDS"
      run_one rust play $file B "$PLAY_SECONDS"
    done
  done
  echo micro-done >> "$OUT"
fi

if [ "$STAGE" = "all" ] || [ "$STAGE" = "output" ]; then
  [ "$STAGE" = "output" ] && : > "$OUT"
  for file in big_vp9_opus.webm big_h264_vorbis.mkv big_h264_aac.mkv; do
    run_one ffmpeg output $file A "$OUTPUT_SECONDS"
    run_one rust output $file B "$OUTPUT_SECONDS"
    run_one ffmpeg seekperiod $file A
    run_one rust seekperiod $file B
  done
  echo done >> "$OUT"
fi
