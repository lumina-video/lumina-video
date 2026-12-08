#!/bin/bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
status=0

if grep -rEn -- '--enable-(gpl|nonfree|version3)|--enable-lib(x264|x265|fdk-aac|xvid)|BUILD_LICENSE_(GPL|NONFREE|VERSION3)|build-license-(gpl|nonfree|version3)' \
    "$root/.github" "$root/scripts" "$root/flake.nix" "$root/flatpak" "$root/packaging" \
    --exclude=check-no-gpl-ffmpeg.sh 2>/dev/null; then
    echo "a GPL or nonfree FFmpeg option is enabled in the repo" >&2
    status=1
fi

if grep -rEn 'apt(-get)? install[^#]*(libx264|libx265)|brew install[^#]*(x264|x265)|vcpkg install[^#]*(x264|x265)' \
    "$root/.github" "$root/scripts" 2>/dev/null; then
    echo "a GPL codec library is installed by a workflow or script" >&2
    status=1
fi

if ! grep -q -- '--disable-gpl' "$root/scripts/build-ffmpeg.sh" || ! grep -q -- '--disable-nonfree' "$root/scripts/build-ffmpeg.sh"; then
    echo "scripts/build-ffmpeg.sh must disable gpl and nonfree" >&2
    status=1
fi

exit $status
