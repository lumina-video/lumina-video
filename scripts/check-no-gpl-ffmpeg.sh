#!/bin/bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
status=0

targets=()
for path in .github scripts flake.nix flatpak packaging Cargo.toml crates; do
    if [ -e "$root/$path" ]; then
        targets+=("$root/$path")
    fi
done

gpl_options='--enable-(gpl|nonfree|version3)|--enable-lib(x264|x265|fdk-aac|xvid)|BUILD_LICENSE_(GPL|NONFREE|VERSION3)|build-license-(gpl|nonfree|version3)|with(GPL|GPLv3|Version3|Unfree)[[:space:]]*=[[:space:]]*true'
gpl_packages='apt(-get)? install[^#]*(libx264|libx265)|brew install[^#]*(x264|x265)|vcpkg install[^#]*(x264|x265)'

hits=$(grep -rEn --include=Cargo.toml --include='*.yml' --include='*.yaml' --include='*.sh' --include='*.nix' --include='*.spec' --include=PKGBUILD --include=control --exclude=check-no-gpl-ffmpeg.sh --exclude=write-third-party-licenses.sh --exclude=ffmpeg-scripts.sh -e "$gpl_options" "${targets[@]}" || true)
if [ -n "$hits" ]; then
    printf '%s\n' "$hits" >&2
    echo "a GPL or nonfree FFmpeg option is enabled in the repo" >&2
    status=1
fi

hits=$(grep -rEn --exclude=check-no-gpl-ffmpeg.sh -e "$gpl_packages" "${targets[@]}" || true)
if [ -n "$hits" ]; then
    printf '%s\n' "$hits" >&2
    echo "a GPL codec library is installed by a workflow or script" >&2
    status=1
fi

for required in --disable-gpl --disable-nonfree --disable-version3; do
    if ! grep -q -- "$required" "$root/scripts/build-ffmpeg.sh"; then
        echo "scripts/build-ffmpeg.sh must contain $required" >&2
        status=1
    fi
done

if [ -f "$root/flake.nix" ]; then
    for required in withGPL withGPLv3 withVersion3 withUnfree; do
        if ! grep -Eq "$required[[:space:]]*=[[:space:]]*false" "$root/flake.nix"; then
            echo "flake.nix must set $required = false on the FFmpeg override" >&2
            status=1
        fi
    done
fi

exit $status
