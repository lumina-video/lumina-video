#!/bin/bash
set -uo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
failures=0

check() {
    local name=$1
    shift
    if "$@"; then
        echo "ok   $name"
    else
        echo "FAIL $name"
        failures=$((failures + 1))
    fi
}

config_line() {
    grep -E "^[[:space:]]+--(enable|disable)" "$root/scripts/build-ffmpeg.sh"
}

configure_has() {
    config_line | grep -Eq -- "$1"
}

build_script_enables_a_software_av1_decoder() {
    configure_has '--enable-libdav1d' && configure_has '--enable-decoder=[^ ]*libdav1d'
}

build_script_enables_libxml2_for_dash() {
    configure_has '--enable-libxml2'
}

build_script_checks_dash_and_av1_are_compiled_in() {
    grep -q 'CONFIG_DASH_DEMUXER 1' "$root/scripts/build-ffmpeg.sh" &&
        grep -q 'CONFIG_LIBDAV1D_DECODER 1' "$root/scripts/build-ffmpeg.sh"
}

flatpak_manifest_matches_the_build_script() {
    local manifest="$root/flatpak/io.github.lumina_video.Demo.yml"
    grep -q -- '--enable-libdav1d' "$manifest" &&
        grep -q -- '--enable-libxml2' "$manifest" &&
        grep -Eq -- '--enable-decoder=[^ ]*libdav1d' "$manifest" &&
        grep -Eq -- '--enable-decoder=[^ ]*mp2,mp2float' "$manifest"
}

every_build_line_decodes_mpeg_layer_two_tuner_audio() {
    local lines
    lines=$(config_line | grep -c -- '--enable-decoder=')
    [ "$lines" -ge 2 ] &&
        [ "$(config_line | grep -- '--enable-decoder=' | grep -c 'mp2,mp2float')" -eq "$lines" ] &&
        [ "$(config_line | grep -- '--enable-parser=' | grep -c 'mpegaudio')" -eq "$lines" ]
}

guard_scans_cargo_manifests_for_gpl_ffmpeg_features() {
    local copy
    copy=$(mktemp -d)
    mkdir -p "$copy/scripts" "$copy/crates/x"
    cp "$root/scripts/check-no-gpl-ffmpeg.sh" "$root/scripts/build-ffmpeg.sh" "$copy/scripts/"
    local feature="build-license-"
    feature+="gpl"
    printf '[dependencies]\nffmpeg-next = { version = "9.1", features = ["%s"] }\n' "$feature" > "$copy/Cargo.toml"
    local status=0
    bash "$copy/scripts/check-no-gpl-ffmpeg.sh" >/dev/null 2>&1 && status=1
    rm -rf "$copy"
    [ "$status" -eq 0 ]
}

guard_passes_on_the_clean_tree() {
    bash "$root/scripts/check-no-gpl-ffmpeg.sh" >/dev/null 2>&1
}

fake_prefix() {
    local dir=$1
    mkdir -p "$dir"
    echo 7.1.1 > "$dir/FFMPEG_VERSION.txt"
    echo https://ffmpeg.org/releases/ffmpeg-7.1.1.tar.xz > "$dir/SOURCE_URL.txt"
    echo './configure --disable-gpl --disable-nonfree --disable-version3' > "$dir/CONFIGURE_LINE.txt"
}

notice_names_dav1d_only_when_the_build_enables_it() {
    local work
    work=$(mktemp -d)
    fake_prefix "$work/prefix"
    local ok=0
    bash "$root/scripts/write-third-party-licenses.sh" "$work/prefix" | grep -q dav1d && ok=1
    echo './configure --disable-gpl --enable-libdav1d' > "$work/prefix/CONFIGURE_LINE.txt"
    bash "$root/scripts/write-third-party-licenses.sh" "$work/prefix" | grep -q 'linked with dav1d' || ok=1
    rm -rf "$work"
    return $ok
}

licence_text_is_copied_next_to_the_third_party_notice() {
    local work
    work=$(mktemp -d)
    fake_prefix "$work/prefix"
    echo 'GNU LESSER GENERAL PUBLIC LICENSE Version 2.1' > "$work/prefix/COPYING.LGPLv2.1"
    bash "$root/scripts/write-third-party-licenses.sh" "$work/prefix" "$work/out" > "$work/out.txt" 2>/dev/null
    local ok=0
    [ -f "$work/out/COPYING.LGPLv2.1" ] || ok=1
    grep -q 'COPYING.LGPLv2.1' "$work/out.txt" || ok=1
    rm -rf "$work"
    return $ok
}

licence_script_refuses_a_prefix_without_the_licence_text() {
    local work
    work=$(mktemp -d)
    fake_prefix "$work/prefix"
    local status=0
    bash "$root/scripts/write-third-party-licenses.sh" "$work/prefix" "$work/out" >/dev/null 2>&1 && status=1
    rm -rf "$work"
    [ "$status" -eq 0 ]
}

windows_script_reuses_the_shared_configure_line() {
    local script="$root/scripts/build-ffmpeg-windows.sh"
    [ -f "$script" ] || return 1
    grep -q 'build-ffmpeg.sh' "$script" || return 1
    ! grep -Eq -- '--enable-(gpl|nonfree|version3)' "$script"
}

windows_script_checks_the_linker_is_msvc() {
    grep -qi 'microsoft' "$root/scripts/build-ffmpeg-windows.sh" 2>/dev/null
}

windows_script_refuses_to_run_without_cl() {
    local out status=0
    out=$(PATH=/usr/bin:/bin bash "$root/scripts/build-ffmpeg-windows.sh" /tmp/x /tmp/y 2>&1) || status=$?
    [ "$status" -ne 0 ] && printf '%s' "$out" | grep -q 'cl.exe'
}

no_release_workflow_names_a_prebuilt_ffmpeg_download() {
    local hits
    hits=$(grep -nE 'FFmpeg-Builds|BtbN|btbn|gyan\.dev|ffmpeg-n[0-9.]+-latest' "$root"/.github/workflows/release-*.yml "$root"/.github/workflows/package-ffmpeg.yml || true)
    [ -z "$hits" ]
}

the_windows_release_installs_the_artifact_of_our_own_build() {
    local wf="$root/.github/workflows/release-windows.yml"
    grep -q 'ffmpeg-lgpl-windows-x86_64' "$wf" &&
        grep -q 'check-ffmpeg-license.sh' "$wf" &&
        grep -q 'package-ffmpeg.yml' "$wf"
}

ci_marks_the_prebuilt_windows_ffmpeg_as_tests_only() {
    local wf="$root/.github/workflows/ci.yml"
    grep -q 'tests only, never packaged' "$wf"
}

windows_build_leaves_the_import_libraries_where_linkers_look() {
    grep -q 'bin/\*.lib' "$root/scripts/build-ffmpeg.sh" &&
        grep -q '"$prefix/lib/"' "$root/scripts/build-ffmpeg.sh"
}

bench_script_refuses_a_backend_comparison_on_linux() {
    local fake status=0 out
    fake=$(mktemp)
    printf '#!/bin/bash\necho ok\n' > "$fake"
    chmod +x "$fake"
    out=$(FFMPEG_BENCH_OS=Linux bash "$root/scripts/bench-playback.sh" "$fake" /dev/null 1 1 2>&1) || status=$?
    rm -f "$fake"
    [ "$status" -ne 0 ] && printf '%s' "$out" | grep -qi 'same decoder'
}

bench_script_stops_when_the_benchmark_fails() {
    local fake status=0 out
    fake=$(mktemp)
    printf '#!/bin/bash\necho "open failed" >&2\nexit 3\n' > "$fake"
    chmod +x "$fake"
    out=$(FFMPEG_BENCH_OS=Darwin bash "$root/scripts/bench-playback.sh" "$fake" /dev/null 1 1 2>&1) || status=$?
    rm -f "$fake"
    [ "$status" -ne 0 ] && printf '%s' "$out" | grep -q 'open failed' && ! printf '%s' "$out" | grep -q '^native 1'
}

bench_script_still_runs_on_macos() {
    local fake status=0
    fake=$(mktemp)
    printf '#!/bin/bash\necho ok\n' > "$fake"
    chmod +x "$fake"
    FFMPEG_BENCH_OS=Darwin bash "$root/scripts/bench-playback.sh" "$fake" /dev/null 1 1 >/dev/null 2>&1 || status=$?
    rm -f "$fake"
    [ "$status" -eq 0 ]
}

build_script_always_verifies_the_source_hash() {
    local work status=0 out
    work=$(mktemp -d)
    echo x > "$work/ffmpeg-9.9.9.tar.xz"
    out=$(FFMPEG_VERSION=9.9.9 bash "$root/scripts/build-ffmpeg.sh" "$work/p" "$work" 2>&1) || status=$?
    rm -rf "$work"
    [ "$status" -ne 0 ] && printf '%s' "$out" | grep -q 'SHA-256'
}

build_script_rejects_a_tarball_with_the_wrong_hash() {
    local work status=0 out
    work=$(mktemp -d)
    echo x > "$work/ffmpeg-7.1.1.tar.xz"
    out=$(bash "$root/scripts/build-ffmpeg.sh" "$work/p" "$work" 2>&1) || status=$?
    rm -rf "$work"
    [ "$status" -ne 0 ] && printf '%s' "$out" | grep -qiE 'FAILED|did NOT match|checksum'
}

build_script_resolves_a_relative_prefix_before_changing_directory() {
    grep -q 'prefix=$(cd "$prefix" && pwd)' "$root/scripts/build-ffmpeg.sh" &&
        grep -n 'prefix=$(cd' "$root/scripts/build-ffmpeg.sh" | head -1 | cut -d: -f1 | {
            read -r resolve
            cd_line=$(grep -n '^cd "$work"' "$root/scripts/build-ffmpeg.sh" | head -1 | cut -d: -f1)
            [ "$resolve" -lt "$cd_line" ]
        }
}

packaging_workflow_takes_a_checksum_for_a_version_override() {
    grep -q 'ffmpeg_sha256' "$root/.github/workflows/package-ffmpeg.yml" &&
        grep -q 'FFMPEG_SHA256: ${{ inputs.ffmpeg_sha256 }}' "$root/.github/workflows/package-ffmpeg.yml"
}

ci_builds_the_macos_ffmpeg_once_before_both_macos_jobs() {
    local wf="$root/.github/workflows/ci.yml"
    grep -q '^  ffmpeg-macos:' "$wf" &&
        [ "$(grep -c 'needs: ffmpeg-macos' "$wf")" -eq 2 ]
}

build_script_installs_the_licence_text_into_the_prefix() {
    grep -q 'COPYING.LGPLv2.1' "$root/scripts/build-ffmpeg.sh"
}

licence_script_accepts_the_prefix_as_the_output_directory() {
    local work
    work=$(mktemp -d)
    fake_prefix "$work/prefix"
    echo 'GNU LESSER GENERAL PUBLIC LICENSE Version 2.1' > "$work/prefix/COPYING.LGPLv2.1"
    local status=0
    bash "$root/scripts/write-third-party-licenses.sh" "$work/prefix" "$work/prefix" > "$work/out.txt" 2>/dev/null || status=1
    grep -q 'COPYING.LGPLv2.1' "$work/out.txt" || status=1
    [ -f "$work/prefix/COPYING.LGPLv2.1" ] || status=1
    rm -rf "$work"
    return $status
}

guard_rejects_an_enabled_version3_in_a_nix_file() {
    local copy
    copy=$(mktemp -d)
    mkdir -p "$copy/scripts"
    cp "$root/scripts/check-no-gpl-ffmpeg.sh" "$root/scripts/build-ffmpeg.sh" "$copy/scripts/"
    printf '{ ffmpeg = pkgs.ffmpeg-headless.override { withVersion3 = true; }; }\n' > "$copy/flake.nix"
    local status=0
    bash "$copy/scripts/check-no-gpl-ffmpeg.sh" >/dev/null 2>&1 && status=1
    rm -rf "$copy"
    [ "$status" -eq 0 ]
}

guard_requires_the_flake_to_turn_version3_off() {
    local copy
    copy=$(mktemp -d)
    mkdir -p "$copy/scripts"
    cp "$root/scripts/check-no-gpl-ffmpeg.sh" "$root/scripts/build-ffmpeg.sh" "$copy/scripts/"
    printf '{ ffmpeg = pkgs.ffmpeg-headless.override { withGPL = false; }; }\n' > "$copy/flake.nix"
    local status=0
    bash "$copy/scripts/check-no-gpl-ffmpeg.sh" >/dev/null 2>&1 && status=1
    rm -rf "$copy"
    [ "$status" -eq 0 ]
}

every_package_install_list_carries_the_licence_text() {
    local wf="$root/.github/workflows/release-linux.yml"
    [ "$(grep -c 'COPYING.LGPLv2.1' "$wf")" -ge 5 ]
}

every_workflow_that_writes_the_notice_also_writes_the_licence_text() {
    local bad=0 line
    while IFS= read -r line; do
        local args=${line#*write-third-party-licenses.sh }
        args=${args%%>*}
        set -- $args
        [ "$#" -ge 2 ] || bad=1
    done < <(grep -h 'write-third-party-licenses.sh' "$root"/.github/workflows/*.yml)
    return $bad
}

check build_script_enables_a_software_av1_decoder build_script_enables_a_software_av1_decoder
check build_script_enables_libxml2_for_dash build_script_enables_libxml2_for_dash
check build_script_checks_dash_and_av1_are_compiled_in build_script_checks_dash_and_av1_are_compiled_in
check flatpak_manifest_matches_the_build_script flatpak_manifest_matches_the_build_script
check every_build_line_decodes_mpeg_layer_two_tuner_audio every_build_line_decodes_mpeg_layer_two_tuner_audio
check guard_passes_on_the_clean_tree guard_passes_on_the_clean_tree
check guard_scans_cargo_manifests_for_gpl_ffmpeg_features guard_scans_cargo_manifests_for_gpl_ffmpeg_features
check licence_text_is_copied_next_to_the_third_party_notice licence_text_is_copied_next_to_the_third_party_notice
check notice_names_dav1d_only_when_the_build_enables_it notice_names_dav1d_only_when_the_build_enables_it
check licence_script_refuses_a_prefix_without_the_licence_text licence_script_refuses_a_prefix_without_the_licence_text
check windows_script_reuses_the_shared_configure_line windows_script_reuses_the_shared_configure_line
check windows_script_checks_the_linker_is_msvc windows_script_checks_the_linker_is_msvc
check windows_script_refuses_to_run_without_cl windows_script_refuses_to_run_without_cl
check no_release_workflow_names_a_prebuilt_ffmpeg_download no_release_workflow_names_a_prebuilt_ffmpeg_download
check the_windows_release_installs_the_artifact_of_our_own_build the_windows_release_installs_the_artifact_of_our_own_build
check ci_marks_the_prebuilt_windows_ffmpeg_as_tests_only ci_marks_the_prebuilt_windows_ffmpeg_as_tests_only
check windows_build_leaves_the_import_libraries_where_linkers_look windows_build_leaves_the_import_libraries_where_linkers_look
check bench_script_refuses_a_backend_comparison_on_linux bench_script_refuses_a_backend_comparison_on_linux
check bench_script_still_runs_on_macos bench_script_still_runs_on_macos
check bench_script_stops_when_the_benchmark_fails bench_script_stops_when_the_benchmark_fails
check build_script_always_verifies_the_source_hash build_script_always_verifies_the_source_hash
check build_script_rejects_a_tarball_with_the_wrong_hash build_script_rejects_a_tarball_with_the_wrong_hash
check ci_builds_the_macos_ffmpeg_once_before_both_macos_jobs ci_builds_the_macos_ffmpeg_once_before_both_macos_jobs
check build_script_installs_the_licence_text_into_the_prefix build_script_installs_the_licence_text_into_the_prefix
check build_script_resolves_a_relative_prefix_before_changing_directory build_script_resolves_a_relative_prefix_before_changing_directory
check packaging_workflow_takes_a_checksum_for_a_version_override packaging_workflow_takes_a_checksum_for_a_version_override
check every_workflow_that_writes_the_notice_also_writes_the_licence_text every_workflow_that_writes_the_notice_also_writes_the_licence_text
check licence_script_accepts_the_prefix_as_the_output_directory licence_script_accepts_the_prefix_as_the_output_directory
check guard_rejects_an_enabled_version3_in_a_nix_file guard_rejects_an_enabled_version3_in_a_nix_file
check guard_requires_the_flake_to_turn_version3_off guard_requires_the_flake_to_turn_version3_off
check every_package_install_list_carries_the_licence_text every_package_install_list_carries_the_licence_text

if [ "$failures" -ne 0 ]; then
    echo "$failures script checks failed"
    exit 1
fi
echo "all script checks passed"
