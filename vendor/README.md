# Third party libraries shipped with release binaries

lumina-video release archives carry FFmpeg shared libraries. They are built from the
FFmpeg release sources with this repository's `scripts/build-ffmpeg.sh`, as **LGPL 2.1 or
later only**: no `--enable-gpl`, no `--enable-nonfree`, no `--enable-version3`, no x264,
x265 or fdk-aac. `scripts/check-ffmpeg-license.sh` fails the build if any library reports
another licence, and `scripts/check-no-gpl-ffmpeg.sh` fails CI if a GPL option appears in
the repository.

## What is shipped

| Platform | Libraries | How they are linked |
|----------|-----------|---------------------|
| Linux x86_64 (tarball, .deb, .rpm, Flatpak) | `libavcodec`, `libavformat`, `libavutil`, `libswresample`, `libswscale` (shared) | dynamic, found through `$ORIGIN/lib` |
| macOS (app bundle) | the same libraries as `.dylib` in `Contents/Frameworks` | dynamic, `@executable_path/../Frameworks` |
| Windows (zip) | `avcodec`, `avformat`, `avutil`, `swresample`, `swscale` DLLs next to the executable | dynamic |

Android and iOS builds do not contain FFmpeg.

## What we publish for the LGPL

Every release archive contains, next to the libraries:

- `THIRD_PARTY_LICENSES`: the licence summary and the replacement instructions
- `CONFIGURE_LINE.txt`: the exact `./configure` line
- `SOURCE_URL.txt` and `FFMPEG_VERSION.txt`: the upstream tarball the libraries came from
- `LICENSE-MIT` and `LICENSE-APACHE` for lumina-video itself

We apply no patches to FFmpeg. The sources are the unmodified tarball at
https://ffmpeg.org/releases/. The GitHub Actions workflow `package-ffmpeg.yml` builds and
uploads the same libraries for Linux, macOS and Windows as release assets.

## Replacing the libraries

The libraries are loaded dynamically, so you can use your own FFmpeg build instead:

1. Build FFmpeg with `scripts/build-ffmpeg.sh <prefix>` (or your own configuration) at the
   same major library versions (the file names under `lib/` show them).
2. Copy the `.so`, `.dylib` or `.dll` files over the ones in the archive. No rebuild of
   lumina-video is needed.

If you link statically, you take on the LGPL duties for the combined work, including offering
the object files needed to relink.

## Building from source

```bash
bash scripts/build-ffmpeg.sh "$PWD/ffmpeg-lgpl"
export PKG_CONFIG_PATH="$PWD/ffmpeg-lgpl/lib/pkgconfig"
cargo build --release --package lumina-video-demo
```

A distro FFmpeg also works for development (it needs the libavformat, libavcodec,
libswresample, libswscale and libavutil development packages). Distro builds are often
GPL builds. Binaries you distribute that link such a build are your own licensing
decision; the release archives from this repository never do.

## Codec patents

H.264, HEVC and AAC may be covered by patent pools in some countries. The FFmpeg licence
does not grant patent rights. A distributor who wants to avoid software HEVC or AAC decode
can build FFmpeg without those decoders by removing them from the `--enable-decoder` list
in `scripts/build-ffmpeg.sh`; the player then reports that no software path exists for
that codec. This is not legal advice.
