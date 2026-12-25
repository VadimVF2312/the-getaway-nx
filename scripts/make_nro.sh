#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
here="$ROOT/scripts"
SHA256=edd1a6b6472edca3b481eb17683ecf81aaac29c7248ab3b91b24389392e46afb
FILES=(SCUS_971.33 SYSTEM.CNF PACK_EE.PAK PACK_IOP.PAK IOPRP23.IMG LIBSD.IRX MCMAN.IRX MCSERV.IRX PADMAN.IRX PFS.IRX SIO2MAN.IRX STREAM.IRX)

usage() {
  cat <<'USAGE'
usage: scripts/make_nro.sh <The Getaway (USA).iso | folder with the files of the disc> [--sd]
       scripts/make_nro.sh --setup

Builds dist/getaway.nro from your own disc: translates the game's code to C++
and compiles it for the Switch.

  --sd      also put the NRO and the files of the disc into dist/sd, laid out
            for the SD card (needs 4.5 GB)
  --setup   install the packages it needs with devkitPro's pacman
JOBS=N limits how many files are compiled at once.
USAGE
}

export DEVKITPRO="${DEVKITPRO:-/opt/devkitpro}"
[ -d "$DEVKITPRO/devkitA64" ] || DEVKITPRO=/opt/devkitpro
[ -d "$DEVKITPRO/devkitA64" ] || DEVKITPRO=/c/devkitPro
unix_path() { if command -v cygpath > /dev/null; then cygpath -u "$1"; else printf '%s\n' "$1"; fi; }

source_path=""; sd=0
while [ $# -gt 0 ]; do
  case "$1" in
    --sd) sd=1 ;;
    --setup)
      if command -v dkp-pacman > /dev/null; then
        sudo dkp-pacman -Sy --needed switch-dev switch-sdl2
        echo "Also install with your system's package manager: a C++ compiler with <format> (GCC 13+ or clang 17+), cmake, ninja, python3"
      else
        pacman -Sy --needed switch-dev switch-sdl2 gcc cmake ninja python
      fi
      exit 0 ;;
    -h|--help) usage; exit 0 ;;
    -*) echo "unknown option $1" >&2; usage >&2; exit 2 ;;
    *) source_path="$(unix_path "$1")" ;;
  esac
  shift
done
[ -n "$source_path" ] || { usage >&2; exit 2; }
[ -e "$source_path" ] || { echo "not found: $source_path" >&2; exit 1; }

missing=()
for tool in cmake ninja python3; do command -v "$tool" > /dev/null || missing+=("$tool"); done
[ -x "$DEVKITPRO/devkitA64/bin/aarch64-none-elf-g++" ] || [ -x "$DEVKITPRO/devkitA64/bin/aarch64-none-elf-g++.exe" ] || missing+=(devkitA64)
[ -f "$DEVKITPRO/cmake/Switch.cmake" ] || missing+=(switch-cmake)
[ -f "$DEVKITPRO/portlibs/switch/lib/libSDL2.a" ] || missing+=(switch-sdl2)
if [ ${#missing[@]} -gt 0 ]; then
  echo "missing: ${missing[*]}. Install them with: scripts/make_nro.sh --setup" >&2
  exit 1
fi

work="$ROOT/build/game"
generated="$ROOT/generated/getaway"
tools="$ROOT/build/tools"
mkdir -p "$work" "$generated"
elf="$work/SCUS_971.33"

echo "== [1/5] the game's executable"
rm -f "$elf"
if [ -d "$source_path" ]; then
  [ -f "$source_path/SCUS_971.33" ] || { echo "no SCUS_971.33 in $source_path" >&2; exit 1; }
  cp "$source_path/SCUS_971.33" "$elf"
else
  python3 -I "$here/disc.py" extract "$source_path" "$work" SCUS_971.33 > /dev/null
  [ -f "$elf" ] || { echo "no SCUS_971.33 in this image: the American release of The Getaway is needed" >&2; exit 1; }
fi
if [ "$(sha256sum "$elf" | cut -d' ' -f1)" != "$SHA256" ]; then
  echo "this SCUS_971.33 differs from the one the port was made for: a changed or damaged copy" >&2
  exit 1
fi

echo "== [2/5] translation tools"
if [ ! -f "$tools/build.ninja" ]; then
  . "$here/cxx.sh"
  cmake -S "$ROOT" -B "$tools" -G Ninja -DCMAKE_BUILD_TYPE=Release "${cxx_flags[@]}" > /dev/null
fi
cmake --build "$tools" --target eerecomp vurecomp

echo "== [3/5] machine code to C++"
"$tools/eerecomp" "$elf" --out "$generated" | tail -1

echo "== [4/5] vector unit programs to C++"
rm -rf "$work/vu"
python3 -I "$here/vu_programs.py" restore "$elf" "$work/vu"
"$tools/vurecomp" "$work/vu" "$generated" | tail -1

echo "== [5/5] the NRO"
"$here/build_switch.sh"

if [ "$sd" = 1 ]; then
  echo "== files for the SD card"
  to="$ROOT/dist/sd/switch/getaway"
  mkdir -p "$to/disc"
  if [ -d "$source_path" ]; then
    for f in "${FILES[@]}"; do cp "$source_path/$f" "$to/disc/$f"; done
  else
    python3 -I "$here/disc.py" extract "$source_path" "$to/disc" "${FILES[@]}"
  fi
  for f in "${FILES[@]}"; do [ -s "$to/disc/$f" ] || { echo "$f is missing on the disc" >&2; exit 1; }; done
  cp "$ROOT/dist/getaway.nro" "$to/getaway.nro"
  echo "Copy the folder dist/sd/switch to the root of the SD card."
fi
echo "Done: dist/getaway.nro"
