#!/usr/bin/env bash
# Add the GTK executable to the already tested tools archive.
set -euo pipefail
fail() { printf '%s\n' "$*" >&2; exit 1; }
case "$ARCH" in
  x64) deb_arch=amd64; arch=x86_64 ;;
  arm64) deb_arch=arm64; arch=aarch64 ;;
  *) fail "Unsupported Linux architecture: $ARCH" ;;
esac
source=$PWD
. scripts/source-install/linux.sh
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
prefix=/usr
stage="$work/package$prefix"
backend="$stage/lib/fyodor"
mkdir -p "$work/package/DEBIAN" "$stage/bin" "$backend"
tar -xzf "dist/$ASSET-tools.tar.gz" --strip-components=1 -C "$backend"
install -m 755 build-cpu/fyodor-gui "$backend/"
strip --strip-unneeded "$backend/fyodor-gui"
for tool in fyodor fyodor-tui fyodor-gui fyodor-train fyodor-plan fyodor-bench fyodor-backend; do
  ln -s "../lib/fyodor/$tool" "$stage/bin/$tool"
done
fy_platform_bundle "$backend"

cat > "$work/package/DEBIAN/control" <<EOF
Package: fyodor-desktop
Version: $RELEASE_VERSION
Architecture: $deb_arch
Maintainer: Fyodor contributors <noreply@github.com>
Section: utils
Priority: optional
Depends: libc6 (>= 2.38), libgcc-s1, libstdc++6, libgtk-4-1 (>= 4.6)
Homepage: https://github.com/Colin1337X/fyodor
Description: Local AI workspace with graphical and terminal interfaces
EOF
deb="dist/$ASSET.deb"
dpkg-deb --build --root-owner-group "$work/package" "$deb"
test "$(dpkg-deb -f "$deb" Architecture)" = "$deb_arch"
test "$(dpkg-deb -f "$deb" Version)" = "$RELEASE_VERSION"
dpkg-deb --info "$deb"
dpkg-deb -x "$deb" "$work/check"
root="$work/check/usr"
backend="$root/lib/fyodor"
cmp LICENSE "$backend/LICENSE"
for notice in theme-licenses.txt font-licenses.txt; do
  cmp "frontend/public/$notice" "$backend/$notice"
done
test -z "$(find "$backend" \( -iname '*.exe' -o -iname '*.dll' -o -iname '*.py' \) -print)"
node scripts/release/smoke-backend.mjs "$backend"
export XDG_DATA_HOME="$work/data" XDG_CONFIG_HOME="$work/config"
"$root/bin/fyodor-gui" --help
# Go through both launchers with the installed binaries. A path containing a
# space also catches argv handling regressions in the GUI dispatcher.
printf 'Snow falls. %.0s' {1..10} > "$work/corpus"
"$root/bin/fyodor" train --compute cpu --data "$work/corpus" --output "$work/tiny model.gguf" \
  --steps 35 --lr 0.02 --threads 1 --dimension 16 --ff 32 --layers 1 --heads 2 \
  --kv-heads 1 --context 32768 > "$work/train.log"
smoke=("$root/bin/fyodor" gui --smoke-test --model "$work/tiny model.gguf")
# Exercise the same symlinked temporary directory layout used by macOS.
mkdir "$work/scratch"
ln -s "$work/scratch" "$work/tmp"
export TMPDIR="$work/tmp"
if [[ -n "${WAYLAND_DISPLAY:-}" || -n "${DISPLAY:-}" ]]; then
  timeout 30s "${smoke[@]}"
else
  timeout 30s xvfb-run -a "${smoke[@]}"
fi

# The menu entry uses the absolute installation prefix of the Debian package.
# Local tarball users run bin/fyodor directly from a relocatable folder.
mkdir "$work/$ASSET"
mv "$root"/{bin,lib} "$work/$ASSET/"
tar -czf "dist/$ASSET.tar.gz" -C "$work" "$ASSET"
