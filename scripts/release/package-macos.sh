#!/usr/bin/env bash
# Build and verify the native app on a matching Mac.
set -euo pipefail

fail() { printf '%s\n' "$*" >&2; exit 1; }
[[ $(uname -s) == Darwin ]] || fail "The DMG must be built on macOS."
case "${ARCH:?Set ARCH to arm64 or x64}" in
  arm64) arch=arm64 ;;
  x64)   arch=x86_64 ;;
  *) fail "Unsupported macOS architecture: $ARCH" ;;
esac
[[ ${ASSET:?Set ASSET to the release basename} =~ ^Fyodor-[0-9A-Za-z._-]+-macos-${ARCH}$ ]] ||
  fail "Invalid release name for $ARCH."
source=$PWD
FY_SOURCE_VERSION=$RELEASE_VERSION
. scripts/source-install/macos.sh
work=$(mktemp -d "${RUNNER_TEMP:?}/fyodor-dmg.XXXXXXXX")
stage="$work/volume"
mountpoint="$work/mounted"
image="$work/$ASSET.dmg"
mounted=false
pending=
cleanup() {
  if [[ "$mounted" == true ]]; then
    hdiutil detach "$mountpoint" || hdiutil detach -force "$mountpoint" || return 1
  fi
  if [[ -n "$pending" ]]; then rm -f -- "$pending"; fi
  rm -rf -- "$work"
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM

mkdir "$stage" "$mountpoint" "$work/tools"
tar -xzf "dist/$ASSET-tools.tar.gz" --strip-components=1 -C "$work/tools"
install -m 755 build-cpu/fyodor-gui "$work/tools/"
fy_platform_bundle "$work/tools"
ln -s /Applications "$stage/Applications"
hdiutil create -volname Fyodor -srcfolder "$stage" -fs HFS+ -format UDRW "$work/stage.dmg"
hdiutil convert "$work/stage.dmg" -format ULMO -o "$image"
codesign --force --sign - --timestamp=none "$image"
codesign --verify --strict "$image"
hdiutil verify "$image"

# Test the actual compressed image, including the file modes preserved by hdiutil.
hdiutil attach -readonly -nobrowse -noautoopen -mountpoint "$mountpoint" "$image"
mounted=true
app="$mountpoint/Fyodor.app"
resources="$app/Contents/Resources"
bin="$app/Contents/MacOS"
[[ $(readlink "$mountpoint/Applications") == /Applications ]] || fail "Missing Applications shortcut."
cmp LICENSE "$resources/LICENSE"
cmp frontend/public/theme-licenses.txt "$resources/theme-licenses.txt"
cmp frontend/public/font-licenses.txt "$resources/font-licenses.txt"
plist="$app/Contents/Info.plist"
plutil -lint "$plist"
test "$(plutil -extract CFBundleShortVersionString raw -o - "$plist")" = "$RELEASE_VERSION"
test "$(plutil -extract CFBundleExecutable raw -o - "$plist")" = fyodor-gui
codesign --verify --deep --strict "$app"
test -s "$app/Contents/Frameworks/libfyodor-sqlite.dylib"
test ! -e "$bin/libfyodor-sqlite.dylib"
for tool in fyodor fyodor-gui fyodor-tui fyodor-backend; do
  otool -L "$bin/$tool" | grep -F '@loader_path/../Frameworks/libfyodor-sqlite.dylib '
done
for file in "$bin"/fyodor* "$bin/taffy/libtaffy.dylib"; do
  test -x "$file"
  test "$(lipo -archs "$file")" = "$arch"
  codesign --verify --strict "$file"
done
bash scripts/release/smoke-macos.sh "$app"
node scripts/release/smoke-backend.mjs "$bin"
hdiutil detach "$mountpoint"
mounted=false

# Publish atomically even when the runner scratch directory is on another volume.
mkdir -p dist
pending=$(mktemp "dist/.$ASSET.XXXXXXXX")
cp "$image" "$pending"
cmp "$image" "$pending"
chmod 644 "$pending"
mv -f "$pending" "dist/$ASSET.dmg"
pending=
printf 'Verified ad-hoc-signed image: dist/%s.dmg\n' "$ASSET"
