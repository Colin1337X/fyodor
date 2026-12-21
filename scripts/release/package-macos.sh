#!/usr/bin/env bash
# Build a drag-to-install image from a native Tauri bundle on a matching Mac.
set -euo pipefail

fail() { printf '%s\n' "$*" >&2; exit 1; }
[[ $(uname -s) == Darwin ]] || fail "The DMG must be built on macOS."
case "${ARCH:?Set ARCH to arm64 or x64}" in
  arm64) cpu=arm64 ;;
  x64)   cpu=x86_64 ;;
  *) fail "Unsupported macOS architecture: $ARCH" ;;
esac
[[ ${ASSET:?Set ASSET to the release basename} =~ ^Fyodor-[0-9A-Za-z._-]+-macos-${ARCH}$ ]] ||
  fail "Invalid release name for $ARCH."
source_app=frontend/src-tauri/target/release/bundle/macos/Fyodor.app
[[ -d "$source_app" && ! -L "$source_app" ]] || fail "Missing Fyodor.app."

work=$(mktemp -d "${RUNNER_TEMP:?}/fyodor-dmg.XXXXXXXX")
volume="$work/volume"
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

mkdir "$volume" "$mountpoint"
app="$volume/Fyodor.app"
ditto --norsrc --noextattr "$source_app" "$app"
ln -s /Applications "$volume/Applications"
resources="$app/Contents/Resources"
backend="$resources/backend"
[[ -d "$backend" && ! -L "$backend" ]] || fail "Missing bundled backend directory."

# Legacy checkouts can contain prebuilt Windows resources. Touch only the staged copy.
rm -f -- "$backend/fyodor-train.exe" "$backend/fyodor-backend.exe" \
  "$backend"/nvrtc*.dll "$backend"/cublas*.dll "$backend/fyodor-cutlass.dll" \
  "$backend/CUDA-LICENSE.txt" "$backend/CUTLASS-LICENSE.txt"
if [[ -d "$backend/companions" && ! -L "$backend/companions" ]]; then
  rm -f -- "$backend/companions/Fyodor-Companion.ps1" "$backend/companions/fyodor_desktop_win32.cs"
fi
[[ -z $(find "$backend" \( -iname '*.exe' -o -iname '*.dll' -o -iname '*.py' -o -type l \) -print) ]] ||
  fail "Unexpected non-native resources or links in the backend."
install -m 644 LICENSE "$resources/LICENSE"
install -m 644 frontend/public/theme-licenses.txt "$resources/theme-licenses.txt"
install -m 644 frontend/public/font-licenses.txt "$resources/font-licenses.txt"

check_arch() {
  [[ -f "$1" && -x "$1" && ! -L "$1" ]] || fail "Missing executable: $1"
  [[ $(lipo -archs "$1") == "$cpu" ]] || fail "Expected a $cpu binary: $1"
}

# Sign inside out. Resources and their signatures must be final before signing the app.
for name in fyodor-backend fyodor-train taffy/libtaffy.dylib; do
  file="$backend/$name"
  chmod 755 "$file"
  check_arch "$file"
  codesign --force --sign - --timestamp=none "$file"
done
codesign --force --sign - --timestamp=none "$app"
codesign --verify --deep --strict "$app"
hdiutil create -volname Fyodor -srcfolder "$volume" -fs HFS+ -format UDZO "$image"
codesign --force --sign - --timestamp=none "$image"
codesign --verify --strict "$image"
hdiutil verify "$image"

# Test the actual compressed image, including the file modes preserved by hdiutil.
hdiutil attach -readonly -nobrowse -noautoopen -mountpoint "$mountpoint" "$image"
mounted=true
app="$mountpoint/Fyodor.app"
resources="$app/Contents/Resources"
backend="$resources/backend"
[[ $(readlink "$mountpoint/Applications") == /Applications ]] || fail "Missing Applications shortcut."
cmp LICENSE "$resources/LICENSE"
cmp frontend/public/theme-licenses.txt "$resources/theme-licenses.txt"
cmp frontend/public/font-licenses.txt "$resources/font-licenses.txt"
plutil -lint "$app/Contents/Info.plist"
test "$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$app/Contents/Info.plist")" = "$RELEASE_VERSION"
executable=$(/usr/libexec/PlistBuddy -c 'Print :CFBundleExecutable' "$app/Contents/Info.plist")
[[ -n "$executable" && "$executable" != */* ]] || fail "Invalid CFBundleExecutable."
check_arch "$app/Contents/MacOS/$executable"
codesign --verify --deep --strict "$app"
for name in fyodor-backend fyodor-train taffy/libtaffy.dylib; do
  check_arch "$backend/$name"
  codesign --verify --strict "$backend/$name"
done
node scripts/release/smoke-backend.mjs "$backend"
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
