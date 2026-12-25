#!/usr/bin/env bash
# Test the relocated application, including dyld, schemas and the icon theme.
set -euo pipefail
contents="${1:?Pass the path to Fyodor.app}/Contents"
resources="$contents/Resources"
test -s "$resources/share/glib-2.0/schemas/gschemas.compiled"
test -s "$resources/share/icons/Adwaita/index.theme"
test -s "$resources/share/icons/Adwaita/symbolic/places/folder-symbolic.svg"
test -s "$resources/share/mime/mime.cache"
test "$(find "$resources/share/mime" -type f | wc -l)" -eq 1
test ! -e "$contents/MacOS/libfyodor-sqlite.dylib"
test -s "$resources/licenses/README.txt"
grep -q '^gtk4 ' "$resources/licenses/README.txt"
grep -q '^"@executable_path/../Frameworks/libpixbufloader_svg' "$resources/lib/gdk-pixbuf-2.0/loaders.cache"
for file in "$contents"/Frameworks/*; do codesign --verify --strict "$file"; done

work=$(mktemp -d "${TMPDIR:-/tmp}/fyodor-check.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir "$work/home"
# The build runner still has GTK. Deny access to its files for this process
# only, without changing the installed packages or the user's configuration.
clean=(/usr/bin/env -i HOME="$work/home" TMPDIR="$work/" PATH=/usr/bin:/bin LANG=en_US.UTF-8)
if [[ -x /usr/bin/sandbox-exec ]]; then
  clean+=(/usr/bin/sandbox-exec -p '(version 1)(allow default)(deny file-read* (subpath "/opt/homebrew") (subpath "/usr/local") (subpath "/opt/local"))')
fi
gui="$contents/MacOS/fyodor-gui"
"${clean[@]}" "$gui" --help
if ! "${clean[@]}" /usr/bin/env DYLD_PRINT_LIBRARIES=1 "$gui" --smoke-test 2>"$work/log"; then
  tail -80 "$work/log" >&2
  exit 1
fi
grep -Fq '/Contents/Frameworks/libgtk-4' "$work/log" || { tail -80 "$work/log" >&2; exit 1; }
if grep -E '^dyld.*(/opt/homebrew|/usr/local|/opt/local)/' "$work/log"; then
  echo 'Loaded libraries outside the macOS bundle.' >&2
  exit 1
fi
