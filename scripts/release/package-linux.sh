#!/usr/bin/env bash
set -euo pipefail

case "$ARCH" in
  x64) deb_arch=amd64 ;;
  arm64) deb_arch=arm64 ;;
  *) exit 1 ;;
esac
packages=(frontend/src-tauri/target/release/bundle/deb/*.deb)
[[ ${#packages[@]} == 1 && -f ${packages[0]} ]]
work=$(mktemp -d)
stage="$work/stage"
dpkg-deb --raw-extract "${packages[0]}" "$stage"
backend="$stage/usr/lib/Fyodor/backend"
chmod 755 "$backend"/fyodor-{backend,train} "$backend/taffy/libtaffy.so"
dpkg-deb --build --root-owner-group "$stage" "dist/$ASSET.deb"
test "$(dpkg-deb -f "dist/$ASSET.deb" Architecture)" = "$deb_arch"
test "$(dpkg-deb -f "dist/$ASSET.deb" Version)" = "$RELEASE_VERSION"
dpkg-deb --info "dist/$ASSET.deb"
dpkg-deb -x "dist/$ASSET.deb" "$work/check"
root="$work/check/usr"
backend="$root/lib/Fyodor/backend"
cmp LICENSE "$backend/LICENSE"
for notice in theme-licenses.txt font-licenses.txt; do
  cmp "frontend/public/$notice" "$backend/$notice"
done
test -z "$(find "$backend" \( -iname '*.exe' -o -iname '*.dll' -o -iname '*.py' \) -print)"
node scripts/release/smoke-backend.mjs "$backend"
desktop="$root/bin/fyodor-desktop"
test -x "$desktop"
file "$desktop" "$backend"/fyodor-{backend,train}

# Exercise the packaged UI under a virtual display. A development binary
# fallback must not make this test pass if Tauri's resource path is wrong.
export XDG_DATA_HOME="$work/data" XDG_CONFIG_HOME="$work/config"
export WEBKIT_DISABLE_DMABUF_RENDERER=1
xvfb-run -a bash -eu -c '
  "$1" &
  pid=$!
  trap "kill $pid 2>/dev/null || true" EXIT
  for i in {1..60}; do
    kill -0 "$pid"
    child=$(pgrep -P "$pid" -x fyodor-backend || true)
    if [[ -n "$child" && $(readlink "/proc/$child/exe") == "$2" ]]; then
      grep -zqx "NYA_COMPUTE=cpu" "/proc/$child/environ"
      sleep 3
      kill -0 "$pid" "$child"
      echo "Desktop launched its packaged backend."
      exit 0
    fi
    sleep 0.5
  done
  exit 1
' _ "$desktop" "$backend/fyodor-backend"

# Preserve the relative bin/ and lib/Fyodor/ paths for non-Debian installs.
mv "$root" "$work/$ASSET"
tar -czf "dist/$ASSET.tar.gz" -C "$work" "$ASSET"
for notice in theme-licenses.txt font-licenses.txt; do
  tar -xOzf "dist/$ASSET.tar.gz" "$ASSET/lib/Fyodor/backend/$notice" | cmp "frontend/public/$notice" -
done
