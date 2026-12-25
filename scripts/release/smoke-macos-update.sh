#!/usr/bin/env bash
# Opt-in live test on a disposable Mac after publication. Only the running
# desktop fetches the new DMG. No user installation or preferences are touched.
set -euo pipefail
fail() { printf '%s\n' "$*" >&2; exit 1; }
[[ ${GITHUB_ACTIONS:-} == true && ${RUNNER_ENVIRONMENT:-} == github-hosted &&
   $(uname -s) == Darwin ]] || fail 'Requires a GitHub-hosted macOS runner.'
version='^v?[0-9]+\.[0-9]+\.[0-9]+$'
[[ $# == 2 && $1 =~ $version && $2 =~ $version ]] || fail 'Usage: smoke-macos-update.sh FROM TO'
from=${1#v}
to=${2#v}
case "$(uname -m)" in
  arm64) arch=arm64 ;;
  x86_64) arch=x64 ;;
  *) fail 'Unsupported Mac architecture' ;;
esac
repo=Colin1337X/fyodor
api="https://api.github.com/repos/$repo/releases"
old="Fyodor-$from-macos-$arch.dmg"
new="Fyodor-$to-macos-$arch.dmg"
work=$(mktemp -d "${RUNNER_TEMP:?}/fyodor-update.XXXXXXXX")
work=$(cd "$work" && pwd -P)
mkdir "$work/home" "$work/home/Downloads"
mounted=false
pid=
# The disposable runner owns all downloaded files. Never delete a path
# from the system Downloads folder or recurse into a mounted volume.
cleanup() {
  if [[ -n "$pid" ]]; then
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    pid=
  fi
  if [[ "$mounted" == true ]]; then
    hdiutil detach "$work/mount"
    mounted=false
  fi
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM

fetch() {
  /usr/bin/curl --disable -fsSL --proto '=https' --proto-redir '=https' --retry 3 --max-time 120 "$1" -o "$2"
}
mount_release() {
  local image="$1" ver="$2" metadata="$3" hash
  [[ -f "$image" && ! -L "$image" ]] || fail 'Expected a regular disk image.'
  hash=$(shasum -a 256 < "$image" | awk '{print "sha256:" $1}')
  jq -e --arg tag "v$ver" --arg name "${image##*/}" --arg digest "$hash" --argjson size "$(stat -f %z "$image")" '
    .tag_name == $tag and .prerelease == false and .draft == false and
    ([.assets[] | select(.name == $name)] |
      length == 1 and .[0].state == "uploaded" and .[0].digest == $digest and .[0].size == $size)
  ' "$metadata" >/dev/null || fail "GitHub release verification failed for $image."
  mkdir -p "$work/mount"
  hdiutil attach -readonly -nobrowse -noautoopen -mountpoint "$work/mount" "$image"
  mounted=true
  codesign --verify --deep --strict "$app"
  test "$(plutil -extract CFBundleShortVersionString raw -o - "$app/Contents/Info.plist")" = "$ver"
  echo "Verified ${image##*/} $hash"
}

fetch "$api/latest" "$work/latest.json"
jq -e --arg tag "v$to" '.tag_name == $tag' "$work/latest.json" >/dev/null || fail "Expected latest v$to."
fetch "$api/tags/v$from" "$work/previous.json"
fetch "https://github.com/$repo/releases/download/v$from/$old" "$work/$old"
app="$work/mount/Fyodor.app"
mount_release "$work/$old" "$from" "$work/previous.json"

# GIO can resolve Downloads through the native user directory API or HOME.
targets=("$work/home/Downloads/$new" "$HOME/Downloads/$new")
for target in "${targets[@]}"; do
  [[ ! -e "$target" && ! -L "$target" ]] || fail "Update already exists at $target."
done
printf '[Updates]\nDaily=true\nDownload=true\n' > "$work/workspace.db.upgrade.ini"
/usr/bin/env -i HOME="$work/home" CFFIXED_USER_HOME="$work/home" TMPDIR="$work/" PATH=/usr/bin:/bin LANG=en_US.UTF-8 \
  /usr/bin/sandbox-exec -p '(version 1)(allow default)(deny file-read* (subpath "/opt/homebrew") (subpath "/usr/local") (subpath "/opt/local"))' \
  "$app/Contents/MacOS/fyodor-gui" --store "$work/workspace.db" --namespace upgrade --page settings &
pid=$!
download=
for ((i=0; i<180; i++)); do
  kill -0 "$pid" 2>/dev/null || fail 'Previous desktop exited before downloading the update.'
  for target in "${targets[@]}"; do
    if [[ -f "$target" && ! -L "$target" ]]; then download=$target; break 2; fi
  done
  sleep 1
done
[[ -n "$download" ]] || fail 'Scheduled check did not publish a verified DMG in Downloads.'
cleanup
mount_release "$download" "$to" "$work/latest.json"
bash "$(dirname "$0")/smoke-macos.sh" "$app"
echo "Fyodor $from automatically downloaded and verified $to on macOS $arch."
