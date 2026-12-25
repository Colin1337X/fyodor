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
mkdir "$work/Applications"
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

# Copy the app and eject the original, just as for a Finder install.
# The DMG smoke test separately blocks access to Homebrew.
ditto "$app" "$work/Applications/Fyodor.app"
cleanup
client="$work/Applications/Fyodor.app"
codesign --verify --deep --strict "$client"

# Keep the disposable runner's user session for the native Downloads directory.
folder=$(/usr/bin/osascript -l JavaScript -e 'ObjC.import("Foundation"); ObjC.unwrap($.NSSearchPathForDirectoriesInDomains($.NSDownloadsDirectory,$.NSUserDomainMask,true).firstObject)')
[[ "$folder" == /* ]] || fail 'Cannot resolve the user Downloads directory.'
download="$folder/$new"
[[ ! -e "$download" && ! -L "$download" ]] || fail "Update already exists at $download."
mkdir -p "$folder"
echo "Checking for a scheduled download in $folder"
/usr/bin/curl --disable --globoff --silent --show-error --fail --proto '=https' \
  --proto-redir '=https' --location --max-redirs 0 --connect-timeout 12 --max-time 30 \
  --max-filesize 2097152 --user-agent Fyodor-Desktop --url "$api/latest" \
  -o "$work/feed.json" -w 'Desktop metadata HTTP %{http_code}\n'
jq -e --arg tag "v$to" '.tag_name == $tag' "$work/feed.json" >/dev/null || fail 'Stale desktop release metadata.'
printf '[Updates]\nDaily=true\nDownload=true\n' > "$work/workspace.db.upgrade.ini"
PATH=/usr/bin:/bin:/usr/sbin:/sbin "$client/Contents/MacOS/fyodor-gui" \
  --store "$work/workspace.db" --namespace upgrade --page settings &
pid=$!
# On hosted Intel Macs the first desktop launch and the transfer together
# can take over two minutes. Leave headroom for slower runners.
for ((i=0; i<300; i++)); do
  kill -0 "$pid" 2>/dev/null || fail 'Previous desktop exited before downloading the update.'
  [[ ! -f "$download" ]] || break
  if ((i == 45 || i == 120 || i == 240)); then
    ps -p "$pid" -o state,etime,pcpu,comm
    find "$folder" -maxdepth 1 -name '.fyodor-*.part' -exec stat -f 'Partial download %z bytes' {} \;
  fi
  sleep 1
done
if [[ ! -f "$download" ]]; then
  sample "$pid" 1 -file "$work/app.sample" 2>/dev/null || true
  grep -E 'fyodor-gui|[gG]tk|g_main_loop|curl|NSAlert' "$work/app.sample" | head -30 || true
  fail 'Scheduled check did not publish a verified DMG in Downloads.'
fi
cleanup
mount_release "$download" "$to" "$work/latest.json"
bash "$(dirname "$0")/smoke-macos.sh" "$app"
echo "Fyodor $from automatically downloaded and verified $to on macOS $arch."
