#!/usr/bin/env bash
# Sourced by the local installer. Keep this compatible with macOS /bin/bash 3.2.

fy_platform_check() {
  local version node_arch rust_host
  [[ "$os" == Darwin ]] || fail "The macOS installer requires a Mac."
  case "$arch" in
    arm64) node_arch=arm64; rust_host=aarch64-apple-darwin ;;
    x86_64) node_arch=x64; rust_host=x86_64-apple-darwin ;;
    *) fail "Unsupported macOS architecture $arch." ;;
  esac
  if [[ $(sysctl -in sysctl.proc_translated 2>/dev/null || true) == 1 ]]; then
    fail "Open a native terminal without Rosetta and rerun the installer to build for Apple silicon."
  fi
  xcode-select -p >/dev/null 2>&1 && xcrun --sdk macosx --find clang >/dev/null 2>&1 &&
    xcrun --sdk macosx --show-sdk-path >/dev/null 2>&1 ||
    fail "Install Xcode Command Line Tools with xcode-select --install, then rerun the installer."
  need codesign
  need lipo
  [[ "$mode" == full ]] || return 0

  # Match the desktop target in frontend/src-tauri/tauri.macos.conf.json.
  version=$(sw_vers -productVersion)
  [[ ${version%%.*} =~ ^[0-9]+$ && ${version%%.*} -ge 14 ]] ||
    fail "Fyodor desktop requires macOS 14 or later. Use the tools-only installer on this Mac."
  export MACOSX_DEPLOYMENT_TARGET=14.0
  need ditto
  need plutil
  need node
  need rustc
  [[ $(node -p process.arch) == "$node_arch" ]] ||
    fail "Use the native $node_arch build of Node.js for this Mac."
  [[ $(rustc -vV) == *"host: $rust_host"* ]] ||
    fail "Select the native Rust toolchain for $rust_host and retry."
}

fy_platform_bundle() {
  local app="$stage/Fyodor.app" built resources backend plist executable file unexpected
  (
    cd "$source/frontend"
    # A local build must not import signing credentials or request notarization.
    unset APPLE_CERTIFICATE APPLE_CERTIFICATE_PASSWORD APPLE_ID APPLE_PASSWORD APPLE_TEAM_ID
    unset APPLE_API_KEY APPLE_API_KEY_PATH APPLE_API_ISSUER CARGO_BUILD_TARGET
    export APPLE_SIGNING_IDENTITY=-
    npm run tauri -- build --ci --bundles app -- --locked
  )
  built="$CARGO_TARGET_DIR/release/bundle/macos/Fyodor.app"
  [[ -d "$built" && ! -L "$built" ]] || fail "Tauri did not produce $built."
  [[ ! -e "$app" && ! -L "$app" ]] || fail "The staging directory already contains Fyodor.app."
  ditto --norsrc --noextattr "$built" "$app"
  resources="$app/Contents/Resources"
  backend="$resources/backend"
  plist="$app/Contents/Info.plist"
  [[ -d "$backend" && ! -L "$app/Contents" && ! -L "$resources" && ! -L "$backend" ]] ||
    fail "Missing or linked backend directory in Fyodor.app."
  unexpected=$(find "$backend" \( -type l -o -iname '*.exe' -o -iname '*.dll' -o -iname '*.py' \) -print)
  [[ -z "$unexpected" ]] || fail "Unexpected backend resources in Fyodor.app."
  plutil -lint "$plist"
  executable=$(plutil -extract CFBundleExecutable raw -o - "$plist")
  [[ -n "$executable" && "$executable" != */* ]] || fail "Invalid desktop executable name in Info.plist."
  install -m 644 "$source/LICENSE" "$source/frontend/public/theme-licenses.txt" \
    "$source/frontend/public/font-licenses.txt" "$resources/"

  # Sign each sidecar before sealing the app's resources. No keychain identity is needed.
  chmod 755 "$backend/fyodor-backend" "$backend/fyodor-train" "$backend/taffy/libtaffy.dylib"
  for file in "$app/Contents/MacOS/$executable" "$backend/fyodor-backend" "$backend/fyodor-train" "$backend/taffy/libtaffy.dylib"; do
    [[ -f "$file" && -x "$file" && ! -L "$file" ]] || fail "Missing executable $file."
    [[ $(lipo -archs "$file") == "$arch" ]] || fail "Expected a native $arch executable at $file."
    if [[ "$file" == "$backend/"* ]]; then
      codesign --force --sign - --timestamp=none "$file"
      codesign --verify --strict "$file"
    fi
  done
  codesign --force --sign - --timestamp=none "$app"
  codesign --verify --deep --strict "$app"
  node "$source/scripts/release/smoke-backend.mjs" "$backend"
}
