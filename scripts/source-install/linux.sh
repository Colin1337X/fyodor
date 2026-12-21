#!/usr/bin/env bash
# Sourced by the local installer. All installed files stay inside its staging tree.

fy_platform_check() {
  local node_arch
  [[ "$os" == Linux ]] || fail "The Linux installer requires Linux."
  case "$arch" in
    x86_64) node_arch=x64 ;;
    aarch64) node_arch=arm64 ;;
    *) fail "Unsupported Linux architecture $arch." ;;
  esac
  need install
  if ! command -v make >/dev/null && ! command -v ninja >/dev/null; then
    fail "Install a native C toolchain and Make or Ninja. On Debian or Ubuntu use apt install build-essential cmake."
  fi
  [[ "$mode" == full ]] || return 0

  need node
  need rustc
  need readelf
  [[ $(node -p process.arch) == "$node_arch" ]] ||
    fail "Use the native $node_arch build of Node.js for this Linux system."
  [[ $(rustc -vV) == *"host: $arch-"*"-linux-"* ]] ||
    fail "Select a native $arch Linux Rust toolchain and retry."
  if ! command -v pkg-config >/dev/null ||
      ! pkg-config --print-errors --exists 'gtk+-3.0 >= 3.24' 'webkit2gtk-4.1 >= 2.40'; then
    fail "Desktop builds require pkg-config and development packages for GTK 3.24 and WebKitGTK 4.1 (2.40 or later). On Debian or Ubuntu use apt install pkg-config libgtk-3-dev libwebkit2gtk-4.1-dev. For a headless installation choose tools only."
  fi
}

fy_platform_bundle() {
  local resources="$source/frontend/src-tauri/resources/backend"
  local backend="$stage/lib/Fyodor/backend" desktop="$stage/bin/fyodor-desktop"
  local icon=share/icons/hicolor/256x256/apps/fyodor.png
  local executable machine header
  (
    cd "$source/frontend"
    unset CARGO_BUILD_TARGET
    npm run tauri -- build --ci --no-bundle -- --locked
  )

  # Tauri looks for ../lib/Fyodor relative to the executable. Use the same
  # layout as the Linux release without requiring a Debian package manager.
  mkdir -p "$stage/bin" "$backend/companions" "$stage/share/applications" "$stage/${icon%/*}"
  install -m 755 "$CARGO_TARGET_DIR/release/fyodor-desktop" "$desktop"
  install -m 755 "$resources/fyodor-backend" "$resources/fyodor-train" "$backend/"
  install -m 644 "$resources/companions/"*.mjs "$backend/companions/"
  cp -R "$resources/taffy" "$backend/"
  chmod 755 "$backend/taffy/libtaffy.so"
  install -m 644 "$source/LICENSE" "$source/frontend/public/theme-licenses.txt" \
    "$source/frontend/public/font-licenses.txt" "$backend/"
  install -m 644 "$source/frontend/src-tauri/icons/128x128@2x.png" "$stage/$icon"

  case "$arch" in
    x86_64) machine='Advanced Micro Devices X86-64' ;;
    aarch64) machine=AArch64 ;;
  esac
  for executable in "$desktop" "$backend/fyodor-backend" "$backend/fyodor-train"; do
    header=$(LC_ALL=C readelf -h "$executable")
    [[ "$header" == *"Machine:"*"$machine"* ]] || fail "Expected a native $arch executable at $executable."
  done
  node "$source/scripts/release/smoke-backend.mjs" "$backend"

  # The installer restricts prefix characters. Quote the executable for spaces
  # and use the final location, so no path here depends on the temporary build.
  cat > "$stage/share/applications/fyodor.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Fyodor
Comment=Chat with and train local AI models
Exec="$prefix/bin/fyodor-desktop"
Icon=$prefix/$icon
Terminal=false
Categories=Utility;
EOF
}
