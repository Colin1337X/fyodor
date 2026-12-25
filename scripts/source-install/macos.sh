#!/usr/bin/env bash
# Shared by local builds and release packaging. Support macOS /bin/bash 3.2.

fy_platform_check() {
  local version node_arch
  [[ "$os" == Darwin ]] || fail "The macOS installer requires a Mac."
  case "$arch" in
    arm64) node_arch=arm64 ;;
    x86_64) node_arch=x64 ;;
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

  version=$(sw_vers -productVersion)
  [[ ${version%%.*} =~ ^[0-9]+$ && ${version%%.*} -ge 14 ]] ||
    fail "Fyodor desktop requires macOS 14 or later. Use the tools-only installer on this Mac."
  export MACOSX_DEPLOYMENT_TARGET=14.0
  need plutil
  need otool
  need strip
  need install_name_tool
  need node
  [[ $(node -p process.arch) == "$node_arch" ]] ||
    fail "Use the native $node_arch build of Node.js for this Mac."
  if ! command -v pkg-config >/dev/null ||
      ! pkg-config --print-errors --exists 'gtk4 >= 4.6'; then
    fail "Desktop builds need GTK 4.6+ development files. Use brew install pkgconf gtk4 or choose --tools-only."
  fi
}

fy_platform_bundle() {
  local bin="$1" app="$stage/Fyodor.app" file
  local contents="$app/Contents" resources="$app/Contents/Resources"
  [[ ! -e "$app" && ! -L "$app" ]] || fail "The staging directory already contains Fyodor.app."
  mkdir -p "$contents/MacOS" "$resources"/{companions,taffy}
  install -m 644 "$source/gui/icons/icon.icns" "$resources/Fyodor.icns"
  install -m 644 "$source/LICENSE" "$source/frontend/public/theme-licenses.txt" \
    "$source/frontend/public/font-licenses.txt" "$resources/"
  install -m 644 "$bin"/companions/*.mjs "$resources/companions/"
  install -m 644 "$bin/taffy/LICENSE.txt" "$resources/taffy/"
  install -m 755 "$bin/taffy/libtaffy.dylib" "$resources/taffy/"
  install -m 755 "$bin"/fyodor{,-tui,-gui,-bench,-plan,-backend,-train} "$contents/MacOS/"
  # Keep non-executable resources out of MacOS, preserving sibling lookup by
  # every CLI process even when the application has moved after installation.
  ln -s ../Resources/companions "$contents/MacOS/companions"
  ln -s ../Resources/taffy "$contents/MacOS/taffy"

  cat > "$contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleExecutable</key><string>fyodor-gui</string>
  <key>CFBundleName</key><string>Fyodor</string>
  <key>CFBundleIconFile</key><string>Fyodor.icns</string>
  <key>CFBundleIdentifier</key><string>ai.fyodor.desktop</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$FY_SOURCE_VERSION</string>
  <key>CFBundleVersion</key><string>$FY_SOURCE_VERSION</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
EOF
  # The prebuilt command-line archive shares SQLite between tools. Stage it
  # beside the executables so the relocation pass sees their original paths.
  local sqlite=libfyodor-sqlite.dylib
  if [[ -f "$bin/$sqlite" ]]; then
    install -m 755 "$bin/$sqlite" "$contents/MacOS/"
  fi
  node "$source/scripts/release/macos-runtime.mjs" "$app" "$arch"
  if [[ -f "$bin/$sqlite" ]]; then
    [[ -s "$contents/Frameworks/$sqlite" ]] || fail "SQLite was not relocated into the bundle."
    rm "$contents/MacOS/$sqlite"
  fi
  plutil -lint "$contents/Info.plist"
  for file in "$contents"/Frameworks/* "$contents"/MacOS/fyodor* "$resources/taffy/libtaffy.dylib"; do
    [[ -f "$file" && -x "$file" && ! -L "$file" ]] || fail "Missing executable $file."
    [[ $(lipo -archs "$file") == "$arch" ]] || fail "Expected a native $arch executable at $file."
    codesign --force --sign - --timestamp=none "$file"
  done
  codesign --force --sign - --timestamp=none "$app"
  codesign --verify --deep --strict "$app"
  node "$source/scripts/release/smoke-backend.mjs" "$contents/MacOS"
  if [[ "$bin" == "$stage/bin" ]]; then
    # The source installation's CLI must launch the same relocatable app.
    ln -sf ../Fyodor.app/Contents/MacOS/fyodor-gui "$bin/fyodor-gui"
  fi
}
