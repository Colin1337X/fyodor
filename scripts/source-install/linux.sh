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
  need readelf
  [[ $(node -p process.arch) == "$node_arch" ]] ||
    fail "Use the native $node_arch build of Node.js for this Linux system."
  if ! command -v pkg-config >/dev/null ||
      ! pkg-config --print-errors --exists 'gtk4 >= 4.6'; then
    fail "Desktop builds need GTK 4.6+ development files. On Debian or Ubuntu use apt install pkg-config libgtk-4-dev. For a headless installation choose --tools-only."
  fi
}

fy_linux_gpu() {
  local root library
  [[ $gpu != cpu ]] || return 0
  # Parse the probe as data. A toolkit root can contain spaces.
  root=$(node "$source/integration/llama/build_taffy.mjs" --gpu "$gpu" --probe |
    node -e '
      const probe = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
      if (probe.enabled === false) {
        console.error("CUDA unavailable. " + probe.reason);
      } else if (probe.enabled === true && typeof probe.root === "string" &&
                 probe.root.startsWith("/") && !/[;\x00-\x1f]/.test(probe.root)) {
        console.error("CUDA architecture: " + probe.arch);
        process.stdout.write(probe.root);
      } else throw Error("Invalid CUDA probe result");
    ') || fail "CUDA detection failed. Check your toolkit or use --gpu cpu."
  if [[ -z $root ]]; then
    [[ $gpu != cuda ]] || fail "CUDA was requested. Check your driver and toolkit or use --gpu cpu."
    return 0
  fi
  build_gpu=cuda
  cuda_args=(-DNYA_ENABLE_CUDA=ON "-DNYA_CUDA_INCLUDE_DIR:PATH=$root/include"
    "-DNYA_NVRTC_INCLUDE_DIR:PATH=$root/include")
  # Prefer the detected toolkit even when a different version is on the
  # loader path. Distribution packages may also use the system library path.
  for library in "$root"/{lib64,lib,targets/"$arch"-linux/lib,lib/"$arch"-linux-gnu}/libnvrtc.so{,.13,.12}; do
    if [[ -f $library ]]; then
      cuda_args+=("-DNYA_CUDA_NVRTC_LIBRARY:FILEPATH=$library")
      break
    fi
  done
}

fy_platform_bundle() {
  local bin="$1" icon=share/icons/hicolor/512x512/apps/fyodor.png
  local executable machine header
  mkdir -p "$stage/share/applications" "$stage/${icon%/*}"
  install -m 644 "$source/gui/icons/icon.png" "$stage/$icon"

  case "$arch" in
    x86_64) machine='Advanced Micro Devices X86-64' ;;
    aarch64) machine=AArch64 ;;
  esac
  for executable in "$bin"/fyodor{,-tui,-gui,-backend,-train}; do
    header=$(LC_ALL=C readelf -h "$executable")
    [[ "$header" == *"Machine:"*"$machine"* ]] || fail "Expected a native $arch executable at $executable."
  done

  # The installer restricts prefix characters. Quote the executable for spaces
  # and use the final location, so no path here depends on the temporary build.
  cat > "$stage/share/applications/fyodor.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Fyodor
Comment=Open the Fyodor workspace
Exec="$prefix/bin/fyodor-gui"
Icon=$prefix/$icon
Terminal=false
Categories=Utility;
EOF
}
