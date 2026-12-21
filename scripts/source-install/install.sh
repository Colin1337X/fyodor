#!/usr/bin/env bash
# Run in the installer's private source tree. Requires Bash 3.2 or newer.
set -eo pipefail
fail() { printf 'Fyodor setup failed. %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || fail "Install $1 and try again."; }
usage() {
  cat <<'HELP'
Fyodor source installer

Run with no arguments to compile the desktop and command-line tools for this CPU.
  --check           Check requirements and preview CPU and GPU selection
  --tools-only      Build the backend, CLI, TUI, trainer and utilities without a GUI
  --portable        Keep generic CPU flags and runtime instruction dispatch
  --gpu MODE        auto (default), cpu or cuda (Linux only)
  --prefix PATH     Install into a dedicated absolute directory
  --jobs N          Limit concurrent build processes (default 2)
  --uninstall       Retire a managed install, keeping a recoverable copy
  --help            Show these options

Requires CMake 3.25+, C17 and C++17 compilers, Make or Ninja, Git and Node.js
22.12+. Desktop builds also need Rust, npm and platform libraries.
No administrator rights are needed. Upgrades keep the previous directory.
HELP
}
[[ -n $FY_SOURCE_ROOT && -d $FY_SOURCE_ROOT && -n $FY_SOURCE_VERSION ]] ||
  fail "Run the packaged installer, not the internal build script."
source=$FY_SOURCE_ROOT
scratch=$(dirname "$source")
os=$(uname -s)
arch=$(uname -m)
case "$os" in
  Linux) platform=linux; prefix="${XDG_DATA_HOME:-$HOME/.local/share}/fyodor-local" ;;
  Darwin) platform=macos; prefix="$HOME/Applications/Fyodor Local" ;;
  *) fail "This installer supports Linux and macOS." ;;
esac
[[ $platform == "$FY_SOURCE_PLATFORM" ]] || fail "Use the $platform source installer on this computer."
mode=full
action=install
tune=native
gpu=auto
jobs=2
custom=false
while (($#)); do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --tools-only) mode=tools ;;
    --portable) tune=portable ;;
    --gpu)
      [[ $# -ge 2 && $2 =~ ^(auto|cpu|cuda)$ ]] || fail "Use --gpu auto, cpu or cuda."
      gpu=$2; shift ;;
    --check|--uninstall)
      [[ $action == install ]] || fail "Choose either --check or --uninstall."
      action=${1#--} ;;
    --prefix) [[ $# -ge 2 ]] || fail "Missing directory for --prefix."; prefix=$2; custom=true; shift ;;
    --jobs) [[ $# -ge 2 && $2 =~ ^[1-9][0-9]?$ ]] || fail "Choose 1 to 99 jobs."; jobs=$2; shift ;;
    *) fail "Unknown option $1. Try --help." ;;
  esac
  shift
done
cd "$source"
if [[ $custom == false && $mode == tools ]]; then prefix="$prefix-tools"; fi
safe_path() {
  local allowed='^/[A-Za-z0-9_+./ -]+$'
  [[ $1 =~ $allowed && $1 != */ && $1 != *//* && "/$1/" != */../* && "/$1/" != */./* ]] ||
    fail "Use a dedicated absolute folder with simple path characters, for example --prefix /home/me/Fyodor."
}
safe_path "$prefix"
[[ "$prefix" != "$HOME" && ! -L "$prefix" ]] || fail "Choose a dedicated, non-linked directory."
owner=.fyodor-source-install
managed() {
  [[ -d "$1" && ! -L "$1" && -f "$1/$owner" && ! -L "$1/$owner" ]] &&
    grep -Fxq "Fyodor source install v1" "$1/$owner" && grep -Fxq "prefix=$1" "$1/$owner"
}
if [[ -e "$prefix" ]] && ! managed "$prefix"; then
  fail "An unrelated directory exists at $prefix. Choose a new --prefix."
fi
printf 'Fyodor %s · %s %s · %s\nDestination: %s\n' "$FY_SOURCE_VERSION" "$os" "$arch" "$mode" "$prefix"
menu="${XDG_DATA_HOME:-$HOME/.local/share}/applications/fyodor-local.desktop"
entry="$prefix/share/applications/fyodor.desktop"
if [[ $action != uninstall ]]; then
  need cmake
  need "${CC:-cc}"
  need install
  need node
  need git
  need "${CXX:-c++}"
  node -e 'const [major,minor]=process.versions.node.split(".").map(Number);process.exit(major>22 || major===22 && minor>=12 ? 0 : 1)' ||
    fail "Use Node.js 22.12 or newer to build Taffy."
  if [[ $mode == full ]]; then
    need npm
    need rustc
    need cargo
  fi
  . "$source/scripts/source-install/$platform.sh"
  . "$source/scripts/source-install/cpu.sh"
  fy_platform_check
  cmake_version=$(cmake --version | awk 'NR==1 {print $3}')
  [[ "$cmake_version" =~ ^([0-9]+)\.([0-9]+) ]] &&
    (( BASH_REMATCH[1] > 3 || BASH_REMATCH[1] == 3 && BASH_REMATCH[2] >= 25 )) ||
    fail "Install CMake 3.25 or newer."
  fy_cpu_detect
  printf 'CPU: %s\nCompiler flags: %s\n' "$fy_cpu_label" "${fy_cpu_flags:-portable}"
  # Lock both builds to the same probe result. The desktop still starts in CPU mode.
  build_gpu=cpu
  cuda_args=(-DNYA_ENABLE_CUDA=OFF)
  if [[ $os == Linux ]]; then
    fy_linux_gpu
  elif [[ $gpu == cuda ]]; then
    fail "CUDA is available only in the Linux source installer."
  fi
  if [[ $build_gpu == cuda ]]; then
    printf 'Build target: CPU and CUDA\n'
  else
    printf 'Build target: CPU\n'
  fi
  if [[ $action == check ]]; then exit 0; fi
else
  managed "$prefix" || fail "No managed installation at $prefix."
fi
parent=$(dirname "$prefix")
mkdir -p "$parent"
[[ $(cd "$parent" && pwd -P) == "$parent" ]] || fail "Choose a physical destination path without symlinked parents."
lock="$prefix.fyodor-lock"
mkdir "$lock" 2>/dev/null || fail "Another installation may be in progress at $prefix."
stage=
previous=
cleanup() {
  if [[ -n "$previous" && ! -e "$prefix" && ! -L "$prefix" && -d "$previous" ]]; then
    mv "$previous" "$prefix" || printf 'Restore the previous installation from %s\n' "$previous" >&2
  fi
  if [[ -n "$stage" && "$stage" == "$parent"/.fyodor-stage.* ]]; then rm -rf -- "$stage"; fi
  rmdir "$lock" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM
retire() {
  managed "$prefix" || fail "The destination changed during installation."
  previous="$prefix.previous-$(date +%Y%m%d-%H%M%S)-$$"
  [[ ! -e "$previous" && ! -L "$previous" ]] || fail "Backup path already exists."
  mv "$prefix" "$previous"
  printf 'Previous files retained at %s\n' "$previous"
}
if [[ $action == uninstall ]]; then
  retire
  previous=
  if [[ $os == Linux && -L "$menu" && $(readlink "$menu") == "$entry" ]]; then rm "$menu"; fi
  printf 'Fyodor removed. Your workspace data was left in place.\n'
  exit 0
fi

stage=$(mktemp -d "$parent/.fyodor-stage.XXXXXXXX")
build="$scratch/native"
export CARGO_TARGET_DIR="$scratch/target" CARGO_BUILD_JOBS="$jobs" FYODOR_DEFAULT_COMPUTE=cpu
unset CMAKE_TOOLCHAIN_FILE CMAKE_GENERATOR_PLATFORM CMAKE_GENERATOR_TOOLSET CARGO_BUILD_TARGET
if command -v ninja >/dev/null; then export CMAKE_GENERATOR=Ninja; else export CMAKE_GENERATOR='Unix Makefiles'; need make; fi
printf 'Building the native engine and tools from source…\n'
cmake -S "$source" -B "$build" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
  -DNYA_C_STANDARD=17 -DNYA_ENABLE_COMPANIONS=ON "${cuda_args[@]}" \
  -DNYA_ENABLE_MLX=OFF -DNYA_ENABLE_ROCM=OFF -DNYA_ENABLE_VULKAN=OFF \
  "-DCMAKE_C_FLAGS=$fy_cpu_flags"
cmake --build "$build" --parallel "$jobs" --target fyodor fyodor-tui fyodor-plan fyodor-bench fyodor-backend fyodor-train
printf 'Building Taffy…\n'
taffy_args=(--output "$build/taffy" --jobs "$jobs" --gpu "$build_gpu")
if [[ -z $fy_cpu_flags ]]; then taffy_args+=(--portable); fi
node "$source/integration/llama/build_taffy.mjs" "${taffy_args[@]}" ||
  fail "Taffy build failed. Check the build output. For a CPU-only build, use --gpu cpu."
export FYODOR_TAFFY_DIR="$build/taffy"
mkdir -p "$stage/bin/companions" "$stage/bin/taffy"
install -m 644 "$build/taffy/LICENSE.txt" "$stage/bin/taffy/"
if [[ $os == Darwin ]]; then
  install -m 755 "$build/taffy/libtaffy.dylib" "$stage/bin/taffy/"
  codesign --force --sign - --timestamp=none "$stage/bin/taffy/libtaffy.dylib"
else
  install -m 755 "$build/taffy/libtaffy.so" "$stage/bin/taffy/"
  if [[ $build_gpu == cuda ]]; then
    install -m 755 "$build/taffy/libtaffy-cuda.so" "$stage/bin/taffy/"
  fi
fi
install -m 644 "$build"/companions/*.mjs "$stage/bin/companions/"
install -m 644 LICENSE frontend/public/theme-licenses.txt frontend/public/font-licenses.txt "$stage/"
for tool in fyodor fyodor-tui fyodor-plan fyodor-bench fyodor-backend fyodor-train; do
  install -m 755 "$build/$tool" "$stage/bin/$tool"
  if [[ $os == Darwin ]]; then
    codesign --force --sign - --timestamp=none "$stage/bin/$tool"
    codesign --verify --strict "$stage/bin/$tool"
  fi
done
"$stage/bin/fyodor" train --capabilities
export FYODOR_EXPECT_TAFFY_CUDA=0
if [[ $build_gpu == cuda ]]; then export FYODOR_EXPECT_TAFFY_CUDA=1; fi
node "$source/scripts/release/smoke-backend.mjs" "$stage/bin"
if [[ $mode == full ]]; then
  printf 'Building the desktop app with locked dependencies…\n'
  npm ci --prefix frontend --no-fund --no-audit
  FYODOR_BACKEND_BIN="$build/fyodor-backend" FYODOR_TRAIN_BIN="$build/fyodor-train" \
    npm --prefix frontend run prepare:sidecar
  resources=frontend/src-tauri/resources/backend
  chmod 755 "$resources/fyodor-backend" "$resources/fyodor-train"
  rm -f -- "$resources"/companions/*.ps1 "$resources"/companions/*.cs
  fy_platform_bundle
fi
printf 'Fyodor source install v1\nprefix=%s\nversion=%s\nmode=%s\ncpu=%s\nflags=%s\ngpu=%s\n' \
  "$prefix" "$FY_SOURCE_VERSION" "$mode" "$fy_cpu_label" "$fy_cpu_flags" "$build_gpu" > "$stage/$owner"
if [[ -e "$prefix" || -L "$prefix" ]]; then retire; fi
mv "$stage" "$prefix"
stage=
previous=
if [[ $mode == full && $os == Linux && $custom == false ]]; then
  if [[ ! -e "$menu" && ! -L "$menu" ]]; then
    (mkdir -p "$(dirname "$menu")" && ln -s "$entry" "$menu") ||
      printf 'Open the desktop app directly from the install folder.\n' >&2
  fi
fi
printf 'Installed Fyodor %s\nCLI: %s/bin/fyodor\n' "$FY_SOURCE_VERSION" "$prefix"
if [[ $mode == full ]]; then
  if [[ $os == Darwin ]]; then printf 'Desktop: %s/Fyodor.app\n' "$prefix"
  else printf 'Desktop: %s/bin/fyodor-desktop\n' "$prefix"; fi
fi
