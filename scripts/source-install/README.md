# Build Fyodor on Linux or macOS

Download the source installer for your operating system from [GitHub Releases](https://github.com/Colin1337X/fyodor/releases/latest). Each installer includes the Fyodor source for that release. It detects the local CPU, compiles the engine and tools, and builds the desktop app unless you choose `--tools-only`. Run it as your regular user.

These builds use the CPU for inference and training. CUDA, Vulkan, ROCm and MLX are disabled. Taffy, the patched llama.cpp engine, builds alongside Fyodor. Model weights are separate downloads. For a ready-to-run package, see the [Linux and macOS downloads](../release/README.md).

## Requirements

Both systems need Bash 3.2 or later, `awk`, `base64`, `mktemp`, `tar` with gzip, CMake 3.25 or later, C17 and C++17 compilers, Git, Node.js 22.12 or later and Make or Ninja. The temporary directory must permit running compiled programs. Set `CC` to select a compiler and `TMPDIR` to select a writable build location.

For the **desktop**, install native builds of npm and a current stable Rust toolchain with Cargo. Allow network access for npm and Cargo to fetch locked dependencies. The tools-only build skips npm and Cargo. Both builds fetch a pinned llama.cpp archive for Taffy and check its SHA-256 before applying Fyodor's patch. Set `FYODOR_TAFFY_ARCHIVE` to use a [local copy](../../integration/llama/README.md). The optional agent and Neutrino companions still need Node.js at runtime.

### Linux

Linux supports x86_64 and aarch64. The installer uses `sha256sum`. The desktop needs `readelf`, `pkg-config`, GTK 3.24 and WebKitGTK 4.1 version 2.40 or newer, including development headers. On Debian or Ubuntu, install the following packages, skipping the second command for a tools-only build.

```sh
sudo apt install build-essential cmake git curl
sudo apt install binutils pkg-config libgtk-3-dev libwebkit2gtk-4.1-dev
```

### macOS

Intel and Apple silicon Macs need Xcode Command Line Tools (`xcode-select --install`), CMake and `shasum`. Run a native terminal on Apple silicon with Rosetta disabled. The desktop requires macOS 14 or later. The installer uses local ad-hoc signatures for the tools and app. It does not request a signing identity or notarization.

## Check and install

In Terminal, open the download directory and run the block for your system. Compare the printed SHA-256 digest with the published checksum before continuing.

**Linux**

```sh
installer=./Fyodor-0.4.2-linux-source-installer.sh
sha256sum "$installer"
```

**macOS**

```sh
shasum -a 256 Fyodor-0.4.2-macos-source-installer.zip
```

Extract the ZIP in Finder, open Terminal in the folder containing `Install Fyodor.command`, and set the installer path.

```sh
installer='./Install Fyodor.command'
```

On either system, preview the destination and CPU settings, then install. The check runs the compiler probe without building Fyodor or changing the installation.

```sh
bash "$installer" --check
bash "$installer"
```

For a headless system, use the following commands instead.

```sh
bash "$installer" --tools-only --check
bash "$installer" --tools-only
```

| Option | Effect |
| --- | --- |
| `--prefix "$HOME/Fyodor"` | Select a new, dedicated absolute directory or reuse a managed installation. Use a physical path with no symlinks. Allowed characters are ASCII letters, digits, spaces, slashes, dots, underscores, plus and minus signs. |
| `--jobs 1` | Reduce memory pressure during builds. The default is 2 parallel jobs, with a range of 1 to 99. |
| `--portable` | Skip native CPU probing and keep runtime instruction selection. |
| `--help` | List all options. |

## Launch

| System | Default installation folder | Desktop launcher inside that folder |
| --- | --- | --- |
| Linux | `${XDG_DATA_HOME:-$HOME/.local/share}/fyodor-local` | `bin/fyodor-desktop` |
| macOS | `$HOME/Applications/Fyodor Local` | `Fyodor.app` |

The tools-only default adds `-tools` to the folder name. An explicit `--prefix` always selects the exact folder. The default Linux desktop install also adds an applications menu link if its name is available. The installer prints the full launch paths and leaves your shell profile alone.

From the installation folder, run `./bin/fyodor doctor`, `./bin/fyodor tui` or `./bin/fyodor train --capabilities`. The `bin` folder also includes `fyodor-backend`, `fyodor-train`, `fyodor-bench` and `fyodor-plan`.

## How CPU selection works

The installer compiles and runs a small baseline program, then tries a tuned build with `-march=native` on x86_64 or `-mcpu=native` on ARM64. It reports the instruction set exercised and records the flags in `.fyodor-source-install`. If the tuned probe fails, the installer uses portable flags. A failed baseline probe stops setup.

On x86, Fyodor selects AVX-512 kernels when AVX-512F, AVX-512BW, AVX2 and F16C are available. Otherwise, AVX2 with F16C selects the AVX2 kernels. Older CPUs use portable kernels. The ARM probe checks NEON. Use `--portable` if the exposed CPU features may change, such as after moving a virtual machine. The build still targets the current operating system and architecture.

## Update, remove or restore

Close Fyodor and run the new source installer with the same mode and destination. Setup checks the staged build before replacing an existing managed installation. It refuses to take over an unrelated folder. A successful update keeps the old folder beside the new one as `<prefix>.previous-<timestamp>-<pid>`.

To remove a full default installation, run `bash "$installer" --uninstall`. Include `--tools-only` for the default tools folder, or repeat the original `--prefix` for a custom location. Removal keeps a recoverable copy and leaves workspace data in place. Linux removes the menu link only if it points to that installation.

To restore, close Fyodor, retire the current installation if present, then rename the desired backup to its exact original path. Launch directly from the restored folder. Backups consume disk space until you remove them. Keep models and workspace backups outside the installation folder.

## Build the source installers

From the repository root, use Node.js and Git to package the required source files from `git archive HEAD`. Uncommitted edits are excluded. Creating the macOS installer also requires the `zip` command. Replace `OUTPUT_DIRECTORY` with a destination folder.

```sh
node scripts/source-install/package.mjs linux OUTPUT_DIRECTORY
node scripts/source-install/package.mjs macos OUTPUT_DIRECTORY
```
