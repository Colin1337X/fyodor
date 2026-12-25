# Fyodor 0.5.2 Setup for Windows x64

The custom Windows installer can build Fyodor from source for the current CPU or install the prebuilt version. Both options work per user. Setup verifies the embedded archives and stages the program on the destination drive. It registers the application in Windows Installed Apps, creates a Start menu entry and offers a desktop shortcut. Models are separate downloads.

## Install, update or remove

Run `Fyodor-0.5.2-windows-x64-installer.exe` from [GitHub Releases](https://github.com/Colin1337X/fyodor/releases). Setup requires .NET Framework 4.8. The default prebuilt installation and the portable ZIP include GTK, icons and settings schemas. Both run offline without MSYS2 or GTK on PATH.

To use the shell launcher from any directory, add the installation’s `backend` folder to your user PATH. Run `fyodor` to choose CLI, TUI or GUI, or start the desktop with `fyodor gui`. The Start menu shortcut opens the same native application.

- **Fresh install** — Accept `%LOCALAPPDATA%\Programs\Fyodor` or browse to a new or empty local folder. Choose whether to create a desktop shortcut. Setup always adds a Start menu entry.
- **Upgrade from 0.3.0, 0.4.0, 0.4.1, 0.4.2, 0.4.3, 0.4.4, 0.5.0, 0.5.1 or an earlier 0.5.2 installation** — Close Fyodor and its tools. Run the new installer and choose **Update or repair**. Setup reuses the registered folder and desktop shortcut preference. If registration is missing, select the folder containing the original `.fyodor-install.manifest`. Setup adds the font notice on 0.3.0 and updates the managed notice on 0.4.0. If a local or edited file blocks the update, move it somewhere safe before trying again.
- **Repair** — Run Setup again to restore missing application files. Setup checks ownership and refuses to overwrite edited files. If updating files or registering Windows shortcuts fails, Setup attempts to restore the previous installation.
- **Portable copies** — Extract the whole ZIP into a new folder. Keep the DLLs, `gtk` and `backend` beside `fyodor-desktop.exe` and double-click it. Setup does not adopt an unmarked portable folder. The remote gateway is distributed separately.
- **Remove** — Use Windows Installed Apps or open `Uninstall.exe` in the installation folder. Setup leaves workspaces, models, extra files and edited files in place.

## Compile on this computer

To compile locally, select **Compile from source for this CPU**. Choose **Compile from source with generic CPU settings** to build for another x64 computer. **Install the prebuilt version** skips the build and works offline.

The source build compiles the C desktop, six native tools and Taffy. It reuses the package’s launchers, companion scripts, notices and NVIDIA runtime files. Install the compiler, Make, pkg-config and GTK development files in an MSYS2 UCRT64 shell. Add its `bin` folder (typically `C:\msys64\ucrt64\bin`) to PATH and reopen Setup.

```sh
pacman -S --needed mingw-w64-ucrt-x86_64-{gcc,make,pkgconf,gtk4}
```

Install the remaining tools and reopen Setup so it can see your updated PATH.

- CMake 3.25 or newer and Git for Windows. Keep the UCRT64 bin directory ahead of other MinGW distributions. Setup checks `pkg-config --atleast-version=4.6 gtk4` and configures CMake with `-DFYODOR_GUI=ON`.
- Node.js 22.12 or newer for Taffy build scripts and backend verification. Taffy downloads a pinned upstream source archive unless `FYODOR_TAFFY_ARCHIVE` points to a verified local copy.
- For native Fyodor CUDA inference and training, supply CUDA 12 or 13 headers via `CUDA_PATH`, or set `NYA_CUDA_INCLUDE_DIR` and `NYA_NVRTC_INCLUDE_DIR` to the directories containing `cuda.h` and `nvrtc.h`.
- For Taffy GPU offloading, install Ninja and the CUDA 12 or 13 toolkit, including `nvcc`, the runtime and cuBLAS. Setup checks for a compatible NVIDIA GPU and an x64 MSVC toolchain. Set `CUDA_PATH` to the toolkit root if Setup cannot find it.

Setup always installs CPU Taffy. In the default `FYODOR_TAFFY_GPU=auto` mode the source build adds a CUDA plugin when the probe succeeds. Set `FYODOR_TAFFY_GPU=cuda` before starting Setup to require CUDA or `FYODOR_TAFFY_GPU=cpu` to build both engines for CPU only. Prebuilt installation uses the exact bundle identified in Setup and requires no local CUDA toolkit.

Allow several GiB of free space for temporary builds. Setup tests the compiler’s native CPU flags locally and shows the selected instruction set during compilation. If the probe fails, Setup keeps generic x64 flags and runtime instruction selection.

A build failure stops setup before it replaces an installed version. To skip compilation, explicitly choose the prebuilt version in Setup or extract the portable ZIP.

## Build the portable archive

For the smaller release ZIP, install 7-Zip on the build machine. The packager uses the standard Program Files location or accepts a path to the 7z executable through the -SevenZip option. It writes standard Deflate entries compatible with Explorer, then reads them back and compares every file digest. If 7-Zip is unavailable the packager uses .NET Deflate. Neither installation nor extraction requires 7-Zip.

Use the Windows x64 build tools above with Ninja, GTK and NVIDIA's Windows x64 CUDA 13.1 redistributable archives. Set `$cuda` to the extracted `cuda_cudart` directory and `$nvrtc` to the extracted `cuda_nvrtc` directory. Keep both outside the output directory. The package includes the native CUDA provider and portable CPU Taffy. It packages the GTK DLLs from the SDK prefix recorded by CMake, including compiler runtime libraries from the GCC prefix. Use a clean MSYS2 installation with a local pacman database. For a separate extracted SDK, pass `-GtkPackageDirectory` pointing to its matching `.pkg.tar.zst` archives. The packager reads package metadata to generate `gtk/NOTICE.txt` with versions, source links, build recipes and license texts.

```powershell
cmake -S . -B build-windows -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF `
    '-DCMAKE_C_COMPILER=gcc.exe' '-DCMAKE_EXE_LINKER_FLAGS=-s -static-libgcc -Wl,--no-insert-timestamp' `
    -DFYODOR_GUI=ON -DNYA_C_STANDARD=17 -DNYA_ENABLE_COMPANIONS=ON -DNYA_ENABLE_CUDA=ON `
    "-DNYA_CUDA_INCLUDE_DIR:PATH=$cuda/include" "-DNYA_NVRTC_INCLUDE_DIR:PATH=$nvrtc/include" `
    -DNYA_ENABLE_CUTLASS=OFF -DNYA_ENABLE_MLX=OFF -DNYA_ENABLE_ROCM=OFF -DNYA_ENABLE_VULKAN=OFF
cmake --build build-windows --parallel 3 --target fyodor fyodor-gui fyodor-tui fyodor-bench fyodor-plan fyodor-backend fyodor-train
node integration/llama/build_taffy.mjs --output build-windows/taffy --jobs 3 --portable --gpu cpu
.\scripts\release\package-windows.ps1 -BuildDirectory .\build-windows -TaffyDirectory .\build-windows\taffy `
    -NvrtcDirectory $nvrtc -OutputDirectory .\build-installer
```

## Build the installer

Use 64-bit Windows PowerShell and the .NET Framework 4.8 compiler included with Windows. Build from the repository root using the reviewed, single-root portable ZIP for the same Fyodor version. Compare the ZIP with the published SHA-256 digest before using a downloaded archive.

```powershell
$archive = '.\build-installer\Fyodor-0.5.2-windows-x64-portable.zip'
node scripts/source-install/package.mjs windows .\build-installer
$source = '.\build-installer\Fyodor-0.5.2-windows-x64-source.zip'
.\scripts\installer\build.ps1 -Archive $archive -SourceArchive $source -OutputDirectory .\build-installer
```

The source packager reads the committed tree at HEAD. Setup embeds the original source ZIP and recompresses the prebuilt files together with Windows LZMS. It validates SHA-256 digests before and after decompression and uses the same ZIP entry and ownership checks for every installation. Large custom payloads of 255 MiB or more, including some optional Taffy CUDA bundles, keep the original ZIP for streaming extraction. The executable also includes the installer interface and a separate uninstaller. The build and tests read the version from the root [CMakeLists.txt](../../CMakeLists.txt) and check it against [app.manifest](app.manifest). For a new release, update the manifest and include the previous version in the upgrade tests.

Package the CMake output `fyodor-gui.exe` as `fyodor-desktop.exe` in the ZIP root to preserve existing shortcuts and upgrade manifests. The command-line launcher checks first for an adjacent `fyodor-gui.exe`, then for the packaged desktop when running under `backend\` with `Start-Fyodor.cmd` at the root.

The portable ZIP must have one root named `Fyodor-0.5.2-windows-x64/` and the 26 application files listed below plus the [GTK runtime inventory](gtk-runtime.txt). The standard package contains 92 files. A Taffy CUDA package adds exactly four more. Use forward slashes in ZIP paths. Copy both notice files byte for byte from `frontend/public`. Setup checks the [payload allowlist](Package.cs) during extraction and adds its own uninstaller and manifest.

| Folder inside the ZIP root | Files |
| --- | --- |
| Root | `fyodor-desktop.exe`, `LICENSE.txt`, `README.txt`, `THIRD-PARTY-NOTICES.txt`, `Start-Fyodor.cmd`, `Start-Fyodor-CLI.cmd`, `Start-Fyodor-TUI.cmd`, `Start-Fyodor-Companion.cmd` |
| `backend/` | `fyodor.exe`, `fyodor-backend.exe`, `fyodor-bench.exe`, `fyodor-plan.exe`, `fyodor-train.exe`, `fyodor-tui.exe`, `nvrtc-builtins64_131.dll`, `nvrtc64_130_0.dll`, `CUDA-LICENSE.txt`, `theme-licenses.txt`, `font-licenses.txt` |
| `backend/taffy/` | `taffy.dll`, `LICENSE.txt` |
| `backend/companions/` | `Fyodor-Companion.ps1`, `fyodor_agent.mjs`, `fyodor_desktop_tools.mjs`, `fyodor_desktop_win32.cs`, `neutrino_fyodor.mjs` |

The GTK inventory includes the 61 dependent DLLs and two GLib process helpers beside the desktop and three files under `gtk/`. The schema compiler processes only GTK settings. A GResource stores the Adwaita icons referenced by the C sources. To update the runtime, check recursive DLL imports against the UCRT64 SDK, update the inventory, and test the extracted and installed desktop with only Windows system directories on PATH. Keep the DLL names and owning MSYS2 packages in the inventory. A changed file set requires a new installation manifest version and an upgrade test.

A CUDA package adds `taffy-cuda.dll`, `cudart64_13.dll`, `cublas64_13.dll` and `cublasLt64_13.dll` in `backend/taffy/`. For CUDA 12, replace all three `_13` suffixes with `_12`. Setup rejects partial and mixed sets. Files from a local compilation can replace this set, change CUDA versions or leave only CPU Taffy.

Setup records the final SHA-256 hashes in a v5 manifest for GTK with CPU Taffy or a v6 manifest for GTK with the Taffy CUDA bundle. Setup also reads earlier v1 through v4 manifests when upgrading. An update removes obsolete CUDA files only if their hashes match the old manifest. If you modified a managed file, move it somewhere safe before retrying. Uninstall preserves modified files.

## Test

```powershell
.\scripts\installer\tests\run-tests.ps1
.\scripts\installer\tests\test-ui.ps1 -Archive $archive
.\scripts\installer\tests\test-ui.ps1 -Archive $archive -SourceArchive $source -Compile
```

The core tests use inert archives to check upgrades from versions 0.3.0 through 0.5.1, including CPU and CUDA installations of 0.4.3, 0.4.4, 0.5.0 and 0.5.1. They verify LZMS extraction and rejection of corrupt data, oversized output, incorrect lengths and incorrect digests. They also test CPU to CUDA upgrades, migrations between CUDA versions, recovery from a missing library, rejection of mismatched sets, rollback on failure, and preservation of local files on removal. The interface test compiles a separate test build, redirects shortcuts and registration into its own temporary folder and checks install, repair and uninstall against the real ZIP. It verifies the desktop with a clean PATH before and after deleting and repairing GTK files. The production executable has no automatic installation mode. Publish only the production build and its SHA-256 digest.
