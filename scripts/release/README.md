# Fyodor for Linux and macOS

Choose a file from [GitHub Releases](https://github.com/Colin1337X/fyodor/releases/latest). Run `uname -m` in a terminal if you are unsure which CPU you have.

| System | Download |
| --- | --- |
| Ubuntu 24.04 on x86_64 | `linux-x64.deb` |
| Ubuntu 24.04 on aarch64 | `linux-arm64.deb` |
| Linux with compatible system libraries | `linux-x64.tar.gz` or `linux-arm64.tar.gz` |
| Apple silicon Mac | `macos-arm64.dmg` |
| Intel Mac | `macos-x64.dmg` |
| Command line and terminal UI | The matching `-tools.tar.gz` for your OS and CPU |
| Build locally on Linux, x86_64 or aarch64 | `Fyodor-0.5.2-linux-source-installer.sh` |
| Build locally on macOS, Intel or Apple silicon | `Fyodor-0.5.2-macos-source-installer.zip` |

The [source installer guide](../source-install/README.md) covers build dependencies, hardware detection, tools-only installs and restoring a previous version. Each source installer compiles on the destination computer. Linux users with a compatible NVIDIA driver and CUDA toolkit can run the source installer with `--check --gpu cuda` to preview GPU support. Install with `--gpu cuda` to require it.

The prebuilt Linux and macOS packages use CPU inference and training. The desktop includes its own backend and trainer. Bring your own model weights. The optional agent and Neutrino integrations need Node.js 22 or later. Taffy, the patched llama.cpp engine, is included. Neutrino, standalone upstream llama.cpp tools and GPU runtimes are separate.

Open the C desktop to edit library entries and run local prompts. Use `fyodor gui --model /path/to/model.gguf` to start with a model selected. The [remote gateway](../remote/README.md) is distributed separately.

## Linux

On Ubuntu, install the downloaded Debian package with `sudo apt install ./Fyodor-0.5.2-linux-x64.deb`, substituting your filename. Open Fyodor from the applications menu or run `fyodor` in a terminal to choose the CLI, TUI or GUI. Start an interface directly with `fyodor cli`, `fyodor tui` or `fyodor gui`.

For a local install without a package manager, extract the desktop tarball and run `./bin/fyodor` inside the extracted folder. Keep `bin` and `lib` together. The GUI uses the host GTK 4 libraries. The binaries are built on Ubuntu 24.04 and may require newer libraries than older distributions provide.

## macOS

Open the disk image for your CPU, drag Fyodor to Applications and eject the image. Launch the app from Finder or run `/Applications/Fyodor.app/Contents/MacOS/fyodor` in Terminal. The application and tools are ad-hoc signed. They have no Apple Developer ID signature or notarization, so Gatekeeper may prevent opening a downloaded copy.

Fyodor 0.5.2 includes GTK in the app. No separate Homebrew installation is required to run it. Keep `Contents/Frameworks` and `Contents/Resources` inside the app when moving it. The bundled libraries determine the minimum macOS version in `Info.plist`. See the release notes for each architecture. The terminal tools archive runs without GTK.

The Mac packager removes private symbols from the copies of the bundled libraries before signing. It includes the Adwaita icons referenced in the desktop sources and the compiled MIME database. GTK supplies the standard control icons and macOS supplies localized file type descriptions. The app keeps all image loaders and third-party notices.

## Terminal tools

Extract the tools archive. Open a terminal in its top-level directory and keep the executables, `taffy` and `companions` folders together. The Mac tools share a private SQLite library. Keep `libfyodor-sqlite.dylib` next to the executables when moving them.

```sh
./fyodor doctor
./fyodor train --capabilities
./fyodor tui
```

Run `fyodor doctor` to check Taffy. The standalone llama.cpp server and chat tools remain optional. You can use the native trainer and terminal workspace without them.

## Rebuilding the release

Run [Linux and macOS packages](../../.github/workflows/release-unix.yml) from the Actions tab on the revision you want to package. Choose both platforms or limit the run to one OS. Each job builds on its target architecture and uploads an artifact for review. The workflow has read-only repository access and does not publish automatically.

The workflow tests the extracted command-line archive by training and loading a tiny model and exercising the agent. It checks the packaged trainer, advertised cache formats and speculative controls, and authenticated encoder status. Linux jobs launch the GTK desktop through `fyodor gui --smoke-test` on a virtual display. Mac jobs mount the finished image, verify signatures and architecture, and launch with a clean home and system-only PATH. They check that GTK loads from the app and block access to Homebrew and MacPorts on runners with `sandbox-exec`. The Intel runner uses [the GTK 4.22.4 bottles](https://github.com/Homebrew/homebrew-core/blob/82961e9eb9ac22ede6555ac7611e2e237588b904/Formula/g/gtk4.rb). All four jobs verify package versions and license notices.

When publishing, include the build revision and checksums for all downloadable packages. The [Windows setup program](../installer/README.md) has its own build process.

After publishing, run [Verify published desktop updates](../../.github/workflows/verify-updates.yml) with the previous and latest stable versions. The workflow runs the previous desktop in a fresh workspace with daily downloads enabled. It checks the resulting files against the public release metadata and launches the downloaded portable and Mac apps. The Windows Setup check uses the installed-app marker to select the installer. It leaves installation to the user.
