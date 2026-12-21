# Updating Fyodor

## Desktop

In **Settings → Updates**, choose **Check for updates**. The app checks the latest stable release in the public [Fyodor repository](https://github.com/Colin1337X/fyodor/releases/latest) only when you ask. The check uses the system copy of curl. Install `curl` on Linux if it is missing.

**Download update** fetches the package for your OS, architecture and installation type. Fyodor checks its length and SHA-256 against the GitHub release, then shows the file in Downloads. A verified copy already there can be reused. If another file has the same name, move it first. The app never runs the download automatically.

Finish any training or generation and close Fyodor before updating. Keep a backup of your data.

| Installation | How to apply the update |
| --- | --- |
| Windows Setup | Run the downloaded EXE and choose **Update or repair**. The existing installation folder and shortcut preference are reused. Select the prebuilt option to skip compilation. |
| Windows portable ZIP or Linux desktop tarball | Extract into a new folder, keep the complete backend directory with the desktop and launch the new version. Retain the old folder until you have checked your workspace. |
| Ubuntu DEB | Open the package with your system installer or use `sudo apt install ./<downloaded-package>.deb` with its actual filename. |
| macOS DMG | Open the disk image and replace Fyodor in Applications. |
| Linux or macOS source installer | On macOS extract the ZIP. Run the new installer with the same prefix and options as before. It builds in a staging folder and retains the previous directory. |

The menu selects a Windows installer for a managed installation, a portable ZIP for an unmanaged Windows copy and a source installer when the source-install marker is present. Linux installations under `/usr/bin` receive a DEB. If you use a custom layout, choose your package from [all release files](https://github.com/Colin1337X/fyodor/releases/latest).

## Upgrading to Taffy with CUDA

If your version predates **Settings → Updates**, download the new package
from [GitHub Releases](https://github.com/Colin1337X/fyodor/releases/latest).
You can upgrade directly. An older CPU package cannot add CUDA on restart.

For Taffy CUDA on Windows choose source compilation during setup. On Linux
use the source installer. Both check the NVIDIA GPU and installed CUDA toolkit
on the machine doing the build. Prebuilt packages include CPU Taffy. Run
`fyodor doctor` after installation to check the split. Clear old
`FYODOR_TAFFY_LIBRARY` or `FYODOR_LLAMA_LIBRARY` overrides if they still point
to an older copy. Your existing `llama-fyodor` engine selection remains valid.
See [the build requirements](../integration/llama/README.md).

## Android and command-line tools

On Android open **Menu** or the connection screen and follow the updates link to the release. Install the signed APK over the current release. Keep the existing installation and app data. The Android app connects to the host, which runs the models.

For CLI and TUI releases, replace the complete tools directory including `taffy` and `companions`. With a tools-only source install, rerun the new source installer with `--tools-only` and the original prefix. A source update rechecks the local GPU and toolkit. Keep the entire `taffy` directory together, including the optional CUDA module and Windows runtime DLLs. Only set `FYODOR_TAFFY_LIBRARY` when deliberately overriding the bundled build.

[Windows guide](../scripts/installer/README.md) · [Linux and macOS](../scripts/release/README.md) · [Source installers](../scripts/source-install/README.md)
