# Updating Fyodor

## Desktop

Open **Settings → Updates** and select **Check for updates**. Daily checks are off by default. Turn on **Check daily while Fyodor is open** to enable them for the current workspace. Fyodor checks shortly after startup if a day has passed since the last attempt. It also checks while the app stays open. Closing Fyodor stops the schedule.

To fetch new packages automatically, also select **Download and verify on daily checks**. When a scheduled check finds an update, Fyodor saves the verified package to Downloads and displays **Update ready**. Packages can be large. Turning off either option cancels an automatic download in progress. Manual checks always leave the download decision to you. Installation requires your approval.

When a newer stable package is available, select **Update available** in the navigation bar to review it. The check requests [public release metadata](https://docs.github.com/en/rest/releases/releases#get-the-latest-release) from GitHub. It sends no workspace contents, prompts, model paths or API keys. It requires system curl in Windows System32 or `/usr/bin/curl` on Linux and macOS.

1. Review the filename and size. **Review release on GitHub** opens the release notes.
2. Select **Download and verify** to save the package to Downloads. Fyodor checks that the release still matches, verifies the exact byte count and SHA-256 digest from GitHub, then makes the file available under its final name. A matching file is reused. A different file with that name is left untouched.
3. Choose **Show in Downloads** to find the package. On a Debian installation you can also choose **Open in package manager**. On a Mac with a disk image you can choose **Open disk image**. Both actions recheck the saved file before opening it.
4. Back up your work, finish training or generation and close Fyodor before applying the update. Installation always needs a separate action.

The digest checks the file against the GitHub release. It does not establish a separate publisher signature. If a package changes during download, verification fails, or a checksum is unavailable, check again and review the release before proceeding. For other installation types, choose a package from [GitHub Releases](https://github.com/Colin1337X/fyodor/releases/latest) or [rebuild from source](../gui/README.md).

### Choosing the right package

The desktop uses its own operating system, architecture and installation location. Windows Setup leaves a `.fyodor-install.manifest` alongside the desktop. Without that marker the Windows x64 build selects the portable ZIP. Linux and macOS source installers leave `.fyodor-source-install` in the install prefix. These installations receive the corresponding source installer. A Linux desktop under `/usr/lib/fyodor` or `/usr/bin` selects the DEB. Other Linux installs select the tarball. Other Mac installs select the DMG.

| Installation | How to apply the update |
| --- | --- |
| Windows Setup | Run the downloaded EXE and choose **Update or repair**. The existing installation folder and shortcut preference are reused. Select the prebuilt option to skip compilation. |
| Windows portable ZIP or Linux desktop tarball | Extract into a new folder, keep the complete backend directory with the desktop and launch the new version. Retain the old folder until you have checked your workspace. |
| Ubuntu DEB | Open the package with your system installer or use `sudo apt install ./<downloaded-package>.deb` with its actual filename. |
| macOS DMG | Open the disk image and replace Fyodor in Applications. |
| Linux or macOS source installer | On macOS extract the ZIP. Run the new installer with the same prefix and options as before. It builds in a staging folder and retains the previous directory. |

## Upgrading to Taffy with CUDA

An older CPU package requires a new build to add CUDA.

For Taffy CUDA on Windows choose source compilation during setup. On Linux
use the source installer. Both check the NVIDIA GPU and installed CUDA toolkit
on the machine doing the build. Prebuilt packages include CPU Taffy. Run
`fyodor doctor` after installation to check the split. Clear old
`FYODOR_TAFFY_LIBRARY` or `FYODOR_LLAMA_LIBRARY` overrides if they still point
to an older copy. Your existing `llama-fyodor` engine selection remains valid.
See [the build requirements](../integration/llama/README.md).

## Android and command-line tools

On Android open **Menu** or the connection screen and follow the updates link to the release. Install the signed APK over the current release. Keep the existing installation and app data. The Android app connects to the host, which runs the models.

For CLI and TUI releases, replace the complete tools directory including `taffy` and `companions`. Keep the Mac archive’s `libfyodor-sqlite.dylib` alongside the executables. With a tools-only source install, rerun the new source installer with `--tools-only` and the original prefix. A source update rechecks the local GPU and toolkit. Keep the entire `taffy` directory together, including the optional CUDA module and Windows runtime DLLs. Only set `FYODOR_TAFFY_LIBRARY` when deliberately overriding the bundled build.

[Windows guide](../scripts/installer/README.md) · [Linux and macOS](../scripts/release/README.md) · [Source installers](../scripts/source-install/README.md)
