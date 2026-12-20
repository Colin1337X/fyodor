# Fyodor 0.4.1 Setup for Windows x64

The custom installer is a per-user WPF application. It verifies the embedded portable archive, extracts it into a staging directory on the destination drive and registers the application in Windows Installed Apps. It creates a Start menu entry and offers a desktop shortcut. It never downloads models or runs the installed application without a click.

## Install, update or remove

Run `Fyodor-0.4.1-windows-x64-installer.exe` from [GitHub Releases](https://github.com/Colin1337X/fyodor/releases). Setup requires .NET Framework 4.8. The desktop uses Microsoft Edge WebView2.

- **Fresh install** — Accept `%LOCALAPPDATA%\Programs\Fyodor` or browse to a new or empty local folder. Choose whether to create a desktop shortcut. Setup always adds a Start menu entry.
- **Upgrade from 0.3.0 or 0.4.0** — Close Fyodor and its tools. Run the new installer and choose **Update or repair**. Setup reuses the registered folder and desktop shortcut preference. If registration is missing, select the folder containing the original `.fyodor-install.manifest`. Setup adds the font notice on 0.3.0 and updates the managed notice on 0.4.0. If a local or edited file blocks the update, move it somewhere safe before trying again.
- **Repair** — Run Setup again to restore missing application files. Setup checks ownership and refuses to overwrite edited files. If updating files or registering Windows shortcuts fails, Setup attempts to restore the previous installation.
- **Portable copies** — Extract the portable ZIP into a separate folder. Setup does not adopt an unmarked portable folder. The remote gateway is distributed separately.
- **Remove** — Use Windows Installed Apps or open `Uninstall.exe` in the installation folder. Setup leaves workspaces, models, extra files and edited files in place.

## Build

Use 64-bit Windows PowerShell and the .NET Framework 4.8 compiler included with Windows. Build from the repository root using the reviewed, single-root portable ZIP for the same Fyodor version. Compare the ZIP with the published SHA-256 digest before using a downloaded archive.

```powershell
$archive = '.\Fyodor-0.4.1-windows-x64-portable.zip'
.\scripts\installer\build.ps1 -Archive $archive -OutputDirectory .\build-installer
```

The executable includes the ZIP, its SHA-256 digest, the installer interface and a separate uninstaller. The build and tests read the version from `frontend/package.json` and check it against [app.manifest](app.manifest). For a new release, update the manifest and include the previous version in the upgrade tests. Tauri's Windows configuration disables automatic stock bundles.

The ZIP must have one root named `Fyodor-0.4.1-windows-x64/` and exactly the 24 files listed below. Use forward slashes in ZIP paths. Copy both notice files byte for byte from `frontend/public`. Setup checks the [payload allowlist](Package.cs) during extraction and adds its own uninstaller and manifest.

| Folder inside the ZIP root | Files |
| --- | --- |
| Root | `fyodor-desktop.exe`, `LICENSE.txt`, `README.txt`, `THIRD-PARTY-NOTICES.txt`, `Start-Fyodor.cmd`, `Start-Fyodor-CLI.cmd`, `Start-Fyodor-TUI.cmd`, `Start-Fyodor-Companion.cmd` |
| `backend/` | `fyodor.exe`, `fyodor-backend.exe`, `fyodor-bench.exe`, `fyodor-plan.exe`, `fyodor-train.exe`, `fyodor-tui.exe`, `nvrtc-builtins64_131.dll`, `nvrtc64_130_0.dll`, `CUDA-LICENSE.txt`, `theme-licenses.txt`, `font-licenses.txt` |
| `backend/companions/` | `Fyodor-Companion.ps1`, `fyodor_agent.mjs`, `fyodor_desktop_tools.mjs`, `fyodor_desktop_win32.cs`, `neutrino_fyodor.mjs` |

## Test

```powershell
.\scripts\installer\tests\run-tests.ps1
.\scripts\installer\tests\test-ui.ps1 -Archive $archive
```

The core tests use inert archives to check upgrades from both the 0.3.0 and 0.4.0 inventories. They verify rollback after interrupted updates and registration failures, preservation of local files, repair and removal. The interface test compiles a separate test build, redirects shortcuts and registration into its own temporary folder and checks install, repair and uninstall against the real ZIP. The production executable has no automatic installation mode. Publish only the production build and its SHA-256 digest.
