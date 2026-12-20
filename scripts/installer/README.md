# Fyodor Setup for Windows x64

The custom installer is a per-user WPF application. It verifies the embedded portable archive, extracts it into a staging directory on the destination drive and registers the application in Windows Installed Apps. It creates a Start menu entry and offers a desktop shortcut. It never downloads models or runs the installed application without a click.

## Install and remove

Run the installer from [GitHub Releases](https://github.com/Colin1337X/fyodor/releases). Choose an empty directory or accept the default under your local application data folder. Keep existing portable installations separate. The desktop uses Microsoft Edge WebView2. Setup itself requires .NET Framework 4.8.

Close Fyodor before reinstalling. Setup recognizes its own installation manifest, restores missing program files and refuses to overwrite modified files. To uninstall, use Windows Installed Apps or open `Uninstall.exe` in the installation folder. Setup checks file hashes before removal and leaves personal data, extra files and edited files in place.

## Build

Use 64-bit Windows PowerShell and the .NET Framework 4.8 compiler included with Windows. Build from the repository root using the reviewed, single-root portable ZIP for the same Fyodor version. Compare the ZIP with the published SHA-256 digest before using a downloaded archive.

```powershell
$archive = '.\Fyodor-0.3.0-windows-x64-portable.zip'
.\scripts\installer\build.ps1 -Archive $archive -OutputDirectory .\build-installer
```

The executable includes the ZIP, its SHA-256 digest, the installer interface and a separate uninstaller. The build reads the version from `frontend/package.json`. For a new release, check the portable payload against the file list in [Package.cs](Package.cs). Update the package tests when changing that list. Tauri's Windows configuration disables automatic stock bundles.

## Test

```powershell
.\scripts\installer\tests\run-tests.ps1
.\scripts\installer\tests\test-ui.ps1 -Archive $archive
```

The core tests use inert archive fixtures. The interface test compiles a separate test build, redirects shortcuts and registration into its own temporary folder and checks install, repair and uninstall against the real ZIP. The production executable has no automatic installation mode. Publish only the production build and its SHA-256 digest.
