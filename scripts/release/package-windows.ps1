# Assemble the 26-file portable Windows x64 archive from a release build.
# See scripts/installer/README.md for the CMake and Taffy build commands.
param(
    [Parameter(Mandatory=$true)][string]$BuildDirectory,
    [Parameter(Mandatory=$true)][string]$TaffyDirectory,
    [Parameter(Mandatory=$true)][string]$NvrtcDirectory,
    [Parameter(Mandatory=$true)][string]$OutputDirectory
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
$root = (Resolve-Path -LiteralPath "$PSScriptRoot\..\..").Path
$native = (Resolve-Path -LiteralPath $BuildDirectory).Path
$taffy = (Resolve-Path -LiteralPath $TaffyDirectory).Path
$nvrtc = (Resolve-Path -LiteralPath $NvrtcDirectory).Path
$dest = [IO.Directory]::CreateDirectory($OutputDirectory).FullName
$project = Get-Content -LiteralPath "$root\CMakeLists.txt" -Raw
if ($project -notmatch '(?m)^project\(fyodor\s+VERSION\s+(\d+\.\d+\.\d+)\s') {
    throw 'Missing release version.'
}
$version = $Matches[1]
$name = "Fyodor-$version-windows-x64"
$archive = Join-Path $dest "$name-portable.zip"
if ([Diagnostics.FileVersionInfo]::GetVersionInfo("$native\fyodor-gui.exe").ProductVersion -cne $version) {
    throw 'The desktop executable does not match the release version.'
}
$cache = Get-Content -LiteralPath "$native\CMakeCache.txt" -Raw
foreach ($setting in 'CMAKE_BUILD_TYPE:STRING=Release','NYA_ENABLE_CUDA:BOOL=ON','NYA_CUDA_NVRTC_LIBRARY:FILEPATH=') {
    if ($cache -notmatch ('(?m)^' + [regex]::Escape($setting) + '\r?$')) {
        throw "Expected $setting in the release build."
    }
}

function Assert-X64Binary([string]$File) {
    $reader = [IO.BinaryReader]::new([IO.File]::OpenRead($File))
    try {
        if ($reader.ReadUInt16() -ne 0x5A4D) { throw "Missing MZ header in $File" }
        $reader.BaseStream.Position = 60
        $reader.BaseStream.Position = $reader.ReadUInt32()
        if ($reader.ReadUInt32() -ne 0x4550 -or $reader.ReadUInt16() -ne 0x8664) {
            throw "Expected an AMD64 PE file at $File"
        }
    } finally { $reader.Dispose() }
}

# Use a fixed entry order and timestamps. Never walk a build directory.
$files = [ordered]@{
    'fyodor-desktop.exe' = "$native\fyodor-gui.exe"
    'LICENSE.txt' = "$root\LICENSE"
    'backend/CUDA-LICENSE.txt' = "$nvrtc\LICENSE"
    'backend/nvrtc-builtins64_131.dll' = "$nvrtc\bin\x64\nvrtc-builtins64_131.dll"
    'backend/nvrtc64_130_0.dll' = "$nvrtc\bin\x64\nvrtc64_130_0.dll"
    'backend/theme-licenses.txt' = "$root\frontend\public\theme-licenses.txt"
    'backend/font-licenses.txt' = "$root\frontend\public\font-licenses.txt"
    'backend/taffy/LICENSE.txt' = "$taffy\LICENSE.txt"
    'backend/taffy/taffy.dll' = "$taffy\taffy.dll"
}
foreach ($tool in 'fyodor','fyodor-tui','fyodor-train','fyodor-plan','fyodor-bench','fyodor-backend') {
    $files["backend/$tool.exe"] = "$native\$tool.exe"
}
foreach ($script in 'Fyodor-Companion.ps1','fyodor_agent.mjs','fyodor_desktop_tools.mjs','fyodor_desktop_win32.cs','neutrino_fyodor.mjs') {
    $files["backend/companions/$script"] = "$root\scripts\$script"
}
foreach ($launcher in 'Start-Fyodor-CLI.cmd','Start-Fyodor-TUI.cmd','Start-Fyodor-Companion.cmd') {
    $files[$launcher] = "$root\scripts\$launcher"
}

$text = [ordered]@{
    'Start-Fyodor.cmd' = @'
@echo off
setlocal
where.exe /q libgtk-4-1.dll
if errorlevel 1 (
    echo Install GTK 4 for MSYS2 UCRT64 and add its bin folder to PATH. See README.txt.
    pause
    exit /b 1
)
start "" "%~dp0fyodor-desktop.exe" %*
'@
    'README.txt' = @"
Fyodor $version for Windows x64

Extract the entire archive and keep the backend folder beside the desktop.
The GUI requires GTK 4.6 or newer. In an MSYS2 UCRT64 shell run
  pacman -S --needed mingw-w64-ucrt-x86_64-gtk4
Add C:\msys64\ucrt64\bin (or your UCRT64 bin folder) to Windows PATH and
reopen the terminal. Launch Start-Fyodor.cmd for the desktop.

Run backend\fyodor.exe in a terminal to choose CLI, TUI or GUI. To invoke
fyodor from any folder, add this archive's backend directory to PATH.
Use fyodor doctor and fyodor train --capabilities to inspect the runtime.

Bring your own model weights. The native engine supports CPU and compatible
NVIDIA hardware with a recent driver. The portable Taffy engine uses the CPU.
Features that require cuBLAS need a separate matching CUDA installation.
The optional agent and Neutrino integrations require Node.js 22.12 or newer.
Documentation and updates: https://github.com/Colin1337X/fyodor
"@
    'THIRD-PARTY-NOTICES.txt' = @'
Fyodor is distributed under the MIT license in LICENSE.txt.
Taffy includes llama.cpp and GGML. See backend/taffy/LICENSE.txt.
SQLite is dedicated to the public domain. https://www.sqlite.org/copyright.html
NVIDIA NVRTC and its builtins are covered by backend/CUDA-LICENSE.txt.
Theme and font notices are in backend/theme-licenses.txt and backend/font-licenses.txt.
The GTK runtime is installed separately. https://www.gtk.org/
'@
}
if (($files.Count + $text.Count) -ne 26) { throw 'Unexpected Windows package inventory.' }
$temp = Join-Path $dest ([Guid]::NewGuid().ToString('N') + '.tmp')
try {
    $zip = [IO.Compression.ZipFile]::Open($temp, [IO.Compression.ZipArchiveMode]::Create)
    try {
        foreach ($path in (@($files.Keys) + @($text.Keys))) {
            $item = $zip.CreateEntry("$name/$path", [IO.Compression.CompressionLevel]::Optimal)
            $item.LastWriteTime = [DateTimeOffset]::new(1980,1,1,0,0,0,[TimeSpan]::Zero)
            $stream = $item.Open()
            try {
                if ($files.Contains($path)) {
                    $source = $files[$path]
                    if ($path -match '\.(exe|dll)$') { Assert-X64Binary $source }
                    $inputFile = [IO.File]::OpenRead($source)
                    try {
                        if (!$inputFile.Length) { throw "Empty package input $source" }
                        $inputFile.CopyTo($stream)
                    } finally { $inputFile.Dispose() }
                } else {
                    $data = [Text.Encoding]::UTF8.GetBytes(($text[$path] -replace '\r?\n', [Environment]::NewLine) + [Environment]::NewLine)
                    $stream.Write($data, 0, $data.Length)
                }
            } finally { $stream.Dispose() }
        }
    } finally { $zip.Dispose() }
    if ([IO.File]::Exists($archive)) {
        # Windows PowerShell 5.1 converts $null to an invalid empty backup path.
        [IO.File]::Replace($temp, $archive, "$temp.bak")
        [IO.File]::Delete("$temp.bak")
    }
    else { [IO.File]::Move($temp, $archive) }
    Get-FileHash -LiteralPath $archive -Algorithm SHA256
} finally {
    if ([IO.File]::Exists($temp)) { [IO.File]::Delete($temp) }
}
