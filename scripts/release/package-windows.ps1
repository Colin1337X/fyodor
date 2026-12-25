# Assemble the portable Windows x64 archive from a release build.
# See scripts/installer/README.md for the CMake and Taffy build commands.
param(
    [Parameter(Mandatory=$true)][string]$BuildDirectory,
    [Parameter(Mandatory=$true)][string]$TaffyDirectory,
    [Parameter(Mandatory=$true)][string]$NvrtcDirectory,
    [string]$GtkPackageDirectory,
    [Parameter(Mandatory=$true)][string]$OutputDirectory,
    [string]$SevenZip = "$env:ProgramFiles\7-Zip\7z.exe"
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
$root = (Resolve-Path -LiteralPath "$PSScriptRoot\..\..").Path
. "$PSScriptRoot\windows-gtk.ps1"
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
if not exist "%~dp0libgtk-4-1.dll" (
    echo Extract the entire Fyodor archive before starting the desktop.
    pause
    exit /b 1
)
start "" "%~dp0fyodor-desktop.exe" %*
'@
    'README.txt' = @"
Fyodor $version for Windows x64

Extract the entire archive. Keep the DLLs, gtk and backend folders beside
fyodor-desktop.exe. Double-click it or launch Start-Fyodor.cmd.
The desktop includes GTK and runs without a separate MSYS2 installation.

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
GTK, Adwaita and runtime library licenses and source links are in gtk/NOTICE.txt.
'@
}
if (($files.Count + $text.Count) -ne 26) { throw 'Unexpected Windows package inventory.' }
$binary = [ordered]@{}
Get-GtkRuntime $root $cache $GtkPackageDirectory $files $text $binary
$paths = @($files.Keys) + @($text.Keys) + @($binary.Keys)
$temp = Join-Path $dest ([Guid]::NewGuid().ToString('N') + '.zip')
$stage = "$temp.stage"
try {
    # Keep the same explicit inventory and local DOS timestamps for either
    # compressor. Explorer and .NET Framework both support ordinary Deflate.
    $null = [IO.Directory]::CreateDirectory($stage)
    $names = foreach ($path in $paths) {
        $entry = "$name/$path"
        $file = Join-Path $stage $entry
        $null = [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($file))
        if ($files.Contains($path)) {
            $source = $files[$path]
            if ($path -match '\.(exe|dll)$') { Assert-X64Binary $source }
            [IO.File]::Copy($source, $file)
            [IO.File]::SetAttributes($file, [IO.FileAttributes]::Normal)
        } elseif ($binary.Contains($path)) {
            [IO.File]::WriteAllBytes($file, $binary[$path])
        } else {
            $data = ($text[$path] -replace '\r?\n', [Environment]::NewLine) + [Environment]::NewLine
            [IO.File]::WriteAllBytes($file, [Text.Encoding]::UTF8.GetBytes($data))
        }
        if (!(Get-Item -LiteralPath $file).Length) { throw "Empty package input $path" }
        [IO.File]::SetLastWriteTime($file, [datetime]::new(1980,1,1))
        $entry
    }
    if ($SevenZip -and [IO.File]::Exists($SevenZip)) {
        $tool = (Get-Item -LiteralPath $SevenZip).FullName
        Push-Location -LiteralPath $stage
        try {
            & $tool a -tzip -mm=Deflate -mx=9 -mfb=258 -mpass=7 -mtc=off -mta=off -bd -bso0 $temp @names
            if ($LASTEXITCODE) { throw '7-Zip failed to compress the portable archive.' }
        } finally { Pop-Location }
    } else {
        Write-Warning 'Using .NET Deflate. Install 7-Zip or pass -SevenZip for a smaller release ZIP.'
        $zip = [IO.Compression.ZipFile]::Open($temp, [IO.Compression.ZipArchiveMode]::Create)
        try {
            foreach ($entry in $names) {
                $null = [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, (Join-Path $stage $entry), $entry)
            }
        } finally { $zip.Dispose() }
    }
    $zip = [IO.Compression.ZipFile]::OpenRead($temp)
    try {
        if ($zip.Entries.Count -ne $names.Count) { throw 'Unexpected portable archive entry count.' }
        foreach ($entry in $names) {
            $stream = $zip.GetEntry($entry).Open()
            try { $digest = (Get-FileHash -InputStream $stream).Hash } finally { $stream.Dispose() }
            if ($digest -ne (Get-FileHash -LiteralPath (Join-Path $stage $entry)).Hash) {
                throw "Compressed entry differs from package input $entry"
            }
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
    if ([IO.Directory]::Exists($stage)) {
        foreach ($path in $paths) { [IO.File]::Delete((Join-Path $stage "$name/$path")) }
        Get-ChildItem -LiteralPath $stage -Directory -Recurse | Sort-Object FullName -Descending |
            ForEach-Object { [IO.Directory]::Delete($_.FullName, $false) }
        [IO.Directory]::Delete($stage, $false)
    }
}
