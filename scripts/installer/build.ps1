param(
    [Parameter(Mandatory=$true)][string]$Archive,
    [string]$OutputDirectory,
    [string]$SourceArchive,
    [switch]$TestBuild
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
Add-Type -AssemblyName System.IO.Compression.FileSystem
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$version = (Get-Content -LiteralPath "$root\frontend\package.json" -Raw | ConvertFrom-Json).version
if ($version -notmatch '^\d+\.\d+\.\d+$') { throw 'A numeric release version is required.' }
$manifest = [xml](Get-Content -LiteralPath "$PSScriptRoot\app.manifest" -Raw)
if ($manifest.assembly.assemblyIdentity.version -ne "$version.0") {
    throw "Update the Setup application manifest to match Fyodor $version."
}
$sourceHash = ''
$sourceFlags = @()
if ($SourceArchive) {
    $sourcePath = (Get-Item -LiteralPath $SourceArchive).FullName
    $sourceHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $sourcePath).Hash
    $sourceZip = [IO.Compression.ZipFile]::OpenRead($sourcePath)
    try {
        $script = $sourceZip.GetEntry('scripts/installer/compile.ps1')
        $package = $sourceZip.GetEntry('frontend/package.json')
        if (!$script -or !$script.Length -or !$package -or !$package.Length -or $package.Length -gt 1MB) {
            throw 'The source ZIP must contain scripts/installer/compile.ps1 and frontend/package.json at its root.'
        }
        $reader = [IO.StreamReader]::new($package.Open())
        try { $sourceVersion = ($reader.ReadToEnd() | ConvertFrom-Json).version } finally { $reader.Dispose() }
        if ($sourceVersion -cne $version) { throw "The source ZIP must contain Fyodor $version." }
        if (!$TestBuild -and !$sourceZip.GetEntry('CMakeLists.txt')) { throw 'Missing CMakeLists.txt in the source ZIP.' }
    } finally { $sourceZip.Dispose() }
    $sourceFlags += "/resource:$sourcePath,FyodorSource.zip"
} elseif (!$TestBuild) {
    throw 'Production Setup requires -SourceArchive with the matching Fyodor source ZIP.'
}
$archivePath = (Get-Item -LiteralPath $Archive).FullName
$hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $archivePath).Hash
$zip = [IO.Compression.ZipFile]::OpenRead($archivePath)
try {
    $prefix = "Fyodor-$version-windows-x64/"
    foreach ($entry in $zip.Entries) {
        if (!$entry.FullName.StartsWith($prefix, [StringComparison]::Ordinal)) {
            throw "Expected a single portable archive root named $prefix"
        }
    }
    foreach ($file in 'taffy.dll','LICENSE.txt') {
        $entry = $zip.GetEntry($prefix + 'backend/taffy/' + $file)
        if (!$entry -or !$entry.Length) { throw "Missing Taffy component $file" }
    }
    foreach ($notice in 'font-licenses.txt','theme-licenses.txt') {
        $entry = $zip.GetEntry($prefix + 'backend/' + $notice)
        if (!$entry -or !$entry.Length) { throw "Missing portable notice backend/$notice" }
        $stream = $entry.Open()
        try { $digest = (Get-FileHash -InputStream $stream -Algorithm SHA256).Hash } finally { $stream.Dispose() }
        if ($digest -ne (Get-FileHash -LiteralPath "$root\frontend\public\$notice" -Algorithm SHA256).Hash) {
            throw "Portable notice backend/$notice differs from this release."
        }
    }
    $size = [Math]::Ceiling((($zip.Entries | Measure-Object -Property Length -Sum).Sum + 1MB) / 1MB)
} finally { $zip.Dispose() }
if (!$OutputDirectory) { $OutputDirectory = "$root\build-installer" }
$output = [IO.Directory]::CreateDirectory($OutputDirectory).FullName
$name = "Fyodor-$version-windows-x64-installer.exe"
if ($TestBuild) { $name = "TEST-$name" }
$exe = Join-Path $output $name
$fw = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319'
$icons = "$root\frontend\src-tauri\icons"
$intermediate = Join-Path $output ('obj-' + [Guid]::NewGuid().ToString('N'))
$null = [IO.Directory]::CreateDirectory($intermediate)
try {
    $info = Join-Path $intermediate 'BuildInfo.cs'
    $remove = Join-Path $intermediate 'Uninstall.exe'
    $bin = Join-Path $intermediate 'Setup.exe'
    @"
namespace FyodorSetup {
    internal static class BuildInfo {
        internal const string PackageSha256 = "$hash";
        internal const string SourceSha256 = "$sourceHash";
        internal const string Version = "$version";
        internal const int SizeMiB = $size;
    }
}
"@ | Set-Content -LiteralPath $info -Encoding ascii
    $flags = @('/nologo','/target:winexe','/platform:x64','/optimize+','/debug-','/codepage:65001',
        "/win32icon:$icons\icon.ico", "/win32manifest:$PSScriptRoot\app.manifest",
        "/resource:$PSScriptRoot\Setup.xaml,Setup.xaml", "/resource:$icons\128x128@2x.png,Logo.png",
        '/r:System.Core.dll','/r:System.IO.Compression.dll','/r:System.Windows.Forms.dll',
        '/r:System.Xaml.dll','/r:System.Drawing.dll',
        "/r:$fw\WPF\PresentationCore.dll", "/r:$fw\WPF\PresentationFramework.dll",
        "/r:$fw\WPF\WindowsBase.dll")
    if ($TestBuild) { $flags += '/define:FYODOR_SETUP_TESTS' }
    $sources = @("$PSScriptRoot\Setup.cs","$PSScriptRoot\Package.cs","$PSScriptRoot\Shell.cs","$PSScriptRoot\SourceBuild.cs",$info)
    & "$fw\csc.exe" @flags '/define:UNINSTALL' "/out:$remove" @sources
    if ($LASTEXITCODE) { throw 'Uninstaller compilation failed.' }
    & "$fw\csc.exe" @flags @sourceFlags "/resource:$archivePath,Fyodor.zip" "/resource:$remove,Uninstall.exe" "/out:$bin" @sources
    if ($LASTEXITCODE) { throw 'Installer compilation failed.' }
    if (Test-Path -LiteralPath $exe) { [IO.File]::Replace($bin, $exe, (Join-Path $intermediate 'previous.exe')) }
    else { [IO.File]::Move($bin, $exe) }
    Get-FileHash -LiteralPath $exe -Algorithm SHA256
} finally {
    foreach ($part in @('BuildInfo.cs','Uninstall.exe','Setup.exe','previous.exe')) {
        $file = Join-Path $intermediate $part
        if (Test-Path -LiteralPath $file) { Remove-Item -LiteralPath $file }
    }
    [IO.Directory]::Delete($intermediate, $false)
}
