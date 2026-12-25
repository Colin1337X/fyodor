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
function Get-FyodorVersion([string]$CMakeLists) {
    if ($CMakeLists -notmatch '(?m)^project\(fyodor\s+VERSION\s+(\d+\.\d+\.\d+)\s') {
        throw 'CMakeLists.txt must declare a numeric Fyodor release version.'
    }
    return $Matches[1]
}
$version = Get-FyodorVersion (Get-Content -LiteralPath "$root\CMakeLists.txt" -Raw)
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
        $package = $sourceZip.GetEntry('CMakeLists.txt')
        if (!$script -or !$script.Length -or !$package -or !$package.Length -or $package.Length -gt 1MB) {
            throw 'The source ZIP must contain scripts/installer/compile.ps1 and CMakeLists.txt at its root.'
        }
        $reader = [IO.StreamReader]::new($package.Open())
        try { $sourceVersion = Get-FyodorVersion $reader.ReadToEnd() } finally { $reader.Dispose() }
        if ($sourceVersion -cne $version) { throw "The source ZIP must contain Fyodor $version." }
        if (!$TestBuild) {
            foreach ($name in 'backend/CMakeLists.txt', 'backend/core/fyodor_launcher.c',
                'gui/main.c', 'gui/gui.h', 'gui/library.c', 'gui/playground.c', 'gui/style.css', 'gui/assets.cmake',
                'gui/inference.c', 'gui/models.c', 'gui/chat.c', 'gui/chat_store.c', 'gui/training.c',
                'gui/syntax.h', 'gui/writing.h', 'gui/chat_store.h', 'gui/remote.h', 'gui/resources.h', 'gui/tavern_store.h',
                'gui/tavern.c', 'gui/tavern_store.c', 'gui/agents.c', 'gui/remote.c', 'gui/api.c',
                'gui/workflows.c', 'gui/evaluations.c', 'gui/dashboard.c', 'gui/resources.c',
                'gui/context.c', 'gui/datasets.c', 'gui/benchmarks.c', 'gui/report_json.h', 'gui/atlas.c', 'gui/updates.c',
                'scripts/function_atlas/snapshot.json.gz', 'gui/fyodor.rc.in', 'gui/icons/icon.ico', 'gui/icons/128x128.png',
                'integration/llama/build_taffy.mjs', 'integration/llama/taffy_cuda.mjs',
                'integration/llama/manifest.json', 'integration/llama/fyodor.patch',
                'scripts/release/smoke-backend.mjs', 'scripts/release/taffy-runtime.mjs') {
                $component = $sourceZip.GetEntry($name)
                if (!$component -or !$component.Length) { throw "Missing $name in the source ZIP." }
            }
        }
    } finally { $sourceZip.Dispose() }
    $sourceFlags += "/resource:$sourcePath,FyodorSource.zip"
} elseif (!$TestBuild) {
    throw 'Production Setup requires -SourceArchive with the matching Fyodor source ZIP.'
}
$archivePath = (Get-Item -LiteralPath $Archive).FullName
$zip = [IO.Compression.ZipFile]::OpenRead($archivePath)
try {
    $prefix = "Fyodor-$version-windows-x64/"
    foreach ($entry in $zip.Entries) {
        if (!$entry.FullName.StartsWith($prefix, [StringComparison]::Ordinal)) {
            throw "Expected a single portable archive root named $prefix"
        }
    }
    foreach ($row in Get-Content -LiteralPath "$PSScriptRoot\gtk-runtime.txt") {
        $file = $row.Split(' ')[0]
        $entry = $zip.GetEntry($prefix + $file)
        if (!$entry -or !$entry.Length) { throw "Missing GTK runtime component $file" }
    }
    foreach ($file in 'taffy.dll','LICENSE.txt') {
        $entry = $zip.GetEntry($prefix + 'backend/taffy/' + $file)
        if (!$entry -or !$entry.Length) { throw "Missing Taffy component $file" }
    }
    $taffyPrefix = $prefix + 'backend/taffy/'
    $cudaFiles = @(
        foreach ($entry in $zip.Entries) {
            if (!$entry.Name -or !$entry.FullName.StartsWith($taffyPrefix, [StringComparison]::OrdinalIgnoreCase)) { continue }
            if (!$entry.FullName.StartsWith($taffyPrefix, [StringComparison]::Ordinal) -or !$entry.Length) {
                throw "Invalid Taffy file $($entry.FullName)."
            }
            $relative = $entry.FullName.Substring($taffyPrefix.Length)
            if ($relative -cnotin 'taffy.dll','LICENSE.txt') { $relative }
        }
    )
    $cudaVersion = ''
    if ($cudaFiles.Count) {
        foreach ($major in '12','13') {
            $required = @('taffy-cuda.dll',"cudart64_$major.dll","cublas64_$major.dll","cublasLt64_$major.dll")
            if ($cudaFiles.Count -eq 4 -and !(Compare-Object $required $cudaFiles -CaseSensitive)) { $cudaVersion = $major }
        }
        if (!$cudaVersion) { throw 'Taffy requires a complete set of matching CUDA 12 or CUDA 13 libraries.' }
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
$icons = "$root\gui\icons"
$intermediate = Join-Path $output ('obj-' + [Guid]::NewGuid().ToString('N'))
$null = [IO.Directory]::CreateDirectory($intermediate)
try {
    $info = Join-Path $intermediate 'BuildInfo.cs'
    $remove = Join-Path $intermediate 'Uninstall.exe'
    $bin = Join-Path $intermediate 'Setup.exe'
    $resource = 'Fyodor.zip'
    $expandedBytes = 0
    $expandedHash = ''
    # Collapse the per-entry deflate streams into a solid Windows LZMS
    # payload. Keep a normal ZIP internally for the same path/type checks
    # in Package.Stage. Large custom CUDA bundles can still stream directly.
    if ($size -lt 256) {
        if (!('FyodorSetup.Lzms' -as [type])) { Add-Type -Path "$PSScriptRoot\Lzms.cs" }
        $plain = Join-Path $intermediate 'stored.zip'
        $packed = Join-Path $intermediate 'packed.lzms'
        $original = [IO.Compression.ZipFile]::OpenRead($archivePath)
        try {
            $stored = [IO.Compression.ZipFile]::Open($plain, [IO.Compression.ZipArchiveMode]::Create)
            try {
                foreach ($entry in $original.Entries) {
                    $item = $stored.CreateEntry($entry.FullName, [IO.Compression.CompressionLevel]::NoCompression)
                    $item.ExternalAttributes = $entry.ExternalAttributes
                    $item.LastWriteTime = $entry.LastWriteTime
                    $inputStream = $entry.Open()
                    try {
                        $out = $item.Open()
                        try { $inputStream.CopyTo($out) } finally { $out.Dispose() }
                    } finally { $inputStream.Dispose() }
                }
            } finally { $stored.Dispose() }
            $check = [IO.Compression.ZipFile]::OpenRead($plain)
            try {
                foreach ($entry in $original.Entries) {
                    if ($check.GetEntry($entry.FullName).Length -ne $entry.Length) {
                        throw "Unexpected package entry size for $($entry.FullName)."
                    }
                }
            } finally { $check.Dispose() }
        } finally { $original.Dispose() }
        [FyodorSetup.Lzms]::Pack($plain, $packed)
        if ((Get-Item -LiteralPath $packed).Length -lt (Get-Item -LiteralPath $archivePath).Length) {
            $expandedBytes = (Get-Item -LiteralPath $plain).Length
            $expandedHash = (Get-FileHash -LiteralPath $plain).Hash
            $archivePath = $packed
            $resource = 'Fyodor.zip.lzms'
        }
    }
    $hash = (Get-FileHash -LiteralPath $archivePath).Hash
    @"
namespace FyodorSetup {
    internal static class BuildInfo {
        internal const string PackageSha256 = "$hash";
        internal static readonly int ExpandedBytes = $expandedBytes;
        internal const string ExpandedSha256 = "$expandedHash";
        internal const string SourceSha256 = "$sourceHash";
        internal const string Version = "$version";
        internal const int SizeMiB = $size;
        internal static readonly string TaffyCuda = "$cudaVersion";
    }
}
"@ | Set-Content -LiteralPath $info -Encoding ascii
    $flags = @('/nologo','/target:winexe','/platform:x64','/optimize+','/debug-','/codepage:65001','/define:FYODOR_INSTALLER',
        "/win32icon:$icons\icon.ico", "/win32manifest:$PSScriptRoot\app.manifest",
        "/resource:$PSScriptRoot\Setup.xaml,Setup.xaml", "/resource:$icons\128x128.png,Logo.png",
        "/resource:$PSScriptRoot\gtk-runtime.txt,GtkRuntime.txt",
        '/r:System.Core.dll','/r:System.IO.Compression.dll','/r:System.Windows.Forms.dll',
        '/r:System.Xaml.dll','/r:System.Drawing.dll',
        "/r:$fw\WPF\PresentationCore.dll", "/r:$fw\WPF\PresentationFramework.dll",
        "/r:$fw\WPF\WindowsBase.dll")
    if ($TestBuild) { $flags += '/define:FYODOR_SETUP_TESTS' }
    $sources = @("$PSScriptRoot\Setup.cs","$PSScriptRoot\Package.cs","$PSScriptRoot\Lzms.cs","$PSScriptRoot\Shell.cs","$PSScriptRoot\SourceBuild.cs",$info)
    & "$fw\csc.exe" @flags '/define:UNINSTALL' "/out:$remove" @sources
    if ($LASTEXITCODE) { throw 'Uninstaller compilation failed.' }
    & "$fw\csc.exe" @flags @sourceFlags "/resource:$archivePath,$resource" "/resource:$remove,Uninstall.exe" "/out:$bin" @sources
    if ($LASTEXITCODE) { throw 'Installer compilation failed.' }
    if (Test-Path -LiteralPath $exe) { [IO.File]::Replace($bin, $exe, (Join-Path $intermediate 'previous.exe')) }
    else { [IO.File]::Move($bin, $exe) }
    Get-FileHash -LiteralPath $exe -Algorithm SHA256
} finally {
    foreach ($part in @('BuildInfo.cs','Uninstall.exe','Setup.exe','previous.exe','stored.zip','packed.lzms')) {
        $file = Join-Path $intermediate $part
        if (Test-Path -LiteralPath $file) { Remove-Item -LiteralPath $file }
    }
    [IO.Directory]::Delete($intermediate, $false)
}
