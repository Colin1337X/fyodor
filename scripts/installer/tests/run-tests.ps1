# Use an isolated console test program. Never invoke the shell, installer UI or a real uninstaller.
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
$compiler = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
$core = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\Package.cs')).Path
$tests = Join-Path $PSScriptRoot 'PackageTests.cs'
$tempRoot = [IO.Path]::GetFullPath([IO.Path]::GetTempPath())
$runName = 'Fyodor-package-tests-' + [Guid]::NewGuid().ToString('N')
$sandbox = Join-Path $tempRoot $runName
$utf8 = New-Object Text.UTF8Encoding($false)
$release = '0.4.0'
$files = @(
    'backend/companions/Fyodor-Companion.ps1',
    'backend/companions/fyodor_agent.mjs',
    'backend/companions/fyodor_desktop_tools.mjs',
    'backend/companions/fyodor_desktop_win32.cs',
    'backend/companions/neutrino_fyodor.mjs',
    'backend/CUDA-LICENSE.txt',
    'backend/fyodor-backend.exe',
    'backend/fyodor-bench.exe',
    'backend/fyodor-plan.exe',
    'backend/fyodor-train.exe',
    'backend/fyodor-tui.exe',
    'backend/fyodor.exe',
    'backend/nvrtc-builtins64_131.dll',
    'backend/nvrtc64_130_0.dll',
    'backend/theme-licenses.txt',
    'backend/font-licenses.txt',
    'fyodor-desktop.exe',
    'LICENSE.txt',
    'README.txt',
    'Start-Fyodor-CLI.cmd',
    'Start-Fyodor-Companion.cmd',
    'Start-Fyodor-TUI.cmd',
    'Start-Fyodor.cmd',
    'THIRD-PARTY-NOTICES.txt'
)

function New-EmbeddedFixture([string]$Scenario) {
    $zipPath = Join-Path $sandbox "$Scenario.zip"
    $uninstaller = Join-Path $sandbox "$Scenario-uninstall.bin"
    $info = Join-Path $sandbox "$Scenario-info.cs"
    $exe = Join-Path $sandbox "test-$Scenario.exe"
    $version = if ($Scenario -eq 'before') { '0.3.0' } else { $release }
    $rootEntry = "Fyodor-$version-windows-x64/"
    $entries = $files
    if ($Scenario -in 'traversal', 'unknown', 'duplicate', 'missing') {
        $entries = $files -ne 'backend/fyodor-train.exe'
    }
    switch ($Scenario) {
        'traversal' { $entries += '../workspace.db' }
        'unknown'   { $entries += 'workspace.db' }
        'duplicate' { $entries += 'FYODOR-DESKTOP.EXE' }
        'old-root'  { $rootEntry = 'Fyodor-0.3.0-windows-x64/' }
        'no-fonts'  { $entries = $files -ne 'backend/font-licenses.txt' }
        'no-themes' { $entries = $files -ne 'backend/theme-licenses.txt' }
        'gateway'   { $entries += 'backend/gateway.mjs' }
    }
    $zip = [IO.Compression.ZipFile]::Open($zipPath, [IO.Compression.ZipArchiveMode]::Create)
    try {
        foreach ($dir in '', 'backend/', 'backend/companions/') {
            $null = $zip.CreateEntry($rootEntry + $dir)
        }
        foreach ($name in $entries) {
            $stream = $zip.CreateEntry($rootEntry + $name).Open()
            try {
                $bytes = $utf8.GetBytes($version + ':' + $name)
                $stream.Write($bytes, 0, $bytes.Length)
            } finally { $stream.Dispose() }
        }
    } finally { $zip.Dispose() }
    $digest = (Get-FileHash -LiteralPath $zipPath -Algorithm SHA256).Hash
    if ($Scenario -eq 'bad-hash') { $digest = '0' * 64 }
    [IO.File]::WriteAllText($uninstaller, $version + ':Uninstall.exe', $utf8)
    [IO.File]::WriteAllText($info, @"
namespace FyodorSetup {
    internal static class BuildInfo {
        internal const string Version = "$version";
        internal const string PackageSha256 = "$digest";
    }
}
"@, $utf8)
    & $compiler /nologo /target:exe /langversion:5 /r:System.IO.Compression.dll /r:System.IO.Compression.FileSystem.dll "/out:$exe" "/resource:$zipPath,Fyodor.zip" "/resource:$uninstaller,Uninstall.exe" $core $info $tests
    if ($LASTEXITCODE -ne 0) { throw "Compilation failed for $Scenario" }
    & $exe $Scenario
    if ($LASTEXITCODE -ne 0) { throw "Package test failed for $Scenario" }
}

if (Test-Path -LiteralPath $sandbox) { throw 'Test directory already exists' }
$null = New-Item -Path $sandbox -ItemType Directory
try {
    foreach ($scenario in 'before', 'bad-hash', 'traversal', 'unknown', 'duplicate', 'missing',
        'old-root', 'no-fonts', 'no-themes', 'gateway', 'after') {
        New-EmbeddedFixture $scenario
    }
} finally {
    $item = Get-Item -LiteralPath $sandbox -Force
    if ($item.Name -ne $runName -or $item.FullName -ne $sandbox -or
        $item.Parent.FullName.TrimEnd('\') -ne $tempRoot.TrimEnd('\') -or
        ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
        (Get-ChildItem -LiteralPath $sandbox -Recurse -Force -Attributes ReparsePoint)) {
        throw "Refusing cleanup outside the fixture directory: $sandbox"
    }
    Remove-Item -LiteralPath $sandbox -Recurse -Force
}
