# Use an isolated console test program. Never invoke the shell, installer UI or a real uninstaller.
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
$compiler = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
$core = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\Package.cs')).Path
$lzms = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\Lzms.cs')).Path
if (!('FyodorSetup.Lzms' -as [type])) { Add-Type -Path $lzms }
$runtime = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\gtk-runtime.txt')).Path
$tests = Join-Path $PSScriptRoot 'PackageTests.cs'
$tempRoot = [IO.Path]::GetFullPath([IO.Path]::GetTempPath())
$runName = 'Fyodor-package-tests-' + [Guid]::NewGuid().ToString('N')
$sandbox = Join-Path $tempRoot $runName
$utf8 = New-Object Text.UTF8Encoding($false)
$project = Get-Content -LiteralPath "$PSScriptRoot\..\..\..\CMakeLists.txt" -Raw
$release = [regex]::Match($project, '(?m)^project\(fyodor\s+VERSION\s+(\d+\.\d+\.\d+)\s').Groups[1].Value
$manifest = [xml](Get-Content -LiteralPath "$PSScriptRoot\..\app.manifest" -Raw)
if ($release -notmatch '^\d+\.\d+\.\d+$' -or $manifest.assembly.assemblyIdentity.version -ne "$release.0") {
    throw 'The Windows application manifest must match the desktop release.'
}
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
    'backend/taffy/LICENSE.txt',
    'backend/taffy/taffy.dll',
    'fyodor-desktop.exe',
    'LICENSE.txt',
    'README.txt',
    'Start-Fyodor-CLI.cmd',
    'Start-Fyodor-Companion.cmd',
    'Start-Fyodor-TUI.cmd',
    'Start-Fyodor.cmd',
    'THIRD-PARTY-NOTICES.txt'
)

$files += @(Get-Content -LiteralPath $runtime | ForEach-Object { $_.Split(' ')[0] })

function New-EmbeddedFixture([string]$Scenario, [string]$Previous) {
    $fixture = "$Previous-$Scenario"
    $zipPath = Join-Path $sandbox "$fixture.zip"
    $uninstaller = Join-Path $sandbox "$fixture-uninstall.bin"
    $info = Join-Path $sandbox "$fixture-info.cs"
    $exe = Join-Path $sandbox "test-$fixture.exe"
    $version = if ($Scenario -eq 'before') { $Previous } else { $release }
    $rootEntry = "Fyodor-$version-windows-x64/"
    $entries = $files
    if ($Scenario -in 'traversal', 'unknown', 'duplicate', 'missing') {
        $entries = $files -ne 'backend/fyodor-train.exe'
    }
    $cuda = @('backend/taffy/taffy-cuda.dll', 'backend/taffy/cudart64_13.dll',
        'backend/taffy/cublas64_13.dll', 'backend/taffy/cublasLt64_13.dll')
    switch ($Scenario) {
        'traversal' { $entries += '../workspace.db' }
        'unknown'   { $entries += 'workspace.db' }
        'duplicate' { $entries += 'FYODOR-DESKTOP.EXE' }
        'old-root'  { $rootEntry = "Fyodor-$Previous-windows-x64/" }
        'no-fonts'  { $entries = $files -ne 'backend/font-licenses.txt' }
        'no-themes' { $entries = $files -ne 'backend/theme-licenses.txt' }
        'gateway'   { $entries += 'backend/gateway.mjs' }
        'gtk-missing' { $entries = $files -ne 'libgtk-4-1.dll' }
        'gtk-injected' { $entries += 'libunowned.dll' }
        'gtk-schemas' { $entries = $files -ne 'gtk/share/glib-2.0/schemas/gschemas.compiled' }
        'partial-cuda' { $entries += $cuda[0] }
        'mixed-cuda' { $entries += $cuda -replace 'cudart64_13', 'cudart64_12' }
        'cuda-both' { $entries += $cuda; $entries += $cuda[1..3] -replace '_13', '_12' }
        'cuda-bundle' { $entries += $cuda }
    }
    $zip = [IO.Compression.ZipFile]::Open($zipPath, [IO.Compression.ZipArchiveMode]::Create)
    try {
        foreach ($dir in '', 'backend/', 'backend/companions/', 'backend/taffy/') {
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
    $resource = 'Fyodor.zip'
    $expandedHash = ''
    $expandedBytes = 0
    if ($Previous -eq '0.5.1' -and $Scenario -ne 'before') {
        $expandedHash = (Get-FileHash -LiteralPath $zipPath).Hash
        $expandedBytes = (Get-Item -LiteralPath $zipPath).Length
        $resource = 'Fyodor.zip.lzms'
        [FyodorSetup.Lzms]::Pack($zipPath, "$zipPath.lzms")
        $zipPath += '.lzms'
        if ($Scenario -eq 'bad-size') { $expandedBytes++ }
        if ($Scenario -eq 'oversized') { $expandedBytes = [FyodorSetup.Lzms]::MaxBytes + 1 }
        if ($Scenario -eq 'bad-expanded-hash') { $expandedHash = '0' * 64 }
        if ($Scenario -eq 'damaged') { [IO.File]::WriteAllBytes($zipPath, [byte[]](1,2,3,4)) }
    }
    $digest = (Get-FileHash -LiteralPath $zipPath -Algorithm SHA256).Hash
    if ($Scenario -eq 'bad-hash') { $digest = '0' * 64 }
    [IO.File]::WriteAllText($uninstaller, $version + ':Uninstall.exe', $utf8)
    [IO.File]::WriteAllText($info, @"
namespace FyodorSetup {
    internal static class BuildInfo {
        internal const string Version = "$version";
        internal const string Previous = "$Previous";
        internal const string Release = "$release";
        internal const string PackageSha256 = "$digest";
        internal static readonly int ExpandedBytes = $expandedBytes;
        internal const string ExpandedSha256 = "$expandedHash";
    }
}
"@, $utf8)
    & $compiler /nologo /target:exe /langversion:5 /define:FYODOR_INSTALLER /r:System.IO.Compression.dll /r:System.IO.Compression.FileSystem.dll "/out:$exe" "/resource:$runtime,GtkRuntime.txt" "/resource:$zipPath,$resource" "/resource:$uninstaller,Uninstall.exe" $core $lzms $info $tests
    if ($LASTEXITCODE -ne 0) { throw "Compilation failed for $Scenario" }
    & $exe $Scenario
    if ($LASTEXITCODE -ne 0) { throw "Package test failed for $Scenario" }
}

if (Test-Path -LiteralPath $sandbox) { throw 'Test directory already exists' }
$null = New-Item -Path $sandbox -ItemType Directory
try {
    foreach ($prior in '0.3.0', '0.4.0', '0.4.1', '0.4.2', '0.4.3', '0.4.4', '0.5.0', '0.5.1') {
        Write-Output "Testing Windows upgrade from $prior to $release"
        $scenarios = @('before', 'bad-hash', 'traversal', 'unknown', 'duplicate', 'missing',
            'old-root', 'no-fonts', 'no-themes', 'gateway')
        if ($prior -eq '0.4.1') { $scenarios += 'partial-cuda', 'mixed-cuda', 'cuda-both' }
        if ($prior -in '0.5.0','0.5.1') { $scenarios += 'gtk-missing', 'gtk-injected', 'gtk-schemas' }
        if ($prior -eq '0.5.1') { $scenarios += 'bad-size', 'oversized', 'bad-expanded-hash', 'damaged' }
        $scenarios += 'after'
        foreach ($scenario in $scenarios) { New-EmbeddedFixture $scenario $prior }
    }
    New-EmbeddedFixture cuda-bundle 0.4.3
    New-EmbeddedFixture cuda-bundle 0.4.4
    New-EmbeddedFixture cuda-bundle 0.5.0
    New-EmbeddedFixture cuda-bundle 0.5.1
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
