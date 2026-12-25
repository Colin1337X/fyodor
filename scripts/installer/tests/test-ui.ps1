param(
    [Parameter(Mandatory=$true)][string]$Archive,
    [string]$SourceArchive,
    [switch]$Compile
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
if ($Compile -and !$SourceArchive) { throw '-Compile requires -SourceArchive.' }
$sandbox = Join-Path ([IO.Path]::GetTempPath()) ('Fyodor UI test ' + [Guid]::NewGuid().ToString('N'))
$parent = $env:FYODOR_TEST_ROOT
$oldCompile = $env:FYODOR_TEST_COMPILE
$oldTemp = $env:TEMP
$oldTmp = $env:TMP
function Invoke-FyodorTestWindow([string]$Executable, [int]$TimeoutMs = 300000) {
    $process = Start-Process -FilePath $Executable -WorkingDirectory $sandbox -WindowStyle Hidden -PassThru
    if (!$process.WaitForExit($TimeoutMs) -or $process.ExitCode -ne 0) {
        throw "Setup test failed. See $sandbox"
    }
}
function Test-BundledDesktop([string]$Destination) {
    # Neither the developer PATH nor the working directory may supply GTK.
    $saved = @{}
    Push-Location -LiteralPath $sandbox
    try {
        foreach ($name in 'PATH','GTK_DATA_PREFIX','GTK_PATH','XDG_DATA_DIRS','GSETTINGS_SCHEMA_DIR',
            'GIO_EXTRA_MODULES','GDK_PIXBUF_MODULEDIR','GDK_PIXBUF_MODULE_FILE') {
            $saved[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
            [Environment]::SetEnvironmentVariable($name, $null, 'Process')
        }
        $env:PATH = "$env:WINDIR\System32;$env:WINDIR"
        # A real model also exercises GLib's packaged gspawn helper when
        # the desktop launches its sibling benchmark process.
        $model = Join-Path $sandbox 'tiny.gguf'
        if (![IO.File]::Exists($model)) {
            $data = Join-Path $sandbox 'tiny.txt'
            [IO.File]::WriteAllText($data, ('Snow falls. ' * 10))
            & "$Destination\backend\fyodor-train.exe" --compute cpu --data $data --output $model `
                --steps 35 --seed 42 --lr 0.02 --threads 1 --dimension 16 --ff 32 --layers 1 --heads 2 `
                --kv-heads 1 --context 32768
            if ($LASTEXITCODE) { throw 'The packaged trainer failed.' }
        }
        & "$Destination\backend\fyodor.exe" gui --smoke-test --device cpu --model $model
        if ($LASTEXITCODE) { throw 'Installed desktop failed without external GTK.' }
    } finally {
        foreach ($entry in $saved.GetEnumerator()) {
            [Environment]::SetEnvironmentVariable($entry.Key, $entry.Value, 'Process')
        }
        Pop-Location
    }
}
function Test-FyodorPayload([string]$Destination, [bool]$FromSource) {
    $compiled = @('fyodor-desktop.exe', 'backend/fyodor.exe', 'backend/fyodor-bench.exe',
        'backend/fyodor-tui.exe', 'backend/fyodor-plan.exe', 'backend/fyodor-backend.exe', 'backend/fyodor-train.exe', 'backend/taffy/taffy.dll')
    $inventory = Get-Content -LiteralPath (Join-Path $Destination '.fyodor-install.manifest') -Encoding UTF8
    $verified = 0
    $cudaNames = @('taffy-cuda.dll', 'cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll',
        'cudart64_13.dll', 'cublas64_13.dll', 'cublasLt64_13.dll')
    $cuda = @(
        foreach ($name in $cudaNames) {
            $relative = "backend/taffy/$name"
            $file = Join-Path $Destination $relative
            if (!(Test-Path -LiteralPath $file -PathType Leaf)) { continue }
            $hash = (Get-FileHash -LiteralPath $file).Hash
            if ($inventory -cnotcontains "$hash`t$relative") { throw "Incorrect CUDA ownership for $name" }
            $name
        }
    )
    if ($cuda.Count) {
        $major = if ($cuda -ccontains 'cudart64_13.dll') { '13' } else { '12' }
        $expected = @('taffy-cuda.dll',"cudart64_$major.dll","cublas64_$major.dll","cublasLt64_$major.dll")
        if ((Compare-Object $cuda $expected -CaseSensitive) -or $inventory[0] -ne 'Fyodor installation v6') {
            throw 'Incomplete or mismatched installed Taffy CUDA bundle.'
        }
    } elseif ($inventory[0] -ne 'Fyodor installation v5') { throw 'Expected GTK and CPU-only Taffy.' }
    $zip = [IO.Compression.ZipFile]::OpenRead((Get-Item -LiteralPath $Archive).FullName)
    try {
        foreach ($item in $zip.Entries) {
            if (!$item.Name) { continue }
            $name = $item.FullName.Substring($item.FullName.IndexOf('/') + 1)
            $file = [IO.Path]::GetFullPath((Join-Path $Destination $name))
            if (!$file.StartsWith($Destination + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Invalid test file' }
            if ($FromSource -and $name -clike 'backend/taffy/*' -and $item.Name -cin $cudaNames) { continue }
            $actual = (Get-FileHash -LiteralPath $file).Hash
            if ($inventory -cnotcontains "$actual`t$name") { throw "Incorrect installed hash for $name" }
            if ($FromSource -and $compiled -contains $name) {
                $verified++
                continue
            }
            $stream = $item.Open()
            try { $hash = (Get-FileHash -InputStream $stream).Hash } finally { $stream.Dispose() }
            if ($actual -ne $hash) { throw "Payload mismatch for $name" }
        }
    } finally { $zip.Dispose() }
    foreach ($notice in 'theme-licenses.txt', 'font-licenses.txt') {
        $file = Join-Path $Destination "backend\$notice"
        if (!(Test-Path -LiteralPath $file -PathType Leaf) -or !(Get-Item -LiteralPath $file).Length) {
            throw "Missing installed notice $notice"
        }
    }
    Test-BundledDesktop $Destination
    if ($FromSource) {
        if ($verified -ne $compiled.Count) { throw 'Incomplete compiled executable inventory.' }
        $repo = (Resolve-Path -LiteralPath "$PSScriptRoot\..\..\..").Path
        $project = Get-Content -LiteralPath "$repo\CMakeLists.txt" -Raw
        $version = [regex]::Match($project, '(?m)^project\(fyodor\s+VERSION\s+(\d+\.\d+\.\d+)\s').Groups[1].Value
        $desktop = [Diagnostics.FileVersionInfo]::GetVersionInfo("$Destination\fyodor-desktop.exe")
        if (!$version -or $desktop.ProductVersion -ne $version) { throw 'Wrong compiled desktop version.' }
        & node "$repo\scripts\release\smoke-backend.mjs" "$Destination\backend"
        if ($LASTEXITCODE) { throw 'Compiled backend or trainer smoke check failed.' }
    }
}
try {
    $null = [IO.Directory]::CreateDirectory($sandbox)
    $env:FYODOR_TEST_ROOT = $sandbox
    $env:TEMP = $sandbox
    $env:TMP = $sandbox
    $options = @{ Archive = $Archive; OutputDirectory = $sandbox; TestBuild = $true }
    if ($SourceArchive) { $options.SourceArchive = $SourceArchive }
    & (Join-Path $PSScriptRoot '..\build.ps1') @options
    $setup = Get-ChildItem -LiteralPath $sandbox -Filter 'TEST-Fyodor-*-installer.exe' -File
    $env:FYODOR_TEST_COMPILE = if ($Compile) { '1' } else { '0' }
    if ($Compile) { Invoke-FyodorTestWindow $setup.FullName 7200000 }
    else { Invoke-FyodorTestWindow $setup.FullName }
    $dest = Join-Path $sandbox 'App'
    Test-FyodorPayload $dest $Compile.IsPresent
    $workspace = Join-Path $dest 'workspace.db'
    [IO.File]::WriteAllText($workspace, 'test workspace')
    [IO.File]::Delete((Join-Path $dest 'libgtk-4-1.dll'))
    [IO.File]::Delete((Join-Path $dest 'gspawn-win64-helper.exe'))
    [IO.File]::Delete((Join-Path $dest 'gtk\share\glib-2.0\schemas\gschemas.compiled'))
    $env:FYODOR_TEST_COMPILE = '0'
    Invoke-FyodorTestWindow $setup.FullName
    Test-FyodorPayload $dest $false
    if ([IO.File]::ReadAllText($workspace) -ne 'test workspace') { throw 'Repair changed the workspace.' }
    $entries = @('Desktop\Fyodor.lnk', 'Programs\Fyodor.lnk', 'registration.txt')
    foreach ($name in $entries) {
        if (!(Test-Path -LiteralPath (Join-Path $sandbox $name))) { throw "Missing $name" }
    }
    Invoke-FyodorTestWindow (Join-Path $dest 'Uninstall.exe')
    $until = [DateTime]::UtcNow.AddSeconds(60)
    while (!(Test-Path -LiteralPath "$sandbox\uninstall-complete.png")) {
        if ([DateTime]::UtcNow -gt $until -or (Test-Path -LiteralPath "$sandbox\failure.txt")) {
            throw "Removal failed. See $sandbox"
        }
        Start-Sleep -Milliseconds 200
    }
    foreach ($name in $entries) {
        if (Test-Path -LiteralPath (Join-Path $sandbox $name)) { throw "Unexpected $name" }
    }
    if (@(Get-ChildItem -LiteralPath $dest -Recurse -Force).Count -ne 1 -or
        [IO.File]::ReadAllText($workspace) -ne 'test workspace') { throw 'Unexpected uninstall state' }
    Write-Output 'Setup, bundled GTK, repair, shortcuts, uninstall and workspace preservation passed.'
    # The child uninstaller exits just after writing the last test screenshot.
    $remover = Get-Process -Name 'Fyodor-Uninstall-*' -ErrorAction SilentlyContinue |
        Where-Object { $_.Path -and [IO.Path]::GetDirectoryName($_.Path) -eq $sandbox }
    foreach ($child in $remover) { $null = $child.WaitForExit(5000) }
    $dir = Get-Item -LiteralPath $sandbox -Force
    if ($dir.FullName -ne $sandbox -or $dir.Name -notmatch '^Fyodor UI test [0-9a-f]{32}$' -or
        ($dir.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
        (Get-ChildItem -LiteralPath $sandbox -Recurse -Force -Attributes ReparsePoint)) {
        throw 'Unexpected test directory'
    }
    Remove-Item -LiteralPath $sandbox -Recurse -Force
} finally {
    $env:FYODOR_TEST_ROOT = $parent
    $env:FYODOR_TEST_COMPILE = $oldCompile
    $env:TEMP = $oldTemp
    $env:TMP = $oldTmp
}
