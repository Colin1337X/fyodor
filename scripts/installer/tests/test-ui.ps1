param([Parameter(Mandatory=$true)][string]$Archive)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$sandbox = Join-Path ([IO.Path]::GetTempPath()) ('Fyodor UI test ' + [Guid]::NewGuid().ToString('N'))
$parent = $env:FYODOR_TEST_ROOT
$oldTemp = $env:TEMP
$oldTmp = $env:TMP
function Invoke-FyodorTestWindow([string]$Executable) {
    $process = Start-Process -FilePath $Executable -WorkingDirectory $sandbox -WindowStyle Hidden -PassThru
    if (!$process.WaitForExit(60000) -or $process.ExitCode -ne 0) {
        throw "Setup test failed. See $sandbox"
    }
}
try {
    $null = [IO.Directory]::CreateDirectory($sandbox)
    $env:FYODOR_TEST_ROOT = $sandbox
    $env:TEMP = $sandbox
    $env:TMP = $sandbox
    & (Join-Path $PSScriptRoot '..\build.ps1') -Archive $Archive -OutputDirectory $sandbox -TestBuild
    $setup = Get-ChildItem -LiteralPath $sandbox -Filter 'TEST-Fyodor-*-installer.exe' -File
    Invoke-FyodorTestWindow $setup.FullName
    $dest = Join-Path $sandbox 'App'
    $zip = [IO.Compression.ZipFile]::OpenRead((Get-Item -LiteralPath $Archive).FullName)
    try {
        foreach ($item in $zip.Entries) {
            if (!$item.Name) { continue }
            $name = $item.FullName.Substring($item.FullName.IndexOf('/') + 1)
            $file = [IO.Path]::GetFullPath((Join-Path $dest $name))
            if (!$file.StartsWith($dest + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Invalid test file' }
            $stream = $item.Open()
            try { $hash = (Get-FileHash -InputStream $stream).Hash } finally { $stream.Dispose() }
            if ((Get-FileHash -LiteralPath $file).Hash -ne $hash) { throw "Payload mismatch for $name" }
        }
    } finally { $zip.Dispose() }
    foreach ($notice in 'theme-licenses.txt', 'font-licenses.txt') {
        $file = Join-Path $dest "backend\$notice"
        if (!(Test-Path -LiteralPath $file -PathType Leaf) -or !(Get-Item -LiteralPath $file).Length) {
            throw "Missing installed notice $notice"
        }
    }
    $workspace = Join-Path $dest 'workspace.db'
    [IO.File]::WriteAllText($workspace, 'test workspace')
    Invoke-FyodorTestWindow $setup.FullName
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
    Write-Output 'Setup, payload, repair, shortcuts, uninstall and workspace preservation passed.'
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
    $env:TEMP = $oldTemp
    $env:TMP = $oldTmp
}
