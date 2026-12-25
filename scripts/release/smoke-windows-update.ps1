# Exercise the published client and the public stable feed on a disposable runner.
# Use the real Downloads known folder. Do not change the developer's preferences.
param(
    [Parameter(Mandatory)][ValidatePattern('^[0-9]+\.[0-9]+\.[0-9]+$')][string]$Previous,
    [Parameter(Mandatory)][ValidatePattern('^[0-9]+\.[0-9]+\.[0-9]+$')][string]$Release
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
if ($env:RUNNER_ENVIRONMENT -ne 'github-hosted' -or $env:GITHUB_ACTIONS -ne 'true') {
    throw 'Use the Verify published desktop updates workflow on a fresh Windows runner.'
}

$api = 'https://api.github.com/repos/Colin1337X/fyodor/releases'
$prior = Invoke-RestMethod "$api/tags/v$Previous"
$latest = Invoke-RestMethod "$api/latest"
if ($prior.tag_name -cne "v$Previous" -or $latest.tag_name -cne "v$Release" -or
    [version]$Release -le [version]$Previous) { throw 'Unexpected release pair.' }

function Get-WindowsAsset($Metadata, [string]$Name) {
    $matchesFound = @($Metadata.assets | Where-Object name -CEQ $Name)
    if ($matchesFound.Count -ne 1 -or $matchesFound[0].digest -cnotmatch '^sha256:[0-9a-f]{64}$' -or
        $matchesFound[0].state -ne 'uploaded') { throw "Missing or incomplete asset $Name" }
    return $matchesFound[0]
}
function Assert-Download([string]$File, $Asset) {
    if ((Get-Item -LiteralPath $File).Length -ne $Asset.size -or
        "sha256:$((Get-FileHash -LiteralPath $File -Algorithm SHA256).Hash)" -ne $Asset.digest) {
        throw "Release mismatch for $File"
    }
    Write-Output "Verified $($Asset.name) against GitHub release metadata."
}

$root = (New-Item -ItemType Directory -Path (Join-Path $env:RUNNER_TEMP ([guid]::NewGuid()))).FullName
$downloads = Join-Path $env:USERPROFILE 'Downloads'
$old = Get-WindowsAsset $prior "Fyodor-$Previous-windows-x64-portable.zip"
$archive = Join-Path $root $old.name
Invoke-WebRequest $old.browser_download_url -OutFile $archive
Assert-Download $archive $old
[IO.Compression.ZipFile]::ExtractToDirectory($archive, $root)
$folder = Join-Path $root "Fyodor-$Previous-windows-x64"
$exe = Join-Path $folder 'fyodor-desktop.exe'
if ([Diagnostics.FileVersionInfo]::GetVersionInfo($exe).ProductVersion -cne $Previous) { throw 'Wrong installed version.' }
$env:PATH = "$env:WINDIR\System32;$env:WINDIR"
$env:GSK_RENDERER = 'cairo'
foreach ($suffix in 'portable.zip','installer.exe') {
    $asset = Get-WindowsAsset $latest "Fyodor-$Release-windows-x64-$suffix"
    $file = Join-Path $downloads $asset.name
    if (Test-Path -LiteralPath $file) { throw 'Expected a clean Downloads folder.' }
    # Setup embeds this same desktop. Its marker selects the installer feed.
    if ($suffix -eq 'installer.exe') {
        New-Item -ItemType File -Path "$folder\.fyodor-install.manifest" | Out-Null
    }
    $store = Join-Path $root "$suffix.db"
    [IO.File]::WriteAllText("$store.qa.ini", "[Updates]`nDaily=true`nDownload=true`n")
    $app = Start-Process -WindowStyle Hidden -PassThru -FilePath $exe -WorkingDirectory $root -ArgumentList @(
        '--store', ('"' + $store + '"'), '--namespace', 'qa', '--page', 'settings')
    try {
        $until = [DateTime]::UtcNow.AddMinutes(4)
        while (!(Test-Path -LiteralPath $file -PathType Leaf)) {
            if ($app.HasExited) { throw "Desktop exited with $($app.ExitCode)." }
            if ([DateTime]::UtcNow -gt $until) { throw "No scheduled download for $suffix." }
            Start-Sleep -Seconds 1
        }
        Assert-Download $file $asset
    } finally {
        if (!$app.HasExited) {
            $null = $app.CloseMainWindow()
            if (!$app.WaitForExit(5000)) { $app.Kill(); $app.WaitForExit() }
        }
        $app.Dispose()
    }
    if ($suffix -eq 'portable.zip') {
        [IO.Compression.ZipFile]::ExtractToDirectory($file, $root)
        $new = Join-Path $root "Fyodor-$Release-windows-x64\backend\fyodor.exe"
        & $new gui --smoke-test
        if ($LASTEXITCODE) { throw 'Downloaded portable desktop failed to launch.' }
    }
}
