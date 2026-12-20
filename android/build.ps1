# SDK-only local build. The release signing identity stays outside all build outputs.
[CmdletBinding()]
param(
    [string]$JavaHome = $env:JAVA_HOME,
    [string]$AndroidJar = "$env:ANDROID_HOME\platforms\android-35\android.jar",
    [string]$BuildTools = "$env:ANDROID_HOME\build-tools\35.0.0",
    [string]$OutputDir = "$env:LOCALAPPDATA\Fyodor\android\output",
    [switch]$Release,
    [switch]$InitializeReleaseKey
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
if ($InitializeReleaseKey -and !$Release) { throw 'Key initialization requires -Release.' }
if ($Release) {
    if ($PSVersionTable.PSVersion.Major -lt 7) { throw 'Release signing requires PowerShell 7 on Windows.' }
    . "$PSScriptRoot\signing.ps1"
}
if (!$JavaHome) { throw 'Set JAVA_HOME or pass -JavaHome with a JDK 17 path.' }
$repo = (Resolve-Path -LiteralPath "$PSScriptRoot\..").ProviderPath
$OutputDir = [IO.Path]::GetFullPath($OutputDir)
if (($OutputDir + '\').StartsWith($repo + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Choose an output directory outside the repository to protect signing keys.'
}
$work = Join-Path $OutputDir ('build-' + [Guid]::NewGuid().ToString('N'))
$deps = Join-Path $OutputDir 'deps'
$java = Join-Path $JavaHome 'bin\java.exe'
foreach ($tool in @($java, "$JavaHome\bin\javac.exe", $AndroidJar, "$BuildTools\aapt2.exe",
        "$BuildTools\aapt.exe", "$BuildTools\lib\d8.jar", "$BuildTools\lib\apksigner.jar",
        "$BuildTools\zipalign.exe")) {
    if (!(Test-Path -LiteralPath $tool -PathType Leaf)) { throw "Missing tool $tool" }
}
foreach ($dir in @($work, $deps, "$work\res", "$work\classes", "$work\generated", "$work\assets")) {
    New-Item -Path $dir -ItemType Directory -Force | Out-Null
}
function Invoke-AndroidTool([string]$Program) {
    & $Program @args
    if ($LASTEXITCODE -ne 0) { throw "$Program exited with $LASTEXITCODE" }
}
function Get-AndroidDependency([string]$Path, [string]$Hash) {
    $uri = if ($Path.StartsWith("https://")) { $Path } else { "https://repo.maven.apache.org/maven2/$Path" }
    $file = Join-Path $deps (Split-Path -Leaf $Path)
    if (!(Test-Path -LiteralPath $file)) {
        Invoke-AndroidTool curl.exe --fail --silent --show-error --location --proto '=https' --retry 2 --output "$work\download" $uri
        if ((Get-FileHash -LiteralPath "$work\download" -Algorithm SHA256).Hash -ne $Hash) {
            throw "Checksum mismatch for $Path"
        }
        Move-Item -LiteralPath "$work\download" -Destination $file
    }
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $Hash) { throw "Checksum mismatch for $file" }
    return $file
}
$jars = @(
    Get-AndroidDependency 'com/squareup/okhttp3/okhttp/4.12.0/okhttp-4.12.0.jar' 'B1050081B14BB7A3A7E55A4D3EF01B5DCFABC453B4573A4FC019767191D5F4E0'
    Get-AndroidDependency 'com/squareup/okio/okio-jvm/3.6.0/okio-jvm-3.6.0.jar' '67543F0736FC422AE927ED0E504B98BC5E269FDA0D3500579337CB713DA28412'
    Get-AndroidDependency 'org/jetbrains/kotlin/kotlin-stdlib/1.9.10/kotlin-stdlib-1.9.10.jar' '55E989C512B80907799F854309F3BC7782C5B3D13932442D0379D5C472711504'
    Get-AndroidDependency 'org/jetbrains/annotations/13.0/annotations-13.0.jar' 'ACE2A10DC8E2D5FD34925ECAC03E4988B2C0F851650C94B8CEF49BA1BD111478'
)
$license = Get-AndroidDependency 'https://www.apache.org/licenses/LICENSE-2.0.txt' 'CFC7749B96F63BD31C3C42B5C471BF756814053E847C10F3EB003417BC523D30'
Copy-Item -LiteralPath $license -Destination "$work\assets\Apache-2.0.txt"
Copy-Item -LiteralPath "$PSScriptRoot\NOTICE.txt" -Destination "$work\assets"
Copy-Item -Path "$PSScriptRoot\res\*" -Destination "$work\res" -Recurse -Force
Copy-Item -Path "$repo\frontend\src-tauri\icons\android\*" -Destination "$work\res" -Recurse -Force
$manifest = [xml](Get-Content -LiteralPath "$PSScriptRoot\AndroidManifest.xml" -Raw)
$version = $manifest.manifest.GetAttribute('versionName', 'http://schemas.android.com/apk/res/android')
if ($version -notmatch '^\d+\.\d+\.\d+$') { throw 'Expected a numeric Android versionName.' }
$name = if ($Release) { "Fyodor-$version-android.apk" } else { 'Fyodor-Android-debug.apk' }
$apk = Join-Path $OutputDir $name
Push-Location -LiteralPath $work
try {
    Invoke-AndroidTool "$BuildTools\aapt2.exe" compile --dir res -o res.zip
    Invoke-AndroidTool "$BuildTools\aapt2.exe" link -I $AndroidJar --manifest "$PSScriptRoot\AndroidManifest.xml" -A assets --java generated -o unsigned.apk res.zip
    $sources = (Get-ChildItem "$PSScriptRoot\src", '.\generated' -Recurse -File -Filter '*.java').FullName
    Invoke-AndroidTool "$JavaHome\bin\javac.exe" -encoding UTF-8 -source 8 -target 8 '-Xlint:-options' -bootclasspath "$BuildTools\core-lambda-stubs.jar;$AndroidJar" -classpath ($jars -join ';') -d classes @sources
    Invoke-AndroidTool "$JavaHome\bin\jar.exe" cf classes.jar -C classes .
    Invoke-AndroidTool $java -cp "$BuildTools\lib\d8.jar" com.android.tools.r8.D8 --lib $AndroidJar --min-api 26 --release --output . classes.jar @jars
    Invoke-AndroidTool "$JavaHome\bin\jar.exe" xf $jars[0] okhttp3/internal/publicsuffix/NOTICE okhttp3/internal/publicsuffix/publicsuffixes.gz
    $dex = @((Get-ChildItem -File -Filter 'classes*.dex').Name)
    Invoke-AndroidTool "$BuildTools\aapt.exe" add unsigned.apk @dex
    # aapt add silently inflates .gz files and removes the extension. OkHttp
    # opens this exact resource name as a gzip stream.
    Invoke-AndroidTool "$JavaHome\bin\jar.exe" uf unsigned.apk okhttp3/internal/publicsuffix/NOTICE okhttp3/internal/publicsuffix/publicsuffixes.gz
    Invoke-AndroidTool "$BuildTools\zipalign.exe" -f 4 unsigned.apk aligned.apk
    if ($Release) {
        Invoke-FyodorReleaseSigning -Jdk $JavaHome -Signer "$BuildTools\lib\apksigner.jar" -Initialize:$InitializeReleaseKey
    } else {
        $key = Join-Path $OutputDir 'fyodor-debug.keystore'
        if (!(Test-Path -LiteralPath $key)) {
            Invoke-AndroidTool "$JavaHome\bin\keytool.exe" -genkeypair -alias androiddebugkey -keyalg RSA -keysize 3072 -validity 10000 -keystore $key -storepass android -keypass android -dname 'CN=Fyodor Debug,O=Local Development,C=US'
        }
        Invoke-AndroidTool $java -jar "$BuildTools\lib\apksigner.jar" sign --ks $key --ks-key-alias androiddebugkey --ks-pass pass:android --out signed.apk aligned.apk
        Invoke-AndroidTool $java -jar "$BuildTools\lib\apksigner.jar" verify --verbose signed.apk
    }
    Invoke-AndroidTool "$BuildTools\zipalign.exe" -c 4 signed.apk
    Copy-Item -LiteralPath signed.apk -Destination $apk -Force
    Get-FileHash -LiteralPath $apk -Algorithm SHA256 | Format-List
} finally {
    Pop-Location
}
