#requires -Version 7.0
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string] $Root,
    [string] $Output,
    [string] $VisualStudio = 'C:\Program Files\Microsoft Visual Studio\2022\Community',
    [string] $Compiler = '14.44.35207',
    [string] $Sdk = 'C:\Program Files (x86)\Windows Kits\10',
    [string] $SdkVersion = '10.0.18362.0',
    [int] $Jobs = 3,
    [switch] $WithCommon
)
$ErrorActionPreference = 'Stop'
$node = Get-Command -Name node.exe -CommandType Application -ErrorAction Stop | Select-Object -First 1 -ExpandProperty Source
& $node -e 'if (parseInt(process.versions.node, 10) < 22) process.exit(1)'
if ($LASTEXITCODE) { throw 'Stock verification requires Node.js 22 or newer' }
$Root = (Resolve-Path -LiteralPath $Root).Path
$repo = (Resolve-Path -LiteralPath "$PSScriptRoot\..\..\..").Path
$source = (Get-Content "$Root\integration.json" -Raw | ConvertFrom-Json).control
$cache = "$Root\cuda-fork-build"
$fork = (Get-Content "$Root\integration.json" -Raw | ConvertFrom-Json).fork
$tools = "$Root\cuda-fork-build\tools"
$cmake = "$repo\.tools\cmake\cmake\data\bin\cmake.exe"
$vc = "$VisualStudio\VC\Tools\MSVC\$Compiler"
$revision = '0c4e8c850d34eaa7e6db4760ed764a3ade667f28'
if ((git -C $source rev-parse HEAD) -ne $revision -or (git -C $source status --porcelain)) {
    throw 'A clean checkout of the pinned control is required'
}
if ((git -C $fork rev-parse HEAD) -ne $revision -or
        (git -C $fork rev-parse HEAD:ggml) -ne (git -C $source rev-parse HEAD:ggml) -or
        (git -C $fork status --porcelain -- ggml)) {throw 'GGML mismatch'}
foreach ($file in "$cache\build\bin\ggml-base.dll", "$cache\build\bin\ggml-cpu.dll", "$tools\ninja.exe",
        "$source\ggml\src\ggml-cpu\ggml-cpu.c", "$vc\bin\HostX64\x64\cl.exe",
        "$Sdk\Include\$SdkVersion\um\windows.h", $cmake) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {throw "Missing $file"}
}
if (-not $Output) { $Output = "$Root\cuda-stock-build" }
if (Test-Path -LiteralPath $Output) { throw 'Use a fresh output directory' }
$Output = (New-Item -ItemType Directory -Path $Output).FullName
$bin = "$Output\build\bin"
New-Item -ItemType Directory -Path "$Output\tmp",$bin | Out-Null

# Invoke with pwsh -File to keep this compiler environment local to the process.
$env:TEMP = "$Output\tmp"
$env:TMP = $env:TEMP
$env:Path = "$tools;$(Split-Path $cmake);$vc\bin\HostX64\x64;$Sdk\bin\$SdkVersion\x64;$env:Path"
$env:INCLUDE = "$vc\include;$Sdk\Include\$SdkVersion\ucrt;$Sdk\Include\$SdkVersion\shared;$Sdk\Include\$SdkVersion\um;$Sdk\Include\$SdkVersion\winrt"
$env:LIB = "$vc\lib\x64;$Sdk\Lib\$SdkVersion\ucrt\x64;$Sdk\Lib\$SdkVersion\um\x64"
$env:CL = '/MP1'

# Use the exact same unmodified GGML and NVIDIA runtime binaries as the
# fork. No patched llama library or Fyodor interface enters the control.
$pkg = "$Output\system-ggml"
New-Item -ItemType Directory -Path "$pkg\lib","$pkg\bin" | Out-Null
Copy-Item -LiteralPath "$PSScriptRoot\ggml-config.cmake" -Destination $pkg
foreach ($name in 'ggml','ggml-base','ggml-cpu','ggml-cuda') {
    Copy-Item -LiteralPath "$cache\build\bin\$name.dll" -Destination "$pkg\bin"
    $lib = if ($name -eq 'ggml-cuda') { "$cache\build\ggml\src\ggml-cuda\$name.lib" } else { "$cache\build\ggml\src\$name.lib" }
    Copy-Item -LiteralPath $lib -Destination "$pkg\lib"
}
$options = @(
    '-G','Ninja','-S',$source,'-B',"$Output\build",
    '-DCMAKE_BUILD_TYPE=Release','-DCMAKE_C_COMPILER=cl.exe','-DCMAKE_CXX_COMPILER=cl.exe',
    '-DBUILD_SHARED_LIBS=ON','-DLLAMA_USE_SYSTEM_GGML=ON',"-Dggml_DIR:PATH=$pkg",
    '-DLLAMA_BUILD_COMMON=ON','-DLLAMA_BUILD_APP=OFF','-DLLAMA_BUILD_EXAMPLES=OFF',
    '-DLLAMA_BUILD_MTMD=ON','-DMTMD_VIDEO=OFF','-DLLAMA_BUILD_SERVER=OFF',
    '-DLLAMA_BUILD_TESTS=OFF','-DLLAMA_BUILD_TOOLS=OFF','-DLLAMA_BUILD_UI=OFF','-DLLAMA_OPENSSL=OFF'
)
& $cmake @options *> "$Output\configure.log"
if ($LASTEXITCODE) {throw "See $Output\configure.log"}
& $cmake --build "$Output\build" --target llama mtmd --parallel $Jobs *> "$Output\build.log"
if ($LASTEXITCODE) {throw "See $Output\build.log"}
if ($WithCommon) {
    & $cmake --build "$Output\build" --target llama-common --parallel $Jobs *> "$Output\common.log"
    if ($LASTEXITCODE) {throw "See $Output\common.log"}
}
foreach ($name in 'ggml','ggml-base','ggml-cpu','ggml-cuda','cublas64_13','cublasLt64_13','cudart64_13') {
    Copy-Item -LiteralPath "$cache\build\bin\$name.dll" -Destination $bin
}
& $node "$PSScriptRoot\verify.mjs" --root $Root --output $Output
if ($LASTEXITCODE) {throw 'Import or export verification failed'}
