#requires -Version 7.0
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string] $Root,
    [string] $Output,
    [string] $VisualStudio = 'C:\Program Files\Microsoft Visual Studio\2022\Community',
    [string] $Compiler = '14.44.35207',
    [string] $Sdk = 'C:\Program Files (x86)\Windows Kits\10',
    [string] $SdkVersion = '10.0.18362.0',
    [int] $Jobs = 2,
    [switch] $Test
)
$ErrorActionPreference = 'Stop'
if ($Test) {
    $node = Get-Command -Name node.exe -CommandType Application -ErrorAction Stop | Select-Object -First 1 -ExpandProperty Source
    & $node -e 'if (parseInt(process.versions.node, 10) < 22) process.exit(1)'
    if ($LASTEXITCODE) { throw 'CPU probe requires Node.js 22 or newer' }
}
$Root = (Resolve-Path -LiteralPath $Root).Path
$repo = (Resolve-Path -LiteralPath "$PSScriptRoot\..\..\..").Path
$source = (Get-Content "$Root\integration.json" -Raw | ConvertFrom-Json).control
$stock = "$Root\cuda-stock-build\build\bin"
$tools = "$Root\cuda-fork-build\tools"
$cmake = "$repo\.tools\cmake\cmake\data\bin\cmake.exe"
$vc = "$VisualStudio\VC\Tools\MSVC\$Compiler"
$revision = '0c4e8c850d34eaa7e6db4760ed764a3ade667f28'
if ((git -C $source rev-parse HEAD) -ne $revision -or (git -C $source status --porcelain)) {
    throw 'A clean checkout of the pinned control is required'
}
foreach ($file in "$stock\ggml-base.dll", "$stock\ggml-cpu.dll", "$tools\ninja.exe",
        "$source\ggml\src\ggml-cpu\ggml-cpu.c", "$vc\bin\HostX64\x64\cl.exe",
        "$Sdk\Include\$SdkVersion\um\windows.h", $cmake) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {throw "Missing $file"}
}
if (-not $Output) { $Output = "$Root\cuda-zen-build" }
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

# Apply the three pinned insertions to a disposable GGML source copy only.
$copy = "$Output\src-ggml"
robocopy.exe "$source\ggml" $copy /E /R:1 /W:1 /XJ /MT:2 /NFL /NDL /NP "/LOG:$Output\copy.log" | Out-Null
if ($LASTEXITCODE -ge 8) {throw 'Failed to copy GGML'}
# This upstream snapshot omits the standalone pkg-config template. No install step is used.
Set-Content -LiteralPath "$copy\ggml.pc.in" -Value '# Uninstalled local GGML build'
$file = "$copy\src\ggml-cpu\ggml-cpu.c"
$text = Get-Content -LiteralPath $file -Raw
$include = 'static void ggml_compute_forward_mul_mat_one_chunk('
$dispatch = '    const size_t src1_col_stride = src1_cont || src1->type != vec_dot_type ? row_size : nb11;'
$init = '// initialize GELU, Quick GELU, SILU and EXP F32 tables'
foreach ($anchor in $include,$dispatch,$init) {
    if ($text.Split($anchor).Length -ne 2) { throw "Unexpected source at $anchor" }
}
$hook = Get-Content -LiteralPath "$PSScriptRoot\hook.inc" -Raw
$text = $text.Replace($include,"#include ""fyodor-four.inc""`n"+$include)
$text = $text.Replace($dispatch,$dispatch+"`n"+$hook)
$text = $text.Replace($init,"fy_four_enabled = fy_four_available();`n        "+$init)
Set-Content -LiteralPath $file -Value $text -Encoding utf8NoBOM
Copy-Item -LiteralPath "$PSScriptRoot\fyodor-four.inc" -Destination "$copy\src\ggml-cpu"

# Retain the AVX2 compiler target for the original kernels. The selected path
# uses explicit AVX-512 intrinsics after an in-process CPUID/XCR0 check.
$options = @(
    '-G','Ninja','-S',$copy,'-B',"$Output\fast",
    '-DCMAKE_BUILD_TYPE=Release','-DCMAKE_C_COMPILER=cl.exe','-DCMAKE_CXX_COMPILER=cl.exe',
    '-DBUILD_SHARED_LIBS=ON','-DGGML_CUDA=OFF','-DGGML_NATIVE=OFF','-DGGML_OPENMP=ON',
    '-DGGML_CCACHE=OFF','-DGGML_AVX512=OFF','-DGGML_AVX512_BF16=OFF',
    '-DGGML_AVX512_VBMI=OFF','-DGGML_AVX512_VNNI=OFF','-DGGML_AVX_VNNI=OFF',
    '-DGGML_LLAMAFILE=ON','-DGGML_BUILD_TESTS=OFF','-DGGML_BUILD_EXAMPLES=OFF'
)
& $cmake @options *> "$Output\configure.log"
if ($LASTEXITCODE) {throw "See $Output\configure.log"}
& $cmake --build "$Output\fast" --target ggml-cpu --parallel $Jobs *> "$Output\build.log"
if ($LASTEXITCODE) {throw "See $Output\build.log"}
Copy-Item -LiteralPath "$Output\fast\bin\ggml-cpu.dll","$stock\ggml-base.dll" -Destination $bin
$exports = & dumpbin.exe /nologo /exports "$bin\ggml-cpu.dll"
if (-not ($exports -match '\bfyodor_cpu_four_calls\b')) { throw 'Missing four-column counter' }
Get-FileHash -LiteralPath "$bin\ggml-cpu.dll"

if ($Test) {
    Push-Location -LiteralPath $Output
    try {
        & cl.exe /nologo /O2 /MD /utf-8 /DGGML_SHARED /DGGML_BACKEND_SHARED "/I$source\ggml\include" "$PSScriptRoot\probe.c" "$Output\fast\src\ggml-base.lib" "$Output\fast\src\ggml-cpu.lib" /Fe:probe.exe
        if ($LASTEXITCODE) { throw 'Probe failed to compile' }
        & $node "$PSScriptRoot\test.mjs" --build $Output --stock $stock
        if ($LASTEXITCODE) { throw 'CPU probe failed' }
    } finally {
        Pop-Location
    }
}
