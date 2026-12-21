# Building the pinned Fyodor fork with CUDA on Windows x64

For an installed Taffy bundle, follow the [automatic CUDA build](README.md#cuda-setup). The recipe below reproduces the original split benchmark with separately linked GGML libraries.

## Original benchmark build

This build uses llama.cpp commit `0c4e8c850d34eaa7e6db4760ed764a3ade667f28` with the private Fyodor changes applied. The CUDA kernels and the llama and ggml DLLs come from that checkout. Only the NVIDIA runtime DLLs are reused from the local runtime cache. The GPU target is the RTX 5060 Ti's SM 120a. Other architectures need a corresponding CMake setting and a new build.

## Prerequisites

Use PowerShell 7 in a new process. The commands set environment variables only in that process. The local paths below identify the build inputs on the original machine. Adjust them before use on a different machine.

- Microsoft Visual Studio 2022 Community, MSVC 14.44.35207 and Windows SDK 10.0.18362.0. The newer, partial Visual Studio installation on this machine lacked the C++ headers.
- The workspace's CMake 3.31.6, CUDA 13.1 toolkit tree with nvcc 13.1.115, and 7-Zip with Zstandard support.
- A prepared fork with the Fyodor CMake integration, source changes and companion includes, and the matching Fyodor backend/decode directory.
- NVIDIA-signed cuBLAS 13.5.1, cuBLASLt 13.5.1 and CUDA runtime 13.3.29 DLLs. These are supplied in the existing local cache. The developer packages below match the CUDA 13.1.1 toolkit manifest.

The working directory used in this run is `E:\fyodor-run\cuda-fork-build`. For an independent rebuild, the example selects a new directory to preserve the existing build.

## Configure a fresh staging area

```powershell
$ErrorActionPreference = 'Stop'
$root = 'E:\fyodor-run\cuda-fork-rebuild'
$repo = 'C:\Users\Colin\fyodor'
$src = 'E:\fyodor-run\llama-fyodor'
$decode = "$repo\backend\decode"
$tools = "$repo\.tools"
$cmake = "$tools\cmake\cmake\data\bin\cmake.exe"
$seven = 'C:\Program Files\7-Zip\7z.exe'
$vs = 'C:\Program Files\Microsoft Visual Studio\2022\Community'
$sdk = 'C:\Program Files (x86)\Windows Kits\10'
$sdkVersion = '10.0.18362.0'
$vct = "$vs\VC\Tools\MSVC\14.44.35207"
$runtime = "$tools\llama-b10809-cuda"

if ((git -C $src rev-parse HEAD) -ne '0c4e8c850d34eaa7e6db4760ed764a3ade667f28') { throw 'Wrong fork revision' }
foreach ($file in "$src\src\fyodor-companion.inc", "$src\src\fyodor-attention.inc",
                  "$decode\fyodor_decode.c", "$decode\fyodor_companion.h",
                  "$vct\include\excpt.h", "$sdk\Include\$sdkVersion\um\windows.h",
                  "$tools\cuda-toolkit\bin\nvcc.exe", $cmake, $seven) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing $file" }
}
if (Test-Path -LiteralPath $root) { throw 'Choose a new staging directory' }
New-Item -ItemType Directory -Path $root, "$root\tmp", "$root\tools",
    "$root\downloads", "$root\toolkit" | Out-Null
Set-Location -LiteralPath $root
$env:TMP = "$root\tmp"
$env:TEMP = $env:TMP
$env:CUDA_CACHE_PATH = $env:TMP

robocopy.exe "$tools\cuda-toolkit" "$root\toolkit" /E /R:1 /W:1 /XJ /MT:2 /NFL /NDL /NP "/LOG:$root\copy.log"
if ($LASTEXITCODE -ge 8) { throw 'CUDA toolkit copy failed' }

function Get-FyodorBuildPackage([string] $url, [string] $output, [string] $sha) {
    curl.exe -fsSL --max-time 60 --max-filesize 1500000 $url -o $output
    if ($LASTEXITCODE -ne 0 -or (Get-FileHash -LiteralPath $output).Hash -ne $sha) {
        throw "Download or digest check failed for $output"
    }
}
function Expand-FyodorBuildPackage([string] $archive, [string] $dest) {
    & $seven x "-o$dest" $archive
    if ($LASTEXITCODE -ne 0) { throw "Unpacking failed for $archive" }
}

Get-FyodorBuildPackage 'https://github.com/ninja-build/ninja/releases/download/v1.13.2/ninja-win.zip' 'downloads\ninja.zip' '07fc8261b42b20e71d1720b39068c2e14ffcee6396b76fb7a795fb460b78dc65'
Get-FyodorBuildPackage 'https://conda.anaconda.org/nvidia/win-64/libcublas-dev-13.2.1.1-hd7d98ca_0.conda' 'downloads\cublas.conda' '3707a41777fbb19b2fd900b19a545f7c1f363625332d1f440b22097b38cd02d2'
Get-FyodorBuildPackage 'https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvml_dev/windows-x86_64/cuda_nvml_dev-windows-x86_64-13.1.115-archive.zip' 'downloads\nvml.zip' '267d78d17dde7a96e2f70dbcc3cd11d2b4645f7d9b6744de8c32871b17978543'
Expand-FyodorBuildPackage 'downloads\ninja.zip' 'tools'
Expand-FyodorBuildPackage 'downloads\cublas.conda' 'downloads\conda'
Expand-FyodorBuildPackage 'downloads\conda\pkg-libcublas-dev-13.2.1.1-hd7d98ca_0.tar.zst' 'downloads\conda'
Expand-FyodorBuildPackage 'downloads\conda\pkg-libcublas-dev-13.2.1.1-hd7d98ca_0.tar' 'downloads\conda'
Expand-FyodorBuildPackage 'downloads\nvml.zip' 'downloads\nvml'
Copy-Item 'downloads\conda\Library\include\*' -Destination "$root\toolkit\include"
Copy-Item 'downloads\conda\Library\lib\x64\*' -Destination "$root\toolkit\lib\x64"
Copy-Item 'downloads\nvml\*\include\*' -Destination "$root\toolkit\include"
```

## Select the compiler and build only `llama` and its dependencies

```powershell
$env:VCINSTALLDIR = "$vs\VC\"
$env:VSINSTALLDIR = "$vs\"
$env:VCToolsInstallDir = "$vct\"
$env:WindowsSdkDir = "$sdk\"
$env:WindowsSDKVersion = "$sdkVersion\"
$env:VSCMD_ARG_TGT_ARCH = 'x64'
$env:VSCMD_ARG_HOST_ARCH = 'x64'
$env:VisualStudioVersion = '17.0'
$env:CUDA_PATH = "$root\toolkit"
$env:CUDA_PATH_V13_1 = $env:CUDA_PATH
$env:CUDACXX = "$root\toolkit\bin\nvcc.exe"
$env:Path = "$root\tools;$root\toolkit\bin;$root\toolkit\bin\x64;$(Split-Path $cmake);$vct\bin\HostX64\x64;$sdk\bin\$sdkVersion\x64;$env:Path"
$env:INCLUDE = "$root\toolkit\include;$vct\include;$sdk\Include\$sdkVersion\ucrt;$sdk\Include\$sdkVersion\shared;$sdk\Include\$sdkVersion\um;$sdk\Include\$sdkVersion\winrt"
$env:LIB = "$root\toolkit\lib\x64;$vct\lib\x64;$sdk\Lib\$sdkVersion\ucrt\x64;$sdk\Lib\$sdkVersion\um\x64"
$env:CMAKE_BUILD_PARALLEL_LEVEL = '2'
$env:CL = '/MP1'
$env:NVCC_THREADS = '1'

$options = @(
    '-G', 'Ninja', '-S', $src, '-B', "$root\build",
    '-DCMAKE_BUILD_TYPE=Release',
    '-DCMAKE_C_COMPILER=cl.exe', '-DCMAKE_CXX_COMPILER=cl.exe',
    "-DCUDAToolkit_ROOT:PATH=$root\toolkit",
    "-DCMAKE_CUDA_COMPILER:FILEPATH=$env:CUDACXX",
    '-DCMAKE_CUDA_ARCHITECTURES=120a-real',
    '-DBUILD_SHARED_LIBS=ON', '-DGGML_CUDA=ON', '-DGGML_CUDA_NCCL=OFF',
    '-DGGML_NATIVE=OFF', '-DGGML_OPENMP=ON', '-DGGML_CCACHE=OFF',
    '-DGGML_CUDA_FA=ON', '-DGGML_CUDA_FA_ALL_QUANTS=OFF',
    "-DLLAMA_FYODOR_DECODE:PATH=$decode",
    '-DLLAMA_BUILD_COMMON=OFF', '-DLLAMA_BUILD_APP=OFF',
    '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_BUILD_MTMD=OFF',
    '-DLLAMA_BUILD_SERVER=OFF', '-DLLAMA_BUILD_TESTS=OFF',
    '-DLLAMA_BUILD_TOOLS=OFF', '-DLLAMA_BUILD_UI=OFF', '-DLLAMA_OPENSSL=OFF'
)
& $cmake @options *> "$root\configure.log"
if ($LASTEXITCODE -ne 0) { throw 'See configure.log' }
& $cmake --build "$root\build" --target llama --parallel 2 *> "$root\build.log"
if ($LASTEXITCODE -ne 0) { throw 'See build.log' }
```

## Stage and inspect the runtime

```powershell
$bin = "$root\build\bin"
$vendor = @{
    'cublas64_13.dll' = 'F1D500D0CD892F5B8C6B6CDBFFD82D0C55D5F5427215668E7CEB55AEECCC1B63'
    'cublasLt64_13.dll' = 'B592CD016D7673E9CB97716A22B27C4010EE635377A3BA28F37070A9BDB76A68'
    'cudart64_13.dll' = 'B00CA6F53699120DA815BF3E06E2E4285FAE2F201235B883DCBB50EEC51E2A2A'
}
foreach ($name in $vendor.Keys) {
    $file = "$runtime\$name"
    $sig = Get-AuthenticodeSignature -LiteralPath $file
    if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notmatch 'NVIDIA' -or
        (Get-FileHash -LiteralPath $file).Hash -ne $vendor[$name]) { throw "Wrong runtime $name" }
    Copy-Item -LiteralPath $file -Destination $bin
}
foreach ($dll in 'llama', 'ggml', 'ggml-base', 'ggml-cpu', 'ggml-cuda') {
    & dumpbin.exe /nologo /imports "$bin\$dll.dll" > "$root\$dll.dll.imports"
    if ($LASTEXITCODE -ne 0) { throw "Cannot inspect $dll" }
}
$exports = & dumpbin.exe /nologo /exports "$bin\llama.dll"
foreach ($symbol in 'llama_fyodor_abi', 'llama_fyodor_heads', 'llama_fyodor_companion_v1', 'llama_fyodor_split_stats') {
    if (-not ($exports -match "\b$symbol\b")) { throw "Missing $symbol" }
}
Get-ChildItem -LiteralPath $bin -Filter '*.dll' -File | Get-FileHash | Export-Csv "$root\dll-hashes.csv"
```

The build produces `build/bin/llama.dll`, `ggml.dll`, `ggml-base.dll`, `ggml-cpu.dll` and `ggml-cuda.dll`. Keep all five DLLs together with the three NVIDIA runtime DLLs. This procedure does not run a model or establish which execution path a subsequent inference request will select.
