# Run in a separate Windows PowerShell 5.1 process against the private, verified
# source tree and portable staging folder created by Setup.
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$Destination,
    [switch]$Portable
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Write-SetupStep([string]$Message) {
    [Console]::Out.WriteLine("FYODOR_STEP $Message")
}

function Get-BuildTool([string]$Name, [string]$Hint) {
    $command = Get-Command -Name $Name -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if (!$command) { throw "Cannot find $Name. $Hint" }
    return $command.Source
}

function Invoke-BuildTool([string]$Program, [string[]]$Arguments, [string]$Hint) {
    & $Program @Arguments
    if ($LASTEXITCODE) { throw "$Hint ($([IO.Path]::GetFileName($Program)) exited with $LASTEXITCODE.)" }
}

function Enable-MsvcTools {
    $hint = 'Install Visual Studio Build Tools with Desktop development with C++ and a Windows SDK.'
    if (!$env:VCINSTALLDIR -or !$env:LIB -or !$env:INCLUDE) {
        $finder = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
        if (![IO.File]::Exists($finder)) { throw $hint }
        $vs = & $finder -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if (!$vs -or ![IO.File]::Exists("$vs\VC\Auxiliary\Build\vcvars64.bat")) { throw $hint }
        Push-Location -LiteralPath "$vs\VC\Auxiliary\Build"
        try {
            # Use a fixed command, without interpolating user paths or evaluating
            # output as PowerShell. Keep unrelated environment values private.
            $lines = & "$env:SystemRoot\System32\cmd.exe" /d /c 'call vcvars64.bat >nul && set'
            if ($LASTEXITCODE) { throw $hint }
            foreach ($line in $lines) {
                if ($line -match '^(Path|INCLUDE|LIB|LIBPATH|VCINSTALLDIR|VCToolsInstallDir|WindowsSdkDir|WindowsSDKVersion|UniversalCRTSdkDir|UCRTVersion|VSINSTALLDIR|VisualStudioVersion|VSCMD_ARG_TGT_ARCH|VSCMD_ARG_HOST_ARCH)=(.*)$') {
                    [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process')
                }
            }
        } finally { Pop-Location }
    }
    foreach ($tool in 'cl.exe','link.exe','rc.exe') { $null = Get-BuildTool $tool $hint }
}

function Get-CpuFlags([string]$Compiler, [string]$Work, [bool]$Generic, [ref]$Description) {
    $Description.Value = 'generic x64'
    if ($Generic) { return '' }
    $probe = Join-Path $Work 'cpu.exe'
    @'
#include <stdio.h>
#if !defined(__x86_64__)
#error Fyodor requires an x64 compiler
#endif
static float x[1024], y[1024];
int main(int argc, char **argv) {
    (void)argv;
    for (int i = 0; i < 1024; ++i) x[i] = (float)i + argc;
    for (int i = 0; i < 1024; ++i) y[i] = x[i] * 2.0f;
    if (y[1023] != 2048.0f) return 1;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx512bw")) return 1;
    puts("AVX-512F/BW");
#elif defined(__AVX2__) && defined(__F16C__)
    if (!__builtin_cpu_supports("avx2")) return 1;
    puts("AVX2 + F16C");
#elif defined(__AVX__)
    if (!__builtin_cpu_supports("avx")) return 1;
    puts("AVX");
#else
    puts("x86-64");
#endif
    return 0;
}
'@ | Set-Content -LiteralPath "$Work\cpu.c" -Encoding Ascii
    & $Compiler '-std=c17' '-O2' '-Werror' '-march=native' '-ffp-contract=off' "$Work\cpu.c" '-o' $probe
    if (!$LASTEXITCODE -and [IO.File]::Exists($probe)) {
        $label = & $probe
        if (!$LASTEXITCODE -and $label) {
            $Description.Value = $label
            [Console]::Out.WriteLine("Local CPU probe passed ($label).")
            return '-march=native -ffp-contract=off'
        }
    }
    [Console]::Out.WriteLine('Native CPU probe failed. Using portable x64 flags and runtime CPU dispatch.')
    return ''
}

function Assert-X64Executable([string]$File) {
    if (![IO.File]::Exists($File)) { throw "The compiler did not produce $File." }
    $reader = [IO.BinaryReader]::new([IO.File]::OpenRead($File))
    try {
        if ($reader.BaseStream.Length -lt 64 -or $reader.ReadUInt16() -ne 0x5a4d) { throw "Invalid executable $File." }
        $reader.BaseStream.Position = 60
        $offset = $reader.ReadUInt32()
        if ($offset -gt $reader.BaseStream.Length - 26) { throw "Truncated executable $File." }
        $reader.BaseStream.Position = $offset
        if ($reader.ReadUInt32() -ne 0x4550 -or $reader.ReadUInt16() -ne 0x8664) {
            throw "Expected a Windows x64 executable at $File."
        }
    } finally { $reader.Dispose() }
}

try {
    Write-SetupStep 'Checking the Windows x64 build tools'
    $root = (Get-Item -LiteralPath "$PSScriptRoot\..\..").FullName
    $stage = (Get-Item -LiteralPath $Destination).FullName
    $names = @('fyodor','fyodor-backend','fyodor-plan','fyodor-tui','fyodor-bench','fyodor-train')
    $targets = @('fyodor-desktop.exe') + @($names | ForEach-Object { "backend\$_.exe" })
    foreach ($path in @($stage, "$stage\backend") + @($targets | ForEach-Object { "$stage\$_" })) {
        if (![IO.File]::Exists($path) -and ![IO.Directory]::Exists($path)) { throw "Incomplete portable staging folder. Missing $path." }
        if ([IO.File]::GetAttributes($path) -band [IO.FileAttributes]::ReparsePoint) { throw "Linked staging path rejected. Check $path." }
    }
    $toolHint = 'Add 64-bit w64devkit (MinGW GCC and mingw32-make) to PATH, then restart Setup.'
    $make = Get-BuildTool 'mingw32-make.exe' $toolHint
    $gcc = Join-Path (Split-Path -Parent $make) 'gcc.exe'
    if (![IO.File]::Exists($gcc)) { $gcc = Get-BuildTool 'gcc.exe' $toolHint }
    $gxx = Join-Path (Split-Path -Parent $gcc) 'g++.exe'
    if (![IO.File]::Exists($gxx)) { throw 'Install MinGW-w64 with g++ to compile Taffy.' }
    $null = Get-BuildTool 'git.exe' 'Install Git for Windows to build Taffy.'
    $machine = & $gcc -dumpmachine
    if ($LASTEXITCODE -or $machine -notmatch '^x86_64-.*mingw32$') { throw $toolHint }
    $cmake = Get-BuildTool 'cmake.exe' 'Install CMake 3.25 or newer and add it to PATH.'
    $cmakeVersion = & $cmake --version
    if ($LASTEXITCODE -or ($cmakeVersion -join ' ') -notmatch 'cmake version (\d+\.\d+)' -or [version]$Matches[1] -lt [version]'3.25') {
        throw 'Install CMake 3.25 or newer and restart Setup.'
    }
    $nodeHint = 'Install Node.js 22.12 or newer with npm and restart Setup.'
    $node = Get-BuildTool 'node.exe' $nodeHint
    $npm = Get-BuildTool 'npm.cmd' $nodeHint
    $nodeVersion = & $node -p 'process.versions.node'
    if ($LASTEXITCODE -or [version]$nodeVersion -lt [version]'22.12') { throw $nodeHint }
    $rustHint = 'Install stable Rust and Cargo for 64-bit Windows with rustup, then restart Setup.'
    $rust = Get-BuildTool 'rustc.exe' $rustHint
    $cargo = Get-BuildTool 'cargo.exe' $rustHint
    $rustVersion = & $rust -vV
    if ($LASTEXITCODE -or ($rustVersion -join ' ') -notmatch 'host: x86_64-pc-windows-(msvc|gnu)\b') { throw $rustHint }
    $msvc = $Matches[1] -eq 'msvc'
    $version = (Get-Content -LiteralPath "$root\frontend\package.json" -Raw | ConvertFrom-Json).version
    $build = Join-Path $root 'build'
    if (Test-Path -LiteralPath $build) { throw 'Use a freshly extracted source tree with no existing build folder.' }
    $native = Join-Path $build 'native'
    $env:TMP = $env:TEMP = [IO.Directory]::CreateDirectory("$build\tmp").FullName
    $env:CARGO_TARGET_DIR = "$build\target"
    if ($env:FYODOR_BUILD_CACHE) {
        if ($env:FYODOR_BUILD_CACHE -notmatch '^[a-zA-Z]:[\\/]') { throw 'FYODOR_BUILD_CACHE must be an absolute local directory.' }
        $env:CARGO_TARGET_DIR = [IO.Path]::GetFullPath($env:FYODOR_BUILD_CACHE)
    } else {
        $env:CARGO_HOME = "$build\cargo"
        $env:npm_config_cache = "$build\npm"
    }
    $env:CARGO_BUILD_JOBS = '2'
    $env:CARGO_BUILD_TARGET = $env:RUSTFLAGS = $env:CARGO_ENCODED_RUSTFLAGS = $null
    $env:CMAKE_TOOLCHAIN_FILE = $env:CMAKE_GENERATOR_PLATFORM = $env:CMAKE_GENERATOR_TOOLSET = $null
    $env:NODE_OPTIONS = $env:NYA_CUDA_BLAS_LIBRARY = $env:NYA_CUDA_CUTLASS_LIBRARY = $null
    if ($msvc) { Enable-MsvcTools }
    Set-Location -LiteralPath $build

    Write-SetupStep 'Detecting the CPU, NVIDIA GPU and CUDA build tools'
    $gpu = if ($env:FYODOR_TAFFY_GPU) { $env:FYODOR_TAFFY_GPU } else { 'auto' }
    if ($gpu -cnotin 'auto','cpu','cuda') { throw 'FYODOR_TAFFY_GPU must be auto, cpu or cuda.' }
    if ($gpu -ne 'cpu' -and !$msvc) {
        try { Enable-MsvcTools } catch {
            if ($gpu -eq 'cuda') { throw }
            [Console]::Out.WriteLine('CUDA needs MSVC. Taffy will use the CPU.')
            $gpu = 'cpu'
        }
    }
    $taffyBuilder = "$root\integration\llama\build_taffy.mjs"
    $probe = & $node $taffyBuilder --probe --gpu $gpu
    if ($LASTEXITCODE) { throw 'Taffy GPU detection failed.' }
    $device = $probe | ConvertFrom-Json
    if ($gpu -eq 'cuda' -and !$device.enabled) { throw $device.reason }
    $gpu = if ($device.enabled) { 'cuda' } else { 'cpu' }
    [Console]::Out.WriteLine("Taffy detection: $($device.reason)")
    if ($device.enabled) {
        $env:CUDA_PATH = $device.root
        $env:CUDACXX = $device.nvcc
        $env:Path = "$env:CUDA_PATH\bin;$env:CUDA_PATH\bin\x64;$env:Path"
    }
    $cpuLabel = ''
    $flags = Get-CpuFlags $gcc $build $Portable.IsPresent ([ref]$cpuLabel)
    $cuda = $env:NYA_CUDA_INCLUDE_DIR
    $nvrtc = $env:NYA_NVRTC_INCLUDE_DIR
    if (!$cuda -and $env:CUDA_PATH) { $cuda = "$env:CUDA_PATH\include" }
    if (!$nvrtc -and $env:CUDA_PATH) { $nvrtc = "$env:CUDA_PATH\include" }
    $withCuda = $cuda -and $nvrtc -and [IO.File]::Exists("$cuda\cuda.h") -and [IO.File]::Exists("$nvrtc\nvrtc.h")
    if ($withCuda) {
        $withCuda = Select-String -LiteralPath "$cuda\cuda.h" -Quiet -Pattern '^\s*#\s*define\s+CUDA_VERSION\s+1[23][0-9]{3}\b'
    }
    if (!$device.arch) { $withCuda = $false }
    if ($device.enabled -and !$withCuda) { throw 'Taffy CUDA split requires native CUDA 12 or 13 headers and NVRTC.' }
    $options = @('-S', $root, '-B', $native, '-G', 'MinGW Makefiles',
        "-DCMAKE_MAKE_PROGRAM=$make", "-DCMAKE_C_COMPILER=$gcc", "-DCMAKE_C_FLAGS=$flags",
        '-DCMAKE_BUILD_TYPE=Release', '-DBUILD_TESTING=OFF', '-DNYA_C_STANDARD=17',
        '-DNYA_ENABLE_COMPANIONS=ON', '-DNYA_ENABLE_VULKAN=OFF', '-DNYA_ENABLE_ROCM=OFF', '-DNYA_ENABLE_MLX=OFF')
    $env:NYA_CUDA_NVRTC = $null
    $env:FYODOR_DEFAULT_COMPUTE = 'cpu'
    $provider = 'CPU'
    if ($withCuda) {
        $env:NYA_CUDA_NVRTC = "$stage\backend\nvrtc64_130_0.dll"
        foreach ($file in @($env:NYA_CUDA_NVRTC, "$stage\backend\nvrtc-builtins64_131.dll", "$stage\backend\CUDA-LICENSE.txt", "$root\CUDA\CMakeLists.txt")) {
            if (![IO.File]::Exists($file)) { throw "Incomplete CUDA payload. Missing $file." }
        }
        $provider = 'CPU and CUDA'
        $options += @('-DNYA_ENABLE_CUDA=ON', "-DNYA_CUDA_INCLUDE_DIR:PATH=$cuda", "-DNYA_NVRTC_INCLUDE_DIR:PATH=$nvrtc")
    } else {
        $options += '-DNYA_ENABLE_CUDA=OFF'
        [Console]::Out.WriteLine('Building the CPU engine without native CUDA support.')
    }
    Write-SetupStep "Compiling the $provider engine and command-line tools ($cpuLabel)"
    Invoke-BuildTool $cmake $options 'CMake configuration failed. Check the MinGW and SDK paths.'
    Invoke-BuildTool $cmake (@('--build', $native, '--parallel', '2', '--target') + $names) 'Native compilation failed. Check the compiler diagnostics and available disk space.'

    $mode = if ($device.enabled) { "CPU and $($device.reason)" } else { 'CPU' }
    Write-SetupStep "Compiling Taffy ($mode)"
    $env:FYODOR_TAFFY_DIR = "$native\taffy"
    $previousPath = $env:Path
    $previousCC = $env:CC
    $previousCXX = $env:CXX
    try {
        $env:CC = $gcc
        $env:CXX = $gxx
        # cl.exe and the MSVC linker must take precedence over MinGW during nvcc.
        $env:Path = "$env:Path;$(Split-Path -Parent $gcc)"
        $argsTaffy = @($taffyBuilder, '--output', $env:FYODOR_TAFFY_DIR, '--jobs', '3', '--gpu', $gpu)
        if (!$flags) { $argsTaffy += '--portable' }
        Invoke-BuildTool $node $argsTaffy 'Taffy build failed. Check the compiler diagnostics. Set FYODOR_TAFFY_GPU=cpu to retry without CUDA.'
    } finally {
        $env:Path = $previousPath
        $env:CC = $previousCC
        $env:CXX = $previousCXX
    }
    Assert-X64Executable "$native\taffy\taffy.dll"
    $env:FYODOR_EXPECT_TAFFY_CUDA = if ($device.enabled) { '1' } else { '0' }
    $cudaFiles = @()
    if ($device.enabled) {
        $cudaFiles = @('taffy-cuda.dll') + @($device.runtime.PSObject.Properties.Name)
        foreach ($file in $cudaFiles) { Assert-X64Executable "$native\taffy\$file" }
    }
    Write-SetupStep 'Verifying the compiled Taffy libraries, native backend and trainer'
    foreach ($name in $names) { Assert-X64Executable "$native\$name.exe" }
    Invoke-BuildTool $node @("$root\scripts\release\smoke-backend.mjs", $native) 'The newly compiled backend or trainer failed its smoke test.'

    Write-SetupStep 'Installing the locked desktop dependencies'
    # Keep generated frontend resources and node_modules in this private build.
    foreach ($name in 'frontend','frontend\src-tauri','scripts','scripts\release','scripts\function_atlas') {
        $null = [IO.Directory]::CreateDirectory("$build\$name")
    }
    foreach ($name in 'app-icon.svg','index.html','package.json','package-lock.json','vite.config.js','public','scripts','src') {
        Copy-Item -LiteralPath "$root\frontend\$name" -Destination "$build\frontend" -Recurse
    }
    foreach ($name in 'build.rs','capabilities','Cargo.toml','Cargo.lock','icons','src','tauri.conf.json','tauri.windows.conf.json') {
        Copy-Item -LiteralPath "$root\frontend\src-tauri\$name" -Destination "$build\frontend\src-tauri" -Recurse
    }
    foreach ($name in 'package_resources.mjs','fyodor_agent.mjs','fyodor_desktop_tools.mjs','fyodor_desktop_win32.cs','Fyodor-Companion.ps1','neutrino_fyodor.mjs') {
        Copy-Item -LiteralPath "$root\scripts\$name" -Destination "$build\scripts"
    }
    Copy-Item -LiteralPath "$root\scripts\release\taffy-runtime.mjs" -Destination "$build\scripts\release"
    foreach ($name in 'atlas.js','template.html','snapshot.json.gz') {
        Copy-Item -LiteralPath "$root\scripts\function_atlas\$name" -Destination "$build\scripts\function_atlas"
    }
    Set-Location -LiteralPath "$build\frontend"
    Invoke-BuildTool $npm @('ci','--no-audit','--no-fund') 'npm ci failed. Check registry access and disk space.'

    Write-SetupStep 'Building the desktop assets and staging the new engine'
    $env:FYODOR_BACKEND_BIN = "$native\fyodor-backend.exe"
    $env:FYODOR_TRAIN_BIN = "$native\fyodor-train.exe"
    Invoke-BuildTool $npm @('run','prepare:sidecar') 'Failed to prepare the native sidecars.'
    if ($withCuda) {
        # The portable layout uses a dedicated SDK notice beside nvrtc*.dll.
        Copy-Item -LiteralPath "$stage\backend\CUDA-LICENSE.txt" -Destination "$build\frontend\src-tauri\resources\backend\CUDA-LICENSE.txt" -Force
    }
    Invoke-BuildTool $npm @('run','build') 'Vite failed to build the desktop interface.'
    Write-SetupStep 'Compiling the desktop with locked Rust dependencies'
    Set-Location -LiteralPath $build
    Invoke-BuildTool $cargo @('build','--locked','--release','--features','tauri/custom-protocol','--manifest-path','frontend/src-tauri/Cargo.toml') 'Cargo build failed. Check the Windows SDK, Rust version, registry access and disk space.'
    $desktop = Join-Path $env:CARGO_TARGET_DIR 'release\fyodor-desktop.exe'
    Assert-X64Executable $desktop
    if ([Diagnostics.FileVersionInfo]::GetVersionInfo($desktop).ProductVersion -ne $version) {
        throw "The desktop executable does not match Fyodor $version. Clear FYODOR_BUILD_CACHE and retry."
    }

    Write-SetupStep 'Staging the desktop, native tools and Taffy'
    # Setup owns this disposable folder. A failure causes the entire stage
    # to be discarded before it can touch an installed copy or its manifest.
    foreach ($name in $names) { [IO.File]::Copy("$native\$name.exe", "$stage\backend\$name.exe", $true) }
    # A portable payload can have a different CUDA version. Only retire
    # known CUDA files from Setup's verified, disposable staging directory.
    foreach ($file in @('taffy-cuda.dll','cudart64_12.dll','cublas64_12.dll','cublasLt64_12.dll','cudart64_13.dll','cublas64_13.dll','cublasLt64_13.dll')) {
        if ($file -notin $cudaFiles) { [IO.File]::Delete("$stage\backend\taffy\$file") }
    }
    foreach ($file in (@('taffy.dll') + $cudaFiles)) {
        [IO.File]::Copy("$native\taffy\$file", "$stage\backend\taffy\$file", $true)
    }
    [IO.File]::Copy($desktop, "$stage\fyodor-desktop.exe", $true)
} catch {
    $detail = $_.Exception.Message -replace '[\r\n]+',' '
    [Console]::Error.WriteLine("FYODOR_ERROR $detail")
    exit 1
}
