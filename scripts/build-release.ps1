# Build portable llama-cli and llama-server binaries and pack them in a zip.
#
# Usage:
#   .\scripts\build-release.ps1 [-Cpu] [-Jobs N] [-CMakeArgs <extra cmake args>]
#
# -Cpu       : build without CUDA (LongHaul needs a GPU, so it does not work in this build)
# -Jobs      : number of parallel jobs (default: all cores)
# -CMakeArgs : extra cmake args, for example -CMakeArgs "-DCMAKE_CUDA_ARCHITECTURES=89-real"
#
# Windows (x64): CUDA backend, the CUDA runtime DLLs are copied into the zip.
# Needs Visual Studio 2022 with the C++ workload (MSVC, CMake, Ninja). It is found with vswhere when not run from a Developer PowerShell.
#
# Output: build-release-<backend>\llama-<commit>-bin-win-<backend>-x64.zip

param(
    [switch]$Cpu,
    [int]$Jobs = [Environment]::ProcessorCount,
    [string[]]$CMakeArgs = @()
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir = Split-Path -Parent $ScriptDir

if ($env:PROCESSOR_ARCHITECTURE -ne "AMD64") {
    Write-Error "Windows builds need x64, got $env:PROCESSOR_ARCHITECTURE"
    exit 1
}

# nvcc needs cl.exe as host compiler, load the MSVC environment
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $VsWhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $VsWhere)) {
        Write-Error "cl.exe and vswhere.exe not found, install Visual Studio 2022 with the C++ workload"
        exit 1
    }
    $VsPath = & $VsWhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $VsPath) {
        Write-Error "no Visual Studio with the MSVC x64 tools found"
        exit 1
    }
    $VcVars = Join-Path $VsPath "VC\Auxiliary\Build\vcvars64.bat"
    Write-Host "loading MSVC environment: $VcVars"
    cmd /c "`"$VcVars`" >nul && set" | ForEach-Object {
        if ($_ -match '^([^=]+)=(.*)$') {
            Set-Item -Path "env:$($Matches[1])" -Value $Matches[2]
        }
    }
}

foreach ($Tool in @("cl.exe", "cmake", "ninja")) {
    if (-not (Get-Command $Tool -ErrorAction SilentlyContinue)) {
        Write-Error "$Tool not found"
        exit 1
    }
}

# one CPU backend per instruction set, picked at runtime
$ConfigArgs = @(
    "-G", "Ninja",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DCMAKE_C_COMPILER=cl",
    "-DCMAKE_CXX_COMPILER=cl",
    "-DGGML_NATIVE=OFF",
    "-DGGML_BACKEND_DL=ON",
    "-DGGML_CPU_ALL_VARIANTS=ON",
    "-DLLAMA_BUILD_BORINGSSL=ON",
    "-DLLAMA_BUILD_TESTS=OFF",
    "-DLLAMA_BUILD_EXAMPLES=OFF",
    "-DLLAMA_BUILD_TOOLS=ON",
    "-DLLAMA_BUILD_SERVER=ON",
    "-DLLAMA_BUILD_APP=OFF"
)

if ($Cpu) {
    $Backend = "cpu"
    $ConfigArgs += "-DGGML_CUDA=OFF"
} else {
    $Backend = "cuda"
    $Nvcc = Get-Command nvcc.exe -ErrorAction SilentlyContinue
    if ($Nvcc) {
        $NvccPath = $Nvcc.Source
    } elseif ($env:CUDA_PATH -and (Test-Path (Join-Path $env:CUDA_PATH "bin\nvcc.exe"))) {
        $NvccPath = Join-Path $env:CUDA_PATH "bin\nvcc.exe"
    } else {
        Write-Error "nvcc.exe not found, install the CUDA toolkit or pass -Cpu"
        exit 1
    }
    $ConfigArgs += "-DGGML_CUDA=ON"
    $ConfigArgs += "-DCMAKE_CUDA_COMPILER=$($NvccPath -replace '\\', '/')"
}

$Commit = "unknown"
try {
    $Rev = git -C $RootDir rev-parse --short HEAD
    if ($LASTEXITCODE -eq 0 -and $Rev) { $Commit = $Rev }
} catch {}

$BuildDir = Join-Path $RootDir "build-release-$Backend"
$PkgName = "llama-$Commit-bin-win-$Backend-x64"
$PkgDir = Join-Path $BuildDir $PkgName
$Archive = Join-Path $BuildDir "$PkgName.zip"
$BinDir = Join-Path $BuildDir "bin"

Write-Host "target   : win-$Backend-x64"
Write-Host "build dir: $BuildDir"
Write-Host "archive  : $Archive"
Write-Host "jobs     : $Jobs"
Write-Host ""

cmake --fresh -S $RootDir -B $BuildDir @ConfigArgs @CMakeArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# drop outputs of earlier builds, so only files of this build go in the zip
if (Test-Path $BinDir) { Remove-Item $BinDir -Recurse -Force }
New-Item -ItemType Directory -Path $BinDir | Out-Null

cmake --build $BuildDir --config Release --target llama-cli llama-server -j $Jobs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (Test-Path $PkgDir) { Remove-Item $PkgDir -Recurse -Force }
if (Test-Path $Archive) { Remove-Item $Archive -Force }
New-Item -ItemType Directory -Path $PkgDir | Out-Null

Copy-Item (Join-Path $BinDir "llama-cli.exe"), (Join-Path $BinDir "llama-server.exe") $PkgDir
Copy-Item (Join-Path $BinDir "*.dll") $PkgDir
Copy-Item (Join-Path $RootDir "LICENSE") $PkgDir

if ($Backend -eq "cuda") {
    # the CUDA runtime is not part of the driver, ship it next to ggml-cuda.dll
    # CUDA 13 moved the DLLs from bin to bin\x64, so search below bin
    $CudaBin = Split-Path -Parent $NvccPath
    foreach ($Pattern in @("cudart64_*.dll", "cublas64_*.dll", "cublasLt64_*.dll")) {
        $Dlls = @(Get-ChildItem -Path $CudaBin -Recurse -Filter $Pattern)
        if ($Dlls.Count -eq 0) {
            Write-Error "$Pattern not found below $CudaBin"
            exit 1
        }
        $Dlls | ForEach-Object { Copy-Item $_.FullName $PkgDir }
    }
}

Write-Host ""
Write-Host "checking that the packaged binaries load..."
& (Join-Path $PkgDir "llama-cli.exe") --version
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& (Join-Path $PkgDir "llama-server.exe") --version
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Compress-Archive -Path $PkgDir -DestinationPath $Archive

Write-Host ""
Write-Host "package: $Archive"
