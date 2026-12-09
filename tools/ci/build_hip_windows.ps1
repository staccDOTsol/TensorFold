# Build TensorFold native-hip and llama.cpp GGML_HIP for gfx1151. CPU tests only; no weights are fetched.
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root
$Arch = if ($env:AMDGPU_TARGETS) { $env:AMDGPU_TARGETS } else { "gfx1151" }
$LlamaTag = if ($env:LLAMA_TAG) { $env:LLAMA_TAG } else { "b13095" }
$SccacheSha = "1a2b19e68170ce500784a9d252c2c63eeca37fe5649bccb6a6bc681072241a34"
$SccacheZip = Join-Path $env:RUNNER_TEMP "sccache.zip"
$SccacheDir = Join-Path $env:RUNNER_TEMP "sccache-bin"
New-Item -ItemType Directory -Force -Path $SccacheDir | Out-Null
Invoke-WebRequest -Uri "https://github.com/mozilla/sccache/releases/download/v0.21.0/sccache-v0.21.0-x86_64-pc-windows-msvc.zip" -OutFile $SccacheZip
$hash = (Get-FileHash $SccacheZip -Algorithm SHA256).Hash.ToLower()
if ($hash -ne $SccacheSha) { throw "sccache hash mismatch" }
Expand-Archive -Path $SccacheZip -DestinationPath $SccacheDir -Force
$sccache = Get-ChildItem -Path $SccacheDir -Filter sccache.exe -Recurse | Select-Object -First 1
if (-not $sccache) { throw "sccache.exe missing" }
$env:PATH = "$($sccache.DirectoryName);$env:PATH"
if (-not $env:SCCACHE_DIR) { $env:SCCACHE_DIR = Join-Path $env:RUNNER_TEMP "sccache" }
New-Item -ItemType Directory -Force -Path $env:SCCACHE_DIR | Out-Null
sccache --start-server
$env:CMAKE_C_COMPILER_LAUNCHER = "sccache"
$env:CMAKE_CXX_COMPILER_LAUNCHER = "sccache"
$env:CMAKE_HIP_COMPILER_LAUNCHER = "sccache"

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw "Visual Studio C++ tools not found" }
$vcvars = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
cmd /c "call `"$vcvars`" && set" | ForEach-Object {
    if ($_ -match "^([^=]+)=(.*)$") {
        Set-Item -Path "Env:$($Matches[1])" -Value $Matches[2]
    }
}

$hipcc = Get-ChildItem -Path "C:\Program Files\AMD" -Filter hipcc.exe -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $hipcc) { throw "hipcc.exe not found. Install HIP SDK 7.2 first." }
$env:HIP_PATH = Split-Path $hipcc.DirectoryName -Parent
$env:ROCM_PATH = $env:HIP_PATH
$env:PATH = "$($hipcc.DirectoryName);$env:PATH"
Write-Host "HIP_PATH=$($env:HIP_PATH) arch=$Arch"

New-Item -ItemType Directory -Force -Path "$Root\dist\windows\tensorfold" | Out-Null
zig build native-hip -Dhip=true "-Dhip-arch=$Arch" "-Dhipcc=$($hipcc.FullName)" -Doptimize=ReleaseFast
Copy-Item -Recurse -Force "$Root\zig-out\native-hip\bin\*" "$Root\dist\windows\tensorfold\"

$src = Join-Path $env:RUNNER_TEMP "llama.cpp"
if (Test-Path $src) { Remove-Item -Recurse -Force $src }
git clone --depth 1 --branch $LlamaTag https://github.com/ggml-org/llama.cpp $src
Push-Location $src
cmd /c "`"$Root\scripts\windows\build-llama-cpp-hip.bat`""
if ($LASTEXITCODE -ne 0) { throw "llama.cpp HIP build failed" }
Pop-Location
New-Item -ItemType Directory -Force -Path "$Root\dist\windows\llama" | Out-Null
Get-ChildItem -Path "$src\build-hip" -Recurse -Include ggml-hip.dll,llama-cli.exe,llama-server.exe,llama-quantize.exe,llama-bench.exe |
    Copy-Item -Destination "$Root\dist\windows\llama" -Force
$cli = Get-ChildItem "$Root\dist\windows\llama\llama-cli.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $cli) { throw "llama-cli.exe was not produced" }
& $cli.FullName --version
sccache --show-stats
zig build test-device
python -m unittest tools.backend.test_registry
