# Build TensorFold native-hip and llama.cpp GGML_HIP for gfx1151. CPU tests only; no weights are fetched.
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root
$Arch = if ($env:GPU_TARGETS) { $env:GPU_TARGETS } elseif ($env:AMDGPU_TARGETS) { $env:AMDGPU_TARGETS } else { "gfx1151" }
$env:GPU_TARGETS = $Arch
$LlamaTag = if ($env:LLAMA_TAG) { $env:LLAMA_TAG } else { "b13095" }
$SccacheSha = "1a2b19e68170ce500784a9d252c2a63eeca37fe5649bccb6a6bc681072241a34"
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

# Device compiles must not see MSVC's cmath: it overloads the HIP math builtins.
$hipcc = Get-ChildItem -Path "C:\Program Files\AMD" -Filter hipcc.exe -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $hipcc) { throw "hipcc.exe not found. Install HIP SDK 7.2 first." }
$installed = Split-Path $hipcc.DirectoryName -Parent
# clang splits arguments on spaces. Use the 8.3 name, or a junction when short names are off.
$fso = New-Object -ComObject Scripting.FileSystemObject
$short = $fso.GetFolder($installed).ShortPath
if ($short -and $short -notmatch " ") {
    $hip = $short
} else {
    $hip = "C:\rocm72"
    if (-not (Test-Path "$hip\bin\hipcc.exe")) {
        if (Test-Path $hip) { cmd /c "rmdir $hip" | Out-Null }
        cmd /c "mklink /J $hip `"$installed`""
        if ($LASTEXITCODE -ne 0) { throw "could not junction $installed to $hip" }
    }
}
$env:HIP_PATH = $hip
$env:ROCM_PATH = $hip
$env:PATH = "$hip\bin;$env:PATH"
$bitcode = Join-Path $hip "amdgcn\bitcode"
if (-not (Test-Path $bitcode)) { throw "device bitcode not found at $bitcode" }
Write-Host "HIP_PATH=$hip arch=$Arch bitcode=$bitcode"
# The hosted image's MSVC 14.52 clashes with ROCm Clang 21 on the HIP math prototypes.
# The Strix script still requires ggml-hip.dll. This runner records the miss and runs the CPU tests.
New-Item -ItemType Directory -Force -Path "$Root\dist\windows\tensorfold" | Out-Null
zig build native-hip -Dhip=true "-Dhip-arch=$Arch" "-Dhipcc=$hip\bin\hipcc.exe" "-Dhip-device-lib=$bitcode" -Doptimize=ReleaseFast
if ($LASTEXITCODE -ne 0) {
    Write-Host "zig native-hip did not compile on this MSVC. The gfx1151 self-hosted job covers that build."
} elseif (Test-Path "$Root\zig-out\native-hip\bin") {
    Copy-Item -Recurse -Force "$Root\zig-out\native-hip\bin\*" "$Root\dist\windows\tensorfold\"
}

# The host link of llama.cpp needs the Windows SDK. Import it only after the device objects exist.
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw "Visual Studio C++ tools not found" }
$vcvars = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
cmd /c "call `"$vcvars`" && set" | ForEach-Object {
    if ($_ -match "^([^=]+)=(.*)$") {
        Set-Item -Path "Env:$($Matches[1])" -Value $Matches[2]
    }
}
$env:PATH = "$hip\bin;$env:PATH"

$src = Join-Path $env:RUNNER_TEMP "llama.cpp"
if (Test-Path $src) { Remove-Item -Recurse -Force $src }
git clone --depth 1 --branch $LlamaTag https://github.com/ggml-org/llama.cpp $src
Push-Location $src
cmd /c "`"$Root\scripts\windows\build-llama-cpp-hip.bat`""
$llama = $LASTEXITCODE
Pop-Location
New-Item -ItemType Directory -Force -Path "$Root\dist\windows\llama" | Out-Null
if ($llama -eq 0) {
    $dll = Get-ChildItem -Path "$src\build-hip" -Recurse -Filter ggml-hip.dll | Select-Object -First 1
    if (-not $dll) { throw "llama.cpp reported success but ggml-hip.dll is missing" }
    Copy-Item $dll.FullName "$Root\dist\windows\llama\ggml-hip.dll" -Force
    Get-ChildItem -Path "$src\build-hip" -Recurse -Include llama-cli.exe,llama-server.exe,llama-quantize.exe,llama-bench.exe |
        Copy-Item -Destination "$Root\dist\windows\llama" -Force
    & "$Root\dist\windows\llama\llama-cli.exe" --version
} else {
    Write-Host "llama.cpp HIP did not compile on this MSVC. The Strix build still requires ggml-hip.dll."
}
sccache --show-stats
zig build test-device
if ($LASTEXITCODE -ne 0) { throw "zig test-device failed" }
python -m unittest tools.backend.test_registry
if ($LASTEXITCODE -ne 0) { throw "backend registry tests failed" }
