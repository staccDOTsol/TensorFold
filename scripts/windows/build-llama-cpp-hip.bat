@echo off
REM llama.cpp ggml-hip for gfx1151, HIP SDK 7.2. Quantized GGUF only (Q4_K_M, IQ4_NL, Q8_0).
REM llama.cpp reads GPU_TARGETS. Ninja and ROCm clang are required: cl.exe ignores --offload-arch.
setlocal
if "%HIP_PATH%"=="" set "HIP_PATH=C:\Program Files\AMD\ROCm\7.2"
if "%GPU_TARGETS%"=="" set "GPU_TARGETS=gfx1151"
if not exist "%HIP_PATH%\bin\hipcc.exe" (
  echo hipcc.exe not found under "%HIP_PATH%\bin" 1>&2
  exit /b 1
)
REM A space in the ROCm path is split by clang. Prefer the 8.3 name, else a junction.
for %%I in ("%HIP_PATH%") do set "HIP_PATH=%%~sI"
echo %HIP_PATH%| find " " >nul
if not errorlevel 1 (
  if not exist C:\rocm72\bin\hipcc.exe (
    if exist C:\rocm72 rmdir C:\rocm72
    mklink /J C:\rocm72 "%HIP_PATH%"
    if errorlevel 1 (
      echo could not make a space-free ROCm path 1>&2
      exit /b 1
    )
  )
  set "HIP_PATH=C:\rocm72"
)
set "ROCM_PATH=%HIP_PATH%"
set "PATH=%HIP_PATH%\bin;%PATH%"
if not exist "%HIP_PATH%\bin\clang.exe" (
  echo ROCm clang.exe not found under "%HIP_PATH%\bin" 1>&2
  exit /b 1
)
if not exist "%HIP_PATH%\bin\clang++.exe" (
  echo ROCm clang++.exe not found under "%HIP_PATH%\bin" 1>&2
  exit /b 1
)
where ninja.exe >nul 2>&1
if errorlevel 1 (
  echo ninja.exe is not on PATH 1>&2
  exit /b 1
)
if not "%HIP_HOST_COMPAT_FLAGS%"=="" (
  cmake -S . -B build-hip -G Ninja -DGGML_HIP=ON -DGPU_TARGETS=%GPU_TARGETS% -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=%HIP_PATH%\bin\clang.exe -DCMAKE_CXX_COMPILER=%HIP_PATH%\bin\clang++.exe -DCMAKE_CXX_FLAGS="-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -D__CLANG__CUDA_MATH_FORWARD_DECLARES_H__ -D__CLANG_HIP_CMATH_H__" -DCMAKE_HIP_FLAGS="-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -D__CLANG__CUDA_MATH_FORWARD_DECLARES_H__ -D__CLANG_HIP_CMATH_H__"
) else (
  cmake -S . -B build-hip -G Ninja -DGGML_HIP=ON -DGPU_TARGETS=%GPU_TARGETS% -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=%HIP_PATH%\bin\clang.exe -DCMAKE_CXX_COMPILER=%HIP_PATH%\bin\clang++.exe
)
if errorlevel 1 exit /b 1
cmake --build build-hip
if errorlevel 1 exit /b 1
dir /s /b build-hip\ggml-hip.dll >nul 2>&1
if errorlevel 1 (
  echo ggml-hip.dll was not produced 1>&2
  exit /b 1
)
exit /b 0
