@echo off
REM llama.cpp ggml-hip for gfx1151, HIP SDK 7.2. Quantized GGUF only (Q4_K_M, IQ4_NL, Q8_0).
setlocal
if "%HIP_PATH%"=="" set "HIP_PATH=C:\Program Files\AMD\ROCm\7.2"
set "ROCM_PATH=%HIP_PATH%"
set "PATH=%HIP_PATH%\bin;%PATH%"
if not exist "%HIP_PATH%\bin\hipcc.exe" (
  echo hipcc.exe not found under "%HIP_PATH%\bin" 1>&2
  exit /b 1
)
where cl.exe >nul 2>&1
if errorlevel 1 (
  echo cl.exe is not on PATH. Open the x64 Native Tools prompt first. 1>&2
  exit /b 1
)
cmake -S . -B build-hip -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 -DCMAKE_BUILD_TYPE=Release
if errorlevel 1 exit /b 1
cmake --build build-hip --config Release
exit /b %ERRORLEVEL%
