@echo off
REM llama.cpp ggml-hip for gfx1151, HIP SDK 7.2. Quantized GGUF only.
setlocal
if "%HIP_PATH%"=="" set "HIP_PATH=C:\Program Files\AMD\ROCm\7.2"
for %%I in ("%HIP_PATH%") do set "HIP_SHORT=%%~sI"
if not "%HIP_SHORT%"=="" set "HIP_PATH=%HIP_SHORT%"
set "ROCM_PATH=%HIP_PATH%"
set "PATH=%HIP_PATH%\bin;%PATH%"
if not exist "%HIP_PATH%\bin\hipcc.exe" (
  echo hipcc.exe not found under "%HIP_PATH%\bin" 1>&2
  exit /b 1
)
if not exist "%HIP_PATH%\bin\clang++.exe" (
  echo clang++.exe not found under "%HIP_PATH%\bin" 1>&2
  exit /b 1
)
cmake -S . -B build-hip -G Ninja -DGGML_HIP=ON -DGPU_TARGETS=gfx1151 -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER="%HIP_PATH%\bin\clang.exe" -DCMAKE_CXX_COMPILER="%HIP_PATH%\bin\clang++.exe"
if errorlevel 1 exit /b 1
cmake --build build-hip
if errorlevel 1 exit /b 1
if exist build-hip\bin\ggml-hip.dll exit /b 0
if exist build-hip\ggml-hip.dll exit /b 0
echo ggml-hip.dll was not produced 1>&2
exit /b 1
