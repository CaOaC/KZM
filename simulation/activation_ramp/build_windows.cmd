@echo off
setlocal
cd /d "%~dp0"
if not defined ZLIB_ROOT if defined CONDA_PREFIX set "ZLIB_ROOT=%CONDA_PREFIX%\Library"
if not exist "%ZLIB_ROOT%\lib\zlibstatic.lib" (
    echo Set ZLIB_ROOT to the directory containing include\zlib.h and lib\zlibstatic.lib.
    exit /b 1
)
if not defined CUDA_ARCH set "CUDA_ARCH=86"
if not defined VSCMD_VER call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
nvcc -std=c++17 -O3 -rdc=true -arch=sm_%CUDA_ARCH% -Xcompiler=/MD -Xlinker=/NODEFAULTLIB:LIBCMT -I"%ZLIB_ROOT%\include" main.cu Interract.cu Cell.cu Box.cu InputOutput.cu Particle.cu var.cu System.cu PullMethod.cu "%ZLIB_ROOT%\lib\zlibstatic.lib" -lcurand -o kickModel.exe
exit /b %errorlevel%
