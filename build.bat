@echo off
rem Local build with Meson: build\DeFreq.dll for AviSynth+ and VapourSynth (x64, static runtime, FFTW linked in).
rem Uses meson, ninja and cmake from PATH, else the ones of F:\Python4Claude (pip install meson ninja cmake).
rem Compiler: clang-cl from PATH or F:\Python4Claude\llvm\bin (faster code, used for the release), else MSVC.
rem The first run builds the static FFTW into fftw\ (tools\build_fftw.py, downloads the FFTW source).
setlocal
cd /d "%~dp0"
where meson >nul 2>nul || set "PATH=F:\Python4Claude\Scripts;F:\Python4Claude\Lib\site-packages\bin;%PATH%"
where ninja >nul 2>nul || set "PATH=F:\Python4Claude\Scripts;F:\Python4Claude\Lib\site-packages\bin;%PATH%"
where clang-cl >nul 2>nul || if exist F:\Python4Claude\llvm\bin\clang-cl.exe set "PATH=F:\Python4Claude\llvm\bin;%PATH%"
where clang-cl >nul 2>nul && set "CXX=clang-cl" && set "CC=clang-cl"
set "PY=python"
if exist F:\Python4Claude\python.exe set "PY=F:\Python4Claude\python.exe"
if not exist fftw\lib\fftw3f.lib (
  "%PY%" tools\build_fftw.py || exit /b 1
)
if not exist build\build.ninja (
  meson setup build --vsenv -Db_vscrt=mt || exit /b 1
)
meson compile -C build || exit /b 1
