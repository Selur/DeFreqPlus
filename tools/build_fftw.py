#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Builds FFTW 3.3.10 (single precision) as a static, position independent library for linking into DeFreq.

Usage: python tools/build_fftw.py [PREFIX]          (default: fftw/ in the repository)
Result: PREFIX/include/fftw3.h and PREFIX/lib/fftw3f.lib (Windows) or PREFIX/lib/libfftw3f.a.

- Windows: CMake + Ninja with the compiler of the active MSVC environment (CC, default cl; clang-cl works), SSE2/AVX/
  AVX2 codelets with runtime detection, static C runtime (/MT, as DeFreq's b_vscrt=mt). Without an MSVC environment
  the script runs itself again inside vcvars64.bat.
- Linux, macOS: configure + make, SSE2/AVX/AVX2 on x86-64, NEON on arm64; symbols hidden so the copy inside DeFreq
  cannot clash with another FFTW in the same process. MACOSX_DEPLOYMENT_TARGET is honoured.
"""
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request

VERSION = "3.3.10"
URL = "https://fftw.org/pub/fftw/fftw-%s.tar.gz" % VERSION
SHA256 = "56c932549852cddcfafdab3820b0200c7742675be92179e59e6215b340e26467"


def run(cmd, cwd=None, env=None):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def fetch(work):
    tgz = os.path.join(work, "fftw-%s.tar.gz" % VERSION)
    if not os.path.exists(tgz):
        print("downloading", URL, flush=True)
        with urllib.request.urlopen(URL, timeout=120) as r, open(tgz + ".part", "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(tgz + ".part", tgz)
    with open(tgz, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    if digest != SHA256:
        os.remove(tgz)
        sys.exit("fftw-%s.tar.gz: SHA-256 %s, expected %s" % (VERSION, digest, SHA256))
    src = os.path.join(work, "fftw-%s" % VERSION)
    if os.path.isdir(src):
        shutil.rmtree(src)
    with tarfile.open(tgz) as t:
        t.extractall(work, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(work)
    return src


def vcvars():
    vswhere = os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                           "Microsoft Visual Studio", "Installer", "vswhere.exe")
    vs = subprocess.run([vswhere, "-latest", "-products", "*", "-property", "installationPath"],
                        capture_output=True, text=True, check=True).stdout.strip()
    return os.path.join(vs, "VC", "Auxiliary", "Build", "vcvars64.bat")


def tool(name, module_attr):
    path = shutil.which(name)
    if path:
        return path
    try:  # pip packages cmake / ninja
        mod = __import__(name)
        cand = os.path.join(getattr(mod, module_attr), name + (".exe" if os.name == "nt" else ""))
        if os.path.exists(cand):
            return cand
    except ImportError:
        pass
    sys.exit("%s not found (pip install %s)" % (name, name))


def patch_cmake(src):
    """FFTW 3.3.10's CMakeLists passes /bigobj as a definition and every SIMD flag to every file (the whole library
    would need AVX2 + FMA). Give the AVX and AVX2 flags to their codelets only; the generic code stays SSE2."""
    path = os.path.join(src, "CMakeLists.txt")
    with open(path) as f:
        text = f.read()
    start = text.index("if (MSVC AND NOT (CMAKE_C_COMPILER_ID STREQUAL \"Intel\"))")
    end = text.index("if (HAVE_LIBM)")
    fixed = ('if (MSVC AND NOT (CMAKE_C_COMPILER_ID STREQUAL "Intel"))\n'
             '  target_compile_options (${fftw3_lib} PRIVATE /bigobj)\n'
             'endif ()\n'
             'if (HAVE_AVX)\n'
             '  set_source_files_properties (${fftw_dft_simd_avx_SOURCE} ${fftw_rdft_simd_avx_SOURCE}\n'
             '    PROPERTIES COMPILE_OPTIONS "${AVX_FLAG}")\n'
             'endif ()\n'
             'if (HAVE_AVX2)\n'
             '  set_source_files_properties (${fftw_dft_simd_avx2_SOURCE} ${fftw_rdft_simd_avx2_SOURCE}\n'
             '    PROPERTIES COMPILE_OPTIONS "${AVX2_FLAG};${FMA_FLAG}")\n'
             'endif ()\n')
    with open(path, "w") as f:
        f.write(text[:start] + fixed + text[end:])


def build_windows(src, prefix):
    patch_cmake(src)
    cmake, ninja = tool("cmake", "CMAKE_BIN_DIR"), tool("ninja", "BIN_DIR")
    cc = os.environ.get("CC", "cl")
    bld = os.path.join(src, "build")
    flags = "/MT /O2 /DNDEBUG"
    run([cmake, "-S", src, "-B", bld, "-G", "Ninja", "-DCMAKE_MAKE_PROGRAM=" + ninja, "-DCMAKE_C_COMPILER=" + cc,
         "-DCMAKE_CXX_COMPILER=" + cc,
         "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_C_FLAGS_RELEASE=" + flags, "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
         "-DCMAKE_INSTALL_PREFIX=" + prefix, "-DBUILD_SHARED_LIBS=OFF", "-DBUILD_TESTS=OFF", "-DENABLE_FLOAT=ON",
         "-DENABLE_THREADS=OFF", "-DENABLE_SSE=ON", "-DENABLE_SSE2=ON", "-DENABLE_AVX=ON", "-DENABLE_AVX2=ON"])
    run([cmake, "--build", bld])
    run([cmake, "--install", bld])


def build_unix(src, prefix):
    machine = platform.machine().lower()
    simd = ["--enable-neon"] if machine in ("arm64", "aarch64") else ["--enable-sse2", "--enable-avx", "--enable-avx2"]
    if sys.platform == "darwin" and machine == "arm64":
        simd.append("--enable-armv8-cntvct")  # cycle counter for FFTW_MEASURE
    env = dict(os.environ)
    env["CFLAGS"] = env.get("CFLAGS", "") + " -O3 -fvisibility=hidden"
    run(["./configure", "--prefix=" + prefix, "--enable-float", "--enable-static", "--disable-shared", "--with-pic",
         "--disable-fortran", "--disable-doc"] + simd, cwd=src, env=env)
    run(["make", "-j%d" % (os.cpu_count() or 2)], cwd=src, env=env)
    run(["make", "install"], cwd=src, env=env)


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    prefix = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, "fftw"))
    if os.name == "nt" and not os.environ.get("VCINSTALLDIR"):  # run again inside the MSVC environment
        bat = prefix + "-env.bat"
        with open(bat, "w") as f:
            f.write('@call "%s" >nul\n@"%s" "%s" "%s"\n' % (vcvars(), sys.executable, os.path.abspath(__file__), prefix))
        r = subprocess.run(["cmd", "/c", bat])
        os.remove(bat)
        sys.exit(r.returncode)
    work = prefix + "-build"
    os.makedirs(work, exist_ok=True)
    src = fetch(work)
    if os.name == "nt":
        build_windows(src, prefix)
    else:
        build_unix(src, prefix)
    shutil.rmtree(work, ignore_errors=True)
    print("FFTW %s installed to %s" % (VERSION, prefix))


if __name__ == "__main__":
    main()
