project('DeFreq', 'cpp',
  default_options : ['buildtype=release', 'b_ndebug=if-release', 'cpp_std=c++17'],
  meson_version : '>=0.64.0',
  version : '1.0.0'
)

sources = [
  'src/core/defreq.cpp',
  'src/core/fftw.cpp',
  'src/core/osd.cpp',
  'src/core/cpu.cpp',
  'src/core/kernels_c.cpp',
  'src/avs_plugin.cpp',
  'src/vs_plugin.cpp',
]

# Vendored AviSynth+ (3.7.5) and VapourSynth (API 4) headers.
incs = include_directories('include/avisynth', 'include/vapoursynth', 'src')

cxx = meson.get_compiler('cpp')
msvc = cxx.get_argument_syntax() == 'msvc'
# clang-cl takes MSVC options, but GCC-style instruction set flags, and contracts float math into FMA by default.
clang_cl = cxx.get_id() == 'clang-cl'

if msvc
  add_project_arguments('/D_CRT_SECURE_NO_WARNINGS', language : 'cpp')
  if clang_cl
    add_project_arguments('/clang:-ffp-contract=off', language : 'cpp')
  endif
else
  add_project_arguments('-Wall', '-Wextra', '-ffp-contract=off', language : 'cpp')
endif

# FFTW 3 single precision, linked statically: tools/build_fftw.py builds it into fftw/ (or -Dfftw_prefix=DIR).
fs = import('fs')
fftw_prefix = get_option('fftw_prefix')
fftw_inc = 'fftw/include'  # relative: meson refuses absolute paths into the source tree
if fftw_prefix == '' and fs.is_file('fftw/include/fftw3.h')
  fftw_prefix = meson.project_source_root() / 'fftw'
elif fftw_prefix != ''
  fftw_inc = fftw_prefix / 'include'
endif
if fftw_prefix != ''
  fftw_dep = declare_dependency(
    dependencies : cxx.find_library('fftw3f', dirs : [fftw_prefix / 'lib'], static : true),
    include_directories : include_directories(fftw_inc, is_system : true))
else
  fftw_dep = dependency('fftw3f', static : true)
endif
deps = [fftw_dep, cxx.find_library('m', required : false)]
link_args = []
if host_machine.system() == 'linux'
  link_args += '-Wl,--exclude-libs,ALL'  # keep FFTW's symbols out of the plugin's exports
endif

# SIMD kernels, each in its own library with its own instruction set flags; selected at runtime (cpu.cpp).
cpu = host_machine.cpu_family()
simd_libs = []
if cpu == 'x86_64'
  simd = {
    'sse41' : {'src' : 'src/core/kernels_sse41.cpp', 'msvc' : [], 'gcc' : ['-msse4.1']},
    'avx2' : {'src' : 'src/core/kernels_avx2.cpp', 'msvc' : ['/arch:AVX2'], 'gcc' : ['-mavx2', '-mf16c']},
  }
  foreach name, s : simd
    simd_libs += static_library('kernels_' + name, s['src'],
      include_directories : incs,
      cpp_args : (msvc and not clang_cl) ? s['msvc'] : s['gcc'],
      gnu_symbol_visibility : 'hidden',
      pic : true
    )
  endforeach
elif cpu == 'aarch64'
  sources += 'src/core/kernels_neon.cpp'
endif

if host_machine.system() == 'windows'
  windows = import('windows')
  sources += windows.compile_resources('src/defreq.rc', include_directories : incs)
endif

# VapourSynth only autoloads *.dylib on macOS, while Meson defaults to *.so for modules.
module_kwargs = {}
if host_machine.system() == 'darwin'
  module_kwargs += {'name_suffix' : 'dylib'}
endif

if get_option('python_package')
  # Same layout as the VapourSynth PyPI package autoloads from: site-packages/vapoursynth/plugins
  py = import('python').find_installation(pure : false)
  install_dir = join_paths(py.get_install_dir(), 'vapoursynth', 'plugins')
else
  install_dir = join_paths(get_option('prefix'), get_option('libdir'), 'vapoursynth')
endif

shared_module('DeFreq', sources,
  include_directories : incs,
  link_with : simd_libs,
  dependencies : deps,
  link_args : link_args,
  install : true,
  install_dir : install_dir,
  gnu_symbol_visibility : 'hidden',
  kwargs : module_kwargs
)

# Every SIMD tier against the C reference on random data (meson test); not part of wheel builds.
if not get_option('python_package')
  kernel_sources = ['test/kernel_test.cpp', 'src/core/cpu.cpp', 'src/core/kernels_c.cpp']
  if cpu == 'aarch64'
    kernel_sources += 'src/core/kernels_neon.cpp'
  endif
  kernel_test = executable('kernel_test', kernel_sources,
    include_directories : incs,
    link_with : simd_libs,
    install : false
  )
  test('kernels', kernel_test, timeout : 300)
endif
