# DeFreq — FFT interference frequency remover for AviSynth+ and VapourSynth

DeFreq removes periodic interference (stripes, moiré, hum bars, RF patterns) from video: it looks for sharp peaks in
up to four search windows of the 2D spectrum of one plane and lowers every bin above the window's background level.
Optionally a Butterworth low pass. Based on DeFreq 0.7 by A.G. Balakhnin aka Fizick (2004-2006) and the DeFreqPlus
64-bit port; one plugin binary serves both AviSynth+ and VapourSynth on Windows, Linux and macOS.

## Formats

| Host | Formats |
|---|---|
| AviSynth+ (3.7+) | Y, planar YUV/YUVA: 8, 10, 12, 14, 16 bit, 32 bit float |
| VapourSynth (API 4, R55+) | Gray, YUV: 8-16 bit, 16 bit (half) and 32 bit float |

Float luma 0..1 and chroma -0.5..0.5 are processed like 8 bit (same arithmetic, no clamping on output).
RGB and packed formats (YUY2) are not supported: convert to planar YUV first.

## Usage

```avs
# AviSynth+
DeFreq(fx=10, fy=-10, dx=1.5, dy=2, sharp=50)          # remove the peak around (10 %, -10 %)
DeFreq(fx=10, fy=-10, show=1, info=true)                 # find the frequencies: spectrum + peak list
DeFreq(plane=1, fx=12, fy=8, fx2=25, fy2=-14)            # U plane, two windows
```

```python
# VapourSynth
clip = core.defreq.DeFreq(clip, fx=10, fy=-10, dx=1.5, dy=2, sharp=50)
clip = core.defreq.DeFreq(clip, fx=10, fy=-10, show=1, info=1)
```

## Parameters

Names, defaults and ranges as in DeFreq 0.7.

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| fx | float | 10.0 | horizontal frequency of the 1st window centre, 0..100 (% of the Nyquist frequency) |
| fy | float | -10.0 | vertical frequency of the 1st window centre, -100..100 |
| dx, dy | float | 1.5, 2.0 | half width / half height of the window, 0..50 |
| sharp | float | 50.0 | cleaning starts when peak / background exceeds this |
| fx2..fx4, fy2..fy4 | float | 0 | further windows; a window is used when fx > 0 or fy != 0 |
| dx2..dx4, dy2..dy4, sharp2..sharp4 | float | 1.5, 2.0, 50.0 | sizes and thresholds of the further windows |
| cutx, cuty | float | 0 | Butterworth low pass cut-offs, 0..300 (% of Nyquist); used when both > 0 |
| plane | int | 0 | plane to process: 0 = Y, 1 = U, 2 = V |
| show | int | 0 | 0 = filter, 1 = show the spectrum, 2 = spectrum averaged over all frames requested so far |
| info | bool | false | print the peaks found (position, sharpness; upper case when cleaned) on the luma plane |
| measure | bool | true | FFTW_MEASURE planning (faster FFTs, slower start); ignored with show or info |
| opt | int | -1 | instruction set: -1 best, 0 C, 1 SSE4.1, 2 AVX2 (+F16C), 3 NEON; all give identical results |

Show mode: the left half is the log spectrum of the plane (top: positive vertical frequencies, bottom: negative) with
the search windows drawn in, the upper right quarter shows the stripes the window centres stand for, the other planes
are set to grey. Frequencies do not change with cropping, but do with resizing.

Every frame gets the properties `DeFreqPeakX`, `DeFreqPeakY` and `DeFreqSharp` (4 values each, 0 for unused windows;
AviSynth+ 3.7.1+).

Interlaced sources: `SeparateFields()` before DeFreq, `Weave()` after.

## FFTW

FFTW 3.3.10 (single precision, SSE2/AVX/AVX2 on x86-64, NEON on arm64) is linked statically into the plugin:
no FFTW library is needed next to the plugin or in the PATH, and it does not interfere with other plugins' FFTW.

## Differences from DeFreq 0.7

Checked sample by sample against the 0.7 x64 DLL (8 bit 4:2:0, all modes, odd sizes):

- Output samples are rounded instead of truncated, so filtered frames no longer lose up to 1 (0.7 made about a third
  of all samples 1 darker, also in unchanged areas). Everything else (peak search, window cleaning incl. its index
  rounding, low pass, show mode) is computed as in 0.7.
- `cutx`/`cuty` accept 0..300 as documented (0.7 rejected values above 200).
- Windows reaching fx + dx >= 100 stay inside the spectrum (0.7 read and wrote one bin past the row), the info text is
  clipped to the frame (0.7 wrapped it into the next rows and wrote past the plane on frames lower than ~180 lines),
  the test frequency of a window at fx = 100 stays inside the spectrum.
- YUY2 is gone; every planar YUV format, high bit depth and float are supported, plane 1/2 for all subsamplings.
- Thread-safe: AviSynth+ MT_NICE_FILTER (MT_SERIALIZED for show=2), VapourSynth fmParallel (fmUnordered for show=2).
  No `SetFilterMTMode` needed.
- With `measure=true` FFTW times several algorithms when the filter is created and may pick a different one in the
  next run; results can then differ by 1 in a few samples between runs (as in 0.7). `measure=false` is reproducible.

Compared with DeFreqPlus: the same filtering at every bit depth (cleaning works at high bit depth, no
`ConvertBits(8)` round trip needed), `measure` is honoured (DeFreqPlus always used FFTW_ESTIMATE: about half the
speed), info works at every bit depth, no FFTW DLL needed, no `SetFilterMTMode` needed. The built-in FFTW 3.3.10
rounds a few float results differently from the FFTW 3.3.5 DLL, so a few tenths of a percent of the samples can
differ by 1 from DeFreqPlus.

## Building

```
python tools/build_fftw.py # downloads FFTW 3.3.10 (SHA-256 checked), builds it static into fftw/
meson setup build
meson compile -C build
meson test -C build        # SIMD kernels against C
```

`tools/build_fftw.py` needs CMake + Ninja on Windows (MSVC environment; `CC=clang-cl` to use clang-cl) and
make + a C compiler on Linux/macOS. Another static FFTW: `-Dfftw_prefix=DIR`; without `fftw/` and without the option
meson asks pkg-config for a static `fftw3f`.

Windows: `build.bat` (builds `fftw/` on the first run; meson + ninja, clang-cl if found, else MSVC; static runtime).
macOS builds `libDeFreq.dylib`.
A VapourSynth wheel: `pip wheel .` (installs into `site-packages/vapoursynth/plugins`).

Tests: `test/test_defreq.py` (VapourSynth, all formats and instruction sets), `test/compare_hosts.py`
(VapourSynth = AviSynth+).

## License

GNU General Public License v2 or later, see `COPYING.txt`. The vendored AviSynth+ and VapourSynth headers keep their
own licenses (`include/`).

## Credits

- DeFreq: A.G. Balakhnin aka Fizick (2004-2006)
- DeFreqPlus 64-bit / high bit depth port: Kraz3yIvan
- FFTW: Matteo Frigo and Steven G. Johnson (http://www.fftw.org)
- Font (info): IT0051 by thejam79, YV12 mode by minamina
