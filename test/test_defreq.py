#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""VapourSynth test of DeFreq: every format, every instruction set, interference removal, show/info, properties.

Usage: python test_defreq.py [PLUGIN]
Without PLUGIN the plugin installed with the wheel (site-packages/vapoursynth/plugins) is used.
FFT results depend on the FFTW build, so the checks use tolerances, not digests; the instruction sets must agree
exactly (measure=False gives the same plan to every instance).
"""
import argparse
import os
import sys

import numpy as np
import vapoursynth as vs

core = vs.core
W, H = 320, 240
WAVE = (16, -12, 6.0)    # cycles per width/height, amplitude (8-bit units); defaults fx=10, fy=-10 cover it
WAVE_C = (8, 6, 20.0)    # chroma wave (4:2:0 chroma: 160x120) at fx=10, fy=10; scaled by 0.3 below

failures = []


def check(ok, what):
    print(("ok    " if ok else "FAIL  ") + what)
    if not ok:
        failures.append(what)


def image(h, w, wave, seed, phase):
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 1, (h // 8 + 2, w // 8 + 2))
    base = np.kron(base, np.ones((8, 8)))[:h, :w] * 18 + 110  # blocky texture, broadband spectrum
    y, x = np.mgrid[0:h, 0:w]
    kx, ky, amp = wave
    return np.clip(base + amp * np.sin(2 * np.pi * (kx * x / w + ky * y / h) + phase), 0, 255)


def source(fmt, frames=4):
    """Clip of the format with WAVE in luma and WAVE_C in the first chroma plane (values in 8-bit units)."""
    clip = core.std.BlankClip(width=W, height=H, format=fmt, length=frames)


    def fill(n, f):
        out = f.copy()
        fm = clip.format
        for p in range(fm.num_planes):
            a = np.asarray(out[p])
            h, w = a.shape
            wave = WAVE if p == 0 else (WAVE_C if p == 1 else (0, 0, 0.0))
            v = image(h, w, wave, 10 * n + p, 0.4 * n) if p == 0 else image(h, w, wave, 10 * n + p, 0.3 * n) * 0.3 + 90
            if fm.sample_type == vs.FLOAT:
                v = v / 255.0 - (0.5 if p else 0.0)
            else:
                v = np.rint(v * ((1 << fm.bits_per_sample) - 1) / 255.0)
            a[...] = v.astype(a.dtype)
        return out

    return core.std.ModifyFrame(clip, clip, fill)


def plane8(frame, p):
    a = np.asarray(frame[p]).astype(np.float64)
    f = frame.format
    if f.sample_type == vs.FLOAT:
        return (a + (0.5 if p else 0.0)) * 255.0
    return a * 255.0 / ((1 << f.bits_per_sample) - 1)


def amplitude(a, kx, ky):
    F = np.fft.rfft2(a)
    return 2 * abs(F[ky % a.shape[0], kx]) / a.size


def frames(clip):
    return [clip.get_frame(i) for i in range(clip.num_frames)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plugin", nargs="?")
    a = ap.parse_args()
    if a.plugin:
        core.std.LoadPlugin(os.path.abspath(a.plugin))
    print(core.defreq.DeFreq.__signature__ if hasattr(core.defreq.DeFreq, "__signature__") else "defreq loaded")

    opts = []
    for opt in (0, 1, 2, 3):
        try:
            core.defreq.DeFreq(core.std.BlankClip(format=vs.GRAY8, width=16, height=16), opt=opt)
            opts.append(opt)
        except vs.Error:
            pass
    print("instruction sets:", opts)

    fmts = [vs.GRAY8, vs.YUV420P8, vs.YUV420P10, vs.YUV422P12, vs.YUV444P14, vs.YUV420P16, vs.GRAYS, vs.YUV444PS,
            vs.GRAYH, vs.YUV420PH]
    for fmt in fmts:
        src = source(fmt)
        name = src.format.name
        sf = frames(src)
        # luma wave removed, the rest untouched
        out = core.defreq.DeFreq(src, measure=False)
        of = frames(out)
        before = np.mean([amplitude(plane8(f, 0), WAVE[0], WAVE[1]) for f in sf])
        after = np.mean([amplitude(plane8(f, 0), WAVE[0], WAVE[1]) for f in of])
        check(after < before / 10, "%s: luma wave %.2f -> %.3f" % (name, before, after))
        if src.format.num_planes > 1:
            same = all(np.array_equal(np.asarray(x[p]), np.asarray(y[p])) for x, y in zip(sf, of) for p in (1, 2))
            check(same, "%s: chroma planes untouched" % name)
        props = dict(of[0].props)
        check(all(k in props and len(props[k]) == 4 for k in ("DeFreqPeakX", "DeFreqPeakY", "DeFreqSharp"))
              and props["DeFreqSharp"][0] > 50, "%s: peak properties %s" % (name, list(props.get("DeFreqSharp", []))))
        # chroma wave on plane 1
        if src.format.num_planes > 1 and src.format.subsampling_w == 1 and src.format.subsampling_h == 1:
            oc = frames(core.defreq.DeFreq(src, plane=1, fx=10, fy=10, measure=False))
            b = np.mean([amplitude(plane8(f, 1), WAVE_C[0], WAVE_C[1]) for f in sf])
            c = np.mean([amplitude(plane8(f, 1), WAVE_C[0], WAVE_C[1]) for f in oc])
            check(c < b / 5, "%s: chroma wave %.2f -> %.3f" % (name, b, c))
        # nothing above sharp: the frames come back unchanged
        un = frames(core.defreq.DeFreq(src, sharp=1e9, measure=False))
        check(all(np.array_equal(np.asarray(x[p]), np.asarray(y[p])) for x, y in zip(sf, un)
                  for p in range(src.format.num_planes)), "%s: unchanged below sharp" % name)
        # every instruction set gives the same output (work, low pass, show, info)
        for args in (dict(), dict(cutx=60.0, cuty=40.0, fx2=30.0, fy2=20.0, sharp2=2.0), dict(show=1), dict(info=1)):
            ref = frames(core.defreq.DeFreq(src, measure=False, opt=0, **args))
            for opt in opts[1:]:
                got = frames(core.defreq.DeFreq(src, measure=False, opt=opt, **args))
                eq = all(np.array_equal(np.asarray(x[p]), np.asarray(y[p])) for x, y in zip(ref, got)
                         for p in range(src.format.num_planes))
                check(eq, "%s: opt=%d == opt=0 %s" % (name, opt, args))
        # show: the other planes neutral; show=2 runs
        sh = frames(core.defreq.DeFreq(src, show=1, measure=False))
        if src.format.num_planes > 1:
            neutral = 0.0 if src.format.sample_type == vs.FLOAT else (1 << (src.format.bits_per_sample - 1))
            check(all(np.all(np.asarray(f[p]) == neutral) for f in sh for p in (1, 2)), "%s: show, chroma neutral" % name)
        frames(core.defreq.DeFreq(src, show=2, measure=False))

    def err(fn, what):
        try:
            fn().get_frame(0)
        except vs.Error as e:
            check("DeFreq" in str(e), "%s rejected: %s" % (what, e))
            return
        check(False, "%s accepted" % what)

    err(lambda: core.defreq.DeFreq(core.std.BlankClip(format=vs.RGB24)), "RGB")
    err(lambda: core.defreq.DeFreq(core.std.BlankClip(format=vs.GRAY8), plane=1), "plane=1 on Gray")
    err(lambda: core.defreq.DeFreq(core.std.BlankClip(format=vs.YUV420P8), fx=200), "fx=200")
    err(lambda: core.defreq.DeFreq(core.std.BlankClip(format=vs.YUV420P8), opt=7), "opt=7")
    # tiny planes
    for w, h in ((1, 1), (2, 1), (1, 7), (5, 3)):
        frames(core.defreq.DeFreq(core.std.BlankClip(format=vs.GRAY16, width=w, height=h, length=1), sharp=0))
    check(True, "tiny planes")

    print("%d failures" % len(failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
