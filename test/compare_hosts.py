#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""VapourSynth and AviSynth+ give the same output for the same y4m input (Windows; run with a VapourSynth Python
that has BestSource and numpy).

Usage: python -I compare_hosts.py --plugin build/DeFreq.dll --avs2yuv avs2yuv64.exe --avs-bestsource BestSource.dll
       [--vs-bestsource libbestsource.dll] [--work DIR] CLIP.y4m...
Each clip is used as it is (any y4m format: 8-16 bit, 4:2:0/4:2:2/4:4:4, mono).
"""
import argparse
import os
import subprocess
import sys

import numpy as np
import vapoursynth as vs

core = vs.core

CASES = [
    "measure=false",
    "plane=1, fx=9.7, fy=-9.7, dx=2.0, dy=2.0, sharp=5.0, measure=false",
    "show=1, info=true, fx2=25.0, fy2=14.0, measure=false",
    "show=2, measure=false",
    "cutx=50.0, cuty=80.0, fx2=25.0, fy2=14.0, sharp2=3.0, info=true, measure=false",
]


def fwd(p):
    return os.path.abspath(p).replace("\\", "/")


def vs_kwargs(args):
    kw = {}
    for item in args.split(","):
        k, v = [s.strip() for s in item.split("=")]
        kw[k] = 1 if v == "true" else 0 if v == "false" else (float(v) if "." in v else int(v))
    return kw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plugin", required=True)
    ap.add_argument("--avs2yuv", required=True)
    ap.add_argument("--avs-bestsource", required=True)
    ap.add_argument("--vs-bestsource", help="BestSource for VapourSynth, if it is not autoloaded")
    ap.add_argument("--work", default="compare_hosts_work")
    ap.add_argument("clips", nargs="+")
    a = ap.parse_args()
    core.std.LoadPlugin(fwd(a.plugin))
    if a.vs_bestsource:
        core.std.LoadPlugin(fwd(a.vs_bestsource))
    os.makedirs(a.work, exist_ok=True)
    bad = 0
    for clip in a.clips:
        src = core.bs.VideoSource(fwd(clip))
        for args in CASES:
            if "plane=1" in args and src.format.num_planes == 1:
                continue
            avs = os.path.join(a.work, "h.avs")
            with open(avs, "w") as f:
                f.write('LoadPlugin("%s")\nLoadPlugin("%s")\nBSVideoSource("%s")\nDeFreq(%s)\n'
                        % (fwd(a.avs_bestsource), fwd(a.plugin), fwd(clip), args))
            p = subprocess.run([a.avs2yuv, "-nstdr", "-raw", avs, "-o", "-"], capture_output=True)
            out = core.defreq.DeFreq(src, **vs_kwargs(args))
            parts = []
            for n in range(out.num_frames):
                fr = out.get_frame(n)
                parts += [np.ascontiguousarray(np.asarray(fr[pl])).tobytes() for pl in range(fr.format.num_planes)]
            same = p.returncode == 0 and b"".join(parts) == p.stdout
            print("%-5s %-28s %s" % ("same" if same else "DIFF", src.format.name, args))
            bad += not same
    print("%d differences" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
