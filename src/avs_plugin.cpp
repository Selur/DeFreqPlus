// SPDX-License-Identifier: GPL-2.0-or-later
// AviSynth+ interface: DeFreq with the argument list of DeFreq 0.7 plus opt. Y and planar YUV(A), 8-16 bit integer
// and 32 bit float.
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

#include "avisynth.h"
#include "core/defreq.hpp"
#include "core/osd.hpp"
#include "params.hpp"
#include "version.hpp"

using namespace defreq;

namespace {

const char* const kSignature =
    "c[fx]f[fy]f[dx]f[dy]f[sharp]f[fx2]f[fy2]f[dx2]f[dy2]f[sharp2]f[fx3]f[fy3]f[dx3]f[dy3]f[sharp3]f"
    "[fx4]f[fy4]f[dx4]f[dy4]f[sharp4]f[cutx]f[cuty]f[plane]i[show]i[info]b[measure]b[opt]i";

const int kPlanes[3] = {PLANAR_Y, PLANAR_U, PLANAR_V};

class DeFreqAvs : public GenericVideoFilter {
 public:
  DeFreqAvs(PClip child, const Params& p, int planes, IScriptEnvironment* env)
      : GenericVideoFilter(child), p_(p), planes_(planes) {
    try {
      env->CheckVersion(9);
      has_v9_ = true;
    } catch (const AvisynthError&) {
      has_v9_ = false;
    }
    for (int i = 0; i < planes_; i++) {
      Format& f = fmt_[i];
      f.bits = vi.BitsPerComponent();
      f.fp = vi.BitsPerComponent() == 32;
      f.chroma = i > 0;
      f.width = i ? vi.width >> vi.GetPlaneWidthSubsampling(PLANAR_U) : vi.width;
      f.height = i ? vi.height >> vi.GetPlaneHeightSubsampling(PLANAR_U) : vi.height;
    }
    try {
      engine_ = std::make_unique<Engine>(p_, fmt_[p_.plane]);
    } catch (const std::exception& e) {
      env->ThrowError("%s", e.what());
    }
  }

  PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment* env) override {
    PVideoFrame src = child->GetFrame(n, env);
    bool writable = false;
    auto makeWritable = [&] {
      if (!writable) env->MakeWritable(&src);
      writable = true;
    };
    if (p_.show) {  // the other planes become neutral grey
      makeWritable();
      for (int i = 0; i < planes_; i++)
        if (i != p_.plane)
          Engine::fillNeutral(src->GetWritePtr(kPlanes[i]), src->GetPitch(kPlanes[i]), fmt_[i].width, fmt_[i].height,
                              fmt_[i]);
    }
    const int pl = kPlanes[p_.plane];
    Result r;
    try {
      r = engine_->process(src->GetReadPtr(pl), src->GetPitch(pl), [&](ptrdiff_t* stride) {
        makeWritable();
        *stride = src->GetPitch(pl);
        return src->GetWritePtr(pl);
      });
    } catch (const std::exception& e) {
      env->ThrowError("%s", e.what());
    }
    if (p_.info) {
      makeWritable();
      drawInfo(src->GetWritePtr(PLANAR_Y), src->GetPitch(PLANAR_Y), fmt_[0], p_, r);
    }
    if (has_v9_) {
      if (!writable) env->MakePropertyWritable(&src);
      AVSMap* props = env->getFramePropsRW(src);
      double x[4], y[4], s[4];
      for (int k = 0; k < 4; k++) {
        x[k] = r.peaks[k].fx;
        y[k] = r.peaks[k].fy;
        s[k] = r.peaks[k].sharp;
      }
      env->propSetFloatArray(props, "DeFreqPeakX", x, 4);
      env->propSetFloatArray(props, "DeFreqPeakY", y, 4);
      env->propSetFloatArray(props, "DeFreqSharp", s, 4);
    }
    return src;
  }

  int __stdcall SetCacheHints(int cachehints, int frame_range) override {
    (void)frame_range;
    if (cachehints == CACHE_GET_MTMODE) return p_.show == 2 ? MT_SERIALIZED : MT_NICE_FILTER;
    return 0;
  }

 private:
  Params p_;
  int planes_;
  Format fmt_[3];
  bool has_v9_ = false;
  std::unique_ptr<Engine> engine_;
};

// Named access to the positional AVSValue array, indexed by the signature.
class AvsArgs : public Args {
 public:
  explicit AvsArgs(const AVSValue& a) : a_(a) {}
  bool has(const char* name) const override {
    const int k = index(name);
    return k >= 0 && a_[k].Defined();
  }
  int i(const char* name, int def) const override { return has(name) ? a_[index(name)].AsInt() : def; }
  double f(const char* name, double def) const override { return has(name) ? a_[index(name)].AsFloat() : def; }
  bool b(const char* name, bool def) const override { return has(name) ? a_[index(name)].AsBool() : def; }

 private:
  static int index(const char* name) {
    int k = 0;
    for (const char* c = kSignature; *c; k++) {
      if (*c == '[') {
        const char* e = std::strchr(c, ']');
        if (size_t(e - c - 1) == std::strlen(name) && std::strncmp(c + 1, name, size_t(e - c - 1)) == 0) return k;
        c = e + 2;
      } else {
        c++;
      }
    }
    return -1;
  }
  const AVSValue& a_;
};

AVSValue __cdecl Create(AVSValue a, void*, IScriptEnvironment* env) {
  PClip child = a[0].AsClip();
  const VideoInfo& vi = child->GetVideoInfo();
  int planes = 0;
  if (vi.IsY())
    planes = 1;
  else if (vi.IsPlanar() && (vi.IsYUV() || vi.IsYUVA()))
    planes = 3;
  else
    env->ThrowError("DeFreq: planar YUV or Y input is required");
  Params p;
  try {
    p = buildParams(AvsArgs(a));
  } catch (const std::exception& e) {
    env->ThrowError("%s", e.what());
  }
  if (p.plane >= planes) env->ThrowError("DeFreq: plane %d needs a YUV clip", p.plane);
  return new DeFreqAvs(child, p, planes, env);
}

}  // namespace

#ifdef _WIN32
#define DEFREQ_AVS_EXPORT extern "C" __declspec(dllexport)
#else
#define DEFREQ_AVS_EXPORT extern "C" __attribute__((visibility("default")))
#endif

const AVS_Linkage* AVS_linkage = nullptr;

DEFREQ_AVS_EXPORT const char* __stdcall AvisynthPluginInit3(IScriptEnvironment* env, const AVS_Linkage* const vectors) {
  AVS_linkage = vectors;
  env->AddFunction("DeFreq", kSignature, Create, nullptr);
  return "DeFreq " DEFREQ_VERSION;
}
