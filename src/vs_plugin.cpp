// SPDX-License-Identifier: GPL-2.0-or-later
// VapourSynth (API 4) interface: defreq.DeFreq with the parameters of the AviSynth+ function. Gray and YUV, 8-16 bit
// integer, 16 bit (half) and 32 bit float.
#include <memory>
#include <stdexcept>
#include <string>

#include "VSHelper4.h"
#include "VapourSynth4.h"
#include "core/defreq.hpp"
#include "core/osd.hpp"
#include "params.hpp"
#include "version.hpp"

using namespace defreq;

namespace {

struct FilterData {
  VSNode* node = nullptr;
  VSVideoInfo vi;
  Params p;
  int planes = 0;
  Format fmt[3];
  std::unique_ptr<Engine> engine;
};

class VsArgs : public Args {
 public:
  VsArgs(const VSMap* in, const VSAPI* vsapi) : in_(in), vsapi_(vsapi) {}
  bool has(const char* name) const override { return vsapi_->mapNumElements(in_, name) > 0; }
  int i(const char* name, int def) const override {
    return has(name) ? int(vsapi_->mapGetInt(in_, name, 0, nullptr)) : def;
  }
  double f(const char* name, double def) const override {
    return has(name) ? vsapi_->mapGetFloat(in_, name, 0, nullptr) : def;
  }
  bool b(const char* name, bool def) const override {
    return has(name) ? vsapi_->mapGetInt(in_, name, 0, nullptr) != 0 : def;
  }

 private:
  const VSMap* in_;
  const VSAPI* vsapi_;
};

const VSFrame* VS_CC getFrame(int n, int reason, void* instance, void**, VSFrameContext* ctx, VSCore* core,
                              const VSAPI* vsapi) {
  auto* d = static_cast<FilterData*>(instance);
  if (reason == arInitial) {
    vsapi->requestFrameFilter(n, d->node, ctx);
    return nullptr;
  }
  if (reason != arAllFramesReady) return nullptr;

  const VSFrame* src = vsapi->getFrameFilter(n, d->node, ctx);
  VSFrame* dst = nullptr;
  const int pl = d->p.plane;
  if (d->p.show) {  // the other planes become neutral grey
    dst = vsapi->copyFrame(src, core);
    for (int i = 0; i < d->planes; i++)
      if (i != pl)
        Engine::fillNeutral(vsapi->getWritePtr(dst, i), vsapi->getStride(dst, i), d->fmt[i].width, d->fmt[i].height,
                            d->fmt[i]);
  }
  Result r;
  try {
    r = d->engine->process(vsapi->getReadPtr(src, pl), vsapi->getStride(src, pl), [&](ptrdiff_t* stride) {
      if (!dst) {
        // The whole plane is rewritten: the other planes are taken over from the source.
        const VSFrame* srcs[3] = {src, src, src};
        const int planes[3] = {0, 1, 2};
        srcs[pl] = nullptr;
        dst = vsapi->newVideoFrame2(&d->vi.format, d->vi.width, d->vi.height, srcs, planes, src, core);
      }
      *stride = vsapi->getStride(dst, pl);
      return vsapi->getWritePtr(dst, pl);
    });
  } catch (const std::exception& e) {
    vsapi->setFilterError(e.what(), ctx);
    vsapi->freeFrame(dst);
    vsapi->freeFrame(src);
    return nullptr;
  }
  if (!dst) dst = vsapi->copyFrame(src, core);  // planes are shared, only the properties change
  vsapi->freeFrame(src);
  if (d->p.info) drawInfo(vsapi->getWritePtr(dst, 0), vsapi->getStride(dst, 0), d->fmt[0], d->p, r);

  VSMap* props = vsapi->getFramePropertiesRW(dst);
  double x[4], y[4], s[4];
  for (int k = 0; k < 4; k++) {
    x[k] = r.peaks[k].fx;
    y[k] = r.peaks[k].fy;
    s[k] = r.peaks[k].sharp;
  }
  vsapi->mapSetFloatArray(props, "DeFreqPeakX", x, 4);
  vsapi->mapSetFloatArray(props, "DeFreqPeakY", y, 4);
  vsapi->mapSetFloatArray(props, "DeFreqSharp", s, 4);
  return dst;
}

void VS_CC freeFilter(void* instance, VSCore*, const VSAPI* vsapi) {
  auto* d = static_cast<FilterData*>(instance);
  vsapi->freeNode(d->node);
  delete d;
}

void VS_CC create(const VSMap* in, VSMap* out, void*, VSCore* core, const VSAPI* vsapi) {
  auto d = std::make_unique<FilterData>();
  d->node = vsapi->mapGetNode(in, "clip", 0, nullptr);
  auto fail = [&](const std::string& msg) {
    vsapi->mapSetError(out, (msg.rfind("DeFreq", 0) == 0 ? msg : "DeFreq: " + msg).c_str());
    vsapi->freeNode(d->node);
  };

  const VSVideoInfo* vi = vsapi->getVideoInfo(d->node);
  const VSVideoFormat& vf = vi->format;
  if (!vsh::isConstantVideoFormat(vi)) return fail("only constant format input is supported");
  const bool int_ok = vf.sampleType == stInteger && vf.bitsPerSample >= 8 && vf.bitsPerSample <= 16;
  const bool float_ok = vf.sampleType == stFloat && (vf.bitsPerSample == 16 || vf.bitsPerSample == 32);
  if ((vf.colorFamily != cfGray && vf.colorFamily != cfYUV) || (!int_ok && !float_ok))
    return fail("use Gray or YUV with 8-16 bit integer, 16 bit or 32 bit float samples");
  d->vi = *vi;
  d->planes = vf.numPlanes;

  try {
    d->p = buildParams(VsArgs(in, vsapi));
    if (d->p.plane >= d->planes) throw std::runtime_error("plane " + std::to_string(d->p.plane) + " needs a YUV clip");
    for (int i = 0; i < d->planes; i++) {
      Format& f = d->fmt[i];
      f.bits = vf.bitsPerSample;
      f.fp = vf.sampleType == stFloat;
      f.chroma = i > 0;
      f.width = i ? vi->width >> vf.subSamplingW : vi->width;
      f.height = i ? vi->height >> vf.subSamplingH : vi->height;
    }
    d->engine = std::make_unique<Engine>(d->p, d->fmt[d->p.plane]);
  } catch (const std::exception& ex) {
    return fail(ex.what());
  }

  VSFilterDependency deps[1] = {{d->node, rpStrictSpatial}};
  const int mode = d->p.show == 2 ? fmUnordered : fmParallel;
  const VSVideoInfo outvi = d->vi;
  vsapi->createVideoFilter(out, "DeFreq", &outvi, getFrame, freeFilter, mode, deps, 1, d.release(), core);
}

}  // namespace

VS_EXTERNAL_API(void) VapourSynthPluginInit2(VSPlugin* plugin, const VSPLUGINAPI* vspapi) {
  vspapi->configPlugin("io.github.selur.defreq", "defreq", "DeFreq " DEFREQ_VERSION,
                       VS_MAKE_VERSION(DEFREQ_VERSION_MAJOR, DEFREQ_VERSION_MINOR), VAPOURSYNTH_API_VERSION, 0, plugin);
  vspapi->registerFunction(
      "DeFreq",
      "clip:vnode;fx:float:opt;fy:float:opt;dx:float:opt;dy:float:opt;sharp:float:opt;"
      "fx2:float:opt;fy2:float:opt;dx2:float:opt;dy2:float:opt;sharp2:float:opt;"
      "fx3:float:opt;fy3:float:opt;dx3:float:opt;dy3:float:opt;sharp3:float:opt;"
      "fx4:float:opt;fy4:float:opt;dx4:float:opt;dy4:float:opt;sharp4:float:opt;"
      "cutx:float:opt;cuty:float:opt;plane:int:opt;show:int:opt;info:int:opt;measure:int:opt;opt:int:opt;",
      "clip:vnode;", create, nullptr, plugin);
}
