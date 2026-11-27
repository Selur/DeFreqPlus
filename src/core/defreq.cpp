// SPDX-License-Identifier: GPL-2.0-or-later
// Port of DeFreq 0.7 (A.G. Balakhnin aka Fizick, 2004-2006). The peak search, window cleaning, low pass and show
// mode keep 0.7's arithmetic, index rounding and quirks; differences are listed in README.md.
#include "defreq.hpp"
#include "scalar.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace defreq {

Engine::Engine(const Params& p, const Format& f) : p_(p), f_(f) {
  if (!selectIsa(p.opt, &isa_)) throw std::runtime_error("DeFreq: opt " + std::to_string(p.opt) + " is not available");
  k_ = &kernelsFor(isa_);
  nx_ = f.width;
  ny_ = f.height;
  if (nx_ < 1 || ny_ < 1) throw std::runtime_error("DeFreq: empty plane");
  outwidth_ = nx_ / 2 + 1;

  // Samples are processed in the range of 8 bit (the algorithm is scale invariant; the show mode constants are not).
  if (f.isFloat()) {
    max_pixel_ = 255;
    input_scale_ = 255.0f;
    output_scale_ = 1.0f / 255.0f;
    input_off_ = f.chroma ? 0.5f : 0.0f;
    output_off_ = f.chroma ? -0.5f : 0.0f;
  } else {
    max_pixel_ = (1 << f.bits) - 1;
    input_scale_ = 255.0f / float(max_pixel_);
    output_scale_ = float(max_pixel_) / 255.0f;
    input_off_ = output_off_ = 0.0f;
  }

  all_.push_back(allocScratch());
  Scratch& s0 = *all_.back();
  {
    // FFTW_MEASURE (better plan, slower start) as 0.7: not with info or show
    const unsigned flags = (p.measure && !p.info && !p.show) ? FFTW_MEASURE : FFTW_ESTIMATE;
    std::lock_guard<std::mutex> lock(fftwPlanMutex());
    plan_ = fftwf_plan_dft_r2c_2d(ny_, nx_, s0.in, reinterpret_cast<fftwf_complex*>(s0.out), flags);
    plani_ = fftwf_plan_dft_c2r_2d(ny_, nx_, reinterpret_cast<fftwf_complex*>(s0.out), s0.in, flags);
  }
  if (!plan_ || !plani_) {
    cleanup();
    throw std::runtime_error("DeFreq: FFTW plan creation failed (" + std::to_string(nx_) + "x" + std::to_string(ny_) + ")");
  }
  std::memset(s0.psd, 0, sizeof(float) * size_t(ny_) * outwidth_);
  pool_.push_back(&s0);

  if (p.show == 2) {
    psd_avg_ = static_cast<float*>(fftwf_malloc(sizeof(float) * size_t(ny_) * outwidth_));
    std::memset(psd_avg_, 0, sizeof(float) * size_t(ny_) * outwidth_);
  }

  // Rows the peak search of the active windows reads (searchPeak, searchBoxBackground).
  psd_rows_.assign(size_t(ny_), 0);
  for (const Window& w : p.win) {
    if (!w.active()) continue;
    const Box b = box(w);
    for (int h = 0; h < ny_; h++) {
      const bool peak = h < ny_ / 2 ? (h >= b.iymin && h <= b.iymax) : (h >= ny_ + b.iymin - 1 && h <= ny_ + b.iymax - 1);
      const bool border = b.hmin <= b.hmax ? (h >= b.hmin && h <= b.hmax) : (h <= b.hmax || h >= b.hmin);
      if (peak || border) psd_rows_[size_t(h)] = 1;
    }
  }

  // Butterworth low pass, factor per bin as 0.7's CleanHigh.
  if (p.cutx > 0 && p.cuty > 0) {
    cut_.resize(size_t(ny_) * outwidth_);
    const float invcutx = 100.0f / (p.cutx * outwidth_);
    const float invcuty = 200.0f / (p.cuty * ny_);
    for (int h = 0; h < ny_; h++) {
      float fh = float(h < ny_ / 2 ? h : ny_ - h - 1) * invcuty;
      fh *= fh;
      for (int w = 0; w < outwidth_; w++) {
        float fw = float(w) * invcutx;
        fw *= fw;
        cut_[size_t(h) * outwidth_ + w] = 1 / (1 + fh + fw);
      }
    }
  }
}

Engine::~Engine() { cleanup(); }

void Engine::cleanup() {
  std::lock_guard<std::mutex> lock(fftwPlanMutex());
  if (plan_) fftwf_destroy_plan(plan_);
  if (plani_) fftwf_destroy_plan(plani_);
  plan_ = plani_ = nullptr;
  for (auto& s : all_) freeScratch(*s);
  all_.clear();
  if (psd_avg_) fftwf_free(psd_avg_);
  psd_avg_ = nullptr;
}

const char* Engine::isa() const { return isaName(isa_); }

std::unique_ptr<Engine::Scratch> Engine::allocScratch() const {
  auto s = std::make_unique<Scratch>();
  s->in = static_cast<float*>(fftwf_malloc(sizeof(float) * size_t(nx_) * ny_));
  s->out = static_cast<float*>(fftwf_malloc(sizeof(float) * 2 * size_t(ny_) * outwidth_));
  s->psd = static_cast<float*>(fftwf_malloc(sizeof(float) * size_t(ny_) * outwidth_));
  if (!s->in || !s->out || !s->psd) {
    freeScratch(*s);
    throw std::runtime_error("DeFreq: out of memory");
  }
  return s;
}

void Engine::freeScratch(Scratch& s) const {
  if (s.in) fftwf_free(s.in);
  if (s.out) fftwf_free(s.out);
  if (s.psd) fftwf_free(s.psd);
  s = Scratch();
}

Engine::Scratch* Engine::acquire() {
  std::lock_guard<std::mutex> lock(pool_mutex_);
  if (!pool_.empty()) {
    Scratch* s = pool_.back();
    pool_.pop_back();
    return s;
  }
  all_.push_back(allocScratch());
  std::memset(all_.back()->psd, 0, sizeof(float) * size_t(ny_) * outwidth_);
  return all_.back().get();
}

void Engine::release(Scratch* s) {
  std::lock_guard<std::mutex> lock(pool_mutex_);
  pool_.push_back(s);
}

// Window limits in bins as 0.7, with the columns kept inside the row (0.7 reads and writes one bin past the row
// when fx + dx >= 100).
Engine::Box Engine::box(const Window& w) const {
  const float fxmin = std::max(0.0f, w.fx - w.dx);
  const float fxmax = std::min(100.0f, w.fx + w.dx);
  const float fymin = std::max(-100.0f, w.fy - w.dy);
  const float fymax = std::min(100.0f, w.fy + w.dy);
  Box b;
  b.ixmin = std::min(int(fxmin * outwidth_) / 100, outwidth_ - 1);
  b.ixmax = std::min(int(fxmax * outwidth_) / 100, outwidth_ - 1);
  b.iymin = int(fymin * ny_) / 200;
  b.iymax = int(fymax * ny_) / 200;
  b.hmin = b.iymin >= 0 ? b.iymin : b.iymin + ny_ - 1;
  b.hmax = b.iymax >= 0 ? b.iymax : b.iymax + ny_ - 1;
  return b;
}

// Mean amplitude on the border of the search box, squared (0.7: SearchBoxBackground).
void Engine::searchBoxBackground(const float* psd, const Box& b, float& background) const {
  const int ow = outwidth_;
  int counter = 0;
  float sum = 0;
  if (b.hmin <= b.hmax) {  // one region
    const float* p = psd + size_t(ow) * b.hmin;
    for (int w = b.ixmin; w <= b.ixmax; w++) sum += std::sqrt(p[w]);
    for (int h = b.hmin; h < b.hmax; h++) {
      sum += std::sqrt(p[b.ixmin]);
      sum += std::sqrt(p[b.ixmax]);
      p += ow;
    }
    for (int w = b.ixmin; w <= b.ixmax; w++) sum += std::sqrt(p[w]);
    counter += (b.ixmax - b.ixmin + 1) * 2 + (b.hmax - b.hmin + 1) * 2;
  } else {  // two regions: the box crosses the top and the bottom of the spectrum
    const float* p = psd;
    for (int h = 0; h < b.hmax; h++) {
      sum += std::sqrt(p[b.ixmin]);
      sum += std::sqrt(p[b.ixmax]);
      p += ow;
    }
    for (int w = b.ixmin; w < b.ixmax; w++) sum += std::sqrt(p[w]);
    p += size_t(ow) * (b.hmin - b.hmax);
    for (int w = b.ixmin; w < b.ixmax; w++) sum += std::sqrt(p[w]);
    for (int h = b.hmin; h < ny_; h++) {
      sum += std::sqrt(p[b.ixmin]);
      sum += std::sqrt(p[b.ixmax]);
      p += ow;
    }
    counter += b.hmax * 2 + (b.ixmax - b.ixmin) + (ny_ - b.hmin) * 2;
  }
  background = sum * sum / float(counter * counter);
}

// Strongest bin in the window and its ratio to the border (0.7: SearchPeak).
void Engine::searchPeak(const float* psd, const Window& win, Peak& peak) const {
  const Box b = box(win);
  float fftbackground;
  searchBoxBackground(psd, b, fftbackground);
  float fftmax = -1;
  int hmax = 0, wmax = 0;
  const float* p = psd;
  for (int h = 0; h < ny_; h++, p += outwidth_) {
    const bool in = h < ny_ / 2 ? (h >= b.iymin && h <= b.iymax) : (h >= ny_ + b.iymin - 1 && h <= ny_ + b.iymax - 1);
    if (!in) continue;
    for (int w = b.ixmin; w <= b.ixmax; w++) {
      if (p[w] > fftmax) {
        fftmax = p[w];
        hmax = h;
        wmax = w;
      }
    }
  }
  peak.fx = (wmax * 100.0f) / outwidth_;
  peak.fy = (hmax < ny_ / 2) ? (hmax * 200.0f) / ny_ : (hmax - ny_ + 1) * 200.0f / ny_;
  peak.sharp = fftbackground > 0 ? fftmax / fftbackground : 1;
}

// Every bin of the window above the background level is reduced to it (0.7: CleanWindow).
void Engine::cleanWindow(float* out, const Window& win, const Peak& peak) const {
  // Peak bin from the percent values, with 0.7's rounding (and its "> 0" for the row).
  const int w_peak = int(peak.fx * outwidth_) / 100;
  const int h_peak = peak.fy > 0 ? int(peak.fy * ny_) / 200 : int(peak.fy * ny_) / 200 + ny_ - 1;
  const float* pk = out + 2 * (size_t(outwidth_) * h_peak + w_peak);
  const float fftmax = pk[0] * pk[0] + pk[1] * pk[1];
  const float fftbackground = fftmax / peak.sharp;

  const Box b = box(win);
  float* o = out;
  for (int h = 0; h < ny_; h++, o += 2 * outwidth_) {
    const bool in = h < ny_ / 2 ? (h >= b.iymin && h <= b.iymax) : (h >= ny_ + b.iymin - 1 && h <= ny_ + b.iymax - 1);
    if (!in) continue;
    for (int w = b.ixmin; w <= b.ixmax; w++) {
      const float fftcur = o[2 * w] * o[2 * w] + o[2 * w + 1] * o[2 * w + 1];
      if (fftcur > fftbackground) {
        const float f = std::sqrt(fftbackground / fftcur);
        o[2 * w] *= f;
        o[2 * w + 1] *= f;
      }
    }
  }
}

// Box outline into the spectrum shown (0.7: DrawSearchBox).
void Engine::drawSearchBox(float* psd, const Window& win, float value) const {
  const Box b = box(win);
  const int ow = outwidth_;
  if (b.hmin <= b.hmax) {
    float* p = psd + size_t(ow) * b.hmin;
    for (int w = b.ixmin; w <= b.ixmax; w++) p[w] = value;
    for (int h = b.hmin; h < b.hmax; h++) {
      p[b.ixmin] = value;
      p[b.ixmax] = value;
      p += ow;
    }
    for (int w = b.ixmin; w <= b.ixmax; w++) p[w] = value;
  } else {
    float* p = psd;
    for (int h = 0; h < b.hmax; h++) {
      p[b.ixmin] = value;
      p[b.ixmax] = value;
      p += ow;
    }
    for (int w = b.ixmin; w < b.ixmax; w++) p[w] = value;
    p += size_t(ow) * (b.hmin - b.hmax);
    for (int w = b.ixmin; w < b.ixmax; w++) p[w] = value;
    for (int h = b.hmin; h < ny_; h++) {
      p[b.ixmin] = value;
      p[b.ixmax] = value;
      p += ow;
    }
  }
}

// Test frequency at the window centre (0.7: FrequencySwitchOn).
void Engine::frequencySwitchOn(float* out, const Window& win, float value) const {
  const int ix = std::min(int(win.fx * outwidth_) / 100, outwidth_ - 1);
  const int iy = int(win.fy * ny_) / 200;
  const int h = iy >= 0 ? iy : iy + ny_ - 1;
  out[2 * (size_t(outwidth_) * h + ix)] = value;
}

// v: integer sample of the plane's bit depth; float planes take 8-bit values.
void Engine::put(uint8_t* row, int x, int v) const {
  v = std::max(0, std::min(max_pixel_, v));
  if (f_.isFloat()) {
    const float fv = float(v) / 255.0f + output_off_;
    if (f_.bits == 32)
      reinterpret_cast<float*>(row)[x] = fv;
    else
      reinterpret_cast<uint16_t*>(row)[x] = scalar::floatToHalf(fv);
  } else if (f_.bits == 8) {
    row[x] = uint8_t(v);
  } else {
    reinterpret_cast<uint16_t*>(row)[x] = uint16_t(v);
  }
}

void Engine::fillNeutral(uint8_t* p, ptrdiff_t stride, int w, int h, const Format& f) {
  const float fv = f.chroma ? 0.0f : 0.5f;
  for (int y = 0; y < h; y++, p += stride) {
    if (f.isFloat() && f.bits == 32)
      std::fill_n(reinterpret_cast<float*>(p), w, fv);
    else if (f.isFloat())
      std::fill_n(reinterpret_cast<uint16_t*>(p), w, scalar::floatToHalf(fv));
    else if (f.bits == 8)
      std::memset(p, 128, size_t(w));
    else
      std::fill_n(reinterpret_cast<uint16_t*>(p), w, uint16_t(1 << (f.bits - 1)));
  }
}

// Left half: log spectrum (top: positive vertical frequencies flipped, bottom: negative). Right top quarter: the
// stripes of the window centre frequencies.
void Engine::showSpectrum(Scratch& s, float* psd, uint8_t* dstp, ptrdiff_t stride) {
  const int ow = outwidth_, H = ny_, width_2 = nx_ / 2;
  float psdmax = 0;
  for (size_t i = 0; i < size_t(H) * ow; i++)
    if (psd[i] > psdmax) psdmax = psd[i];
  if (psdmax == 0) psdmax = 1.0f;
  const float fft2max = psdmax, fft2min = psdmax * 1.0e-13f;

  for (const Window& w : p_.win)
    if (w.active()) drawSearchBox(psd, w, fft2max);

  const float logmin = std::log(fft2min);
  const float logmax = std::log(fft2max);
  const float fac = (float(max_pixel_) + 0.5f) / (logmax - logmin);
  for (int h = 0; h < H; h++) {
    const float* p = psd + size_t(ow) * (h < H / 2 ? H / 2 - 1 - h : H - 1 - (h - H / 2));
    uint8_t* row = dstp + stride * h;
    for (int w = 0; w < width_2; w++) put(row, w, int(fac * (std::log(double(p[w]) + 1e-15) - logmin)));
  }

  std::memset(s.out, 0, sizeof(float) * 2 * size_t(H) * ow);
  // DC: neutral grey of the bit depth, in the 8-bit range (128 for 8 bit and float)
  s.out[0] = f_.isFloat() ? 128.0f : float(1 << (f_.bits - 1)) * input_scale_;
  float weight = 0;
  static const float kDecrease[4] = {1.0f, 1.4f, 2.0f, 2.8f};
  for (int k = 0; k < 4; k++)
    if (p_.win[k].active()) weight += 1 / kDecrease[k];
  const float setvalue = 60.0f / (weight + 0.0001f);
  for (int k = 0; k < 4; k++)
    if (p_.win[k].active()) frequencySwitchOn(s.out, p_.win[k], k == 0 ? setvalue : setvalue / kDecrease[k]);
  fftwf_execute_dft_c2r(plani_, reinterpret_cast<fftwf_complex*>(s.out), s.in);

  const float scale = f_.isFloat() ? 1.0f : output_scale_;
  for (int h = 0; h < H / 2; h++) {
    const float* inp = s.in + size_t(nx_) * h;
    uint8_t* row = dstp + stride * h;
    for (int w = width_2; w < nx_; w++) put(row, w, int(inp[w] * scale + 0.5f));
  }
}

Result Engine::process(const uint8_t* src, ptrdiff_t src_stride, const std::function<uint8_t*(ptrdiff_t*)>& dst) {
  struct Guard {
    Engine* e;
    Scratch* s;
    ~Guard() { e->release(s); }
  } g{this, acquire()};
  Scratch& s = *g.s;
  Result r;
  const int ow = outwidth_;

  for (int h = 0; h < ny_; h++) {
    const uint8_t* row = src + src_stride * h;
    float* in = s.in + size_t(nx_) * h;
    if (f_.bits == 8)
      k_->load8(row, in, nx_, input_scale_);
    else if (f_.isFloat() && f_.bits == 32)
      k_->loadF(reinterpret_cast<const float*>(row), in, nx_, input_off_, input_scale_);
    else if (f_.isFloat())
      k_->loadH(reinterpret_cast<const uint16_t*>(row), in, nx_, input_off_, input_scale_);
    else
      k_->load16(reinterpret_cast<const uint16_t*>(row), in, nx_, input_scale_);
  }
  fftwf_execute_dft_r2c(plan_, s.in, reinterpret_cast<fftwf_complex*>(s.out));

  // Power spectral density. 0.7 always averages: psd * (1 - 1/n) + power / n, with n = 1 unless show=2, which is
  // the plain power; without show only the rows the peak search reads are needed.
  float* psd = s.psd;
  if (p_.show == 2) {
    psd = psd_avg_;
    naverage_ += 1;
    const float faverage = 1.0f / naverage_;
    for (int h = 0; h < ny_; h++)
      k_->powerAvg(s.out + 2 * size_t(ow) * h, psd + size_t(ow) * h, ow, 1 - faverage, faverage);
  } else {
    for (int h = 0; h < ny_; h++)
      if (p_.show || psd_rows_[size_t(h)]) k_->power(s.out + 2 * size_t(ow) * h, psd + size_t(ow) * h, ow);
  }

  for (int k = 0; k < 4; k++)
    if (p_.win[k].active()) searchPeak(psd, p_.win[k], r.peaks[k]);

  ptrdiff_t stride = 0;
  if (p_.show) {
    uint8_t* d = dst(&stride);
    showSpectrum(s, psd, d, stride);
    r.changed = true;
    return r;
  }

  bool clean = false;
  for (int k = 0; k < 4; k++) {
    // as 0.7 also for unused windows (peak 0) when sharp < 0
    if (r.peaks[k].sharp > p_.win[k].sharp) {
      cleanWindow(s.out, p_.win[k], r.peaks[k]);
      clean = true;
    }
  }
  if (!cut_.empty()) {
    for (int h = 0; h < ny_; h++) k_->scale(s.out + 2 * size_t(ow) * h, cut_.data() + size_t(ow) * h, ow);
    clean = true;
  }
  if (!clean) return r;

  fftwf_execute_dft_c2r(plani_, reinterpret_cast<fftwf_complex*>(s.out), s.in);
  uint8_t* d = dst(&stride);
  const float norm = output_scale_ / float(nx_ * ny_);
  for (int h = 0; h < ny_; h++) {
    const float* in = s.in + size_t(nx_) * h;
    uint8_t* row = d + stride * h;
    if (f_.bits == 8)
      k_->store8(in, row, nx_, norm, float(max_pixel_));
    else if (f_.isFloat() && f_.bits == 32)
      k_->storeF(in, reinterpret_cast<float*>(row), nx_, norm, output_off_);
    else if (f_.isFloat())
      k_->storeH(in, reinterpret_cast<uint16_t*>(row), nx_, norm, output_off_);
    else
      k_->store16(in, reinterpret_cast<uint16_t*>(row), nx_, norm, float(max_pixel_));
  }
  r.changed = true;
  return r;
}

}  // namespace defreq
