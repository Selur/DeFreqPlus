// SPDX-License-Identifier: GPL-2.0-or-later
// DeFreq engine: removes interference peaks from the spectrum of one plane (algorithm of DeFreq 0.7 by Fizick).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include "../params.hpp"
#include "fftw.hpp"
#include "kernels.hpp"

namespace defreq {

struct Format {
  int bits = 8;          // 8..16 integer, 16 (half) or 32 float
  bool fp = false;       // float samples
  bool chroma = false;   // the processed plane is U or V (float: centred on 0)
  int width = 0, height = 0;  // of the processed plane
  bool isFloat() const { return fp; }
  int bytes() const { return (bits + 7) / 8; }
};

struct Peak {
  float fx = 0, fy = 0, sharp = 0;
};

struct Result {
  Peak peaks[4];
  bool changed = false;  // the plane was written
};

class Engine {
 public:
  Engine(const Params& p, const Format& f);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // Processes one plane. dst() is called at most once, when the plane changes, and returns the writable plane
  // (holding the source samples) and its stride in bytes. Thread-safe except for show=2 (the host serialises it).
  Result process(const uint8_t* src, ptrdiff_t src_stride, const std::function<uint8_t*(ptrdiff_t*)>& dst);

  const char* isa() const;
  // Sample value of neutral grey for the bit depth (float: 0.5 luma, 0 chroma) in the plane's format.
  static void fillNeutral(uint8_t* p, ptrdiff_t stride, int w, int h, const Format& f);

 private:
  struct Scratch {
    float* in = nullptr;    // nx * ny samples
    float* out = nullptr;   // ny * outwidth complex values (interleaved)
    float* psd = nullptr;   // ny * outwidth
  };
  struct Box {
    int ixmin, ixmax, iymin, iymax, hmin, hmax;
  };

  void cleanup();
  Scratch* acquire();
  void release(Scratch* s);
  std::unique_ptr<Scratch> allocScratch() const;
  void freeScratch(Scratch& s) const;

  Box box(const Window& w) const;
  void searchBoxBackground(const float* psd, const Box& b, float& background) const;
  void searchPeak(const float* psd, const Window& w, Peak& peak) const;
  void cleanWindow(float* out, const Window& w, const Peak& peak) const;
  void drawSearchBox(float* psd, const Window& w, float value) const;
  void frequencySwitchOn(float* out, const Window& w, float value) const;
  void showSpectrum(Scratch& s, float* psd, uint8_t* dstp, ptrdiff_t stride);
  void put(uint8_t* row, int x, int v) const;

  Params p_;
  Format f_;
  const Kernels* k_;
  Isa isa_;
  int nx_, ny_, outwidth_;
  float input_scale_, output_scale_, input_off_, output_off_;
  int max_pixel_;
  fftwf_plan plan_ = nullptr, plani_ = nullptr;
  std::vector<char> psd_rows_;   // rows of the spectrum the peak search reads
  std::vector<float> cut_;       // Butterworth factor per bin (cutx, cuty), empty if off
  std::vector<Scratch*> pool_;
  std::vector<std::unique_ptr<Scratch>> all_;
  std::mutex pool_mutex_;
  float* psd_avg_ = nullptr;     // show=2: averaged spectrum
  int naverage_ = 0;
};

}  // namespace defreq
