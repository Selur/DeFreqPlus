// SPDX-License-Identifier: GPL-2.0-or-later
// Row kernels around the FFTs. Every instruction set gives bit-identical results to the C reference (scalar.hpp).
// Complex data is interleaved (re, im), as fftwf_complex.
#pragma once

#include <cstdint>

namespace defreq {

struct Kernels {
  // dst[x] = float(src[x]) * scale
  void (*load8)(const uint8_t* src, float* dst, int w, float scale);
  void (*load16)(const uint16_t* src, float* dst, int w, float scale);
  // dst[x] = (src[x] + off) * scale; loadH reads half floats
  void (*loadF)(const float* src, float* dst, int w, float off, float scale);
  void (*loadH)(const uint16_t* src, float* dst, int w, float off, float scale);
  // psd[x] = re^2 + im^2
  void (*power)(const float* c, float* psd, int n);
  // psd[x] = psd[x] * keep + (re^2 + im^2) * weight
  void (*powerAvg)(const float* c, float* psd, int n, float keep, float weight);
  // re, im *= f[x]
  void (*scale)(float* c, const float* f, int n);
  // dst[x] = int(clamp(src[x] * norm + 0.5, 0, maxv))
  void (*store8)(const float* src, uint8_t* dst, int w, float norm, float maxv);
  void (*store16)(const float* src, uint16_t* dst, int w, float norm, float maxv);
  // dst[x] = src[x] * norm + off; storeH writes half floats (round to nearest even)
  void (*storeF)(const float* src, float* dst, int w, float norm, float off);
  void (*storeH)(const float* src, uint16_t* dst, int w, float norm, float off);
};

enum class Isa { C, SSE41, AVX2, NEON };

const Kernels& kernelsC();
#if defined(_M_X64) || defined(__x86_64__)
#define DEFREQ_X86 1
const Kernels& kernelsSSE41();
const Kernels& kernelsAVX2();
#elif defined(__aarch64__) || defined(_M_ARM64)
#define DEFREQ_NEON 1
const Kernels& kernelsNEON();
#endif

// opt: -1 = best available, 0 = C, 1 = SSE4.1, 2 = AVX2 (with F16C), 3 = NEON. Returns false if not available.
bool selectIsa(int opt, Isa* isa);
const Kernels& kernelsFor(Isa isa);
const char* isaName(Isa isa);

}  // namespace defreq
