// SPDX-License-Identifier: GPL-2.0-or-later
// Reference formulas of the row kernels (C kernels and SIMD tails). Compiled without FP contraction, so the SIMD
// versions perform exactly the same operations in the same order.
#pragma once

#include <cstdint>
#include <cstring>

namespace defreq {
namespace scalar {

inline uint32_t bitsOf(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}
inline float floatOf(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// IEEE half -> float, exact; NaNs become quiet (as F16C and NEON).
inline float halfToFloat(uint16_t h) {
  const uint32_t s = uint32_t(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
  if (e == 0) return floatOf(s | bitsOf(float(m) * 5.9604644775390625e-8f));  // m * 2^-24
  if (e == 31) return floatOf(s | 0x7f800000u | (m ? 0x400000u | (m << 13) : 0));
  return floatOf(s | ((e + 112) << 23) | (m << 13));
}

// float -> IEEE half, round to nearest even (as F16C with imm 0 and NEON); NaN keeps the top payload bits, quiet.
inline uint16_t floatToHalf(float ff) {
  uint32_t f = bitsOf(ff);
  const uint32_t sign = f & 0x80000000u;
  f ^= sign;
  uint32_t o;
  if (f >= (143u << 23)) {  // >= 65536 (rounds to inf), inf, NaN
    o = f > 0x7f800000u ? 0x7e00u | ((f >> 13) & 0x3ff) : 0x7c00u;
  } else if (f < (113u << 23)) {  // half subnormal or zero: let the float adder round
    const uint32_t magic = 126u << 23;
    o = bitsOf(floatOf(f) + floatOf(magic)) - magic;
  } else {
    const uint32_t odd = (f >> 13) & 1;
    f += (uint32_t(15 - 127) << 23) + 0xfff;
    f += odd;
    o = f >> 13;  // may round up to 0x7c00 (inf)
  }
  return uint16_t(o | (sign >> 16));
}

inline float power(const float* c, int x) { return c[2 * x] * c[2 * x] + c[2 * x + 1] * c[2 * x + 1]; }

// clamp as maxps/minps (NaN -> 0), then truncation
inline int quantize(float v, float norm, float maxv) {
  v = v * norm + 0.5f;
  v = v > 0.0f ? v : 0.0f;
  v = v < maxv ? v : maxv;
  return int(v);
}

inline void load8(const uint8_t* s, float* d, int x0, int w, float scale) {
  for (int x = x0; x < w; x++) d[x] = float(s[x]) * scale;
}
inline void load16(const uint16_t* s, float* d, int x0, int w, float scale) {
  for (int x = x0; x < w; x++) d[x] = float(s[x]) * scale;
}
inline void loadF(const float* s, float* d, int x0, int w, float off, float scale) {
  for (int x = x0; x < w; x++) d[x] = (s[x] + off) * scale;
}
inline void loadH(const uint16_t* s, float* d, int x0, int w, float off, float scale) {
  for (int x = x0; x < w; x++) d[x] = (halfToFloat(s[x]) + off) * scale;
}
inline void storeH(const float* s, uint16_t* d, int x0, int w, float norm, float off) {
  for (int x = x0; x < w; x++) d[x] = floatToHalf(s[x] * norm + off);
}
inline void power(const float* c, float* p, int x0, int n) {
  for (int x = x0; x < n; x++) p[x] = power(c, x);
}
inline void powerAvg(const float* c, float* p, int x0, int n, float keep, float weight) {
  for (int x = x0; x < n; x++) p[x] = p[x] * keep + power(c, x) * weight;
}
inline void scale(float* c, const float* f, int x0, int n) {
  for (int x = x0; x < n; x++) {
    c[2 * x] *= f[x];
    c[2 * x + 1] *= f[x];
  }
}
inline void store8(const float* s, uint8_t* d, int x0, int w, float norm, float maxv) {
  for (int x = x0; x < w; x++) d[x] = uint8_t(quantize(s[x], norm, maxv));
}
inline void store16(const float* s, uint16_t* d, int x0, int w, float norm, float maxv) {
  for (int x = x0; x < w; x++) d[x] = uint16_t(quantize(s[x], norm, maxv));
}
inline void storeF(const float* s, float* d, int x0, int w, float norm, float off) {
  for (int x = x0; x < w; x++) d[x] = s[x] * norm + off;
}

}  // namespace scalar
}  // namespace defreq
