// SPDX-License-Identifier: GPL-2.0-or-later
#include <arm_neon.h>

#include "kernels.hpp"
#include "scalar.hpp"

namespace defreq {

namespace {

void load8(const uint8_t* s, float* d, int w, float scale) {
  int x = 0;
  for (; x + 16 <= w; x += 16) {
    const uint8x16_t b = vld1q_u8(s + x);
    const uint16x8_t lo = vmovl_u8(vget_low_u8(b)), hi = vmovl_u8(vget_high_u8(b));
    vst1q_f32(d + x, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))), scale));
    vst1q_f32(d + x + 4, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo))), scale));
    vst1q_f32(d + x + 8, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))), scale));
    vst1q_f32(d + x + 12, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi))), scale));
  }
  scalar::load8(s, d, x, w, scale);
}

void load16(const uint16_t* s, float* d, int w, float scale) {
  int x = 0;
  for (; x + 8 <= w; x += 8) {
    const uint16x8_t b = vld1q_u16(s + x);
    vst1q_f32(d + x, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(b))), scale));
    vst1q_f32(d + x + 4, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(b))), scale));
  }
  scalar::load16(s, d, x, w, scale);
}

void loadF(const float* s, float* d, int w, float off, float scale) {
  const float32x4_t o = vdupq_n_f32(off);
  int x = 0;
  for (; x + 4 <= w; x += 4) vst1q_f32(d + x, vmulq_n_f32(vaddq_f32(vld1q_f32(s + x), o), scale));
  scalar::loadF(s, d, x, w, off, scale);
}

inline float32x4_t power4(const float* c) {
  const float32x4x2_t v = vld2q_f32(c);
  return vaddq_f32(vmulq_f32(v.val[0], v.val[0]), vmulq_f32(v.val[1], v.val[1]));
}

void power(const float* c, float* p, int n) {
  int x = 0;
  for (; x + 4 <= n; x += 4) vst1q_f32(p + x, power4(c + 2 * x));
  scalar::power(c, p, x, n);
}

void powerAvg(const float* c, float* p, int n, float keep, float weight) {
  int x = 0;
  for (; x + 4 <= n; x += 4)
    vst1q_f32(p + x, vaddq_f32(vmulq_n_f32(vld1q_f32(p + x), keep), vmulq_n_f32(power4(c + 2 * x), weight)));
  scalar::powerAvg(c, p, x, n, keep, weight);
}

void scale(float* c, const float* f, int n) {
  int x = 0;
  for (; x + 4 <= n; x += 4) {
    float32x4x2_t v = vld2q_f32(c + 2 * x);
    const float32x4_t k = vld1q_f32(f + x);
    v.val[0] = vmulq_f32(v.val[0], k);
    v.val[1] = vmulq_f32(v.val[1], k);
    vst2q_f32(c + 2 * x, v);
  }
  scalar::scale(c, f, x, n);
}

inline uint32x4_t quantize4(const float* s, float norm, float32x4_t maxv) {
  float32x4_t v = vaddq_f32(vmulq_n_f32(vld1q_f32(s), norm), vdupq_n_f32(0.5f));
  v = vminnmq_f32(vmaxnmq_f32(v, vdupq_n_f32(0.0f)), maxv);  // maxnm returns 0 for NaN, as scalar::quantize
  return vcvtq_u32_f32(v);
}

void store8(const float* s, uint8_t* d, int w, float norm, float maxv) {
  const float32x4_t m = vdupq_n_f32(maxv);
  int x = 0;
  for (; x + 8 <= w; x += 8) {
    const uint16x8_t v = vcombine_u16(vmovn_u32(quantize4(s + x, norm, m)), vmovn_u32(quantize4(s + x + 4, norm, m)));
    vst1_u8(d + x, vmovn_u16(v));
  }
  scalar::store8(s, d, x, w, norm, maxv);
}

void store16(const float* s, uint16_t* d, int w, float norm, float maxv) {
  const float32x4_t m = vdupq_n_f32(maxv);
  int x = 0;
  for (; x + 8 <= w; x += 8)
    vst1q_u16(d + x, vcombine_u16(vmovn_u32(quantize4(s + x, norm, m)), vmovn_u32(quantize4(s + x + 4, norm, m))));
  scalar::store16(s, d, x, w, norm, maxv);
}

void storeF(const float* s, float* d, int w, float norm, float off) {
  const float32x4_t o = vdupq_n_f32(off);
  int x = 0;
  for (; x + 4 <= w; x += 4) vst1q_f32(d + x, vaddq_f32(vmulq_n_f32(vld1q_f32(s + x), norm), o));
  scalar::storeF(s, d, x, w, norm, off);
}

void loadH(const uint16_t* s, float* d, int w, float off, float scale) {
  const float32x4_t o = vdupq_n_f32(off);
  int x = 0;
  for (; x + 4 <= w; x += 4) {
    const float32x4_t v = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(s + x)));
    vst1q_f32(d + x, vmulq_n_f32(vaddq_f32(v, o), scale));
  }
  scalar::loadH(s, d, x, w, off, scale);
}

void storeH(const float* s, uint16_t* d, int w, float norm, float off) {
  const float32x4_t o = vdupq_n_f32(off);
  int x = 0;
  for (; x + 4 <= w; x += 4) {
    const float32x4_t v = vaddq_f32(vmulq_n_f32(vld1q_f32(s + x), norm), o);
    vst1_u16(d + x, vreinterpret_u16_f16(vcvt_f16_f32(v)));
  }
  scalar::storeH(s, d, x, w, norm, off);
}

}  // namespace

const Kernels& kernelsNEON() {
  static const Kernels k = {load8, load16, loadF, loadH, power, powerAvg, scale, store8, store16, storeF, storeH};
  return k;
}

}  // namespace defreq
