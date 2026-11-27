// SPDX-License-Identifier: GPL-2.0-or-later
#include <smmintrin.h>

#include "kernels.hpp"
#include "scalar.hpp"

namespace defreq {

namespace {

void load8(const uint8_t* s, float* d, int w, float scale) {
  const __m128 k = _mm_set1_ps(scale);
  int x = 0;
  for (; x + 16 <= w; x += 16) {
    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + x));
    _mm_storeu_ps(d + x, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepu8_epi32(b)), k));
    _mm_storeu_ps(d + x + 4, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128(b, 4))), k));
    _mm_storeu_ps(d + x + 8, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128(b, 8))), k));
    _mm_storeu_ps(d + x + 12, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_srli_si128(b, 12))), k));
  }
  scalar::load8(s, d, x, w, scale);
}

void load16(const uint16_t* s, float* d, int w, float scale) {
  const __m128 k = _mm_set1_ps(scale);
  int x = 0;
  for (; x + 8 <= w; x += 8) {
    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + x));
    _mm_storeu_ps(d + x, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepu16_epi32(b)), k));
    _mm_storeu_ps(d + x + 4, _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepu16_epi32(_mm_srli_si128(b, 8))), k));
  }
  scalar::load16(s, d, x, w, scale);
}

void loadF(const float* s, float* d, int w, float off, float scale) {
  const __m128 o = _mm_set1_ps(off), k = _mm_set1_ps(scale);
  int x = 0;
  for (; x + 4 <= w; x += 4) _mm_storeu_ps(d + x, _mm_mul_ps(_mm_add_ps(_mm_loadu_ps(s + x), o), k));
  scalar::loadF(s, d, x, w, off, scale);
}

// re^2 + im^2 of four complex values
inline __m128 power4(const float* c) {
  const __m128 a = _mm_loadu_ps(c), b = _mm_loadu_ps(c + 4);
  const __m128 re = _mm_shuffle_ps(a, b, _MM_SHUFFLE(2, 0, 2, 0));
  const __m128 im = _mm_shuffle_ps(a, b, _MM_SHUFFLE(3, 1, 3, 1));
  return _mm_add_ps(_mm_mul_ps(re, re), _mm_mul_ps(im, im));
}

void power(const float* c, float* p, int n) {
  int x = 0;
  for (; x + 4 <= n; x += 4) _mm_storeu_ps(p + x, power4(c + 2 * x));
  scalar::power(c, p, x, n);
}

void powerAvg(const float* c, float* p, int n, float keep, float weight) {
  const __m128 k = _mm_set1_ps(keep), wt = _mm_set1_ps(weight);
  int x = 0;
  for (; x + 4 <= n; x += 4)
    _mm_storeu_ps(p + x, _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(p + x), k), _mm_mul_ps(power4(c + 2 * x), wt)));
  scalar::powerAvg(c, p, x, n, keep, weight);
}

void scale(float* c, const float* f, int n) {
  int x = 0;
  for (; x + 4 <= n; x += 4) {
    const __m128 v = _mm_loadu_ps(f + x);
    _mm_storeu_ps(c + 2 * x, _mm_mul_ps(_mm_loadu_ps(c + 2 * x), _mm_unpacklo_ps(v, v)));
    _mm_storeu_ps(c + 2 * x + 4, _mm_mul_ps(_mm_loadu_ps(c + 2 * x + 4), _mm_unpackhi_ps(v, v)));
  }
  scalar::scale(c, f, x, n);
}

inline __m128i quantize4(const float* s, __m128 norm, __m128 maxv) {
  __m128 v = _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(s), norm), _mm_set1_ps(0.5f));
  v = _mm_min_ps(_mm_max_ps(v, _mm_setzero_ps()), maxv);  // maxps returns 0 for NaN, as scalar::quantize
  return _mm_cvttps_epi32(v);
}

void store8(const float* s, uint8_t* d, int w, float norm, float maxv) {
  const __m128 n = _mm_set1_ps(norm), m = _mm_set1_ps(maxv);
  int x = 0;
  for (; x + 16 <= w; x += 16) {
    const __m128i a = _mm_packus_epi32(quantize4(s + x, n, m), quantize4(s + x + 4, n, m));
    const __m128i b = _mm_packus_epi32(quantize4(s + x + 8, n, m), quantize4(s + x + 12, n, m));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d + x), _mm_packus_epi16(a, b));
  }
  scalar::store8(s, d, x, w, norm, maxv);
}

void store16(const float* s, uint16_t* d, int w, float norm, float maxv) {
  const __m128 n = _mm_set1_ps(norm), m = _mm_set1_ps(maxv);
  int x = 0;
  for (; x + 8 <= w; x += 8)
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d + x),
                     _mm_packus_epi32(quantize4(s + x, n, m), quantize4(s + x + 4, n, m)));
  scalar::store16(s, d, x, w, norm, maxv);
}

void storeF(const float* s, float* d, int w, float norm, float off) {
  const __m128 n = _mm_set1_ps(norm), o = _mm_set1_ps(off);
  int x = 0;
  for (; x + 4 <= w; x += 4) _mm_storeu_ps(d + x, _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(s + x), n), o));
  scalar::storeF(s, d, x, w, norm, off);
}

// Half floats without F16C: the C formulas.
void loadH(const uint16_t* s, float* d, int w, float off, float scale) { scalar::loadH(s, d, 0, w, off, scale); }
void storeH(const float* s, uint16_t* d, int w, float norm, float off) { scalar::storeH(s, d, 0, w, norm, off); }

}  // namespace

const Kernels& kernelsSSE41() {
  static const Kernels k = {load8, load16, loadF, loadH, power, powerAvg, scale, store8, store16, storeF, storeH};
  return k;
}

}  // namespace defreq
