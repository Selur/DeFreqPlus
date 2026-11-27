// SPDX-License-Identifier: GPL-2.0-or-later
#include <immintrin.h>

#include "kernels.hpp"
#include "scalar.hpp"

namespace defreq {

namespace {

void load8(const uint8_t* s, float* d, int w, float scale) {
  const __m256 k = _mm256_set1_ps(scale);
  int x = 0;
  for (; x + 16 <= w; x += 16) {
    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + x));
    _mm256_storeu_ps(d + x, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b)), k));
    _mm256_storeu_ps(d + x + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(b, 8))), k));
  }
  scalar::load8(s, d, x, w, scale);
}

void load16(const uint16_t* s, float* d, int w, float scale) {
  const __m256 k = _mm256_set1_ps(scale);
  int x = 0;
  for (; x + 16 <= w; x += 16) {
    const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + x));
    _mm256_storeu_ps(d + x, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(b))), k));
    _mm256_storeu_ps(d + x + 8,
                     _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(b, 1))), k));
  }
  scalar::load16(s, d, x, w, scale);
}

void loadF(const float* s, float* d, int w, float off, float scale) {
  const __m256 o = _mm256_set1_ps(off), k = _mm256_set1_ps(scale);
  int x = 0;
  for (; x + 8 <= w; x += 8) _mm256_storeu_ps(d + x, _mm256_mul_ps(_mm256_add_ps(_mm256_loadu_ps(s + x), o), k));
  scalar::loadF(s, d, x, w, off, scale);
}

// re^2 + im^2 of eight complex values, in order
inline __m256 power8(const float* c) {
  const __m256 a = _mm256_loadu_ps(c), b = _mm256_loadu_ps(c + 8);
  // per lane: re = (a0 a2 b0 b2), im = (a1 a3 b1 b3) -> 64-bit blocks 0 2 1 3 restore the order
  const __m256 re = _mm256_shuffle_ps(a, b, _MM_SHUFFLE(2, 0, 2, 0));
  const __m256 im = _mm256_shuffle_ps(a, b, _MM_SHUFFLE(3, 1, 3, 1));
  const __m256 p = _mm256_add_ps(_mm256_mul_ps(re, re), _mm256_mul_ps(im, im));
  return _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(p), _MM_SHUFFLE(3, 1, 2, 0)));
}

void power(const float* c, float* p, int n) {
  int x = 0;
  for (; x + 8 <= n; x += 8) _mm256_storeu_ps(p + x, power8(c + 2 * x));
  scalar::power(c, p, x, n);
}

void powerAvg(const float* c, float* p, int n, float keep, float weight) {
  const __m256 k = _mm256_set1_ps(keep), wt = _mm256_set1_ps(weight);
  int x = 0;
  for (; x + 8 <= n; x += 8)
    _mm256_storeu_ps(p + x,
                     _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(p + x), k), _mm256_mul_ps(power8(c + 2 * x), wt)));
  scalar::powerAvg(c, p, x, n, keep, weight);
}

void scale(float* c, const float* f, int n) {
  const __m256i lo = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3), hi = _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7);
  int x = 0;
  for (; x + 8 <= n; x += 8) {
    const __m256 v = _mm256_loadu_ps(f + x);
    _mm256_storeu_ps(c + 2 * x, _mm256_mul_ps(_mm256_loadu_ps(c + 2 * x), _mm256_permutevar8x32_ps(v, lo)));
    _mm256_storeu_ps(c + 2 * x + 8, _mm256_mul_ps(_mm256_loadu_ps(c + 2 * x + 8), _mm256_permutevar8x32_ps(v, hi)));
  }
  scalar::scale(c, f, x, n);
}

// eight quantized samples as 16-bit values, in order
inline __m128i quantize8(const float* s, __m256 norm, __m256 maxv) {
  __m256 v = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(s), norm), _mm256_set1_ps(0.5f));
  v = _mm256_min_ps(_mm256_max_ps(v, _mm256_setzero_ps()), maxv);  // maxps returns 0 for NaN, as scalar::quantize
  const __m256i i = _mm256_cvttps_epi32(v);
  return _mm_packus_epi32(_mm256_castsi256_si128(i), _mm256_extracti128_si256(i, 1));
}

void store8(const float* s, uint8_t* d, int w, float norm, float maxv) {
  const __m256 n = _mm256_set1_ps(norm), m = _mm256_set1_ps(maxv);
  int x = 0;
  for (; x + 16 <= w; x += 16)
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d + x),
                     _mm_packus_epi16(quantize8(s + x, n, m), quantize8(s + x + 8, n, m)));
  scalar::store8(s, d, x, w, norm, maxv);
}

void store16(const float* s, uint16_t* d, int w, float norm, float maxv) {
  const __m256 n = _mm256_set1_ps(norm), m = _mm256_set1_ps(maxv);
  int x = 0;
  for (; x + 16 <= w; x += 16) {
    const __m256i v = _mm256_set_m128i(quantize8(s + x + 8, n, m), quantize8(s + x, n, m));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + x), v);
  }
  scalar::store16(s, d, x, w, norm, maxv);
}

void storeF(const float* s, float* d, int w, float norm, float off) {
  const __m256 n = _mm256_set1_ps(norm), o = _mm256_set1_ps(off);
  int x = 0;
  for (; x + 8 <= w; x += 8) _mm256_storeu_ps(d + x, _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(s + x), n), o));
  scalar::storeF(s, d, x, w, norm, off);
}

void loadH(const uint16_t* s, float* d, int w, float off, float scale) {
  const __m256 o = _mm256_set1_ps(off), k = _mm256_set1_ps(scale);
  int x = 0;
  for (; x + 8 <= w; x += 8) {
    const __m256 v = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s + x)));
    _mm256_storeu_ps(d + x, _mm256_mul_ps(_mm256_add_ps(v, o), k));
  }
  scalar::loadH(s, d, x, w, off, scale);
}

void storeH(const float* s, uint16_t* d, int w, float norm, float off) {
  const __m256 n = _mm256_set1_ps(norm), o = _mm256_set1_ps(off);
  int x = 0;
  for (; x + 8 <= w; x += 8) {
    const __m256 v = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(s + x), n), o);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d + x), _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
  }
  scalar::storeH(s, d, x, w, norm, off);
}

}  // namespace

const Kernels& kernelsAVX2() {
  static const Kernels k = {load8, load16, loadF, loadH, power, powerAvg, scale, store8, store16, storeF, storeH};
  return k;
}

}  // namespace defreq
