// SPDX-License-Identifier: GPL-2.0-or-later
#include "kernels.hpp"
#include "scalar.hpp"

namespace defreq {

namespace {

void load8(const uint8_t* s, float* d, int w, float scale) { scalar::load8(s, d, 0, w, scale); }
void load16(const uint16_t* s, float* d, int w, float scale) { scalar::load16(s, d, 0, w, scale); }
void loadF(const float* s, float* d, int w, float off, float scale) { scalar::loadF(s, d, 0, w, off, scale); }
void power(const float* c, float* p, int n) { scalar::power(c, p, 0, n); }
void powerAvg(const float* c, float* p, int n, float keep, float weight) { scalar::powerAvg(c, p, 0, n, keep, weight); }
void scale(float* c, const float* f, int n) { scalar::scale(c, f, 0, n); }
void store8(const float* s, uint8_t* d, int w, float norm, float maxv) { scalar::store8(s, d, 0, w, norm, maxv); }
void store16(const float* s, uint16_t* d, int w, float norm, float maxv) { scalar::store16(s, d, 0, w, norm, maxv); }
void storeF(const float* s, float* d, int w, float norm, float off) { scalar::storeF(s, d, 0, w, norm, off); }
void loadH(const uint16_t* s, float* d, int w, float off, float scale) { scalar::loadH(s, d, 0, w, off, scale); }
void storeH(const float* s, uint16_t* d, int w, float norm, float off) { scalar::storeH(s, d, 0, w, norm, off); }

}  // namespace

const Kernels& kernelsC() {
  static const Kernels k = {load8, load16, loadF, loadH, power, powerAvg, scale, store8, store16, storeF, storeH};
  return k;
}

}  // namespace defreq
