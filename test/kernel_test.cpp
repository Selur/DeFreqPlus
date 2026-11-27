// SPDX-License-Identifier: GPL-2.0-or-later
// Every instruction set of the machine against the C kernels on random data: results must be bit-identical.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "core/kernels.hpp"
#include "core/scalar.hpp"

using namespace defreq;

namespace {

std::mt19937 rng(12345);
int failures = 0;

template <typename T>
bool same(const std::vector<T>& a, const std::vector<T>& b) {
  return std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

void check(bool ok, const char* isa, const char* kernel, int w) {
  if (!ok) {
    std::printf("FAIL %s %s w=%d\n", isa, kernel, w);
    failures++;
  }
}

// Floats with specials: NaN, infinities, negatives, huge values, half-float boundaries and subnormals.
std::vector<float> randomFloats(size_t n, float lo, float hi) {
  std::uniform_real_distribution<float> d(lo, hi);
  std::vector<float> v(n);
  const float specials[] = {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity(), -0.0f, 0.0f, -1e30f, 1e30f, 65504.0f, 65519.99f,
                            65520.0f, 6.0e-8f, 2.98e-8f, 2.9802322e-8f, 6.1035156e-5f, 6.1e-5f, 0.49999997f, 0.5f,
                            254.5f, 255.49998f, 255.5f, 65535.5f, -0.5f, 1.0e-40f};
  for (size_t i = 0; i < n; i++) v[i] = (rng() % 8 == 0) ? specials[rng() % (sizeof(specials) / sizeof(float))] : d(rng);
  return v;
}

void testIsa(Isa isa) {
  const Kernels& c = kernelsC();
  const Kernels& k = kernelsFor(isa);
  const char* name = isaName(isa);
  std::uniform_int_distribution<int> b8(0, 255), b16(0, 65535);
  for (int w : {1, 3, 7, 8, 15, 16, 17, 31, 33, 64, 100, 721, 1921}) {
    std::vector<uint8_t> s8(w);
    std::vector<uint16_t> s16(w);
    for (auto& v : s8) v = uint8_t(b8(rng));
    for (auto& v : s16) v = uint16_t(b16(rng));
    std::vector<float> sf = randomFloats(size_t(w), -0.6f, 1.1f);
    std::vector<float> a(w), b(w);
    c.load8(s8.data(), a.data(), w, 0.7f);
    k.load8(s8.data(), b.data(), w, 0.7f);
    check(same(a, b), name, "load8", w);
    c.load16(s16.data(), a.data(), w, 255.0f / 1023.0f);
    k.load16(s16.data(), b.data(), w, 255.0f / 1023.0f);
    check(same(a, b), name, "load16", w);
    c.loadF(sf.data(), a.data(), w, 0.5f, 255.0f);
    k.loadF(sf.data(), b.data(), w, 0.5f, 255.0f);
    check(same(a, b), name, "loadF", w);
    c.loadH(s16.data(), a.data(), w, 0.5f, 255.0f);
    k.loadH(s16.data(), b.data(), w, 0.5f, 255.0f);
    check(same(a, b), name, "loadH", w);

    // complex rows: n bins = 2n floats
    std::vector<float> cx = randomFloats(size_t(2 * w), -3e5f, 3e5f);
    std::vector<float> pa = randomFloats(size_t(w), 0.0f, 1e9f), pb = pa;
    c.power(cx.data(), pa.data(), w);
    k.power(cx.data(), pb.data(), w);
    check(same(pa, pb), name, "power", w);
    pa = randomFloats(size_t(w), 0.0f, 1e9f);
    pb = pa;
    c.powerAvg(cx.data(), pa.data(), w, 1 - 1.0f / 7, 1.0f / 7);
    k.powerAvg(cx.data(), pb.data(), w, 1 - 1.0f / 7, 1.0f / 7);
    check(same(pa, pb), name, "powerAvg", w);
    std::vector<float> fac = randomFloats(size_t(w), 0.0f, 1.0f), ca = cx, cb = cx;
    c.scale(ca.data(), fac.data(), w);
    k.scale(cb.data(), fac.data(), w);
    check(same(ca, cb), name, "scale", w);

    std::vector<float> in = randomFloats(size_t(w), -2e4f, 3e5f);
    std::vector<uint8_t> o8a(w), o8b(w);
    std::vector<uint16_t> o16a(w), o16b(w);
    c.store8(in.data(), o8a.data(), w, 1.0f / 1024, 255.0f);
    k.store8(in.data(), o8b.data(), w, 1.0f / 1024, 255.0f);
    check(same(o8a, o8b), name, "store8", w);
    c.store16(in.data(), o16a.data(), w, 0.21f, 1023.0f);
    k.store16(in.data(), o16b.data(), w, 0.21f, 1023.0f);
    check(same(o16a, o16b), name, "store16", w);
    c.storeF(in.data(), a.data(), w, 1.0f / 3000, -0.5f);
    k.storeF(in.data(), b.data(), w, 1.0f / 3000, -0.5f);
    check(same(a, b), name, "storeF", w);
    std::vector<float> hf = randomFloats(size_t(w), -70000.0f, 70000.0f);
    c.storeH(hf.data(), o16a.data(), w, 1.0f, 0.0f);
    k.storeH(hf.data(), o16b.data(), w, 1.0f, 0.0f);
    check(same(o16a, o16b), name, "storeH", w);
    hf = randomFloats(size_t(w), -1e-4f, 1e-4f);  // half subnormals
    c.storeH(hf.data(), o16a.data(), w, 1.0f, 0.0f);
    k.storeH(hf.data(), o16b.data(), w, 1.0f, 0.0f);
    check(same(o16a, o16b), name, "storeH subnormal", w);
  }
  // every half value
  std::vector<uint16_t> all(65536);
  for (int i = 0; i < 65536; i++) all[size_t(i)] = uint16_t(i);
  std::vector<float> a(65536), b(65536);
  c.loadH(all.data(), a.data(), 65536, 0.0f, 1.0f);
  k.loadH(all.data(), b.data(), 65536, 0.0f, 1.0f);
  check(same(a, b), name, "loadH all", 65536);
  // round trip of every non-NaN half (from the exact values: loadH adds the offset, which turns -0 into +0)
  for (int i = 0; i < 65536; i++) a[size_t(i)] = scalar::halfToFloat(uint16_t(i));
  std::vector<uint16_t> back(65536);
  k.storeH(a.data(), back.data(), 65536, 1.0f, 0.0f);
  for (int i = 0; i < 65536; i++) {
    const bool nan = ((i & 0x7c00) == 0x7c00 && (i & 0x3ff)) || i == 0x8000;  // storeH adds 0: -0 -> +0
    if (!nan && back[size_t(i)] != uint16_t(i)) {
      std::printf("FAIL %s half round trip 0x%04x -> 0x%04x\n", name, i, back[size_t(i)]);
      failures++;
      break;
    }
  }
}

}  // namespace

int main() {
  int tested = 0;
  for (int opt : {0, 1, 2, 3}) {
    Isa isa;
    if (!selectIsa(opt, &isa)) continue;
    testIsa(isa);
    std::printf("%s checked\n", isaName(isa));
    tested++;
  }
  std::printf("%d instruction sets, %d failures\n", tested, failures);
  return failures ? 1 : 0;
}
