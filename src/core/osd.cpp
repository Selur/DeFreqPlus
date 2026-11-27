// SPDX-License-Identifier: GPL-2.0-or-later
#include "osd.hpp"

#include <cstdio>

#include "font.hpp"
#include "scalar.hpp"

namespace defreq {

namespace {

constexpr int kGlyphs = int(sizeof(kFont) / sizeof(kFont[0]));

// Character cell (cx, cy) of 10x20 pixels: text 250 (8 bit), background darkened to 3/4, as info.h.
void drawChar(uint8_t* p, ptrdiff_t stride, const Format& f, int cx, int cy, int num) {
  const int x0 = cx * 10, y0 = cy * 20;
  for (int ty = 0; ty < 20 && y0 + ty < f.height; ty++) {
    uint8_t* row = p + stride * (y0 + ty);
    for (int tx = 0; tx < 10 && x0 + tx < f.width; tx++) {
      const int x = x0 + tx;
      const bool on = (kFont[num][ty] & (1 << (15 - tx))) != 0;
      if (f.isFloat()) {
        float v = f.bits == 32 ? reinterpret_cast<float*>(row)[x] : scalar::halfToFloat(reinterpret_cast<uint16_t*>(row)[x]);
        v = on ? 250.0f / 255.0f : v * 0.75f;
        if (f.bits == 32)
          reinterpret_cast<float*>(row)[x] = v;
        else
          reinterpret_cast<uint16_t*>(row)[x] = scalar::floatToHalf(v);
      } else if (f.bits == 8) {
        row[x] = on ? uint8_t(250) : uint8_t((row[x] * 3) >> 2);
      } else {
        uint16_t& s = reinterpret_cast<uint16_t*>(row)[x];
        s = on ? uint16_t(250 << (f.bits - 8)) : uint16_t((s * 3) >> 2);
      }
    }
  }
}

void drawString(uint8_t* p, ptrdiff_t stride, const Format& f, int cx, int cy, const char* s) {
  for (; *s && cx * 10 < f.width; ++s, ++cx) {
    const int num = *s - ' ';
    if (num >= 0 && num < kGlyphs) drawChar(p, stride, f, cx, cy, num);
  }
}

}  // namespace

void drawInfo(uint8_t* luma, ptrdiff_t stride, const Format& f, const Params& p, const Result& r) {
  static const char* const suffix[4] = {"", "2", "3", "4"};
  const int x0 = f.width / 20 + 1;
  int y0 = 0;
  char buf[64];
  drawString(luma, stride, f, x0, y0++, "DeFreq peaks:");
  for (int k = 0; k < 4; k++) {
    if (!p.win[k].active()) continue;
    const Peak& pk = r.peaks[k];
    std::snprintf(buf, sizeof(buf), "x%s=%.1f y%s=%.1f", suffix[k], pk.fx, suffix[k], pk.fy);
    drawString(luma, stride, f, x0, y0++, buf);
    std::snprintf(buf, sizeof(buf), pk.sharp > p.win[k].sharp ? "SHARP%s=%.1f" : "sharp%s=%.1f", suffix[k], pk.sharp);
    drawString(luma, stride, f, x0, y0++, buf);
  }
}

}  // namespace defreq
