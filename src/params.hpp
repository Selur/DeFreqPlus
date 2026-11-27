// SPDX-License-Identifier: GPL-2.0-or-later
// Parameters of DeFreq (names and defaults of DeFreq 0.7), shared by the AviSynth+ and VapourSynth interfaces.
#pragma once

#include <stdexcept>
#include <string>

namespace defreq {

// Named argument access of a host.
class Args {
 public:
  virtual ~Args() = default;
  virtual bool has(const char* name) const = 0;
  virtual int i(const char* name, int def) const = 0;
  virtual double f(const char* name, double def) const = 0;
  virtual bool b(const char* name, bool def) const = 0;
};

// Search window in percent of the spectrum: fx 0..100 (horizontal), fy -100..100 (vertical), half sizes dx, dy.
struct Window {
  float fx = 0, fy = 0, dx = 1.5f, dy = 2.0f, sharp = 50.0f;
  bool active() const { return fx > 0 || fy != 0; }
};

struct Params {
  Window win[4];
  float cutx = 0, cuty = 0;
  int plane = 0;
  int show = 0;  // 0 = filter, 1 = spectrum, 2 = spectrum averaged over the frames requested so far
  bool info = false;
  bool measure = true;
  int opt = -1;  // -1 = best instruction set, 0 = C, 1 = SSE4.1, 2 = AVX2, 3 = NEON
};

inline Params buildParams(const Args& a) {
  Params p;
  static const char* const names[4][5] = {{"fx", "fy", "dx", "dy", "sharp"},
                                          {"fx2", "fy2", "dx2", "dy2", "sharp2"},
                                          {"fx3", "fy3", "dx3", "dy3", "sharp3"},
                                          {"fx4", "fy4", "dx4", "dy4", "sharp4"}};
  for (int k = 0; k < 4; k++) {
    Window& w = p.win[k];
    w.fx = float(a.f(names[k][0], k == 0 ? 10.0 : 0.0));
    w.fy = float(a.f(names[k][1], k == 0 ? -10.0 : 0.0));
    w.dx = float(a.f(names[k][2], 1.5));
    w.dy = float(a.f(names[k][3], 2.0));
    w.sharp = float(a.f(names[k][4], 50.0));
  }
  p.cutx = float(a.f("cutx", 0.0));
  p.cuty = float(a.f("cuty", 0.0));
  p.plane = a.i("plane", 0);
  p.show = a.i("show", 0);
  p.info = a.b("info", false);
  p.measure = a.b("measure", true);
  p.opt = a.i("opt", -1);

  auto bad = [](const std::string& m) { throw std::runtime_error("DeFreq: " + m); };
  for (const Window& w : p.win) {
    if (!(w.fx >= 0 && w.fx <= 100)) bad("fx, fx2, fx3, fx4 must be from 0.0 to 100.0");
    if (!(w.fy >= -100 && w.fy <= 100)) bad("fy, fy2, fy3, fy4 must be from -100.0 to 100.0");
    if (!(w.dx >= 0 && w.dx <= 50)) bad("dx, dx2, dx3, dx4 must be from 0.0 to 50.0");
    if (!(w.dy >= 0 && w.dy <= 50)) bad("dy, dy2, dy3, dy4 must be from 0.0 to 50.0");
  }
  if (!(p.cutx >= 0 && p.cutx <= 300)) bad("cutx must be from 0.0 to 300.0");
  if (!(p.cuty >= 0 && p.cuty <= 300)) bad("cuty must be from 0.0 to 300.0");
  if (p.plane < 0 || p.plane > 2) bad("plane must be 0 (Y), 1 (U) or 2 (V)");
  if (p.show < 0 || p.show > 2) bad("show must be 0, 1 or 2");
  if (p.opt < -1 || p.opt > 3) bad("opt must be -1, 0, 1, 2 or 3");
  return p;
}

}  // namespace defreq
