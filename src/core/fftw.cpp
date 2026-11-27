// SPDX-License-Identifier: GPL-2.0-or-later
#include "fftw.hpp"

namespace defreq {

std::mutex& fftwPlanMutex() {
  static std::mutex m;
  return m;
}

}  // namespace defreq
