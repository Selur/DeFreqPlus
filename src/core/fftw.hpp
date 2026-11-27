// SPDX-License-Identifier: GPL-2.0-or-later
// FFTW 3 (single precision), linked statically (tools/build_fftw.py).
#pragma once

#include <mutex>

#include <fftw3.h>

namespace defreq {

// Planning and destroying plans is not thread-safe in FFTW; execution is.
std::mutex& fftwPlanMutex();

}  // namespace defreq
