// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <cstddef>
#include <cstdint>

#include "defreq.hpp"

namespace defreq {

// The peak list of DeFreq 0.7's info=true on the luma plane (f: format of that plane), clipped to the plane.
void drawInfo(uint8_t* luma, ptrdiff_t stride, const Format& f, const Params& p, const Result& r);

}  // namespace defreq
