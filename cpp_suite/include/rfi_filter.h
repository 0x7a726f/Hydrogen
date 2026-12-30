#pragma once

#include <cstdint>
#include <vector>
#include "config.h"

namespace astro {

class RFIFilter {
public:
    // Scans for narrow-band and multi-scale RFI spikes (plus dropouts) and interpolates them out.
    // Optional passband_mask excludes IF roll-off skirts; protect_hi_window protects 21-cm emission;
    // out_flagged_mask reports excised bin positions for downstream weighting.
    static std::vector<double> mitigate(
        const std::vector<double>& power,
        const std::vector<double>& freqs_mhz,
        const AstroConfig& config,
        int& out_num_rfi,
        const std::vector<uint8_t>* passband_mask = nullptr,
        bool protect_hi_window = true,
        std::vector<uint8_t>* out_flagged_mask = nullptr
    );
};

} // namespace astro
