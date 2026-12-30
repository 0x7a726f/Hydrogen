#include "dc_excision.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace astro {

static double calculate_median_inplace(std::vector<double>& v) {
    if (v.empty()) return 0.0;
    const size_t n = v.size();
    const size_t mid = n / 2;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
    if (n % 2 != 0) {
        return v[mid];
    }
    auto left_max = std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid));
    return 0.5 * (*left_max + v[mid]);
}

std::vector<double> DCExcision::excise(
    const std::vector<double>& power,
    const AstroConfig& config,
    DCExcisionInfo& out_info
) {
    const int nfft = static_cast<int>(power.size());
    std::vector<double> clean_power = power;

    out_info = DCExcisionInfo{};
    out_info.dc_center_freq_mhz = config.center_freq_hz / 1e6;
    if (nfft == 0) {
        return clean_power;
    }

    const int dc_bin = nfft / 2;
    out_info.dc_bin = dc_bin;
    out_info.excised_mask.assign(static_cast<size_t>(nfft), 0);

    // Respect disabled DC excision (dc_clear_hz <= 0): do not force-clear bins
    if (!std::isfinite(config.dc_clear_hz) || config.dc_clear_hz <= 0.0 ||
        !std::isfinite(config.sample_rate_hz) || config.sample_rate_hz <= 0.0) {
        out_info.start_bin = -1;
        out_info.end_bin = -1;
        out_info.cleared_bins = 0;
        out_info.cleared_bandwidth_khz = 0.0;
        return clean_power;
    }

    const double bin_res_hz = config.sample_rate_hz / static_cast<double>(nfft);
    const int min_half_bins = window_mainlobe_half_bins(config.window);
    const double raw_half = std::ceil((config.dc_clear_hz * 0.5) / bin_res_hz);
    const double clamped_half = std::isfinite(raw_half)
        ? std::clamp(std::max(raw_half, static_cast<double>(min_half_bins)), 1.0, static_cast<double>(nfft))
        : static_cast<double>(nfft);
    const int half_width_bins = static_cast<int>(clamped_half);
    const int guard_bins = std::min(nfft, std::max(4, half_width_bins * 2));

    const int start_dc = std::max(0, dc_bin - half_width_bins);
    const int end_dc = std::min(nfft - 1, dc_bin + half_width_bins);

    out_info.start_bin = start_dc;
    out_info.end_bin = end_dc;
    for (int idx = start_dc; idx <= end_dc; ++idx) {
        out_info.excised_mask[static_cast<size_t>(idx)] = 1;
    }

    const int left_start = std::max(0, start_dc - guard_bins);
    const int right_end = std::min(nfft, end_dc + 1 + guard_bins);

    std::vector<double> left_guard_db;
    std::vector<double> right_guard_db;
    left_guard_db.reserve(static_cast<size_t>(std::max(0, start_dc - left_start)));
    right_guard_db.reserve(static_cast<size_t>(std::max(0, right_end - (end_dc + 1))));

    double sum_x_left = 0.0;
    for (int i = left_start; i < start_dc; ++i) {
        const double p = power[static_cast<size_t>(i)];
        if (std::isfinite(p) && p > 0.0) {
            left_guard_db.push_back(10.0 * std::log10(std::max(1e-30, p)));
            sum_x_left += static_cast<double>(i);
        }
    }

    double sum_x_right = 0.0;
    for (int i = end_dc + 1; i < right_end; ++i) {
        const double p = power[static_cast<size_t>(i)];
        if (std::isfinite(p) && p > 0.0) {
            right_guard_db.push_back(10.0 * std::log10(std::max(1e-30, p)));
            sum_x_right += static_cast<double>(i);
        }
    }

    // Interpolate across the DC notch in log/dB space so tilted passbands interpolate
    // smoothly without convexity error, then convert back via 10^(db / 10).
    if (!left_guard_db.empty() && !right_guard_db.empty()) {
        const double x_left = sum_x_left / static_cast<double>(left_guard_db.size());
        const double x_right = sum_x_right / static_cast<double>(right_guard_db.size());
        const double left_db = calculate_median_inplace(left_guard_db);
        const double right_db = calculate_median_inplace(right_guard_db);
        const double inv_span = 1.0 / std::max(1e-9, x_right - x_left);
        for (int idx = start_dc; idx <= end_dc; ++idx) {
            const double alpha = (static_cast<double>(idx) - x_left) * inv_span;
            const double interp_db = left_db + alpha * (right_db - left_db);
            clean_power[static_cast<size_t>(idx)] = std::pow(10.0, interp_db * 0.1);
        }
    } else {
        std::vector<double> fallback_db;
        fallback_db.reserve(left_guard_db.size() + right_guard_db.size());
        fallback_db.insert(fallback_db.end(), left_guard_db.begin(), left_guard_db.end());
        fallback_db.insert(fallback_db.end(), right_guard_db.begin(), right_guard_db.end());
        if (fallback_db.empty()) {
            fallback_db.reserve(static_cast<size_t>(nfft));
            for (int i = 0; i < nfft; ++i) {
                const double p = power[static_cast<size_t>(i)];
                if (std::isfinite(p) && p > 0.0) {
                    fallback_db.push_back(10.0 * std::log10(std::max(1e-30, p)));
                }
            }
        }
        const double fill_val = fallback_db.empty()
            ? 0.0
            : std::pow(10.0, calculate_median_inplace(fallback_db) * 0.1);
        for (int idx = start_dc; idx <= end_dc; ++idx) {
            clean_power[static_cast<size_t>(idx)] = fill_val;
        }
    }

    const int count = end_dc - start_dc + 1;
    out_info.cleared_bins = count;
    out_info.cleared_bandwidth_khz = static_cast<double>(count) * bin_res_hz * 1e-3;

    return clean_power;
}

} // namespace astro
