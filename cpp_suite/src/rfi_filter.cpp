#include "rfi_filter.h"
#include "simd_dsp.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace astro {

static double calc_median_inplace(std::vector<double>& v) {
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

static inline double calc_median_buf(double* buf, int count) {
    if (count <= 0) return 0.0;
    if (count == 1) return buf[0];
    const int mid = count / 2;
    std::nth_element(buf, buf + mid, buf + count);
    if (count % 2 != 0) return buf[mid];
    const double left_max = *std::max_element(buf, buf + mid);
    return 0.5 * (left_max + buf[mid]);
}

static inline double calc_median_15(const double* src) {
    double win[15];
    std::memcpy(win, src, 15 * sizeof(double));
    std::nth_element(win, win + 7, win + 15);
    return win[7];
}

// Unreplicated boundary window median over [max(0, center_idx - 7), min(nfft - 1, center_idx + 7)]
// Avoids edge replication where a bin-0 or bin-(nfft-1) spike would replicate itself 8 times and become its own median.
static inline double calc_median_boundary(const double* src, int nfft, int center_idx) {
    double win[15] = {};
    const int lo = std::max(0, center_idx - 7);
    const int hi = std::min(nfft - 1, center_idx + 7);
    int count = 0;
    for (int idx = lo; idx <= hi; ++idx) {
        win[count++] = src[idx];
    }
    return calc_median_buf(win, count);
}

// Arbitrary small-radius unreplicated median (used for wider BH CW reference inside hi_window)
static inline double calc_median_radius(const double* src, int nfft, int center_idx, int radius) {
    double win[31] = {};
    const int safe_rad = std::clamp(radius, 1, 15);
    const int lo = std::max(0, center_idx - safe_rad);
    const int hi = std::min(nfft - 1, center_idx + safe_rad);
    int count = 0;
    for (int idx = lo; idx <= hi; ++idx) {
        win[count++] = src[idx];
    }
    return calc_median_buf(win, count);
}

// Unbiased single-bin thermal noise dispersion in dB via lag-6 difference MAD,
// falling back to lags 4..1 scaled by exact window bin-autocorrelation sqrt(2 * (1 - rho(lag))).
static double estimate_unbiased_sigma_db(
    const double* pdb_ptr,
    const double* pwr_ptr,
    const uint8_t* valid_mask,
    int nfft,
    const AstroConfig& config
) {
    thread_local std::vector<double> diffs;
    static constexpr int kLags[5] = {6, 4, 3, 2, 1};

    int best_lag = 0;
    size_t best_count = 0;
    double best_sigma = -1.0;

    for (int lag : kLags) {
        diffs.clear();
        if (diffs.capacity() < static_cast<size_t>(nfft)) {
            diffs.reserve(static_cast<size_t>(nfft));
        }

        int clean_run = 0;
        for (int i = 0; i < nfft; ++i) {
            const bool ok = (valid_mask[i] != 0) &&
                            std::isfinite(pwr_ptr[i]) && pwr_ptr[i] > 0.0 &&
                            std::isfinite(pdb_ptr[i]);
            if (ok) {
                ++clean_run;
                if (clean_run >= lag + 1) {
                    diffs.push_back(pdb_ptr[i] - pdb_ptr[i - lag]);
                }
            } else {
                clean_run = 0;
            }
        }

        if (diffs.empty()) continue;

        const double med_d = calc_median_inplace(diffs);
        for (double& d : diffs) {
            d = std::abs(d - med_d);
        }
        const double mad_d = calc_median_inplace(diffs);
        const double rho = (lag >= 5)
            ? 0.0
            : window_autocorr_lag(config.window, lag, config.enable_welch_overlap);
        const double denom = std::sqrt(2.0 * std::max(0.05, 1.0 - rho));
        const double sigma = 1.4826 * mad_d / denom;

        // Prefer the largest lag with enough contiguous samples; otherwise keep the best available.
        if (diffs.size() >= 16) {
            return std::max(1e-4, sigma);
        }
        if (diffs.size() > best_count || best_lag == 0) {
            best_lag = lag;
            best_count = diffs.size();
            best_sigma = sigma;
        }
    }

    if (best_sigma >= 0.0) {
        return std::max(1e-4, best_sigma);
    }
    return 1e-4;
}

#ifdef __AVX2__
static inline void avx2_cas(__m256d& a, __m256d& b) {
    __m256d lo = _mm256_min_pd(a, b);
    __m256d hi = _mm256_max_pd(a, b);
    a = lo;
    b = hi;
}

// 4-wide AVX2 Batcher Odd-Even Merge sorting network for 15-element median (output in lane index 7).
// Treats implicit 16th lane as +infinity (all compare-swaps with index 15 omitted).
static inline __m256d calc_median_15_avx2_4x(const double* src_minus_7) {
    __m256d w0  = _mm256_loadu_pd(src_minus_7 + 0);
    __m256d w1  = _mm256_loadu_pd(src_minus_7 + 1);
    __m256d w2  = _mm256_loadu_pd(src_minus_7 + 2);
    __m256d w3  = _mm256_loadu_pd(src_minus_7 + 3);
    __m256d w4  = _mm256_loadu_pd(src_minus_7 + 4);
    __m256d w5  = _mm256_loadu_pd(src_minus_7 + 5);
    __m256d w6  = _mm256_loadu_pd(src_minus_7 + 6);
    __m256d w7  = _mm256_loadu_pd(src_minus_7 + 7);
    __m256d w8  = _mm256_loadu_pd(src_minus_7 + 8);
    __m256d w9  = _mm256_loadu_pd(src_minus_7 + 9);
    __m256d w10 = _mm256_loadu_pd(src_minus_7 + 10);
    __m256d w11 = _mm256_loadu_pd(src_minus_7 + 11);
    __m256d w12 = _mm256_loadu_pd(src_minus_7 + 12);
    __m256d w13 = _mm256_loadu_pd(src_minus_7 + 13);
    __m256d w14 = _mm256_loadu_pd(src_minus_7 + 14);

    // Stage p=1, k=1
    avx2_cas(w0, w1);   avx2_cas(w2, w3);   avx2_cas(w4, w5);   avx2_cas(w6, w7);
    avx2_cas(w8, w9);   avx2_cas(w10, w11); avx2_cas(w12, w13);

    // Stage p=2, k=2 then k=1
    avx2_cas(w0, w2);   avx2_cas(w1, w3);   avx2_cas(w4, w6);   avx2_cas(w5, w7);
    avx2_cas(w8, w10);  avx2_cas(w9, w11);  avx2_cas(w12, w14);
    avx2_cas(w1, w2);   avx2_cas(w5, w6);   avx2_cas(w9, w10);  avx2_cas(w13, w14);

    // Stage p=4, k=4, k=2, k=1
    avx2_cas(w0, w4);   avx2_cas(w1, w5);   avx2_cas(w2, w6);   avx2_cas(w3, w7);
    avx2_cas(w8, w12);  avx2_cas(w9, w13);  avx2_cas(w10, w14);
    avx2_cas(w2, w4);   avx2_cas(w3, w5);   avx2_cas(w10, w12); avx2_cas(w11, w13);
    avx2_cas(w1, w2);   avx2_cas(w3, w4);   avx2_cas(w5, w6);
    avx2_cas(w9, w10);  avx2_cas(w11, w12); avx2_cas(w13, w14);

    // Final merge p=8 (pruned to wires affecting index 7)
    avx2_cas(w0, w8);   avx2_cas(w1, w9);   avx2_cas(w2, w10);  avx2_cas(w3, w11);
    avx2_cas(w4, w12);  avx2_cas(w5, w13);  avx2_cas(w6, w14);
    avx2_cas(w4, w8);   avx2_cas(w5, w9);   avx2_cas(w6, w10);  avx2_cas(w7, w11);
    avx2_cas(w2, w4);   avx2_cas(w3, w5);   avx2_cas(w6, w8);   avx2_cas(w7, w9);
    avx2_cas(w10, w12); avx2_cas(w11, w13);
    // For k=1 in final stage, only (7, 8) modifies element 7
    __m256d lo7 = _mm256_min_pd(w7, w8);
    return lo7;
}
#endif

std::vector<double> RFIFilter::mitigate(
    const std::vector<double>& power,
    const std::vector<double>& freqs_mhz,
    const AstroConfig& config,
    int& out_num_rfi,
    const std::vector<uint8_t>* passband_mask_in,
    bool protect_hi_window,
    std::vector<uint8_t>* out_flagged_mask
) {
    const int nfft = static_cast<int>(power.size());
    std::vector<double> clean_power = power;
    out_num_rfi = 0;
    if (out_flagged_mask) {
        out_flagged_mask->assign(static_cast<size_t>(std::max(0, nfft)), 0);
    }
    if (nfft < 32 || static_cast<int>(freqs_mhz.size()) != nfft) return clean_power;

    if (!std::isfinite(config.rfi_threshold_mad) || config.rfi_threshold_mad <= 0.0) {
        return clean_power;
    }

    thread_local std::vector<uint8_t> passband_mask;
    thread_local std::vector<uint8_t> hi_window;
    thread_local std::vector<uint8_t> valid_mask;
    passband_mask.assign(static_cast<size_t>(nfft), 1);
    hi_window.assign(static_cast<size_t>(nfft), 0);
    valid_mask.assign(static_cast<size_t>(nfft), 0);

    if (passband_mask_in != nullptr && static_cast<int>(passband_mask_in->size()) == nfft) {
        for (int i = 0; i < nfft; ++i) {
            passband_mask[static_cast<size_t>(i)] = ((*passband_mask_in)[static_cast<size_t>(i)] != 0) ? 1 : 0;
        }
    } else {
        const double safe_edge_frac = std::isfinite(config.passband_edge_fraction)
            ? std::clamp(config.passband_edge_fraction, 0.0, 0.45)
            : 0.08;
        const int edge_bins = static_cast<int>(nfft * safe_edge_frac);
        for (int i = 0; i < edge_bins && i < nfft; ++i) {
            passband_mask[static_cast<size_t>(i)] = 0;
        }
        for (int i = std::max(0, nfft - edge_bins); i < nfft; ++i) {
            passband_mask[static_cast<size_t>(i)] = 0;
        }
    }

    if (protect_hi_window) {
        const double hi_half_width_mhz = std::isfinite(config.hi_protection_half_width_khz)
            ? (std::max(0.0, config.hi_protection_half_width_khz) / 1e3)
            : 0.0;
        const double hi_lo = HYDROGEN_REST_FREQ_MHZ - hi_half_width_mhz;
        const double hi_hi = HYDROGEN_REST_FREQ_MHZ + hi_half_width_mhz;
        for (int i = 0; i < nfft; ++i) {
            const double f = freqs_mhz[static_cast<size_t>(i)];
            if (f >= hi_lo && f <= hi_hi) {
                hi_window[static_cast<size_t>(i)] = 1;
            }
        }
    }

    int pb_first = -1;
    int pb_last = -1;
    int valid_cnt = 0;
    for (int i = 0; i < nfft; ++i) {
        const size_t idx = static_cast<size_t>(i);
        if (passband_mask[idx]) {
            if (pb_first < 0) pb_first = i;
            pb_last = i;
            if (!hi_window[idx]) {
                valid_mask[idx] = 1;
                ++valid_cnt;
            }
        }
    }
    if (pb_first < 0 || valid_cnt < 4) {
        return clean_power;
    }

    // Transform power to homoscedastic log/dB space so passband gain variation (2-10x across
    // crests/troughs) yields uniform noise dispersion everywhere.
    thread_local std::vector<double> tl_p_db;
    thread_local std::vector<double> tl_residuals;
    thread_local std::vector<double> tl_residuals_valid;
    thread_local std::vector<uint8_t> core_rfi;
    thread_local std::vector<uint8_t> is_rfi;
    thread_local std::vector<int> tl_rfi_indices;

    tl_p_db.resize(static_cast<size_t>(nfft));
    tl_residuals.resize(static_cast<size_t>(nfft));
    SimdDsp::power_to_db_f64(power.data(), tl_p_db.data(), static_cast<size_t>(nfft), 1e-30);
    // Clamp +Inf/NaN dB values to finite range so (pdb - median) never creates NaN for nth_element
    for (int idx = 0; idx < nfft; ++idx) {
        if (!std::isfinite(tl_p_db[static_cast<size_t>(idx)])) {
            tl_p_db[static_cast<size_t>(idx)] = (tl_p_db[static_cast<size_t>(idx)] > 0.0) ? 3000.0 : -300.0;
        }
    }

    const double* pdb_ptr = tl_p_db.data();
    double* res_ptr = tl_residuals.data();

    // Rolling median-15 filter in dB space (AVX2 Batcher sorting network for interior)
    for (int i = 0; i < 7; ++i) {
        res_ptr[i] = pdb_ptr[i] - calc_median_boundary(pdb_ptr, nfft, i);
    }
    int i = 7;
#ifdef __AVX2__
    for (; i + 11 <= nfft; i += 4) {
        __m256d med = calc_median_15_avx2_4x(pdb_ptr + i - 7);
        __m256d val = _mm256_loadu_pd(pdb_ptr + i);
        _mm256_storeu_pd(res_ptr + i, _mm256_sub_pd(val, med));
    }
#endif
    for (; i <= nfft - 8; ++i) {
        res_ptr[i] = pdb_ptr[i] - calc_median_15(pdb_ptr + i - 7);
    }
    for (; i < nfft; ++i) {
        res_ptr[i] = pdb_ptr[i] - calc_median_boundary(pdb_ptr, nfft, i);
    }

    // Center residuals on valid continuum bins
    tl_residuals_valid.clear();
    if (tl_residuals_valid.capacity() < static_cast<size_t>(nfft)) {
        tl_residuals_valid.reserve(static_cast<size_t>(nfft));
    }
    for (int idx = 0; idx < nfft; ++idx) {
        if (valid_mask[static_cast<size_t>(idx)] &&
            std::isfinite(power[static_cast<size_t>(idx)]) &&
            power[static_cast<size_t>(idx)] > 0.0 &&
            std::isfinite(res_ptr[idx])) {
            tl_residuals_valid.push_back(res_ptr[idx]);
        }
    }
    const double med_res = tl_residuals_valid.empty() ? 0.0 : calc_median_inplace(tl_residuals_valid);

    // Unbiased single-bin dB noise dispersion via lag-6 difference MAD (with lag 1..4 autocorr fallback)
    const double sigma_db = estimate_unbiased_sigma_db(
        pdb_ptr, power.data(), valid_mask.data(), nfft, config
    );

    const double threshold = config.rfi_threshold_mad * sigma_db;
    const double dropout_thresh = std::max(8.0 * sigma_db, 4.0);
    core_rfi.assign(static_cast<size_t>(nfft), 0);
    is_rfi.assign(static_cast<size_t>(nfft), 0);

    // -------------------------------------------------------------------------
    // Pass A: Narrowband continuum spike check (rolling median-15) + negative dropouts
    // -------------------------------------------------------------------------
    for (int idx = 0; idx < nfft; ++idx) {
        const size_t u = static_cast<size_t>(idx);
        const bool bad_power = (!std::isfinite(power[u]) || power[u] <= 0.0);
        if (passband_mask[u] && bad_power) {
            is_rfi[u] = 1;
            if (valid_mask[u]) core_rfi[u] = 1;
            continue;
        }
        if (valid_mask[u]) {
            const double centered = res_ptr[idx] - med_res;
            if (centered > threshold || centered < -dropout_thresh) {
                core_rfi[u] = 1;
                is_rfi[u] = 1;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Pass B: Medium-width continuum RFI (~25 kHz strided running median)
    // Catches digital / NBFM spurs wider than 8 bins outside the H I window (< 1 ms)
    // -------------------------------------------------------------------------
    double bin_hz = 0.0;
    if (std::isfinite(config.sample_rate_hz) && config.sample_rate_hz > 0.0) {
        bin_hz = config.sample_rate_hz / static_cast<double>(nfft);
    } else if (nfft >= 2) {
        bin_hz = std::abs(freqs_mhz.back() - freqs_mhz.front()) * 1e6 / static_cast<double>(nfft - 1);
    }

    if (bin_hz > 0.0 && nfft >= 64) {
        const int raw_win_bins = static_cast<int>(std::lround(25000.0 / bin_hz));
        if (raw_win_bins >= 19) {
            const int max_win = std::min(255, std::max(21, (pb_last - pb_first + 1) / 6));
            int win_bins = std::clamp(raw_win_bins, 21, max_win);
            if (win_bins % 2 == 0) ++win_bins;
            const int half_w = win_bins / 2;
            const int stride = std::max(1, half_w / 4);
            const int sub_step = std::max(1, win_bins / 31);

            thread_local std::vector<int> anchors;
            thread_local std::vector<double> anchor_med;
            thread_local std::vector<double> wide_res;
            anchors.clear();
            anchor_med.clear();

            for (int c = pb_first; c < pb_last; c += stride) {
                anchors.push_back(c);
            }
            anchors.push_back(pb_last);
            anchor_med.resize(anchors.size(), 0.0);

            double sample_buf[64];
            for (size_t a = 0; a < anchors.size(); ++a) {
                const int c = anchors[a];
                const int lo = std::max(pb_first, c - half_w);
                const int hi = std::min(pb_last, c + half_w);
                int cnt = 0;
                for (int k = lo; k <= hi && cnt < 64; k += sub_step) {
                    const size_t ku = static_cast<size_t>(k);
                    if (passband_mask[ku] && std::isfinite(power[ku]) && power[ku] > 0.0) {
                        sample_buf[cnt++] = pdb_ptr[k];
                    }
                }
                if (cnt == 0) {
                    anchor_med[a] = pdb_ptr[c];
                } else {
                    anchor_med[a] = calc_median_buf(sample_buf, cnt);
                }
            }

            wide_res.assign(static_cast<size_t>(nfft), 0.0);
            tl_residuals_valid.clear();
            size_t seg = 0;
            for (int idx = pb_first; idx <= pb_last; ++idx) {
                while (seg + 1 < anchors.size() && idx > anchors[seg + 1]) ++seg;
                double base_w = anchor_med[seg];
                if (seg + 1 < anchors.size()) {
                    const int c0 = anchors[seg];
                    const int c1 = anchors[seg + 1];
                    const double t = (c1 > c0)
                        ? (static_cast<double>(idx - c0) / static_cast<double>(c1 - c0))
                        : 0.0;
                    base_w = anchor_med[seg] + t * (anchor_med[seg + 1] - anchor_med[seg]);
                }
                const double rw = pdb_ptr[idx] - base_w;
                wide_res[static_cast<size_t>(idx)] = rw;
                if (valid_mask[static_cast<size_t>(idx)] &&
                    std::isfinite(power[static_cast<size_t>(idx)]) &&
                    power[static_cast<size_t>(idx)] > 0.0 &&
                    std::isfinite(rw)) {
                    tl_residuals_valid.push_back(rw);
                }
            }

            if (tl_residuals_valid.size() >= 16) {
                const double med_w = calc_median_inplace(tl_residuals_valid);
                for (double& r : tl_residuals_valid) r = std::abs(r - med_w);
                const double mad_w = calc_median_inplace(tl_residuals_valid);
                // Protect against noiseless continuum ripple curvature while preserving thermal sensitivity
                const double sigma_wide = std::max(sigma_db, 1.4826 * mad_w);
                const double thresh_wide = config.rfi_threshold_mad * sigma_wide;
                const double run_floor = std::max(0.85 * thresh_wide, 3.5 * sigma_wide);
                const double single_wide = std::max(1.15 * thresh_wide, 5.5 * sigma_wide);
                const double drop_wide = std::max(8.0 * sigma_wide, 4.0);

                for (int idx = pb_first; idx <= pb_last; ) {
                    const size_t u = static_cast<size_t>(idx);
                    const double rw = wide_res[u] - med_w;
                    if (valid_mask[u] && rw > run_floor) {
                        const int r_start = idx;
                        int r_end = idx;
                        double peak_rw = rw;
                        while (r_end + 1 <= pb_last &&
                               valid_mask[static_cast<size_t>(r_end + 1)] &&
                               (wide_res[static_cast<size_t>(r_end + 1)] - med_w) > run_floor) {
                            ++r_end;
                            peak_rw = std::max(peak_rw, wide_res[static_cast<size_t>(r_end)] - med_w);
                        }
                        const int r_width = r_end - r_start + 1;
                        if ((r_width >= 3 && peak_rw > thresh_wide) || peak_rw > single_wide) {
                            for (int k = r_start; k <= r_end; ++k) {
                                core_rfi[static_cast<size_t>(k)] = 1;
                                is_rfi[static_cast<size_t>(k)] = 1;
                            }
                        }
                        idx = r_end + 1;
                    } else {
                        if (valid_mask[u] && rw < -drop_wide) {
                            core_rfi[u] = 1;
                            is_rfi[u] = 1;
                        }
                        ++idx;
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Dilate flagged continuum RFI runs by +/- 1 bin (clamped to valid_mask/passband)
    // -------------------------------------------------------------------------
    for (int idx = 0; idx < nfft; ++idx) {
        if (!core_rfi[static_cast<size_t>(idx)]) continue;
        if (idx - 1 >= 0 && valid_mask[static_cast<size_t>(idx - 1)]) {
            is_rfi[static_cast<size_t>(idx - 1)] = 1;
        }
        if (idx + 1 < nfft && valid_mask[static_cast<size_t>(idx + 1)]) {
            is_rfi[static_cast<size_t>(idx + 1)] = 1;
        }
    }

    // -------------------------------------------------------------------------
    // Window-aware in-window CW birdie excision (when protect_hi_window == true)
    // Allows contiguous CW runs up to 2 * M_win above max(10 * sigma_db, 5.0 dB),
    // provided sharp CW-like flanks (> 2.5 dB drop within M_win bins on both edges),
    // then dilates by +/- M_win to eliminate window sidelobe shoulders.
    // -------------------------------------------------------------------------
    if (protect_hi_window) {
        const int m_win = window_mainlobe_half_bins(config.window);
        const int max_cw_width = 2 * m_win;
        const double cw_thresh_db = std::max(10.0 * sigma_db, 5.0);
        // For Blackman-Harris (max_cw_width = 8), a 15-bin median can be contaminated by an 8-bin CW run;
        // use a 19-bin (radius 9) local median inside hi_window so 8 < 10 bins remain uncontaminated.
        const bool need_wider_cw_med = (max_cw_width >= 7);

        auto cw_residual = [&](int idx) -> double {
            if (!need_wider_cw_med) {
                return res_ptr[idx] - med_res;
            }
            return (pdb_ptr[idx] - calc_median_radius(pdb_ptr, nfft, idx, 9)) - med_res;
        };

        for (int idx = pb_first; idx <= pb_last; ) {
            const size_t u = static_cast<size_t>(idx);
            if (passband_mask[u] && hi_window[u] && cw_residual(idx) > cw_thresh_db) {
                const int run_start = idx;
                int run_end = idx;
                while (run_end + 1 <= pb_last &&
                       passband_mask[static_cast<size_t>(run_end + 1)] &&
                       hi_window[static_cast<size_t>(run_end + 1)] &&
                       cw_residual(run_end + 1) > cw_thresh_db) {
                    ++run_end;
                }
                const int run_width = run_end - run_start + 1;
                if (run_width <= max_cw_width) {
                    bool sharp_left = (run_start == 0);
                    if (!sharp_left) {
                        const int l_lo = std::max(0, run_start - m_win);
                        double min_l = pdb_ptr[run_start - 1];
                        for (int k = l_lo; k < run_start; ++k) {
                            min_l = std::min(min_l, pdb_ptr[k]);
                        }
                        sharp_left = ((pdb_ptr[run_start] - min_l) > 2.5);
                    }

                    bool sharp_right = (run_end == nfft - 1);
                    if (!sharp_right) {
                        const int r_hi = std::min(nfft - 1, run_end + m_win);
                        double min_r = pdb_ptr[run_end + 1];
                        for (int k = run_end + 1; k <= r_hi; ++k) {
                            min_r = std::min(min_r, pdb_ptr[k]);
                        }
                        sharp_right = ((pdb_ptr[run_end] - min_r) > 2.5);
                    }

                    if (sharp_left && sharp_right) {
                        const int dil_lo = std::max(0, run_start - m_win);
                        const int dil_hi = std::min(nfft - 1, run_end + m_win);
                        for (int k = dil_lo; k <= dil_hi; ++k) {
                            if (passband_mask[static_cast<size_t>(k)]) {
                                is_rfi[static_cast<size_t>(k)] = 1;
                            }
                        }
                    }
                }
                idx = run_end + 1;
            } else {
                ++idx;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Collect all flagged indices and interpolate across each contiguous run
    // using the median of 3-5 clean guard bins on each side in dB space.
    // -------------------------------------------------------------------------
    tl_rfi_indices.clear();
    if (tl_rfi_indices.capacity() < static_cast<size_t>(nfft)) {
        tl_rfi_indices.reserve(static_cast<size_t>(nfft));
    }
    for (int idx = 0; idx < nfft; ++idx) {
        if (is_rfi[static_cast<size_t>(idx)]) {
            tl_rfi_indices.push_back(idx);
        }
    }

    out_num_rfi = static_cast<int>(tl_rfi_indices.size());
    if (out_flagged_mask) {
        *out_flagged_mask = is_rfi;
    }

    constexpr int kMaxGuardBins = 5;
    for (size_t k = 0; k < tl_rfi_indices.size(); ) {
        const int run_start = tl_rfi_indices[k];
        int run_end = run_start;
        while (k + 1 < tl_rfi_indices.size() && tl_rfi_indices[k + 1] == run_end + 1) {
            run_end = tl_rfi_indices[++k];
        }
        ++k;

        double left_vals[kMaxGuardBins];
        double left_pos_sum = 0.0;
        int left_cnt = 0;
        for (int p = run_start - 1; p >= 0 && left_cnt < kMaxGuardBins; --p) {
            if (left_cnt >= 3 && (run_start - p) > 16) break;
            const size_t pu = static_cast<size_t>(p);
            if (!is_rfi[pu] && std::isfinite(power[pu]) && power[pu] > 0.0) {
                left_vals[left_cnt++] = pdb_ptr[p];
                left_pos_sum += static_cast<double>(p);
            }
        }

        double right_vals[kMaxGuardBins];
        double right_pos_sum = 0.0;
        int right_cnt = 0;
        for (int p = run_end + 1; p < nfft && right_cnt < kMaxGuardBins; ++p) {
            if (right_cnt >= 3 && (p - run_end) > 16) break;
            const size_t pu = static_cast<size_t>(p);
            if (!is_rfi[pu] && std::isfinite(power[pu]) && power[pu] > 0.0) {
                right_vals[right_cnt++] = pdb_ptr[p];
                right_pos_sum += static_cast<double>(p);
            }
        }

        const bool has_left = (left_cnt > 0);
        const bool has_right = (right_cnt > 0);
        if (!has_left && !has_right) continue;

        if (!has_left) {
            const double fill_db = calc_median_buf(right_vals, right_cnt);
            const double fill_p = std::pow(10.0, fill_db * 0.1);
            for (int idx = run_start; idx <= run_end; ++idx) {
                clean_power[static_cast<size_t>(idx)] = fill_p;
            }
        } else if (!has_right) {
            const double fill_db = calc_median_buf(left_vals, left_cnt);
            const double fill_p = std::pow(10.0, fill_db * 0.1);
            for (int idx = run_start; idx <= run_end; ++idx) {
                clean_power[static_cast<size_t>(idx)] = fill_p;
            }
        } else {
            const double db_l = calc_median_buf(left_vals, left_cnt);
            const double db_r = calc_median_buf(right_vals, right_cnt);
            const double x_l = left_pos_sum / static_cast<double>(left_cnt);
            const double x_r = right_pos_sum / static_cast<double>(right_cnt);
            const double inv_span = 1.0 / std::max(1e-9, x_r - x_l);
            for (int idx = run_start; idx <= run_end; ++idx) {
                const double t = (static_cast<double>(idx) - x_l) * inv_span;
                const double interp_db = db_l + t * (db_r - db_l);
                clean_power[static_cast<size_t>(idx)] = std::pow(10.0, interp_db * 0.1);
            }
        }
    }

    return clean_power;
}

} // namespace astro
