#include "dsp_pipeline.h"
#include "baseline_fitter.h"
#include "sidecar_reader.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace {

static void safe_localtime_dsp(std::time_t tt, std::tm& out) {
#ifdef _WIN32
    localtime_s(&out, &tt);
#else
    localtime_r(&tt, &out);
#endif
}

static std::string format_iso_now_dsp() {
    auto now = std::chrono::system_clock::now();
    std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_now{};
    safe_localtime_dsp(tt, tm_now);
    char buf[64];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%S", &tm_now);
    return std::string(buf);
}

static double median_inplace(std::vector<double>& v) {
    if (v.empty()) return 0.0;
    const size_t n = v.size();
    const size_t mid = n / 2;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
    if ((n & 1u) != 0u) {
        return v[mid];
    }
    auto left_max = std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid));
    return 0.5 * (*left_max + v[mid]);
}

static bool rf_params_match(const astro::HardwarePassbandReference& ref,
                            uint32_t fs_hz, float gain_db, bool auto_gain, bool bias_tee) {
    if (!ref.valid || ref.norm_gain_linear.empty() || ref.fft_size <= 0) return false;
    if (ref.sample_rate_hz != fs_hz) return false;
    if (ref.auto_gain != auto_gain) return false;
    if (ref.bias_tee != bias_tee) return false;
    if (std::abs(ref.gain_db - gain_db) > 0.25f) return false;
    return true;
}

template <typename T>
static void excise_dc_notch_to_double(const T* src, int n, std::vector<double>& dst) {
    dst.resize(static_cast<size_t>(n));
    for (int k = 0; k < n; ++k) {
        const double v = static_cast<double>(src[k]);
        dst[static_cast<size_t>(k)] = (std::isfinite(v) && v > 1e-14) ? v : 1e-14;
    }
    if (n < 16) return;

    const int dc = n / 2;
    const int lo = std::max(0, dc - 3);
    const int hi = std::min(n - 1, dc + 3);

    std::vector<double> left_sh, right_sh;
    for (int k = std::max(0, lo - 4); k < lo; ++k) {
        left_sh.push_back(dst[static_cast<size_t>(k)]);
    }
    for (int k = hi + 1; k <= std::min(n - 1, hi + 4); ++k) {
        right_sh.push_back(dst[static_cast<size_t>(k)]);
    }
    if (left_sh.empty() || right_sh.empty()) return;

    const double lv = median_inplace(left_sh);
    const double rv = median_inplace(right_sh);
    const int span = hi - lo + 2;
    for (int k = lo; k <= hi; ++k) {
        const double t = static_cast<double>(k - lo + 1) / static_cast<double>(span);
        dst[static_cast<size_t>(k)] = std::max(1e-14, lv + t * (rv - lv));
    }
}

static void catmull_rom_upsample(
    const std::vector<double>& mx,
    const std::vector<double>& mz,
    int n,
    std::vector<double>& out
) {
    out.resize(static_cast<size_t>(n));
    const int m = static_cast<int>(mx.size());
    if (m <= 0) {
        std::fill(out.begin(), out.end(), 0.0);
        return;
    }
    if (m == 1) {
        std::fill(out.begin(), out.end(), mz[0]);
        return;
    }

    int seg = 0;
    for (int k = 0; k < n; ++k) {
        const double x = static_cast<double>(k);
        if (x <= mx[0]) {
            out[static_cast<size_t>(k)] = mz[0];
            continue;
        }
        if (x >= mx[static_cast<size_t>(m - 1)]) {
            out[static_cast<size_t>(k)] = mz[static_cast<size_t>(m - 1)];
            continue;
        }
        while (seg + 1 < m - 1 && mx[static_cast<size_t>(seg + 1)] < x) {
            ++seg;
        }
        const double x1 = mx[static_cast<size_t>(seg)];
        const double x2 = mx[static_cast<size_t>(seg + 1)];
        const double denom = std::max(1e-9, x2 - x1);
        const double t = std::clamp((x - x1) / denom, 0.0, 1.0);
        const double t2 = t * t;
        const double t3 = t2 * t;

        const double y0 = mz[static_cast<size_t>(std::max(0, seg - 1))];
        const double y1 = mz[static_cast<size_t>(seg)];
        const double y2 = mz[static_cast<size_t>(seg + 1)];
        const double y3 = mz[static_cast<size_t>(std::min(m - 1, seg + 2))];

        out[static_cast<size_t>(k)] = 0.5 * (
            (2.0 * y1) +
            (-y0 + y2) * t +
            (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3) * t2 +
            (-y0 + 3.0 * y1 - 3.0 * y2 + y3) * t3
        );
    }
}

// Fast macro-binned 3rd-order Whittaker solver (D3^T D3 via solve_heptadiagonal_symmetric)
static void solve_fast_macro_whittaker_d3(
    const std::vector<double>& p_lin_clean,
    uint64_t center_freq_hz,
    uint32_t sample_rate_hz,
    int target_m,
    double lambda,
    double asym_p,
    bool mask_hi_line,
    bool apply_twicing,
    std::vector<double>& out_db
) {
    const int n = static_cast<int>(p_lin_clean.size());
    out_db.resize(static_cast<size_t>(n));
    if (n <= 0) return;

    if (n < 8) {
        for (int k = 0; k < n; ++k) {
            out_db[static_cast<size_t>(k)] = 10.0 * std::log10(std::max(1e-14, p_lin_clean[static_cast<size_t>(k)]));
        }
        return;
    }

    const int m = std::clamp(target_m, 4, std::min(n, target_m));
    std::vector<double> m_x(static_cast<size_t>(m), 0.0);
    std::vector<double> m_y(static_cast<size_t>(m), -120.0);
    std::vector<double> base_w(static_cast<size_t>(m), 0.0);
    std::vector<double> bin_scratch;
    bin_scratch.reserve(static_cast<size_t>(n / m + 4));

    const double start_f = static_cast<double>(center_freq_hz) - 0.5 * static_cast<double>(sample_rate_hz);
    const double step_f = (sample_rate_hz > 0) ? (static_cast<double>(sample_rate_hz) / static_cast<double>(n)) : 0.0;
    const bool check_hi = mask_hi_line && (sample_rate_hz > 0);

    int unmasked_bins = 0;
    for (int b = 0; b < m; ++b) {
        const int i0 = (b * n) / m;
        const int i1 = std::max(i0 + 1, ((b + 1) * n) / m);
        m_x[static_cast<size_t>(b)] = 0.5 * static_cast<double>(i0 + i1 - 1);

        bin_scratch.clear();
        for (int i = i0; i < i1 && i < n; ++i) {
            if (check_hi) {
                const double f_hz = start_f + static_cast<double>(i) * step_f;
                if (std::abs(f_hz - SdrConstants::HI_REST_FREQ_HZ) <= 190000.0) {
                    continue;
                }
            }
            const double v = p_lin_clean[static_cast<size_t>(i)];
            if (std::isfinite(v) && v > 0.0) {
                bin_scratch.push_back(v);
            }
        }

        if (!bin_scratch.empty()) {
            const double med_lin = median_inplace(bin_scratch);
            m_y[static_cast<size_t>(b)] = 10.0 * std::log10(std::max(1e-14, med_lin));
            base_w[static_cast<size_t>(b)] = 1.0;
            ++unmasked_bins;
        }
    }

    // Fallback if entire span was masked (e.g. ultra-narrow Fs centered directly on H I)
    if (unmasked_bins < 4) {
        for (int b = 0; b < m; ++b) {
            const int i0 = (b * n) / m;
            const int i1 = std::max(i0 + 1, ((b + 1) * n) / m);
            bin_scratch.clear();
            for (int i = i0; i < i1 && i < n; ++i) {
                bin_scratch.push_back(std::max(1e-14, p_lin_clean[static_cast<size_t>(i)]));
            }
            const double med_lin = bin_scratch.empty() ? 1e-14 : median_inplace(bin_scratch);
            m_y[static_cast<size_t>(b)] = 10.0 * std::log10(std::max(1e-14, med_lin));
            base_w[static_cast<size_t>(b)] = 1.0;
        }
    } else {
        // Fill masked macro-bins with nearest-neighbor linear interpolation for clean initialization
        int last_valid = -1;
        for (int b = 0; b < m; ++b) {
            if (base_w[static_cast<size_t>(b)] > 0.0) {
                if (last_valid < 0) {
                    for (int j = 0; j < b; ++j) m_y[static_cast<size_t>(j)] = m_y[static_cast<size_t>(b)];
                } else if (b > last_valid + 1) {
                    const double y0 = m_y[static_cast<size_t>(last_valid)];
                    const double y1 = m_y[static_cast<size_t>(b)];
                    const double span = static_cast<double>(b - last_valid);
                    for (int j = last_valid + 1; j < b; ++j) {
                        const double t = static_cast<double>(j - last_valid) / span;
                        m_y[static_cast<size_t>(j)] = y0 + t * (y1 - y0);
                    }
                }
                last_valid = b;
            }
        }
        if (last_valid >= 0 && last_valid < m - 1) {
            for (int j = last_valid + 1; j < m; ++j) {
                m_y[static_cast<size_t>(j)] = m_y[static_cast<size_t>(last_valid)];
            }
        }
    }

    // Build 3rd-order difference matrix D3^T D3 (stencil {-1, +3, -3, +1})
    std::vector<double> s_d(static_cast<size_t>(m), 0.0);
    std::vector<double> s_e1(static_cast<size_t>(std::max(1, m - 1)), 0.0);
    std::vector<double> s_e2(static_cast<size_t>(std::max(1, m - 2)), 0.0);
    std::vector<double> s_e3(static_cast<size_t>(std::max(1, m - 3)), 0.0);
    static constexpr double c3[4] = {-1.0, 3.0, -3.0, 1.0};
    for (int k = 0; k <= m - 4; ++k) {
        for (int a = 0; a < 4; ++a) {
            s_d[static_cast<size_t>(k + a)] += c3[a] * c3[a];
            if (a + 1 < 4) s_e1[static_cast<size_t>(k + a)] += c3[a] * c3[a + 1];
            if (a + 2 < 4) s_e2[static_cast<size_t>(k + a)] += c3[a] * c3[a + 2];
            if (a + 3 < 4) s_e3[static_cast<size_t>(k + a)] += c3[a] * c3[a + 3];
        }
    }

    const double safe_lam = std::max(1.0, lambda);
    std::vector<double> A_d(static_cast<size_t>(m), 0.0);
    std::vector<double> A_e1(static_cast<size_t>(std::max(1, m - 1)), 0.0);
    std::vector<double> A_e2(static_cast<size_t>(std::max(1, m - 2)), 0.0);
    std::vector<double> A_e3(static_cast<size_t>(std::max(1, m - 3)), 0.0);
    for (int i = 0; i < m - 1; ++i) A_e1[static_cast<size_t>(i)] = safe_lam * s_e1[static_cast<size_t>(i)];
    for (int i = 0; i < m - 2; ++i) A_e2[static_cast<size_t>(i)] = safe_lam * s_e2[static_cast<size_t>(i)];
    for (int i = 0; i < m - 3; ++i) A_e3[static_cast<size_t>(i)] = safe_lam * s_e3[static_cast<size_t>(i)];

    std::vector<double> w = base_w;
    std::vector<double> rhs(static_cast<size_t>(m), 0.0);
    std::vector<double> z(static_cast<size_t>(m), 0.0);
    std::vector<double> z_prev(static_cast<size_t>(m), 0.0);

    const bool huber_mode = (std::abs(asym_p - 0.5) < 0.01);
    const double p_clamped = std::clamp(asym_p, 1e-3, 0.999);
    const int max_iters = huber_mode ? 5 : 8;

    for (int iter = 0; iter < max_iters; ++iter) {
        for (int b = 0; b < m; ++b) {
            A_d[static_cast<size_t>(b)] = w[static_cast<size_t>(b)] + safe_lam * s_d[static_cast<size_t>(b)] + 1e-12;
            rhs[static_cast<size_t>(b)] = w[static_cast<size_t>(b)] * m_y[static_cast<size_t>(b)];
        }
        astro::solve_heptadiagonal_symmetric(
            m, A_d.data(), A_e1.data(), A_e2.data(), A_e3.data(), rhs.data(), z.data()
        );

        if (iter >= 1) {
            double max_dz = 0.0;
            for (int b = 0; b < m; ++b) {
                max_dz = std::max(max_dz, std::abs(z[static_cast<size_t>(b)] - z_prev[static_cast<size_t>(b)]));
            }
            if (max_dz < 1e-3) break;
        }
        if (iter + 1 >= max_iters) break;
        z_prev = z;

        if (huber_mode) {
            std::vector<double> res;
            res.reserve(static_cast<size_t>(m));
            for (int b = 0; b < m; ++b) {
                if (base_w[static_cast<size_t>(b)] > 0.0) {
                    res.push_back(m_y[static_cast<size_t>(b)] - z[static_cast<size_t>(b)]);
                }
            }
            const double med_r = median_inplace(res);
            for (double& rv : res) rv = std::abs(rv - med_r);
            const double mad_s = std::max(1e-3, 1.4826 * median_inplace(res));
            const double delta = 1.345 * mad_s;
            for (int b = 0; b < m; ++b) {
                if (base_w[static_cast<size_t>(b)] > 0.0) {
                    const double a = std::abs(m_y[static_cast<size_t>(b)] - z[static_cast<size_t>(b)]);
                    w[static_cast<size_t>(b)] = base_w[static_cast<size_t>(b)] * ((a <= delta) ? 1.0 : (delta / a));
                } else {
                    w[static_cast<size_t>(b)] = 0.0;
                }
            }
        } else {
            for (int b = 0; b < m; ++b) {
                if (base_w[static_cast<size_t>(b)] > 0.0) {
                    const double aw = (m_y[static_cast<size_t>(b)] > z[static_cast<size_t>(b)])
                        ? p_clamped
                        : (1.0 - p_clamped);
                    w[static_cast<size_t>(b)] = base_w[static_cast<size_t>(b)] * 2.0 * aw;
                } else {
                    w[static_cast<size_t>(b)] = 0.0;
                }
            }
        }
    }

    if (apply_twicing && huber_mode) {
        std::vector<double> dz(static_cast<size_t>(m), 0.0);
        for (int b = 0; b < m; ++b) {
            A_d[static_cast<size_t>(b)] = w[static_cast<size_t>(b)] + safe_lam * s_d[static_cast<size_t>(b)] + 1e-12;
            rhs[static_cast<size_t>(b)] = w[static_cast<size_t>(b)] * (m_y[static_cast<size_t>(b)] - z[static_cast<size_t>(b)]);
        }
        astro::solve_heptadiagonal_symmetric(
            m, A_d.data(), A_e1.data(), A_e2.data(), A_e3.data(), rhs.data(), dz.data()
        );
        for (int b = 0; b < m; ++b) {
            z[static_cast<size_t>(b)] += dz[static_cast<size_t>(b)];
        }
    }

    catmull_rom_upsample(m_x, z, n, out_db);
}

} // namespace

DspPipeline::DspPipeline() {
    std::lock_guard<std::mutex> lock(dsp_mutex_);
    rebuild_plans();
}

DspPipeline::~DspPipeline() {
    std::lock_guard<std::mutex> lock(dsp_mutex_);
    if (fft_cfg_) {
        free(fft_cfg_);
        fft_cfg_ = nullptr;
    }
}

void DspPipeline::set_fft_size(int size) {
    // M8: Clamp before rounding up to even to prevent signed int overflow at INT_MAX
    size = std::clamp(size, 16, 1 << 20);
    size = (size + 1) & ~1;
    std::lock_guard<std::mutex> dsp_lock(dsp_mutex_);
    if (size != fft_size_.load(std::memory_order_relaxed)) {
        fft_size_.store(size, std::memory_order_release);
        rebuild_plans();
        {
            std::lock_guard<std::mutex> sample_lock(sample_mutex_);
            sample_buffer_.clear();
            sample_buffer_.reserve(static_cast<size_t>(size) * 2 * 8);
            has_new_samples_ = false;
        }
        flush();
    }
}

void DspPipeline::set_averaging(float factor) {
    if (!std::isfinite(factor)) return;
    avg_factor_.store(std::clamp(factor, 0.0f, 0.95f), std::memory_order_relaxed);
}

void DspPipeline::flush() {
    need_flush_.store(true, std::memory_order_release);
}

void DspPipeline::rebuild_plans() {
    if (fft_cfg_) {
        free(fft_cfg_);
        fft_cfg_ = nullptr;
    }

    const int n_pts = fft_size_.load(std::memory_order_relaxed);
    fft_cfg_ = kiss_fft_alloc(n_pts, 0, nullptr, nullptr);
    fft_in_.resize(n_pts);
    fft_out_.resize(n_pts);
    power_raw_.resize(n_pts);
    fft_mag_linear_.resize(n_pts);
    power_linear_raw_.resize(n_pts, 0.0f);
    power_linear_smooth_.assign(n_pts, 1e-12f);
    power_smooth_.assign(n_pts, -120.0f);
    power_linear_integ_.assign(n_pts, 0.0);
    integ_frame_count_ = 0;
    integ_duration_s_ = 0.0;
    live_bg_db_.assign(n_pts, -120.0f);
    live_bg_linear_.assign(n_pts, 1e-12);
    flattened_db_.assign(n_pts, 0.0f);
    has_live_bg_ = false;
    active_bg_source_ = astro::LiveBgSource::None;
    last_bg_update_ = {};
    scratch_u8_.resize(static_cast<size_t>(n_pts) * 2 * 4);
    telemetry_scratch_.reserve(static_cast<size_t>(n_pts));
    has_smooth_ = false;

    update_window();
}

void DspPipeline::update_window() {
    const int n_pts = fft_size_.load(std::memory_order_relaxed);
    window_scaled_.resize(n_pts);
    // Periodic (DFT-even) Hann window: 0.5 * (1 - cos(2*pi*n / N))
    const double inv_n = 2.0 * M_PI / static_cast<double>(std::max(1, n_pts));
    const float inv_128 = 1.0f / 128.0f;
    double sum_w = 0.0;

    for (int n = 0; n < n_pts; ++n) {
        float w = 0.5f * (1.0f - static_cast<float>(std::cos(static_cast<double>(n) * inv_n)));
        sum_w += static_cast<double>(w);
        // Pre-scale by 1/128 for direct AVX multiplication with (u8 - 127.5)
        window_scaled_[n] = w * inv_128;
    }
    // Coherent window sum so full-scale complex tone (|I|,|Q| -> 1.0) maps to 0.0 dBFS
    coh_gain_sum_ = std::max(1.0, sum_w);
}

void DspPipeline::feed_samples(const uint8_t* data, size_t length) {
    // M8: Enforce even I/Q byte alignment so odd transfers never swap I and Q channels
    length &= ~size_t(1);
    if (!data || length == 0) return;

    std::lock_guard<std::mutex> lock(sample_mutex_);
    const size_t needed_bytes = static_cast<size_t>(fft_size_.load(std::memory_order_acquire)) * 2;
    if (needed_bytes == 0) return;
    const size_t max_bytes = needed_bytes * 8;

    if (length >= max_bytes) {
        // Keep the most recent 8 FFT frames in the bounded rolling buffer
        sample_buffer_.assign(data + (length - max_bytes), data + length);
    } else {
        sample_buffer_.insert(sample_buffer_.end(), data, data + length);
        if (sample_buffer_.size() > max_bytes) {
            const size_t excess = (sample_buffer_.size() - max_bytes) & ~size_t(1);
            const size_t keep = sample_buffer_.size() - excess;
            std::memmove(sample_buffer_.data(), sample_buffer_.data() + excess, keep);
            sample_buffer_.resize(keep);
        }
    }
    if (sample_buffer_.size() >= needed_bytes) {
        has_new_samples_ = true;
    }
}

void DspPipeline::compute_telemetry(const std::vector<float>& power, float& out_peak_db, double& out_peak_freq,
                                    uint64_t center_freq_hz, uint32_t sample_rate_hz) {
    const int n = static_cast<int>(power.size());
    if (n <= 0) {
        out_peak_db = -140.0f;
        out_peak_freq = static_cast<double>(center_freq_hz);
        return;
    }

    const int dc_bin = n / 2;
    const int dc_lo = (n >= 64) ? std::max(0, dc_bin - 3) : -1;
    const int dc_hi = (n >= 64) ? std::min(n - 1, dc_bin + 3) : -1;
    const int skirt = (n >= 64) ? static_cast<int>(std::floor(static_cast<double>(n) * 0.06)) : 0;
    const int k_start = std::clamp(skirt, 0, std::max(0, n - 1));
    const int k_end = std::clamp(n - 1 - skirt, k_start, n - 1);

    // Peak detection excluding center DC notch bins [n/2 - 3 .. n/2 + 3] and outer 6% IF skirts
    int peak_idx = -1;
    float max_pwr = -999.0f;
    for (int k = k_start; k <= k_end; ++k) {
        if (k >= dc_lo && k <= dc_hi) continue;
        const float v = power[static_cast<size_t>(k)];
        if (std::isfinite(v) && (peak_idx < 0 || v > max_pwr)) {
            max_pwr = v;
            peak_idx = k;
        }
    }
    if (peak_idx < 0) {
        peak_idx = 0;
        max_pwr = std::isfinite(power[0]) ? power[0] : -140.0f;
        for (int k = 1; k < n; ++k) {
            const float v = power[static_cast<size_t>(k)];
            if (std::isfinite(v) && v > max_pwr) {
                max_pwr = v;
                peak_idx = k;
            }
        }
    }

    out_peak_db = max_pwr;
    const double start_f = static_cast<double>(center_freq_hz) - (static_cast<double>(sample_rate_hz) / 2.0);
    const double step_f = static_cast<double>(sample_rate_hz) / static_cast<double>(n);
    out_peak_freq = start_f + static_cast<double>(peak_idx) * step_f;

    // Median noise floor over interior bins (excluding skirts and DC notch)
    telemetry_scratch_.clear();
    const int stride = std::max(1, (k_end - k_start + 1) / 256);
    for (int k = k_start; k <= k_end; k += stride) {
        if (k >= dc_lo && k <= dc_hi) continue;
        const float v = power[static_cast<size_t>(k)];
        if (std::isfinite(v)) {
            telemetry_scratch_.push_back(v);
        }
    }
    if (telemetry_scratch_.empty()) {
        for (int k = 0; k < n; ++k) {
            const float v = power[static_cast<size_t>(k)];
            if (std::isfinite(v)) {
                telemetry_scratch_.push_back(v);
            }
        }
    }

    float median_db = -120.0f;
    if (!telemetry_scratch_.empty()) {
        const size_t mid_idx = telemetry_scratch_.size() / 2;
        std::nth_element(telemetry_scratch_.begin(),
                         telemetry_scratch_.begin() + static_cast<std::ptrdiff_t>(mid_idx),
                         telemetry_scratch_.end());
        median_db = telemetry_scratch_[mid_idx];
    }

    // Analytical Gamma-median bias correction:
    // + (10 * log10(e)) / (3 * k_eff) where k_eff = (1 + alpha) / (1 - alpha), or +1.5917 dB at alpha == 0
    const double alpha = std::clamp(static_cast<double>(avg_factor_.load(std::memory_order_relaxed)), 0.0, 0.95);
    const double gamma_bias_db = (alpha <= 1e-4)
        ? 1.591745
        : ((10.0 * 0.4342944819032518) / (3.0 * ((1.0 + alpha) / (1.0 - alpha))));

    const float noise_floor = median_db + static_cast<float>(gamma_bias_db);
    noise_floor_db_.store(noise_floor, std::memory_order_relaxed);
    const float snr = std::max(0.0f, max_pwr - noise_floor);
    snr_db_.store(snr, std::memory_order_relaxed);
}

bool DspPipeline::ref_matches_current_rf_locked(const astro::HardwarePassbandReference& ref) const {
    return rf_params_match(ref, rf_fs_hz_, rf_gain_db_, rf_auto_gain_, rf_bias_tee_);
}

bool DspPipeline::build_hardware_ref_from_integrator_locked(
    astro::LiveBgSource source,
    astro::HardwarePassbandReference& out_ref
) const {
    const int n = fft_size_.load(std::memory_order_relaxed);
    if (n < 16) return false;

    std::vector<double> p_clean;
    if (integ_frame_count_ > 0 && power_linear_integ_.size() == static_cast<size_t>(n)) {
        std::vector<double> mean_lin(static_cast<size_t>(n));
        const double inv_cnt = 1.0 / static_cast<double>(integ_frame_count_);
        for (int k = 0; k < n; ++k) {
            mean_lin[static_cast<size_t>(k)] = power_linear_integ_[static_cast<size_t>(k)] * inv_cnt;
        }
        excise_dc_notch_to_double(mean_lin.data(), n, p_clean);
    } else if (has_smooth_ && power_linear_smooth_.size() == static_cast<size_t>(n)) {
        excise_dc_notch_to_double(power_linear_smooth_.data(), n, p_clean);
    } else {
        return false;
    }

    // Lightly denoise narrow thermal noise & spurs with high-resolution D3 Whittaker + twicing
    // while faithfully preserving passband shape, IF skirts, and coaxial standing-wave ripples
    std::vector<double> smooth_db;
    const int m_ref = std::min(128, std::max(8, n / 4));
    solve_fast_macro_whittaker_d3(
        p_clean, rf_fc_hz_, rf_fs_hz_, m_ref, 10.0, 0.5, false, true, smooth_db
    );

    std::vector<double> g_lin(static_cast<size_t>(n), 1.0);
    for (int k = 0; k < n; ++k) {
        const double v = std::pow(10.0, smooth_db[static_cast<size_t>(k)] * 0.1);
        g_lin[static_cast<size_t>(k)] = (std::isfinite(v) && v > 0.0) ? v : 1e-14;
    }

    // Normalize median = 1.0 over usable passband (excluding outer 8% skirts and DC notch)
    const int skirt = (n >= 64) ? static_cast<int>(std::floor(static_cast<double>(n) * 0.08)) : 0;
    const int k_start = std::clamp(skirt, 0, n - 1);
    const int k_end = std::clamp(n - 1 - skirt, k_start, n - 1);
    const int dc = n / 2;

    std::vector<double> pb_vals;
    pb_vals.reserve(static_cast<size_t>(k_end - k_start + 1));
    for (int k = k_start; k <= k_end; ++k) {
        if (n >= 64 && k >= dc - 3 && k <= dc + 3) continue;
        pb_vals.push_back(g_lin[static_cast<size_t>(k)]);
    }
    if (pb_vals.empty()) return false;

    const double med_g = median_inplace(pb_vals);
    if (!std::isfinite(med_g) || med_g <= 0.0) return false;
    const double inv_med = 1.0 / med_g;

    for (int k = 0; k < n; ++k) {
        g_lin[static_cast<size_t>(k)] = std::max(1e-6, g_lin[static_cast<size_t>(k)] * inv_med);
    }

    out_ref.valid = true;
    out_ref.source = source;
    out_ref.ref_center_freq_hz = rf_fc_hz_;
    out_ref.sample_rate_hz = rf_fs_hz_;
    out_ref.gain_db = rf_gain_db_;
    out_ref.auto_gain = rf_auto_gain_;
    out_ref.bias_tee = rf_bias_tee_;
    out_ref.fft_size = n;
    out_ref.integration_s = integ_duration_s_;
    out_ref.timestamp_iso = format_iso_now_dsp();
    out_ref.norm_gain_linear = std::move(g_lin);
    return true;
}

void DspPipeline::update_live_background_locked(uint64_t center_freq_hz, uint32_t sample_rate_hz) {
    const int n = static_cast<int>(power_linear_smooth_.size());
    if (n <= 0 || power_smooth_.size() != static_cast<size_t>(n)) return;

    const auto now = std::chrono::steady_clock::now();
    if (!rf_state_initialized_) {
        rf_fc_hz_ = center_freq_hz;
        rf_fs_hz_ = sample_rate_hz;
        if (rf_settled_since_.time_since_epoch().count() == 0) {
            rf_settled_since_ = now;
        }
    } else if (rf_settled_since_.time_since_epoch().count() == 0) {
        rf_settled_since_ = now;
    }

    const bool need_model_refresh =
        !has_live_bg_ ||
        live_bg_db_.size() != static_cast<size_t>(n) ||
        live_bg_linear_.size() != static_cast<size_t>(n) ||
        last_bg_update_.time_since_epoch().count() == 0 ||
        std::chrono::duration<double>(now - last_bg_update_).count() >= 0.20;

    if (need_model_refresh) {
        // 1. Passive Automatic Off-Band Reference Capture (silent when off-H I & quiet >= 2.0 s)
        if (auto_offband_ref_enabled_.load(std::memory_order_relaxed) &&
            !rf_auto_gain_ && !rf_is_recording_ &&
            integ_duration_s_ >= 2.0 && integ_frame_count_ > 0 &&
            sample_rate_hz > 0 && n >= 64) {
            const double df_hi = std::abs(static_cast<double>(center_freq_hz) - SdrConstants::HI_REST_FREQ_HZ);
            const double min_off = 0.6 * static_cast<double>(sample_rate_hz);
            const double settled_s = std::chrono::duration<double>(now - rf_settled_since_).count();
            const bool off_hi_band = (df_hi >= min_off && df_hi <= 15e6);
            const bool can_capture =
                !hw_ref_.valid ||
                (hw_ref_.source == astro::LiveBgSource::AutoOffBandRetune &&
                 (!ref_matches_current_rf_locked(hw_ref_) ||
                  hw_ref_.ref_center_freq_hz != center_freq_hz ||
                  integ_duration_s_ >= hw_ref_.integration_s + 0.5));

            if (off_hi_band && settled_s >= 2.0 && can_capture &&
                power_linear_integ_.size() == static_cast<size_t>(n)) {
                // Run quietness check on integrated spectrum:
                // excise DC + evaluate fraction of usable passband bins exceeding +3.5*sigma above smooth trend
                std::vector<double> mean_lin(static_cast<size_t>(n));
                const double inv_cnt = 1.0 / static_cast<double>(integ_frame_count_);
                for (int k = 0; k < n; ++k) {
                    mean_lin[static_cast<size_t>(k)] = power_linear_integ_[static_cast<size_t>(k)] * inv_cnt;
                }
                std::vector<double> integ_clean;
                excise_dc_notch_to_double(mean_lin.data(), n, integ_clean);

                std::vector<double> trend_db;
                solve_fast_macro_whittaker_d3(
                    integ_clean, center_freq_hz, sample_rate_hz,
                    std::min(96, std::max(8, n / 4)), 150.0, 0.5, false, false, trend_db
                );

                const int skirt = static_cast<int>(std::floor(static_cast<double>(n) * 0.08));
                const int dc = n / 2;
                std::vector<double> res;
                res.reserve(static_cast<size_t>(n));
                for (int k = skirt; k < n - skirt; ++k) {
                    if (k >= dc - 3 && k <= dc + 3) continue;
                    const double y_db = 10.0 * std::log10(std::max(1e-14, integ_clean[static_cast<size_t>(k)]));
                    res.push_back(y_db - trend_db[static_cast<size_t>(k)]);
                }

                if (res.size() >= 16) {
                    std::vector<double> res_copy = res;
                    const double med_r = median_inplace(res_copy);
                    for (double& rv : res_copy) rv = std::abs(rv - med_r);
                    const double sigma_r = std::max(0.05, 1.4826 * median_inplace(res_copy));
                    size_t exceed_cnt = 0;
                    for (double rv : res) {
                        if (rv - med_r > 3.5 * sigma_r) {
                            ++exceed_cnt;
                        }
                    }
                    const double outlier_frac = static_cast<double>(exceed_cnt) / static_cast<double>(res.size());
                    if (outlier_frac < 0.05) {
                        astro::HardwarePassbandReference cand;
                        if (build_hardware_ref_from_integrator_locked(
                                astro::LiveBgSource::AutoOffBandRetune, cand)) {
                            hw_ref_ = std::move(cand);
                        }
                    }
                }
            }
        }

        // 2. Excise DC notch (n/2 +/- 3) from current smoothed linear spectrum into scratch array
        std::vector<double> p_clean;
        excise_dc_notch_to_double(power_linear_smooth_.data(), n, p_clean);

        const int skirt = (n >= 64) ? static_cast<int>(std::floor(static_cast<double>(n) * 0.08)) : 0;
        const int k_start = std::clamp(skirt, 0, n - 1);
        const int k_end = std::clamp(n - 1 - skirt, k_start, n - 1);
        const int dc = n / 2;
        const double start_f = static_cast<double>(center_freq_hz) - 0.5 * static_cast<double>(sample_rate_hz);
        const double step_f = (sample_rate_hz > 0) ? (static_cast<double>(sample_rate_hz) / static_cast<double>(n)) : 0.0;

        live_bg_linear_.resize(static_cast<size_t>(n));
        live_bg_db_.resize(static_cast<size_t>(n));

        if (hw_ref_.valid && ref_matches_current_rf_locked(hw_ref_)) {
            // Hardware Passband Reference path: resample if needed + scalar gain via trimmed median on clean bins
            std::vector<double> g_ref;
            if (hw_ref_.fft_size != n || static_cast<int>(hw_ref_.norm_gain_linear.size()) != n) {
                g_ref = astro::SidecarReader::resample_passband_gain(hw_ref_.norm_gain_linear, n);
            } else {
                g_ref = hw_ref_.norm_gain_linear;
            }

            std::vector<double> ratios;
            ratios.reserve(static_cast<size_t>(k_end - k_start + 1));
            for (int k = k_start; k <= k_end; ++k) {
                if (n >= 64 && k >= dc - 3 && k <= dc + 3) continue;
                if (sample_rate_hz > 0) {
                    const double f_hz = start_f + static_cast<double>(k) * step_f;
                    if (std::abs(f_hz - SdrConstants::HI_REST_FREQ_HZ) <= 190000.0) continue;
                }
                const double g = std::max(1e-6, g_ref[static_cast<size_t>(k)]);
                const double r = p_clean[static_cast<size_t>(k)] / g;
                if (std::isfinite(r) && r > 0.0) {
                    ratios.push_back(r);
                }
            }
            if (ratios.empty()) {
                for (int k = 0; k < n; ++k) {
                    const double g = std::max(1e-6, g_ref[static_cast<size_t>(k)]);
                    const double r = p_clean[static_cast<size_t>(k)] / g;
                    if (std::isfinite(r) && r > 0.0) ratios.push_back(r);
                }
            }

            double scalar_gain = 1e-12;
            if (!ratios.empty()) {
                std::sort(ratios.begin(), ratios.end());
                const size_t nr = ratios.size();
                size_t lo_i = (nr >= 10) ? (nr / 10) : 0;
                size_t hi_i = (nr >= 10) ? (nr - nr / 10) : nr;
                if (hi_i <= lo_i) {
                    lo_i = 0;
                    hi_i = nr;
                }
                const size_t mid = lo_i + (hi_i - lo_i) / 2;
                scalar_gain = std::max(1e-14, ratios[mid]);
            }

            for (int k = 0; k < n; ++k) {
                const double bg_lin = std::max(1e-14, scalar_gain * std::max(1e-6, g_ref[static_cast<size_t>(k)]));
                live_bg_linear_[static_cast<size_t>(k)] = bg_lin;
                live_bg_db_[static_cast<size_t>(k)] = static_cast<float>(10.0 * std::log10(bg_lin));
            }
            active_bg_source_ = hw_ref_.source;
        } else {
            // Automatic Self-Calibrated Live Background:
            // Fast m = 96 macro-binned smooth lower-biased D3 Whittaker envelope (p = 0.25),
            // masking 1420.405752 MHz +/- 190 kHz when in-band, + outlier-clipped linear ratio rescaling + EMA 0.25
            std::vector<double> env_db;
            solve_fast_macro_whittaker_d3(
                p_clean, center_freq_hz, sample_rate_hz,
                96, 250.0, 0.25, true, false, env_db
            );

            std::vector<double> bg_shape(static_cast<size_t>(n));
            for (int k = 0; k < n; ++k) {
                const double v = std::pow(10.0, env_db[static_cast<size_t>(k)] * 0.1);
                bg_shape[static_cast<size_t>(k)] = (std::isfinite(v) && v > 1e-14) ? v : 1e-14;
            }

            // Outlier-clipped linear ratio rescaling on clean interior bins
            std::vector<double> ratios;
            ratios.reserve(static_cast<size_t>(k_end - k_start + 1));
            for (int k = k_start; k <= k_end; ++k) {
                if (n >= 64 && k >= dc - 3 && k <= dc + 3) continue;
                if (sample_rate_hz > 0) {
                    const double f_hz = start_f + static_cast<double>(k) * step_f;
                    if (std::abs(f_hz - SdrConstants::HI_REST_FREQ_HZ) <= 190000.0) continue;
                }
                const double r = p_clean[static_cast<size_t>(k)] / bg_shape[static_cast<size_t>(k)];
                if (std::isfinite(r) && r > 0.0) {
                    ratios.push_back(r);
                }
            }

            double scale = 1.0;
            if (!ratios.empty()) {
                std::vector<double> r_copy = ratios;
                const double med_r = median_inplace(r_copy);
                for (double& rv : r_copy) rv = std::abs(rv - med_r);
                const double mad_r = 1.4826 * median_inplace(r_copy);
                const double lo_cut = std::max(0.0, med_r - 3.0 * mad_r);
                const double hi_cut = med_r + 3.0 * mad_r;

                double sum_in = 0.0;
                size_t cnt_in = 0;
                for (double rv : ratios) {
                    if (mad_r <= 1e-12 || (rv >= lo_cut && rv <= hi_cut)) {
                        sum_in += rv;
                        ++cnt_in;
                    }
                }
                scale = (cnt_in > 0) ? (sum_in / static_cast<double>(cnt_in)) : med_r;
                if (!std::isfinite(scale) || scale <= 0.0) scale = 1.0;
            }

            const bool blend_prev =
                has_live_bg_ &&
                active_bg_source_ == astro::LiveBgSource::SelfCalibrated &&
                live_bg_linear_.size() == static_cast<size_t>(n);

            for (int k = 0; k < n; ++k) {
                const double bg_new = std::max(1e-14, bg_shape[static_cast<size_t>(k)] * scale);
                const double bg_lin = blend_prev
                    ? std::max(1e-14, 0.75 * live_bg_linear_[static_cast<size_t>(k)] + 0.25 * bg_new)
                    : bg_new;
                live_bg_linear_[static_cast<size_t>(k)] = bg_lin;
                live_bg_db_[static_cast<size_t>(k)] = static_cast<float>(10.0 * std::log10(bg_lin));
            }
            active_bg_source_ = astro::LiveBgSource::SelfCalibrated;
        }

        has_live_bg_ = true;
        last_bg_update_ = now;
    }

    // Always refresh flattened spectrum every frame for smooth 60 FPS display
    if (has_live_bg_ && live_bg_db_.size() == static_cast<size_t>(n)) {
        flattened_db_.resize(static_cast<size_t>(n));
        for (int k = 0; k < n; ++k) {
            flattened_db_[static_cast<size_t>(k)] =
                power_smooth_[static_cast<size_t>(k)] - live_bg_db_[static_cast<size_t>(k)];
        }
    }
}

bool DspPipeline::get_power_spectrum(std::vector<float>& out_power, float& out_peak_freq, float& out_peak_db,
                                     uint64_t center_freq_hz, uint32_t sample_rate_hz) {
    double peak_freq_hz = 0.0;
    if (!get_power_spectrum(out_power, peak_freq_hz, out_peak_db, center_freq_hz, sample_rate_hz)) {
        return false;
    }
    out_peak_freq = static_cast<float>(peak_freq_hz);
    return true;
}

bool DspPipeline::get_power_spectrum(std::vector<float>& out_power, double& out_peak_freq, float& out_peak_db,
                                     uint64_t center_freq_hz, uint32_t sample_rate_hz) {
    std::lock_guard<std::mutex> dsp_lock(dsp_mutex_);

    const int n_pts = fft_size_.load(std::memory_order_acquire);
    const size_t needed_bytes = static_cast<size_t>(n_pts) * 2;
    size_t hop_bytes = needed_bytes;
    int num_frames = 1;
    size_t total_slice_bytes = needed_bytes;

    {
        std::lock_guard<std::mutex> sample_lock(sample_mutex_);
        if (!has_new_samples_ || sample_buffer_.size() < needed_bytes) {
            return false;
        }
        const size_t avail = sample_buffer_.size();
        // Drain up to 4 non-overlapping frames (if available) or 50%-overlapped frames per GUI tick
        if (avail >= 4 * needed_bytes) {
            hop_bytes = needed_bytes;
            num_frames = 4;
        } else {
            const size_t half_bytes = (needed_bytes / 2) & ~size_t(1);
            if (half_bytes >= 2 && avail >= needed_bytes + half_bytes) {
                hop_bytes = half_bytes;
                num_frames = static_cast<int>(std::min<size_t>(4, 1 + (avail - needed_bytes) / hop_bytes));
            } else {
                hop_bytes = needed_bytes;
                num_frames = 1;
            }
        }
        total_slice_bytes = needed_bytes + static_cast<size_t>(num_frames - 1) * hop_bytes;
        if (scratch_u8_.size() < total_slice_bytes) {
            scratch_u8_.resize(total_slice_bytes);
        }
        std::memcpy(scratch_u8_.data(), sample_buffer_.data(), total_slice_bytes);
        const size_t rem = avail - total_slice_bytes;
        if (rem > 0) {
            std::memmove(sample_buffer_.data(), sample_buffer_.data() + total_slice_bytes, rem);
        }
        sample_buffer_.resize(rem);
        has_new_samples_ = (sample_buffer_.size() >= needed_bytes);
    }

    auto t_start = std::chrono::high_resolution_clock::now();

    const float inv_norm_sq = static_cast<float>(1.0 / (coh_gain_sum_ * coh_gain_sum_));
    if (fft_mag_linear_.size() != static_cast<size_t>(n_pts)) {
        fft_mag_linear_.resize(n_pts);
    }
    if (power_linear_raw_.size() != static_cast<size_t>(n_pts)) {
        power_linear_raw_.resize(n_pts);
        power_linear_smooth_.assign(n_pts, 1e-12f);
    }
    if (power_linear_integ_.size() != static_cast<size_t>(n_pts)) {
        power_linear_integ_.assign(n_pts, 0.0);
        integ_frame_count_ = 0;
        integ_duration_s_ = 0.0;
    }

    const bool do_flush = need_flush_.exchange(false, std::memory_order_acq_rel);
    if (do_flush) {
        std::fill(power_linear_integ_.begin(), power_linear_integ_.end(), 0.0);
        integ_frame_count_ = 0;
        integ_duration_s_ = 0.0;
        has_live_bg_ = false;
        last_bg_update_ = {};
    }

    std::fill(power_linear_raw_.begin(), power_linear_raw_.end(), 0.0f);
    const bool use_avx2_fft = (SimdDsp::detect_cpu_simd() >= SimdDsp::CpuSimdLevel::AVX2);

    // 1-3. Multi-frame windowed FFT & linear power accumulation (up to 4 frames per tick)
    for (int f = 0; f < num_frames; ++f) {
        const uint8_t* frame_u8 = scratch_u8_.data() + static_cast<size_t>(f) * hop_bytes;
        SimdDsp::apply_hann_window_complex_fast(
            frame_u8,
            window_scaled_.data(),
            reinterpret_cast<float*>(fft_in_.data()),
            n_pts
        );

        const float* fft_power_src = nullptr;
        if (use_avx2_fft && SimdDsp::fft_cpx_f32_avx2(reinterpret_cast<float*>(fft_in_.data()), n_pts)) {
            fft_power_src = reinterpret_cast<const float*>(fft_in_.data());
        } else {
            if (!fft_cfg_) {
                return false;
            }
            kiss_fft(fft_cfg_, fft_in_.data(), fft_out_.data());
            fft_power_src = reinterpret_cast<const float*>(fft_out_.data());
        }

        SimdDsp::compute_power_dbfs_avx2(
            fft_power_src,
            power_raw_.data(),
            n_pts,
            inv_norm_sq,
            fft_mag_linear_.data()
        );

        for (int k = 0; k < n_pts; ++k) {
            const float lin_p = fft_mag_linear_[k] * fft_mag_linear_[k];
            power_linear_raw_[k] += lin_p;
            power_linear_integ_[static_cast<size_t>(k)] += static_cast<double>(lin_p);
        }
    }

    if (num_frames > 1) {
        const float inv_f = 1.0f / static_cast<float>(num_frames);
        for (int k = 0; k < n_pts; ++k) {
            power_linear_raw_[k] *= inv_f;
        }
    }

    integ_frame_count_ += static_cast<uint64_t>(num_frames);
    if (sample_rate_hz > 0) {
        const double unique_cpx = static_cast<double>(total_slice_bytes / 2);
        integ_duration_s_ += unique_cpx / static_cast<double>(sample_rate_hz);
    }

    // Track instantaneous FFT peak from the latest frame (power_raw_ / fft_mag_linear_)
    int fft_peak_idx = 0;
    float max_fft_db = -999.0f;
    for (int k = 0; k < n_pts; ++k) {
        if (power_raw_[k] > max_fft_db) {
            max_fft_db = power_raw_[k];
            fft_peak_idx = k;
        }
    }
    fft_peak_db_.store(max_fft_db, std::memory_order_relaxed);
    fft_peak_mag_.store(fft_mag_linear_[fft_peak_idx], std::memory_order_relaxed);
    const double start_f = static_cast<double>(center_freq_hz) - (static_cast<double>(sample_rate_hz) / 2.0);
    const double step_f = static_cast<double>(sample_rate_hz) / static_cast<double>(n_pts);
    fft_peak_freq_.store(start_f + static_cast<double>(fft_peak_idx) * step_f, std::memory_order_relaxed);

    // 4. Exponential Smoothing in linear power (unbiased noise PSD estimator) -> dBFS
    const float cur_avg = avg_factor_.load(std::memory_order_relaxed);
    if (do_flush || !has_smooth_) {
        std::memcpy(power_linear_smooth_.data(), power_linear_raw_.data(), static_cast<size_t>(n_pts) * sizeof(float));
        if (num_frames == 1) {
            std::memcpy(power_smooth_.data(), power_raw_.data(), static_cast<size_t>(n_pts) * sizeof(float));
        } else {
            int k = 0;
#if defined(__AVX2__)
            const __m256 v_eps = _mm256_set1_ps(1e-14f);
            for (; k + 8 <= n_pts; k += 8) {
                __m256 pwr = _mm256_add_ps(_mm256_loadu_ps(power_linear_smooth_.data() + k), v_eps);
                _mm256_storeu_ps(power_smooth_.data() + k, SimdDsp::fast_10log10_avx2(pwr));
            }
#endif
            for (; k < n_pts; ++k) {
                power_smooth_[k] = SimdDsp::fast_10log10_scalar(power_linear_smooth_[k] + 1e-14f);
            }
        }
    } else {
        SimdDsp::apply_smoothing_avx2(power_linear_smooth_.data(), power_linear_raw_.data(), n_pts, cur_avg);
        int k = 0;
#if defined(__AVX2__)
        const __m256 v_eps = _mm256_set1_ps(1e-14f);
        for (; k + 8 <= n_pts; k += 8) {
            __m256 pwr = _mm256_add_ps(_mm256_loadu_ps(power_linear_smooth_.data() + k), v_eps);
            _mm256_storeu_ps(power_smooth_.data() + k, SimdDsp::fast_10log10_avx2(pwr));
        }
#endif
        for (; k < n_pts; ++k) {
            power_smooth_[k] = SimdDsp::fast_10log10_scalar(power_linear_smooth_[k] + 1e-14f);
        }
    }
    has_smooth_ = true;

    // 5. DC-notch & skirt-immune peak detection + unbiased Gamma-median telemetry
    compute_telemetry(power_smooth_, out_peak_db, out_peak_freq, center_freq_hz, sample_rate_hz);

    // 6. Live Auto-Background (throttled ~5 Hz) & flattened spectrum refresh
    update_live_background_locked(center_freq_hz, sample_rate_hz);

    out_power = power_smooth_;

    // Measure latency & throughput
    auto t_end = std::chrono::high_resolution_clock::now();
    double latency_us = std::chrono::duration<double, std::micro>(t_end - t_start).count();
    last_latency_us_.store(latency_us, std::memory_order_relaxed);

    if (latency_us > 0.0) {
        const double total_cpx = static_cast<double>(num_frames) * static_cast<double>(n_pts);
        double msps = (total_cpx / (latency_us * 1e-6)) / 1e6;
        dsp_throughput_msps_.store(msps, std::memory_order_relaxed);
    }

    return true;
}

bool DspPipeline::get_live_background_db(std::vector<float>& out_bg_db) const {
    std::lock_guard<std::mutex> lock(dsp_mutex_);
    if (!has_live_bg_ || live_bg_db_.empty()) return false;
    out_bg_db = live_bg_db_;
    return true;
}

bool DspPipeline::get_flattened_spectrum_db(std::vector<float>& out_delta_db) const {
    std::lock_guard<std::mutex> lock(dsp_mutex_);
    if (!has_live_bg_ || flattened_db_.empty()) return false;
    out_delta_db = flattened_db_;
    return true;
}

bool DspPipeline::get_calibrated_kelvin_spectrum(std::vector<float>& out_ta_k, double tsys_k) const {
    std::lock_guard<std::mutex> lock(dsp_mutex_);
    if (!has_live_bg_ || !has_smooth_ || live_bg_linear_.empty() ||
        live_bg_linear_.size() != power_linear_smooth_.size()) {
        return false;
    }
    const double tsys = (std::isfinite(tsys_k) && tsys_k > 0.0) ? tsys_k : 100.0;
    const size_t n = live_bg_linear_.size();
    out_ta_k.resize(n);
    for (size_t k = 0; k < n; ++k) {
        const double bg = std::max(1e-14, live_bg_linear_[k]);
        const double p = static_cast<double>(power_linear_smooth_[k]);
        out_ta_k[k] = static_cast<float>(tsys * (p - bg) / bg);
    }
    return true;
}

astro::LiveBgSource DspPipeline::get_active_bg_source() const {
    std::lock_guard<std::mutex> lock(dsp_mutex_);
    return has_live_bg_ ? active_bg_source_ : astro::LiveBgSource::None;
}

double DspPipeline::get_live_integration_s() const {
    if (need_flush_.load(std::memory_order_acquire)) return 0.0;
    std::lock_guard<std::mutex> lock(dsp_mutex_);
    return integ_duration_s_;
}

void DspPipeline::notify_rf_state(uint64_t fc_hz, uint32_t fs_hz, float gain_db,
                                  bool auto_gain, bool bias_tee, bool is_recording) {
    std::lock_guard<std::mutex> lock(dsp_mutex_);
    const auto now = std::chrono::steady_clock::now();
    if (!rf_state_initialized_) {
        rf_fc_hz_ = fc_hz;
        rf_fs_hz_ = fs_hz;
        rf_gain_db_ = gain_db;
        rf_auto_gain_ = auto_gain;
        rf_bias_tee_ = bias_tee;
        rf_is_recording_ = is_recording;
        rf_settled_since_ = now;
        rf_state_initialized_ = true;
        return;
    }

    const bool rf_chain_changed =
        (fs_hz != rf_fs_hz_) ||
        (std::abs(gain_db - rf_gain_db_) > 0.25f) ||
        (auto_gain != rf_auto_gain_) ||
        (bias_tee != rf_bias_tee_);

    if (rf_chain_changed) {
        hw_ref_.valid = false;
        hw_ref_.source = astro::LiveBgSource::None;
        hw_ref_.norm_gain_linear.clear();
        rf_settled_since_ = now;
        last_bg_update_ = {};
        has_live_bg_ = false;
    } else if (fc_hz != rf_fc_hz_) {
        rf_settled_since_ = now;
        last_bg_update_ = {};
    }

    rf_fc_hz_ = fc_hz;
    rf_fs_hz_ = fs_hz;
    rf_gain_db_ = gain_db;
    rf_auto_gain_ = auto_gain;
    rf_bias_tee_ = bias_tee;
    rf_is_recording_ = is_recording;
}

void DspPipeline::set_auto_offband_ref_capture(bool enabled) {
    auto_offband_ref_enabled_.store(enabled, std::memory_order_relaxed);
}

bool DspPipeline::capture_current_as_hardware_reference(astro::LiveBgSource source) {
    std::lock_guard<std::mutex> lock(dsp_mutex_);
    astro::HardwarePassbandReference ref;
    if (!build_hardware_ref_from_integrator_locked(source, ref)) {
        return false;
    }
    hw_ref_ = std::move(ref);
    last_bg_update_ = {};
    if (has_smooth_) {
        update_live_background_locked(rf_fc_hz_, rf_fs_hz_);
    }
    return true;
}

void DspPipeline::clear_hardware_reference() {
    std::lock_guard<std::mutex> lock(dsp_mutex_);
    hw_ref_ = astro::HardwarePassbandReference{};
    last_bg_update_ = {};
    has_live_bg_ = false;
    active_bg_source_ = astro::LiveBgSource::None;
    if (has_smooth_) {
        update_live_background_locked(rf_fc_hz_, rf_fs_hz_);
    }
}

astro::HardwarePassbandReference DspPipeline::get_hardware_reference_snapshot() const {
    std::lock_guard<std::mutex> lock(dsp_mutex_);
    return hw_ref_;
}

bool DspPipeline::has_matching_hardware_reference(uint32_t fs_hz, float gain_db,
                                                  bool auto_gain, bool bias_tee) const {
    std::lock_guard<std::mutex> lock(dsp_mutex_);
    return rf_params_match(hw_ref_, fs_hz, gain_db, auto_gain, bias_tee);
}
