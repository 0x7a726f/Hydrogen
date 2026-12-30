#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#ifndef _WIN32
#include <sys/wait.h>
#endif

#include "astrophysics.h"
#include "background_ref.h"
#include "baseline_fitter.h"
#include "config.h"
#include "constants.h"
#include "cs16_writer.h"
#include "dc_excision.h"
#include "dsp_pipeline.h"
#include "gpu_compute.h"
#include "kiss_fft.h"
#include "rfi_filter.h"
#include "sidecar_reader.h"
#include "streaming_processor.h"
#include "virtual_sdr.h"

namespace fs = std::filesystem;
using namespace astro;

static int g_tests_run = 0;
static int g_tests_passed = 0;

#define TEST_ASSERT(cond, msg) do { \
    g_tests_run++; \
    if (cond) { \
        g_tests_passed++; \
    } else { \
        std::cerr << "  [FAIL] " << msg << " (" << __FILE__ << ":" << __LINE__ << ")\n"; \
    } \
} while(0)

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 6.28318530717958647692;

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}

    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    double uniform01() {
        return (static_cast<double>(next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }

    double normal() {
        const double u1 = std::max(1e-12, uniform01());
        const double u2 = uniform01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(kTwoPi * u2);
    }

    // Exact Gamma(K, scale = 1/K) with E[X] = 1.0, Var[X] = 1/K
    double gamma_unit_mean(int k) {
        double sum = 0.0;
        for (int i = 0; i < k; ++i) {
            sum += -std::log(std::max(1e-15, uniform01()));
        }
        return sum / static_cast<double>(k);
    }
};

struct SpectralGrid {
    std::vector<double> freqs_hz;
    std::vector<double> freqs_mhz;
    std::vector<double> vel_kms;
    double df_hz = 0.0;
    double dv_kms = 0.0;
};

static SpectralGrid make_grid(int nfft, double center_freq_hz, double sample_rate_hz) {
    SpectralGrid g;
    g.freqs_hz.resize(static_cast<size_t>(nfft));
    g.freqs_mhz.resize(static_cast<size_t>(nfft));
    g.df_hz = sample_rate_hz / static_cast<double>(nfft);
    const double f0 = center_freq_hz - 0.5 * sample_rate_hz;
    for (int i = 0; i < nfft; ++i) {
        g.freqs_hz[static_cast<size_t>(i)] = f0 + static_cast<double>(i) * g.df_hz;
        g.freqs_mhz[static_cast<size_t>(i)] = g.freqs_hz[static_cast<size_t>(i)] * 1e-6;
    }
    g.vel_kms = Astrophysics::compute_doppler_velocity(g.freqs_hz);
    g.dv_kms = (nfft > 1) ? std::abs(g.vel_kms[1] - g.vel_kms[0]) : 1.0;
    return g;
}

static int find_nearest_vel_bin(const std::vector<double>& vel_kms, double target_v) {
    int best = 0;
    double best_d = 1e30;
    for (size_t i = 0; i < vel_kms.size(); ++i) {
        const double d = std::abs(vel_kms[i] - target_v);
        if (d < best_d) {
            best_d = d;
            best = static_cast<int>(i);
        }
    }
    return best;
}

static void calibrate_and_refine(
    const std::vector<double>& raw_power,
    const SpectralGrid& grid,
    const AstroConfig& cfg,
    BaselineResults& bres,
    std::vector<double>& cal_k,
    std::vector<double>& cal_db,
    double& out_slope,
    double& out_intercept
) {
    const size_t n = raw_power.size();
    cal_k.resize(n);
    cal_db.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const double bp = std::max(1e-30, bres.baseline_power[i]);
        const double ratio = std::max(1e-30, raw_power[i] / bp);
        cal_k[i] = cfg.system_temp_k * (raw_power[i] - bres.baseline_power[i]) / bp;
        cal_db[i] = 10.0 * std::log10(ratio);
    }
    const auto* pb_ptr = bres.effective_passband_mask.empty() ? nullptr : &bres.effective_passband_mask;
    const auto* hi_ptr = bres.effective_hi_mask.empty() ? nullptr : &bres.effective_hi_mask;
    BaselineFitter::refine_local(
        grid.vel_kms, cal_k, cal_db, cfg, out_slope, out_intercept,
        pb_ptr, hi_ptr,
        cfg.baseline_method == BaselineMethod::Auto,
        &bres.baseline_power, &bres.baseline_db
    );
}

static uint8_t clamp_u8(double x) {
    const long v = std::lround(x);
    if (v < 0) return 0;
    if (v > 255) return 255;
    return static_cast<uint8_t>(v);
}

struct CommandResult {
    int exit_code = -1;
    std::string output;
};

static CommandResult run_cli(const std::string& args) {
    std::string exe_path;
#ifdef _WIN32
    const std::vector<std::string> candidates = {
        "bin\\hydrogen_cli.exe",
        "bin\\Release\\hydrogen_cli.exe",
        "bin\\Debug\\hydrogen_cli.exe",
        "hydrogen_cli.exe",
        "..\\bin\\hydrogen_cli.exe"
    };
#else
    const std::vector<std::string> candidates = {
        "bin/hydrogen_cli",
        "bin/Release/hydrogen_cli",
        "bin/Debug/hydrogen_cli",
        "./hydrogen_cli",
        "../bin/hydrogen_cli"
    };
#endif
    for (const auto& c : candidates) {
        if (fs::exists(c)) {
            exe_path = c;
            break;
        }
    }
    if (exe_path.empty()) exe_path = candidates.front();

#ifdef _WIN32
    std::string cmd = "\"\"" + exe_path + "\" " + args + " 2>&1\"";
    FILE* pipe = _popen(cmd.c_str(), "r");
#else
    std::string cmd = "\"" + exe_path + "\" " + args + " 2>&1";
    FILE* pipe = popen(cmd.c_str(), "r");
#endif
    if (!pipe) return {-1, "Failed to open pipe"};

    char buf[512];
    std::string out;
    while (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
        out += buf;
    }
#ifdef _WIN32
    int rc = _pclose(pipe);
#else
    int raw_rc = pclose(pipe);
    int rc = WIFEXITED(raw_rc) ? WEXITSTATUS(raw_rc) : -1;
#endif
    return {rc, out};
}

// =============================================================================
// SECTION 1: BaselineMethod::Auto Adversarial Matrix (Cases 1..6)
// =============================================================================
static void test_auto_adversarial_matrix() {
    std::cout << "\n[Section 1] BaselineMethod::Auto Adversarial Matrix (Cases 1..6)...\n";

    constexpr int n = 4096;

    // -------------------------------------------------------------------------
    // Case 1: Coax standing-wave null sky (0.45 dB sinusoid, P = 0.72 MHz, NO H I)
    // Test across 3 phases (crest, quadrature, trough) to ensure 0 false positives.
    // -------------------------------------------------------------------------
    std::cout << "  [Case 1] Coax standing-wave null sky (0.45 dB, P=0.72 MHz, no H I)...\n";
    {
        AstroConfig cfg;
        cfg.fft_size = n;
        cfg.baseline_method = BaselineMethod::Auto;
        auto grid = make_grid(n, cfg.center_freq_hz, cfg.sample_rate_hz);

        const double phases[3] = {0.0, 0.5 * kPi, kPi};
        for (int p_idx = 0; p_idx < 3; ++p_idx) {
            SplitMix64 rng(0x1111222233334444ULL + static_cast<uint64_t>(p_idx) * 997ULL);
            std::vector<double> true_base_db(n), power(n);
            for (int i = 0; i < n; ++i) {
                const double u = (static_cast<double>(i) - 0.5 * (n - 1)) / (0.5 * (n - 1));
                double skirt = 0.0;
                if (std::abs(u) > 0.76) {
                    const double t = (std::abs(u) - 0.76) / 0.24;
                    skirt = -14.0 * t * t * t;
                }
                const double df_hi = grid.freqs_mhz[i] - HYDROGEN_REST_FREQ_MHZ;
                const double sw = 0.45 * std::cos(kTwoPi * df_hi / 0.72 + phases[p_idx]);
                true_base_db[i] = -20.0 - 0.40 * u * u + 0.15 * u + skirt + sw;
                const double base_lin = std::pow(10.0, true_base_db[i] * 0.1);
                // ~0.55 K radiometer noise
                power[i] = base_lin * std::max(0.1, 1.0 + 0.0055 * rng.normal());
            }

            BaselineResults bres = BaselineFitter::fit(power, grid.freqs_mhz, cfg);
            std::vector<double> cal_k, cal_db;
            double slope = 0.0, intercept = 0.0;
            calibrate_and_refine(power, grid, cfg, bres, cal_k, cal_db, slope, intercept);

            const auto* pb_ptr = bres.effective_passband_mask.empty() ? nullptr : &bres.effective_passband_mask;
            const auto* hi_ptr = bres.effective_hi_mask.empty() ? nullptr : &bres.effective_hi_mask;
            AstrophysicalMetrics m = Astrophysics::calculate_metrics(
                grid.freqs_mhz, grid.vel_kms, cal_k, cal_db, cfg, pb_ptr, hi_ptr
            );

            double hi_bias_sum = 0.0;
            int hi_cnt = 0;
            for (int i = 0; i < n; ++i) {
                if (std::abs(grid.freqs_mhz[i] - HYDROGEN_REST_FREQ_MHZ) <= 0.19) {
                    hi_bias_sum += cal_db[i];
                    ++hi_cnt;
                }
            }
            const double hi_bias_db = hi_bias_sum / std::max(1, hi_cnt);

            std::cout << "    phase=" << p_idx << " method=" << baseline_method_to_string(bres.resolved_method)
                      << " P1=" << bres.standing_wave_period1_mhz << " MHz"
                      << " Q=" << bres.baseline_quality_ratio
                      << " hi_bias=" << hi_bias_db << " dB"
                      << " detected=" << (m.is_detected ? "YES" : "NO")
                      << " snr_mf=" << m.snr_matched << "\n";

            TEST_ASSERT(bres.resolved_method == BaselineMethod::StandingWave,
                        "Case 1 (phase " + std::to_string(p_idx) + "): Auto selects StandingWave");
            TEST_ASSERT(bres.baseline_quality_ratio < 1.15,
                        "Case 1 (phase " + std::to_string(p_idx) + "): Q < 1.15");
            TEST_ASSERT(std::abs(hi_bias_db) < 0.06,
                        "Case 1 (phase " + std::to_string(p_idx) + "): |hi_bias| < 0.06 dB");
            TEST_ASSERT(!m.is_detected,
                        "Case 1 (phase " + std::to_string(p_idx) + "): zero false positives (is_detected == false)");
        }
    }

    // -------------------------------------------------------------------------
    // Case 2: Coax standing-wave (0.45 dB, P=0.72 MHz) + 15 K H I line
    // -------------------------------------------------------------------------
    std::cout << "  [Case 2] Coax standing-wave + 15 K H I line...\n";
    {
        AstroConfig cfg;
        cfg.fft_size = n;
        cfg.baseline_method = BaselineMethod::Auto;
        auto grid = make_grid(n, cfg.center_freq_hz, cfg.sample_rate_hz);
        SplitMix64 rng(0x2222333344445555ULL);

        constexpr double kTrueV0 = 9.0;
        constexpr double kTrueTa = 15.0;
        constexpr double kTrueFwhm = 13.0;
        const double true_sig = kTrueFwhm / GAUSSIAN_SIGMA_TO_FWHM;

        std::vector<double> power(n);
        for (int i = 0; i < n; ++i) {
            const double u = (static_cast<double>(i) - 0.5 * (n - 1)) / (0.5 * (n - 1));
            double skirt = 0.0;
            if (std::abs(u) > 0.76) {
                const double t = (std::abs(u) - 0.76) / 0.24;
                skirt = -14.0 * t * t * t;
            }
            const double df_hi = grid.freqs_mhz[i] - HYDROGEN_REST_FREQ_MHZ;
            const double sw = 0.45 * std::cos(kTwoPi * df_hi / 0.72);
            const double base_db = -20.0 - 0.35 * u * u + 0.12 * u + skirt + sw;
            const double base_lin = std::pow(10.0, base_db * 0.1);
            const double hi_k = kTrueTa * std::exp(-0.5 * std::pow((grid.vel_kms[i] - kTrueV0) / true_sig, 2.0));
            power[i] = base_lin * std::max(0.1, 1.0 + hi_k / cfg.system_temp_k + 0.0055 * rng.normal());
        }

        BaselineResults bres = BaselineFitter::fit(power, grid.freqs_mhz, cfg);
        std::vector<double> cal_k, cal_db;
        double slope = 0.0, intercept = 0.0;
        calibrate_and_refine(power, grid, cfg, bres, cal_k, cal_db, slope, intercept);

        const auto* pb_ptr = bres.effective_passband_mask.empty() ? nullptr : &bres.effective_passband_mask;
        const auto* hi_ptr = bres.effective_hi_mask.empty() ? nullptr : &bres.effective_hi_mask;
        AstrophysicalMetrics m = Astrophysics::calculate_metrics(
            grid.freqs_mhz, grid.vel_kms, cal_k, cal_db, cfg, pb_ptr, hi_ptr
        );

        std::cout << "    method=" << baseline_method_to_string(bres.resolved_method)
                  << " P1=" << bres.standing_wave_period1_mhz
                  << " Q=" << bres.baseline_quality_ratio
                  << " detected=" << (m.is_detected ? "YES" : "NO")
                  << " v0=" << m.gauss_fit.v_center_kms
                  << " TA=" << m.gauss_fit.amplitude_k
                  << " FWHM=" << m.gauss_fit.fwhm_kms << "\n";

        TEST_ASSERT(bres.resolved_method == BaselineMethod::StandingWave,
                    "Case 2: Auto selects StandingWave with 15 K H I present");
        TEST_ASSERT(bres.baseline_quality_ratio < 1.15, "Case 2: Q < 1.15");
        TEST_ASSERT(m.is_detected && m.gauss_fit.success, "Case 2: confirmed H I detection");
        TEST_ASSERT(std::abs(m.gauss_fit.v_center_kms - kTrueV0) <= 1.5,
                    "Case 2: v0 recovered within +/-1.5 km/s");
        TEST_ASSERT(std::abs(m.gauss_fit.amplitude_k - kTrueTa) <= 2.2,
                    "Case 2: T_A recovered within +/-2.2 K of 15 K");
        TEST_ASSERT(std::abs(m.gauss_fit.fwhm_kms - kTrueFwhm) <= 2.5,
                    "Case 2: FWHM recovered within +/-2.5 km/s of 13 km/s");
    }

    // -------------------------------------------------------------------------
    // Case 3: Sloped passband (3.0 dB linear tilt) + 12% steep IF skirts
    // -------------------------------------------------------------------------
    std::cout << "  [Case 3] Sloped passband (3.0 dB tilt) + 12% steep IF skirts...\n";
    {
        AstroConfig cfg;
        cfg.fft_size = n;
        cfg.baseline_method = BaselineMethod::Auto;
        cfg.auto_skirt_trim = true;
        auto grid = make_grid(n, cfg.center_freq_hz, cfg.sample_rate_hz);

        for (double tilt_sign : {1.0, -1.0}) {
            SplitMix64 rng(tilt_sign > 0 ? 0x3333444455556666ULL : 0x3333444455557777ULL);
            std::vector<double> power(n);
            for (int i = 0; i < n; ++i) {
                const double u = (static_cast<double>(i) - 0.5 * (n - 1)) / (0.5 * (n - 1));
                // 3.0 dB total linear tilt across [-1, +1] => +/-1.5 dB
                const double tilt_db = tilt_sign * 1.5 * u;
                // 12% steep IF roll-off skirts on each side: |u| > 0.76
                double skirt_db = 0.0;
                if (std::abs(u) > 0.76) {
                    const double t = (std::abs(u) - 0.76) / 0.24;
                    skirt_db = -18.0 * t * t * t;
                }
                const double base_lin = std::pow(10.0, (-20.0 + tilt_db + skirt_db) * 0.1);
                power[i] = base_lin * std::max(0.1, 1.0 + 0.0055 * rng.normal());
            }

            std::vector<uint8_t> pb_mask;
            int edge_l = 0, edge_r = 0;
            BaselineFitter::detect_usable_passband(power, grid.freqs_mhz, cfg, pb_mask, edge_l, edge_r);

            const double frac_l = static_cast<double>(edge_l) / static_cast<double>(n);
            const double frac_r = static_cast<double>(edge_r) / static_cast<double>(n);
            const std::string tag = (tilt_sign > 0) ? "pos_tilt" : "neg_tilt";

            std::cout << "    " << tag << ": edge_l=" << (frac_l * 100.0) << "% edge_r=" << (frac_r * 100.0) << "%\n";

            TEST_ASSERT(frac_l >= 0.11 && frac_l <= 0.17,
                        "Case 3 (" + tag + "): left skirt trim near ~12-16% without false over-chop");
            TEST_ASSERT(frac_r >= 0.11 && frac_r <= 0.17,
                        "Case 3 (" + tag + "): right skirt trim near ~12-16% without false over-chop");
            TEST_ASSERT(std::abs(frac_l - frac_r) <= 0.025,
                        "Case 3 (" + tag + "): left/right skirt trim is symmetric (|fl - fr| <= 2.5%)");
        }
    }

    // -------------------------------------------------------------------------
    // Case 4: Shifted off-center H I arm at v = -85 km/s with default AstroConfig
    // -------------------------------------------------------------------------
    std::cout << "  [Case 4] Shifted off-center H I arm at v = -85 km/s (default AstroConfig)...\n";
    {
        AstroConfig cfg; // ZERO manual knob tweaks!
        auto grid = make_grid(cfg.fft_size, cfg.center_freq_hz, cfg.sample_rate_hz);
        SplitMix64 rng(0x4444555566667777ULL);

        constexpr double kArmV = -85.0;
        constexpr double kArmTa = 18.0;
        constexpr double kArmFwhm = 14.0;
        const double arm_sig = kArmFwhm / GAUSSIAN_SIGMA_TO_FWHM;

        const int nf = cfg.fft_size;
        std::vector<double> true_base_db(nf), power(nf);
        for (int i = 0; i < nf; ++i) {
            const double u = (static_cast<double>(i) - 0.5 * (nf - 1)) / (0.5 * (nf - 1));
            double skirt = 0.0;
            if (std::abs(u) > 0.76) {
                const double t = (std::abs(u) - 0.76) / 0.24;
                skirt = -15.0 * t * t * t;
            }
            true_base_db[i] = -20.0 - 0.60 * u * u + 0.25 * u + skirt;
            const double base_lin = std::pow(10.0, true_base_db[i] * 0.1);
            const double hi_k = kArmTa * std::exp(-0.5 * std::pow((grid.vel_kms[i] - kArmV) / arm_sig, 2.0));
            power[i] = base_lin * std::max(0.1, 1.0 + hi_k / cfg.system_temp_k + 0.0055 * rng.normal());
        }

        BaselineResults bres = BaselineFitter::fit(power, grid.freqs_mhz, cfg);
        std::vector<double> cal_k, cal_db;
        double slope = 0.0, intercept = 0.0;
        calibrate_and_refine(power, grid, cfg, bres, cal_k, cal_db, slope, intercept);

        const auto* pb_ptr = bres.effective_passband_mask.empty() ? nullptr : &bres.effective_passband_mask;
        const auto* hi_ptr = bres.effective_hi_mask.empty() ? nullptr : &bres.effective_hi_mask;
        AstrophysicalMetrics m = Astrophysics::calculate_metrics(
            grid.freqs_mhz, grid.vel_kms, cal_k, cal_db, cfg, pb_ptr, hi_ptr
        );

        const int arm_idx = find_nearest_vel_bin(grid.vel_kms, kArmV);
        const bool mask_covers_arm = (arm_idx >= 0 && arm_idx < nf && bres.effective_hi_mask[arm_idx] != 0);

        // Check flanking zones [-125, -108] and [-62, -45] km/s for negative absorption bowl
        double bowl_sum = 0.0;
        int bowl_cnt = 0;
        for (int i = 0; i < nf; ++i) {
            const double v = grid.vel_kms[i];
            if ((v >= -125.0 && v <= -108.0) || (v >= -62.0 && v <= -45.0)) {
                bowl_sum += cal_k[i];
                ++bowl_cnt;
            }
        }
        const double mean_flank_k = bowl_sum / std::max(1, bowl_cnt);

        std::cout << "    auto_hi_detected=" << (bres.auto_hi_detected ? "YES" : "NO")
                  << " mask@-85=" << (mask_covers_arm ? "1" : "0")
                  << " flank_mean=" << mean_flank_k << " K"
                  << " detected=" << (m.is_detected ? "YES" : "NO")
                  << " v_peak=" << m.gauss_fit.v_peak_kms
                  << " TA=" << m.gauss_fit.amplitude_k << "\n";

        TEST_ASSERT(bres.auto_hi_detected, "Case 4: auto_hi_detected == true for v = -85 km/s arm");
        TEST_ASSERT(mask_covers_arm, "Case 4: effective_hi_mask covers v = -85 km/s");
        TEST_ASSERT(mean_flank_k > -1.5 && mean_flank_k < 1.5,
                    "Case 4: zero negative absorption bowl flanking the shifted arm");
        TEST_ASSERT(m.is_detected && m.gauss_fit.success, "Case 4: shifted H I arm detected & fitted");
        TEST_ASSERT(std::abs(m.gauss_fit.v_peak_kms - kArmV) <= 2.0,
                    "Case 4: v_peak recovered within +/-2 km/s of -85 km/s");
        TEST_ASSERT(std::abs(m.gauss_fit.amplitude_k - kArmTa) / kArmTa <= 0.15,
                    "Case 4: T_A recovered within +/-15% of 18 K");
    }

    // -------------------------------------------------------------------------
    // Case 5: Wide double-arm Galactic profile [-70, +45] km/s with default Auto
    // -------------------------------------------------------------------------
    std::cout << "  [Case 5] Wide double-arm Galactic profile [-70, +45] km/s (default Auto)...\n";
    {
        AstroConfig cfg; // Default Auto, zero manual tweaks
        auto grid = make_grid(cfg.fft_size, cfg.center_freq_hz, cfg.sample_rate_hz);
        SplitMix64 rng(0x5555666677778888ULL);

        constexpr double kV1 = -70.0, kA1 = 16.0, kFwhm1 = 18.0;
        constexpr double kV2 = +45.0, kA2 = 14.0, kFwhm2 = 20.0;
        const double s1 = kFwhm1 / GAUSSIAN_SIGMA_TO_FWHM;
        const double s2 = kFwhm2 / GAUSSIAN_SIGMA_TO_FWHM;

        const int nf = cfg.fft_size;
        std::vector<double> true_base_db(nf), power(nf);
        for (int i = 0; i < nf; ++i) {
            const double u = (static_cast<double>(i) - 0.5 * (nf - 1)) / (0.5 * (nf - 1));
            double skirt = 0.0;
            if (std::abs(u) > 0.76) {
                const double t = (std::abs(u) - 0.76) / 0.24;
                skirt = -15.0 * t * t * t;
            }
            true_base_db[i] = -20.0 - 0.50 * u * u + 0.18 * u + skirt;
            const double base_lin = std::pow(10.0, true_base_db[i] * 0.1);
            const double arm1 = kA1 * std::exp(-0.5 * std::pow((grid.vel_kms[i] - kV1) / s1, 2.0));
            const double arm2 = kA2 * std::exp(-0.5 * std::pow((grid.vel_kms[i] - kV2) / s2, 2.0));
            power[i] = base_lin * std::max(0.1, 1.0 + (arm1 + arm2) / cfg.system_temp_k + 0.0055 * rng.normal());
        }

        BaselineResults bres = BaselineFitter::fit(power, grid.freqs_mhz, cfg);
        std::vector<double> cal_k, cal_db;
        double slope = 0.0, intercept = 0.0;
        calibrate_and_refine(power, grid, cfg, bres, cal_k, cal_db, slope, intercept);

        const int idx1 = find_nearest_vel_bin(grid.vel_kms, kV1);
        const int idx2 = find_nearest_vel_bin(grid.vel_kms, kV2);
        const bool covers_arm1 = (bres.effective_hi_mask[idx1] != 0);
        const bool covers_arm2 = (bres.effective_hi_mask[idx2] != 0);

        // Measure local mean T_A around each arm peak (+/- 3 km/s) and total integrated flux
        auto mean_in_vel_box = [&](double v_lo, double v_hi) {
            double s = 0.0; int c = 0;
            for (int i = 0; i < nf; ++i) {
                if (grid.vel_kms[i] >= v_lo && grid.vel_kms[i] <= v_hi) {
                    s += cal_k[i]; ++c;
                }
            }
            return s / std::max(1, c);
        };
        const double rec_arm1_core = mean_in_vel_box(kV1 - 3.0, kV1 + 3.0);
        const double rec_arm2_core = mean_in_vel_box(kV2 - 3.0, kV2 + 3.0);
        // True Gaussian core average over [-3, +3] km/s is ~0.97*A1 and ~0.98*A2
        double total_flux = 0.0;
        for (int i = 0; i < nf; ++i) {
            if (grid.vel_kms[i] >= -110.0 && grid.vel_kms[i] <= 90.0) {
                total_flux += cal_k[i] * grid.dv_kms;
            }
        }
        const double true_flux = std::sqrt(kTwoPi) * (kA1 * s1 + kA2 * s2);

        // Also check DoubleGaussian recovery on the calibrated spectrum
        AstroConfig dg_cfg = cfg;
        dg_cfg.line_method = LineAnalysisMethod::DoubleGaussian;
        const auto* pb_ptr = bres.effective_passband_mask.empty() ? nullptr : &bres.effective_passband_mask;
        const auto* hi_ptr = bres.effective_hi_mask.empty() ? nullptr : &bres.effective_hi_mask;
        AstrophysicalMetrics m_dg = Astrophysics::calculate_metrics(
            grid.freqs_mhz, grid.vel_kms, cal_k, cal_db, dg_cfg, pb_ptr, hi_ptr
        );

        std::cout << "    auto_hi=" << (bres.auto_hi_detected ? "YES" : "NO")
                  << " mask@-70=" << (covers_arm1 ? "1" : "0")
                  << " mask@+45=" << (covers_arm2 ? "1" : "0")
                  << " core(-70)=" << rec_arm1_core << " K"
                  << " core(+45)=" << rec_arm2_core << " K"
                  << " flux=" << total_flux << "/" << true_flux
                  << " dg_detected=" << (m_dg.is_detected ? "YES" : "NO")
                  << " has_sec=" << (m_dg.gauss_fit.has_secondary ? "YES" : "NO") << "\n";

        TEST_ASSERT(bres.auto_hi_detected && covers_arm1 && covers_arm2,
                    "Case 5: Auto detects and masks BOTH Galactic arms at -70 and +45 km/s");
        TEST_ASSERT(rec_arm1_core > 0.80 * kA1 && rec_arm1_core < 1.15 * kA1,
                    "Case 5: -70 km/s arm recovered cleanly without scooping");
        TEST_ASSERT(rec_arm2_core > 0.80 * kA2 && rec_arm2_core < 1.15 * kA2,
                    "Case 5: +45 km/s arm recovered cleanly without scooping");
        TEST_ASSERT(std::abs(total_flux - true_flux) / true_flux < 0.15,
                    "Case 5: total integrated double-arm flux preserved within +/-15%");
        TEST_ASSERT(m_dg.is_detected && m_dg.gauss_fit.success && m_dg.gauss_fit.has_secondary,
                    "Case 5: DoubleGaussian cleanly decomposes both arms");
    }

    // -------------------------------------------------------------------------
    // Case 6: Non-H I band (FM 100.0 MHz)
    // -------------------------------------------------------------------------
    std::cout << "  [Case 6] Non-H I band (FM 100.0 MHz)...\n";
    {
        AstroConfig cfg;
        cfg.fft_size = n;
        cfg.center_freq_hz = 100.0e6;
        cfg.sample_rate_hz = 2.4e6;
        cfg.baseline_method = BaselineMethod::Auto;
        auto grid = make_grid(n, cfg.center_freq_hz, cfg.sample_rate_hz);
        SplitMix64 rng(0x6666777788889999ULL);

        std::vector<double> true_base_db(n), power(n);
        for (int i = 0; i < n; ++i) {
            const double u = (static_cast<double>(i) - 0.5 * (n - 1)) / (0.5 * (n - 1));
            double skirt = 0.0;
            if (std::abs(u) > 0.78) {
                const double t = (std::abs(u) - 0.78) / 0.22;
                skirt = -12.0 * t * t * t;
            }
            true_base_db[i] = -30.0 - 0.8 * u * u + 0.3 * u + skirt;
            const double base_lin = std::pow(10.0, true_base_db[i] * 0.1);
            power[i] = base_lin * std::max(0.1, 1.0 + 0.006 * rng.normal());
        }

        BaselineResults bres = BaselineFitter::fit(power, grid.freqs_mhz, cfg);
        int hi_mask_ones = 0;
        for (uint8_t v : bres.effective_hi_mask) {
            if (v != 0) ++hi_mask_ones;
        }

        double max_base_err_db = 0.0;
        for (int i = 0; i < n; ++i) {
            if (bres.effective_passband_mask[i]) {
                max_base_err_db = std::max(max_base_err_db, std::abs(bres.baseline_db[i] - true_base_db[i]));
            }
        }

        std::cout << "    hi_mask_ones=" << hi_mask_ones
                  << " auto_hi=" << (bres.auto_hi_detected ? "YES" : "NO")
                  << " Q=" << bres.baseline_quality_ratio
                  << " max_base_err=" << max_base_err_db << " dB\n";

        TEST_ASSERT(hi_mask_ones == 0, "Case 6: effective_hi_mask is all-zero on FM 100.0 MHz");
        TEST_ASSERT(!bres.auto_hi_detected, "Case 6: auto_hi_detected == false on FM band");
        TEST_ASSERT(bres.baseline_quality_ratio < 1.15 && max_base_err_db < 0.08,
                    "Case 6: clean flat continuum fit without phantom mask");
    }
}

// =============================================================================
// SECTION 2: Hybrid Reference Calibration & Quality Gate
// =============================================================================
static void test_hybrid_reference_and_bgcal_roundtrip() {
    std::cout << "\n[Section 2] Hybrid Reference Calibration, Quality Gate & .bgcal.json Roundtrip...\n";

    constexpr int n = 4096;
    AstroConfig cfg;
    cfg.fft_size = n;
    cfg.baseline_method = BaselineMethod::Auto;
    auto grid = make_grid(n, cfg.center_freq_hz, cfg.sample_rate_hz);

    // Build strong 0.5 dB passband ripple (combined sinusoid + smooth asymmetric bumps)
    std::vector<double> true_hw_db(n);
    for (int i = 0; i < n; ++i) {
        const double u = (static_cast<double>(i) - 0.5 * (n - 1)) / (0.5 * (n - 1));
        double skirt = 0.0;
        if (std::abs(u) > 0.78) {
            const double t = (std::abs(u) - 0.78) / 0.22;
            skirt = -15.0 * t * t * t;
        }
        const double df_hi = grid.freqs_mhz[i] - HYDROGEN_REST_FREQ_MHZ;
        const double ripple = 0.50 * std::cos(kTwoPi * df_hi / 0.65)
                            + 0.22 * std::sin(kTwoPi * df_hi / 0.42 + 0.7)
                            - 0.45 * u * u + 0.30 * u;
        true_hw_db[i] = -20.0 + ripple + skirt;
    }

    // Radiometer noise: 60 s ON -> sigma_on = 0.0038 (~0.0165 dB); 5 s OFF -> sqrt(12) = 3.464x noisier (~0.0572 dB)
    const double sigma_on_frac = 0.0038;
    const double sigma_off_frac = sigma_on_frac * std::sqrt(12.0);
    const double sigma_on_db = 10.0 * std::log10(1.0 + sigma_on_frac); // ~0.0165 dB

    SplitMix64 rng_on(0xAAAA111122223333ULL);
    SplitMix64 rng_off(0xBBBB444455556666ULL);
    std::vector<double> power_on_null(n), power_on_sig(n), power_off_5s(n);

    constexpr double kHiV0 = 6.0, kHiTa = 15.0, kHiFwhm = 12.0;
    const double hi_sig = kHiFwhm / GAUSSIAN_SIGMA_TO_FWHM;

    for (int i = 0; i < n; ++i) {
        const double base_lin = std::pow(10.0, true_hw_db[i] * 0.1);
        const double n_on = rng_on.normal();
        const double n_off = rng_off.normal();
        const double hi_k = kHiTa * std::exp(-0.5 * std::pow((grid.vel_kms[i] - kHiV0) / hi_sig, 2.0));
        // Slight +0.15 dB thermal drift between OFF and ON
        const double drift = std::pow(10.0, 0.15 * 0.1);
        power_on_null[i] = base_lin * drift * std::max(0.1, 1.0 + sigma_on_frac * n_on);
        power_on_sig[i]  = base_lin * drift * std::max(0.1, 1.0 + hi_k / cfg.system_temp_k + sigma_on_frac * n_on);
        power_off_5s[i]  = base_lin * std::max(0.1, 1.0 + sigma_off_frac * n_off);
    }

    // -------------------------------------------------------------------------
    // 2.1: 5 s noisy OFF + 60 s ON -> denoised cleanly without sqrt(13) inflation
    // -------------------------------------------------------------------------
    std::cout << "  [2.1] 5 s noisy OFF + 60 s ON with 0.5 dB passband ripple...\n";
    {
        BaselineResults bres_null = BaselineFitter::fit_with_reference(
            power_on_null, power_off_5s, false, grid.freqs_mhz, cfg
        );
        std::vector<double> cal_k, cal_db;
        double sl = 0.0, ic = 0.0;
        calibrate_and_refine(power_on_null, grid, cfg, bres_null, cal_k, cal_db, sl, ic);

        double hi_bias_sum = 0.0;
        int hi_cnt = 0;
        double off_sq = 0.0;
        int off_cnt = 0;
        for (int i = 0; i < n; ++i) {
            if (std::abs(grid.freqs_mhz[i] - HYDROGEN_REST_FREQ_MHZ) <= 0.19) {
                hi_bias_sum += cal_db[i];
                ++hi_cnt;
            } else if (bres_null.effective_passband_mask[i]) {
                off_sq += cal_db[i] * cal_db[i];
                ++off_cnt;
            }
        }
        const double hi_bias_db = hi_bias_sum / std::max(1, hi_cnt);
        const double off_rms_db = std::sqrt(off_sq / std::max(1, off_cnt));
        const double noise_inflation = off_rms_db / sigma_on_db;

        // Also test 60 s ON with 15 K H I signal
        BaselineResults bres_sig = BaselineFitter::fit_with_reference(
            power_on_sig, power_off_5s, false, grid.freqs_mhz, cfg
        );
        std::vector<double> cal_ks, cal_dbs;
        calibrate_and_refine(power_on_sig, grid, cfg, bres_sig, cal_ks, cal_dbs, sl, ic);
        const auto* pb_s = bres_sig.effective_passband_mask.empty() ? nullptr : &bres_sig.effective_passband_mask;
        const auto* hi_s = bres_sig.effective_hi_mask.empty() ? nullptr : &bres_sig.effective_hi_mask;
        AstrophysicalMetrics ms = Astrophysics::calculate_metrics(
            grid.freqs_mhz, grid.vel_kms, cal_ks, cal_dbs, cfg, pb_s, hi_s
        );

        std::cout << "    used_ref=" << bres_null.used_reference_cal
                  << " rejected=" << bres_null.reference_rejected
                  << " off_rms=" << off_rms_db << " dB (sigma_on=" << sigma_on_db
                  << " dB, ratio=" << noise_inflation << "x vs naive 3.61x)"
                  << " hi_bias=" << hi_bias_db << " dB"
                  << " | sig: TA=" << ms.gauss_fit.amplitude_k << " K v0=" << ms.gauss_fit.v_center_kms << "\n";

        TEST_ASSERT(bres_null.used_reference_cal && !bres_null.reference_rejected,
                    "2.1: fit_with_reference accepts 5s noisy OFF reference");
        TEST_ASSERT(noise_inflation < 1.6,
                    "2.1: denoised OFF avoids sqrt(13)=3.61x noise inflation (ratio < 1.6x)");
        TEST_ASSERT(std::abs(hi_bias_db) < 0.06,
                    "2.1: |hi_bias| < 0.06 dB across 0.5 dB passband ripple");
        TEST_ASSERT(bres_sig.used_reference_cal && !bres_sig.reference_rejected && ms.is_detected &&
                    std::abs(ms.gauss_fit.amplitude_k - kHiTa) < 2.0 &&
                    std::abs(ms.gauss_fit.v_center_kms - kHiV0) < 1.5,
                    "2.1: 15 K H I signal recovered accurately with 5s denoised OFF ref");
    }

    // -------------------------------------------------------------------------
    // 2.2: Deliberately corrupted/mismatched OFF reference (inverted + 3 dB step)
    // -------------------------------------------------------------------------
    std::cout << "  [2.2] Corrupted/mismatched OFF reference (inverted + 3 dB step)...\n";
    {
        std::vector<double> bad_off(n);
        for (int i = 0; i < n; ++i) {
            const double inv_db = -20.0 - (true_hw_db[i] + 20.0);
            const double step_db = (i >= n / 2) ? 3.0 : 0.0;
            bad_off[i] = std::pow(10.0, (inv_db + step_db) * 0.1);
        }

        BaselineResults bres = BaselineFitter::fit_with_reference(
            power_on_null, bad_off, false, grid.freqs_mhz, cfg
        );

        std::cout << "    used_ref=" << bres.used_reference_cal
                  << " rejected=" << bres.reference_rejected
                  << " Q=" << bres.baseline_quality_ratio
                  << " status=\"" << bres.reference_status << "\"\n";

        TEST_ASSERT(bres.reference_rejected && !bres.used_reference_cal,
                    "2.2: quality gate rejects corrupted/mismatched OFF reference");
        TEST_ASSERT(bres.baseline_quality_ratio < 1.25,
                    "2.2: seamless Auto self-cal fallback achieves clean Q < 1.25");

        // Edge case: size mismatch & all-zero reference
        std::vector<double> wrong_sz(100, 1.0);
        auto bres_sz = BaselineFitter::fit_with_reference(power_on_null, wrong_sz, false, grid.freqs_mhz, cfg);
        TEST_ASSERT(bres_sz.reference_rejected && !bres_sz.used_reference_cal,
                    "2.2: size-mismatched reference rejected cleanly");

        std::vector<double> zeros(n, 0.0);
        auto bres_zero = BaselineFitter::fit_with_reference(power_on_null, zeros, false, grid.freqs_mhz, cfg);
        TEST_ASSERT(bres_zero.reference_rejected && !bres_zero.used_reference_cal,
                    "2.2: all-zero reference rejected cleanly");
    }

    // -------------------------------------------------------------------------
    // 2.3: .bgcal.json & live passive off-band roundtrip
    // -------------------------------------------------------------------------
    std::cout << "  [2.3] DspPipeline off-band capture -> Cs16Writer -> SidecarReader .bgcal.json roundtrip...\n";
    {
        fs::path tmp_dir = fs::path("tests") / "test_tmp_qa_bgcal";
        std::error_code ec;
        fs::remove_all(tmp_dir, ec);
        fs::create_directories(tmp_dir, ec);

        constexpr int live_nfft = 2048;
        constexpr uint64_t off_fc = 1423500000ULL; // +3.1 MHz off-band
        constexpr uint32_t fs_hz = 2400000U;

        DspPipeline dsp;
        dsp.set_fft_size(live_nfft);
        dsp.set_averaging(0.80f);
        dsp.set_auto_offband_ref_capture(true);
        dsp.notify_rf_state(off_fc, fs_hz, 25.4f, false, false, false);

        // Generate quiet off-band uint8 IQ with a smooth 6 dB passband dome (3-tap FIR [0.15, 0.70, 0.15])
        SplitMix64 rng(0x777788889999AAAAULL);
        auto make_dome_chunk = [&](int num_cpx) {
            std::vector<double> wi(static_cast<size_t>(num_cpx + 2)), wq(static_cast<size_t>(num_cpx + 2));
            for (int i = 0; i < num_cpx + 2; ++i) {
                wi[static_cast<size_t>(i)] = 28.0 * rng.normal();
                wq[static_cast<size_t>(i)] = 28.0 * rng.normal();
            }
            std::vector<uint8_t> buf(static_cast<size_t>(num_cpx) * 2);
            for (int i = 0; i < num_cpx; ++i) {
                const double fi = 0.15 * wi[i] + 0.70 * wi[i + 1] + 0.15 * wi[i + 2];
                const double fq = 0.15 * wq[i] + 0.70 * wq[i + 1] + 0.15 * wq[i + 2];
                buf[2 * static_cast<size_t>(i)]     = clamp_u8(127.5 + fi);
                buf[2 * static_cast<size_t>(i) + 1] = clamp_u8(127.5 + fq);
            }
            return buf;
        };

        // Feed >= 2.05s of simulated samples (~605 batches of 4*2048 = 8192 samples)
        std::vector<float> spec;
        double pk_f = 0.0;
        float pk_db = 0.0f;
        const auto t_start = std::chrono::steady_clock::now();
        for (int b = 0; b < 610; ++b) {
            auto chunk = make_dome_chunk(live_nfft * 4);
            dsp.feed_samples(chunk.data(), chunk.size());
            dsp.get_power_spectrum(spec, pk_f, pk_db, off_fc, fs_hz);
        }

        // Wait until settled_s >= 2.05s wall-clock to exercise real passive automatic off-band capture
        const auto target_t = t_start + std::chrono::milliseconds(2100);
        if (std::chrono::steady_clock::now() < target_t) {
            std::this_thread::sleep_until(target_t);
        }
        {
            auto chunk = make_dome_chunk(live_nfft * 4);
            dsp.feed_samples(chunk.data(), chunk.size());
            dsp.get_power_spectrum(spec, pk_f, pk_db, off_fc, fs_hz);
        }

        const auto passive_ref = dsp.get_hardware_reference_snapshot();
        TEST_ASSERT(passive_ref.valid && passive_ref.source == LiveBgSource::AutoOffBandRetune,
                    "2.3: Passive automatic off-band reference capture triggered cleanly");
        TEST_ASSERT(dsp.get_active_bg_source() == LiveBgSource::AutoOffBandRetune,
                    "2.3: DspPipeline switched active background source to AutoOffBandRetune");

        // Now also exercise explicit capture_current_as_hardware_reference
        bool cap_ok = dsp.capture_current_as_hardware_reference(LiveBgSource::ManualCapture);
        TEST_ASSERT(cap_ok, "2.3: capture_current_as_hardware_reference succeeded");
        HardwarePassbandReference bg_ref = dsp.get_hardware_reference_snapshot();
        TEST_ASSERT(bg_ref.valid && bg_ref.fft_size == live_nfft &&
                    static_cast<int>(bg_ref.norm_gain_linear.size()) == live_nfft,
                    "2.3: captured HardwarePassbandReference has valid gain curve of length N");

        // Record CS16 with attached bg_ref
        const std::string cs16_path = (tmp_dir / "bgcal_roundtrip.cs16").string();
        {
            Cs16Writer writer(tmp_dir.string());
            std::string started = writer.start_recording(
                fs_hz, 1420500000ULL, "QA-Virtual-SDR", 25.4f, false, cs16_path, 0.0, &bg_ref
            );
            TEST_ASSERT(!started.empty(), "2.3: Cs16Writer started recording with bg_ref");
            auto iq = make_dome_chunk(8192);
            writer.feed_samples(iq.data(), iq.size());
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
            writer.stop_recording();
        }

        // Parse sidecar + load .bgcal.json + resample_passband_gain
        ObservationMetadata meta = SidecarReader::parse(cs16_path);
        TEST_ASSERT(meta.found_sidecar && meta.has_bg_ref && !meta.bg_ref_spectrum_path.empty(),
                    "2.3: SidecarReader::parse discovered linked .bgcal.json reference");
        TEST_ASSERT(fs::exists(meta.bg_ref_spectrum_path),
                    "2.3: .bgcal.json file exists on disk");

        HardwarePassbandReference loaded;
        bool load_ok = SidecarReader::load_bgcal_json(meta.bg_ref_spectrum_path, loaded);
        TEST_ASSERT(load_ok && loaded.valid, "2.3: SidecarReader::load_bgcal_json succeeded");
        TEST_ASSERT(loaded.source == bg_ref.source &&
                    loaded.ref_center_freq_hz == bg_ref.ref_center_freq_hz &&
                    loaded.sample_rate_hz == bg_ref.sample_rate_hz &&
                    loaded.fft_size == bg_ref.fft_size &&
                    loaded.auto_gain == bg_ref.auto_gain &&
                    loaded.bias_tee == bg_ref.bias_tee &&
                    std::abs(loaded.gain_db - bg_ref.gain_db) < 0.02f &&
                    std::abs(loaded.integration_s - bg_ref.integration_s) < 0.005,
                    "2.3: .bgcal.json metadata roundtripped identically");

        double max_gain_diff = 0.0;
        if (loaded.norm_gain_linear.size() == bg_ref.norm_gain_linear.size()) {
            for (size_t i = 0; i < bg_ref.norm_gain_linear.size(); ++i) {
                max_gain_diff = std::max(max_gain_diff, std::abs(loaded.norm_gain_linear[i] - bg_ref.norm_gain_linear[i]));
            }
        } else {
            max_gain_diff = 999.0;
        }
        TEST_ASSERT(max_gain_diff < 1e-6,
                    "2.3: norm_gain_linear roundtripped within 1e-6 (max_diff=" + std::to_string(max_gain_diff) + ")");

        // Resample to 1x, 2x, 0.5x FFT sizes
        auto r_same = SidecarReader::resample_passband_gain(loaded.norm_gain_linear, live_nfft);
        auto r_up   = SidecarReader::resample_passband_gain(loaded.norm_gain_linear, live_nfft * 2);
        auto r_down = SidecarReader::resample_passband_gain(loaded.norm_gain_linear, live_nfft / 2);

        double same_diff = 0.0;
        for (int i = 0; i < live_nfft; ++i) {
            same_diff = std::max(same_diff, std::abs(r_same[i] - loaded.norm_gain_linear[i]));
        }
        TEST_ASSERT(r_same.size() == static_cast<size_t>(live_nfft) && same_diff < 1e-12,
                    "2.3: resample_passband_gain(same N) is exact identity");
        TEST_ASSERT(r_up.size() == static_cast<size_t>(live_nfft * 2) &&
                    std::abs(r_up[live_nfft] - loaded.norm_gain_linear[live_nfft / 2]) < 1e-3,
                    "2.3: resample_passband_gain(2*N) preserves DC bin alignment");
        TEST_ASSERT(r_down.size() == static_cast<size_t>(live_nfft / 2) &&
                    std::abs(r_down[live_nfft / 4] - loaded.norm_gain_linear[live_nfft / 2]) < 1e-3,
                    "2.3: resample_passband_gain(N/2) preserves DC bin alignment");

        fs::remove_all(tmp_dir, ec);
    }
}

// =============================================================================
// SECTION 3: Mathematical Integrity Deep Verification
// =============================================================================
static void test_mathematical_integrity() {
    std::cout << "\n[Section 3] Mathematical Integrity Deep Verification...\n";

    // -------------------------------------------------------------------------
    // 3.1: Short-integration Gamma(K=5) unbiasedness (mean cal_k within +/-0.5 K)
    // -------------------------------------------------------------------------
    std::cout << "  [3.1] Short-integration Gamma(K=5) unbiasedness...\n";
    {
        constexpr int n = 4096;
        constexpr int kTrials = 16;
        AstroConfig cfg;
        cfg.fft_size = n;
        cfg.system_temp_k = 100.0;
        cfg.auto_skirt_trim = false;
        cfg.passband_edge_fraction = 0.08;
        auto grid = make_grid(n, cfg.center_freq_hz, cfg.sample_rate_hz);

        for (BaselineMethod meth : {BaselineMethod::Auto, BaselineMethod::ALS, BaselineMethod::Poly}) {
            cfg.baseline_method = meth;
            double ensemble_sum_k = 0.0;
            size_t ensemble_cnt = 0;

            for (int t = 0; t < kTrials; ++t) {
                SplitMix64 rng(0xC0FFEE0000ULL + static_cast<uint64_t>(t) * 1337ULL + static_cast<uint64_t>(meth) * 17ULL);
                std::vector<double> power(n);
                for (int i = 0; i < n; ++i) {
                    const double u = (static_cast<double>(i) - 0.5 * (n - 1)) / (0.5 * (n - 1));
                    const double base_lin = std::pow(10.0, (-20.0 - 0.3 * u * u) * 0.1);
                    power[i] = base_lin * rng.gamma_unit_mean(5);
                }

                BaselineResults bres = BaselineFitter::fit(power, grid.freqs_mhz, cfg);
                for (int i = 0; i < n; ++i) {
                    if (bres.effective_passband_mask[i] && !bres.effective_hi_mask[i]) {
                        const double bp = std::max(1e-30, bres.baseline_power[i]);
                        const double tk = cfg.system_temp_k * (power[i] - bp) / bp;
                        ensemble_sum_k += tk;
                        ++ensemble_cnt;
                    }
                }
            }
            const double mean_cal_k = ensemble_sum_k / static_cast<double>(std::max<size_t>(1, ensemble_cnt));
            const std::string mname = baseline_method_to_string(meth);
            std::cout << "    Gamma(K=5) [" << mname << "] ensemble mean cal_k = " << mean_cal_k << " K\n";
            TEST_ASSERT(std::abs(mean_cal_k) <= 0.5,
                        "3.1 (" + mname + "): Gamma(K=5) mean cal_k within +/-0.5 K (got " + std::to_string(mean_cal_k) + " K)");
        }
    }

    // -------------------------------------------------------------------------
    // 3.2: Chebyshev fit_poly wide gap stability (g ~ 0.35, poly_degree = 16)
    // -------------------------------------------------------------------------
    std::cout << "  [3.2] Chebyshev fit_poly wide-gap stability (g ~ 0.35, degree=16)...\n";
    {
        constexpr int n = 4096;
        AstroConfig cfg;
        cfg.fft_size = n;
        cfg.baseline_method = BaselineMethod::Poly;
        cfg.poly_degree = 16;
        cfg.auto_skirt_trim = false;
        cfg.passband_edge_fraction = 0.08;
        // Usable passband is 0.84 * 2.4 MHz = 2.016 MHz. Gap of 0.35 * 2.016 = 0.7056 MHz -> half-width = 352.8 kHz
        cfg.hi_protection_half_width_khz = 352.8;
        auto grid = make_grid(n, cfg.center_freq_hz, cfg.sample_rate_hz);

        SplitMix64 rng(0xDEADBEEF12345678ULL);
        const double sigma_db = 0.05;
        std::vector<double> true_base_db(n), power(n);
        for (int i = 0; i < n; ++i) {
            const double u = (static_cast<double>(i) - 0.5 * (n - 1)) / (0.5 * (n - 1));
            true_base_db[i] = -20.0 - 0.4 * u * u + 0.2 * u - 0.1 * u * u * u;
            const double noisy_db = true_base_db[i] + sigma_db * rng.normal();
            power[i] = std::pow(10.0, noisy_db * 0.1);
        }

        BaselineResults bres = BaselineFitter::fit(power, grid.freqs_mhz, cfg);

        int gap_cnt = 0, pb_cnt = 0;
        double gap_sq = 0.0, max_gap_err = 0.0;
        for (int i = 0; i < n; ++i) {
            if (bres.effective_passband_mask[i]) {
                ++pb_cnt;
                if (bres.effective_hi_mask[i]) {
                    const double err = std::abs(bres.baseline_db[i] - true_base_db[i]);
                    gap_sq += err * err;
                    max_gap_err = std::max(max_gap_err, err);
                    ++gap_cnt;
                }
            }
        }
        const double actual_g = static_cast<double>(gap_cnt) / std::max(1, pb_cnt);
        const double gap_rmse = std::sqrt(gap_sq / std::max(1, gap_cnt));
        const double amp_ratio = gap_rmse / sigma_db;

        std::cout << "    g=" << actual_g << " gap_rmse=" << gap_rmse
                  << " dB (amp_ratio=" << amp_ratio << "x, max_err=" << max_gap_err << " dB)\n";

        TEST_ASSERT(actual_g > 0.30 && actual_g < 0.40, "3.2: verified wide gap fraction g ~ 0.35");
        TEST_ASSERT(amp_ratio < 3.0 && max_gap_err < 0.30,
                    "3.2: Chebyshev fit_poly bounded across g=0.35 gap (no Runge explosion)");
    }

    // -------------------------------------------------------------------------
    // 3.3: RFIFilter upgrades (on-bin & half-bin Blackman CW in HI, real HI untouched, dropout)
    // -------------------------------------------------------------------------
    std::cout << "  [3.3] RFIFilter upgrades (on-bin & half-bin Blackman CW, real HI preserved, dropout)...\n";
    {
        constexpr int n = 4096;
        AstroConfig cfg;
        cfg.fft_size = n;
        cfg.window = WindowType::Blackman;
        cfg.auto_skirt_trim = false;
        cfg.passband_edge_fraction = 0.08;
        auto grid = make_grid(n, cfg.center_freq_hz, cfg.sample_rate_hz);

        // Compute exact Blackman-windowed CW power template for on-bin (frac=0.0) and half-bin (frac=0.5)
        auto make_blackman_cw_template = [&](double frac_offset) {
            auto win = StreamingProcessor::generate_window(WindowType::Blackman, n);
            kiss_fft_cfg kcfg = kiss_fft_alloc(n, 0, nullptr, nullptr);
            std::vector<kiss_fft_cpx> in(n), out(n);
            const double k_tone = static_cast<double>(n / 4) + frac_offset;
            for (int i = 0; i < n; ++i) {
                const double ph = kTwoPi * k_tone * static_cast<double>(i) / static_cast<double>(n);
                in[i].r = static_cast<float>(std::cos(ph)) * win[i];
                in[i].i = static_cast<float>(std::sin(ph)) * win[i];
            }
            kiss_fft(kcfg, in.data(), out.data());
            kiss_fft_free(kcfg);

            std::vector<double> pwr(n);
            double peak = 0.0;
            for (int i = 0; i < n; ++i) {
                pwr[i] = static_cast<double>(out[i].r) * out[i].r + static_cast<double>(out[i].i) * out[i].i;
                peak = std::max(peak, pwr[i]);
            }
            const int center = n / 4;
            // Extract +/- 12 bins around center, normalized to peak = 1.0
            std::vector<double> kernel(25, 0.0);
            for (int d = -12; d <= 12; ++d) {
                kernel[static_cast<size_t>(d + 12)] = pwr[static_cast<size_t>(center + d)] / std::max(1e-30, peak);
            }
            return kernel;
        };

        const auto kern_onbin   = make_blackman_cw_template(0.0);
        const auto kern_halfbin = make_blackman_cw_template(0.5);

        SplitMix64 rng(0x33339999AAAABBBBULL);
        std::vector<double> clean_base(n);
        for (int i = 0; i < n; ++i) {
            const double u = (static_cast<double>(i) - 0.5 * (n - 1)) / (0.5 * (n - 1));
            const double base_lin = std::pow(10.0, (-20.0 - 0.4 * u * u) * 0.1);
            clean_base[i] = base_lin * std::max(0.1, 1.0 + 0.005 * rng.normal());
        }

        const int hi_center = find_nearest_vel_bin(grid.vel_kms, 0.0);
        const int cw1_bin = hi_center - 200; // -24.7 km/s: inside +/-40.1 km/s H I window, clear of v=0 line
        const int cw2_bin = hi_center + 200; // +24.7 km/s: inside +/-40.1 km/s H I window, clear of v=0 line
        const int drop_bin = n / 4;          // clean continuum

        // Build spectrum with: on-bin +15 dB CW, half-bin +15 dB CW, real 10 K FWHM=6 km/s H I, and power=0.0 dropout
        std::vector<double> power = clean_base;
        const double hi_sig_kms = 6.0 / GAUSSIAN_SIGMA_TO_FWHM;
        for (int i = 0; i < n; ++i) {
            const double hi_k = 10.0 * std::exp(-0.5 * std::pow((grid.vel_kms[i] - 0.0) / hi_sig_kms, 2.0));
            power[i] *= (1.0 + hi_k / cfg.system_temp_k);
        }
        const double cw_mult = std::pow(10.0, 15.0 * 0.1) - 1.0; // +15 dB peak above local continuum
        for (int d = -12; d <= 12; ++d) {
            power[static_cast<size_t>(cw1_bin + d)] += clean_base[static_cast<size_t>(cw1_bin)] * cw_mult * kern_onbin[static_cast<size_t>(d + 12)];
            power[static_cast<size_t>(cw2_bin + d)] += clean_base[static_cast<size_t>(cw2_bin)] * cw_mult * kern_halfbin[static_cast<size_t>(d + 12)];
        }
        const double expected_drop_cont = clean_base[static_cast<size_t>(drop_bin)];
        power[static_cast<size_t>(drop_bin)] = 0.0;

        int num_rfi = 0;
        std::vector<uint8_t> flagged;
        std::vector<double> mitigated = RFIFilter::mitigate(
            power, grid.freqs_mhz, cfg, num_rfi, nullptr, true, &flagged
        );

        // Verify on-bin & half-bin CW birdies + mainlobe shoulders excised cleanly
        double max_cw1_res_db = 0.0, max_cw2_res_db = 0.0;
        for (int d = -3; d <= 3; ++d) {
            const double r1 = std::abs(10.0 * std::log10(mitigated[cw1_bin + d] / clean_base[cw1_bin + d]));
            const double r2 = std::abs(10.0 * std::log10(mitigated[cw2_bin + d] / clean_base[cw2_bin + d]));
            max_cw1_res_db = std::max(max_cw1_res_db, r1);
            max_cw2_res_db = std::max(max_cw2_res_db, r2);
        }

        // Verify real 10 K, FWHM=6 km/s H I line (within +/- 12 km/s of v=0) is 100% untouched
        int hi_line_flagged = 0;
        double hi_line_max_diff = 0.0;
        for (int i = 0; i < n; ++i) {
            if (std::abs(grid.vel_kms[i]) <= 12.0) {
                if (flagged[i]) ++hi_line_flagged;
                hi_line_max_diff = std::max(hi_line_max_diff, std::abs(mitigated[i] - power[i]));
            }
        }

        const double drop_rel_err = std::abs(mitigated[drop_bin] - expected_drop_cont) / expected_drop_cont;

        std::cout << "    num_rfi=" << num_rfi
                  << " cw1_onbin_res=" << max_cw1_res_db << " dB"
                  << " cw2_halfbin_res=" << max_cw2_res_db << " dB"
                  << " hi_flagged=" << hi_line_flagged
                  << " drop_rel_err=" << drop_rel_err << "\n";

        TEST_ASSERT(flagged[cw1_bin] != 0 && max_cw1_res_db < 0.5,
                    "3.3: on-bin +15 dB Blackman CW birdie & shoulders excised cleanly inside H I window");
        TEST_ASSERT(flagged[cw2_bin] != 0 && flagged[cw2_bin + 1] != 0 && max_cw2_res_db < 0.5,
                    "3.3: half-bin +15 dB Blackman CW birdie & shoulders excised cleanly inside H I window");
        TEST_ASSERT(hi_line_flagged == 0 && hi_line_max_diff == 0.0,
                    "3.3: real 10 K FWHM=6 km/s thermal H I line completely untouched");
        TEST_ASSERT(flagged[drop_bin] != 0 && drop_rel_err < 0.05,
                    "3.3: negative dropout bin (power=0.0) in continuum excised & interpolated cleanly");
    }

    // -------------------------------------------------------------------------
    // 3.4: Astrophysics radiative transfer & gating
    // -------------------------------------------------------------------------
    std::cout << "  [3.4] Astrophysics: resolution-invariant SNR, faint broad line, tau saturation, non-detection, refine_local identity...\n";
    {
        // (a) Resolution-invariant matched-filter SNR across N=2048 (dv=0.247) vs N=8192 (dv=0.062)
        // Generate an identical physical line (12 K, FWHM=12 km/s) with radiometer-consistent thermal noise
        // sigma_th(N) = sigma_0 * sqrt(N / 2048), averaged over 6 seeds to cancel random realization variance.
        double snr_2048_sum = 0.0, snr_8192_sum = 0.0;
        constexpr int kResSeeds = 6;
        const double line_sig = 12.0 / GAUSSIAN_SIGMA_TO_FWHM;

        for (int s = 0; s < kResSeeds; ++s) {
            for (int nfft : {2048, 8192}) {
                AstroConfig cfg;
                cfg.fft_size = nfft;
                cfg.sample_rate_hz = 2.4e6;
                cfg.center_freq_hz = 1420.5e6;
                cfg.window = WindowType::Blackman;
                cfg.enable_welch_overlap = true;
                auto grid = make_grid(nfft, cfg.center_freq_hz, cfg.sample_rate_hz);

                // Radiometer scaling for identical observation duration: sigma_th ~ sqrt(N)
                const double sigma_th_k = (nfft == 2048) ? 1.0 : 2.0;
                SplitMix64 rng(0x505000ULL + static_cast<uint64_t>(s) * 991ULL + static_cast<uint64_t>(nfft));
                std::vector<double> cal_k(nfft), cal_db(nfft);
                for (int i = 0; i < nfft; ++i) {
                    const double sig = 12.0 * std::exp(-0.5 * std::pow((grid.vel_kms[i] - 5.0) / line_sig, 2.0));
                    cal_k[i] = sig + sigma_th_k * rng.normal();
                    cal_db[i] = 10.0 * std::log10(std::max(1e-6, 1.0 + cal_k[i] / cfg.system_temp_k));
                }
                AstrophysicalMetrics m = Astrophysics::calculate_metrics(
                    grid.freqs_mhz, grid.vel_kms, cal_k, cal_db, cfg
                );
                if (nfft == 2048) snr_2048_sum += m.snr_matched;
                else              snr_8192_sum += m.snr_matched;
            }
        }
        const double snr_2048 = snr_2048_sum / kResSeeds;
        const double snr_8192 = snr_8192_sum / kResSeeds;
        const double rel_diff = std::abs(snr_2048 - snr_8192) / std::max(1e-6, 0.5 * (snr_2048 + snr_8192));
        std::cout << "    Res-invariant SNR: N=2048 -> " << snr_2048 << ", N=8192 -> " << snr_8192
                  << " (rel_diff=" << (rel_diff * 100.0) << "%)\n";
        TEST_ASSERT(snr_2048 > 10.0 && snr_8192 > 10.0 && rel_diff < 0.12,
                    "3.4a: matched-filter SNR is resolution-invariant between N=2048 and N=8192 (<12% diff)");

        // (b) Faint broad H I line (2.5 K, FWHM=32 km/s, sigma_th=1.0 K, flat thermal baseline)
        {
            constexpr int n = 4096;
            AstroConfig cfg;
            cfg.fft_size = n;
            auto grid = make_grid(n, cfg.center_freq_hz, cfg.sample_rate_hz);
            SplitMix64 rng(0x6060707080809090ULL);
            const double broad_sig = 32.0 / GAUSSIAN_SIGMA_TO_FWHM;
            std::vector<double> cal_k(n), cal_db(n);
            for (int i = 0; i < n; ++i) {
                const double sig = 2.5 * std::exp(-0.5 * std::pow((grid.vel_kms[i] - 2.0) / broad_sig, 2.0));
                cal_k[i] = sig + 1.0 * rng.normal();
                cal_db[i] = 10.0 * std::log10(std::max(1e-6, 1.0 + cal_k[i] / cfg.system_temp_k));
            }
            AstrophysicalMetrics m = Astrophysics::calculate_metrics(
                grid.freqs_mhz, grid.vel_kms, cal_k, cal_db, cfg
            );
            std::cout << "    Faint broad line (2.5 K, 32 km/s): detected=" << (m.is_detected ? "YES" : "NO")
                      << " snr_mf=" << m.snr_matched << " dBIC=" << m.gauss_fit.delta_bic
                      << " fwhm=" << m.fwhm_kms << "\n";
            TEST_ASSERT(m.is_detected && m.gauss_fit.success,
                        "3.4b: faint broad H I line (2.5 K, FWHM=32 km/s, sigma=1.0 K) detected cleanly");
            TEST_ASSERT(std::abs(m.fwhm_kms - 32.0) < 6.0,
                        "3.4b: faint broad H I line FWHM recovered within +/-6 km/s");
        }

        // (c) Optical depth saturation (T_peak = 148 K, T_s = 150 K, T_bg = 2.7255 K)
        {
            constexpr int n = 4096;
            AstroConfig cfg;
            cfg.fft_size = n;
            cfg.spin_temp_k = 150.0;
            cfg.background_temp_k = 2.7255;
            auto grid = make_grid(n, cfg.center_freq_hz, cfg.sample_rate_hz);
            const double sig = 12.0 / GAUSSIAN_SIGMA_TO_FWHM;
            std::vector<double> cal_k(n), cal_db(n);
            for (int i = 0; i < n; ++i) {
                cal_k[i] = 148.0 * std::exp(-0.5 * std::pow((grid.vel_kms[i] - 0.0) / sig, 2.0));
                cal_db[i] = 10.0 * std::log10(std::max(1e-6, 1.0 + cal_k[i] / cfg.system_temp_k));
            }
            AstrophysicalMetrics m = Astrophysics::calculate_metrics(
                grid.freqs_mhz, grid.vel_kms, cal_k, cal_db, cfg
            );
            const double expected_tau_cap = -std::log(1.0 - 0.98); // ~3.912023
            std::cout << "    Tau saturation: sat=" << (m.optical_depth_saturated ? "YES" : "NO")
                      << " tau=" << m.peak_optical_depth
                      << " N_HI_thin=" << m.column_density_cm2
                      << " N_HI_thick=" << m.column_density_thick_cm2 << "\n";
            TEST_ASSERT(m.is_detected && m.optical_depth_saturated,
                        "3.4c: optical_depth_saturated == true when T_peak=148 K, Ts=150 K, Tbg=2.7255 K");
            TEST_ASSERT(std::isfinite(m.peak_optical_depth) && m.peak_optical_depth > 0.0 &&
                        std::abs(m.peak_optical_depth - expected_tau_cap) < 0.02 &&
                        m.peak_optical_depth < 5.0,
                        "3.4c: saturated tau is finite positive lower bound (~3.91, not NaN/Inf/6.91)");
            TEST_ASSERT(std::isfinite(m.column_density_thick_cm2) &&
                        m.column_density_thick_cm2 > m.column_density_cm2,
                        "3.4c: saturated N_HI,thick is finite and exceeds optically-thin N_HI");
        }

        // (d) Non-detection clears gauss_fit.success == false and zeroes derived widths/tau/T_k,max
        {
            constexpr int n = 4096;
            AstroConfig cfg;
            cfg.fft_size = n;
            auto grid = make_grid(n, cfg.center_freq_hz, cfg.sample_rate_hz);
            SplitMix64 rng(0x707080809090A0A0ULL);
            std::vector<double> cal_k(n), cal_db(n);
            for (int i = 0; i < n; ++i) {
                cal_k[i] = 1.0 * rng.normal();
                cal_db[i] = 10.0 * std::log10(std::max(1e-6, 1.0 + cal_k[i] / cfg.system_temp_k));
            }
            AstrophysicalMetrics m = Astrophysics::calculate_metrics(
                grid.freqs_mhz, grid.vel_kms, cal_k, cal_db, cfg
            );
            bool curve_all_zero = true;
            for (double v : m.gauss_fit.fitted_curve) {
                if (v != 0.0) { curve_all_zero = false; break; }
            }
            TEST_ASSERT(!m.is_detected, "3.4d: pure noise yields is_detected == false");
            TEST_ASSERT(!m.gauss_fit.success, "3.4d: non-detection clears gauss_fit.success == false");
            TEST_ASSERT(m.fwhm_kms == 0.0 && m.sigma_kms == 0.0 &&
                        m.w50_kms == 0.0 && m.w20_kms == 0.0 &&
                        m.peak_optical_depth == 0.0 && !m.optical_depth_saturated &&
                        m.doppler_temp_max_k == 0.0 && m.equivalent_width_kms == 0.0 &&
                        m.gauss_fit.amplitude_k == 0.0 && m.gauss_fit.fwhm_kms == 0.0 &&
                        curve_all_zero,
                        "3.4d: non-detection zeroes derived widths, tau, T_k,max, and fitted curve");
        }

        // (e) refine_local with baseline_power & baseline_db maintains exact algebraic identity (< 1e-6)
        {
            constexpr int n = 4096;
            AstroConfig cfg;
            cfg.fft_size = n;
            cfg.local_baseline_order = 1;
            auto grid = make_grid(n, cfg.center_freq_hz, cfg.sample_rate_hz);
            SplitMix64 rng(0x80809090A0A0B0B0ULL);

            std::vector<double> rfi_clean(n), bp(n), bdb(n), cal_k(n), cal_db(n);
            std::vector<uint8_t> pb_mask(n, 1), hi_mask(n, 0);
            for (int i = 0; i < n; ++i) {
                if (i < n / 10 || i >= n - n / 10) pb_mask[i] = 0;
                if (std::abs(grid.vel_kms[i]) <= 40.0) hi_mask[i] = 1;

                const double u = (static_cast<double>(i) - 0.5 * (n - 1)) / (0.5 * (n - 1));
                bdb[i] = -20.0 - 0.3 * u * u;
                bp[i] = std::pow(10.0, bdb[i] * 0.1);
                // Deliberate local offset +3.5 K and slope +0.025 K/(km/s) so refine_local performs real update
                const double local_drift_k = 3.5 + 0.025 * std::clamp(grid.vel_kms[i], -160.0, 160.0);
                const double hi_k = 12.0 * std::exp(-0.5 * std::pow(grid.vel_kms[i] / 6.0, 2.0));
                const double mult = std::max(0.1, 1.0 + (local_drift_k + hi_k + 0.4 * rng.normal()) / cfg.system_temp_k);
                rfi_clean[i] = bp[i] * mult;
                cal_k[i] = cfg.system_temp_k * (rfi_clean[i] - bp[i]) / bp[i];
                cal_db[i] = 10.0 * std::log10(rfi_clean[i] / bp[i]);
            }

            double slope = 0.0, intercept = 0.0;
            BaselineFitter::refine_local(
                grid.vel_kms, cal_k, cal_db, cfg, slope, intercept,
                &pb_mask, &hi_mask, true, &bp, &bdb
            );

            double max_db_id_err = 0.0;
            double max_bp_bdb_err = 0.0;
            double max_k_id_err = 0.0;
            for (int i = 0; i < n; ++i) {
                const double lhs_db = 10.0 * std::log10(rfi_clean[i] / bp[i]);
                max_db_id_err = std::max(max_db_id_err, std::abs(lhs_db - cal_db[i]));
                max_bp_bdb_err = std::max(max_bp_bdb_err, std::abs(10.0 * std::log10(bp[i]) - bdb[i]));
                const double lhs_k = cfg.system_temp_k * (rfi_clean[i] - bp[i]) / bp[i];
                max_k_id_err = std::max(max_k_id_err, std::abs(lhs_k - cal_k[i]));
            }
            std::cout << "    refine_local: intercept=" << intercept << " K, slope=" << slope
                      << " K/(km/s), max_db_err=" << max_db_id_err
                      << ", max_bp_bdb_err=" << max_bp_bdb_err
                      << ", max_k_err=" << max_k_id_err << "\n";

            TEST_ASSERT(std::abs(intercept) > 1.0 && std::abs(slope) > 0.01,
                        "3.4e: refine_local non-vacuously corrected deliberate offset & slope");
            TEST_ASSERT(max_db_id_err < 1e-6,
                        "3.4e: |10*log10(rfi_clean/baseline_power) - calibrated_db| < 1e-6");
            TEST_ASSERT(max_bp_bdb_err < 1e-6 && max_k_id_err < 1e-6,
                        "3.4e: baseline_db and calibrated_k stay algebraically exact (< 1e-6)");
        }
    }

    // -------------------------------------------------------------------------
    // 3.5: VirtualSdrDevice 4-pole near-Gaussian & HW controls (1.024 MSPS, ppm, bias_tee)
    // -------------------------------------------------------------------------
    std::cout << "  [3.5] VirtualSdrDevice: 1.024 MSPS spur placement, PPM shift, bias-tee SNR boost...\n";
    {
        auto capture_avg_psd = [](VirtualSdrDevice& sdr, int nfft, int num_blocks) -> std::vector<double> {
            std::vector<uint8_t> raw(static_cast<size_t>(nfft) * 2 * static_cast<size_t>(num_blocks));
            int offset = 0;
            const int total_bytes = static_cast<int>(raw.size());
            while (offset < total_bytes) {
                int got = 0;
                const int want = std::min(65536, total_bytes - offset);
                int rc = sdr.read_samples(raw.data() + offset, want, &got);
                if (rc != 0 || got <= 0) break;
                offset += got;
            }
            auto win = StreamingProcessor::generate_window(WindowType::Blackman, nfft);
            kiss_fft_cfg kcfg = kiss_fft_alloc(nfft, 0, nullptr, nullptr);
            std::vector<kiss_fft_cpx> in(nfft), out(nfft);
            std::vector<double> acc(nfft, 0.0);
            const int hop_bytes = nfft; // 50% Welch overlap (nfft/2 complex samples = nfft bytes)
            const int num_frames = (offset >= nfft * 2) ? (1 + (offset - nfft * 2) / hop_bytes) : 0;
            for (int b = 0; b < num_frames; ++b) {
                const uint8_t* ptr = raw.data() + static_cast<size_t>(b) * static_cast<size_t>(hop_bytes);
                for (int i = 0; i < nfft; ++i) {
                    in[i].r = (static_cast<float>(ptr[2 * i]) - 127.5f) * win[i];
                    in[i].i = (static_cast<float>(ptr[2 * i + 1]) - 127.5f) * win[i];
                }
                kiss_fft(kcfg, in.data(), out.data());
                const int half = nfft / 2;
                for (int i = 0; i < nfft; ++i) {
                    const int s = (i + half) % nfft;
                    acc[s] += static_cast<double>(out[i].r) * out[i].r + static_cast<double>(out[i].i) * out[i].i;
                }
            }
            kiss_fft_free(kcfg);
            if (num_frames > 0) {
                for (double& v : acc) v /= static_cast<double>(num_frames);
            }
            return acc;
        };

        // (a) 1.024 MSPS: no CW spur aliasing into H I window; CW spur sits at -0.295*Fs (~1420.198 MHz)
        {
            constexpr int nfft = 2048;
            constexpr uint32_t fs_low = 1024000U;
            constexpr uint64_t fc = 1420500000ULL;
            VirtualSdrDevice sdr;
            sdr.open(0);
            sdr.set_sample_rate(fs_low);
            sdr.set_frequency(fc);
            sdr.set_gain(25.4f, false);
            sdr.set_ppm(0);
            sdr.set_bias_tee(false);

            auto psd = capture_avg_psd(sdr, nfft, 64);
            sdr.close();

            const double f0 = static_cast<double>(fc) - 0.5 * static_cast<double>(fs_low);
            const double df = static_cast<double>(fs_low) / static_cast<double>(nfft);

            // Find strongest narrowband spur outside DC notch
            int spur_idx = -1;
            double spur_max = 0.0;
            double max_hi_narrow_ratio = 0.0;
            for (int i = 10; i < nfft - 10; ++i) {
                if (std::abs(i - nfft / 2) <= 6) continue;
                const double f_hz = f0 + i * df;
                if (psd[i] > spur_max) {
                    spur_max = psd[i];
                    spur_idx = i;
                }
                // Check narrowband 1-bin excess over local 15-bin neighborhood inside H I window
                if (std::abs(f_hz - HYDROGEN_REST_FREQ_HZ) <= 190000.0) {
                    const double local_avg = 0.5 * (psd[i - 5] + psd[i + 5]);
                    max_hi_narrow_ratio = std::max(max_hi_narrow_ratio, psd[i] / std::max(1e-30, local_avg));
                }
            }
            const double spur_freq_mhz = (f0 + spur_idx * df) * 1e-6;
            const double expected_spur_mhz = (static_cast<double>(fc) - 0.295 * static_cast<double>(fs_low)) * 1e-6;
            const bool spur_outside_hi = std::abs(spur_freq_mhz - HYDROGEN_REST_FREQ_MHZ) > 0.190;

            std::cout << "    1.024 MSPS: spur_f=" << spur_freq_mhz << " MHz (expected " << expected_spur_mhz
                      << " MHz), outside_HI=" << (spur_outside_hi ? "YES" : "NO")
                      << ", max_HI_narrow_ratio=" << max_hi_narrow_ratio << "\n";

            TEST_ASSERT(spur_idx >= 0 && std::abs(spur_freq_mhz - expected_spur_mhz) < 0.005,
                        "3.5a: 1.024 MSPS CW spur placed cleanly at -0.295*Fs without aliasing");
            TEST_ASSERT(spur_outside_hi && max_hi_narrow_ratio < 2.0,
                        "3.5a: H I window at 1.024 MSPS is completely free of aliased CW spurs");
        }

        // (b) PPM shifts H I line peak frequency accurately
        {
            constexpr int nfft = 2048;
            constexpr uint32_t fs_hz = 2400000U;
            constexpr uint64_t fc = 1420500000ULL;
            auto find_hi_centroid_hz = [&](int ppm_val) -> double {
                VirtualSdrDevice sdr;
                sdr.open(0);
                sdr.set_sample_rate(fs_hz);
                sdr.set_frequency(fc);
                sdr.set_gain(25.4f, false);
                sdr.set_ppm(ppm_val);
                sdr.set_bias_tee(true);
                auto psd = capture_avg_psd(sdr, nfft, 220);
                sdr.close();

                const double f0 = static_cast<double>(fc) - 0.5 * static_cast<double>(fs_hz);
                const double df = static_cast<double>(fs_hz) / static_cast<double>(nfft);
                // Measure continuum median floor away from H I, DC, and CW spur
                std::vector<double> floor_s;
                for (int i = nfft / 2 + 30; i < nfft - nfft / 8; ++i) {
                    floor_s.push_back(psd[i]);
                }
                std::nth_element(floor_s.begin(), floor_s.begin() + floor_s.size() / 2, floor_s.end());
                const double med = floor_s[floor_s.size() / 2];

                // Build calibrated Kelvin-like excess & fit Gaussian over [-350 kHz, -20 kHz] of fc
                std::vector<double> freq_khz(nfft), temp_k(nfft);
                std::vector<uint8_t> win_mask(nfft, 0);
                for (int i = 0; i < nfft; ++i) {
                    const double f_hz = f0 + i * df;
                    const double off_khz = (f_hz - static_cast<double>(fc)) * 1e-3;
                    freq_khz[i] = off_khz;
                    const double ex = 100.0 * (psd[i] - med) / std::max(1e-30, med);
                    temp_k[i] = (psd[i] < 3.0 * med) ? ex : 0.0;
                    if (off_khz >= -320.0 && off_khz <= -25.0 && std::abs(i - nfft / 2) > 8) {
                        win_mask[i] = 1;
                    }
                }
                auto gfit = Astrophysics::fit_gaussian(freq_khz, temp_k, win_mask);
                if (gfit.success) {
                    return static_cast<double>(fc) + gfit.v_center_kms * 1e3;
                }
                // Fallback: intensity-weighted centroid above 50% of peak excess
                double w_sum = 0.0, wf_sum = 0.0;
                for (int i = 0; i < nfft; ++i) {
                    if (win_mask[i] && temp_k[i] > 10.0) {
                        w_sum += temp_k[i];
                        wf_sum += temp_k[i] * (f0 + i * df);
                    }
                }
                return (w_sum > 0.0) ? (wf_sum / w_sum) : static_cast<double>(fc);
            };

            const double f_ppm0 = find_hi_centroid_hz(0);
            const double f_ppm50 = find_hi_centroid_hz(50);
            const double actual_shift_khz = (f_ppm50 - f_ppm0) * 1e-3;
            const double expected_shift_khz = -50.0e-6 * static_cast<double>(fc) * 1e-3; // -71.025 kHz

            std::cout << "    PPM shift (+50 ppm): actual=" << actual_shift_khz
                      << " kHz (expected " << expected_shift_khz << " kHz)\n";
            TEST_ASSERT(std::abs(actual_shift_khz - expected_shift_khz) < 8.0,
                        "3.5b: VirtualSdrDevice set_ppm(+50) shifts H I peak by ~-71 kHz");
        }

        // (c) bias_tee boosts H I SNR (~+21% excess PSD)
        {
            constexpr int nfft = 2048;
            constexpr uint32_t fs_hz = 2400000U;
            constexpr uint64_t fc = 1420500000ULL;
            auto measure_hi_excess_ratio = [&](bool bt) -> double {
                VirtualSdrDevice sdr;
                sdr.open(0);
                sdr.set_sample_rate(fs_hz);
                sdr.set_frequency(fc);
                sdr.set_gain(25.4f, false);
                sdr.set_ppm(0);
                sdr.set_bias_tee(bt);
                auto psd = capture_avg_psd(sdr, nfft, 480);
                sdr.close();

                const double f0 = static_cast<double>(fc) - 0.5 * static_cast<double>(fs_hz);
                const double df = static_cast<double>(fs_hz) / static_cast<double>(nfft);
                const double hi_f = HYDROGEN_REST_FREQ_HZ - 35000.0;

                double hi_sum = 0.0; int hi_cnt = 0;
                double bg_sum = 0.0; int bg_cnt = 0;
                for (int i = nfft / 8; i < nfft - nfft / 8; ++i) {
                    if (std::abs(i - nfft / 2) <= 10) continue;
                    const double f = f0 + i * df;
                    if (std::abs(f - hi_f) <= 28000.0) {
                        hi_sum += psd[i];
                        ++hi_cnt;
                    } else if (f > static_cast<double>(fc) + 150000.0 && f < static_cast<double>(fc) + 650000.0) {
                        bg_sum += psd[i];
                        ++bg_cnt;
                    }
                }
                const double hi_mean = hi_sum / std::max(1, hi_cnt);
                const double bg_mean = bg_sum / std::max(1, bg_cnt);
                return (hi_mean - bg_mean) / std::max(1e-30, bg_mean);
            };

            const double ex_off = measure_hi_excess_ratio(false);
            const double ex_on  = measure_hi_excess_ratio(true);
            const double boost_ratio = ex_on / std::max(1e-6, ex_off);

            std::cout << "    Bias-tee H I excess: OFF=" << ex_off << ", ON=" << ex_on
                      << " (ratio=" << boost_ratio << "x, expected ~1.21x)\n";
            TEST_ASSERT(ex_off > 0.12 && ex_on > ex_off * 1.08 && boost_ratio < 1.50,
                        "3.5c: VirtualSdrDevice bias_tee boosts H I excess PSD / SNR (~1.21x)");
        }
    }
}

// =============================================================================
// SECTION 4: Live DspPipeline Auto-Background Verification
// =============================================================================
static void test_live_dsp_pipeline_auto_background() {
    std::cout << "\n[Section 4] Live DspPipeline Auto-Background Verification...\n";

    constexpr int nfft = 2048;
    constexpr uint64_t fc = 1420500000ULL;
    constexpr uint32_t fs_hz = 2400000U;

    DspPipeline dsp;
    dsp.set_fft_size(nfft);
    dsp.set_averaging(0.94f);
    dsp.set_auto_offband_ref_capture(false);
    dsp.notify_rf_state(fc, fs_hz, 25.4f, false, false, false);

    // Synthesize uint8 IQ with:
    //   1. Strong +25 dB+ DC spike (+22 LSB constant I offset)
    //   2. ~6.5 dB smooth passband dome via 3-tap symmetric FIR [0.15, 0.70, 0.15]
    //   3. Thermal H I peak at 1420.405752 MHz (-94.248 kHz offset), ~12 km/s FWHM, strongly above continuum
    SplitMix64 rng(0x42424242CAFEBABEULL);
    const double dt = 1.0 / static_cast<double>(fs_hz);
    const double hi_offset_hz = HYDROGEN_REST_FREQ_HZ - static_cast<double>(fc);
    const double dphi = kTwoPi * hi_offset_hz * dt;
    double hi_phase = 0.0;
    double lp1_i = 0.0, lp1_q = 0.0, lp2_i = 0.0, lp2_q = 0.0;
    const double lp_alpha = 0.06;
    const double lp_decay = 1.0 - lp_alpha;

    auto gen_chunk = [&](int num_cpx) {
        std::vector<double> wi(static_cast<size_t>(num_cpx + 2)), wq(static_cast<size_t>(num_cpx + 2));
        for (int i = 0; i < num_cpx + 2; ++i) {
            wi[static_cast<size_t>(i)] = 20.0 * rng.normal();
            wq[static_cast<size_t>(i)] = 20.0 * rng.normal();
        }
        std::vector<uint8_t> buf(static_cast<size_t>(num_cpx) * 2);
        for (int i = 0; i < num_cpx; ++i) {
            // 6+ dB passband dome on noise continuum
            const double ni = 0.15 * wi[i] + 0.70 * wi[i + 1] + 0.15 * wi[i + 2];
            const double nq = 0.15 * wq[i] + 0.70 * wq[i + 1] + 0.15 * wq[i + 2];

            // Narrowband thermal H I emission
            const double hi_src_i = 18.0 * rng.normal();
            const double hi_src_q = 18.0 * rng.normal();
            lp1_i = lp_decay * lp1_i + lp_alpha * hi_src_i;
            lp1_q = lp_decay * lp1_q + lp_alpha * hi_src_q;
            lp2_i = lp_decay * lp2_i + lp_alpha * lp1_i;
            lp2_q = lp_decay * lp2_q + lp_alpha * lp1_q;

            hi_phase += dphi;
            const double c = std::cos(hi_phase);
            const double s = std::sin(hi_phase);
            const double hi_i = lp2_i * c - lp2_q * s;
            const double hi_q = lp2_i * s + lp2_q * c;

            // +22 LSB DC spike on I -> > +30 dB spike at bin N/2
            buf[2 * static_cast<size_t>(i)]     = clamp_u8(127.5 + 22.0 + ni + hi_i);
            buf[2 * static_cast<size_t>(i) + 1] = clamp_u8(127.5 + nq + hi_q);
        }
        hi_phase = std::fmod(hi_phase, kTwoPi);
        return buf;
    };

    std::vector<float> power_db;
    double peak_freq = 0.0;
    float peak_db = 0.0f;

    // Feed 120 ticks of 4 frames each to converge EMA smoothing (avg_factor=0.94 -> thermal RMS ~0.38 dB)
    for (int t = 0; t < 120; ++t) {
        auto chunk = gen_chunk(nfft * 4);
        dsp.feed_samples(chunk.data(), chunk.size());
        dsp.get_power_spectrum(power_db, peak_freq, peak_db, fc, fs_hz);
    }
    // Sleep 210 ms x 4 so throttled 5 Hz live background model converges cleanly onto settled smooth spectrum
    for (int r = 0; r < 4; ++r) {
        std::this_thread::sleep_for(std::chrono::milliseconds(210));
        auto chunk = gen_chunk(nfft * 4);
        dsp.feed_samples(chunk.data(), chunk.size());
        dsp.get_power_spectrum(power_db, peak_freq, peak_db, fc, fs_hz);
    }

    // Confirm raw DC spike actually exceeds interior floor by > +25 dB (non-vacuous!)
    const int dc_bin = nfft / 2;
    const double df_hz = static_cast<double>(fs_hz) / static_cast<double>(nfft);
    const double f0_hz = static_cast<double>(fc) - 0.5 * static_cast<double>(fs_hz);
    const float raw_dc_db = power_db[static_cast<size_t>(dc_bin)];

    std::vector<float> flat_db, ta_k, bg_db;
    bool got_bg = dsp.get_live_background_db(bg_db);
    bool got_flat = dsp.get_flattened_spectrum_db(flat_db);
    bool got_k = dsp.get_calibrated_kelvin_spectrum(ta_k, 100.0);

    // Measure raw passband dome drop vs flattened off-line RMS
    const int skirt = static_cast<int>(std::floor(nfft * 0.08));
    double raw_center_sum = 0.0; int raw_center_cnt = 0;
    double raw_edge_sum = 0.0;   int raw_edge_cnt = 0;
    double flat_sq = 0.0;        int flat_cnt = 0;
    double hi_ta_sum = 0.0;      int hi_ta_cnt = 0;
    double off_ta_sum = 0.0;     int off_ta_cnt = 0;

    for (int k = skirt; k < nfft - skirt; ++k) {
        if (std::abs(k - dc_bin) <= 4) continue;
        const double f_hz = f0_hz + static_cast<double>(k) * df_hz;
        const bool in_hi_win = std::abs(f_hz - HYDROGEN_REST_FREQ_HZ) <= 190000.0;
        if (!in_hi_win) {
            if (std::abs(k - dc_bin) < nfft / 8) {
                raw_center_sum += power_db[static_cast<size_t>(k)];
                ++raw_center_cnt;
            } else if (k < skirt + 80 || k > nfft - skirt - 80) {
                raw_edge_sum += power_db[static_cast<size_t>(k)];
                ++raw_edge_cnt;
            }
            if (got_flat) {
                const double fv = static_cast<double>(flat_db[static_cast<size_t>(k)]);
                flat_sq += fv * fv;
                ++flat_cnt;
            }
            if (got_k) {
                off_ta_sum += static_cast<double>(ta_k[static_cast<size_t>(k)]);
                ++off_ta_cnt;
            }
        }
        if (got_k && std::abs(f_hz - HYDROGEN_REST_FREQ_HZ) <= 25000.0) {
            hi_ta_sum += static_cast<double>(ta_k[static_cast<size_t>(k)]);
            ++hi_ta_cnt;
        }
    }

    const double raw_center_db = raw_center_sum / std::max(1, raw_center_cnt);
    const double raw_edge_db = raw_edge_sum / std::max(1, raw_edge_cnt);
    const double dome_drop_db = raw_center_db - raw_edge_db;
    const double dc_excess_db = static_cast<double>(raw_dc_db) - raw_center_db;
    const double flat_rms_db = std::sqrt(flat_sq / std::max(1, flat_cnt));
    const double hi_mean_ta = hi_ta_sum / std::max(1, hi_ta_cnt);
    const double off_mean_ta = off_ta_sum / std::max(1, off_ta_cnt);
    const bool peak_not_on_dc = std::abs(peak_freq - static_cast<double>(fc)) > 4.0 * df_hz;

    std::cout << "    raw DC excess=" << dc_excess_db << " dB, dome_drop=" << dome_drop_db << " dB"
              << ", peak_freq=" << (peak_freq * 1e-6) << " MHz (not_on_DC=" << (peak_not_on_dc ? "YES" : "NO") << ")"
              << ", flat_off_rms=" << flat_rms_db << " dB"
              << ", HI_mean_TA=" << hi_mean_ta << " K (off_mean=" << off_mean_ta << " K)\n";

    TEST_ASSERT(dc_excess_db > 25.0, "4: synthetic DC spike exceeds continuum by > +25 dB (non-vacuous)");
    TEST_ASSERT(dome_drop_db > 5.0, "4: synthetic passband dome drop > 5 dB (non-vacuous)");
    TEST_ASSERT(peak_not_on_dc, "4: get_power_spectrum peak does NOT lock onto +25 dB DC spike");
    TEST_ASSERT(std::abs(peak_freq - HYDROGEN_REST_FREQ_HZ) < 60000.0,
                "4: get_power_spectrum peak locks near H I line instead of DC");
    TEST_ASSERT(got_bg && got_flat && got_k, "4: live background, flattened dB, and Kelvin spectra available");
    TEST_ASSERT(flat_rms_db < 0.50, "4: get_flattened_spectrum_db flattens 6 dB dome to < 0.5 dB RMS off-line");
    TEST_ASSERT(hi_mean_ta > 25.0 && std::abs(off_mean_ta) < 8.0,
                "4: get_calibrated_kelvin_spectrum recovers strong positive H I excess with ~0 K off-line floor");
}

// =============================================================================
// SECTION 5: CLI & Live GPU QA (gpu-info, OpenCL Auto, --ref <off.cs16>)
// =============================================================================
static void test_cli_and_live_gpu_qa() {
    std::cout << "\n[Section 5] CLI & Live GPU Compute QA...\n";

    fs::path tmp_dir = fs::path("tests") / "test_tmp_qa_cli";
    fs::path out_ocl = tmp_dir / "out_opencl";
    fs::path out_ref = tmp_dir / "out_ref";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    // 5.1: hydrogen_cli gpu-info
    std::cout << "  [5.1] hydrogen_cli gpu-info...\n";
    {
        auto res = run_cli("gpu-info");
        TEST_ASSERT(res.exit_code == 0, "5.1: hydrogen_cli gpu-info exits 0");
        TEST_ASSERT(res.output.find("Hydrogen GPU Compute Probe Report") != std::string::npos,
                    "5.1: gpu-info prints probe summary header");
        TEST_ASSERT(res.output.find("CUDA") != std::string::npos &&
                    res.output.find("Direct3D 11") != std::string::npos &&
                    res.output.find("OpenCL") != std::string::npos,
                    "5.1: gpu-info reports CUDA, Direct3D 11, and OpenCL backends");
    }

    // Record short ON and OFF virtual .cs16 files for real CLI end-to-end tests
    const std::string on_cs16  = (tmp_dir / "qa_on.cs16").string();
    const std::string off_cs16 = (tmp_dir / "qa_off.cs16").string();
    {
        auto rec_on = run_cli("record --virtual --fc 1420.5 --fs 2.4 --duration 0.6 -o \"" + on_cs16 + "\" --quiet");
        TEST_ASSERT(rec_on.exit_code == 0 && fs::exists(on_cs16),
                    "5.2: recorded virtual ON .cs16 file cleanly");

        auto rec_off = run_cli("record --virtual --fc 1423.5 --fs 2.4 --duration 0.6 -o \"" + off_cs16 + "\" --quiet");
        TEST_ASSERT(rec_off.exit_code == 0 && fs::exists(off_cs16),
                    "5.3: recorded virtual OFF .cs16 file cleanly");
    }

    // 5.2: hydrogen_cli analyze --gpu opencl_any --baseline auto
    std::cout << "  [5.2] hydrogen_cli analyze --gpu opencl_any --baseline auto (live PoCL OpenCL)...\n";
    {
        auto res = run_cli(
            "analyze \"" + on_cs16 + "\" --gpu opencl_any --baseline auto -n 2048 -o \"" + out_ocl.string() + "\""
        );
        if (res.exit_code != 0) {
            std::cerr << "    [DEBUG] opencl_any CLI output:\n" << res.output << "\n";
        }
        TEST_ASSERT(res.exit_code == 0, "5.2: hydrogen_cli analyze --gpu opencl_any --baseline auto exits 0");
#ifndef _WIN32
        TEST_ASSERT(res.output.find("OpenCL") != std::string::npos,
                    "5.2: CLI actually executed live PoCL OpenCL backend end-to-end");
#endif
        TEST_ASSERT(res.output.find("Baseline Selection:") != std::string::npos,
                    "5.2: CLI emitted Auto Baseline Selection telemetry");
        TEST_ASSERT(fs::exists(out_ocl / "analysis_report.json") &&
                    fs::exists(out_ocl / "calibrated_spectrum.csv"),
                    "5.2: CLI exported analysis_report.json and calibrated_spectrum.csv");
    }

    // 5.3: hydrogen_cli analyze --ref <off.cs16>
    std::cout << "  [5.3] hydrogen_cli analyze --ref <off.cs16>...\n";
    {
        auto res = run_cli(
            "analyze \"" + on_cs16 + "\" --ref \"" + off_cs16 + "\" --baseline auto -n 2048 -o \"" + out_ref.string() + "\""
        );
        if (res.exit_code != 0) {
            std::cerr << "    [DEBUG] --ref CLI output:\n" << res.output << "\n";
        }
        TEST_ASSERT(res.exit_code == 0, "5.3: hydrogen_cli analyze --ref <off.cs16> exits 0");
        TEST_ASSERT(res.output.find("Reference Calibration:") != std::string::npos,
                    "5.3: CLI reported Reference Calibration telemetry");
        TEST_ASSERT(fs::exists(out_ref / "analysis_report.json") &&
                    fs::exists(out_ref / "calibrated_spectrum.csv"),
                    "5.3: CLI --ref run exported analysis_report.json and calibrated_spectrum.csv");
    }

    fs::remove_all(tmp_dir, ec);
}

} // namespace

int main() {
    std::cout << "======================================================================\n";
    std::cout << "  QA TEST SUITE: test_qa_math_autobg (Math, Auto-BG, Live DSP & GPU)\n";
    std::cout << "======================================================================\n";

    test_auto_adversarial_matrix();
    test_hybrid_reference_and_bgcal_roundtrip();
    test_mathematical_integrity();
    test_live_dsp_pipeline_auto_background();
    test_cli_and_live_gpu_qa();

    std::cout << "\n----------------------------------------------------------------------\n";
    std::cout << "QA RESULTS: " << g_tests_passed << " / " << g_tests_run << " assertions PASSED.\n";
    if (g_tests_passed == g_tests_run) {
        std::cout << "[SUCCESS] test_qa_math_autobg PASSED (100%)\n";
        return 0;
    } else {
        std::cerr << "[FAILURE] " << (g_tests_run - g_tests_passed) << " assertions FAILED!\n";
        return 1;
    }
}
