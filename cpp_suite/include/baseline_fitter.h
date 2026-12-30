#pragma once

#include <string>
#include <vector>
#include <cstdint>
#include "config.h"

namespace astro {

struct BaselineResults {
    std::vector<double> baseline_power;          // Linear power baseline matching raw input
    std::vector<double> baseline_db;             // In dB scale

    // Effective passband mask after automatic/configured IF skirt trimming
    std::vector<uint8_t> effective_passband_mask;
    int effective_edge_left_bins = 0;
    int effective_edge_right_bins = 0;

    // Data-driven H I emission support mask (populated in Auto; equals hi_window otherwise)
    std::vector<uint8_t> effective_hi_mask;
    bool auto_hi_detected = false;
    double detected_hi_vel_min_kms = 0.0;
    double detected_hi_vel_max_kms = 0.0;

    // Auto model-selection & reference calibration diagnostics
    BaselineMethod resolved_method = BaselineMethod::Auto;
    std::string auto_summary;                    // e.g. "Standing-Wave (0.75 MHz, Q=1.02x)"
    double cv_gap_rmse_db = 0.0;
    double macro_lag1_autocorr = 0.0;
    bool used_reference_cal = false;
    bool reference_rejected = false;
    std::string reference_status;

    // Off-line continuum flatness & quality diagnostics
    double off_line_rms_db = 0.0;
    double thermal_rms_db = 0.0;
    double baseline_quality_ratio = 1.0;         // off_line_rms_db / thermal_rms_db (~1.0 = thermal-limited)
    double residual_lag1_autocorr = 0.0;         // Lag-1 autocorrelation of off-line residuals

    // Standing-wave solver telemetry (populated when StandingWave is used)
    int standing_wave_components_used = 0;
    double standing_wave_period1_mhz = 0.0;
    double standing_wave_period2_mhz = 0.0;
};

class BaselineFitter {
public:
    // Reusable slope-invariant IF skirt detector (callable prior to RFIFilter)
    static void detect_usable_passband(
        const std::vector<double>& power,
        const std::vector<double>& freqs_mhz,
        const AstroConfig& config,
        std::vector<uint8_t>& out_mask,
        int& out_edge_left,
        int& out_edge_right
    );

    // Stage 1: Fit instrumental baseline across the SDR passband
    static BaselineResults fit(
        const std::vector<double>& power,
        const std::vector<double>& freqs_mhz,
        const AstroConfig& config,
        const std::vector<uint8_t>* excluded_mask = nullptr
    );

    // Stage 1 (Hybrid Reference Calibration): Denoises & quality-gates a hardware/off-source
    // reference spectrum, divides out deterministic passband/ripples, and polishes multiplicatively.
    static BaselineResults fit_with_reference(
        const std::vector<double>& power_on,
        const std::vector<double>& ref_power_or_gain,
        bool ref_is_already_normalized_gain,
        const std::vector<double>& freqs_mhz,
        const AstroConfig& config,
        const std::vector<uint8_t>* excluded_mask = nullptr
    );

    // Stage 2: Refine local baseline in line-free velocity space using robust multiplicative IRLS.
    // Optionally updates baseline_power and baseline_db to preserve algebraic consistency.
    static void refine_local(
        const std::vector<double>& vel_kms,
        std::vector<double>& calibrated_k,
        std::vector<double>& calibrated_db,
        const AstroConfig& config,
        double& out_slope,
        double& out_intercept,
        const std::vector<uint8_t>* effective_passband_mask = nullptr,
        const std::vector<uint8_t>* effective_hi_mask = nullptr,
        bool auto_order = false,
        std::vector<double>* baseline_power = nullptr,
        std::vector<double>* baseline_db = nullptr
    );

private:
    static std::vector<double> fit_als(
        const std::vector<double>& p_db,
        const std::vector<double>& freqs_mhz,
        const std::vector<uint8_t>& passband_mask,
        const std::vector<uint8_t>& hi_window,
        const AstroConfig& config
    );

    static std::vector<double> fit_poly(
        const std::vector<double>& p_db,
        const std::vector<double>& freqs_mhz,
        const std::vector<uint8_t>& passband_mask,
        const std::vector<uint8_t>& hi_window,
        const AstroConfig& config
    );

    static std::vector<double> fit_filter(
        const std::vector<double>& p_db,
        const std::vector<double>& freqs_mhz,
        const std::vector<uint8_t>& passband_mask,
        const std::vector<uint8_t>& hi_window,
        const AstroConfig& config
    );

    static std::vector<double> fit_savgol(
        const std::vector<double>& p_db,
        const std::vector<double>& freqs_mhz,
        const std::vector<uint8_t>& passband_mask,
        const std::vector<uint8_t>& hi_window,
        const AstroConfig& config
    );

    static std::vector<double> fit_standing_wave(
        const std::vector<double>& p_db,
        const std::vector<double>& freqs_mhz,
        const std::vector<uint8_t>& passband_mask,
        const std::vector<uint8_t>& hi_window,
        const AstroConfig& config,
        int* out_components_used = nullptr,
        double* out_period1_mhz = nullptr,
        double* out_period2_mhz = nullptr
    );
};

// Fast Pentadiagonal Linear System Solver for 2nd-order Whittaker / ALS (D2^T D2)
void solve_pentadiagonal_symmetric(
    int n,
    const double* d,    // main diagonal [0..n-1]
    const double* e,    // sub/super diagonal 1 [0..n-2]
    const double* f,    // sub/super diagonal 2 [0..n-3]
    const double* rhs,  // right-hand side [0..n-1]
    double* x           // solution output [0..n-1]
);

// Fast Heptadiagonal Linear System Solver for 3rd-order Whittaker (D3^T D3, quintic Hermite bridge)
void solve_heptadiagonal_symmetric(
    int n,
    const double* d,    // main diagonal [0..n-1]
    const double* e1,   // sub/super diagonal 1 [0..n-2]
    const double* e2,   // sub/super diagonal 2 [0..n-3]
    const double* e3,   // sub/super diagonal 3 [0..n-4]
    const double* rhs,  // right-hand side [0..n-1]
    double* x           // solution output [0..n-1]
);

} // namespace astro
