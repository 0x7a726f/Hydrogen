#pragma once

#include "constants.h"
#include "background_ref.h"
#include "simd_dsp.h"
#include "kiss_fft.h"
#include <vector>
#include <mutex>
#include <atomic>
#include <chrono>
#include <cmath>

class DspPipeline {
public:
    DspPipeline();
    ~DspPipeline();

    void set_fft_size(int size);
    int get_fft_size() const { return fft_size_.load(std::memory_order_acquire); }

    void set_averaging(float factor);
    float get_averaging() const { return avg_factor_.load(std::memory_order_relaxed); }

    // Flush the smoothing & deep integration buffer (called on frequency change to remove ghost peaks)
    void flush();

    // Ingest new raw uint8 I/Q data from SDR thread (accumulates into bounded rolling buffer)
    void feed_samples(const uint8_t* data, size_t length);

    // Compute FFT & smoothing and populate output buffer for GUI
    // Returns true if new spectrum was calculated (peak excludes DC notch & IF skirts)
    bool get_power_spectrum(std::vector<float>& out_power, double& out_peak_freq, float& out_peak_db,
                            uint64_t center_freq_hz, uint32_t sample_rate_hz);
    bool get_power_spectrum(std::vector<float>& out_power, float& out_peak_freq, float& out_peak_db,
                            uint64_t center_freq_hz, uint32_t sample_rate_hz);

    // Instantaneous un-averaged FFT accessors (updated on each FFT pass, GUI thread only)
    const std::vector<float>& get_instant_fft_db() const { return power_raw_; }
    const std::vector<float>& get_instant_fft_mag() const { return fft_mag_linear_; }
    float get_instant_fft_peak_db() const { return fft_peak_db_.load(std::memory_order_relaxed); }
    float get_instant_fft_peak_mag() const { return fft_peak_mag_.load(std::memory_order_relaxed); }
    double get_instant_fft_peak_freq() const { return fft_peak_freq_.load(std::memory_order_relaxed); }
    double get_fft_peak_freq_hz() const { return fft_peak_freq_.load(std::memory_order_relaxed); }

    // Live Telemetry Accessors (DC-notch & skirt immune)
    float get_noise_floor_db() const { return noise_floor_db_.load(std::memory_order_relaxed); }
    float get_snr_db() const { return snr_db_.load(std::memory_order_relaxed); }
    double get_last_latency_us() const { return last_latency_us_.load(std::memory_order_relaxed); }
    double get_dsp_throughput_msps() const { return dsp_throughput_msps_.load(std::memory_order_relaxed); }

    // Automatic Live Background & Hardware Passband Reference API
    bool get_live_background_db(std::vector<float>& out_bg_db) const;
    bool get_flattened_spectrum_db(std::vector<float>& out_delta_db) const;
    bool get_calibrated_kelvin_spectrum(std::vector<float>& out_ta_k, double tsys_k = 100.0) const;
    astro::LiveBgSource get_active_bg_source() const;
    double get_live_integration_s() const;

    void notify_rf_state(uint64_t fc_hz, uint32_t fs_hz, float gain_db, bool auto_gain, bool bias_tee, bool is_recording);
    void set_auto_offband_ref_capture(bool enabled);
    bool capture_current_as_hardware_reference(astro::LiveBgSource source = astro::LiveBgSource::ManualCapture);
    void clear_hardware_reference();
    astro::HardwarePassbandReference get_hardware_reference_snapshot() const;
    bool has_matching_hardware_reference(uint32_t fs_hz, float gain_db, bool auto_gain, bool bias_tee) const;

private:
    void rebuild_plans();
    void update_window();
    void compute_telemetry(const std::vector<float>& power, float& out_peak_db, double& out_peak_freq,
                           uint64_t center_freq_hz, uint32_t sample_rate_hz);
    void update_live_background_locked(uint64_t center_freq_hz, uint32_t sample_rate_hz);
    bool build_hardware_ref_from_integrator_locked(astro::LiveBgSource source, astro::HardwarePassbandReference& out_ref) const;
    bool ref_matches_current_rf_locked(const astro::HardwarePassbandReference& ref) const;

    std::atomic<int> fft_size_{SdrConstants::DEFAULT_FFT_SIZE};
    std::atomic<float> avg_factor_{SdrConstants::DEFAULT_AVG_FACTOR};
    std::atomic<bool> need_flush_{true};
    std::atomic<bool> auto_offband_ref_enabled_{true};

    // Protects FFT plan & DSP working buffers (always acquired before sample_mutex_)
    mutable std::mutex dsp_mutex_;

    // Aligned window coefficients (scaled by 1/128 for direct AVX multiplication)
    std::vector<float> window_scaled_;
    std::vector<kiss_fft_cpx> fft_in_;
    std::vector<kiss_fft_cpx> fft_out_;
    kiss_fft_cfg fft_cfg_ = nullptr;

    std::vector<float> power_raw_;
    std::vector<float> fft_mag_linear_;
    std::vector<float> power_linear_raw_;
    std::vector<float> power_linear_smooth_;
    std::vector<float> power_smooth_;
    std::vector<float> telemetry_scratch_;
    bool has_smooth_ = false;
    double coh_gain_sum_ = 1.0;
    std::atomic<float> fft_peak_db_{-110.0f};
    std::atomic<float> fft_peak_mag_{0.0f};
    std::atomic<double> fft_peak_freq_{0.0};

    // Live Deep Integrator & Background Model state (protected by dsp_mutex_)
    std::vector<double> power_linear_integ_;
    uint64_t integ_frame_count_ = 0;
    double integ_duration_s_ = 0.0;
    std::vector<float> live_bg_db_;
    std::vector<double> live_bg_linear_;
    std::vector<float> flattened_db_;
    bool has_live_bg_ = false;
    astro::LiveBgSource active_bg_source_ = astro::LiveBgSource::None;
    std::chrono::steady_clock::time_point last_bg_update_{};
    std::chrono::steady_clock::time_point rf_settled_since_{};

    // Tracked RF state for automatic off-band passband reference capture & invalidation
    uint64_t rf_fc_hz_ = SdrConstants::DEFAULT_CENTER_FREQ_HZ;
    uint32_t rf_fs_hz_ = SdrConstants::DEFAULT_SAMPLE_RATE_HZ;
    float rf_gain_db_ = SdrConstants::DEFAULT_GAIN_DB;
    bool rf_auto_gain_ = false;
    bool rf_bias_tee_ = false;
    bool rf_is_recording_ = false;
    bool rf_state_initialized_ = false;
    astro::HardwarePassbandReference hw_ref_;

    // Telemetry state
    std::atomic<float> noise_floor_db_{-110.0f};
    std::atomic<float> snr_db_{0.0f};
    std::atomic<double> last_latency_us_{0.0};
    std::atomic<double> dsp_throughput_msps_{0.0};

    // Thread-safe sample ingestion (bounded multi-frame ring)
    std::mutex sample_mutex_;
    std::vector<uint8_t> sample_buffer_;
    std::vector<uint8_t> scratch_u8_;
    bool has_new_samples_ = false;
};
