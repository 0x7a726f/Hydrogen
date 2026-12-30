#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace astro {

enum class LiveBgSource {
    None = 0,
    SelfCalibrated,
    AutoOffBandRetune,
    AutoFreqSwitch,
    ManualCapture
};

enum class LiveDisplayMode {
    RawDbfs = 0,
    FlattenedDb,
    CalibratedKelvin
};

// Normalized passband gain template captured off-line (in FFT-shifted IF bin order)
struct HardwarePassbandReference {
    bool valid = false;
    LiveBgSource source = LiveBgSource::None;
    uint64_t ref_center_freq_hz = 0;
    uint32_t sample_rate_hz = 0;
    float gain_db = 0.0f;
    bool auto_gain = false;
    bool bias_tee = false;
    int fft_size = 0;
    double integration_s = 0.0;
    std::string timestamp_iso;
    std::vector<double> norm_gain_linear; // Size fft_size, FFT-shifted, median=1.0 on usable passband
};

inline const char* live_bg_source_to_string(LiveBgSource s) {
    switch (s) {
        case LiveBgSource::SelfCalibrated:    return "self_calibrated";
        case LiveBgSource::AutoOffBandRetune: return "auto_offband_retune";
        case LiveBgSource::AutoFreqSwitch:    return "auto_freq_switch";
        case LiveBgSource::ManualCapture:     return "manual_capture";
        default:                              return "none";
    }
}

inline LiveBgSource parse_live_bg_source(const std::string& s) {
    if (s == "auto_offband_retune") return LiveBgSource::AutoOffBandRetune;
    if (s == "auto_freq_switch")    return LiveBgSource::AutoFreqSwitch;
    if (s == "manual_capture")      return LiveBgSource::ManualCapture;
    if (s == "self_calibrated")     return LiveBgSource::SelfCalibrated;
    return LiveBgSource::None;
}

} // namespace astro
