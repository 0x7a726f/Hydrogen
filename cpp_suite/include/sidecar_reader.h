#pragma once

#include <string>
#include <vector>
#include <filesystem>
#include "config.h"
#include "background_ref.h"

namespace astro {

struct ObservationMetadata {
    bool found_sidecar = false;
    std::string sidecar_source;
    double center_freq_hz = 0.0;
    double sample_rate_hz = 0.0;
    double gain_db = 0.0;
    bool has_gain = false;
    bool bias_tee = false;
    double lo_offset_khz = 0.0;
    double duration_s = 0.0;
    std::string device_name;
    std::string timestamp;

    // Optional background calibration linkage
    bool has_bg_ref = false;
    std::string bg_ref_spectrum_path; // Resolved path to .bgcal.json if present
    std::string bg_ref_cs16_path;     // Resolved path to OFF-source .cs16 if present
    double bg_ref_freq_hz = 0.0;
    std::string bg_ref_mode;
};

class SidecarReader {
public:
    // Read and parse sidecar (.json or .txt) matching cs16_path
    static ObservationMetadata parse(const std::string& cs16_path);

    // Apply discovered metadata into AstroConfig if found
    static bool apply_to_config(const ObservationMetadata& meta, AstroConfig& config);

    // Scan directories for available .cs16 files, sorted by newest first
    static std::vector<std::string> scan_cs16_files(const std::vector<std::string>& search_paths);

    // Load a saved .bgcal.json hardware passband reference spectrum
    static bool load_bgcal_json(const std::string& path, HardwarePassbandReference& out_ref);

    // Automatically discover a matching sibling OFF-source/reference .cs16 file in the same folder
    static std::string find_matching_reference_cs16(const std::string& target_cs16, const ObservationMetadata& meta);

    // Resample a normalized passband gain curve to a target FFT size (smooth Catmull-Rom)
    static std::vector<double> resample_passband_gain(const std::vector<double>& src_gain, int target_nfft);

private:
    static bool parse_json_sidecar(const std::string& json_path, ObservationMetadata& meta);
    static bool parse_txt_sidecar(const std::string& txt_path, ObservationMetadata& meta);
    static bool parse_filename_fallback(const std::string& cs16_path, ObservationMetadata& meta);
};

} // namespace astro
