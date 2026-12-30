#pragma once

#include "config.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace astro {

enum class GpuBackendType {
    None = 0,
    Cuda,
    D3D11,
    OpenCL
};

struct GpuDeviceInfo {
    GpuBackendType backend = GpuBackendType::None;
    std::string backend_name = "CPU AVX2";
    std::string short_badge = "CPU";
    std::string device_name = "CPU";
    std::string driver_info;
    uint64_t dedicated_vram_bytes = 0;
    bool is_gpu = false;
    bool is_software_emulated = false;
    bool is_verified = false;
    double self_test_max_rel_err = 0.0;
    double self_test_ms = 0.0;
    std::string probe_log;
};

class IGpuComputeBackend {
public:
    virtual ~IGpuComputeBackend() = default;

    virtual GpuBackendType type() const = 0;
    virtual GpuDeviceInfo device_info() const = 0;
    virtual bool is_ready() const = 0;

    // Upload window and twiddles for a power-of-2 FFT size (64..65536)
    virtual bool prepare_fft(int nfft, const float* window_coeffs) = 0;

    // Execute batched CS16 -> windowed DIF FFT -> |X|^2 -> Neumaier compensated
    // chunk total + segmented waterfall row reduction.
    // Outputs are in natural unshifted FFT bin order (caller applies fftshift).
    // out_chunk_total: size nfft (double, overwritten with sum over num_blocks)
    // out_wf_segments: size num_wf_segments * nfft (double, overwritten with segment sums)
    //   where num_wf_segments = (init_wf_row_blocks + num_blocks - 1) / blocks_per_wf_row + 1
    //   when blocks_per_wf_row > 0, or 0 if blocks_per_wf_row <= 0.
    virtual bool process_cs16_batch(
        const int16_t* raw_cs16_iq,
        size_t num_complex_samples,
        int nfft,
        int hop_samples,
        int num_blocks,
        int blocks_per_wf_row,
        int init_wf_row_blocks,
        std::vector<double>& out_chunk_total,
        std::vector<double>& out_wf_segments
    ) = 0;

    // Optional GPU waterfall max-pool downsample + relative dB (returns false to fall back to CPU/AVX2)
    virtual bool compute_waterfall_downsample_db(
        const float* src_power,
        int src_rows,
        int src_cols,
        int out_w,
        int out_h,
        double inv_ref_power,
        std::vector<float>& out_rel_db
    ) {
        (void)src_power; (void)src_rows; (void)src_cols;
        (void)out_w; (void)out_h; (void)inv_ref_power; (void)out_rel_db;
        return false;
    }
};

// Thread-safe multi-backend GPU compute orchestrator.
// Priority in Auto mode: CUDA (embedded PTX) -> D3D11 Compute (Windows HW) -> OpenCL (HW GPU) -> CPU AVX2.
class GpuComputeEngine {
public:
    static GpuComputeEngine& instance();

    // Initialize or re-probe using the given preference (cached for same preference).
    // Runs a mandatory numerical parity self-test vs CPU KissFFT before enabling any GPU backend.
    const GpuDeviceInfo& ensure_initialized(GpuBackendPreference pref = GpuBackendPreference::Auto);

    // Explicitly create an isolated engine instance (useful for QA testing specific backends)
    static std::unique_ptr<GpuComputeEngine> create_for_preference(GpuBackendPreference pref);

    // Access current verified device info (returns CPU fallback info if not GPU-accelerated)
    GpuDeviceInfo get_device_info() const;
    bool has_verified_gpu() const;

    // Helper: checks if FFT size is GPU-supported (power of 2 in [64, 65536])
    static bool supports_fft_size(int nfft);

    // Prepare FFT window/twiddles on active GPU backend
    bool prepare_fft(int nfft, const float* window_coeffs);

    // Run sub-batched CS16 FFT + compensated power/waterfall reduction.
    // Returns false on any GPU error or unsupported size (caller seamlessly falls back to CPU).
    bool process_cs16_batch(
        const int16_t* raw_cs16_iq,
        size_t num_complex_samples,
        int nfft,
        int hop_samples,
        int num_blocks,
        int blocks_per_wf_row,
        int init_wf_row_blocks,
        std::vector<double>& out_chunk_total,
        std::vector<double>& out_wf_segments
    );

    // Downsample waterfall power matrix to relative dB (GPU if available, fast AVX2 fallback)
    bool compute_waterfall_downsample_db(
        const float* src_power,
        int src_rows,
        int src_cols,
        int out_w,
        int out_h,
        double inv_ref_power,
        std::vector<float>& out_rel_db
    );

    // Shared math helpers for backends (heap-indexed FP64-derived FP32 twiddles & bitrev)
    static void build_dif_twiddles(int nfft, std::vector<float>& out_tw_re_im_interleaved);
    static uint32_t bit_reverse(uint32_t x, int log2_n);

    // Probe all backends and return a human-readable multi-line diagnostic report
    static std::string probe_all_report();

    GpuComputeEngine();
    ~GpuComputeEngine();

private:
    void initialize_locked(GpuBackendPreference pref);
    bool run_self_test(IGpuComputeBackend& backend, double& out_max_rel_err, double& out_ms, std::string& out_err);

    mutable std::mutex mutex_;
    bool initialized_ = false;
    GpuBackendPreference active_pref_ = GpuBackendPreference::Auto;
    GpuDeviceInfo info_;
    std::unique_ptr<IGpuComputeBackend> backend_;
    int prepared_nfft_ = 0;
    std::vector<float> prepared_window_;
};

// Factory hooks implemented in gpu_backend_cuda.cpp, gpu_backend_d3d11.cpp, gpu_backend_opencl.cpp
std::unique_ptr<IGpuComputeBackend> create_cuda_backend(std::string& probe_log);
std::unique_ptr<IGpuComputeBackend> create_d3d11_backend(bool allow_warp_software, std::string& probe_log);
std::unique_ptr<IGpuComputeBackend> create_opencl_backend(bool allow_cpu_fallback, std::string& probe_log);

} // namespace astro
