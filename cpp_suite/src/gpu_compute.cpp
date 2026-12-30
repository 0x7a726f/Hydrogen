#include "gpu_compute.h"
#include "simd_dsp.h"
#include "kiss_fft.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>

namespace astro {

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr size_t kMaxComplexElemsPerSubBatch = 4194304ULL; // 4M complex elems (~32 MB GPU planes)

static std::string read_env_var(const char* name) {
#ifdef _MSC_VER
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) == 0 && buf) {
        std::string val(buf);
        std::free(buf);
        return val;
    }
    return {};
#else
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
#endif
}

static GpuDeviceInfo make_cpu_fallback_info(const std::string& probe_log) {
    GpuDeviceInfo info;
    info.backend = GpuBackendType::None;
    info.backend_name = std::string("CPU ") + SimdDsp::get_simd_level_name();
    info.short_badge = "CPU";
    info.device_name = std::string("CPU (") + SimdDsp::get_simd_level_name() + ")";
    info.driver_info = SimdDsp::get_simd_level_name();
    info.dedicated_vram_bytes = 0;
    info.is_gpu = false;
    info.is_software_emulated = false;
    info.is_verified = false;
    info.self_test_max_rel_err = 0.0;
    info.self_test_ms = 0.0;
    info.probe_log = probe_log;
    return info;
}

static bool check_vector_parity(
    const std::vector<double>& gpu,
    const std::vector<double>& ref,
    size_t offset,
    size_t len,
    double& out_rel_l2,
    double& out_max_rel_peak
) {
    if (gpu.size() < offset + len || ref.size() < offset + len) return false;
    double sum_sq_err = 0.0;
    double sum_sq_ref = 0.0;
    double max_abs_err = 0.0;
    double max_ref = 0.0;

    for (size_t i = 0; i < len; ++i) {
        const double g = gpu[offset + i];
        const double r = ref[offset + i];
        if (!std::isfinite(g) || g < 0.0 || !std::isfinite(r)) {
            return false;
        }
        const double diff = std::abs(g - r);
        sum_sq_err += diff * diff;
        sum_sq_ref += r * r;
        if (diff > max_abs_err) max_abs_err = diff;
        if (r > max_ref) max_ref = r;
    }

    out_rel_l2 = std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-30));
    out_max_rel_peak = max_abs_err / std::max(max_ref, 1e-30);
    return (out_rel_l2 < 1e-4) && (out_max_rel_peak < 1e-4);
}

static void downsample_waterfall_db_cpu_avx2(
    const float* src_power,
    int src_rows,
    int src_cols,
    int out_w,
    int out_h,
    double inv_ref_power,
    std::vector<float>& out_rel_db
) {
    out_rel_db.resize(static_cast<size_t>(out_w) * static_cast<size_t>(out_h));
    std::vector<double> row_scaled(static_cast<size_t>(out_w));
    std::vector<double> row_db(static_cast<size_t>(out_w));

    for (int r = 0; r < out_h; ++r) {
        const int r0 = static_cast<int>((static_cast<uint64_t>(r) * static_cast<uint64_t>(src_rows)) / static_cast<uint64_t>(out_h));
        int r1 = static_cast<int>((static_cast<uint64_t>(r + 1) * static_cast<uint64_t>(src_rows)) / static_cast<uint64_t>(out_h));
        if (r1 <= r0) r1 = r0 + 1;
        if (r1 > src_rows) r1 = src_rows;

        for (int c = 0; c < out_w; ++c) {
            const int c0 = static_cast<int>((static_cast<uint64_t>(c) * static_cast<uint64_t>(src_cols)) / static_cast<uint64_t>(out_w));
            int c1 = static_cast<int>((static_cast<uint64_t>(c + 1) * static_cast<uint64_t>(src_cols)) / static_cast<uint64_t>(out_w));
            if (c1 <= c0) c1 = c0 + 1;
            if (c1 > src_cols) c1 = src_cols;

            float peak = 0.0f;
            for (int sr = r0; sr < r1; ++sr) {
                const float* row_ptr = src_power + static_cast<size_t>(sr) * static_cast<size_t>(src_cols);
                int sc = c0;
#if defined(__AVX2__)
                if (sc + 8 <= c1) {
                    __m256 vmax = _mm256_set1_ps(peak);
                    for (; sc + 8 <= c1; sc += 8) {
                        __m256 v = _mm256_loadu_ps(row_ptr + sc);
                        __m256 gt = _mm256_cmp_ps(v, vmax, _CMP_GT_OQ);
                        vmax = _mm256_blendv_ps(vmax, v, gt);
                    }
                    alignas(32) float lanes[8];
                    _mm256_store_ps(lanes, vmax);
                    for (int k = 0; k < 8; ++k) {
                        if (lanes[k] > peak) peak = lanes[k];
                    }
                }
#endif
                for (; sc < c1; ++sc) {
                    const float v = row_ptr[sc];
                    if (v > peak) peak = v;
                }
            }
            row_scaled[static_cast<size_t>(c)] = static_cast<double>(peak) * inv_ref_power;
        }

        SimdDsp::power_to_db_f64(row_scaled.data(), row_db.data(), static_cast<size_t>(out_w), 1e-12);
        float* dst_row = out_rel_db.data() + static_cast<size_t>(r) * static_cast<size_t>(out_w);
        for (int c = 0; c < out_w; ++c) {
            dst_row[c] = static_cast<float>(row_db[static_cast<size_t>(c)]);
        }
    }
}

} // namespace

GpuComputeEngine::GpuComputeEngine() {
    info_ = make_cpu_fallback_info("");
}

GpuComputeEngine::~GpuComputeEngine() = default;

GpuComputeEngine& GpuComputeEngine::instance() {
    static GpuComputeEngine eng;
    return eng;
}

std::unique_ptr<GpuComputeEngine> GpuComputeEngine::create_for_preference(GpuBackendPreference pref) {
    auto eng = std::make_unique<GpuComputeEngine>();
    eng->ensure_initialized(pref);
    return eng;
}

const GpuDeviceInfo& GpuComputeEngine::ensure_initialized(GpuBackendPreference pref) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!initialized_ || active_pref_ != pref) {
        initialize_locked(pref);
    }
    return info_;
}

GpuDeviceInfo GpuComputeEngine::get_device_info() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return info_;
}

bool GpuComputeEngine::has_verified_gpu() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return backend_ != nullptr && info_.is_verified;
}

bool GpuComputeEngine::supports_fft_size(int nfft) {
    return nfft >= 64 && nfft <= 65536 && (nfft & (nfft - 1)) == 0;
}

void GpuComputeEngine::build_dif_twiddles(int nfft, std::vector<float>& out_tw_re_im_interleaved) {
    out_tw_re_im_interleaved.assign(static_cast<size_t>(std::max(0, nfft)) * 2, 0.0f);
    if (nfft < 2 || (nfft & (nfft - 1)) != 0) return;

    // Heap-indexed DIF twiddle table:
    // tw[0] = (1, 0) unused sentinel; tw[half + j] = (cos(-2*pi*j/(2*half)), sin(-2*pi*j/(2*half)))
    out_tw_re_im_interleaved[0] = 1.0f;
    out_tw_re_im_interleaved[1] = 0.0f;

    for (int half = 1; half < nfft; half <<= 1) {
        const double angle_step = -kTwoPi / static_cast<double>(2 * half);
        for (int j = 0; j < half; ++j) {
            const double ang = angle_step * static_cast<double>(j);
            const size_t idx = static_cast<size_t>(half + j);
            out_tw_re_im_interleaved[2 * idx] = static_cast<float>(std::cos(ang));
            out_tw_re_im_interleaved[2 * idx + 1] = static_cast<float>(std::sin(ang));
        }
    }
}

uint32_t GpuComputeEngine::bit_reverse(uint32_t x, int log2_n) {
    if (log2_n <= 0) return 0u;
    x = ((x & 0x55555555u) << 1) | ((x & 0xAAAAAAAAu) >> 1);
    x = ((x & 0x33333333u) << 2) | ((x & 0xCCCCCCCCu) >> 2);
    x = ((x & 0x0F0F0F0Fu) << 4) | ((x & 0xF0F0F0F0u) >> 4);
    x = ((x & 0x00FF00FFu) << 8) | ((x & 0xFF00FF00u) >> 8);
    x = (x << 16) | (x >> 16);
    return (log2_n >= 32) ? x : (x >> (32 - log2_n));
}

bool GpuComputeEngine::run_self_test(
    IGpuComputeBackend& backend,
    double& out_max_rel_err,
    double& out_ms,
    std::string& out_err
) {
    out_max_rel_err = 0.0;
    out_ms = 0.0;
    out_err.clear();

    const auto t0 = std::chrono::high_resolution_clock::now();

    // Test both N=1024 (R2 + inner512) and N=2048 (R4 + inner512) with 50% Welch overlap and bpr=5 (4 segments)
    const int test_sizes[2] = { 1024, 2048 };
    constexpr int kBlocks = 16;
    constexpr int kBpr = 5;
    constexpr int kExpectedSegs = (0 + kBlocks - 1) / kBpr + 1; // 4

    double worst_err = 0.0;

    for (int nfft : test_sizes) {
        const int hop = nfft / 2;
        const size_t num_samples = static_cast<size_t>(kBlocks - 1) * static_cast<size_t>(hop) + static_cast<size_t>(nfft);

        // DFT-even periodic Blackman window
        std::vector<float> win(static_cast<size_t>(nfft));
        for (int i = 0; i < nfft; ++i) {
            const double x = static_cast<double>(i) / static_cast<double>(nfft);
            win[static_cast<size_t>(i)] = static_cast<float>(
                0.42 - 0.50 * std::cos(kTwoPi * x) + 0.08 * std::cos(2.0 * kTwoPi * x)
            );
        }

        // Deterministic rich CS16 test signal: multi-tone + broadband LCG noise across full dynamic range
        std::vector<int16_t> iq(num_samples * 2);
        uint32_t rng = 0x12345678u ^ static_cast<uint32_t>(nfft * 2654435761u);
        for (size_t s = 0; s < num_samples; ++s) {
            rng = rng * 1664525u + 1013904223u;
            const double n_re = (static_cast<double>(static_cast<int32_t>(rng >> 16) - 32768) / 32768.0) * 6000.0;
            rng = rng * 1664525u + 1013904223u;
            const double n_im = (static_cast<double>(static_cast<int32_t>(rng >> 16) - 32768) / 32768.0) * 6000.0;

            const double t = static_cast<double>(s) / static_cast<double>(nfft);
            // Positive tone, negative tone, and slight DC bias
            const double sig_re = 9000.0 * std::cos(kTwoPi * 37.0 * t)
                                + 6500.0 * std::cos(-kTwoPi * 113.0 * t + 0.7)
                                + 4000.0 * std::cos(kTwoPi * 251.5 * t - 1.1)
                                + 500.0 + n_re;
            const double sig_im = 9000.0 * std::sin(kTwoPi * 37.0 * t)
                                + 6500.0 * std::sin(-kTwoPi * 113.0 * t + 0.7)
                                + 4000.0 * std::sin(kTwoPi * 251.5 * t - 1.1)
                                - 300.0 + n_im;

            iq[2 * s] = static_cast<int16_t>(std::clamp(std::llround(sig_re), -32768LL, 32767LL));
            iq[2 * s + 1] = static_cast<int16_t>(std::clamp(std::llround(sig_im), -32768LL, 32767LL));
        }

        // Reference CPU KissFFT + FP64 accumulation
        kiss_fft_cfg cfg = kiss_fft_alloc(nfft, 0, nullptr, nullptr);
        if (!cfg) {
            out_err = "Failed to allocate KissFFT reference for self-test";
            return false;
        }
        std::vector<kiss_fft_cpx> cx_in(static_cast<size_t>(nfft));
        std::vector<kiss_fft_cpx> cx_out(static_cast<size_t>(nfft));
        std::vector<double> ref_total(static_cast<size_t>(nfft), 0.0);
        std::vector<double> ref_wf(static_cast<size_t>(kExpectedSegs) * static_cast<size_t>(nfft), 0.0);

        for (int b = 0; b < kBlocks; ++b) {
            const size_t base = static_cast<size_t>(b) * static_cast<size_t>(hop);
            for (int n = 0; n < nfft; ++n) {
                const float w = win[static_cast<size_t>(n)];
                cx_in[static_cast<size_t>(n)].r = static_cast<float>(iq[2 * (base + n)]) * w;
                cx_in[static_cast<size_t>(n)].i = static_cast<float>(iq[2 * (base + n) + 1]) * w;
            }
            kiss_fft(cfg, cx_in.data(), cx_out.data());
            const int seg = b / kBpr;
            double* seg_dst = ref_wf.data() + static_cast<size_t>(seg) * static_cast<size_t>(nfft);
            for (int k = 0; k < nfft; ++k) {
                const double p = static_cast<double>(cx_out[static_cast<size_t>(k)].r) *
                                 static_cast<double>(cx_out[static_cast<size_t>(k)].r) +
                                 static_cast<double>(cx_out[static_cast<size_t>(k)].i) *
                                 static_cast<double>(cx_out[static_cast<size_t>(k)].i);
                ref_total[static_cast<size_t>(k)] += p;
                seg_dst[k] += p;
            }
        }
        kiss_fft_free(cfg);

        // Execute on GPU backend
        if (!backend.prepare_fft(nfft, win.data())) {
            out_err = "prepare_fft(" + std::to_string(nfft) + ") failed during self-test";
            return false;
        }

        std::vector<double> gpu_total;
        std::vector<double> gpu_wf;
        if (!backend.process_cs16_batch(
                iq.data(), num_samples, nfft, hop, kBlocks, kBpr, 0, gpu_total, gpu_wf)) {
            out_err = "process_cs16_batch(" + std::to_string(nfft) + ") failed during self-test";
            return false;
        }

        if (gpu_total.size() != static_cast<size_t>(nfft) ||
            gpu_wf.size() != static_cast<size_t>(kExpectedSegs) * static_cast<size_t>(nfft)) {
            out_err = "Unexpected output size in self-test for N=" + std::to_string(nfft);
            return false;
        }

        double rel_l2 = 0.0, max_rel = 0.0;
        if (!check_vector_parity(gpu_total, ref_total, 0, static_cast<size_t>(nfft), rel_l2, max_rel)) {
            std::ostringstream oss;
            oss << "chunk_total parity failure at N=" << nfft
                << " (rel_l2=" << rel_l2 << ", max_rel_peak=" << max_rel << ")";
            out_err = oss.str();
            return false;
        }
        worst_err = std::max(worst_err, std::max(rel_l2, max_rel));

        for (int seg = 0; seg < kExpectedSegs; ++seg) {
            if (!check_vector_parity(
                    gpu_wf, ref_wf,
                    static_cast<size_t>(seg) * static_cast<size_t>(nfft),
                    static_cast<size_t>(nfft),
                    rel_l2, max_rel)) {
                std::ostringstream oss;
                oss << "waterfall segment " << seg << " parity failure at N=" << nfft
                    << " (rel_l2=" << rel_l2 << ", max_rel_peak=" << max_rel << ")";
                out_err = oss.str();
                return false;
            }
            worst_err = std::max(worst_err, std::max(rel_l2, max_rel));
        }
    }

    const auto t1 = std::chrono::high_resolution_clock::now();
    out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out_max_rel_err = worst_err;
    return true;
}

void GpuComputeEngine::initialize_locked(GpuBackendPreference pref) {
    backend_.reset();
    prepared_nfft_ = 0;
    prepared_window_.clear();
    active_pref_ = pref;
    initialized_ = true;

    std::string log;
    GpuBackendPreference effective_pref = pref;

    // Respect HYDROGEN_GPU_BACKEND environment override when preference is Auto
    if (pref == GpuBackendPreference::Auto) {
        const std::string env_val = read_env_var("HYDROGEN_GPU_BACKEND");
        if (!env_val.empty()) {
            GpuBackendPreference parsed = GpuBackendPreference::Auto;
            if (try_parse_gpu_backend(env_val, parsed)) {
                effective_pref = parsed;
                log += "Env HYDROGEN_GPU_BACKEND='" + env_val + "' -> " + gpu_backend_pref_to_string(parsed) + ".\n";
            } else {
                log += "Env HYDROGEN_GPU_BACKEND='" + env_val + "' unrecognized; using Auto.\n";
            }
        }
    }

    if (effective_pref == GpuBackendPreference::Cpu) {
        log += "GPU compute disabled by preference (CPU mode).\n";
        info_ = make_cpu_fallback_info(log);
        return;
    }

    auto try_accept = [&](std::unique_ptr<IGpuComputeBackend> cand) -> bool {
        if (!cand || !cand->is_ready()) return false;
        double max_err = 0.0;
        double test_ms = 0.0;
        std::string err_msg;
        if (!run_self_test(*cand, max_err, test_ms, err_msg)) {
            log += "Self-test FAILED for '" + cand->device_info().device_name + "': " + err_msg + "\n";
            return false;
        }
        info_ = cand->device_info();
        info_.is_verified = true;
        info_.self_test_max_rel_err = max_err;
        info_.self_test_ms = test_ms;
        std::ostringstream oss;
        oss << "Self-test PASSED for '" << info_.device_name << "' (" << info_.backend_name
            << "): max_rel_err=" << std::scientific << std::setprecision(2) << max_err
            << ", time=" << std::fixed << std::setprecision(2) << test_ms << " ms.\n";
        log += oss.str();
        info_.probe_log = log;
        backend_ = std::move(cand);
        return true;
    };

    switch (effective_pref) {
        case GpuBackendPreference::Auto:
            if (try_accept(create_cuda_backend(log))) return;
            if (try_accept(create_d3d11_backend(false, log))) return;
            if (try_accept(create_opencl_backend(false, log))) return;
            break;
        case GpuBackendPreference::Cuda:
            if (try_accept(create_cuda_backend(log))) return;
            break;
        case GpuBackendPreference::D3D11:
            if (try_accept(create_d3d11_backend(false, log))) return;
            break;
        case GpuBackendPreference::D3D11Warp:
            if (try_accept(create_d3d11_backend(true, log))) return;
            break;
        case GpuBackendPreference::OpenCL:
            if (try_accept(create_opencl_backend(false, log))) return;
            break;
        case GpuBackendPreference::OpenCLAny:
            if (try_accept(create_opencl_backend(true, log))) return;
            break;
        case GpuBackendPreference::Cpu:
            break;
    }

    log += "Falling back to CPU (" + std::string(SimdDsp::get_simd_level_name()) + ").\n";
    info_ = make_cpu_fallback_info(log);
}

bool GpuComputeEngine::prepare_fft(int nfft, const float* window_coeffs) {
    if (!window_coeffs || !supports_fft_size(nfft)) return false;

    std::lock_guard<std::mutex> lock(mutex_);
    if (!backend_ || !info_.is_verified) return false;

    const size_t n = static_cast<size_t>(nfft);
    if (prepared_nfft_ == nfft && prepared_window_.size() == n &&
        std::memcmp(prepared_window_.data(), window_coeffs, n * sizeof(float)) == 0) {
        return true;
    }

    if (!backend_->prepare_fft(nfft, window_coeffs)) {
        prepared_nfft_ = 0;
        prepared_window_.clear();
        return false;
    }

    prepared_nfft_ = nfft;
    prepared_window_.assign(window_coeffs, window_coeffs + n);
    return true;
}

bool GpuComputeEngine::process_cs16_batch(
    const int16_t* raw_cs16_iq,
    size_t num_complex_samples,
    int nfft,
    int hop_samples,
    int num_blocks,
    int blocks_per_wf_row,
    int init_wf_row_blocks,
    std::vector<double>& out_chunk_total,
    std::vector<double>& out_wf_segments
) {
    if (!raw_cs16_iq || !supports_fft_size(nfft) || num_blocks <= 0 || hop_samples <= 0 || init_wf_row_blocks < 0) {
        return false;
    }
    const size_t total_needed = static_cast<size_t>(num_blocks - 1) * static_cast<size_t>(hop_samples) + static_cast<size_t>(nfft);
    if (total_needed > num_complex_samples) {
        return false;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (!backend_ || !info_.is_verified || prepared_nfft_ != nfft) {
        return false;
    }

    const int num_wf_segments = (blocks_per_wf_row > 0)
        ? ((init_wf_row_blocks + num_blocks - 1) / blocks_per_wf_row + 1)
        : 0;

    // Sub-batching caps: max_complex_elems = 4,194,304 and B_sub <= 64 * blocks_per_wf_row
    size_t max_b = std::max<size_t>(1, kMaxComplexElemsPerSubBatch / static_cast<size_t>(nfft));
    if (static_cast<size_t>(hop_samples) > static_cast<size_t>(nfft)) {
        const size_t max_b_in = (kMaxComplexElemsPerSubBatch > static_cast<size_t>(nfft))
            ? ((kMaxComplexElemsPerSubBatch - static_cast<size_t>(nfft)) / static_cast<size_t>(hop_samples) + 1)
            : 1;
        max_b = std::min(max_b, std::max<size_t>(1, max_b_in));
    }
    if (blocks_per_wf_row > 0) {
        const uint64_t wf_cap = 64ULL * static_cast<uint64_t>(blocks_per_wf_row);
        max_b = static_cast<size_t>(std::min<uint64_t>(max_b, wf_cap));
    }
    const int max_sub_blocks = static_cast<int>(std::max<size_t>(1, max_b));

    if (num_blocks <= max_sub_blocks) {
        return backend_->process_cs16_batch(
            raw_cs16_iq, num_complex_samples, nfft, hop_samples, num_blocks,
            blocks_per_wf_row, init_wf_row_blocks, out_chunk_total, out_wf_segments);
    }

    out_chunk_total.assign(static_cast<size_t>(nfft), 0.0);
    out_wf_segments.assign(static_cast<size_t>(num_wf_segments) * static_cast<size_t>(nfft), 0.0);

    std::vector<double> sub_tot;
    std::vector<double> sub_wf;

    for (int b_start = 0; b_start < num_blocks; ) {
        const int sub_b = std::min(max_sub_blocks, num_blocks - b_start);
        const size_t sample_offset = static_cast<size_t>(b_start) * static_cast<size_t>(hop_samples);
        const size_t sub_samples = static_cast<size_t>(sub_b - 1) * static_cast<size_t>(hop_samples) + static_cast<size_t>(nfft);

        const int base_gseg = (blocks_per_wf_row > 0)
            ? ((init_wf_row_blocks + b_start) / blocks_per_wf_row)
            : 0;
        const int sub_init = (blocks_per_wf_row > 0)
            ? ((init_wf_row_blocks + b_start) % blocks_per_wf_row)
            : 0;

        if (!backend_->process_cs16_batch(
                raw_cs16_iq + 2 * sample_offset,
                sub_samples,
                nfft,
                hop_samples,
                sub_b,
                blocks_per_wf_row,
                sub_init,
                sub_tot,
                sub_wf)) {
            return false;
        }

        if (sub_tot.size() != static_cast<size_t>(nfft)) return false;
        for (int k = 0; k < nfft; ++k) {
            out_chunk_total[static_cast<size_t>(k)] += sub_tot[static_cast<size_t>(k)];
        }

        if (blocks_per_wf_row > 0) {
            const int sub_segs = (sub_init + sub_b - 1) / blocks_per_wf_row + 1;
            if (sub_wf.size() < static_cast<size_t>(sub_segs) * static_cast<size_t>(nfft)) return false;
            for (int s = 0; s < sub_segs; ++s) {
                const size_t dst_off = static_cast<size_t>(base_gseg + s) * static_cast<size_t>(nfft);
                const size_t src_off = static_cast<size_t>(s) * static_cast<size_t>(nfft);
                for (int k = 0; k < nfft; ++k) {
                    out_wf_segments[dst_off + k] += sub_wf[src_off + k];
                }
            }
        }

        b_start += sub_b;
    }

    return true;
}

bool GpuComputeEngine::compute_waterfall_downsample_db(
    const float* src_power,
    int src_rows,
    int src_cols,
    int out_w,
    int out_h,
    double inv_ref_power,
    std::vector<float>& out_rel_db
) {
    if (!src_power || src_rows <= 0 || src_cols <= 0 || out_w <= 0 || out_h <= 0 ||
        !std::isfinite(inv_ref_power) || inv_ref_power <= 0.0) {
        return false;
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (backend_ && info_.is_verified) {
            if (backend_->compute_waterfall_downsample_db(
                    src_power, src_rows, src_cols, out_w, out_h, inv_ref_power, out_rel_db)) {
                return true;
            }
        }
    }

    downsample_waterfall_db_cpu_avx2(src_power, src_rows, src_cols, out_w, out_h, inv_ref_power, out_rel_db);
    return true;
}

std::string GpuComputeEngine::probe_all_report() {
    std::ostringstream oss;
    oss << "=== Hydrogen GPU Compute Probe Report ===\n";
    oss << "CPU SIMD : " << SimdDsp::get_simd_level_name() << "\n";
    const std::string env_val = read_env_var("HYDROGEN_GPU_BACKEND");
    if (!env_val.empty()) {
        oss << "Env Override (HYDROGEN_GPU_BACKEND) : " << env_val << "\n";
    }

    auto probe_one = [&](const char* label, std::unique_ptr<IGpuComputeBackend> cand, const std::string& plog) {
        oss << "\n[" << label << "]\n";
        if (!plog.empty()) {
            oss << plog;
        }
        if (cand && cand->is_ready()) {
            const GpuDeviceInfo di = cand->device_info();
            oss << "  Status : READY (" << di.backend_name << " / " << di.device_name << ")\n";
            if (!di.driver_info.empty()) {
                oss << "  Driver : " << di.driver_info << "\n";
            }
            if (di.dedicated_vram_bytes > 0) {
                oss << "  Memory : " << (di.dedicated_vram_bytes / (1024ULL * 1024ULL)) << " MB\n";
            }
        } else {
            oss << "  Status : UNAVAILABLE\n";
        }
    };

    {
        std::string plog;
        auto b = create_cuda_backend(plog);
        probe_one("NVIDIA CUDA (Dynamic PTX)", std::move(b), plog);
    }
    {
        std::string plog;
        auto b = create_d3d11_backend(false, plog);
        probe_one("Direct3D 11 Compute (HW)", std::move(b), plog);
    }
#ifdef _WIN32
    {
        std::string plog;
        auto b = create_d3d11_backend(true, plog);
        probe_one("Direct3D 11 Compute (HW/WARP)", std::move(b), plog);
    }
#endif
    {
        std::string plog;
        auto b = create_opencl_backend(false, plog);
        probe_one("OpenCL 1.2 (GPU)", std::move(b), plog);
    }
    {
        std::string plog;
        auto b = create_opencl_backend(true, plog);
        probe_one("OpenCL 1.2 (GPU/CPU Any)", std::move(b), plog);
    }

    return oss.str();
}

} // namespace astro
