#include "streaming_processor.h"
#include "gpu_compute.h"
#include "simd_dsp.h"
#include "utf8_path.h"
#include <fstream>
#include <iostream>
#include <cmath>
#include <climits>
#include <chrono>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <immintrin.h>
#include "kiss_fft.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace astro {

constexpr double PI = 3.14159265358979323846;

struct KissFftDeleter {
    void operator()(kiss_fft_cfg cfg) const {
        if (cfg) kiss_fft_free(cfg);
    }
};
using KissFftPtr = std::unique_ptr<kiss_fft_state, KissFftDeleter>;

namespace {

inline bool is_power_of_two(int n) {
    return n > 0 && (n & (n - 1)) == 0;
}

#ifdef __AVX2__
inline void transpose8x8_ps(__m256 r[8]) {
    __m256 t0 = _mm256_unpacklo_ps(r[0], r[1]);
    __m256 t1 = _mm256_unpackhi_ps(r[0], r[1]);
    __m256 t2 = _mm256_unpacklo_ps(r[2], r[3]);
    __m256 t3 = _mm256_unpackhi_ps(r[2], r[3]);
    __m256 t4 = _mm256_unpacklo_ps(r[4], r[5]);
    __m256 t5 = _mm256_unpackhi_ps(r[4], r[5]);
    __m256 t6 = _mm256_unpacklo_ps(r[6], r[7]);
    __m256 t7 = _mm256_unpackhi_ps(r[6], r[7]);

    __m256 u0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 u1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 u2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 u3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 u4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 u5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 u6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 u7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

    r[0] = _mm256_permute2f128_ps(u0, u4, 0x20);
    r[1] = _mm256_permute2f128_ps(u1, u5, 0x20);
    r[2] = _mm256_permute2f128_ps(u2, u6, 0x20);
    r[3] = _mm256_permute2f128_ps(u3, u7, 0x20);
    r[4] = _mm256_permute2f128_ps(u0, u4, 0x31);
    r[5] = _mm256_permute2f128_ps(u1, u5, 0x31);
    r[6] = _mm256_permute2f128_ps(u2, u6, 0x31);
    r[7] = _mm256_permute2f128_ps(u3, u7, 0x31);
}

// Precomputed twiddle tables for radix-2 Stockham forward DFT (stages 0..log2(N)-1)
struct StockhamTwiddles {
    int nfft = 0;
    int stages = 0;
    std::vector<float> wr;
    std::vector<float> wi;
    std::vector<int> stage_offset;

    void init(int n) {
        nfft = n;
        stages = 0;
        for (int s = 1; s < n; s <<= 1) stages++;
        wr.resize(static_cast<size_t>(n));
        wi.resize(static_cast<size_t>(n));
        stage_offset.resize(stages);

        int off = 0;
        for (int st = 0; st < stages; ++st) {
            int half = 1 << st;
            int full = half << 1;
            stage_offset[st] = off;
            const double angle_step = -2.0 * PI / static_cast<double>(full);
            for (int j = 0; j < half; ++j) {
                double ang = angle_step * static_cast<double>(j);
                wr[off + j] = static_cast<float>(std::cos(ang));
                wi[off + j] = static_cast<float>(std::sin(ang));
            }
            off += half;
        }
    }
};

struct AlignedBuffer32 {
    std::vector<uint8_t> raw;
    float* ptr = nullptr;

    AlignedBuffer32() = default;
    AlignedBuffer32(const AlignedBuffer32&) = delete;
    AlignedBuffer32& operator=(const AlignedBuffer32&) = delete;
    AlignedBuffer32(AlignedBuffer32&& other) noexcept
        : raw(std::move(other.raw)), ptr(other.ptr) {
        other.ptr = nullptr;
    }
    AlignedBuffer32& operator=(AlignedBuffer32&& other) noexcept {
        if (this != &other) {
            raw = std::move(other.raw);
            ptr = other.ptr;
            other.ptr = nullptr;
        }
        return *this;
    }

    void resize_floats(size_t count) {
        raw.resize(count * sizeof(float) + 32);
        uintptr_t addr = reinterpret_cast<uintptr_t>(raw.data());
        uintptr_t aligned = (addr + 31u) & ~uintptr_t(31u);
        ptr = reinterpret_cast<float*>(aligned);
    }
};

// Executes 8 forward complex FFTs simultaneously using SoA AVX2 Stockham radix-2,
// writes unshifted linear power to out_blocks[b * nfft + k] (b=0..7) and
// accumulates double-precision bin totals into total_accum[0..nfft-1].
inline void batch8_fft_power_avx2(
    const int16_t* raw_base,
    int nfft,
    int block_stride_i16,
    const float* win,
    const StockhamTwiddles& tw,
    __m256* a_re, __m256* a_im,
    __m256* b_re, __m256* b_im,
    float* out_blocks,
    double* total_accum
) {
    // 1. Load 8 CS16 blocks + multiply by window + transpose into SoA a_re/a_im
    for (int k = 0; k < nfft; k += 4) {
        const __m256 w = _mm256_set_ps(
            win[k + 3], win[k + 3], win[k + 2], win[k + 2],
            win[k + 1], win[k + 1], win[k + 0], win[k + 0]
        );
        __m256 r[8];
        for (int b = 0; b < 8; ++b) {
            const int16_t* src = raw_base + static_cast<size_t>(b) * static_cast<size_t>(block_stride_i16) + 2 * k;
            __m128i u = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
            r[b] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(u)), w);
        }
        transpose8x8_ps(r);
        a_re[k + 0] = r[0]; a_im[k + 0] = r[1];
        a_re[k + 1] = r[2]; a_im[k + 1] = r[3];
        a_re[k + 2] = r[4]; a_im[k + 2] = r[5];
        a_re[k + 3] = r[6]; a_im[k + 3] = r[7];
    }

    // 2. Stockham radix-2 FFT stages across 8 blocks simultaneously (zero cross-lane shuffles)
    __m256* in_re = a_re;
    __m256* in_im = a_im;
    __m256* out_re = b_re;
    __m256* out_im = b_im;

    const int half_n = nfft >> 1;
    for (int st = 0; st < tw.stages; ++st) {
        const int half = 1 << st;
        const int full = half << 1;
        const int blocks = nfft >> (st + 1);
        const float* tw_r = tw.wr.data() + tw.stage_offset[st];
        const float* tw_i = tw.wi.data() + tw.stage_offset[st];

        for (int bk = 0; bk < blocks; ++bk) {
            const int in_off = bk * half;
            const int out_off = bk * full;
            const __m256* src_r0 = in_re + in_off;
            const __m256* src_i0 = in_im + in_off;
            const __m256* src_r1 = src_r0 + half_n;
            const __m256* src_i1 = src_i0 + half_n;
            __m256* dst_r0 = out_re + out_off;
            __m256* dst_i0 = out_im + out_off;
            __m256* dst_r1 = dst_r0 + half;
            __m256* dst_i1 = dst_i0 + half;

            for (int j = 0; j < half; ++j) {
                const __m256 wr = _mm256_set1_ps(tw_r[j]);
                const __m256 wi = _mm256_set1_ps(tw_i[j]);
                const __m256 ar = src_r0[j];
                const __m256 ai = src_i0[j];
                const __m256 br = src_r1[j];
                const __m256 bi = src_i1[j];

#if SIMD_HAS_FMA
                const __m256 tr = _mm256_fmsub_ps(wr, br, _mm256_mul_ps(wi, bi));
                const __m256 ti = _mm256_fmadd_ps(wr, bi, _mm256_mul_ps(wi, br));
#else
                const __m256 tr = _mm256_sub_ps(_mm256_mul_ps(wr, br), _mm256_mul_ps(wi, bi));
                const __m256 ti = _mm256_add_ps(_mm256_mul_ps(wr, bi), _mm256_mul_ps(wi, br));
#endif
                dst_r0[j] = _mm256_add_ps(ar, tr);
                dst_i0[j] = _mm256_add_ps(ai, ti);
                dst_r1[j] = _mm256_sub_ps(ar, tr);
                dst_i1[j] = _mm256_sub_ps(ai, ti);
            }
        }
        std::swap(in_re, out_re);
        std::swap(in_im, out_im);
    }

    // 3. Magnitude squared + 8x8 transpose to AoS power + vector total accumulation
    for (int k = 0; k < nfft; k += 8) {
        __m256 p[8];
        for (int sub = 0; sub < 8; ++sub) {
            __m256 re = in_re[k + sub];
            __m256 im = in_im[k + sub];
#if SIMD_HAS_FMA
            p[sub] = _mm256_fmadd_ps(re, re, _mm256_mul_ps(im, im));
#else
            p[sub] = _mm256_add_ps(_mm256_mul_ps(re, re), _mm256_mul_ps(im, im));
#endif
        }
        transpose8x8_ps(p);

        __m256 s01 = _mm256_add_ps(p[0], p[1]);
        __m256 s23 = _mm256_add_ps(p[2], p[3]);
        __m256 s45 = _mm256_add_ps(p[4], p[5]);
        __m256 s67 = _mm256_add_ps(p[6], p[7]);
        __m256 s8 = _mm256_add_ps(_mm256_add_ps(s01, s23), _mm256_add_ps(s45, s67));

        __m256d lo_d = _mm256_cvtps_pd(_mm256_castps256_ps128(s8));
        __m256d hi_d = _mm256_cvtps_pd(_mm256_extractf128_ps(s8, 1));
        _mm256_storeu_pd(total_accum + k + 0, _mm256_add_pd(_mm256_loadu_pd(total_accum + k + 0), lo_d));
        _mm256_storeu_pd(total_accum + k + 4, _mm256_add_pd(_mm256_loadu_pd(total_accum + k + 4), hi_d));

        for (int b = 0; b < 8; ++b) {
            _mm256_storeu_ps(out_blocks + static_cast<size_t>(b) * nfft + k, p[b]);
        }
    }
}
#endif

inline void accumulate_double_from_float(double* __restrict dst, const float* __restrict src, int n) {
    int k = 0;
#ifdef __AVX2__
    for (; k + 8 <= n; k += 8) {
        __m256 s = _mm256_loadu_ps(src + k);
        __m256d lo = _mm256_cvtps_pd(_mm256_castps256_ps128(s));
        __m256d hi = _mm256_cvtps_pd(_mm256_extractf128_ps(s, 1));
        _mm256_storeu_pd(dst + k + 0, _mm256_add_pd(_mm256_loadu_pd(dst + k + 0), lo));
        _mm256_storeu_pd(dst + k + 4, _mm256_add_pd(_mm256_loadu_pd(dst + k + 4), hi));
    }
#endif
    for (; k < n; ++k) {
        dst[k] += static_cast<double>(src[k]);
    }
}

inline void subtract_chunk_dc_cs16(int16_t* buf, size_t bytes_valid) {
    if (!buf || bytes_valid < 16384) return;
    const size_t num_cplx = bytes_valid / 4;
    if (num_cplx == 0) return;

    int64_t sum_i = 0;
    int64_t sum_q = 0;
    for (size_t s = 0; s < num_cplx; ++s) {
        sum_i += static_cast<int64_t>(buf[2 * s]);
        sum_q += static_cast<int64_t>(buf[2 * s + 1]);
    }

    const double mean_i = static_cast<double>(sum_i) / static_cast<double>(num_cplx);
    const double mean_q = static_cast<double>(sum_q) / static_cast<double>(num_cplx);
    if (std::abs(mean_i) < 1.0 && std::abs(mean_q) < 1.0) {
        return;
    }

    const int32_t dc_i = static_cast<int32_t>(std::clamp(std::llround(mean_i), -32768LL, 32767LL));
    const int32_t dc_q = static_cast<int32_t>(std::clamp(std::llround(mean_q), -32768LL, 32767LL));
    if (dc_i == 0 && dc_q == 0) return;

    // Do not erase a pure-DC diagnostic signal with zero AC variation
    bool has_ac = false;
    const size_t probe_step = std::max<size_t>(1, num_cplx / 64);
    for (size_t s = 0; s < num_cplx; s += probe_step) {
        if (std::abs(static_cast<int32_t>(buf[2 * s]) - dc_i) > 1 ||
            std::abs(static_cast<int32_t>(buf[2 * s + 1]) - dc_q) > 1) {
            has_ac = true;
            break;
        }
    }
    if (!has_ac) return;

    size_t s = 0;
#ifdef __AVX2__
    const int16_t dc_i16 = static_cast<int16_t>(dc_i);
    const int16_t dc_q16 = static_cast<int16_t>(dc_q);
    const __m256i v_dc = _mm256_setr_epi16(
        dc_i16, dc_q16, dc_i16, dc_q16, dc_i16, dc_q16, dc_i16, dc_q16,
        dc_i16, dc_q16, dc_i16, dc_q16, dc_i16, dc_q16, dc_i16, dc_q16
    );
    for (; s + 8 <= num_cplx; s += 8) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf + 2 * s));
        v = _mm256_subs_epi16(v, v_dc);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(buf + 2 * s), v);
    }
#endif
    for (; s < num_cplx; ++s) {
        const int32_t vi = std::clamp(static_cast<int32_t>(buf[2 * s]) - dc_i, -32768, 32767);
        const int32_t vq = std::clamp(static_cast<int32_t>(buf[2 * s + 1]) - dc_q, -32768, 32767);
        buf[2 * s] = static_cast<int16_t>(vi);
        buf[2 * s + 1] = static_cast<int16_t>(vq);
    }
}

} // namespace

std::vector<float> StreamingProcessor::generate_window(WindowType type, int size) {
    if (size <= 0) return {};
    if (size == 1) return {1.0f};
    std::vector<float> win(static_cast<size_t>(size));
    const double inv_n = 1.0 / static_cast<double>(size);

    for (int i = 0; i < size; ++i) {
        const double x = static_cast<double>(i) * inv_n;
        switch (type) {
            case WindowType::Hann:
                win[i] = static_cast<float>(0.5 * (1.0 - std::cos(2.0 * PI * x)));
                break;
            case WindowType::BlackmanHarris:
                win[i] = static_cast<float>(
                    0.35875 
                    - 0.48829 * std::cos(2.0 * PI * x)
                    + 0.14128 * std::cos(4.0 * PI * x)
                    - 0.01168 * std::cos(6.0 * PI * x)
                );
                break;
            case WindowType::Blackman:
            default:
                win[i] = static_cast<float>(
                    0.42 
                    - 0.50 * std::cos(2.0 * PI * x)
                    + 0.08 * std::cos(4.0 * PI * x)
                );
                break;
        }
    }
    return win;
}

StreamingProcessor::StreamingProcessor(const std::string& filepath, const AstroConfig& config)
    : filepath_(filepath), config_(config) {
    if (config_.fft_size <= 0) {
        throw std::invalid_argument("Invalid FFT size (must be > 0): " + std::to_string(config_.fft_size));
    }
    if (!std::isfinite(config_.sample_rate_hz) || config_.sample_rate_hz <= 0.0) {
        throw std::invalid_argument("Invalid sample rate (must be > 0 Hz)");
    }
    const std::filesystem::path fs_path = astro_fs::utf8_path(filepath);
    if (!std::filesystem::exists(fs_path)) {
        throw std::runtime_error("IQ file does not exist: " + filepath);
    }
    if (!std::filesystem::is_regular_file(fs_path)) {
        throw std::runtime_error("IQ path is not a regular file: " + filepath);
    }

    uintmax_t raw_sz = std::filesystem::file_size(fs_path);
    if (raw_sz == 0) {
        throw std::runtime_error("IQ file is empty (0 bytes): " + filepath);
    }
    if (raw_sz < 4) {
        throw std::runtime_error("IQ file is too small to contain a single CS16 sample (" +
                                 std::to_string(raw_sz) + " bytes): " + filepath);
    }

    // CS16: 4 bytes per complex sample (int16_t I + int16_t Q)
    uint64_t remainder = raw_sz % 4;
    if (remainder != 0) {
        std::cerr << "Warning: IQ file size (" << raw_sz << " bytes) is not a multiple of 4 (CS16 sample size). Ignoring "
                  << remainder << " trailing incomplete byte" << (remainder > 1 ? "s" : "") << ".\n";
        file_size_ = raw_sz - remainder;
    } else {
        file_size_ = raw_sz;
    }

    total_samples_ = file_size_ / 4;
    if (total_samples_ < static_cast<uint64_t>(config_.fft_size)) {
        throw std::runtime_error("IQ file contains " + std::to_string(total_samples_) +
                                 " samples, which is fewer than requested FFT size (" +
                                 std::to_string(config_.fft_size) + ") in " + filepath);
    }

    total_duration_s_ = static_cast<double>(total_samples_) / config_.sample_rate_hz;

    if (std::isfinite(config_.max_duration_s) && config_.max_duration_s > 0.0) {
        const double target_d = config_.max_duration_s * config_.sample_rate_hz;
        if (std::isfinite(target_d) && target_d < static_cast<double>(total_samples_)) {
            samples_to_process_ = static_cast<uint64_t>(std::max(0.0, target_d));
        } else {
            samples_to_process_ = total_samples_;
        }
    } else {
        samples_to_process_ = total_samples_;
    }

    // Align samples to complete FFT blocks to discard trailing incomplete block cleanly
    samples_to_process_ = (samples_to_process_ / static_cast<uint64_t>(config_.fft_size)) * static_cast<uint64_t>(config_.fft_size);
    if (samples_to_process_ < static_cast<uint64_t>(config_.fft_size)) {
        throw std::runtime_error("Requested max_duration_s yields fewer than 1 complete FFT block (" +
                                 std::to_string(config_.fft_size) + " samples) in " + filepath);
    }

    bytes_to_process_ = samples_to_process_ * 4;
    duration_to_process_s_ = static_cast<double>(samples_to_process_) / config_.sample_rate_hz;
}

StreamingProcessor::~StreamingProcessor() = default;

StreamingResults StreamingProcessor::process(ProgressCallback progress_cb) {
    StreamingResults res;
    res.file_size_bytes = file_size_;
    res.total_samples = samples_to_process_;
    res.total_duration_s = duration_to_process_s_;

    const int nfft = config_.fft_size;
    const int half_nfft = nfft / 2;
    const int shift_first = nfft - half_nfft;
    std::vector<float> window = generate_window(config_.window, nfft);

    // Prepare frequency axes
    res.freq_hz.resize(nfft);
    res.freq_mhz.resize(nfft);
    const double bin_res = config_.sample_rate_hz / static_cast<double>(nfft);
    for (int i = 0; i < nfft; ++i) {
        double freq_rel = (i - half_nfft) * bin_res;
        double f_abs = freq_rel + config_.center_freq_hz;
        res.freq_hz[i] = f_abs;
        res.freq_mhz[i] = f_abs / 1e6;
    }

    if (bytes_to_process_ == 0) {
        res.averaged_power.assign(nfft, 0.0);
        res.waterfall_rows = 0;
        res.waterfall_cols = nfft;
        res.compute_backend = std::string("CPU ") + SimdDsp::get_simd_level_name();
        res.compute_device = "CPU";
        res.used_gpu = false;
        return res;
    }

    // Resolve GPU compute backend: singleton for Auto, isolated instance for explicit preference
    std::unique_ptr<GpuComputeEngine> owned_gpu_engine;
    GpuComputeEngine* gpu_engine = nullptr;
    if (config_.gpu_backend == GpuBackendPreference::Auto) {
        gpu_engine = &GpuComputeEngine::instance();
        gpu_engine->ensure_initialized(GpuBackendPreference::Auto);
    } else {
        owned_gpu_engine = GpuComputeEngine::create_for_preference(config_.gpu_backend);
        gpu_engine = owned_gpu_engine.get();
    }

    bool use_gpu = false;
    if (gpu_engine && gpu_engine->has_verified_gpu() && GpuComputeEngine::supports_fft_size(nfft)) {
        if (gpu_engine->prepare_fft(nfft, window.data())) {
            use_gpu = true;
        }
    }

    if (use_gpu) {
        const GpuDeviceInfo ginfo = gpu_engine->get_device_info();
        res.compute_backend = ginfo.backend_name;
        res.compute_device = ginfo.device_name;
        res.used_gpu = true;
    } else {
        res.compute_backend = std::string("CPU ") + SimdDsp::get_simd_level_name();
        res.compute_device = "CPU";
        res.used_gpu = false;
    }

    // 50% Welch overlap recovers ~2x effective integration time for Hann/Blackman/BH windows
    const bool use_welch = config_.enable_welch_overlap && (nfft >= 2);
    const int hop_samples = use_welch ? (nfft / 2) : nfft;
    const int hop_stride_i16 = hop_samples * 2;

    // Number of FFT blocks per streaming batch (sized with size_t to prevent 32-bit overflow
    // and bounded so double-buffered slots + power buffer stay well under 50 MB RSS)
    const size_t chunk_blocks = static_cast<size_t>(std::max(64, config_.chunk_blocks));
    const size_t chunk_samples = (chunk_blocks - 1) * static_cast<size_t>(hop_samples) + static_cast<size_t>(nfft);
    const size_t block_bytes = static_cast<size_t>(nfft) * 4;
    const size_t hop_bytes = static_cast<size_t>(hop_samples) * 4;
    const size_t raw_buffer_bytes = chunk_samples * 4;

    // Waterfall decimation parameters (each block advances by hop_samples / sample_rate_hz)
    const double safe_wf_dt = (std::isfinite(config_.waterfall_dt_s) && config_.waterfall_dt_s > 0.0)
        ? config_.waterfall_dt_s : 1.0;
    const double waterfall_dt = std::max(0.05, safe_wf_dt);
    const double raw_bpr = waterfall_dt * config_.sample_rate_hz / static_cast<double>(hop_samples);
    const double clamped_bpr = std::isfinite(raw_bpr)
        ? std::clamp(raw_bpr, 1.0, static_cast<double>(INT_MAX))
        : static_cast<double>(INT_MAX);
    const int blocks_per_waterfall_row = static_cast<int>(clamped_bpr);

    std::vector<double> current_row_accum(nfft, 0.0);
    int current_row_blocks = 0;

    const uint64_t est_total_blocks = (samples_to_process_ >= static_cast<uint64_t>(nfft))
        ? ((samples_to_process_ - static_cast<uint64_t>(nfft)) / static_cast<uint64_t>(hop_samples) + 1)
        : 0;
    size_t est_wf_rows = static_cast<size_t>(est_total_blocks / static_cast<uint64_t>(blocks_per_waterfall_row)) + 16;
    std::vector<float> flat_waterfall;
    flat_waterfall.reserve(est_wf_rows * static_cast<size_t>(nfft));
    std::vector<double> waterfall_timestamps;
    waterfall_timestamps.reserve(est_wf_rows);

    // Worker pool configuration (lazily allocated/spawned ONLY when GPU is unavailable or falls back)
    unsigned int num_threads = std::thread::hardware_concurrency();
    if (num_threads == 0) num_threads = 4;
    num_threads = std::min(num_threads, 8u);

    const bool can_use_avx2_fft =
#ifdef __AVX2__
        (SimdDsp::detect_cpu_simd() == SimdDsp::CpuSimdLevel::AVX2) && is_power_of_two(nfft) && nfft >= 16;
    StockhamTwiddles twiddles;
    std::vector<AlignedBuffer32> worker_soa;
#else
        false;
    (void)can_use_avx2_fft;
#endif

    std::vector<float> window_interleaved;
    std::vector<KissFftPtr> fft_configs;
    std::vector<std::vector<kiss_fft_cpx>> thread_cx_in;
    std::vector<std::vector<kiss_fft_cpx>> thread_cx_out;
    std::vector<std::vector<double>> worker_power_sum;
    std::vector<float> thread_power_blocks;
    bool cpu_workers_ready = false;

    // GPU accumulators (lightweight)
    std::vector<double> gpu_total_accum(static_cast<size_t>(nfft), 0.0);
    std::vector<double> gpu_chunk_total;
    std::vector<double> gpu_wf_segments;

    // Pre-allocate double-buffered I/O slots before opening OS file handles or spawning reader thread
    struct ReadSlot {
        std::vector<int16_t> buf;
        int blocks = 0;
        uint64_t bytes_consumed = 0;
        size_t bytes_valid = 0;
        bool ready = false;
        bool eof = false;
    };
    ReadSlot slots[2];
    slots[0].buf.resize(chunk_samples * 2);
    slots[1].buf.resize(chunk_samples * 2);

    const int16_t* active_raw_buf = nullptr;
    int active_blocks = 0;

    std::atomic<bool> io_stop{false};
    std::atomic<bool> io_read_error{false};
    std::thread reader_thread;

    std::mutex pool_mutex;
    std::condition_variable pool_cv_work;
    std::condition_variable pool_cv_done;
    uint64_t job_gen = 0;
    unsigned int workers_active = 0;
    bool pool_stop = false;
    std::vector<std::thread> workers;

    // Validate file opens before spawning background reader
#ifdef _WIN32
    HANDLE h_file = CreateFileW(
        astro_fs::utf8_to_wide(filepath_).c_str(),
        GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN,
        nullptr
    );
    if (h_file == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("Failed to open IQ file for reading: " + filepath_);
    }
#else
    std::ifstream file(astro_fs::utf8_path(filepath_), std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open IQ file for reading: " + filepath_);
    }
#endif

    // Construct RAII CleanupGuard immediately after opening file and BEFORE spawning any threads
    struct CleanupGuard {
#ifdef _WIN32
        HANDLE* win_file;
#else
        std::ifstream* cpp_file;
#endif
        std::mutex& io_m;
        std::condition_variable& io_cv;
        std::atomic<bool>& io_stop;
        std::thread& reader;
        std::mutex& p_m;
        std::condition_variable& p_cv;
        bool& p_stop;
        std::vector<std::thread>& workers;

        ~CleanupGuard() {
            {
                std::lock_guard<std::mutex> lock(io_m);
                io_stop.store(true, std::memory_order_release);
            }
            io_cv.notify_all();
            if (reader.joinable()) reader.join();

            {
                std::lock_guard<std::mutex> lock(p_m);
                p_stop = true;
            }
            p_cv.notify_all();
            for (auto& w : workers) {
                if (w.joinable()) w.join();
            }
#ifdef _WIN32
            if (win_file && *win_file != INVALID_HANDLE_VALUE) {
                CloseHandle(*win_file);
                *win_file = INVALID_HANDLE_VALUE;
            }
#else
            if (cpp_file && cpp_file->is_open()) cpp_file->close();
#endif
        }
    } cleanup{
#ifdef _WIN32
        &h_file,
#else
        &file,
#endif
        io_mutex_, io_cv_, io_stop, reader_thread,
        pool_mutex, pool_cv_work, pool_stop, workers
    };

    // Lazy initializer for CPU FFT workspaces and worker thread pool
    auto ensure_cpu_workers_ready = [&]() {
        if (cpu_workers_ready) return;

        window_interleaved.resize(static_cast<size_t>(nfft) * 2);
        for (int i = 0; i < nfft; ++i) {
            window_interleaved[2 * i] = window[i];
            window_interleaved[2 * i + 1] = window[i];
        }

#ifdef __AVX2__
        if (can_use_avx2_fft) {
            twiddles.init(nfft);
            worker_soa.resize(num_threads);
            for (unsigned int t = 0; t < num_threads; ++t) {
                worker_soa[t].resize_floats(static_cast<size_t>(nfft) * 8 * 4);
            }
        }
#endif

        fft_configs.resize(num_threads);
        for (unsigned int t = 0; t < num_threads; ++t) {
            fft_configs[t].reset(kiss_fft_alloc(nfft, 0, nullptr, nullptr));
            if (!fft_configs[t]) {
                throw std::runtime_error("Failed to allocate KissFFT configuration for thread " + std::to_string(t));
            }
        }

        thread_cx_in.assign(num_threads, std::vector<kiss_fft_cpx>(nfft));
        thread_cx_out.assign(num_threads, std::vector<kiss_fft_cpx>(nfft));
        worker_power_sum.assign(num_threads, std::vector<double>(nfft, 0.0));
        thread_power_blocks.resize(chunk_blocks * static_cast<size_t>(nfft));

        workers.reserve(num_threads);
        for (unsigned int t = 0; t < num_threads; ++t) {
            workers.emplace_back([&, t]() {
                uint64_t seen_gen = 0;
                while (true) {
                    int start_b = 0;
                    int end_b = 0;
                    {
                        std::unique_lock<std::mutex> lock(pool_mutex);
                        pool_cv_work.wait(lock, [&]() { return job_gen != seen_gen || pool_stop; });
                        if (pool_stop) break;
                        seen_gen = job_gen;
                        int blocks_per_thread = (active_blocks + static_cast<int>(num_threads) - 1) / static_cast<int>(num_threads);
                        start_b = static_cast<int>(t) * blocks_per_thread;
                        end_b = std::min(active_blocks, start_b + blocks_per_thread);
                    }

                    if (start_b < end_b) {
                        int b = start_b;
                        double* p_sum = worker_power_sum[t].data();

#ifdef __AVX2__
                        if (can_use_avx2_fft) {
                            __m256* a_re = reinterpret_cast<__m256*>(worker_soa[t].ptr);
                            __m256* a_im = a_re + nfft;
                            __m256* b_re = a_im + nfft;
                            __m256* b_im = b_re + nfft;
                            for (; b + 8 <= end_b; b += 8) {
                                batch8_fft_power_avx2(
                                    &active_raw_buf[static_cast<size_t>(b) * static_cast<size_t>(hop_stride_i16)],
                                    nfft,
                                    hop_stride_i16,
                                    window.data(),
                                    twiddles,
                                    a_re, a_im, b_re, b_im,
                                    &thread_power_blocks[static_cast<size_t>(b) * nfft],
                                    p_sum
                                );
                            }
                        }
#endif

                        kiss_fft_cfg cfg = fft_configs[t].get();
                        kiss_fft_cpx* p_cx_in = thread_cx_in[t].data();
                        kiss_fft_cpx* p_cx_out = thread_cx_out[t].data();
                        float* p_cx_in_f = reinterpret_cast<float*>(p_cx_in);

                        for (; b < end_b; ++b) {
                            const int16_t* p_raw = &active_raw_buf[static_cast<size_t>(b) * static_cast<size_t>(hop_stride_i16)];
                            SimdDsp::convert_cs16_window_float_fast(p_raw, window_interleaved.data(), p_cx_in_f, nfft);
                            kiss_fft(cfg, p_cx_in, p_cx_out);

                            float* p_out = &thread_power_blocks[static_cast<size_t>(b) * nfft];
                            for (int k = 0; k < nfft; ++k) {
                                float p = p_cx_out[k].r * p_cx_out[k].r + p_cx_out[k].i * p_cx_out[k].i;
                                p_out[k] = p;
                            }
                            accumulate_double_from_float(p_sum, p_out, nfft);
                        }
                    }

                    {
                        std::lock_guard<std::mutex> lock(pool_mutex);
                        if (--workers_active == 0) {
                            pool_cv_done.notify_one();
                        }
                    }
                }
            });
        }

        cpu_workers_ready = true;
    };

    if (!use_gpu) {
        ensure_cpu_workers_ready();
    }

    reader_thread = std::thread([&]() {
        int w_idx = 0;
        uint64_t bytes_fed = 0;
        uint64_t carried_new_bytes = 0;
        std::vector<uint8_t> carryover;
        carryover.reserve(block_bytes);

        while (!io_stop.load(std::memory_order_acquire) && !is_cancelled()) {
            {
                std::unique_lock<std::mutex> lock(io_mutex_);
                io_cv_.wait_for(lock, std::chrono::milliseconds(10), [&]() {
                    return !slots[w_idx].ready || io_stop.load(std::memory_order_acquire) || is_cancelled();
                });
                if (io_stop.load(std::memory_order_acquire) || is_cancelled()) break;
                if (slots[w_idx].ready) continue;
            }

            ReadSlot& s = slots[w_idx];
            if (bytes_fed >= bytes_to_process_) {
                {
                    std::lock_guard<std::mutex> lock(io_mutex_);
                    s.blocks = 0;
                    s.bytes_consumed = 0;
                    s.bytes_valid = 0;
                    s.eof = true;
                    s.ready = true;
                }
                io_cv_.notify_all();
                break;
            }

            uint8_t* dst = reinterpret_cast<uint8_t*>(s.buf.data());
            size_t carry_sz = carryover.size();
            if (carry_sz > 0) {
                std::memcpy(dst, carryover.data(), carry_sz);
                carryover.clear();
            }

            uint64_t rem_target = bytes_to_process_ - bytes_fed;
            size_t space = raw_buffer_bytes - carry_sz;
            size_t to_read = static_cast<size_t>(std::min<uint64_t>(space, rem_target));
            size_t got = 0;
            bool read_failed = false;

#ifdef _WIN32
            while (got < to_read && !io_stop.load(std::memory_order_acquire) && !is_cancelled()) {
                DWORD chunk = static_cast<DWORD>(std::min<size_t>(to_read - got, 64ULL * 1024ULL * 1024ULL));
                DWORD br = 0;
                if (!ReadFile(h_file, dst + carry_sz + got, chunk, &br, nullptr)) {
                    read_failed = true;
                    break;
                }
                if (br == 0) {
                    break;
                }
                got += br;
            }
#else
            file.read(reinterpret_cast<char*>(dst + carry_sz), static_cast<std::streamsize>(to_read));
            std::streamsize gr = file.gcount();
            if (gr > 0) got = static_cast<size_t>(gr);
            if (file.bad()) {
                read_failed = true;
            }
#endif
            if (read_failed) {
                io_read_error.store(true, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> lock(io_mutex_);
                    s.blocks = 0;
                    s.bytes_consumed = 0;
                    s.bytes_valid = 0;
                    s.eof = true;
                    s.ready = true;
                }
                io_cv_.notify_all();
                break;
            }

            bytes_fed += got;
            carried_new_bytes += got;
            size_t total_avail = carry_sz + got;

            int blocks = 0;
            size_t valid_bytes = 0;
            if (total_avail >= block_bytes) {
                blocks = static_cast<int>((total_avail - block_bytes) / hop_bytes + 1);
                valid_bytes = static_cast<size_t>(blocks - 1) * hop_bytes + block_bytes;
                size_t step_bytes = static_cast<size_t>(blocks) * hop_bytes;
                size_t rem_bytes = total_avail - step_bytes;
                if (rem_bytes > 0) {
                    carryover.assign(dst + step_bytes, dst + total_avail);
                }
            } else if (got > 0 && bytes_fed < bytes_to_process_ && !io_stop.load(std::memory_order_acquire) && !is_cancelled()) {
                // Short read smaller than a single FFT block: carry forward until full block arrives
                carryover.assign(dst, dst + total_avail);
                continue;
            }

            const uint64_t slot_new_bytes = carried_new_bytes;
            carried_new_bytes = 0;

            {
                std::lock_guard<std::mutex> lock(io_mutex_);
                s.blocks = blocks;
                s.bytes_consumed = slot_new_bytes;
                s.bytes_valid = valid_bytes;
                s.eof = (blocks == 0);
                s.ready = true;
            }
            io_cv_.notify_all();

            if (blocks == 0) break;
            w_idx ^= 1;
        }
    });

    auto append_shifted_waterfall_row = [&](int row_blocks, double timestamp_s) {
        size_t old_sz = flat_waterfall.size();
        flat_waterfall.resize(old_sz + static_cast<size_t>(nfft));
        float* dst = flat_waterfall.data() + old_sz;
        const float inv_b = 1.0f / static_cast<float>(row_blocks);
        for (int k = 0; k < half_nfft; ++k) {
            dst[k] = static_cast<float>(current_row_accum[k + shift_first]) * inv_b;
        }
        for (int k = 0; k < shift_first; ++k) {
            dst[half_nfft + k] = static_cast<float>(current_row_accum[k]) * inv_b;
        }
        waterfall_timestamps.push_back(timestamp_s);
    };

    uint64_t bytes_read_so_far = 0;
    uint64_t total_blocks_accumulated = 0;
    int r_idx = 0;

    auto t_start = std::chrono::high_resolution_clock::now();
    auto last_progress_time = t_start;

    while (!is_cancelled()) {
        int blocks = 0;
        uint64_t slot_bytes = 0;
        size_t slot_bytes_valid = 0;
        bool slot_eof = false;
        {
            std::unique_lock<std::mutex> lock(io_mutex_);
            io_cv_.wait_for(lock, std::chrono::milliseconds(10), [&]() {
                return slots[r_idx].ready || is_cancelled();
            });
            if (is_cancelled()) break;
            if (!slots[r_idx].ready) continue;
            blocks = slots[r_idx].blocks;
            slot_bytes = slots[r_idx].bytes_consumed;
            slot_bytes_valid = slots[r_idx].bytes_valid;
            slot_eof = slots[r_idx].eof;
        }

        if (slot_eof || blocks <= 0) {
            {
                std::lock_guard<std::mutex> lock(io_mutex_);
                slots[r_idx].ready = false;
            }
            io_cv_.notify_all();
            break;
        }

        bytes_read_so_far += slot_bytes;

        // Chunk-level integer DC mean subtraction applied BEFORE GPU or CPU dispatch
        // so both paths process the exact same DC-centered CS16 buffer (<0.5 LSB residual DC).
        if (std::isfinite(config_.dc_clear_hz) && config_.dc_clear_hz > 0.0) {
            subtract_chunk_dc_cs16(slots[r_idx].buf.data(), slot_bytes_valid);
        }

        bool processed_on_gpu = false;
        if (use_gpu && gpu_engine) {
            const size_t slot_samples = slot_bytes_valid / 4;
            if (gpu_engine->process_cs16_batch(
                    slots[r_idx].buf.data(),
                    slot_samples,
                    nfft,
                    hop_samples,
                    blocks,
                    blocks_per_waterfall_row,
                    current_row_blocks,
                    gpu_chunk_total,
                    gpu_wf_segments)) {
                processed_on_gpu = true;

                // Release slot back to background reader immediately
                {
                    std::lock_guard<std::mutex> lock(io_mutex_);
                    slots[r_idx].ready = false;
                }
                io_cv_.notify_all();
                r_idx ^= 1;

                // Accumulate GPU chunk total power
                for (int k = 0; k < nfft; ++k) {
                    gpu_total_accum[static_cast<size_t>(k)] += gpu_chunk_total[static_cast<size_t>(k)];
                }
                total_blocks_accumulated += static_cast<uint64_t>(blocks);

                // Merge GPU waterfall segments into rolling row accumulator
                const int num_segs = (current_row_blocks + blocks - 1) / blocks_per_waterfall_row + 1;
                int rem_blocks = blocks;
                for (int s = 0; s < num_segs; ++s) {
                    const int space_in_row = blocks_per_waterfall_row - current_row_blocks;
                    const int seg_blocks = std::min(rem_blocks, space_in_row);
                    const double* seg_src = gpu_wf_segments.data() + static_cast<size_t>(s) * static_cast<size_t>(nfft);
                    for (int k = 0; k < nfft; ++k) {
                        current_row_accum[static_cast<size_t>(k)] += seg_src[k];
                    }
                    current_row_blocks += seg_blocks;
                    rem_blocks -= seg_blocks;

                    if (current_row_blocks >= blocks_per_waterfall_row) {
                        double ts = static_cast<double>(waterfall_timestamps.size() + 1)
                                  * (static_cast<double>(blocks_per_waterfall_row) * static_cast<double>(hop_samples) / config_.sample_rate_hz);
                        append_shifted_waterfall_row(current_row_blocks, ts);
                        std::fill(current_row_accum.begin(), current_row_accum.end(), 0.0);
                        current_row_blocks = 0;
                    }
                }
            } else {
                // Mid-stream GPU failure: seamlessly fall back to CPU for this and subsequent chunks
                use_gpu = false;
                res.used_gpu = false;
                res.compute_backend = std::string("CPU ") + SimdDsp::get_simd_level_name() + " (Fallback)";
                res.compute_device = "CPU";
            }
        }

        if (!processed_on_gpu) {
            ensure_cpu_workers_ready();

            // Dispatch persistent CPU workers on current buffer
            {
                std::unique_lock<std::mutex> lock(pool_mutex);
                active_raw_buf = slots[r_idx].buf.data();
                active_blocks = blocks;
                workers_active = num_threads;
                ++job_gen;
                pool_cv_work.notify_all();
                pool_cv_done.wait(lock, [&]() { return workers_active == 0; });
            }

            // Release slot back to background reader immediately
            {
                std::lock_guard<std::mutex> lock(io_mutex_);
                slots[r_idx].ready = false;
            }
            io_cv_.notify_all();
            r_idx ^= 1;

            // Accumulate waterfall rows in AVX2 (total power already accumulated per worker thread)
            for (int b = 0; b < blocks; ++b) {
                const float* p_blk = &thread_power_blocks[static_cast<size_t>(b) * nfft];
                accumulate_double_from_float(current_row_accum.data(), p_blk, nfft);
                total_blocks_accumulated++;
                current_row_blocks++;

                if (current_row_blocks >= blocks_per_waterfall_row) {
                    double ts = static_cast<double>(waterfall_timestamps.size() + 1)
                              * (static_cast<double>(blocks_per_waterfall_row) * static_cast<double>(hop_samples) / config_.sample_rate_hz);
                    append_shifted_waterfall_row(current_row_blocks, ts);
                    std::fill(current_row_accum.begin(), current_row_accum.end(), 0.0);
                    current_row_blocks = 0;
                }
            }
        }

        auto now = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> diff = now - last_progress_time;
        if (diff.count() >= 0.2 || bytes_read_so_far >= bytes_to_process_) {
            last_progress_time = now;
            std::chrono::duration<double> total_el = now - t_start;
            double elapsed_s = total_el.count();
            double pct = std::min(100.0, (static_cast<double>(bytes_read_so_far) / static_cast<double>(std::max<uint64_t>(1, bytes_to_process_))) * 100.0);
            double speed_mb = (static_cast<double>(bytes_read_so_far) / (1024.0 * 1024.0)) / std::max(0.001, elapsed_s);
            uint64_t rem_bytes = (bytes_to_process_ > bytes_read_so_far) ? (bytes_to_process_ - bytes_read_so_far) : 0ULL;
            double eta_s = static_cast<double>(rem_bytes) / std::max(1.0, speed_mb * 1024.0 * 1024.0);

            if (progress_cb) {
                progress_cb(pct, speed_mb, eta_s);
            }
        }
    }

    if (io_read_error.load(std::memory_order_acquire) && !is_cancelled()) {
        throw std::runtime_error("I/O error while reading IQ file: " + filepath_);
    }

    const double processed_duration_s = static_cast<double>(bytes_read_so_far / 4) / config_.sample_rate_hz;
    res.total_samples = bytes_read_so_far / 4;
    res.total_duration_s = processed_duration_s;

    // Flush final partial waterfall row only if it covers at least 50% of a row interval
    // (or if no full rows exist yet), recording actual processed integration time (accurate on cancel).
    if (current_row_blocks > 0 &&
        (waterfall_timestamps.empty() || current_row_blocks * 2 >= blocks_per_waterfall_row)) {
        append_shifted_waterfall_row(current_row_blocks, processed_duration_s);
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> total_elapsed = t_end - t_start;
    res.elapsed_processing_time_s = std::max(0.0001, total_elapsed.count());
    res.throughput_mb_s = (bytes_read_so_far / (1024.0 * 1024.0)) / res.elapsed_processing_time_s;
    res.total_blocks = total_blocks_accumulated;

    if (total_blocks_accumulated == 0) {
        if (is_cancelled()) {
            res.averaged_power.assign(nfft, 0.0);
            return res;
        }
        throw std::runtime_error("No complete FFT blocks could be accumulated from the file.");
    }

    // Reduce GPU + any CPU worker thread accumulators & perform single deferred FFT-shift
    std::vector<double> unshifted_total = gpu_total_accum;
    if (cpu_workers_ready) {
        for (unsigned int t = 0; t < num_threads; ++t) {
            const double* wt = worker_power_sum[t].data();
            for (int k = 0; k < nfft; ++k) {
                unshifted_total[k] += wt[k];
            }
        }
    }

    res.averaged_power.resize(nfft);
    const double inv_total = 1.0 / static_cast<double>(total_blocks_accumulated);
    for (int k = 0; k < half_nfft; ++k) {
        res.averaged_power[k] = unshifted_total[k + shift_first] * inv_total;
    }
    for (int k = 0; k < shift_first; ++k) {
        res.averaged_power[half_nfft + k] = unshifted_total[k] * inv_total;
    }

    res.waterfall_rows = static_cast<int>(waterfall_timestamps.size());
    res.waterfall_cols = nfft;
    res.waterfall_times = std::move(waterfall_timestamps);

    if (res.waterfall_rows > 0) {
        res.waterfall_data = std::move(flat_waterfall);
    } else {
        // Fallback: 1 row using averaged power
        res.waterfall_rows = 1;
        res.waterfall_data.resize(nfft);
        for (int k = 0; k < nfft; ++k) {
            res.waterfall_data[k] = static_cast<float>(res.averaged_power[k]);
        }
        res.waterfall_times.push_back(processed_duration_s);
    }

    return res;
}

} // namespace astro
