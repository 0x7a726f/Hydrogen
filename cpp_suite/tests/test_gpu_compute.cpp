#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "config.h"
#include "gpu_compute.h"
#include "kiss_fft.h"
#include "streaming_processor.h"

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
} while (0)

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;

static std::vector<int16_t> generate_rich_cs16(size_t num_samples, uint32_t seed, int nfft, double dc_i = 0.0, double dc_q = 0.0) {
    std::vector<int16_t> iq(num_samples * 2);
    uint32_t rng = seed;
    for (size_t s = 0; s < num_samples; ++s) {
        rng = rng * 1664525u + 1013904223u;
        const double nr = (static_cast<double>(static_cast<int32_t>(rng >> 16) - 32768) / 32768.0) * 5500.0;
        rng = rng * 1664525u + 1013904223u;
        const double ni = (static_cast<double>(static_cast<int32_t>(rng >> 16) - 32768) / 32768.0) * 5500.0;

        const double t = static_cast<double>(s) / static_cast<double>(nfft);
        const double re = dc_i
            + 8500.0 * std::cos(kTwoPi * 7.0 * t)
            + 6200.0 * std::cos(-kTwoPi * 19.0 * t + 0.4)
            + 3800.0 * std::cos(kTwoPi * 29.25 * t - 0.9)
            + nr;
        const double im = dc_q
            + 8500.0 * std::sin(kTwoPi * 7.0 * t)
            + 6200.0 * std::sin(-kTwoPi * 19.0 * t + 0.4)
            + 3800.0 * std::sin(kTwoPi * 29.25 * t - 0.9)
            + ni;

        iq[2 * s] = static_cast<int16_t>(std::clamp(std::llround(re), -32768LL, 32767LL));
        iq[2 * s + 1] = static_cast<int16_t>(std::clamp(std::llround(im), -32768LL, 32767LL));
    }
    return iq;
}

static void compute_cpu_kissfft_ref(
    const int16_t* iq,
    int nfft,
    int hop,
    int num_blocks,
    const std::vector<float>& win,
    int bpr,
    int init_wf,
    std::vector<double>& ref_total,
    std::vector<double>& ref_wf
) {
    kiss_fft_cfg cfg = kiss_fft_alloc(nfft, 0, nullptr, nullptr);
    std::vector<kiss_fft_cpx> in(static_cast<size_t>(nfft));
    std::vector<kiss_fft_cpx> out(static_cast<size_t>(nfft));

    ref_total.assign(static_cast<size_t>(nfft), 0.0);
    const int num_segs = (bpr > 0) ? ((init_wf + num_blocks - 1) / bpr + 1) : 0;
    ref_wf.assign(static_cast<size_t>(num_segs) * static_cast<size_t>(nfft), 0.0);

    for (int b = 0; b < num_blocks; ++b) {
        const size_t base = static_cast<size_t>(b) * static_cast<size_t>(hop);
        for (int n = 0; n < nfft; ++n) {
            const float w = win[static_cast<size_t>(n)];
            in[static_cast<size_t>(n)].r = static_cast<float>(iq[2 * (base + n)]) * w;
            in[static_cast<size_t>(n)].i = static_cast<float>(iq[2 * (base + n) + 1]) * w;
        }
        kiss_fft(cfg, in.data(), out.data());

        const int seg = (bpr > 0) ? ((init_wf + b) / bpr) : 0;
        for (int k = 0; k < nfft; ++k) {
            const double p = static_cast<double>(out[static_cast<size_t>(k)].r) *
                             static_cast<double>(out[static_cast<size_t>(k)].r) +
                             static_cast<double>(out[static_cast<size_t>(k)].i) *
                             static_cast<double>(out[static_cast<size_t>(k)].i);
            ref_total[static_cast<size_t>(k)] += p;
            if (bpr > 0) {
                ref_wf[static_cast<size_t>(seg) * static_cast<size_t>(nfft) + static_cast<size_t>(k)] += p;
            }
        }
    }
    kiss_fft_free(cfg);
}

static void measure_parity(
    const double* a,
    const double* b,
    size_t len,
    double& out_rel_l2,
    double& out_max_rel_peak
) {
    double sq_err = 0.0;
    double sq_ref = 0.0;
    double max_abs = 0.0;
    double max_ref = 0.0;
    for (size_t i = 0; i < len; ++i) {
        const double d = std::abs(a[i] - b[i]);
        sq_err += d * d;
        sq_ref += b[i] * b[i];
        if (d > max_abs) max_abs = d;
        if (b[i] > max_ref) max_ref = b[i];
    }
    out_rel_l2 = std::sqrt(sq_err / std::max(sq_ref, 1e-30));
    out_max_rel_peak = max_abs / std::max(max_ref, 1e-30);
}

static void measure_parity_f32(
    const float* a,
    const float* b,
    size_t len,
    double& out_rel_l2,
    double& out_max_rel_peak
) {
    double sq_err = 0.0;
    double sq_ref = 0.0;
    double max_abs = 0.0;
    double max_ref = 0.0;
    for (size_t i = 0; i < len; ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        const double d = std::abs(va - vb);
        sq_err += d * d;
        sq_ref += vb * vb;
        if (d > max_abs) max_abs = d;
        if (vb > max_ref) max_ref = vb;
    }
    out_rel_l2 = std::sqrt(sq_err / std::max(sq_ref, 1e-30));
    out_max_rel_peak = max_abs / std::max(max_ref, 1e-30);
}

static void test_helpers_and_probe() {
    std::cout << "[Test 1] Math helpers, DFT-even windows, supports_fft_size & probe_all_report...\n";

    TEST_ASSERT(!GpuComputeEngine::supports_fft_size(0), "supports_fft_size(0) == false");
    TEST_ASSERT(!GpuComputeEngine::supports_fft_size(32), "supports_fft_size(32) == false");
    TEST_ASSERT(GpuComputeEngine::supports_fft_size(64), "supports_fft_size(64) == true");
    TEST_ASSERT(GpuComputeEngine::supports_fft_size(8192), "supports_fft_size(8192) == true");
    TEST_ASSERT(GpuComputeEngine::supports_fft_size(65536), "supports_fft_size(65536) == true");
    TEST_ASSERT(!GpuComputeEngine::supports_fft_size(131072), "supports_fft_size(131072) == false");
    TEST_ASSERT(!GpuComputeEngine::supports_fft_size(3072), "supports_fft_size(3072) == false");
    TEST_ASSERT(!GpuComputeEngine::supports_fft_size(1023), "supports_fft_size(1023) == false");

    // Bit-reversal sanity
    TEST_ASSERT(GpuComputeEngine::bit_reverse(0u, 10) == 0u, "bit_reverse(0, 10) == 0");
    TEST_ASSERT(GpuComputeEngine::bit_reverse(1u, 10) == 512u, "bit_reverse(1, 10) == 512");
    TEST_ASSERT(GpuComputeEngine::bit_reverse(3u, 6) == 48u, "bit_reverse(3, 6) == 48");
    for (uint32_t k = 0; k < 256; ++k) {
        if (GpuComputeEngine::bit_reverse(GpuComputeEngine::bit_reverse(k, 8), 8) != k) {
            TEST_ASSERT(false, "bit_reverse involution failed");
            break;
        }
    }
    TEST_ASSERT(true, "bit_reverse involution verified for N=256");

    // Twiddle heap indexing sanity
    std::vector<float> tw;
    GpuComputeEngine::build_dif_twiddles(1024, tw);
    TEST_ASSERT(tw.size() == 2048, "build_dif_twiddles(1024) produces 2048 floats");
    // half=2, j=1 -> idx=3 -> W_4^1 = (0, -1)
    TEST_ASSERT(std::abs(tw[6]) < 1e-6f && std::abs(tw[7] + 1.0f) < 1e-6f, "tw[2+1] == (0, -1)");

    // DFT-even periodic window check: win[0] == 0, win[N/2] == 1, win[i] == win[N - i] for i=1..N-1
    auto hann = StreamingProcessor::generate_window(WindowType::Hann, 256);
    TEST_ASSERT(std::abs(hann[0]) < 1e-6f, "DFT-even Hann win[0] == 0");
    TEST_ASSERT(std::abs(hann[128] - 1.0f) < 1e-6f, "DFT-even Hann win[N/2] == 1");
    TEST_ASSERT(std::abs(hann[1] - hann[255]) < 1e-6f, "DFT-even Hann win[1] == win[N-1]");
    TEST_ASSERT(hann[255] > 0.0f, "DFT-even Hann win[N-1] > 0 (periodic)");

    // Probe report
    std::string report = GpuComputeEngine::probe_all_report();
    std::cout << report << "\n";
    TEST_ASSERT(report.find("Hydrogen GPU Compute Probe Report") != std::string::npos, "probe_all_report header present");
    TEST_ASSERT(report.find("CUDA") != std::string::npos, "probe_all_report includes CUDA");
    TEST_ASSERT(report.find("Direct3D 11") != std::string::npos, "probe_all_report includes D3D11");
    TEST_ASSERT(report.find("OpenCL") != std::string::npos, "probe_all_report includes OpenCL");

    // CPU-only mode must cleanly disable GPU
    auto cpu_eng = GpuComputeEngine::create_for_preference(GpuBackendPreference::Cpu);
    TEST_ASSERT(cpu_eng && !cpu_eng->has_verified_gpu(), "Cpu preference disables GPU cleanly");

    // CUDA probe must never crash (executes if NVIDIA GPU present, falls back cleanly otherwise)
    auto cuda_eng = GpuComputeEngine::create_for_preference(GpuBackendPreference::Cuda);
    TEST_ASSERT(cuda_eng != nullptr, "CUDA probe returned valid engine handle without crashing");
    std::cout << "  CUDA probe -> verified=" << (cuda_eng->has_verified_gpu() ? "YES" : "NO")
              << " (" << cuda_eng->get_device_info().device_name << ")\n";
}

static void run_backend_full_suite(GpuComputeEngine& eng, const std::string& label, GpuBackendPreference pref) {
    const GpuDeviceInfo info = eng.get_device_info();
    std::cout << "\n[Suite: " << label << "] Backend=" << info.backend_name
              << " | Device=" << info.device_name
              << " | SelfTestErr=" << std::scientific << std::setprecision(2) << info.self_test_max_rel_err
              << " | SelfTestMs=" << std::fixed << std::setprecision(2) << info.self_test_ms << "\n";

    TEST_ASSERT(eng.has_verified_gpu(), label + ": engine is verified");
    TEST_ASSERT(info.self_test_max_rel_err < 1e-4, label + ": startup self-test rel err < 1e-4");

    // 1. All power-of-2 sizes 64..65536 vs CPU KissFFT + FP64 reference
    std::cout << "  [A] Testing all pow2 FFT sizes 64..65536...\n";
    const int sizes[] = { 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536 };
    for (int nfft : sizes) {
        const int num_blocks = (nfft <= 4096) ? 16 : ((nfft <= 16384) ? 8 : ((nfft <= 32768) ? 4 : 2));
        const int hop = nfft / 2;
        const int bpr = (num_blocks >= 8) ? 3 : 2;
        const size_t num_samples = static_cast<size_t>(num_blocks - 1) * static_cast<size_t>(hop) + static_cast<size_t>(nfft);

        auto win = StreamingProcessor::generate_window(WindowType::Blackman, nfft);
        auto iq = generate_rich_cs16(num_samples, 0xCAFE0001u + static_cast<uint32_t>(nfft), nfft);

        std::vector<double> ref_tot, ref_wf, gpu_tot, gpu_wf;
        compute_cpu_kissfft_ref(iq.data(), nfft, hop, num_blocks, win, bpr, 0, ref_tot, ref_wf);

        bool prep_ok = eng.prepare_fft(nfft, win.data());
        bool run_ok = prep_ok && eng.process_cs16_batch(
            iq.data(), num_samples, nfft, hop, num_blocks, bpr, 0, gpu_tot, gpu_wf);

        double rel_l2 = 1.0, max_rel = 1.0;
        if (run_ok && gpu_tot.size() == ref_tot.size()) {
            measure_parity(gpu_tot.data(), ref_tot.data(), ref_tot.size(), rel_l2, max_rel);
        }

        double wf_rel_l2 = 1.0, wf_max_rel = 1.0;
        if (run_ok && gpu_wf.size() == ref_wf.size()) {
            measure_parity(gpu_wf.data(), ref_wf.data(), ref_wf.size(), wf_rel_l2, wf_max_rel);
        }

        const std::string tag = label + " N=" + std::to_string(nfft);
        TEST_ASSERT(run_ok && rel_l2 < 1e-4 && max_rel < 1e-4,
                    tag + " total parity (rel_l2=" + std::to_string(rel_l2) + ", max=" + std::to_string(max_rel) + ")");
        TEST_ASSERT(run_ok && wf_rel_l2 < 1e-4 && wf_max_rel < 1e-4,
                    tag + " wf parity (rel_l2=" + std::to_string(wf_rel_l2) + ", max=" + std::to_string(wf_max_rel) + ")");
    }

    // 2. Welch 50% overlap AND non-overlapping + all 3 windows
    std::cout << "  [B] Testing Welch/non-overlapping and all 3 windows...\n";
    const WindowType windows[] = { WindowType::Blackman, WindowType::Hann, WindowType::BlackmanHarris };
    for (WindowType wt : windows) {
        for (bool welch : { true, false }) {
            const int nfft = 1024;
            const int hop = welch ? (nfft / 2) : nfft;
            const int num_blocks = 14;
            const int bpr = 4;
            const size_t num_samples = static_cast<size_t>(num_blocks - 1) * static_cast<size_t>(hop) + static_cast<size_t>(nfft);

            auto win = StreamingProcessor::generate_window(wt, nfft);
            auto iq = generate_rich_cs16(num_samples, 0x99887766u + static_cast<uint32_t>(wt) * 17u + (welch ? 1u : 0u), nfft);

            std::vector<double> ref_tot, ref_wf, gpu_tot, gpu_wf;
            compute_cpu_kissfft_ref(iq.data(), nfft, hop, num_blocks, win, bpr, 0, ref_tot, ref_wf);

            bool ok = eng.prepare_fft(nfft, win.data()) &&
                      eng.process_cs16_batch(iq.data(), num_samples, nfft, hop, num_blocks, bpr, 0, gpu_tot, gpu_wf);

            double rel_l2 = 1.0, max_rel = 1.0;
            if (ok) measure_parity(gpu_tot.data(), ref_tot.data(), ref_tot.size(), rel_l2, max_rel);
            TEST_ASSERT(ok && rel_l2 < 1e-4 && max_rel < 1e-4,
                        label + " window=" + window_type_to_string(wt) + (welch ? " welch" : " non-overlap"));
        }
    }

    // 3. Waterfall segment boundaries: init=0, init=bpr-1, bpr=1, bpr=0, and multi-sub-batch (> 64 * bpr!)
    std::cout << "  [C] Testing waterfall segment boundaries & multi-sub-batching...\n";
    {
        const int nfft = 256;
        const int hop = nfft / 2;
        auto win = StreamingProcessor::generate_window(WindowType::Blackman, nfft);
        TEST_ASSERT(eng.prepare_fft(nfft, win.data()), label + " prepare_fft(256)");

        struct SegCase { int blocks; int bpr; int init; const char* name; };
        const SegCase cases[] = {
            { 17, 5, 0, "init=0" },
            { 17, 5, 4, "init=bpr-1" },
            { 12, 1, 0, "bpr=1" },
            { 12, 0, 0, "bpr=0 (disabled)" },
            // Multi-sub-batch test: B=150 > 64*bpr (=128 when bpr=2) forces 2 sub-batches with cross-boundary segment merge!
            { 150, 2, 1, "multi-sub-batch B=150 bpr=2 init=1" },
            // Multi-sub-batch with bpr=1: B=140 > 64 forces 3 sub-batches!
            { 140, 1, 0, "multi-sub-batch B=140 bpr=1 init=0" }
        };

        for (const auto& tc : cases) {
            const size_t num_samples = static_cast<size_t>(tc.blocks - 1) * static_cast<size_t>(hop) + static_cast<size_t>(nfft);
            auto iq = generate_rich_cs16(num_samples, 0xABCD0100u + static_cast<uint32_t>(tc.blocks + tc.init), nfft);

            std::vector<double> ref_tot, ref_wf, gpu_tot, gpu_wf;
            compute_cpu_kissfft_ref(iq.data(), nfft, hop, tc.blocks, win, tc.bpr, tc.init, ref_tot, ref_wf);

            bool ok = eng.process_cs16_batch(iq.data(), num_samples, nfft, hop, tc.blocks, tc.bpr, tc.init, gpu_tot, gpu_wf);
            double rel_l2 = 1.0, max_rel = 1.0;
            if (ok) measure_parity(gpu_tot.data(), ref_tot.data(), ref_tot.size(), rel_l2, max_rel);
            TEST_ASSERT(ok && rel_l2 < 1e-4 && max_rel < 1e-4,
                        label + " seg case " + tc.name + " total parity");

            if (tc.bpr > 0) {
                const int expected_segs = (tc.init + tc.blocks - 1) / tc.bpr + 1;
                TEST_ASSERT(gpu_wf.size() == static_cast<size_t>(expected_segs) * static_cast<size_t>(nfft),
                            label + " seg case " + tc.name + " expected segment count");
                double wf_l2 = 1.0, wf_max = 1.0;
                if (ok && gpu_wf.size() == ref_wf.size()) {
                    measure_parity(gpu_wf.data(), ref_wf.data(), ref_wf.size(), wf_l2, wf_max);
                }
                TEST_ASSERT(ok && wf_l2 < 1e-4 && wf_max < 1e-4,
                            label + " seg case " + tc.name + " wf parity (l2=" + std::to_string(wf_l2) + ")");
            } else {
                TEST_ASSERT(gpu_wf.empty(), label + " seg case bpr=0 returns empty wf");
            }
        }
    }

    // 4. CS16 extremes: -32768, +32767, -1 (sign extension & overflow checks)
    std::cout << "  [D] Testing CS16 extreme sample values (-32768, +32767, -1)...\n";
    {
        const int nfft = 512;
        const int num_blocks = 8;
        const int hop = nfft / 2;
        const size_t num_samples = static_cast<size_t>(num_blocks - 1) * static_cast<size_t>(hop) + static_cast<size_t>(nfft);
        std::vector<int16_t> iq(num_samples * 2);
        const int16_t vals[6] = { -32768, 32767, -1, 0, -32768, -1 };
        for (size_t s = 0; s < num_samples; ++s) {
            iq[2 * s] = vals[(s * 3) % 6];
            iq[2 * s + 1] = vals[(s * 5 + 1) % 6];
        }
        auto win = StreamingProcessor::generate_window(WindowType::BlackmanHarris, nfft);
        std::vector<double> ref_tot, ref_wf, gpu_tot, gpu_wf;
        compute_cpu_kissfft_ref(iq.data(), nfft, hop, num_blocks, win, 3, 0, ref_tot, ref_wf);

        bool ok = eng.prepare_fft(nfft, win.data()) &&
                  eng.process_cs16_batch(iq.data(), num_samples, nfft, hop, num_blocks, 3, 0, gpu_tot, gpu_wf);
        double rel_l2 = 1.0, max_rel = 1.0;
        if (ok) measure_parity(gpu_tot.data(), ref_tot.data(), ref_tot.size(), rel_l2, max_rel);
        TEST_ASSERT(ok && rel_l2 < 1e-4 && max_rel < 1e-4,
                    label + " CS16 extremes parity (rel_l2=" + std::to_string(rel_l2) + ")");
    }

    // 5. compute_waterfall_downsample_db parity (GPU vs CPU AVX2)
    std::cout << "  [E] Testing compute_waterfall_downsample_db GPU vs CPU AVX2 parity...\n";
    {
        const int src_r = 97;
        const int src_c = 1024;
        const int out_w = 213;
        const int out_h = 37;
        std::vector<float> src(static_cast<size_t>(src_r) * static_cast<size_t>(src_c));
        uint32_t rng = 0x55AA1234u;
        for (size_t i = 0; i < src.size(); ++i) {
            rng = rng * 1664525u + 1013904223u;
            src[i] = 1e6f + static_cast<float>(rng & 0xFFFFu) * 100.0f;
        }
        // Inject narrow single-bin peak, zero floor, and NaN cell
        src[15 * src_c + 511] = 1e11f;
        src[0] = 0.0f;
        src[1] = std::numeric_limits<float>::quiet_NaN();
        for (int c = 0; c < 10; ++c) src[static_cast<size_t>(src_r - 1) * src_c + c] = 0.0f;

        const double inv_ref = 1.0 / 2.5e6;

        std::vector<float> gpu_db, cpu_db;
        auto cpu_eng = GpuComputeEngine::create_for_preference(GpuBackendPreference::Cpu);
        bool ok_gpu = eng.compute_waterfall_downsample_db(src.data(), src_r, src_c, out_w, out_h, inv_ref, gpu_db);
        bool ok_cpu = cpu_eng->compute_waterfall_downsample_db(src.data(), src_r, src_c, out_w, out_h, inv_ref, cpu_db);

        double max_db_diff = 0.0;
        bool all_finite = ok_gpu && ok_cpu && gpu_db.size() == cpu_db.size();
        if (all_finite) {
            for (size_t i = 0; i < gpu_db.size(); ++i) {
                if (!std::isfinite(gpu_db[i]) || !std::isfinite(cpu_db[i])) {
                    all_finite = false;
                    break;
                }
                max_db_diff = std::max(max_db_diff, static_cast<double>(std::abs(gpu_db[i] - cpu_db[i])));
            }
        }
        TEST_ASSERT(all_finite && max_db_diff < 1e-3,
                    label + " waterfall downsample dB parity (max_diff=" + std::to_string(max_db_diff) + " dB)");
    }

    // 6. End-to-end StreamingProcessor GPU vs CPU parity + DC bias collapse + non-pow2 CPU fallback
    std::cout << "  [F] Testing StreamingProcessor end-to-end GPU vs CPU parity & non-pow2 fallback...\n";
    {
        const fs::path tmp_path = fs::temp_directory_path() / "hydrogen_test_gpu_stream.cs16";
        // Write 131072 CS16 samples (512 KB) with deliberate +142.3 / -87.6 LSB hardware DC offset
        const size_t total_samples = 131072;
        auto iq = generate_rich_cs16(total_samples, 0xFEEDFACEu, 2048, 142.3, -87.6);
        {
            std::ofstream ofs(tmp_path, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(iq.data()), static_cast<std::streamsize>(iq.size() * sizeof(int16_t)));
        }

        // Power-of-2 (N=2048) GPU vs CPU parity
        AstroConfig cfg_gpu;
        cfg_gpu.fft_size = 2048;
        cfg_gpu.sample_rate_hz = 2.4e6;
        cfg_gpu.center_freq_hz = 1420.5e6;
        cfg_gpu.window = WindowType::Blackman;
        cfg_gpu.chunk_blocks = 64;
        cfg_gpu.waterfall_dt_s = 0.05; // produces multiple waterfall rows
        cfg_gpu.enable_welch_overlap = true;
        cfg_gpu.gpu_backend = pref;

        AstroConfig cfg_cpu = cfg_gpu;
        cfg_cpu.gpu_backend = GpuBackendPreference::Cpu;

        StreamingProcessor sp_gpu(tmp_path.string(), cfg_gpu);
        StreamingProcessor sp_cpu(tmp_path.string(), cfg_cpu);

        StreamingResults res_gpu = sp_gpu.process();
        StreamingResults res_cpu = sp_cpu.process();

        TEST_ASSERT(res_gpu.used_gpu, label + " StreamingProcessor used_gpu == true for N=2048");
        TEST_ASSERT(!res_cpu.used_gpu, label + " StreamingProcessor CPU baseline used_gpu == false");
        TEST_ASSERT(res_gpu.total_blocks == res_cpu.total_blocks, label + " total_blocks match");
        TEST_ASSERT(res_gpu.waterfall_rows == res_cpu.waterfall_rows && res_gpu.waterfall_cols == res_cpu.waterfall_cols,
                    label + " waterfall dimensions match (" + std::to_string(res_gpu.waterfall_rows) + "x" + std::to_string(res_gpu.waterfall_cols) + ")");
        TEST_ASSERT(res_gpu.waterfall_rows >= 1, label + " produced waterfall rows");

        double avg_l2 = 1.0, avg_max = 1.0;
        measure_parity(res_gpu.averaged_power.data(), res_cpu.averaged_power.data(), res_cpu.averaged_power.size(), avg_l2, avg_max);
        TEST_ASSERT(avg_l2 < 1e-4 && avg_max < 1e-4,
                    label + " StreamingProcessor averaged_power parity (l2=" + std::to_string(avg_l2) + ", max=" + std::to_string(avg_max) + ")");

        double wf_l2 = 1.0, wf_max = 1.0;
        measure_parity_f32(res_gpu.waterfall_data.data(), res_cpu.waterfall_data.data(), res_cpu.waterfall_data.size(), wf_l2, wf_max);
        TEST_ASSERT(wf_l2 < 1e-4 && wf_max < 1e-4,
                    label + " StreamingProcessor waterfall_data parity (l2=" + std::to_string(wf_l2) + ", max=" + std::to_string(wf_max) + ")");

        // Verify chunk-level integer DC mean subtraction collapses a strong (+2500.3, -1800.7) LSB
        // hardware DC bias down to < 0.5 LSB residual (> 40 dB suppression vs unsubtracted DC spike!)
        {
            const fs::path dc_path = fs::temp_directory_path() / "hydrogen_test_gpu_dc_collapse.cs16";
            std::vector<int16_t> dc_iq(total_samples * 2);
            uint32_t rng = 0x13572468u;
            for (size_t s = 0; s < total_samples; ++s) {
                rng = rng * 1664525u + 1013904223u;
                const double nr = (static_cast<double>(static_cast<int32_t>(rng >> 16) - 32768) / 32768.0) * 200.0;
                rng = rng * 1664525u + 1013904223u;
                const double ni = (static_cast<double>(static_cast<int32_t>(rng >> 16) - 32768) / 32768.0) * 200.0;
                dc_iq[2 * s] = static_cast<int16_t>(std::llround(2500.3 + nr));
                dc_iq[2 * s + 1] = static_cast<int16_t>(std::llround(-1800.7 + ni));
            }
            {
                std::ofstream ofs(dc_path, std::ios::binary);
                ofs.write(reinterpret_cast<const char*>(dc_iq.data()), static_cast<std::streamsize>(dc_iq.size() * sizeof(int16_t)));
            }
            StreamingProcessor sp_dc_gpu(dc_path.string(), cfg_gpu);
            StreamingProcessor sp_dc_cpu(dc_path.string(), cfg_cpu);
            StreamingResults r_dc_gpu = sp_dc_gpu.process();
            StreamingResults r_dc_cpu = sp_dc_cpu.process();

            // Unsubtracted DC spike for |DC|=3081, Blackman mean=0.42, N=2048 is (3081*0.42*2048)^2 ~ 7.0e12.
            // Residual after integer subtraction <= 0.5 LSB -> DC power ~ 2e5 + noise floor (~1.6e7).
            const double dc_bin_power = r_dc_gpu.averaged_power[static_cast<size_t>(cfg_gpu.fft_size / 2)];
            std::vector<double> off_dc = r_dc_gpu.averaged_power;
            std::nth_element(off_dc.begin(), off_dc.begin() + off_dc.size() / 2, off_dc.end());
            const double median_floor = off_dc[off_dc.size() / 2];

            TEST_ASSERT(dc_bin_power < 5.0 * median_floor && dc_bin_power < 1e8,
                        label + " chunk-level DC subtraction collapsed strong DC spike (dc=" +
                        std::to_string(dc_bin_power) + ", floor=" + std::to_string(median_floor) + ")");

            double dc_l2 = 1.0, dc_max = 1.0;
            measure_parity(r_dc_gpu.averaged_power.data(), r_dc_cpu.averaged_power.data(),
                           r_dc_cpu.averaged_power.size(), dc_l2, dc_max);
            TEST_ASSERT(dc_l2 < 1e-4 && dc_max < 1e-4,
                        label + " DC-subtracted GPU vs CPU parity (l2=" + std::to_string(dc_l2) + ")");

            std::error_code ec_dc;
            fs::remove(dc_path, ec_dc);
        }

        // Non-power-of-2 seamless CPU fallback (3072 and 1023)
        for (int non_pow2 : { 3072, 1023 }) {
            AstroConfig cfg_np2 = cfg_gpu;
            cfg_np2.fft_size = non_pow2;
            AstroConfig cfg_np2_cpu = cfg_np2;
            cfg_np2_cpu.gpu_backend = GpuBackendPreference::Cpu;

            StreamingProcessor sp_np2(tmp_path.string(), cfg_np2);
            StreamingProcessor sp_np2_cpu(tmp_path.string(), cfg_np2_cpu);
            StreamingResults r1 = sp_np2.process();
            StreamingResults r2 = sp_np2_cpu.process();

            TEST_ASSERT(!r1.used_gpu, label + " non-pow2 N=" + std::to_string(non_pow2) + " cleanly fell back to CPU");
            TEST_ASSERT(r1.averaged_power.size() == static_cast<size_t>(non_pow2),
                        label + " non-pow2 N=" + std::to_string(non_pow2) + " output size valid");
            double np_l2 = 1.0, np_max = 1.0;
            measure_parity(r1.averaged_power.data(), r2.averaged_power.data(), r2.averaged_power.size(), np_l2, np_max);
            TEST_ASSERT(np_l2 < 1e-6, label + " non-pow2 N=" + std::to_string(non_pow2) + " exact CPU parity");
        }

        std::error_code ec;
        fs::remove(tmp_path, ec);
    }
}

} // namespace

int main() {
    std::cout << "=== Hydrogen Multi-Backend GPU Compute Test Suite ===\n";

    test_helpers_and_probe();

    int verified_backends_tested = 0;

    // 1. Test CUDA if an NVIDIA GPU is present
    {
        auto cuda_eng = GpuComputeEngine::create_for_preference(GpuBackendPreference::Cuda);
        if (cuda_eng && cuda_eng->has_verified_gpu()) {
            run_backend_full_suite(*cuda_eng, "CUDA", GpuBackendPreference::Cuda);
            ++verified_backends_tested;
        }
    }

    // 2. Test D3D11 (WARP software fallback enabled on Windows CI; graceful null on Linux)
    {
        auto d3d_eng = GpuComputeEngine::create_for_preference(GpuBackendPreference::D3D11Warp);
#ifdef _WIN32
        TEST_ASSERT(d3d_eng && d3d_eng->has_verified_gpu(), "Windows D3D11Warp must initialize and pass self-test");
        if (d3d_eng && d3d_eng->has_verified_gpu()) {
            run_backend_full_suite(*d3d_eng, "D3D11Warp", GpuBackendPreference::D3D11Warp);
            ++verified_backends_tested;
        }
#else
        TEST_ASSERT(d3d_eng && !d3d_eng->has_verified_gpu(), "Non-Windows D3D11Warp cleanly returns CPU fallback");
#endif
    }

    // 3. Test OpenCL (PoCL CPU/GPU via OpenCLAny on Linux CI or any OpenCL ICD on Windows)
    {
        auto ocl_eng = GpuComputeEngine::create_for_preference(GpuBackendPreference::OpenCLAny);
#ifndef _WIN32
        TEST_ASSERT(ocl_eng && ocl_eng->has_verified_gpu(), "Linux OpenCLAny (PoCL) must initialize and pass self-test");
#endif
        if (ocl_eng && ocl_eng->has_verified_gpu()) {
            run_backend_full_suite(*ocl_eng, "OpenCLAny", GpuBackendPreference::OpenCLAny);
            ++verified_backends_tested;
        }
    }

    TEST_ASSERT(verified_backends_tested >= 1, "At least one real GPU/OpenCL/WARP backend executed full suite");

    std::cout << "\n=== Summary: " << g_tests_passed << " / " << g_tests_run << " assertions passed ===\n";
    return (g_tests_passed == g_tests_run) ? 0 : 1;
}
