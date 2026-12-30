#include "gpu_compute.h"
#include "gpu_opencl_abi.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace astro {

namespace {

using namespace opencl_abi;

constexpr size_t kWorkGroupSize = 256;

static size_t round_up_wg(size_t n, size_t wg) {
    if (n == 0) return wg;
    return ((n + wg - 1) / wg) * wg;
}

static int ilog2_pow2(int n) {
    int l = 0;
    while ((1 << l) < n) ++l;
    return l;
}

#ifdef _WIN32
static HMODULE seh_load_opencl_dll(bool& out_crashed) {
    out_crashed = false;
#if defined(_MSC_VER)
    __try {
        return LoadLibraryW(L"OpenCL.dll");
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        out_crashed = true;
        return nullptr;
    }
#else
    return LoadLibraryW(L"OpenCL.dll");
#endif
}

static cl_int seh_get_platform_ids(
    PFN_clGetPlatformIDs fn,
    cl_uint num_entries,
    cl_platform_id* platforms,
    cl_uint* num_platforms,
    bool& out_crashed
) {
    out_crashed = false;
#if defined(_MSC_VER)
    __try {
        return fn(num_entries, platforms, num_platforms);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        out_crashed = true;
        return -999;
    }
#else
    return fn(num_entries, platforms, num_platforms);
#endif
}
#endif

static std::string query_platform_string(const OpenCLApi& cl, cl_platform_id p, cl_platform_info param) {
    size_t sz = 0;
    if (cl.clGetPlatformInfo(p, param, 0, nullptr, &sz) != CL_SUCCESS || sz == 0) return {};
    std::string buf(sz, '\0');
    if (cl.clGetPlatformInfo(p, param, sz, buf.data(), nullptr) != CL_SUCCESS) return {};
    while (!buf.empty() && (buf.back() == '\0' || buf.back() == ' ' || buf.back() == '\r' || buf.back() == '\n')) {
        buf.pop_back();
    }
    return buf;
}

static std::string query_device_string(const OpenCLApi& cl, cl_device_id d, cl_device_info param) {
    size_t sz = 0;
    if (cl.clGetDeviceInfo(d, param, 0, nullptr, &sz) != CL_SUCCESS || sz == 0) return {};
    std::string buf(sz, '\0');
    if (cl.clGetDeviceInfo(d, param, sz, buf.data(), nullptr) != CL_SUCCESS) return {};
    while (!buf.empty() && (buf.back() == '\0' || buf.back() == ' ' || buf.back() == '\r' || buf.back() == '\n')) {
        buf.pop_back();
    }
    return buf;
}

// OpenCL 1.2 kernels implementing the exact 4-stage in-place DIF FFT + Neumaier reduction + waterfall downsample.
// Compiled WITHOUT -cl-fast-relaxed-math and with FP_CONTRACT OFF so Neumaier summation stays IEEE-754 exact.
static const char* kOpenClKernelSource = R"CL(
#pragma OPENCL FP_CONTRACT OFF

inline uint bitrev32(uint x) {
    x = ((x & 0x55555555u) << 1) | ((x & 0xAAAAAAAAu) >> 1);
    x = ((x & 0x33333333u) << 2) | ((x & 0xCCCCCCCCu) >> 2);
    x = ((x & 0x0F0F0F0Fu) << 4) | ((x & 0xF0F0F0F0u) >> 4);
    x = ((x & 0x00FF00FFu) << 8) | ((x & 0xFF00FF00u) >> 8);
    return (x << 16) | (x >> 16);
}

__kernel void k_unpack_window_cs16(
    __global const short* raw_iq,
    __global const float* win,
    __global float* buf_re,
    __global float* buf_im,
    uint total_elems,
    uint log2_n,
    uint nfft_mask,
    uint hop_samples
) {
    uint gid = (uint)get_global_id(0);
    if (gid >= total_elems) return;
    uint b = gid >> log2_n;
    uint n = gid & nfft_mask;
    uint src = b * hop_samples + n;
    float w = win[n];
    buf_re[gid] = (float)raw_iq[2u * src] * w;
    buf_im[gid] = (float)raw_iq[2u * src + 1u] * w;
}

__kernel void k_dif_r4(
    __global float* buf_re,
    __global float* buf_im,
    __global const float* tw,
    uint quarter,
    uint total_butts
) {
    uint gid = (uint)get_global_id(0);
    if (gid >= total_butts) return;

    uint j = gid & (quarter - 1u);
    uint i0 = ((gid - j) << 2) + j;
    uint i1 = i0 + quarter;
    uint i2 = i1 + quarter;
    uint i3 = i2 + quarter;

    float ar = buf_re[i0], ai = buf_im[i0];
    float br = buf_re[i1], bi = buf_im[i1];
    float cr = buf_re[i2], ci = buf_im[i2];
    float dr = buf_re[i3], di = buf_im[i3];

    float s0r = ar + cr, s0i = ai + ci;
    float d0r = ar - cr, d0i = ai - ci;
    float s1r = br + dr, s1i = bi + di;
    float d1r = br - dr, d1i = bi - di;

    float y0r = s0r + s1r;
    float y0i = s0i + s1i;
    float u1r = s0r - s1r;
    float u1i = s0i - s1i;
    float u2r = d0r + d1i;
    float u2i = d0i - d1r;
    float u3r = d0r - d1i;
    float u3i = d0i + d1r;

    uint tw1_idx = (quarter << 1) + j;
    uint tw2_idx = quarter + j;
    float w1r = tw[2u * tw1_idx];
    float w1i = tw[2u * tw1_idx + 1u];
    float w2r = tw[2u * tw2_idx];
    float w2i = tw[2u * tw2_idx + 1u];
    float w3r = w1r * w2r - w1i * w2i;
    float w3i = w1r * w2i + w1i * w2r;

    buf_re[i0] = y0r;
    buf_im[i0] = y0i;
    buf_re[i1] = u1r * w2r - u1i * w2i;
    buf_im[i1] = u1r * w2i + u1i * w2r;
    buf_re[i2] = u2r * w1r - u2i * w1i;
    buf_im[i2] = u2r * w1i + u2i * w1r;
    buf_re[i3] = u3r * w3r - u3i * w3i;
    buf_im[i3] = u3r * w3i + u3i * w3r;
}

__kernel void k_dif_r2(
    __global float* buf_re,
    __global float* buf_im,
    __global const float* tw,
    uint half_span,
    uint total_butts
) {
    uint gid = (uint)get_global_id(0);
    if (gid >= total_butts) return;

    uint j = gid & (half_span - 1u);
    uint i0 = (gid << 1) - j;
    uint i1 = i0 + half_span;

    float ar = buf_re[i0], ai = buf_im[i0];
    float br = buf_re[i1], bi = buf_im[i1];

    float sr = ar + br, si = ai + bi;
    float dr = ar - br, di = ai - bi;

    uint tw_idx = half_span + j;
    float wr = tw[2u * tw_idx];
    float wi = tw[2u * tw_idx + 1u];

    buf_re[i0] = sr;
    buf_im[i0] = si;
    buf_re[i1] = dr * wr - di * wi;
    buf_im[i1] = dr * wi + di * wr;
}

__kernel void k_dif_inner512_power(
    __global float* buf_re,
    __global float* buf_im,
    __global const float* tw,
    uint inner_n,
    uint total_tiles
) {
    __local float s_re[512];
    __local float s_im[512];

    uint tile_idx = (uint)get_group_id(0);
    if (tile_idx >= total_tiles) return;

    uint lid = (uint)get_local_id(0);
    uint half_inner = inner_n >> 1;
    uint base = tile_idx * inner_n;

    if (lid < half_inner) {
        s_re[lid] = buf_re[base + lid];
        s_im[lid] = buf_im[base + lid];
        s_re[lid + half_inner] = buf_re[base + lid + half_inner];
        s_im[lid + half_inner] = buf_im[base + lid + half_inner];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint h = half_inner; h >= 1u; h >>= 1u) {
        if (lid < half_inner) {
            uint j = lid & (h - 1u);
            uint i0 = (lid << 1) - j;
            uint i1 = i0 + h;

            float ar = s_re[i0], ai = s_im[i0];
            float br = s_re[i1], bi = s_im[i1];

            float sr = ar + br, si = ai + bi;
            float dr = ar - br, di = ai - bi;

            uint tw_idx = h + j;
            float wr = tw[2u * tw_idx];
            float wi = tw[2u * tw_idx + 1u];

            s_re[i0] = sr;
            s_im[i0] = si;
            s_re[i1] = dr * wr - di * wi;
            s_im[i1] = dr * wi + di * wr;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid < half_inner) {
        float r0 = s_re[lid], i0 = s_im[lid];
        float r1 = s_re[lid + half_inner], i1 = s_im[lid + half_inner];
        buf_re[base + lid] = r0 * r0 + i0 * i0;
        buf_re[base + lid + half_inner] = r1 * r1 + i1 * i1;
    }
}

__kernel void k_reduce_power_segments(
    __global const float* pwr,
    __global float2* out_tot,
    __global float2* out_wf,
    uint nfft,
    uint log2_n,
    uint num_blocks,
    uint bpr,
    uint sub_init,
    uint sub_segs
) {
    uint k = (uint)get_global_id(0);
    if (k >= nfft) return;

    uint br = bitrev32(k) >> (32u - log2_n);

    float tot_s = 0.0f;
    float tot_c = 0.0f;
    float seg_s = 0.0f;
    float seg_c = 0.0f;
    uint cur_seg = 0u;
    uint seg_rem = (bpr > 0u) ? (bpr - sub_init) : 0u;

    ulong idx = (ulong)br;
    ulong stride = (ulong)nfft;

    for (uint b = 0u; b < num_blocks; ++b) {
        float val = pwr[idx];
        idx += stride;

        float t = tot_s + val;
        if (fabs(tot_s) >= fabs(val)) {
            tot_c += (tot_s - t) + val;
        } else {
            tot_c += (val - t) + tot_s;
        }
        tot_s = t;

        if (bpr > 0u) {
            float st = seg_s + val;
            if (fabs(seg_s) >= fabs(val)) {
                seg_c += (seg_s - st) + val;
            } else {
                seg_c += (val - st) + seg_s;
            }
            seg_s = st;

            seg_rem -= 1u;
            if (seg_rem == 0u) {
                out_wf[(ulong)cur_seg * stride + (ulong)k] = (float2)(seg_s, seg_c);
                cur_seg += 1u;
                seg_s = 0.0f;
                seg_c = 0.0f;
                seg_rem = bpr;
            }
        }
    }

    out_tot[k] = (float2)(tot_s, tot_c);
    if (bpr > 0u && cur_seg < sub_segs) {
        out_wf[(ulong)cur_seg * stride + (ulong)k] = (float2)(seg_s, seg_c);
    }
}

__kernel void k_wf_downsample_db(
    __global const float* src_pwr,
    __global float* dst_db,
    uint src_rows,
    uint src_cols,
    uint out_w,
    uint out_h,
    float db_offset
) {
    uint c = (uint)get_global_id(0);
    uint r = (uint)get_global_id(1);
    if (c >= out_w || r >= out_h) return;

    uint r0 = (uint)(((ulong)r * (ulong)src_rows) / (ulong)out_h);
    uint r1 = (uint)(((ulong)(r + 1u) * (ulong)src_rows) / (ulong)out_h);
    if (r1 <= r0) r1 = r0 + 1u;
    if (r1 > src_rows) r1 = src_rows;

    uint c0 = (uint)(((ulong)c * (ulong)src_cols) / (ulong)out_w);
    uint c1 = (uint)(((ulong)(c + 1u) * (ulong)src_cols) / (ulong)out_w);
    if (c1 <= c0) c1 = c0 + 1u;
    if (c1 > src_cols) c1 = src_cols;

    float peak = 0.0f;
    for (uint sr = r0; sr < r1; ++sr) {
        ulong row_base = (ulong)sr * (ulong)src_cols;
        for (uint sc = c0; sc < c1; ++sc) {
            float v = src_pwr[row_base + (ulong)sc];
            if (v > peak) peak = v;
        }
    }

    float db = -120.0f;
    if (peak > 0.0f) {
        db = 10.0f * log10(peak) + db_offset;
        if (db < -120.0f) db = -120.0f;
    }
    dst_db[(ulong)r * (ulong)out_w + (ulong)c] = db;
}
)CL";

class OpenClComputeBackend final : public IGpuComputeBackend {
public:
    OpenClComputeBackend() = default;
    ~OpenClComputeBackend() override { cleanup(); }

    bool init(bool allow_cpu_fallback, std::string& probe_log) {
#ifdef _WIN32
        bool crashed = false;
        lib_ = seh_load_opencl_dll(crashed);
        if (crashed) {
            probe_log += "OpenCL: OpenCL.dll triggered an SEH exception during LoadLibraryW; skipping.\n";
            return false;
        }
        if (!lib_) {
            probe_log += "OpenCL: OpenCL.dll not found.\n";
            return false;
        }
        auto load_sym = [&](const char* name) -> void* {
            return reinterpret_cast<void*>(GetProcAddress(lib_, name));
        };
#else
        if (!allow_cpu_fallback && !std::getenv("OPENCL_VENDOR_PATH")) {
            std::error_code ec;
            const std::filesystem::path vendor_dir("/etc/OpenCL/vendors");
            if (std::filesystem::exists(vendor_dir, ec) && std::filesystem::is_directory(vendor_dir, ec)) {
                bool saw_icd = false;
                bool saw_non_pocl = false;
                for (const auto& entry : std::filesystem::directory_iterator(vendor_dir, ec)) {
                    std::string fn = entry.path().filename().string();
                    std::transform(fn.begin(), fn.end(), fn.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                    if (fn.size() >= 4 && fn.compare(fn.size() - 4, 4, ".icd") == 0) {
                        saw_icd = true;
                        if (fn.find("pocl") == std::string::npos) {
                            saw_non_pocl = true;
                            break;
                        }
                    }
                }
                if (saw_icd && !saw_non_pocl) {
                    probe_log += "OpenCL: only CPU-only PoCL ICD present; skipping in GPU-only mode.\n";
                    return false;
                }
            }
        }
        lib_ = dlopen("libOpenCL.so.1", RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
        if (!lib_) {
            lib_ = dlopen("libOpenCL.so", RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
        }
        if (!lib_) {
            probe_log += "OpenCL: libOpenCL.so.1 not found.\n";
            return false;
        }
        auto load_sym = [&](const char* name) -> void* {
            return dlsym(lib_, name);
        };
#endif

        cl_.clGetPlatformIDs = reinterpret_cast<PFN_clGetPlatformIDs>(load_sym("clGetPlatformIDs"));
        cl_.clGetPlatformInfo = reinterpret_cast<PFN_clGetPlatformInfo>(load_sym("clGetPlatformInfo"));
        cl_.clGetDeviceIDs = reinterpret_cast<PFN_clGetDeviceIDs>(load_sym("clGetDeviceIDs"));
        cl_.clGetDeviceInfo = reinterpret_cast<PFN_clGetDeviceInfo>(load_sym("clGetDeviceInfo"));
        cl_.clCreateContext = reinterpret_cast<PFN_clCreateContext>(load_sym("clCreateContext"));
        cl_.clReleaseContext = reinterpret_cast<PFN_clReleaseContext>(load_sym("clReleaseContext"));
        cl_.clCreateCommandQueue = reinterpret_cast<PFN_clCreateCommandQueue>(load_sym("clCreateCommandQueue"));
        cl_.clReleaseCommandQueue = reinterpret_cast<PFN_clReleaseCommandQueue>(load_sym("clReleaseCommandQueue"));
        cl_.clCreateBuffer = reinterpret_cast<PFN_clCreateBuffer>(load_sym("clCreateBuffer"));
        cl_.clReleaseMemObject = reinterpret_cast<PFN_clReleaseMemObject>(load_sym("clReleaseMemObject"));
        cl_.clEnqueueWriteBuffer = reinterpret_cast<PFN_clEnqueueWriteBuffer>(load_sym("clEnqueueWriteBuffer"));
        cl_.clEnqueueReadBuffer = reinterpret_cast<PFN_clEnqueueReadBuffer>(load_sym("clEnqueueReadBuffer"));
        cl_.clCreateProgramWithSource = reinterpret_cast<PFN_clCreateProgramWithSource>(load_sym("clCreateProgramWithSource"));
        cl_.clBuildProgram = reinterpret_cast<PFN_clBuildProgram>(load_sym("clBuildProgram"));
        cl_.clGetProgramBuildInfo = reinterpret_cast<PFN_clGetProgramBuildInfo>(load_sym("clGetProgramBuildInfo"));
        cl_.clReleaseProgram = reinterpret_cast<PFN_clReleaseProgram>(load_sym("clReleaseProgram"));
        cl_.clCreateKernel = reinterpret_cast<PFN_clCreateKernel>(load_sym("clCreateKernel"));
        cl_.clReleaseKernel = reinterpret_cast<PFN_clReleaseKernel>(load_sym("clReleaseKernel"));
        cl_.clSetKernelArg = reinterpret_cast<PFN_clSetKernelArg>(load_sym("clSetKernelArg"));
        cl_.clEnqueueNDRangeKernel = reinterpret_cast<PFN_clEnqueueNDRangeKernel>(load_sym("clEnqueueNDRangeKernel"));
        cl_.clFinish = reinterpret_cast<PFN_clFinish>(load_sym("clFinish"));

        if (!cl_.all_required_loaded()) {
            probe_log += "OpenCL: missing required OpenCL 1.2 symbols in ICD loader.\n";
            cleanup();
            return false;
        }

        cl_uint num_platforms = 0;
        cl_int err = CL_SUCCESS;
#ifdef _WIN32
        err = seh_get_platform_ids(cl_.clGetPlatformIDs, 0, nullptr, &num_platforms, crashed);
        if (crashed) {
            probe_log += "OpenCL: clGetPlatformIDs triggered an SEH exception (corrupt ICD); skipping.\n";
            cleanup();
            return false;
        }
#else
        err = cl_.clGetPlatformIDs(0, nullptr, &num_platforms);
#endif
        if (err != CL_SUCCESS || num_platforms == 0) {
            probe_log += "OpenCL: no platforms available (err=" + std::to_string(err) + ").\n";
            cleanup();
            return false;
        }

        std::vector<cl_platform_id> platforms(num_platforms);
#ifdef _WIN32
        err = seh_get_platform_ids(cl_.clGetPlatformIDs, num_platforms, platforms.data(), nullptr, crashed);
        if (crashed || err != CL_SUCCESS) {
            probe_log += "OpenCL: failed to enumerate platforms.\n";
            cleanup();
            return false;
        }
#else
        if (cl_.clGetPlatformIDs(num_platforms, platforms.data(), nullptr) != CL_SUCCESS) {
            probe_log += "OpenCL: failed to enumerate platforms.\n";
            cleanup();
            return false;
        }
#endif

        struct Candidate {
            cl_platform_id platform = nullptr;
            cl_device_id device = nullptr;
            bool is_gpu = false;
            bool is_discrete = false;
            uint64_t global_mem = 0;
            uint32_t compute_units = 0;
            std::string dev_name;
            std::string plat_name;
            std::string driver_ver;
        };

        auto scan_type = [&](cl_device_type dtype, bool expect_gpu) -> std::vector<Candidate> {
            std::vector<Candidate> out;
            for (cl_platform_id p : platforms) {
                std::string pname = query_platform_string(cl_, p, CL_PLATFORM_NAME);
                cl_uint num_devs = 0;
                if (cl_.clGetDeviceIDs(p, dtype, 0, nullptr, &num_devs) != CL_SUCCESS || num_devs == 0) {
                    continue;
                }
                std::vector<cl_device_id> devs(num_devs);
                if (cl_.clGetDeviceIDs(p, dtype, num_devs, devs.data(), nullptr) != CL_SUCCESS) {
                    continue;
                }
                for (cl_device_id d : devs) {
                    cl_bool avail = CL_FALSE;
                    cl_bool comp_avail = CL_FALSE;
                    size_t max_wg = 0;
                    cl_ulong local_mem = 0;
                    cl_ulong global_mem = 0;
                    cl_uint cu = 0;
                    cl_bool unified = CL_TRUE;

                    cl_.clGetDeviceInfo(d, CL_DEVICE_AVAILABLE, sizeof(avail), &avail, nullptr);
                    cl_.clGetDeviceInfo(d, CL_DEVICE_COMPILER_AVAILABLE, sizeof(comp_avail), &comp_avail, nullptr);
                    cl_.clGetDeviceInfo(d, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(max_wg), &max_wg, nullptr);
                    cl_.clGetDeviceInfo(d, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(local_mem), &local_mem, nullptr);
                    cl_.clGetDeviceInfo(d, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(global_mem), &global_mem, nullptr);
                    cl_.clGetDeviceInfo(d, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, nullptr);
                    cl_.clGetDeviceInfo(d, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(unified), &unified, nullptr);

                    std::string dname = query_device_string(cl_, d, CL_DEVICE_NAME);
                    std::string dver = query_device_string(cl_, d, CL_DRIVER_VERSION);

                    if (!avail || !comp_avail || max_wg < kWorkGroupSize || local_mem < 4096) {
                        probe_log += "OpenCL: skipping '" + dname + "' (avail=" + std::to_string(avail) +
                                     ", compiler=" + std::to_string(comp_avail) +
                                     ", max_wg=" + std::to_string(max_wg) +
                                     ", local_mem=" + std::to_string(local_mem) + ").\n";
                        continue;
                    }

                    Candidate c;
                    c.platform = p;
                    c.device = d;
                    c.is_gpu = expect_gpu;
                    c.is_discrete = expect_gpu && (unified == CL_FALSE);
                    c.global_mem = static_cast<uint64_t>(global_mem);
                    c.compute_units = static_cast<uint32_t>(cu);
                    c.dev_name = dname.empty() ? "OpenCL Device" : dname;
                    c.plat_name = pname;
                    c.driver_ver = dver;
                    out.push_back(std::move(c));
                }
            }
            std::sort(out.begin(), out.end(), [](const Candidate& a, const Candidate& b) {
                if (a.is_discrete != b.is_discrete) return a.is_discrete > b.is_discrete;
                if (a.global_mem != b.global_mem) return a.global_mem > b.global_mem;
                return a.compute_units > b.compute_units;
            });
            return out;
        };

        std::vector<Candidate> candidates = scan_type(CL_DEVICE_TYPE_GPU, true);
        if (candidates.empty() && allow_cpu_fallback) {
            candidates = scan_type(CL_DEVICE_TYPE_CPU, false);
        }

        if (candidates.empty()) {
            probe_log += allow_cpu_fallback
                ? "OpenCL: no compatible GPU or CPU OpenCL devices found.\n"
                : "OpenCL: no compatible GPU devices found (CPU fallback disabled).\n";
            cleanup();
            return false;
        }

        for (const Candidate& cand : candidates) {
            if (try_init_device(cand, probe_log)) {
                return true;
            }
            release_cl_objects();
        }

        cleanup();
        return false;
    }

    GpuBackendType type() const override { return GpuBackendType::OpenCL; }
    GpuDeviceInfo device_info() const override { return info_; }
    bool is_ready() const override { return ready_; }

    bool prepare_fft(int nfft, const float* window_coeffs) override {
        if (!ready_ || !window_coeffs || !GpuComputeEngine::supports_fft_size(nfft)) {
            return false;
        }

        std::vector<float> tw;
        GpuComputeEngine::build_dif_twiddles(nfft, tw);

        const size_t win_bytes = static_cast<size_t>(nfft) * sizeof(float);
        const size_t tw_bytes = tw.size() * sizeof(float);

        if (d_win_) { cl_.clReleaseMemObject(d_win_); d_win_ = nullptr; }
        if (d_tw_) { cl_.clReleaseMemObject(d_tw_); d_tw_ = nullptr; }

        cl_int err = CL_SUCCESS;
        d_win_ = cl_.clCreateBuffer(ctx_, CL_MEM_READ_ONLY, win_bytes, nullptr, &err);
        if (err != CL_SUCCESS || !d_win_) return false;
        d_tw_ = cl_.clCreateBuffer(ctx_, CL_MEM_READ_ONLY, tw_bytes, nullptr, &err);
        if (err != CL_SUCCESS || !d_tw_) return false;

        if (cl_.clEnqueueWriteBuffer(queue_, d_win_, CL_TRUE, 0, win_bytes, window_coeffs, 0, nullptr, nullptr) != CL_SUCCESS) {
            return false;
        }
        if (cl_.clEnqueueWriteBuffer(queue_, d_tw_, CL_TRUE, 0, tw_bytes, tw.data(), 0, nullptr, nullptr) != CL_SUCCESS) {
            return false;
        }

        prepared_nfft_ = nfft;
        return true;
    }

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
    ) override {
        if (!ready_ || !raw_cs16_iq || nfft != prepared_nfft_ || num_blocks <= 0 || hop_samples <= 0 || init_wf_row_blocks < 0) {
            return false;
        }
        const size_t needed_samples = static_cast<size_t>(num_blocks - 1) * static_cast<size_t>(hop_samples) + static_cast<size_t>(nfft);
        if (needed_samples > num_complex_samples) {
            return false;
        }

        const int total_wf_segs = (blocks_per_wf_row > 0)
            ? ((init_wf_row_blocks + num_blocks - 1) / blocks_per_wf_row + 1)
            : 0;
        const int base_seg = (blocks_per_wf_row > 0) ? (init_wf_row_blocks / blocks_per_wf_row) : 0;
        const int local_init = (blocks_per_wf_row > 0) ? (init_wf_row_blocks % blocks_per_wf_row) : 0;
        const int local_segs = (blocks_per_wf_row > 0)
            ? ((local_init + num_blocks - 1) / blocks_per_wf_row + 1)
            : 0;

        const size_t total_elems = static_cast<size_t>(num_blocks) * static_cast<size_t>(nfft);
        const size_t raw_bytes = needed_samples * 2 * sizeof(int16_t);
        const size_t complex_plane_bytes = total_elems * sizeof(float);
        const size_t tot_bytes = static_cast<size_t>(nfft) * 2 * sizeof(float);
        const size_t wf_bytes = static_cast<size_t>(std::max(1, local_segs)) * static_cast<size_t>(nfft) * 2 * sizeof(float);

        if (!ensure_buffer(d_raw_iq_, cap_raw_bytes_, raw_bytes, CL_MEM_READ_ONLY)) return false;
        if (!ensure_buffer(d_buf_re_, cap_plane_bytes_, complex_plane_bytes, CL_MEM_READ_WRITE)) return false;
        if (!ensure_buffer(d_buf_im_, cap_plane_im_bytes_, complex_plane_bytes, CL_MEM_READ_WRITE)) return false;
        if (!ensure_buffer(d_out_tot_, cap_tot_bytes_, tot_bytes, CL_MEM_WRITE_ONLY)) return false;
        if (!ensure_buffer(d_out_wf_, cap_wf_bytes_, wf_bytes, CL_MEM_WRITE_ONLY)) return false;

        if (cl_.clEnqueueWriteBuffer(queue_, d_raw_iq_, CL_FALSE, 0, raw_bytes, raw_cs16_iq, 0, nullptr, nullptr) != CL_SUCCESS) {
            return false;
        }

        const cl_uint u_total_elems = static_cast<cl_uint>(total_elems);
        const cl_uint u_log2_n = static_cast<cl_uint>(ilog2_pow2(nfft));
        const cl_uint u_mask = static_cast<cl_uint>(nfft - 1);
        const cl_uint u_hop = static_cast<cl_uint>(hop_samples);

        // 1. Unpack CS16 & window
        {
            cl_int e = CL_SUCCESS;
            e |= cl_.clSetKernelArg(k_unpack_, 0, sizeof(cl_mem), &d_raw_iq_);
            e |= cl_.clSetKernelArg(k_unpack_, 1, sizeof(cl_mem), &d_win_);
            e |= cl_.clSetKernelArg(k_unpack_, 2, sizeof(cl_mem), &d_buf_re_);
            e |= cl_.clSetKernelArg(k_unpack_, 3, sizeof(cl_mem), &d_buf_im_);
            e |= cl_.clSetKernelArg(k_unpack_, 4, sizeof(cl_uint), &u_total_elems);
            e |= cl_.clSetKernelArg(k_unpack_, 5, sizeof(cl_uint), &u_log2_n);
            e |= cl_.clSetKernelArg(k_unpack_, 6, sizeof(cl_uint), &u_mask);
            e |= cl_.clSetKernelArg(k_unpack_, 7, sizeof(cl_uint), &u_hop);
            if (e != CL_SUCCESS) return false;
            size_t lws = kWorkGroupSize;
            size_t gws = round_up_wg(total_elems, lws);
            if (cl_.clEnqueueNDRangeKernel(queue_, k_unpack_, 1, nullptr, &gws, &lws, 0, nullptr, nullptr) != CL_SUCCESS) {
                return false;
            }
        }

        // 2. Outer DIF Radix-4 and optional Radix-2 stages down to inner_n <= 512
        const int inner_n = std::min(nfft, 512);
        int span = nfft;
        while (span >= inner_n * 4) {
            const cl_uint quarter = static_cast<cl_uint>(span / 4);
            const cl_uint total_butts = static_cast<cl_uint>(total_elems / 4);
            cl_int e = CL_SUCCESS;
            e |= cl_.clSetKernelArg(k_r4_, 0, sizeof(cl_mem), &d_buf_re_);
            e |= cl_.clSetKernelArg(k_r4_, 1, sizeof(cl_mem), &d_buf_im_);
            e |= cl_.clSetKernelArg(k_r4_, 2, sizeof(cl_mem), &d_tw_);
            e |= cl_.clSetKernelArg(k_r4_, 3, sizeof(cl_uint), &quarter);
            e |= cl_.clSetKernelArg(k_r4_, 4, sizeof(cl_uint), &total_butts);
            if (e != CL_SUCCESS) return false;
            size_t lws = kWorkGroupSize;
            size_t gws = round_up_wg(static_cast<size_t>(total_butts), lws);
            if (cl_.clEnqueueNDRangeKernel(queue_, k_r4_, 1, nullptr, &gws, &lws, 0, nullptr, nullptr) != CL_SUCCESS) {
                return false;
            }
            span /= 4;
        }

        if (span == inner_n * 2) {
            const cl_uint half_span = static_cast<cl_uint>(span / 2);
            const cl_uint total_butts = static_cast<cl_uint>(total_elems / 2);
            cl_int e = CL_SUCCESS;
            e |= cl_.clSetKernelArg(k_r2_, 0, sizeof(cl_mem), &d_buf_re_);
            e |= cl_.clSetKernelArg(k_r2_, 1, sizeof(cl_mem), &d_buf_im_);
            e |= cl_.clSetKernelArg(k_r2_, 2, sizeof(cl_mem), &d_tw_);
            e |= cl_.clSetKernelArg(k_r2_, 3, sizeof(cl_uint), &half_span);
            e |= cl_.clSetKernelArg(k_r2_, 4, sizeof(cl_uint), &total_butts);
            if (e != CL_SUCCESS) return false;
            size_t lws = kWorkGroupSize;
            size_t gws = round_up_wg(static_cast<size_t>(total_butts), lws);
            if (cl_.clEnqueueNDRangeKernel(queue_, k_r2_, 1, nullptr, &gws, &lws, 0, nullptr, nullptr) != CL_SUCCESS) {
                return false;
            }
        }

        // 3. Inner shared-memory tile (<= 512) + |X|^2 written to buf_re
        {
            const cl_uint u_inner_n = static_cast<cl_uint>(inner_n);
            const cl_uint total_tiles = static_cast<cl_uint>(total_elems / static_cast<size_t>(inner_n));
            cl_int e = CL_SUCCESS;
            e |= cl_.clSetKernelArg(k_inner_, 0, sizeof(cl_mem), &d_buf_re_);
            e |= cl_.clSetKernelArg(k_inner_, 1, sizeof(cl_mem), &d_buf_im_);
            e |= cl_.clSetKernelArg(k_inner_, 2, sizeof(cl_mem), &d_tw_);
            e |= cl_.clSetKernelArg(k_inner_, 3, sizeof(cl_uint), &u_inner_n);
            e |= cl_.clSetKernelArg(k_inner_, 4, sizeof(cl_uint), &total_tiles);
            if (e != CL_SUCCESS) return false;
            size_t lws = kWorkGroupSize;
            size_t gws = static_cast<size_t>(total_tiles) * lws;
            if (cl_.clEnqueueNDRangeKernel(queue_, k_inner_, 1, nullptr, &gws, &lws, 0, nullptr, nullptr) != CL_SUCCESS) {
                return false;
            }
        }

        // 4. Neumaier reduction + bit-reversal unscrambling into natural bin order
        {
            const cl_uint u_nfft = static_cast<cl_uint>(nfft);
            const cl_uint u_blocks = static_cast<cl_uint>(num_blocks);
            const cl_uint u_bpr = static_cast<cl_uint>(std::max(0, blocks_per_wf_row));
            const cl_uint u_init = static_cast<cl_uint>(local_init);
            const cl_uint u_segs = static_cast<cl_uint>(local_segs);
            cl_int e = CL_SUCCESS;
            e |= cl_.clSetKernelArg(k_reduce_, 0, sizeof(cl_mem), &d_buf_re_);
            e |= cl_.clSetKernelArg(k_reduce_, 1, sizeof(cl_mem), &d_out_tot_);
            e |= cl_.clSetKernelArg(k_reduce_, 2, sizeof(cl_mem), &d_out_wf_);
            e |= cl_.clSetKernelArg(k_reduce_, 3, sizeof(cl_uint), &u_nfft);
            e |= cl_.clSetKernelArg(k_reduce_, 4, sizeof(cl_uint), &u_log2_n);
            e |= cl_.clSetKernelArg(k_reduce_, 5, sizeof(cl_uint), &u_blocks);
            e |= cl_.clSetKernelArg(k_reduce_, 6, sizeof(cl_uint), &u_bpr);
            e |= cl_.clSetKernelArg(k_reduce_, 7, sizeof(cl_uint), &u_init);
            e |= cl_.clSetKernelArg(k_reduce_, 8, sizeof(cl_uint), &u_segs);
            if (e != CL_SUCCESS) return false;
            size_t lws = std::min<size_t>(kWorkGroupSize, static_cast<size_t>(nfft));
            size_t gws = round_up_wg(static_cast<size_t>(nfft), lws);
            if (cl_.clEnqueueNDRangeKernel(queue_, k_reduce_, 1, nullptr, &gws, &lws, 0, nullptr, nullptr) != CL_SUCCESS) {
                return false;
            }
        }

        host_tot_f2_.resize(static_cast<size_t>(nfft) * 2);
        if (cl_.clEnqueueReadBuffer(queue_, d_out_tot_, CL_TRUE, 0, tot_bytes, host_tot_f2_.data(), 0, nullptr, nullptr) != CL_SUCCESS) {
            return false;
        }

        out_chunk_total.resize(static_cast<size_t>(nfft));
        for (int k = 0; k < nfft; ++k) {
            out_chunk_total[k] = static_cast<double>(host_tot_f2_[2 * k]) + static_cast<double>(host_tot_f2_[2 * k + 1]);
        }

        if (total_wf_segs > 0) {
            const size_t read_wf_bytes = static_cast<size_t>(local_segs) * static_cast<size_t>(nfft) * 2 * sizeof(float);
            host_wf_f2_.resize(static_cast<size_t>(local_segs) * static_cast<size_t>(nfft) * 2);
            if (cl_.clEnqueueReadBuffer(queue_, d_out_wf_, CL_TRUE, 0, read_wf_bytes, host_wf_f2_.data(), 0, nullptr, nullptr) != CL_SUCCESS) {
                return false;
            }
            out_wf_segments.assign(static_cast<size_t>(total_wf_segs) * static_cast<size_t>(nfft), 0.0);
            for (int s = 0; s < local_segs; ++s) {
                const size_t dst_off = static_cast<size_t>(base_seg + s) * static_cast<size_t>(nfft);
                const size_t src_off = static_cast<size_t>(s) * static_cast<size_t>(nfft);
                for (int k = 0; k < nfft; ++k) {
                    out_wf_segments[dst_off + k] =
                        static_cast<double>(host_wf_f2_[2 * (src_off + k)]) +
                        static_cast<double>(host_wf_f2_[2 * (src_off + k) + 1]);
                }
            }
        } else {
            out_wf_segments.clear();
        }

        return true;
    }

    bool compute_waterfall_downsample_db(
        const float* src_power,
        int src_rows,
        int src_cols,
        int out_w,
        int out_h,
        double inv_ref_power,
        std::vector<float>& out_rel_db
    ) override {
        if (!ready_ || !src_power || src_rows <= 0 || src_cols <= 0 || out_w <= 0 || out_h <= 0 ||
            !std::isfinite(inv_ref_power) || inv_ref_power <= 0.0) {
            return false;
        }

        const size_t src_bytes = static_cast<size_t>(src_rows) * static_cast<size_t>(src_cols) * sizeof(float);
        const size_t dst_count = static_cast<size_t>(out_w) * static_cast<size_t>(out_h);
        const size_t dst_bytes = dst_count * sizeof(float);

        if (!ensure_buffer(d_wf_src_, cap_wf_src_bytes_, src_bytes, CL_MEM_READ_ONLY)) return false;
        if (!ensure_buffer(d_wf_dst_, cap_wf_dst_bytes_, dst_bytes, CL_MEM_WRITE_ONLY)) return false;

        if (cl_.clEnqueueWriteBuffer(queue_, d_wf_src_, CL_FALSE, 0, src_bytes, src_power, 0, nullptr, nullptr) != CL_SUCCESS) {
            return false;
        }

        const cl_uint u_sr = static_cast<cl_uint>(src_rows);
        const cl_uint u_sc = static_cast<cl_uint>(src_cols);
        const cl_uint u_ow = static_cast<cl_uint>(out_w);
        const cl_uint u_oh = static_cast<cl_uint>(out_h);
        const float db_offset = static_cast<float>(10.0 * std::log10(inv_ref_power));

        cl_int e = CL_SUCCESS;
        e |= cl_.clSetKernelArg(k_wf_ds_, 0, sizeof(cl_mem), &d_wf_src_);
        e |= cl_.clSetKernelArg(k_wf_ds_, 1, sizeof(cl_mem), &d_wf_dst_);
        e |= cl_.clSetKernelArg(k_wf_ds_, 2, sizeof(cl_uint), &u_sr);
        e |= cl_.clSetKernelArg(k_wf_ds_, 3, sizeof(cl_uint), &u_sc);
        e |= cl_.clSetKernelArg(k_wf_ds_, 4, sizeof(cl_uint), &u_ow);
        e |= cl_.clSetKernelArg(k_wf_ds_, 5, sizeof(cl_uint), &u_oh);
        e |= cl_.clSetKernelArg(k_wf_ds_, 6, sizeof(float), &db_offset);
        if (e != CL_SUCCESS) return false;

        const size_t lws[2] = { 16, 16 };
        const size_t gws[2] = { round_up_wg(static_cast<size_t>(out_w), 16), round_up_wg(static_cast<size_t>(out_h), 16) };
        if (cl_.clEnqueueNDRangeKernel(queue_, k_wf_ds_, 2, nullptr, gws, lws, 0, nullptr, nullptr) != CL_SUCCESS) {
            return false;
        }

        out_rel_db.resize(dst_count);
        if (cl_.clEnqueueReadBuffer(queue_, d_wf_dst_, CL_TRUE, 0, dst_bytes, out_rel_db.data(), 0, nullptr, nullptr) != CL_SUCCESS) {
            return false;
        }
        return true;
    }

private:
    template <typename CandidateT>
    bool try_init_device(const CandidateT& cand, std::string& probe_log) {
        cl_int err = CL_SUCCESS;
        ctx_ = cl_.clCreateContext(nullptr, 1, &cand.device, nullptr, nullptr, &err);
        if (err != CL_SUCCESS || !ctx_) {
            probe_log += "OpenCL: clCreateContext failed for '" + cand.dev_name + "' (err=" + std::to_string(err) + ").\n";
            return false;
        }

        queue_ = cl_.clCreateCommandQueue(ctx_, cand.device, 0, &err);
        if (err != CL_SUCCESS || !queue_) {
            probe_log += "OpenCL: clCreateCommandQueue failed for '" + cand.dev_name + "' (err=" + std::to_string(err) + ").\n";
            return false;
        }

        const char* src_ptr = kOpenClKernelSource;
        const size_t src_len = std::strlen(kOpenClKernelSource);
        prog_ = cl_.clCreateProgramWithSource(ctx_, 1, &src_ptr, &src_len, &err);
        if (err != CL_SUCCESS || !prog_) {
            probe_log += "OpenCL: clCreateProgramWithSource failed (err=" + std::to_string(err) + ").\n";
            return false;
        }

        // Compile strictly without -cl-fast-relaxed-math so Neumaier summation stays IEEE-754 exact.
        err = cl_.clBuildProgram(prog_, 1, &cand.device, "", nullptr, nullptr);
        if (err != CL_SUCCESS) {
            size_t log_sz = 0;
            cl_.clGetProgramBuildInfo(prog_, cand.device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_sz);
            std::string build_log(log_sz, '\0');
            if (log_sz > 0) {
                cl_.clGetProgramBuildInfo(prog_, cand.device, CL_PROGRAM_BUILD_LOG, log_sz, build_log.data(), nullptr);
            }
            probe_log += "OpenCL: clBuildProgram failed for '" + cand.dev_name + "' (err=" + std::to_string(err) + "): " + build_log + "\n";
            return false;
        }

        k_unpack_ = cl_.clCreateKernel(prog_, "k_unpack_window_cs16", &err);
        if (err != CL_SUCCESS || !k_unpack_) return false;
        k_r4_ = cl_.clCreateKernel(prog_, "k_dif_r4", &err);
        if (err != CL_SUCCESS || !k_r4_) return false;
        k_r2_ = cl_.clCreateKernel(prog_, "k_dif_r2", &err);
        if (err != CL_SUCCESS || !k_r2_) return false;
        k_inner_ = cl_.clCreateKernel(prog_, "k_dif_inner512_power", &err);
        if (err != CL_SUCCESS || !k_inner_) return false;
        k_reduce_ = cl_.clCreateKernel(prog_, "k_reduce_power_segments", &err);
        if (err != CL_SUCCESS || !k_reduce_) return false;
        k_wf_ds_ = cl_.clCreateKernel(prog_, "k_wf_downsample_db", &err);
        if (err != CL_SUCCESS || !k_wf_ds_) return false;

        info_.backend = GpuBackendType::OpenCL;
        info_.backend_name = cand.is_gpu ? "OpenCL GPU" : "OpenCL CPU";
        info_.short_badge = cand.is_gpu ? "OpenCL" : "OCL-CPU";
        info_.device_name = cand.dev_name;
        info_.driver_info = cand.plat_name + (cand.driver_ver.empty() ? "" : (" (" + cand.driver_ver + ")"));
        info_.dedicated_vram_bytes = cand.global_mem;
        info_.is_gpu = cand.is_gpu;
        info_.is_software_emulated = !cand.is_gpu;
        info_.is_verified = false;

        probe_log += "OpenCL: initialized '" + info_.device_name + "' on platform '" + cand.plat_name +
                     "' (" + (cand.is_gpu ? (cand.is_discrete ? "discrete GPU" : "integrated GPU") : "CPU/PoCL") +
                     ", " + std::to_string(cand.compute_units) + " CUs).\n";
        ready_ = true;
        return true;
    }

    bool ensure_buffer(cl_mem& buf, size_t& cap_bytes, size_t req_bytes, cl_mem_flags flags) {
        if (buf && cap_bytes >= req_bytes) return true;
        if (buf) {
            cl_.clReleaseMemObject(buf);
            buf = nullptr;
            cap_bytes = 0;
        }
        const size_t alloc_bytes = std::max<size_t>(req_bytes, 64);
        cl_int err = CL_SUCCESS;
        buf = cl_.clCreateBuffer(ctx_, flags, alloc_bytes, nullptr, &err);
        if (err != CL_SUCCESS || !buf) return false;
        cap_bytes = alloc_bytes;
        return true;
    }

    void release_cl_objects() {
        auto rel_mem = [&](cl_mem& m) { if (m) { cl_.clReleaseMemObject(m); m = nullptr; } };
        auto rel_ker = [&](cl_kernel& k) { if (k) { cl_.clReleaseKernel(k); k = nullptr; } };
        rel_mem(d_win_);
        rel_mem(d_tw_);
        rel_mem(d_raw_iq_);
        rel_mem(d_buf_re_);
        rel_mem(d_buf_im_);
        rel_mem(d_out_tot_);
        rel_mem(d_out_wf_);
        rel_mem(d_wf_src_);
        rel_mem(d_wf_dst_);
        cap_raw_bytes_ = cap_plane_bytes_ = cap_plane_im_bytes_ = 0;
        cap_tot_bytes_ = cap_wf_bytes_ = cap_wf_src_bytes_ = cap_wf_dst_bytes_ = 0;
        prepared_nfft_ = 0;

        rel_ker(k_unpack_);
        rel_ker(k_r4_);
        rel_ker(k_r2_);
        rel_ker(k_inner_);
        rel_ker(k_reduce_);
        rel_ker(k_wf_ds_);

        if (prog_) { cl_.clReleaseProgram(prog_); prog_ = nullptr; }
        if (queue_) { cl_.clReleaseCommandQueue(queue_); queue_ = nullptr; }
        if (ctx_) { cl_.clReleaseContext(ctx_); ctx_ = nullptr; }
        ready_ = false;
    }

    void cleanup() {
        release_cl_objects();
        // Keep the OpenCL ICD loader mapped for process lifetime (ocl-icd / vendor ICDs
        // hold process-global platform caches and atexit hooks that orphan or fault if unloaded).
        lib_ = nullptr;
    }

#ifdef _WIN32
    HMODULE lib_ = nullptr;
#else
    void* lib_ = nullptr;
#endif
    OpenCLApi cl_;
    GpuDeviceInfo info_;
    bool ready_ = false;
    int prepared_nfft_ = 0;

    cl_context ctx_ = nullptr;
    cl_command_queue queue_ = nullptr;
    cl_program prog_ = nullptr;
    cl_kernel k_unpack_ = nullptr;
    cl_kernel k_r4_ = nullptr;
    cl_kernel k_r2_ = nullptr;
    cl_kernel k_inner_ = nullptr;
    cl_kernel k_reduce_ = nullptr;
    cl_kernel k_wf_ds_ = nullptr;

    cl_mem d_win_ = nullptr;
    cl_mem d_tw_ = nullptr;
    cl_mem d_raw_iq_ = nullptr;
    cl_mem d_buf_re_ = nullptr;
    cl_mem d_buf_im_ = nullptr;
    cl_mem d_out_tot_ = nullptr;
    cl_mem d_out_wf_ = nullptr;
    cl_mem d_wf_src_ = nullptr;
    cl_mem d_wf_dst_ = nullptr;

    size_t cap_raw_bytes_ = 0;
    size_t cap_plane_bytes_ = 0;
    size_t cap_plane_im_bytes_ = 0;
    size_t cap_tot_bytes_ = 0;
    size_t cap_wf_bytes_ = 0;
    size_t cap_wf_src_bytes_ = 0;
    size_t cap_wf_dst_bytes_ = 0;

    std::vector<float> host_tot_f2_;
    std::vector<float> host_wf_f2_;
};

} // namespace

std::unique_ptr<IGpuComputeBackend> create_opencl_backend(bool allow_cpu_fallback, std::string& probe_log) {
    auto backend = std::make_unique<OpenClComputeBackend>();
    if (!backend->init(allow_cpu_fallback, probe_log)) {
        return nullptr;
    }
    return backend;
}

} // namespace astro
