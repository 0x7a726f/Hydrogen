#include "gpu_compute.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#ifndef _WIN32

namespace astro {

std::unique_ptr<IGpuComputeBackend> create_d3d11_backend(bool allow_warp_software, std::string& probe_log) {
    (void)allow_warp_software;
    probe_log += "D3D11: not available on non-Windows platform.\n";
    return nullptr;
}

} // namespace astro

#else

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d11.h>
#include <dxgi.h>
#include <d3dcompiler.h>

namespace astro {

namespace {

// Local IID_IDXGIFactory1 constant to avoid any hard link dependency on dxguid.lib / dxgi.lib
static const GUID kIID_IDXGIFactory1 = {
    0x770aae78u, 0xf26fu, 0x4dbau, { 0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87 }
};

using PFN_CreateDXGIFactory1 = HRESULT(WINAPI*)(REFIID riid, void** ppFactory);
using PFN_D3D11CreateDevice = HRESULT(WINAPI*)(
    IDXGIAdapter* pAdapter,
    D3D_DRIVER_TYPE DriverType,
    HMODULE Software,
    UINT Flags,
    const D3D_FEATURE_LEVEL* pFeatureLevels,
    UINT FeatureLevels,
    UINT SDKVersion,
    ID3D11Device** ppDevice,
    D3D_FEATURE_LEVEL* pFeatureLevel,
    ID3D11DeviceContext** ppImmediateContext
);
using PFN_D3DCompile = HRESULT(WINAPI*)(
    LPCVOID pSrcData,
    SIZE_T SrcDataSize,
    LPCSTR pSourceName,
    const D3D_SHADER_MACRO* pDefines,
    ID3DInclude* pInclude,
    LPCSTR pEntrypoint,
    LPCSTR pTarget,
    UINT Flags1,
    UINT Flags2,
    ID3DBlob** ppCode,
    ID3DBlob** ppErrorMsgs
);

template <typename T>
static void safe_release(T*& p) {
    if (p) {
        p->Release();
        p = nullptr;
    }
}

template <typename Fn>
static Fn load_proc(HMODULE mod, const char* name) {
    return reinterpret_cast<Fn>(reinterpret_cast<void(*)()>(GetProcAddress(mod, name)));
}

static std::string wide_to_utf8(const wchar_t* wstr) {
    if (!wstr || !wstr[0]) return {};
    int needed = WideCharToMultiByte(CP_UTF8, 0, wstr, -1, nullptr, 0, nullptr, nullptr);
    if (needed <= 1) return {};
    std::string out(static_cast<size_t>(needed - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wstr, -1, out.data(), needed, nullptr, nullptr);
    return out;
}

static int ilog2_pow2(int n) {
    int l = 0;
    while ((1 << l) < n) ++l;
    return l;
}

struct alignas(16) ComputeParamsCB {
    uint32_t u0;
    uint32_t u1;
    uint32_t u2;
    uint32_t u3;
    uint32_t u4;
    uint32_t u5;
    float f0;
    uint32_t pad;
};
static_assert(sizeof(ComputeParamsCB) == 32, "Constant buffer must be 16-byte aligned");

// Individual HLSL cs_5_0 shader sources (one per entry point so register slots never collide in D3DCompile).
// Compiled with D3DCOMPILE_OPTIMIZATION_LEVEL3 | D3DCOMPILE_IEEE_STRICTNESS.
static const char* kHlslUnpack = R"HLSL(
cbuffer Params : register(b0) {
    uint u0; uint u1; uint u2; uint u3; uint u4; uint u5; float f0; uint pad;
};
StructuredBuffer<uint> g_raw_iq : register(t0);
StructuredBuffer<float> g_win : register(t1);
RWStructuredBuffer<float> g_re : register(u0);
RWStructuredBuffer<float> g_im : register(u1);

[numthreads(256, 1, 1)]
void k_unpack_window_cs16(uint3 dtid : SV_DispatchThreadID) {
    uint gid = dtid.x;
    if (gid >= u0) return;

    uint b = gid >> u1;
    uint n = gid & u2;
    uint src = b * u3 + n;

    uint word = g_raw_iq[src];
    int i_val = asint(word << 16) >> 16;
    int q_val = asint(word) >> 16;

    float w = g_win[n];
    g_re[gid] = (float)i_val * w;
    g_im[gid] = (float)q_val * w;
}
)HLSL";

static const char* kHlslDifR4 = R"HLSL(
cbuffer Params : register(b0) {
    uint u0; uint u1; uint u2; uint u3; uint u4; uint u5; float f0; uint pad;
};
StructuredBuffer<float2> g_tw : register(t0);
RWStructuredBuffer<float> g_re : register(u0);
RWStructuredBuffer<float> g_im : register(u1);

[numthreads(256, 1, 1)]
void k_dif_r4(uint3 dtid : SV_DispatchThreadID) {
    uint gid = dtid.x;
    if (gid >= u1) return;

    uint quarter = u0;
    uint j = gid & (quarter - 1u);
    uint i0 = ((gid - j) << 2) + j;
    uint i1 = i0 + quarter;
    uint i2 = i1 + quarter;
    uint i3 = i2 + quarter;

    float ar = g_re[i0], ai = g_im[i0];
    float br = g_re[i1], bi = g_im[i1];
    float cr = g_re[i2], ci = g_im[i2];
    float dr = g_re[i3], di = g_im[i3];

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

    float2 w1 = g_tw[(quarter << 1) + j];
    float2 w2 = g_tw[quarter + j];
    float2 w3 = float2(w1.x * w2.x - w1.y * w2.y, w1.x * w2.y + w1.y * w2.x);

    g_re[i0] = y0r;
    g_im[i0] = y0i;
    g_re[i1] = u1r * w2.x - u1i * w2.y;
    g_im[i1] = u1r * w2.y + u1i * w2.x;
    g_re[i2] = u2r * w1.x - u2i * w1.y;
    g_im[i2] = u2r * w1.y + u2i * w1.x;
    g_re[i3] = u3r * w3.x - u3i * w3.y;
    g_im[i3] = u3r * w3.y + u3i * w3.x;
}
)HLSL";

static const char* kHlslDifR2 = R"HLSL(
cbuffer Params : register(b0) {
    uint u0; uint u1; uint u2; uint u3; uint u4; uint u5; float f0; uint pad;
};
StructuredBuffer<float2> g_tw : register(t0);
RWStructuredBuffer<float> g_re : register(u0);
RWStructuredBuffer<float> g_im : register(u1);

[numthreads(256, 1, 1)]
void k_dif_r2(uint3 dtid : SV_DispatchThreadID) {
    uint gid = dtid.x;
    if (gid >= u1) return;

    uint half_span = u0;
    uint j = gid & (half_span - 1u);
    uint i0 = (gid << 1) - j;
    uint i1 = i0 + half_span;

    float ar = g_re[i0], ai = g_im[i0];
    float br = g_re[i1], bi = g_im[i1];

    float sr = ar + br, si = ai + bi;
    float dr = ar - br, di = ai - bi;

    float2 w = g_tw[half_span + j];

    g_re[i0] = sr;
    g_im[i0] = si;
    g_re[i1] = dr * w.x - di * w.y;
    g_im[i1] = dr * w.y + di * w.x;
}
)HLSL";

static const char* kHlslDifInner = R"HLSL(
cbuffer Params : register(b0) {
    uint u0; uint u1; uint u2; uint u3; uint u4; uint u5; float f0; uint pad;
};
StructuredBuffer<float2> g_tw : register(t0);
RWStructuredBuffer<float> g_re : register(u0);
RWStructuredBuffer<float> g_im : register(u1);

groupshared float s_re[512];
groupshared float s_im[512];

[numthreads(256, 1, 1)]
void k_dif_inner512_power(uint3 group_id : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tile_idx = group_id.y * u2 + group_id.x;
    uint inner_n = u0;
    uint half_inner = inner_n >> 1;
    uint lid = gtid.x;
    uint base = tile_idx * inner_n;
    bool active = (tile_idx < u1) && (lid < half_inner);

    if (active) {
        s_re[lid] = g_re[base + lid];
        s_im[lid] = g_im[base + lid];
        s_re[lid + half_inner] = g_re[base + lid + half_inner];
        s_im[lid + half_inner] = g_im[base + lid + half_inner];
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint h = half_inner; h >= 1u; h >>= 1u) {
        if (active) {
            uint j = lid & (h - 1u);
            uint i0 = (lid << 1) - j;
            uint i1 = i0 + h;

            float ar = s_re[i0], ai = s_im[i0];
            float br = s_re[i1], bi = s_im[i1];

            float sr = ar + br, si = ai + bi;
            float dr = ar - br, di = ai - bi;

            float2 w = g_tw[h + j];

            s_re[i0] = sr;
            s_im[i0] = si;
            s_re[i1] = dr * w.x - di * w.y;
            s_im[i1] = dr * w.y + di * w.x;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (active) {
        float r0 = s_re[lid], i0 = s_im[lid];
        float r1 = s_re[lid + half_inner], i1 = s_im[lid + half_inner];
        g_re[base + lid] = r0 * r0 + i0 * i0;
        g_re[base + lid + half_inner] = r1 * r1 + i1 * i1;
    }
}
)HLSL";

static const char* kHlslReduce = R"HLSL(
cbuffer Params : register(b0) {
    uint u0; uint u1; uint u2; uint u3; uint u4; uint u5; float f0; uint pad;
};
// Binds buf_re as RWStructuredBuffer<float> (u0) to avoid UAV->SRV hazard!
RWStructuredBuffer<float> g_pwr : register(u0);
RWStructuredBuffer<float2> g_out_tot : register(u1);
RWStructuredBuffer<float2> g_out_wf : register(u2);

[numthreads(256, 1, 1)]
void k_reduce_power_segments(uint3 dtid : SV_DispatchThreadID) {
    uint k = dtid.x;
    if (k >= u0) return;

    uint nfft = u0;
    uint log2_n = u1;
    uint num_blocks = u2;
    uint bpr = u3;
    uint sub_init = u4;
    uint sub_segs = u5;

    uint br = reversebits(k) >> (32u - log2_n);

    precise float tot_s = 0.0f;
    precise float tot_c = 0.0f;
    precise float seg_s = 0.0f;
    precise float seg_c = 0.0f;
    uint cur_seg = 0u;
    uint seg_rem = (bpr > 0u) ? (bpr - sub_init) : 0u;

    uint idx = br;
    for (uint b = 0u; b < num_blocks; ++b) {
        precise float val = g_pwr[idx];
        idx += nfft;

        precise float t = tot_s + val;
        if (abs(tot_s) >= abs(val)) {
            precise float diff = tot_s - t;
            tot_c = tot_c + (diff + val);
        } else {
            precise float diff = val - t;
            tot_c = tot_c + (diff + tot_s);
        }
        tot_s = t;

        if (bpr > 0u) {
            precise float st = seg_s + val;
            if (abs(seg_s) >= abs(val)) {
                precise float sdiff = seg_s - st;
                seg_c = seg_c + (sdiff + val);
            } else {
                precise float sdiff = val - st;
                seg_c = seg_c + (sdiff + seg_s);
            }
            seg_s = st;

            seg_rem -= 1u;
            if (seg_rem == 0u) {
                g_out_wf[cur_seg * nfft + k] = float2(seg_s, seg_c);
                cur_seg += 1u;
                seg_s = 0.0f;
                seg_c = 0.0f;
                seg_rem = bpr;
            }
        }
    }

    g_out_tot[k] = float2(tot_s, tot_c);
    if (bpr > 0u && cur_seg < sub_segs) {
        g_out_wf[cur_seg * nfft + k] = float2(seg_s, seg_c);
    }
}
)HLSL";

static const char* kHlslWfDownsample = R"HLSL(
cbuffer Params : register(b0) {
    uint u0; uint u1; uint u2; uint u3; uint u4; uint u5; float f0; uint pad;
};
StructuredBuffer<float> g_wf_src : register(t0);
RWStructuredBuffer<float> g_wf_dst : register(u0);

[numthreads(16, 16, 1)]
void k_wf_downsample_db(uint3 dtid : SV_DispatchThreadID) {
    uint c = dtid.x;
    uint r = dtid.y;
    if (c >= u2 || r >= u3) return;

    uint src_rows = u0;
    uint src_cols = u1;
    uint out_w = u2;
    uint out_h = u3;

    uint rq = src_rows / out_h;
    uint rr = src_rows - rq * out_h;
    uint r0 = r * rq + (r * rr) / out_h;
    uint r1 = (r + 1u) * rq + ((r + 1u) * rr) / out_h;
    if (r1 <= r0) r1 = r0 + 1u;
    if (r1 > src_rows) r1 = src_rows;

    uint cq = src_cols / out_w;
    uint cr = src_cols - cq * out_w;
    uint c0 = c * cq + (c * cr) / out_w;
    uint c1 = (c + 1u) * cq + ((c + 1u) * cr) / out_w;
    if (c1 <= c0) c1 = c0 + 1u;
    if (c1 > src_cols) c1 = src_cols;

    float peak = 0.0f;
    for (uint sr = r0; sr < r1; ++sr) {
        uint row_base = sr * src_cols;
        for (uint sc = c0; sc < c1; ++sc) {
            float v = g_wf_src[row_base + sc];
            if (v > peak) peak = v;
        }
    }

    float db = -120.0f;
    if (peak > 0.0f) {
        db = log2(peak) * 3.0102999566f + f0;
        if (db < -120.0f) db = -120.0f;
    }
    g_wf_dst[r * out_w + c] = db;
}
)HLSL";

struct StructuredGpuBuf {
    ID3D11Buffer* buf = nullptr;
    ID3D11ShaderResourceView* srv = nullptr;
    ID3D11UnorderedAccessView* uav = nullptr;
    size_t capacity_elems = 0;
    uint32_t stride_bytes = 0;

    void release() {
        safe_release(uav);
        safe_release(srv);
        safe_release(buf);
        capacity_elems = 0;
        stride_bytes = 0;
    }
};

struct StagingGpuBuf {
    ID3D11Buffer* buf = nullptr;
    size_t capacity_bytes = 0;

    void release() {
        safe_release(buf);
        capacity_bytes = 0;
    }
};

class D3D11ComputeBackend final : public IGpuComputeBackend {
public:
    D3D11ComputeBackend() = default;
    ~D3D11ComputeBackend() override { cleanup(); }

    bool init(bool allow_warp_software, std::string& probe_log) {
        dll_d3d11_ = LoadLibraryW(L"d3d11.dll");
        dll_dxgi_ = LoadLibraryW(L"dxgi.dll");
        dll_compiler_ = LoadLibraryW(L"d3dcompiler_47.dll");

        if (!dll_d3d11_ || !dll_dxgi_ || !dll_compiler_) {
            probe_log += "D3D11: required system DLLs (d3d11/dxgi/d3dcompiler_47) not available.\n";
            cleanup();
            return false;
        }

        auto pfn_create_factory = load_proc<PFN_CreateDXGIFactory1>(dll_dxgi_, "CreateDXGIFactory1");
        auto pfn_create_device = load_proc<PFN_D3D11CreateDevice>(dll_d3d11_, "D3D11CreateDevice");
        auto pfn_compile = load_proc<PFN_D3DCompile>(dll_compiler_, "D3DCompile");

        if (!pfn_create_factory || !pfn_create_device || !pfn_compile) {
            probe_log += "D3D11: failed to resolve DLL entry points.\n";
            cleanup();
            return false;
        }

        IDXGIFactory1* factory = nullptr;
        HRESULT hr = pfn_create_factory(kIID_IDXGIFactory1, reinterpret_cast<void**>(&factory));
        if (FAILED(hr) || !factory) {
            probe_log += "D3D11: CreateDXGIFactory1 failed.\n";
            cleanup();
            return false;
        }

        struct AdapterCand {
            IDXGIAdapter1* adapter = nullptr;
            std::string name;
            uint64_t vram = 0;
            uint32_t vendor_id = 0;
            uint32_t device_id = 0;
            bool is_discrete = false;
            bool is_software = false;
        };

        std::vector<AdapterCand> hw_cands;
        for (UINT idx = 0;; ++idx) {
            IDXGIAdapter1* adp = nullptr;
            if (factory->EnumAdapters1(idx, &adp) == DXGI_ERROR_NOT_FOUND) break;
            if (!adp) break;

            DXGI_ADAPTER_DESC1 desc{};
            if (FAILED(adp->GetDesc1(&desc))) {
                adp->Release();
                continue;
            }

            const bool is_sw = ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0) ||
                               (desc.VendorId == 0x1414u && desc.DeviceId == 0x008Cu);
            std::string aname = wide_to_utf8(desc.Description);

            if (is_sw) {
                probe_log += "D3D11: skipping software DXGI adapter '" + aname + "'.\n";
                adp->Release();
                continue;
            }

            AdapterCand c;
            c.adapter = adp;
            c.name = aname.empty() ? "Direct3D 11 GPU" : aname;
            c.vram = static_cast<uint64_t>(desc.DedicatedVideoMemory);
            c.vendor_id = desc.VendorId;
            c.device_id = desc.DeviceId;
            // Rank discrete GPUs (significant dedicated VRAM and non-Intel/non-Microsoft integrated) first
            c.is_discrete = (c.vram >= 256ULL * 1024ULL * 1024ULL) && (desc.VendorId != 0x8086u);
            c.is_software = false;
            hw_cands.push_back(std::move(c));
        }

        std::sort(hw_cands.begin(), hw_cands.end(), [](const AdapterCand& a, const AdapterCand& b) {
            if (a.is_discrete != b.is_discrete) return a.is_discrete > b.is_discrete;
            return a.vram > b.vram;
        });

        const D3D_FEATURE_LEVEL levels[] = { D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0 };
        D3D_FEATURE_LEVEL fl_out = D3D_FEATURE_LEVEL_11_0;
        bool created = false;
        bool used_warp = false;
        std::string chosen_name;
        uint64_t chosen_vram = 0;

        for (auto& cand : hw_cands) {
            hr = pfn_create_device(
                cand.adapter,
                D3D_DRIVER_TYPE_UNKNOWN,
                nullptr,
                0,
                levels,
                2,
                D3D11_SDK_VERSION,
                &device_,
                &fl_out,
                &ctx_
            );
            if (SUCCEEDED(hr) && device_ && ctx_ && fl_out >= D3D_FEATURE_LEVEL_11_0) {
                created = true;
                chosen_name = cand.name;
                chosen_vram = cand.vram;
                break;
            }
            safe_release(ctx_);
            safe_release(device_);
        }

        for (auto& cand : hw_cands) {
            safe_release(cand.adapter);
        }
        safe_release(factory);

        if (!created && allow_warp_software) {
            hr = pfn_create_device(
                nullptr,
                D3D_DRIVER_TYPE_WARP,
                nullptr,
                0,
                levels,
                2,
                D3D11_SDK_VERSION,
                &device_,
                &fl_out,
                &ctx_
            );
            if (SUCCEEDED(hr) && device_ && ctx_ && fl_out >= D3D_FEATURE_LEVEL_11_0) {
                created = true;
                used_warp = true;
                chosen_name = "Microsoft Basic Render Driver (WARP)";
                chosen_vram = 0;
            }
        }

        if (!created) {
            probe_log += allow_warp_software
                ? "D3D11: no FL11+ hardware or WARP device available.\n"
                : "D3D11: no FL11+ hardware GPU available (WARP disabled).\n";
            cleanup();
            return false;
        }

        // Compile all 6 HLSL cs_5_0 compute shaders with IEEE strictness
        const UINT flags = D3DCOMPILE_OPTIMIZATION_LEVEL3 | D3DCOMPILE_IEEE_STRICTNESS;
        auto compile_cs = [&](const char* src, const char* entry, ID3D11ComputeShader*& out_cs) -> bool {
            ID3DBlob* bytecode = nullptr;
            ID3DBlob* errs = nullptr;
            HRESULT chr = pfn_compile(
                src,
                std::strlen(src),
                entry,
                nullptr,
                nullptr,
                entry,
                "cs_5_0",
                flags,
                0,
                &bytecode,
                &errs
            );
            if (FAILED(chr) || !bytecode) {
                std::string msg = errs
                    ? std::string(static_cast<const char*>(errs->GetBufferPointer()), errs->GetBufferSize())
                    : "unknown compile error";
                probe_log += std::string("D3D11: HLSL compile failed for ") + entry + ": " + msg + "\n";
                safe_release(errs);
                safe_release(bytecode);
                return false;
            }
            safe_release(errs);
            HRESULT shr = device_->CreateComputeShader(
                bytecode->GetBufferPointer(),
                bytecode->GetBufferSize(),
                nullptr,
                &out_cs
            );
            safe_release(bytecode);
            if (FAILED(shr) || !out_cs) {
                probe_log += std::string("D3D11: CreateComputeShader failed for ") + entry + ".\n";
                return false;
            }
            return true;
        };

        if (!compile_cs(kHlslUnpack, "k_unpack_window_cs16", cs_unpack_) ||
            !compile_cs(kHlslDifR4, "k_dif_r4", cs_r4_) ||
            !compile_cs(kHlslDifR2, "k_dif_r2", cs_r2_) ||
            !compile_cs(kHlslDifInner, "k_dif_inner512_power", cs_inner_) ||
            !compile_cs(kHlslReduce, "k_reduce_power_segments", cs_reduce_) ||
            !compile_cs(kHlslWfDownsample, "k_wf_downsample_db", cs_wf_ds_)) {
            cleanup();
            return false;
        }

        D3D11_BUFFER_DESC cb_desc{};
        cb_desc.ByteWidth = sizeof(ComputeParamsCB);
        cb_desc.Usage = D3D11_USAGE_DYNAMIC;
        cb_desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        cb_desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        if (FAILED(device_->CreateBuffer(&cb_desc, nullptr, &cb_params_)) || !cb_params_) {
            probe_log += "D3D11: failed to create constant buffer.\n";
            cleanup();
            return false;
        }

        const char* fl_str = (fl_out >= D3D_FEATURE_LEVEL_11_1) ? "FL 11.1" : "FL 11.0";
        info_.backend = GpuBackendType::D3D11;
        info_.backend_name = used_warp ? "D3D11 WARP" : "Direct3D 11";
        info_.short_badge = used_warp ? "WARP" : "DX11";
        info_.device_name = chosen_name;
        info_.driver_info = std::string(fl_str) + " cs_5_0";
        info_.dedicated_vram_bytes = chosen_vram;
        info_.is_gpu = !used_warp;
        info_.is_software_emulated = used_warp;
        info_.is_verified = false;

        probe_log += "D3D11: initialized '" + chosen_name + "' (" + info_.driver_info + ", " +
                     std::to_string(chosen_vram / (1024ULL * 1024ULL)) + " MB VRAM).\n";
        ready_ = true;
        return true;
    }

    GpuBackendType type() const override { return GpuBackendType::D3D11; }
    GpuDeviceInfo device_info() const override { return info_; }
    bool is_ready() const override { return ready_; }

    bool prepare_fft(int nfft, const float* window_coeffs) override {
        if (!ready_ || !window_coeffs || !GpuComputeEngine::supports_fft_size(nfft)) {
            return false;
        }

        std::vector<float> tw;
        GpuComputeEngine::build_dif_twiddles(nfft, tw);

        if (!ensure_structured(buf_win_, static_cast<size_t>(nfft), sizeof(float), true, false)) return false;
        if (!ensure_structured(buf_tw_, static_cast<size_t>(nfft), 2u * sizeof(float), true, false)) return false;

        upload_partial(buf_win_.buf, window_coeffs, static_cast<size_t>(nfft) * sizeof(float));
        upload_partial(buf_tw_.buf, tw.data(), tw.size() * sizeof(float));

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
        if (needed_samples > num_complex_samples) return false;

        const int total_wf_segs = (blocks_per_wf_row > 0)
            ? ((init_wf_row_blocks + num_blocks - 1) / blocks_per_wf_row + 1)
            : 0;
        const int base_seg = (blocks_per_wf_row > 0) ? (init_wf_row_blocks / blocks_per_wf_row) : 0;
        const int local_init = (blocks_per_wf_row > 0) ? (init_wf_row_blocks % blocks_per_wf_row) : 0;
        const int local_segs = (blocks_per_wf_row > 0)
            ? ((local_init + num_blocks - 1) / blocks_per_wf_row + 1)
            : 0;

        const size_t total_elems = static_cast<size_t>(num_blocks) * static_cast<size_t>(nfft);
        if (total_elems > 0x3FFFFFFFu || needed_samples > 0x3FFFFFFFu) return false;
        const size_t unpack_groups = (total_elems + 255u) / 256u;
        const size_t reduce_groups = (static_cast<size_t>(nfft) + 255u) / 256u;
        if (unpack_groups == 0u || unpack_groups > 65535u || reduce_groups == 0u || reduce_groups > 65535u) return false;
        const size_t wf_elems = static_cast<size_t>(std::max(1, local_segs)) * static_cast<size_t>(nfft);

        if (!ensure_structured(buf_raw_iq_, needed_samples, sizeof(uint32_t), true, false)) return false;
        if (!ensure_structured(buf_re_, total_elems, sizeof(float), false, true)) return false;
        if (!ensure_structured(buf_im_, total_elems, sizeof(float), false, true)) return false;
        if (!ensure_structured(buf_out_tot_, static_cast<size_t>(nfft), 2u * sizeof(float), false, true)) return false;
        if (!ensure_structured(buf_out_wf_, wf_elems, 2u * sizeof(float), false, true)) return false;

        const size_t tot_bytes = static_cast<size_t>(nfft) * 2u * sizeof(float);
        const size_t wf_bytes = wf_elems * 2u * sizeof(float);
        if (!ensure_staging(stg_tot_, tot_bytes)) return false;
        if (!ensure_staging(stg_wf_, wf_bytes)) return false;

        upload_partial(buf_raw_iq_.buf, raw_cs16_iq, needed_samples * sizeof(uint32_t));

        const uint32_t u_log2 = static_cast<uint32_t>(ilog2_pow2(nfft));

        // 1. k_unpack_window_cs16
        {
            ComputeParamsCB cb{};
            cb.u0 = static_cast<uint32_t>(total_elems);
            cb.u1 = u_log2;
            cb.u2 = static_cast<uint32_t>(nfft - 1);
            cb.u3 = static_cast<uint32_t>(hop_samples);
            if (!update_cb(cb)) return false;

            ID3D11ShaderResourceView* srvs[2] = { buf_raw_iq_.srv, buf_win_.srv };
            ID3D11UnorderedAccessView* uavs[2] = { buf_re_.uav, buf_im_.uav };
            ctx_->CSSetShader(cs_unpack_, nullptr, 0);
            ctx_->CSSetConstantBuffers(0, 1, &cb_params_);
            ctx_->CSSetShaderResources(0, 2, srvs);
            ctx_->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
            ctx_->Dispatch(static_cast<UINT>(unpack_groups), 1, 1);
            unbind_all();
        }

        // 2. Outer DIF Radix-4 and optional Radix-2 stages
        const int inner_n = std::min(nfft, 512);
        int span = nfft;
        while (span >= inner_n * 4) {
            const uint32_t quarter = static_cast<uint32_t>(span / 4);
            const uint32_t total_butts = static_cast<uint32_t>(total_elems / 4);
            ComputeParamsCB cb{};
            cb.u0 = quarter;
            cb.u1 = total_butts;
            if (!update_cb(cb)) return false;

            ID3D11ShaderResourceView* srvs[1] = { buf_tw_.srv };
            ID3D11UnorderedAccessView* uavs[2] = { buf_re_.uav, buf_im_.uav };
            ctx_->CSSetShader(cs_r4_, nullptr, 0);
            ctx_->CSSetConstantBuffers(0, 1, &cb_params_);
            ctx_->CSSetShaderResources(0, 1, srvs);
            ctx_->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
            ctx_->Dispatch((total_butts + 255u) / 256u, 1, 1);
            unbind_all();
            span /= 4;
        }

        if (span == inner_n * 2) {
            const uint32_t half_span = static_cast<uint32_t>(span / 2);
            const uint32_t total_butts = static_cast<uint32_t>(total_elems / 2);
            ComputeParamsCB cb{};
            cb.u0 = half_span;
            cb.u1 = total_butts;
            if (!update_cb(cb)) return false;

            ID3D11ShaderResourceView* srvs[1] = { buf_tw_.srv };
            ID3D11UnorderedAccessView* uavs[2] = { buf_re_.uav, buf_im_.uav };
            ctx_->CSSetShader(cs_r2_, nullptr, 0);
            ctx_->CSSetConstantBuffers(0, 1, &cb_params_);
            ctx_->CSSetShaderResources(0, 1, srvs);
            ctx_->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
            ctx_->Dispatch((total_butts + 255u) / 256u, 1, 1);
            unbind_all();
        }

        // 3. Inner shared-memory tile (<= 512) + |X|^2 -> buf_re (2D grid safe beyond 65535 tiles)
        {
            const uint32_t total_tiles = static_cast<uint32_t>(total_elems / static_cast<size_t>(inner_n));
            const uint32_t grid_x = std::min<uint32_t>(total_tiles, 32768u);
            const uint32_t grid_y = (total_tiles + grid_x - 1u) / grid_x;
            if (grid_x == 0u || grid_x > 65535u || grid_y == 0u || grid_y > 65535u) return false;

            ComputeParamsCB cb{};
            cb.u0 = static_cast<uint32_t>(inner_n);
            cb.u1 = total_tiles;
            cb.u2 = grid_x;
            if (!update_cb(cb)) return false;

            ID3D11ShaderResourceView* srvs[1] = { buf_tw_.srv };
            ID3D11UnorderedAccessView* uavs[2] = { buf_re_.uav, buf_im_.uav };
            ctx_->CSSetShader(cs_inner_, nullptr, 0);
            ctx_->CSSetConstantBuffers(0, 1, &cb_params_);
            ctx_->CSSetShaderResources(0, 1, srvs);
            ctx_->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
            ctx_->Dispatch(grid_x, grid_y, 1);
            unbind_all();
        }

        // 4. Neumaier reduction + bit-reversal unscrambling (buf_re stays bound as UAV u0)
        {
            ComputeParamsCB cb{};
            cb.u0 = static_cast<uint32_t>(nfft);
            cb.u1 = u_log2;
            cb.u2 = static_cast<uint32_t>(num_blocks);
            cb.u3 = static_cast<uint32_t>(std::max(0, blocks_per_wf_row));
            cb.u4 = static_cast<uint32_t>(local_init);
            cb.u5 = static_cast<uint32_t>(local_segs);
            if (!update_cb(cb)) return false;

            ID3D11UnorderedAccessView* uavs[3] = { buf_re_.uav, buf_out_tot_.uav, buf_out_wf_.uav };
            ctx_->CSSetShader(cs_reduce_, nullptr, 0);
            ctx_->CSSetConstantBuffers(0, 1, &cb_params_);
            ctx_->CSSetUnorderedAccessViews(0, 3, uavs, nullptr);
            ctx_->Dispatch((static_cast<UINT>(nfft) + 255u) / 256u, 1, 1);
            unbind_all();
        }

        // Readback total power
        D3D11_BOX tot_box{ 0u, 0u, 0u, static_cast<UINT>(tot_bytes), 1u, 1u };
        ctx_->CopySubresourceRegion(stg_tot_.buf, 0, 0, 0, 0, buf_out_tot_.buf, 0, &tot_box);

        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(ctx_->Map(stg_tot_.buf, 0, D3D11_MAP_READ, 0, &mapped))) return false;
        const float* tot_f2 = static_cast<const float*>(mapped.pData);
        out_chunk_total.resize(static_cast<size_t>(nfft));
        for (int k = 0; k < nfft; ++k) {
            out_chunk_total[k] = static_cast<double>(tot_f2[2 * k]) + static_cast<double>(tot_f2[2 * k + 1]);
        }
        ctx_->Unmap(stg_tot_.buf, 0);

        if (total_wf_segs > 0) {
            const size_t read_wf_bytes = static_cast<size_t>(local_segs) * static_cast<size_t>(nfft) * 2u * sizeof(float);
            D3D11_BOX wf_box{ 0u, 0u, 0u, static_cast<UINT>(read_wf_bytes), 1u, 1u };
            ctx_->CopySubresourceRegion(stg_wf_.buf, 0, 0, 0, 0, buf_out_wf_.buf, 0, &wf_box);

            if (FAILED(ctx_->Map(stg_wf_.buf, 0, D3D11_MAP_READ, 0, &mapped))) return false;
            const float* wf_f2 = static_cast<const float*>(mapped.pData);
            out_wf_segments.assign(static_cast<size_t>(total_wf_segs) * static_cast<size_t>(nfft), 0.0);
            for (int s = 0; s < local_segs; ++s) {
                const size_t dst_off = static_cast<size_t>(base_seg + s) * static_cast<size_t>(nfft);
                const size_t src_off = static_cast<size_t>(s) * static_cast<size_t>(nfft);
                for (int k = 0; k < nfft; ++k) {
                    out_wf_segments[dst_off + k] =
                        static_cast<double>(wf_f2[2 * (src_off + k)]) +
                        static_cast<double>(wf_f2[2 * (src_off + k) + 1]);
                }
            }
            ctx_->Unmap(stg_wf_.buf, 0);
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

        const size_t src_elems = static_cast<size_t>(src_rows) * static_cast<size_t>(src_cols);
        const size_t dst_elems = static_cast<size_t>(out_w) * static_cast<size_t>(out_h);
        if (src_elems > 0x3FFFFFFFu || dst_elems > 0x3FFFFFFFu) return false;
        const size_t gx = (static_cast<size_t>(out_w) + 15u) / 16u;
        const size_t gy = (static_cast<size_t>(out_h) + 15u) / 16u;
        if (gx == 0u || gx > 65535u || gy == 0u || gy > 65535u) return false;
        const size_t dst_bytes = dst_elems * sizeof(float);

        if (!ensure_structured(buf_wf_src_, src_elems, sizeof(float), true, false)) return false;
        if (!ensure_structured(buf_wf_dst_, dst_elems, sizeof(float), false, true)) return false;
        if (!ensure_staging(stg_wf_dst_, dst_bytes)) return false;

        upload_partial(buf_wf_src_.buf, src_power, src_elems * sizeof(float));

        ComputeParamsCB cb{};
        cb.u0 = static_cast<uint32_t>(src_rows);
        cb.u1 = static_cast<uint32_t>(src_cols);
        cb.u2 = static_cast<uint32_t>(out_w);
        cb.u3 = static_cast<uint32_t>(out_h);
        cb.f0 = static_cast<float>(10.0 * std::log10(inv_ref_power));
        if (!update_cb(cb)) return false;

        ID3D11ShaderResourceView* srvs[1] = { buf_wf_src_.srv };
        ID3D11UnorderedAccessView* uavs[1] = { buf_wf_dst_.uav };
        ctx_->CSSetShader(cs_wf_ds_, nullptr, 0);
        ctx_->CSSetConstantBuffers(0, 1, &cb_params_);
        ctx_->CSSetShaderResources(0, 1, srvs);
        ctx_->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
        ctx_->Dispatch(static_cast<UINT>(gx), static_cast<UINT>(gy), 1);
        unbind_all();

        D3D11_BOX box{ 0u, 0u, 0u, static_cast<UINT>(dst_bytes), 1u, 1u };
        ctx_->CopySubresourceRegion(stg_wf_dst_.buf, 0, 0, 0, 0, buf_wf_dst_.buf, 0, &box);

        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(ctx_->Map(stg_wf_dst_.buf, 0, D3D11_MAP_READ, 0, &mapped))) return false;
        out_rel_db.resize(dst_elems);
        std::memcpy(out_rel_db.data(), mapped.pData, dst_bytes);
        ctx_->Unmap(stg_wf_dst_.buf, 0);
        return true;
    }

private:
    bool ensure_structured(StructuredGpuBuf& sb, size_t req_elems, uint32_t stride_bytes, bool need_srv, bool need_uav) {
        if (stride_bytes == 0u) return false;
        if (sb.buf && sb.capacity_elems >= req_elems && sb.stride_bytes == stride_bytes &&
            (!need_srv || sb.srv) && (!need_uav || sb.uav)) {
            return true;
        }
        sb.release();
        const size_t alloc_elems = std::max<size_t>(req_elems, 16);
        const size_t max_uint = static_cast<size_t>(std::numeric_limits<UINT>::max());
        if (alloc_elems > max_uint || alloc_elems > max_uint / static_cast<size_t>(stride_bytes)) {
            return false;
        }
        D3D11_BUFFER_DESC desc{};
        desc.ByteWidth = static_cast<UINT>(alloc_elems * static_cast<size_t>(stride_bytes));
        desc.Usage = D3D11_USAGE_DEFAULT;
        desc.BindFlags = (need_srv ? static_cast<UINT>(D3D11_BIND_SHADER_RESOURCE) : 0u) |
                         (need_uav ? static_cast<UINT>(D3D11_BIND_UNORDERED_ACCESS) : 0u);
        desc.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
        desc.StructureByteStride = stride_bytes;

        if (FAILED(device_->CreateBuffer(&desc, nullptr, &sb.buf)) || !sb.buf) {
            return false;
        }
        if (need_srv) {
            D3D11_SHADER_RESOURCE_VIEW_DESC sdesc{};
            sdesc.Format = DXGI_FORMAT_UNKNOWN;
            sdesc.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
            sdesc.Buffer.FirstElement = 0;
            sdesc.Buffer.NumElements = static_cast<UINT>(alloc_elems);
            if (FAILED(device_->CreateShaderResourceView(sb.buf, &sdesc, &sb.srv)) || !sb.srv) {
                sb.release();
                return false;
            }
        }
        if (need_uav) {
            D3D11_UNORDERED_ACCESS_VIEW_DESC udesc{};
            udesc.Format = DXGI_FORMAT_UNKNOWN;
            udesc.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
            udesc.Buffer.FirstElement = 0;
            udesc.Buffer.NumElements = static_cast<UINT>(alloc_elems);
            if (FAILED(device_->CreateUnorderedAccessView(sb.buf, &udesc, &sb.uav)) || !sb.uav) {
                sb.release();
                return false;
            }
        }
        sb.capacity_elems = alloc_elems;
        sb.stride_bytes = stride_bytes;
        return true;
    }

    bool ensure_staging(StagingGpuBuf& st, size_t req_bytes) {
        if (st.buf && st.capacity_bytes >= req_bytes) return true;
        st.release();
        const size_t alloc_bytes = std::max<size_t>(req_bytes, 64);
        if (alloc_bytes > static_cast<size_t>(std::numeric_limits<UINT>::max())) {
            return false;
        }
        D3D11_BUFFER_DESC desc{};
        desc.ByteWidth = static_cast<UINT>(alloc_bytes);
        desc.Usage = D3D11_USAGE_STAGING;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        if (FAILED(device_->CreateBuffer(&desc, nullptr, &st.buf)) || !st.buf) {
            return false;
        }
        st.capacity_bytes = alloc_bytes;
        return true;
    }

    void upload_partial(ID3D11Buffer* dst, const void* src, size_t bytes) {
        D3D11_BOX box{ 0u, 0u, 0u, static_cast<UINT>(bytes), 1u, 1u };
        ctx_->UpdateSubresource(dst, 0, &box, src, 0, 0);
    }

    bool update_cb(const ComputeParamsCB& cb) {
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(ctx_->Map(cb_params_, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) return false;
        std::memcpy(mapped.pData, &cb, sizeof(cb));
        ctx_->Unmap(cb_params_, 0);
        return true;
    }

    void unbind_all() {
        ID3D11UnorderedAccessView* null_uavs[4] = { nullptr, nullptr, nullptr, nullptr };
        ID3D11ShaderResourceView* null_srvs[4] = { nullptr, nullptr, nullptr, nullptr };
        ID3D11Buffer* null_cb = nullptr;
        ctx_->CSSetUnorderedAccessViews(0, 4, null_uavs, nullptr);
        ctx_->CSSetShaderResources(0, 4, null_srvs);
        ctx_->CSSetConstantBuffers(0, 1, &null_cb);
        ctx_->CSSetShader(nullptr, nullptr, 0);
    }

    void cleanup() {
        buf_win_.release();
        buf_tw_.release();
        buf_raw_iq_.release();
        buf_re_.release();
        buf_im_.release();
        buf_out_tot_.release();
        buf_out_wf_.release();
        buf_wf_src_.release();
        buf_wf_dst_.release();
        stg_tot_.release();
        stg_wf_.release();
        stg_wf_dst_.release();

        safe_release(cb_params_);
        safe_release(cs_unpack_);
        safe_release(cs_r4_);
        safe_release(cs_r2_);
        safe_release(cs_inner_);
        safe_release(cs_reduce_);
        safe_release(cs_wf_ds_);
        safe_release(ctx_);
        safe_release(device_);
        ready_ = false;
        prepared_nfft_ = 0;

        if (dll_compiler_) { FreeLibrary(dll_compiler_); dll_compiler_ = nullptr; }
        if (dll_dxgi_) { FreeLibrary(dll_dxgi_); dll_dxgi_ = nullptr; }
        if (dll_d3d11_) { FreeLibrary(dll_d3d11_); dll_d3d11_ = nullptr; }
    }

    HMODULE dll_d3d11_ = nullptr;
    HMODULE dll_dxgi_ = nullptr;
    HMODULE dll_compiler_ = nullptr;

    ID3D11Device* device_ = nullptr;
    ID3D11DeviceContext* ctx_ = nullptr;
    ID3D11Buffer* cb_params_ = nullptr;

    ID3D11ComputeShader* cs_unpack_ = nullptr;
    ID3D11ComputeShader* cs_r4_ = nullptr;
    ID3D11ComputeShader* cs_r2_ = nullptr;
    ID3D11ComputeShader* cs_inner_ = nullptr;
    ID3D11ComputeShader* cs_reduce_ = nullptr;
    ID3D11ComputeShader* cs_wf_ds_ = nullptr;

    StructuredGpuBuf buf_win_;
    StructuredGpuBuf buf_tw_;
    StructuredGpuBuf buf_raw_iq_;
    StructuredGpuBuf buf_re_;
    StructuredGpuBuf buf_im_;
    StructuredGpuBuf buf_out_tot_;
    StructuredGpuBuf buf_out_wf_;
    StructuredGpuBuf buf_wf_src_;
    StructuredGpuBuf buf_wf_dst_;

    StagingGpuBuf stg_tot_;
    StagingGpuBuf stg_wf_;
    StagingGpuBuf stg_wf_dst_;

    GpuDeviceInfo info_;
    bool ready_ = false;
    int prepared_nfft_ = 0;
};

} // namespace

std::unique_ptr<IGpuComputeBackend> create_d3d11_backend(bool allow_warp_software, std::string& probe_log) {
    auto backend = std::make_unique<D3D11ComputeBackend>();
    if (!backend->init(allow_warp_software, probe_log)) {
        return nullptr;
    }
    return backend;
}

} // namespace astro

#endif // _WIN32
