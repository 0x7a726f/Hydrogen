#include "gpu_waterfall_d3d11.h"

#ifdef _WIN32

#include <algorithm>
#include <cstring>
#include <d3dcompiler.h>
#include <vector>

namespace astro {

namespace {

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

struct alignas(16) WaterfallRenderCB {
    uint32_t width;
    uint32_t height;
    uint32_t head_row;
    uint32_t filled_rows;
    float min_db;
    float inv_range_255;
    uint32_t empty_rgba;
    uint32_t pad;
};
static_assert(sizeof(WaterfallRenderCB) == 32, "WaterfallRenderCB must be 16-byte aligned");

static const char* kWaterfallAnalyzeHlsl = R"HLSL(
cbuffer WfParams : register(b0) {
    uint g_width;
    uint g_height;
    uint g_head_row;
    uint g_filled_rows;
    float g_min_db;
    float g_inv_range_255;
    uint g_empty_rgba;
    uint g_pad;
};

Texture2D<uint> g_norm_u8 : register(t0);
StructuredBuffer<uint> g_lut256 : register(t1);
RWTexture2D<unorm float4> g_out_rgba : register(u0);

float4 unpack_rgba8(uint c) {
    return float4(
        (float)(c & 0xFFu) * (1.0f / 255.0f),
        (float)((c >> 8) & 0xFFu) * (1.0f / 255.0f),
        (float)((c >> 16) & 0xFFu) * (1.0f / 255.0f),
        (float)((c >> 24) & 0xFFu) * (1.0f / 255.0f)
    );
}

[numthreads(16, 16, 1)]
void cs_analyze_colormap(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= g_width || dtid.y >= g_height) return;
    uint q = g_norm_u8.Load(int3(dtid.x, dtid.y, 0)) & 0xFFu;
    g_out_rgba[dtid.xy] = unpack_rgba8(g_lut256[q]);
}
)HLSL";

static const char* kWaterfallRingHlsl = R"HLSL(
cbuffer WfParams : register(b0) {
    uint g_width;
    uint g_height;
    uint g_head_row;
    uint g_filled_rows;
    float g_min_db;
    float g_inv_range_255;
    uint g_empty_rgba;
    uint g_pad;
};

Texture2D<float> g_db_ring : register(t0);
StructuredBuffer<uint> g_lut256 : register(t1);
RWTexture2D<unorm float4> g_out_rgba : register(u0);

float4 unpack_rgba8(uint c) {
    return float4(
        (float)(c & 0xFFu) * (1.0f / 255.0f),
        (float)((c >> 8) & 0xFFu) * (1.0f / 255.0f),
        (float)((c >> 16) & 0xFFu) * (1.0f / 255.0f),
        (float)((c >> 24) & 0xFFu) * (1.0f / 255.0f)
    );
}

[numthreads(16, 16, 1)]
void cs_record_ring_colormap(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= g_width || dtid.y >= g_height) return;
    if (dtid.y >= g_filled_rows) {
        g_out_rgba[dtid.xy] = unpack_rgba8(g_empty_rgba);
        return;
    }
    uint ring_y = (g_head_row + dtid.y) % g_height;
    float db = g_db_ring.Load(int3(dtid.x, ring_y, 0));
    if (db < -1.0e8f || isnan(db)) {
        g_out_rgba[dtid.xy] = unpack_rgba8(g_empty_rgba);
        return;
    }
    float scaled = clamp((db - g_min_db) * g_inv_range_255, 0.0f, 255.0f);
    uint q = min((uint)scaled, 255u);
    g_out_rgba[dtid.xy] = unpack_rgba8(g_lut256[q]);
}
)HLSL";

} // namespace

GpuWaterfallRendererD3D11::~GpuWaterfallRendererD3D11() {
    release();
}

bool GpuWaterfallRendererD3D11::initialize(ID3D11Device* device) {
    release();
    last_error_.clear();

    if (!device) {
        last_error_ = "Null D3D11 device";
        return false;
    }

    if (device->GetFeatureLevel() < D3D_FEATURE_LEVEL_11_0) {
        last_error_ = "D3D11 feature level < 11.0 (cs_5_0 unsupported)";
        return false;
    }

    UINT fmt_support = 0;
    if (FAILED(device->CheckFormatSupport(DXGI_FORMAT_R8G8B8A8_UNORM, &fmt_support)) ||
        (fmt_support & D3D11_FORMAT_SUPPORT_TYPED_UNORDERED_ACCESS_VIEW) == 0 ||
        (fmt_support & D3D11_FORMAT_SUPPORT_SHADER_SAMPLE) == 0) {
        last_error_ = "Device does not support typed R8G8B8A8_UNORM UAV + SRV";
        return false;
    }

    compiler_dll_ = LoadLibraryW(L"d3dcompiler_47.dll");
    if (!compiler_dll_) {
        last_error_ = "d3dcompiler_47.dll not found";
        return false;
    }

    auto pfn_compile = reinterpret_cast<PFN_D3DCompile>(
        reinterpret_cast<void(*)()>(GetProcAddress(compiler_dll_, "D3DCompile")));
    if (!pfn_compile) {
        last_error_ = "D3DCompile symbol not found";
        release();
        return false;
    }

    device_ = device;

    auto compile_cs = [&](const char* src, const char* entry, ID3D11ComputeShader*& out_cs) -> bool {
        ID3DBlob* blob = nullptr;
        ID3DBlob* errs = nullptr;
        HRESULT hr = pfn_compile(
            src,
            std::strlen(src),
            entry,
            nullptr,
            nullptr,
            entry,
            "cs_5_0",
            D3DCOMPILE_OPTIMIZATION_LEVEL3,
            0,
            &blob,
            &errs
        );
        if (FAILED(hr) || !blob) {
            if (errs) {
                last_error_.assign(static_cast<const char*>(errs->GetBufferPointer()), errs->GetBufferSize());
            } else {
                last_error_ = std::string("HLSL compile failed for ") + entry;
            }
            safe_release(errs);
            safe_release(blob);
            return false;
        }
        safe_release(errs);
        hr = device_->CreateComputeShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, &out_cs);
        safe_release(blob);
        if (FAILED(hr) || !out_cs) {
            last_error_ = std::string("CreateComputeShader failed for ") + entry;
            return false;
        }
        return true;
    };

    if (!compile_cs(kWaterfallAnalyzeHlsl, "cs_analyze_colormap", cs_analyze_) ||
        !compile_cs(kWaterfallRingHlsl, "cs_record_ring_colormap", cs_ring_)) {
        release();
        return false;
    }

    D3D11_BUFFER_DESC cb_desc{};
    cb_desc.ByteWidth = sizeof(WaterfallRenderCB);
    cb_desc.Usage = D3D11_USAGE_DYNAMIC;
    cb_desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    cb_desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    if (FAILED(device_->CreateBuffer(&cb_desc, nullptr, &cbuffer_)) || !cbuffer_) {
        last_error_ = "Failed to create constant buffer";
        release();
        return false;
    }

    D3D11_BUFFER_DESC lut_desc{};
    lut_desc.ByteWidth = 256u * sizeof(uint32_t);
    lut_desc.Usage = D3D11_USAGE_DEFAULT;
    lut_desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    lut_desc.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
    lut_desc.StructureByteStride = sizeof(uint32_t);
    if (FAILED(device_->CreateBuffer(&lut_desc, nullptr, &lut_buf_)) || !lut_buf_) {
        last_error_ = "Failed to create LUT buffer";
        release();
        return false;
    }

    D3D11_SHADER_RESOURCE_VIEW_DESC lut_srv_desc{};
    lut_srv_desc.Format = DXGI_FORMAT_UNKNOWN;
    lut_srv_desc.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
    lut_srv_desc.Buffer.FirstElement = 0;
    lut_srv_desc.Buffer.NumElements = 256u;
    if (FAILED(device_->CreateShaderResourceView(lut_buf_, &lut_srv_desc, &lut_srv_)) || !lut_srv_) {
        last_error_ = "Failed to create LUT SRV";
        release();
        return false;
    }

    ready_ = true;
    return true;
}

void GpuWaterfallRendererD3D11::release_textures() {
    safe_release(out_uav_);
    safe_release(out_srv_);
    safe_release(out_tex_);
    safe_release(analyze_u8_srv_);
    safe_release(analyze_u8_tex_);
    safe_release(ring_db_srv_);
    safe_release(ring_db_tex_);
    width_ = 0;
    height_ = 0;
    analyze_w_ = 0;
    analyze_h_ = 0;
    ring_w_ = 0;
    ring_h_ = 0;
    head_row_ = 0;
    filled_rows_ = 0;
}

void GpuWaterfallRendererD3D11::release() {
    release_textures();
    safe_release(lut_srv_);
    safe_release(lut_buf_);
    safe_release(cbuffer_);
    safe_release(cs_ring_);
    safe_release(cs_analyze_);
    device_ = nullptr;
    ready_ = false;
    has_lut_ = false;
    if (compiler_dll_) {
        FreeLibrary(compiler_dll_);
        compiler_dll_ = nullptr;
    }
}

bool GpuWaterfallRendererD3D11::ensure_output_texture(int width, int height) {
    if (!device_ || width <= 0 || height <= 0) return false;
    if (out_tex_ && out_uav_ && out_srv_ && width_ == width && height_ == height) return true;

    safe_release(out_uav_);
    safe_release(out_srv_);
    safe_release(out_tex_);

    D3D11_TEXTURE2D_DESC desc{};
    desc.Width = static_cast<UINT>(width);
    desc.Height = static_cast<UINT>(height);
    desc.MipLevels = 1;
    desc.ArraySize = 1;
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.SampleDesc.Count = 1;
    desc.Usage = D3D11_USAGE_DEFAULT;
    desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;

    if (FAILED(device_->CreateTexture2D(&desc, nullptr, &out_tex_)) || !out_tex_) {
        return false;
    }

    D3D11_UNORDERED_ACCESS_VIEW_DESC udesc{};
    udesc.Format = desc.Format;
    udesc.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D;
    udesc.Texture2D.MipSlice = 0;
    if (FAILED(device_->CreateUnorderedAccessView(out_tex_, &udesc, &out_uav_)) || !out_uav_) {
        safe_release(out_tex_);
        return false;
    }

    D3D11_SHADER_RESOURCE_VIEW_DESC sdesc{};
    sdesc.Format = desc.Format;
    sdesc.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    sdesc.Texture2D.MipLevels = 1;
    if (FAILED(device_->CreateShaderResourceView(out_tex_, &sdesc, &out_srv_)) || !out_srv_) {
        safe_release(out_uav_);
        safe_release(out_tex_);
        return false;
    }

    width_ = width;
    height_ = height;
    return true;
}

bool GpuWaterfallRendererD3D11::ensure_analyze_texture(int width, int height) {
    if (!device_ || width <= 0 || height <= 0) return false;
    if (analyze_u8_tex_ && analyze_u8_srv_ && analyze_w_ == width && analyze_h_ == height) return true;

    safe_release(analyze_u8_srv_);
    safe_release(analyze_u8_tex_);
    analyze_w_ = 0;
    analyze_h_ = 0;

    D3D11_TEXTURE2D_DESC desc{};
    desc.Width = static_cast<UINT>(width);
    desc.Height = static_cast<UINT>(height);
    desc.MipLevels = 1;
    desc.ArraySize = 1;
    desc.Format = DXGI_FORMAT_R8_UINT;
    desc.SampleDesc.Count = 1;
    desc.Usage = D3D11_USAGE_DEFAULT;
    desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;

    if (FAILED(device_->CreateTexture2D(&desc, nullptr, &analyze_u8_tex_)) || !analyze_u8_tex_) {
        return false;
    }

    D3D11_SHADER_RESOURCE_VIEW_DESC sdesc{};
    sdesc.Format = desc.Format;
    sdesc.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    sdesc.Texture2D.MipLevels = 1;
    if (FAILED(device_->CreateShaderResourceView(analyze_u8_tex_, &sdesc, &analyze_u8_srv_)) || !analyze_u8_srv_) {
        safe_release(analyze_u8_tex_);
        return false;
    }
    analyze_w_ = width;
    analyze_h_ = height;
    return true;
}

bool GpuWaterfallRendererD3D11::ensure_ring_texture(int width, int height) {
    if (!device_ || width <= 0 || height <= 0) return false;
    if (ring_db_tex_ && ring_db_srv_ && ring_w_ == width && ring_h_ == height) return true;

    safe_release(ring_db_srv_);
    safe_release(ring_db_tex_);
    ring_w_ = 0;
    ring_h_ = 0;

    D3D11_TEXTURE2D_DESC desc{};
    desc.Width = static_cast<UINT>(width);
    desc.Height = static_cast<UINT>(height);
    desc.MipLevels = 1;
    desc.ArraySize = 1;
    desc.Format = DXGI_FORMAT_R32_FLOAT;
    desc.SampleDesc.Count = 1;
    desc.Usage = D3D11_USAGE_DEFAULT;
    desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;

    std::vector<float> init_data(static_cast<size_t>(width) * static_cast<size_t>(height), -1.0e9f);
    D3D11_SUBRESOURCE_DATA init_sr{};
    init_sr.pSysMem = init_data.data();
    init_sr.SysMemPitch = static_cast<UINT>(width) * sizeof(float);

    if (FAILED(device_->CreateTexture2D(&desc, &init_sr, &ring_db_tex_)) || !ring_db_tex_) {
        return false;
    }

    D3D11_SHADER_RESOURCE_VIEW_DESC sdesc{};
    sdesc.Format = desc.Format;
    sdesc.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    sdesc.Texture2D.MipLevels = 1;
    if (FAILED(device_->CreateShaderResourceView(ring_db_tex_, &sdesc, &ring_db_srv_)) || !ring_db_srv_) {
        safe_release(ring_db_tex_);
        return false;
    }
    ring_w_ = width;
    ring_h_ = height;
    return true;
}

bool GpuWaterfallRendererD3D11::upload_lut(ID3D11DeviceContext* ctx, const uint32_t* lut256) {
    if (!ctx || !lut256 || !lut_buf_) return false;
    if (has_lut_ && std::memcmp(cached_lut_, lut256, sizeof(cached_lut_)) == 0) {
        return true;
    }
    ctx->UpdateSubresource(lut_buf_, 0, nullptr, lut256, 0, 0);
    std::memcpy(cached_lut_, lut256, sizeof(cached_lut_));
    has_lut_ = true;
    return true;
}

bool GpuWaterfallRendererD3D11::upload_analyze_u8(ID3D11DeviceContext* ctx, const uint8_t* norm_u8, int width, int height) {
    if (!ready_ || !ctx || !norm_u8 || width <= 0 || height <= 0) return false;
    if (!ensure_analyze_texture(width, height)) return false;
    if (!ensure_output_texture(width, height)) return false;

    ctx->UpdateSubresource(analyze_u8_tex_, 0, nullptr, norm_u8, static_cast<UINT>(width), 0);
    return true;
}

bool GpuWaterfallRendererD3D11::apply_analyze_colormap(ID3D11DeviceContext* ctx, const uint32_t* lut256) {
    if (!ready_ || !ctx || !lut256 || !analyze_u8_srv_ || !out_uav_ ||
        width_ <= 0 || height_ <= 0 || analyze_w_ != width_ || analyze_h_ != height_) {
        return false;
    }
    const size_t gx = (static_cast<size_t>(width_) + 15u) / 16u;
    const size_t gy = (static_cast<size_t>(height_) + 15u) / 16u;
    if (gx == 0u || gx > 65535u || gy == 0u || gy > 65535u) return false;

    if (!upload_lut(ctx, lut256)) return false;

    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(ctx->Map(cbuffer_, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) return false;
    WaterfallRenderCB cb{};
    cb.width = static_cast<uint32_t>(width_);
    cb.height = static_cast<uint32_t>(height_);
    std::memcpy(mapped.pData, &cb, sizeof(cb));
    ctx->Unmap(cbuffer_, 0);

    ID3D11ShaderResourceView* srvs[2] = { analyze_u8_srv_, lut_srv_ };
    ID3D11UnorderedAccessView* uavs[1] = { out_uav_ };
    ctx->CSSetShader(cs_analyze_, nullptr, 0);
    ctx->CSSetConstantBuffers(0, 1, &cbuffer_);
    ctx->CSSetShaderResources(0, 2, srvs);
    ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
    ctx->Dispatch(static_cast<UINT>(gx), static_cast<UINT>(gy), 1);

    ID3D11UnorderedAccessView* null_uav[1] = { nullptr };
    ID3D11ShaderResourceView* null_srv[2] = { nullptr, nullptr };
    ID3D11Buffer* null_cb = nullptr;
    ctx->CSSetUnorderedAccessViews(0, 1, null_uav, nullptr);
    ctx->CSSetShaderResources(0, 2, null_srv);
    ctx->CSSetConstantBuffers(0, 1, &null_cb);
    ctx->CSSetShader(nullptr, nullptr, 0);
    return true;
}

bool GpuWaterfallRendererD3D11::resize_ring(ID3D11DeviceContext* ctx, int width, int height, uint32_t empty_rgba) {
    if (!ready_ || !ctx || width <= 0 || height <= 0) return false;
    empty_rgba_ = empty_rgba;
    if (ring_db_tex_ && out_tex_ &&
        ring_w_ == width && ring_h_ == height &&
        width_ == width && height_ == height) {
        return true;
    }

    if (!ensure_ring_texture(width, height)) return false;
    if (!ensure_output_texture(width, height)) return false;
    head_row_ = 0;
    filled_rows_ = 0;
    return dispatch_ring_render(ctx, -95.0f, -15.0f);
}

bool GpuWaterfallRendererD3D11::dispatch_ring_render(ID3D11DeviceContext* ctx, float min_db, float max_db) {
    if (!ready_ || !ctx || !ring_db_srv_ || !out_uav_ ||
        width_ <= 0 || height_ <= 0 || ring_w_ != width_ || ring_h_ != height_) {
        return false;
    }
    const size_t gx = (static_cast<size_t>(width_) + 15u) / 16u;
    const size_t gy = (static_cast<size_t>(height_) + 15u) / 16u;
    if (gx == 0u || gx > 65535u || gy == 0u || gy > 65535u) return false;

    const float range_db = std::max(max_db - min_db, 1.0f);
    D3D11_MAPPED_SUBRESOURCE mapped{};
    if (FAILED(ctx->Map(cbuffer_, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) return false;
    WaterfallRenderCB cb{};
    cb.width = static_cast<uint32_t>(width_);
    cb.height = static_cast<uint32_t>(height_);
    cb.head_row = static_cast<uint32_t>(head_row_);
    cb.filled_rows = static_cast<uint32_t>(filled_rows_);
    cb.min_db = min_db;
    cb.inv_range_255 = 255.0f / range_db;
    cb.empty_rgba = empty_rgba_;
    std::memcpy(mapped.pData, &cb, sizeof(cb));
    ctx->Unmap(cbuffer_, 0);

    ID3D11ShaderResourceView* srvs[2] = { ring_db_srv_, lut_srv_ };
    ID3D11UnorderedAccessView* uavs[1] = { out_uav_ };
    ctx->CSSetShader(cs_ring_, nullptr, 0);
    ctx->CSSetConstantBuffers(0, 1, &cbuffer_);
    ctx->CSSetShaderResources(0, 2, srvs);
    ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
    ctx->Dispatch(static_cast<UINT>(gx), static_cast<UINT>(gy), 1);

    ID3D11UnorderedAccessView* null_uav[1] = { nullptr };
    ID3D11ShaderResourceView* null_srv[2] = { nullptr, nullptr };
    ID3D11Buffer* null_cb = nullptr;
    ctx->CSSetUnorderedAccessViews(0, 1, null_uav, nullptr);
    ctx->CSSetShaderResources(0, 2, null_srv);
    ctx->CSSetConstantBuffers(0, 1, &null_cb);
    ctx->CSSetShader(nullptr, nullptr, 0);
    return true;
}

bool GpuWaterfallRendererD3D11::push_ring_row_and_render(
    ID3D11DeviceContext* ctx,
    const float* row_db,
    int width,
    float min_db,
    float max_db,
    const uint32_t* lut256
) {
    if (!ready_ || !ctx || !row_db || !lut256 || !ring_db_tex_ ||
        width != width_ || height_ <= 0 || ring_w_ != width_ || ring_h_ != height_) {
        return false;
    }

    head_row_ = (head_row_ + height_ - 1) % height_;
    if (filled_rows_ < height_) {
        ++filled_rows_;
    }

    // Upload only the single newly arrived dB row into the GPU circular ring texture
    D3D11_BOX row_box{};
    row_box.left = 0;
    row_box.right = static_cast<UINT>(width_);
    row_box.top = static_cast<UINT>(head_row_);
    row_box.bottom = static_cast<UINT>(head_row_ + 1);
    row_box.front = 0;
    row_box.back = 1;
    ctx->UpdateSubresource(ring_db_tex_, 0, &row_box, row_db, static_cast<UINT>(width_) * sizeof(float), 0);

    if (!upload_lut(ctx, lut256)) return false;
    return dispatch_ring_render(ctx, min_db, max_db);
}

bool GpuWaterfallRendererD3D11::recolor_ring(
    ID3D11DeviceContext* ctx,
    float min_db,
    float max_db,
    const uint32_t* lut256
) {
    if (!ready_ || !ctx || !lut256 || !ring_db_tex_ || width_ <= 0 || height_ <= 0) return false;
    if (!upload_lut(ctx, lut256)) return false;
    return dispatch_ring_render(ctx, min_db, max_db);
}

void GpuWaterfallRendererD3D11::clear_ring(ID3D11DeviceContext* ctx) {
    head_row_ = 0;
    filled_rows_ = 0;
    if (ready_ && ctx && ring_db_tex_ && out_uav_) {
        dispatch_ring_render(ctx, -95.0f, -15.0f);
    }
}

} // namespace astro

#endif // _WIN32
