#pragma once

#include <cstdint>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d11.h>
#endif

namespace astro {

#ifdef _WIN32

// Direct3D 11 compute-shader waterfall renderer supporting:
// 1. Analyze mode: static R8_UINT normalized waterfall + 256-entry LUT -> RWTexture2D<unorm float4>
//    (instant zero-CPU-upload palette switching).
// 2. Live record mode: circular R32_FLOAT dB ring (1-row GPU upload per slice) + 256-entry LUT ->
//    linearized top-down RWTexture2D<unorm float4> (instant GPU scroll & dB/palette recolor).
class GpuWaterfallRendererD3D11 {
public:
    GpuWaterfallRendererD3D11() = default;
    ~GpuWaterfallRendererD3D11();

    GpuWaterfallRendererD3D11(const GpuWaterfallRendererD3D11&) = delete;
    GpuWaterfallRendererD3D11& operator=(const GpuWaterfallRendererD3D11&) = delete;

    // Verifies FL >= 11_0 + typed R8G8B8A8_UNORM UAV support and compiles compute shaders.
    // Returns false cleanly on FL < 11_0 or if d3dcompiler_47.dll is unavailable.
    bool initialize(ID3D11Device* device);

    // Releases all D3D11 resources safely (call on device-lost recovery and teardown).
    void release();

    bool is_ready() const { return ready_; }
    ID3D11ShaderResourceView* output_srv() const { return out_srv_; }
    int width() const { return width_; }
    int height() const { return height_; }
    const std::string& last_error() const { return last_error_; }

    // --- Analyze Panel API (R8_UINT + LUT256 -> RWTexture2D) ---
    bool upload_analyze_u8(ID3D11DeviceContext* ctx, const uint8_t* norm_u8, int width, int height);
    bool apply_analyze_colormap(ID3D11DeviceContext* ctx, const uint32_t* lut256);

    // --- Record Panel API (1-row R32_FLOAT ring update + LUT256 -> RWTexture2D) ---
    bool resize_ring(ID3D11DeviceContext* ctx, int width, int height, uint32_t empty_rgba = 0xFF17110Du);
    bool push_ring_row_and_render(
        ID3D11DeviceContext* ctx,
        const float* row_db,
        int width,
        float min_db,
        float max_db,
        const uint32_t* lut256
    );
    bool recolor_ring(
        ID3D11DeviceContext* ctx,
        float min_db,
        float max_db,
        const uint32_t* lut256
    );
    void clear_ring(ID3D11DeviceContext* ctx);

private:
    bool ensure_output_texture(int width, int height);
    bool ensure_analyze_texture(int width, int height);
    bool ensure_ring_texture(int width, int height);
    bool upload_lut(ID3D11DeviceContext* ctx, const uint32_t* lut256);
    bool dispatch_ring_render(ID3D11DeviceContext* ctx, float min_db, float max_db);
    void release_textures();

    ID3D11Device* device_ = nullptr; // non-owning
    HMODULE compiler_dll_ = nullptr;
    bool ready_ = false;
    std::string last_error_;

    ID3D11ComputeShader* cs_analyze_ = nullptr;
    ID3D11ComputeShader* cs_ring_ = nullptr;
    ID3D11Buffer* cbuffer_ = nullptr;
    ID3D11Buffer* lut_buf_ = nullptr;
    ID3D11ShaderResourceView* lut_srv_ = nullptr;

    ID3D11Texture2D* out_tex_ = nullptr;
    ID3D11UnorderedAccessView* out_uav_ = nullptr;
    ID3D11ShaderResourceView* out_srv_ = nullptr;

    ID3D11Texture2D* analyze_u8_tex_ = nullptr;
    ID3D11ShaderResourceView* analyze_u8_srv_ = nullptr;

    ID3D11Texture2D* ring_db_tex_ = nullptr;
    ID3D11ShaderResourceView* ring_db_srv_ = nullptr;

    int width_ = 0;
    int height_ = 0;
    int analyze_w_ = 0;
    int analyze_h_ = 0;
    int ring_w_ = 0;
    int ring_h_ = 0;
    int head_row_ = 0;
    int filled_rows_ = 0;
    uint32_t empty_rgba_ = 0xFF17110Du;
    bool has_lut_ = false;
    uint32_t cached_lut_[256] = {};
};

#else

class GpuWaterfallRendererD3D11 {
public:
    bool is_ready() const { return false; }
    void release() {}
    int width() const { return 0; }
    int height() const { return 0; }
};

#endif

} // namespace astro
