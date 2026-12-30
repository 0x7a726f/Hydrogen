#pragma once

#include <cstddef>
#include <cstdint>

namespace astro {
namespace cuda_abi {

#ifdef _WIN32
#define ASTRO_CUDAAPI __stdcall
#else
#define ASTRO_CUDAAPI
#endif

using CUresult = int;
using CUdevice = int;
using CUdeviceptr = uint64_t;

struct CUctx_st;
struct CUmod_st;
struct CUfunc_st;
struct CUstream_st;

using CUcontext = CUctx_st*;
using CUmodule = CUmod_st*;
using CUfunction = CUfunc_st*;
using CUstream = CUstream_st*;

constexpr CUresult CUDA_SUCCESS = 0;

// Official NVIDIA CUDA Driver API CUdevice_attribute values
constexpr int CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 1;
constexpr int CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK = 8;
constexpr int CU_DEVICE_ATTRIBUTE_WARP_SIZE = 10;
constexpr int CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16;
constexpr int CU_DEVICE_ATTRIBUTE_INTEGRATED = 18;
constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75;
constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76;

// Official NVIDIA CUDA Driver API CUjit_option values
constexpr int CU_JIT_INFO_LOG_BUFFER = 3;
constexpr int CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES = 4;
constexpr int CU_JIT_ERROR_LOG_BUFFER = 5;
constexpr int CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6;
constexpr int CU_JIT_OPTIMIZATION_LEVEL = 7;

// Function pointer typedefs (using _v2 Driver API symbols for 64-bit safety)
using PFN_cuInit = CUresult(ASTRO_CUDAAPI*)(unsigned int flags);
using PFN_cuDriverGetVersion = CUresult(ASTRO_CUDAAPI*)(int* driver_version);
using PFN_cuDeviceGetCount = CUresult(ASTRO_CUDAAPI*)(int* count);
using PFN_cuDeviceGet = CUresult(ASTRO_CUDAAPI*)(CUdevice* device, int ordinal);
using PFN_cuDeviceGetName = CUresult(ASTRO_CUDAAPI*)(char* name, int len, CUdevice dev);
using PFN_cuDeviceGetAttribute = CUresult(ASTRO_CUDAAPI*)(int* pi, int attrib, CUdevice dev);
using PFN_cuDeviceTotalMem_v2 = CUresult(ASTRO_CUDAAPI*)(size_t* bytes, CUdevice dev);
using PFN_cuCtxCreate_v2 = CUresult(ASTRO_CUDAAPI*)(CUcontext* pctx, unsigned int flags, CUdevice dev);
using PFN_cuCtxDestroy_v2 = CUresult(ASTRO_CUDAAPI*)(CUcontext ctx);
using PFN_cuCtxPushCurrent_v2 = CUresult(ASTRO_CUDAAPI*)(CUcontext ctx);
using PFN_cuCtxPopCurrent_v2 = CUresult(ASTRO_CUDAAPI*)(CUcontext* pctx);
using PFN_cuModuleLoadDataEx = CUresult(ASTRO_CUDAAPI*)(
    CUmodule* module, const void* image, unsigned int num_options, int* options, void** option_values);
using PFN_cuModuleUnload = CUresult(ASTRO_CUDAAPI*)(CUmodule hmod);
using PFN_cuModuleGetFunction = CUresult(ASTRO_CUDAAPI*)(CUfunction* hfunc, CUmodule hmod, const char* name);
using PFN_cuMemAlloc_v2 = CUresult(ASTRO_CUDAAPI*)(CUdeviceptr* dptr, size_t bytesize);
using PFN_cuMemFree_v2 = CUresult(ASTRO_CUDAAPI*)(CUdeviceptr dptr);
using PFN_cuMemcpyHtoD_v2 = CUresult(ASTRO_CUDAAPI*)(CUdeviceptr dst_device, const void* src_host, size_t byte_count);
using PFN_cuMemcpyDtoH_v2 = CUresult(ASTRO_CUDAAPI*)(void* dst_host, CUdeviceptr src_device, size_t byte_count);
using PFN_cuLaunchKernel = CUresult(ASTRO_CUDAAPI*)(
    CUfunction f,
    unsigned int grid_dim_x, unsigned int grid_dim_y, unsigned int grid_dim_z,
    unsigned int block_dim_x, unsigned int block_dim_y, unsigned int block_dim_z,
    unsigned int shared_mem_bytes,
    CUstream h_stream,
    void** kernel_params,
    void** extra);
using PFN_cuCtxSynchronize = CUresult(ASTRO_CUDAAPI*)(void);

struct CudaDriverApi {
    PFN_cuInit cuInit = nullptr;
    PFN_cuDriverGetVersion cuDriverGetVersion = nullptr; // optional
    PFN_cuDeviceGetCount cuDeviceGetCount = nullptr;
    PFN_cuDeviceGet cuDeviceGet = nullptr;
    PFN_cuDeviceGetName cuDeviceGetName = nullptr;
    PFN_cuDeviceGetAttribute cuDeviceGetAttribute = nullptr;
    PFN_cuDeviceTotalMem_v2 cuDeviceTotalMem_v2 = nullptr;
    PFN_cuCtxCreate_v2 cuCtxCreate_v2 = nullptr;
    PFN_cuCtxDestroy_v2 cuCtxDestroy_v2 = nullptr;
    PFN_cuCtxPushCurrent_v2 cuCtxPushCurrent_v2 = nullptr;
    PFN_cuCtxPopCurrent_v2 cuCtxPopCurrent_v2 = nullptr;
    PFN_cuModuleLoadDataEx cuModuleLoadDataEx = nullptr;
    PFN_cuModuleUnload cuModuleUnload = nullptr;
    PFN_cuModuleGetFunction cuModuleGetFunction = nullptr;
    PFN_cuMemAlloc_v2 cuMemAlloc_v2 = nullptr;
    PFN_cuMemFree_v2 cuMemFree_v2 = nullptr;
    PFN_cuMemcpyHtoD_v2 cuMemcpyHtoD_v2 = nullptr;
    PFN_cuMemcpyDtoH_v2 cuMemcpyDtoH_v2 = nullptr;
    PFN_cuLaunchKernel cuLaunchKernel = nullptr;
    PFN_cuCtxSynchronize cuCtxSynchronize = nullptr;

    bool all_required_loaded() const {
        return cuInit && cuDeviceGetCount && cuDeviceGet && cuDeviceGetName &&
               cuDeviceGetAttribute && cuDeviceTotalMem_v2 && cuCtxCreate_v2 &&
               cuCtxDestroy_v2 && cuCtxPushCurrent_v2 && cuCtxPopCurrent_v2 &&
               cuModuleLoadDataEx && cuModuleUnload && cuModuleGetFunction &&
               cuMemAlloc_v2 && cuMemFree_v2 && cuMemcpyHtoD_v2 &&
               cuMemcpyDtoH_v2 && cuLaunchKernel && cuCtxSynchronize;
    }
};

} // namespace cuda_abi
} // namespace astro
