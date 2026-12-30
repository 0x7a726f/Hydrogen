#pragma once

#include <cstddef>
#include <cstdint>

namespace astro {
namespace opencl_abi {

#ifdef _WIN32
#define ASTRO_CL_API_CALL __stdcall
#else
#define ASTRO_CL_API_CALL
#endif

using cl_int = int32_t;
using cl_uint = uint32_t;
using cl_ulong = uint64_t;
using cl_bool = cl_uint;
using cl_bitfield = cl_ulong;
using cl_device_type = cl_bitfield;
using cl_platform_info = cl_uint;
using cl_device_info = cl_uint;
using cl_context_properties = intptr_t;
using cl_command_queue_properties = cl_bitfield;
using cl_mem_flags = cl_bitfield;
using cl_program_build_info = cl_uint;

struct _cl_platform_id;
struct _cl_device_id;
struct _cl_context;
struct _cl_command_queue;
struct _cl_mem;
struct _cl_program;
struct _cl_kernel;
struct _cl_event;

using cl_platform_id = _cl_platform_id*;
using cl_device_id = _cl_device_id*;
using cl_context = _cl_context*;
using cl_command_queue = _cl_command_queue*;
using cl_mem = _cl_mem*;
using cl_program = _cl_program*;
using cl_kernel = _cl_kernel*;
using cl_event = _cl_event*;

// Error codes & booleans
constexpr cl_int CL_SUCCESS = 0;
constexpr cl_int CL_DEVICE_NOT_FOUND = -1;
constexpr cl_bool CL_FALSE = 0;
constexpr cl_bool CL_TRUE = 1;

// Device types
constexpr cl_device_type CL_DEVICE_TYPE_DEFAULT = (1ULL << 0);
constexpr cl_device_type CL_DEVICE_TYPE_CPU = (1ULL << 1);
constexpr cl_device_type CL_DEVICE_TYPE_GPU = (1ULL << 2);
constexpr cl_device_type CL_DEVICE_TYPE_ACCELERATOR = (1ULL << 3);
constexpr cl_device_type CL_DEVICE_TYPE_ALL = 0xFFFFFFFFULL;

// Platform info
constexpr cl_platform_info CL_PLATFORM_VERSION = 0x0901;
constexpr cl_platform_info CL_PLATFORM_NAME = 0x0902;
constexpr cl_platform_info CL_PLATFORM_VENDOR = 0x0903;

// Device info
constexpr cl_device_info CL_DEVICE_TYPE = 0x1000;
constexpr cl_device_info CL_DEVICE_VENDOR_ID = 0x1001;
constexpr cl_device_info CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002;
constexpr cl_device_info CL_DEVICE_MAX_WORK_GROUP_SIZE = 0x1004;
constexpr cl_device_info CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F;
constexpr cl_device_info CL_DEVICE_LOCAL_MEM_SIZE = 0x1023;
constexpr cl_device_info CL_DEVICE_AVAILABLE = 0x1027;
constexpr cl_device_info CL_DEVICE_COMPILER_AVAILABLE = 0x1028;
constexpr cl_device_info CL_DEVICE_NAME = 0x102B;
constexpr cl_device_info CL_DEVICE_VENDOR = 0x102C;
constexpr cl_device_info CL_DRIVER_VERSION = 0x102D;
constexpr cl_device_info CL_DEVICE_VERSION = 0x102F;
constexpr cl_device_info CL_DEVICE_HOST_UNIFIED_MEMORY = 0x1035;

// Memory flags
constexpr cl_mem_flags CL_MEM_READ_WRITE = (1ULL << 0);
constexpr cl_mem_flags CL_MEM_WRITE_ONLY = (1ULL << 1);
constexpr cl_mem_flags CL_MEM_READ_ONLY = (1ULL << 2);
constexpr cl_mem_flags CL_MEM_COPY_HOST_PTR = (1ULL << 5);

// Program build info
constexpr cl_program_build_info CL_PROGRAM_BUILD_LOG = 0x1183;

// OpenCL 1.2 function pointer typedefs
using PFN_clGetPlatformIDs = cl_int(ASTRO_CL_API_CALL*)(
    cl_uint num_entries, cl_platform_id* platforms, cl_uint* num_platforms);
using PFN_clGetPlatformInfo = cl_int(ASTRO_CL_API_CALL*)(
    cl_platform_id platform, cl_platform_info param_name,
    size_t param_value_size, void* param_value, size_t* param_value_size_ret);
using PFN_clGetDeviceIDs = cl_int(ASTRO_CL_API_CALL*)(
    cl_platform_id platform, cl_device_type device_type,
    cl_uint num_entries, cl_device_id* devices, cl_uint* num_devices);
using PFN_clGetDeviceInfo = cl_int(ASTRO_CL_API_CALL*)(
    cl_device_id device, cl_device_info param_name,
    size_t param_value_size, void* param_value, size_t* param_value_size_ret);
using PFN_clCreateContext = cl_context(ASTRO_CL_API_CALL*)(
    const cl_context_properties* properties,
    cl_uint num_devices, const cl_device_id* devices,
    void(ASTRO_CL_API_CALL* pfn_notify)(const char*, const void*, size_t, void*),
    void* user_data, cl_int* errcode_ret);
using PFN_clReleaseContext = cl_int(ASTRO_CL_API_CALL*)(cl_context context);
using PFN_clCreateCommandQueue = cl_command_queue(ASTRO_CL_API_CALL*)(
    cl_context context, cl_device_id device,
    cl_command_queue_properties properties, cl_int* errcode_ret);
using PFN_clReleaseCommandQueue = cl_int(ASTRO_CL_API_CALL*)(cl_command_queue command_queue);
using PFN_clCreateBuffer = cl_mem(ASTRO_CL_API_CALL*)(
    cl_context context, cl_mem_flags flags, size_t size, void* host_ptr, cl_int* errcode_ret);
using PFN_clReleaseMemObject = cl_int(ASTRO_CL_API_CALL*)(cl_mem memobj);
using PFN_clEnqueueWriteBuffer = cl_int(ASTRO_CL_API_CALL*)(
    cl_command_queue command_queue, cl_mem buffer, cl_bool blocking_write,
    size_t offset, size_t size, const void* ptr,
    cl_uint num_events_in_wait_list, const cl_event* event_wait_list, cl_event* event);
using PFN_clEnqueueReadBuffer = cl_int(ASTRO_CL_API_CALL*)(
    cl_command_queue command_queue, cl_mem buffer, cl_bool blocking_read,
    size_t offset, size_t size, void* ptr,
    cl_uint num_events_in_wait_list, const cl_event* event_wait_list, cl_event* event);
using PFN_clCreateProgramWithSource = cl_program(ASTRO_CL_API_CALL*)(
    cl_context context, cl_uint count, const char** strings,
    const size_t* lengths, cl_int* errcode_ret);
using PFN_clBuildProgram = cl_int(ASTRO_CL_API_CALL*)(
    cl_program program, cl_uint num_devices, const cl_device_id* device_list,
    const char* options,
    void(ASTRO_CL_API_CALL* pfn_notify)(cl_program, void*), void* user_data);
using PFN_clGetProgramBuildInfo = cl_int(ASTRO_CL_API_CALL*)(
    cl_program program, cl_device_id device, cl_program_build_info param_name,
    size_t param_value_size, void* param_value, size_t* param_value_size_ret);
using PFN_clReleaseProgram = cl_int(ASTRO_CL_API_CALL*)(cl_program program);
using PFN_clCreateKernel = cl_kernel(ASTRO_CL_API_CALL*)(
    cl_program program, const char* kernel_name, cl_int* errcode_ret);
using PFN_clReleaseKernel = cl_int(ASTRO_CL_API_CALL*)(cl_kernel kernel);
using PFN_clSetKernelArg = cl_int(ASTRO_CL_API_CALL*)(
    cl_kernel kernel, cl_uint arg_index, size_t arg_size, const void* arg_value);
using PFN_clEnqueueNDRangeKernel = cl_int(ASTRO_CL_API_CALL*)(
    cl_command_queue command_queue, cl_kernel kernel, cl_uint work_dim,
    const size_t* global_work_offset, const size_t* global_work_size,
    const size_t* local_work_size,
    cl_uint num_events_in_wait_list, const cl_event* event_wait_list, cl_event* event);
using PFN_clFinish = cl_int(ASTRO_CL_API_CALL*)(cl_command_queue command_queue);

struct OpenCLApi {
    PFN_clGetPlatformIDs clGetPlatformIDs = nullptr;
    PFN_clGetPlatformInfo clGetPlatformInfo = nullptr;
    PFN_clGetDeviceIDs clGetDeviceIDs = nullptr;
    PFN_clGetDeviceInfo clGetDeviceInfo = nullptr;
    PFN_clCreateContext clCreateContext = nullptr;
    PFN_clReleaseContext clReleaseContext = nullptr;
    PFN_clCreateCommandQueue clCreateCommandQueue = nullptr;
    PFN_clReleaseCommandQueue clReleaseCommandQueue = nullptr;
    PFN_clCreateBuffer clCreateBuffer = nullptr;
    PFN_clReleaseMemObject clReleaseMemObject = nullptr;
    PFN_clEnqueueWriteBuffer clEnqueueWriteBuffer = nullptr;
    PFN_clEnqueueReadBuffer clEnqueueReadBuffer = nullptr;
    PFN_clCreateProgramWithSource clCreateProgramWithSource = nullptr;
    PFN_clBuildProgram clBuildProgram = nullptr;
    PFN_clGetProgramBuildInfo clGetProgramBuildInfo = nullptr;
    PFN_clReleaseProgram clReleaseProgram = nullptr;
    PFN_clCreateKernel clCreateKernel = nullptr;
    PFN_clReleaseKernel clReleaseKernel = nullptr;
    PFN_clSetKernelArg clSetKernelArg = nullptr;
    PFN_clEnqueueNDRangeKernel clEnqueueNDRangeKernel = nullptr;
    PFN_clFinish clFinish = nullptr;

    bool all_required_loaded() const {
        return clGetPlatformIDs && clGetPlatformInfo && clGetDeviceIDs &&
               clGetDeviceInfo && clCreateContext && clReleaseContext &&
               clCreateCommandQueue && clReleaseCommandQueue && clCreateBuffer &&
               clReleaseMemObject && clEnqueueWriteBuffer && clEnqueueReadBuffer &&
               clCreateProgramWithSource && clBuildProgram && clGetProgramBuildInfo &&
               clReleaseProgram && clCreateKernel && clReleaseKernel &&
               clSetKernelArg && clEnqueueNDRangeKernel && clFinish;
    }
};

} // namespace opencl_abi
} // namespace astro
