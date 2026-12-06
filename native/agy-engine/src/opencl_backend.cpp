#include "opencl_backend.hpp"

#include <cstdio>
#include <cstring>
#include <dlfcn.h>

namespace agy {

namespace {

// Minimal OpenCL 1.2 C ABI definitions (loaded dynamically from /vendor/lib64/libOpenCL.so)
using cl_int = int32_t;
using cl_uint = uint32_t;
using cl_ulong = uint64_t;
using cl_bool = cl_uint;
using cl_bitfield = cl_ulong;
using cl_platform_id = void*;
using cl_device_id = void*;
using cl_context = void*;
using cl_command_queue = void*;
using cl_mem = void*;
using cl_program = void*;
using cl_kernel = void*;
using cl_event = void*;

constexpr cl_int CL_SUCCESS = 0;
constexpr cl_bitfield CL_DEVICE_TYPE_GPU = (1 << 2);
constexpr cl_uint CL_DEVICE_NAME = 0x102B;
constexpr cl_bitfield CL_MEM_READ_WRITE = (1 << 0);
constexpr cl_bitfield CL_MEM_WRITE_ONLY = (1 << 1);
constexpr cl_bitfield CL_MEM_READ_ONLY  = (1 << 2);
constexpr cl_bitfield CL_MEM_COPY_HOST_PTR = (1 << 5);
constexpr cl_bool CL_TRUE = 1;
constexpr cl_bool CL_FALSE = 0;

using fn_clGetPlatformIDs = cl_int (*)(cl_uint, cl_platform_id*, cl_uint*);
using fn_clGetDeviceIDs = cl_int (*)(cl_platform_id, cl_bitfield, cl_uint, cl_device_id*, cl_uint*);
using fn_clGetDeviceInfo = cl_int (*)(cl_device_id, cl_uint, size_t, void*, size_t*);
using fn_clCreateContext = cl_context (*)(const intptr_t*, cl_uint, const cl_device_id*, void*, void*, cl_int*);
using fn_clCreateCommandQueue = cl_command_queue (*)(cl_context, cl_device_id, cl_bitfield, cl_int*);
using fn_clCreateProgramWithSource = cl_program (*)(cl_context, cl_uint, const char**, const size_t*, cl_int*);
using fn_clBuildProgram = cl_int (*)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*);
using fn_clCreateKernel = cl_kernel (*)(cl_program, const char*, cl_int*);
using fn_clCreateBuffer = cl_mem (*)(cl_context, cl_bitfield, size_t, void*, cl_int*);
using fn_clSetKernelArg = cl_int (*)(cl_kernel, cl_uint, size_t, const void*);
using fn_clEnqueueWriteBuffer = cl_int (*)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void*, cl_uint, const cl_event*, cl_event*);
using fn_clEnqueueReadBuffer = cl_int (*)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, void*, cl_uint, const cl_event*, cl_event*);
using fn_clEnqueueNDRangeKernel = cl_int (*)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*);
using fn_clReleaseMemObject = cl_int (*)(cl_mem);
using fn_clReleaseKernel = cl_int (*)(cl_kernel);
using fn_clReleaseProgram = cl_int (*)(cl_program);
using fn_clReleaseCommandQueue = cl_int (*)(cl_command_queue);
using fn_clReleaseContext = cl_int (*)(cl_context);

struct ClApi {
    fn_clGetPlatformIDs getPlatformIDs = nullptr;
    fn_clGetDeviceIDs getDeviceIDs = nullptr;
    fn_clGetDeviceInfo getDeviceInfo = nullptr;
    fn_clCreateContext createContext = nullptr;
    fn_clCreateCommandQueue createCommandQueue = nullptr;
    fn_clCreateProgramWithSource createProgramWithSource = nullptr;
    fn_clBuildProgram buildProgram = nullptr;
    fn_clCreateKernel createKernel = nullptr;
    fn_clCreateBuffer createBuffer = nullptr;
    fn_clSetKernelArg setKernelArg = nullptr;
    fn_clEnqueueWriteBuffer enqueueWriteBuffer = nullptr;
    fn_clEnqueueReadBuffer enqueueReadBuffer = nullptr;
    fn_clEnqueueNDRangeKernel enqueueNDRangeKernel = nullptr;
    fn_clReleaseMemObject releaseMemObject = nullptr;
    fn_clReleaseKernel releaseKernel = nullptr;
    fn_clReleaseProgram releaseProgram = nullptr;
    fn_clReleaseCommandQueue releaseCommandQueue = nullptr;
    fn_clReleaseContext releaseContext = nullptr;
};

ClApi g_cl;

// Embedded Adreno-optimized OpenCL kernels with PURE FP32 accumulators (Gemma-3 overflow-proof!)
// Exact IEEE-754 FP16->FP32 bit conversion avoids Adreno vload_half(ushort*) aliasing bugs.
const char* kOpenClSource = R"CL(
inline float load_fp16_as_f32(__global const uchar* p) {
    uint h = (uint)p[0] | ((uint)p[1] << 8);
    uint sign = (h & 0x8000u) << 16;
    uint exp  = (h >> 10) & 0x1Fu;
    uint mant = h & 0x03FFu;
    uint bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return as_float(bits);
}

__kernel void q4_0_gemv_f32(
    __global const uchar* W,
    __global const float* X,
    __global float* Y,
    const int rows,
    const int nb)
{
    const int row = get_group_id(0);
    const int lid = get_local_id(0);
    const int lsz = get_local_size(0);
    if (row >= rows) return;

    const ulong row_off = (ulong)row * (ulong)nb * 18UL;
    float sum = 0.0f;

    for (int b = lid; b < nb; b += lsz) {
        __global const uchar* blk = W + row_off + (ulong)b * 18UL;
        const float d = load_fp16_as_f32(blk);
        __global const uchar* qs = blk + 2;
        __global const float* xb = X + b * 32;

        float acc = 0.0f;
        #pragma unroll 4
        for (int j = 0; j < 16; ++j) {
            uchar q = qs[j];
            float v0 = (float)((int)(q & 0x0Fu) - 8);
            float v1 = (float)((int)(q >> 4) - 8);
            acc = fma(v0, xb[j], acc);
            acc = fma(v1, xb[j + 16], acc);
        }
        sum = fma(acc, d, sum);
    }

    __local float lmem[64];
    lmem[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = lsz >> 1; s > 0; s >>= 1) {
        if (lid < s) lmem[lid] += lmem[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) Y[row] = lmem[0];
}

__kernel void q8_0_gemv_f32(
    __global const uchar* W,
    __global const float* X,
    __global float* Y,
    const int rows,
    const int nb)
{
    const int row = get_group_id(0);
    const int lid = get_local_id(0);
    const int lsz = get_local_size(0);
    if (row >= rows) return;

    const ulong row_off = (ulong)row * (ulong)nb * 34UL;
    float sum = 0.0f;

    for (int b = lid; b < nb; b += lsz) {
        __global const uchar* blk = W + row_off + (ulong)b * 34UL;
        const float d = load_fp16_as_f32(blk);
        __global const char* qs = (__global const char*)(blk + 2);
        __global const float* xb = X + b * 32;

        float acc = 0.0f;
        #pragma unroll 4
        for (int j = 0; j < 32; ++j) {
            acc = fma((float)qs[j], xb[j], acc);
        }
        sum = fma(acc, d, sum);
    }

    __local float lmem[64];
    lmem[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = lsz >> 1; s > 0; s >>= 1) {
        if (lid < s) lmem[lid] += lmem[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) Y[row] = lmem[0];
}

// Batched Q4_0 GEMM: 2D grid (row, token_b) — loads weights across Adreno's L2 cache for all B tokens
__kernel void q4_0_gemm_f32(
    __global const uchar* W,
    __global const float* X,
    __global float* Y,
    const int B,
    const int rows,
    const int nb)
{
    const int row = get_group_id(0);
    const int tok = get_group_id(1);
    const int lid = get_local_id(0);
    const int lsz = get_local_size(0);
    if (row >= rows || tok >= B) return;

    const ulong row_off = (ulong)row * (ulong)nb * 18UL;
    __global const float* x_tok = X + (ulong)tok * (ulong)(nb * 32);
    float sum = 0.0f;

    for (int b = lid; b < nb; b += lsz) {
        __global const uchar* blk = W + row_off + (ulong)b * 18UL;
        const float d = load_fp16_as_f32(blk);
        __global const uchar* qs = blk + 2;
        __global const float* xb = x_tok + b * 32;

        float acc = 0.0f;
        #pragma unroll 4
        for (int j = 0; j < 16; ++j) {
            uchar q = qs[j];
            acc = fma((float)((int)(q & 0x0Fu) - 8), xb[j], acc);
            acc = fma((float)((int)(q >> 4) - 8), xb[j + 16], acc);
        }
        sum = fma(acc, d, sum);
    }

    __local float lmem[64];
    lmem[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = lsz >> 1; s > 0; s >>= 1) {
        if (lid < s) lmem[lid] += lmem[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) Y[(ulong)tok * (ulong)rows + (ulong)row] = lmem[0];
}

__kernel void q8_0_gemm_f32(
    __global const uchar* W,
    __global const float* X,
    __global float* Y,
    const int B,
    const int rows,
    const int nb)
{
    const int row = get_group_id(0);
    const int tok = get_group_id(1);
    const int lid = get_local_id(0);
    const int lsz = get_local_size(0);
    if (row >= rows || tok >= B) return;

    const ulong row_off = (ulong)row * (ulong)nb * 34UL;
    __global const float* x_tok = X + (ulong)tok * (ulong)(nb * 32);
    float sum = 0.0f;

    for (int b = lid; b < nb; b += lsz) {
        __global const uchar* blk = W + row_off + (ulong)b * 34UL;
        const float d = load_fp16_as_f32(blk);
        __global const char* qs = (__global const char*)(blk + 2);
        __global const float* xb = x_tok + b * 32;

        float acc = 0.0f;
        #pragma unroll 4
        for (int j = 0; j < 32; ++j) {
            acc = fma((float)qs[j], xb[j], acc);
        }
        sum = fma(acc, d, sum);
    }

    __local float lmem[64];
    lmem[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = lsz >> 1; s > 0; s >>= 1) {
        if (lid < s) lmem[lid] += lmem[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) Y[(ulong)tok * (ulong)rows + (ulong)row] = lmem[0];
}
)CL";

} // namespace

OpenClBackend::~OpenClBackend() { shutdown(); }

bool OpenClBackend::init(std::string& info_out) {
    shutdown();
    static const char* kPaths[] = {
        "/vendor/lib64/libOpenCL.so",
        "/system/vendor/lib64/libOpenCL.so",
        "libOpenCL.so"
    };
    for (const char* p : kPaths) {
        lib_ = ::dlopen(p, RTLD_LAZY);
        if (lib_) break;
    }
    if (!lib_) {
        info_out = "libOpenCL.so not available on this device";
        return false;
    }

    auto sym = [&](const char* name) -> void* { return ::dlsym(lib_, name); };
    g_cl.getPlatformIDs          = reinterpret_cast<fn_clGetPlatformIDs>(sym("clGetPlatformIDs"));
    g_cl.getDeviceIDs            = reinterpret_cast<fn_clGetDeviceIDs>(sym("clGetDeviceIDs"));
    g_cl.getDeviceInfo           = reinterpret_cast<fn_clGetDeviceInfo>(sym("clGetDeviceInfo"));
    g_cl.createContext           = reinterpret_cast<fn_clCreateContext>(sym("clCreateContext"));
    g_cl.createCommandQueue      = reinterpret_cast<fn_clCreateCommandQueue>(sym("clCreateCommandQueue"));
    g_cl.createProgramWithSource = reinterpret_cast<fn_clCreateProgramWithSource>(sym("clCreateProgramWithSource"));
    g_cl.buildProgram            = reinterpret_cast<fn_clBuildProgram>(sym("clBuildProgram"));
    g_cl.createKernel            = reinterpret_cast<fn_clCreateKernel>(sym("clCreateKernel"));
    g_cl.createBuffer            = reinterpret_cast<fn_clCreateBuffer>(sym("clCreateBuffer"));
    g_cl.setKernelArg            = reinterpret_cast<fn_clSetKernelArg>(sym("clSetKernelArg"));
    g_cl.enqueueWriteBuffer      = reinterpret_cast<fn_clEnqueueWriteBuffer>(sym("clEnqueueWriteBuffer"));
    g_cl.enqueueReadBuffer       = reinterpret_cast<fn_clEnqueueReadBuffer>(sym("clEnqueueReadBuffer"));
    g_cl.enqueueNDRangeKernel    = reinterpret_cast<fn_clEnqueueNDRangeKernel>(sym("clEnqueueNDRangeKernel"));
    g_cl.releaseMemObject        = reinterpret_cast<fn_clReleaseMemObject>(sym("clReleaseMemObject"));
    g_cl.releaseKernel           = reinterpret_cast<fn_clReleaseKernel>(sym("clReleaseKernel"));
    g_cl.releaseProgram          = reinterpret_cast<fn_clReleaseProgram>(sym("clReleaseProgram"));
    g_cl.releaseCommandQueue     = reinterpret_cast<fn_clReleaseCommandQueue>(sym("clReleaseCommandQueue"));
    g_cl.releaseContext          = reinterpret_cast<fn_clReleaseContext>(sym("clReleaseContext"));

    if (!g_cl.getPlatformIDs || !g_cl.getDeviceIDs || !g_cl.createContext || !g_cl.createCommandQueue ||
        !g_cl.createProgramWithSource || !g_cl.buildProgram || !g_cl.createKernel || !g_cl.createBuffer ||
        !g_cl.setKernelArg || !g_cl.enqueueWriteBuffer || !g_cl.enqueueReadBuffer || !g_cl.enqueueNDRangeKernel) {
        info_out = "Incomplete OpenCL driver symbols";
        shutdown();
        return false;
    }

    cl_platform_id plat = nullptr;
    cl_uint n_plat = 0;
    if (g_cl.getPlatformIDs(1, &plat, &n_plat) != CL_SUCCESS || n_plat == 0) {
        info_out = "No OpenCL platform found";
        shutdown();
        return false;
    }
    cl_device_id dev = nullptr;
    cl_uint n_dev = 0;
    if (g_cl.getDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, &n_dev) != CL_SUCCESS || n_dev == 0) {
        info_out = "No OpenCL GPU device found";
        shutdown();
        return false;
    }
    char dname[256] = {};
    if (g_cl.getDeviceInfo) {
        g_cl.getDeviceInfo(dev, CL_DEVICE_NAME, sizeof(dname) - 1, dname, nullptr);
    }
    device_name_ = dname[0] ? dname : "Adreno OpenCL GPU";

    cl_int err = CL_SUCCESS;
    ctx_ = g_cl.createContext(nullptr, 1, &dev, nullptr, nullptr, &err);
    if (!ctx_ || err != CL_SUCCESS) {
        info_out = "clCreateContext failed";
        shutdown();
        return false;
    }
    queue_ = g_cl.createCommandQueue(ctx_, dev, 0, &err);
    if (!queue_ || err != CL_SUCCESS) {
        info_out = "clCreateCommandQueue failed";
        shutdown();
        return false;
    }
    const char* src = kOpenClSource;
    const size_t len = std::strlen(kOpenClSource);
    program_ = g_cl.createProgramWithSource(ctx_, 1, &src, &len, &err);
    if (!program_ || err != CL_SUCCESS) {
        info_out = "clCreateProgramWithSource failed";
        shutdown();
        return false;
    }
    err = g_cl.buildProgram(program_, 1, &dev, "-cl-mad-enable", nullptr, nullptr);
    if (err != CL_SUCCESS) {
        info_out = "clBuildProgram failed (code " + std::to_string(err) + ")";
        shutdown();
        return false;
    }
    k_q4_0_ = g_cl.createKernel(program_, "q4_0_gemv_f32", &err);
    k_q8_0_ = g_cl.createKernel(program_, "q8_0_gemv_f32", &err);
    k_q4_0_gemm_ = g_cl.createKernel(program_, "q4_0_gemm_f32", &err);
    k_q8_0_gemm_ = g_cl.createKernel(program_, "q8_0_gemm_f32", &err);
    if (!k_q4_0_ || !k_q8_0_ || !k_q4_0_gemm_ || !k_q8_0_gemm_) {
        info_out = "clCreateKernel failed";
        shutdown();
        return false;
    }

    ready_ = true;
    info_out = device_name_;
    return true;
}

void OpenClBackend::shutdown() {
    if (g_cl.releaseMemObject) {
        for (auto& [_, mem] : buffers_) {
            if (mem) g_cl.releaseMemObject(mem);
        }
        if (x_buf_) g_cl.releaseMemObject(x_buf_);
        if (y_buf_) g_cl.releaseMemObject(y_buf_);
    }
    buffers_.clear();
    x_buf_ = nullptr;
    y_buf_ = nullptr;
    x_buf_bytes_ = 0;
    y_buf_bytes_ = 0;
    uploaded_bytes_ = 0;

    if (k_q4_0_ && g_cl.releaseKernel) g_cl.releaseKernel(k_q4_0_);
    if (k_q8_0_ && g_cl.releaseKernel) g_cl.releaseKernel(k_q8_0_);
    if (k_q4_0_gemm_ && g_cl.releaseKernel) g_cl.releaseKernel(k_q4_0_gemm_);
    if (k_q8_0_gemm_ && g_cl.releaseKernel) g_cl.releaseKernel(k_q8_0_gemm_);
    if (program_ && g_cl.releaseProgram) g_cl.releaseProgram(program_);
    if (queue_ && g_cl.releaseCommandQueue) g_cl.releaseCommandQueue(queue_);
    if (ctx_ && g_cl.releaseContext) g_cl.releaseContext(ctx_);
    k_q4_0_ = k_q8_0_ = k_q4_0_gemm_ = k_q8_0_gemm_ = program_ = queue_ = ctx_ = nullptr;
    ready_ = false;
    if (lib_) {
        ::dlclose(lib_);
        lib_ = nullptr;
    }
}

bool OpenClBackend::upload_tensor(const TensorView* tv) {
    if (!ready_ || !tv || !tv->data || tv->nbytes == 0) return false;
    if (tv->type != GgmlType::Q4_0 && tv->type != GgmlType::Q8_0) return false;
    if (buffers_.count(tv)) return true;

    cl_int err = CL_SUCCESS;
    cl_mem mem = g_cl.createBuffer(
        ctx_,
        CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
        tv->nbytes,
        const_cast<uint8_t*>(tv->data),
        &err
    );
    if (!mem || err != CL_SUCCESS) return false;
    buffers_[tv] = mem;
    uploaded_bytes_ += tv->nbytes;
    return true;
}

bool OpenClBackend::has_tensor(const TensorView* tv) const {
    return tv && buffers_.count(tv) > 0;
}

bool OpenClBackend::ensure_io_buffers(size_t x_bytes, size_t y_bytes) {
    cl_int err = CL_SUCCESS;
    if (x_bytes > x_buf_bytes_) {
        if (x_buf_) g_cl.releaseMemObject(x_buf_);
        x_buf_ = g_cl.createBuffer(ctx_, CL_MEM_READ_ONLY, x_bytes, nullptr, &err);
        if (!x_buf_ || err != CL_SUCCESS) { x_buf_bytes_ = 0; return false; }
        x_buf_bytes_ = x_bytes;
    }
    if (y_bytes > y_buf_bytes_) {
        if (y_buf_) g_cl.releaseMemObject(y_buf_);
        y_buf_ = g_cl.createBuffer(ctx_, CL_MEM_WRITE_ONLY, y_bytes, nullptr, &err);
        if (!y_buf_ || err != CL_SUCCESS) { y_buf_bytes_ = 0; return false; }
        y_buf_bytes_ = y_bytes;
    }
    return true;
}

bool OpenClBackend::matvec(const TensorView* tv, const float* x, float* y, int rows, int cols) {
    if (!ready_ || !tv) return false;
    auto it = buffers_.find(tv);
    if (it == buffers_.end()) return false;

    cl_kernel kern = (tv->type == GgmlType::Q4_0) ? k_q4_0_ : k_q8_0_;
    const size_t x_bytes = static_cast<size_t>(cols) * sizeof(float);
    const size_t y_bytes = static_cast<size_t>(rows) * sizeof(float);
    if (!ensure_io_buffers(x_bytes, y_bytes)) return false;

    if (g_cl.enqueueWriteBuffer(queue_, x_buf_, CL_FALSE, 0, x_bytes, x, 0, nullptr, nullptr) != CL_SUCCESS) {
        return false;
    }
    cl_mem w_buf = it->second;
    const int nb = cols / 32;
    g_cl.setKernelArg(kern, 0, sizeof(cl_mem), &w_buf);
    g_cl.setKernelArg(kern, 1, sizeof(cl_mem), &x_buf_);
    g_cl.setKernelArg(kern, 2, sizeof(cl_mem), &y_buf_);
    g_cl.setKernelArg(kern, 3, sizeof(int), &rows);
    g_cl.setKernelArg(kern, 4, sizeof(int), &nb);

    const size_t local = 64;
    const size_t global = static_cast<size_t>(rows) * local;
    if (g_cl.enqueueNDRangeKernel(queue_, kern, 1, nullptr, &global, &local, 0, nullptr, nullptr) != CL_SUCCESS) {
        return false;
    }
    return g_cl.enqueueReadBuffer(queue_, y_buf_, CL_TRUE, 0, y_bytes, y, 0, nullptr, nullptr) == CL_SUCCESS;
}

bool OpenClBackend::matmul_batch(const TensorView* tv, const float* X, float* Y, int B, int rows, int cols) {
    if (B == 1) return matvec(tv, X, Y, rows, cols);
    if (!ready_ || !tv) return false;
    auto it = buffers_.find(tv);
    if (it == buffers_.end()) return false;

    cl_kernel kern = (tv->type == GgmlType::Q4_0) ? k_q4_0_gemm_ : k_q8_0_gemm_;
    const size_t x_bytes = static_cast<size_t>(B) * static_cast<size_t>(cols) * sizeof(float);
    const size_t y_bytes = static_cast<size_t>(B) * static_cast<size_t>(rows) * sizeof(float);
    if (!ensure_io_buffers(x_bytes, y_bytes)) return false;

    if (g_cl.enqueueWriteBuffer(queue_, x_buf_, CL_FALSE, 0, x_bytes, X, 0, nullptr, nullptr) != CL_SUCCESS) {
        return false;
    }
    cl_mem w_buf = it->second;
    const int nb = cols / 32;
    g_cl.setKernelArg(kern, 0, sizeof(cl_mem), &w_buf);
    g_cl.setKernelArg(kern, 1, sizeof(cl_mem), &x_buf_);
    g_cl.setKernelArg(kern, 2, sizeof(cl_mem), &y_buf_);
    g_cl.setKernelArg(kern, 3, sizeof(int), &B);
    g_cl.setKernelArg(kern, 4, sizeof(int), &rows);
    g_cl.setKernelArg(kern, 5, sizeof(int), &nb);

    const size_t local[2] = {64, 1};
    const size_t global[2] = {static_cast<size_t>(rows) * 64, static_cast<size_t>(B)};
    if (g_cl.enqueueNDRangeKernel(queue_, kern, 2, nullptr, global, local, 0, nullptr, nullptr) != CL_SUCCESS) {
        return false;
    }
    return g_cl.enqueueReadBuffer(queue_, y_buf_, CL_TRUE, 0, y_bytes, Y, 0, nullptr, nullptr) == CL_SUCCESS;
}

} // namespace agy
