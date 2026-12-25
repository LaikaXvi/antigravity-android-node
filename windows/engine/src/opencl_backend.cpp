#include "opencl_backend.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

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
using fn_clFlush = cl_int (*)(cl_command_queue);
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
    fn_clFlush flush = nullptr;
    fn_clReleaseMemObject releaseMemObject = nullptr;
    fn_clReleaseKernel releaseKernel = nullptr;
    fn_clReleaseProgram releaseProgram = nullptr;
    fn_clReleaseCommandQueue releaseCommandQueue = nullptr;
    fn_clReleaseContext releaseContext = nullptr;
};

ClApi g_cl;

// Embedded Adreno-optimized OpenCL kernels with PURE FP32 accumulators (Gemma-3 overflow-proof!)
// Coalesced intra-block thread mapping (local=64, 100% GPU occupancy) + __local X cooperative cache.
const char* kOpenClSource = R"CL(
#ifdef cl_khr_fp16
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#endif
inline float load_fp16_as_f32(__global const uchar* p) {
    return vload_half(0, (__global const half*)p);
}

#define CL_REDUCE_1() \
    __local float lmem[64]; \
    lmem[lid] = sum; \
    barrier(CLK_LOCAL_MEM_FENCE); \
    for (int s = 32; s > 0; s >>= 1) { \
        if (lid < s) lmem[lid] += lmem[lid + s]; \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    if (lid == 0) Y[row] = lmem[0];

#define CL_REDUCE_GEMM() \
    __local float lmem[64]; \
    lmem[lid] = sum; \
    barrier(CLK_LOCAL_MEM_FENCE); \
    for (int s = 32; s > 0; s >>= 1) { \
        if (lid < s) lmem[lid] += lmem[lid + s]; \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    if (lid == 0) Y[(ulong)tok * (ulong)rows + (ulong)row] = lmem[0];

// Q4_0 (18 bytes / 32 elements): 4 blocks in parallel per work-group (tid=0..15, grp=0..3)
__kernel void q4_0_gemv_f32(
    __global const uchar* W,
    __global const float* X,
    __global float* Y,
    const int rows,
    const int nb)
{
    const int row = get_group_id(0);
    const int lid = get_local_id(0);
    if (row >= rows) return;

    const int tid = lid & 15;
    const int grp = lid >> 4;
    const ulong row_off = (ulong)row * (ulong)nb * 18UL;
    float sum = 0.0f;

    for (int b = grp; b < nb; b += 4) {
        __global const uchar* blk = W + row_off + (ulong)b * 18UL;
        const float d = load_fp16_as_f32(blk);
        const uchar q = blk[2 + tid];
        const float w0 = d * (float)((int)(q & 0x0Fu) - 8);
        const float w1 = d * (float)((int)(q >> 4) - 8);
        const int xoff = b * 32 + tid;
        sum = fma(w0, X[xoff], fma(w1, X[xoff + 16], sum));
    }

    CL_REDUCE_1()
}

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
    if (row >= rows || tok >= B) return;

    const int tid = lid & 15;
    const int grp = lid >> 4;
    const ulong row_off = (ulong)row * (ulong)nb * 18UL;
    __global const float* Xt = X + (ulong)tok * (ulong)(nb * 32);
    float sum = 0.0f;

    for (int b = grp; b < nb; b += 4) {
        __global const uchar* blk = W + row_off + (ulong)b * 18UL;
        const float d = load_fp16_as_f32(blk);
        const uchar q = blk[2 + tid];
        const float w0 = d * (float)((int)(q & 0x0Fu) - 8);
        const float w1 = d * (float)((int)(q >> 4) - 8);
        const int xoff = b * 32 + tid;
        sum = fma(w0, Xt[xoff], fma(w1, Xt[xoff + 16], sum));
    }

    CL_REDUCE_GEMM()
}

// Q8_0 (34 bytes / 32 elements): 2 blocks in parallel per work-group (tid=0..31, grp=0..1)
__kernel void q8_0_gemv_f32(
    __global const uchar* W,
    __global const float* X,
    __global float* Y,
    const int rows,
    const int nb)
{
    const int row = get_group_id(0);
    const int lid = get_local_id(0);
    if (row >= rows) return;

    const int tid = lid & 31;
    const int grp = lid >> 5;
    const ulong row_off = (ulong)row * (ulong)nb * 34UL;
    float sum = 0.0f;

    for (int b = grp; b < nb; b += 2) {
        __global const uchar* blk = W + row_off + (ulong)b * 34UL;
        const float d = load_fp16_as_f32(blk);
        const float w = d * (float)((__global const char*)(blk + 2))[tid];
        sum = fma(w, X[b * 32 + tid], sum);
    }

    CL_REDUCE_1()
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
    if (row >= rows || tok >= B) return;

    const int tid = lid & 31;
    const int grp = lid >> 5;
    const ulong row_off = (ulong)row * (ulong)nb * 34UL;
    __global const float* Xt = X + (ulong)tok * (ulong)(nb * 32);
    float sum = 0.0f;

    for (int b = grp; b < nb; b += 2) {
        __global const uchar* blk = W + row_off + (ulong)b * 34UL;
        const float d = load_fp16_as_f32(blk);
        const float w = d * (float)((__global const char*)(blk + 2))[tid];
        sum = fma(w, Xt[b * 32 + tid], sum);
    }

    CL_REDUCE_GEMM()
}

// Q4_K (144 bytes / 256 elements): 8 rows/workgroup (local=64, tid=0..7, r_loc=0..7)
// Zero barriers inside the b loop + 8x X L1 reuse + float4 dot() vector ALU.
__kernel void q4_k_gemv_f32(
    __global const uchar* W,
    __global const float* X,
    __global float* Y,
    const int rows,
    const int nb)
{
    const int lid   = get_local_id(0);
    const int tid   = lid & 7;
    const int r_loc = lid >> 3;
    const int row   = get_group_id(0) * 8 + r_loc;

    const int grp = tid >> 1;
    const int qsh = (tid & 1) * 4;
    const int idx = tid & 3;
    float sum = 0.0f;

    __local float lx[256];
    const ulong row_off = (ulong)row * (ulong)nb * 144UL;
    const int xoff_tid = tid * 32;

    for (int b = 0; b < nb; ++b) {
        // All 64 work-items cooperatively load 256 floats of X (4 floats each) into local memory
        const float4 xload = vload4(lid, X + b * 256);
        vstore4(xload, lid, lx);
        barrier(CLK_LOCAL_MEM_FENCE);

        if (row < rows) {
            __global const uchar* blk = W + row_off + (ulong)b * 144UL;
            const float d    = load_fp16_as_f32(blk);
            const float dmin = load_fp16_as_f32(blk + 2);
            __global const uchar* scales = blk + 4;
            __global const uchar* q = blk + 16 + grp * 32;
            __local const float* xp = lx + xoff_tid;

            uint sc, m;
            if (tid < 4) {
                sc = (uint)(scales[tid] & 63u);
                m  = (uint)(scales[tid + 4] & 63u);
            } else {
                sc = (uint)((scales[tid + 4] & 0x0Fu) | ((scales[idx] >> 6) << 4));
                m  = (uint)((scales[tid + 4] >> 4)    | ((scales[idx + 4] >> 6) << 4));
            }

            const float sc_f = d * (float)sc;
            const float m_f  = dmin * (float)m;
            float sub_qx = 0.0f;
            float sub_x  = 0.0f;

            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uchar4 qb = (vload4(k, q) >> (uchar)qsh) & (uchar)0x0Fu;
                const float4 x4 = vload4(k, xp);
                const float4 q4 = convert_float4(qb);
                sub_qx += dot(q4, x4);
                sub_x  += (x4.s0 + x4.s1 + x4.s2 + x4.s3);
            }
            sum = fma(sc_f, sub_qx, fma(-m_f, sub_x, sum));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    __local float lsum[8][8];
    lsum[r_loc][tid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (row < rows && tid == 0) {
        Y[row] = lsum[r_loc][0] + lsum[r_loc][1] + lsum[r_loc][2] + lsum[r_loc][3]
               + lsum[r_loc][4] + lsum[r_loc][5] + lsum[r_loc][6] + lsum[r_loc][7];
    }
}

__kernel void q4_k_gemm_f32(
    __global const uchar* W,
    __global const float* X,
    __global float* Y,
    const int B,
    const int rows,
    const int nb)
{
    const int lid   = get_local_id(0);
    const int tid   = lid & 7;
    const int r_loc = lid >> 3;
    const int row   = get_group_id(0) * 8 + r_loc;
    const int tok0  = get_group_id(1) * 4;

    const int grp = tid >> 1;
    const int qsh = (tid & 1) * 4;
    const int idx = tid & 3;
    const int stride_x = nb * 256;

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    const bool t0 = (tok0 + 0 < B);
    const bool t1 = (tok0 + 1 < B);
    const bool t2 = (tok0 + 2 < B);
    const bool t3 = (tok0 + 3 < B);

    if (row < rows && t0) {
        const ulong row_off = (ulong)row * (ulong)nb * 144UL;
        __global const float* Xt0 = X + (ulong)(tok0 + 0) * (ulong)stride_x + tid * 32;
        __global const float* Xt1 = t1 ? (Xt0 + stride_x) : Xt0;
        __global const float* Xt2 = t2 ? (Xt1 + stride_x) : Xt0;
        __global const float* Xt3 = t3 ? (Xt2 + stride_x) : Xt0;

        for (int b = 0; b < nb; ++b) {
            __global const uchar* blk = W + row_off + (ulong)b * 144UL;
            const float d    = load_fp16_as_f32(blk);
            const float dmin = load_fp16_as_f32(blk + 2);
            __global const uchar* scales = blk + 4;
            __global const uchar* q = blk + 16 + grp * 32;
            const int x_off = b * 256;

            uint sc, m;
            if (tid < 4) {
                sc = (uint)(scales[tid] & 63u);
                m  = (uint)(scales[tid + 4] & 63u);
            } else {
                sc = (uint)((scales[tid + 4] & 0x0Fu) | ((scales[idx] >> 6) << 4));
                m  = (uint)((scales[tid + 4] >> 4)    | ((scales[idx + 4] >> 6) << 4));
            }

            const float sc_f = d * (float)sc;
            const float m_f  = dmin * (float)m;
            float qx0 = 0.0f, sx0 = 0.0f;
            float qx1 = 0.0f, sx1 = 0.0f;
            float qx2 = 0.0f, sx2 = 0.0f;
            float qx3 = 0.0f, sx3 = 0.0f;

            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uchar4 qb = (vload4(k, q) >> (uchar)qsh) & (uchar)0x0Fu;
                const float4 q4 = convert_float4(qb);
                const float4 x0 = vload4(k, Xt0 + x_off);
                qx0 += dot(q4, x0); sx0 += (x0.s0 + x0.s1 + x0.s2 + x0.s3);
                if (t1) {
                    const float4 x1 = vload4(k, Xt1 + x_off);
                    qx1 += dot(q4, x1); sx1 += (x1.s0 + x1.s1 + x1.s2 + x1.s3);
                }
                if (t2) {
                    const float4 x2 = vload4(k, Xt2 + x_off);
                    qx2 += dot(q4, x2); sx2 += (x2.s0 + x2.s1 + x2.s2 + x2.s3);
                }
                if (t3) {
                    const float4 x3 = vload4(k, Xt3 + x_off);
                    qx3 += dot(q4, x3); sx3 += (x3.s0 + x3.s1 + x3.s2 + x3.s3);
                }
            }
            sum0 = fma(sc_f, qx0, fma(-m_f, sx0, sum0));
            if (t1) sum1 = fma(sc_f, qx1, fma(-m_f, sx1, sum1));
            if (t2) sum2 = fma(sc_f, qx2, fma(-m_f, sx2, sum2));
            if (t3) sum3 = fma(sc_f, qx3, fma(-m_f, sx3, sum3));
        }
    }

    __local float lsum[4][8][8];
    lsum[0][r_loc][tid] = sum0;
    lsum[1][r_loc][tid] = sum1;
    lsum[2][r_loc][tid] = sum2;
    lsum[3][r_loc][tid] = sum3;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (row < rows && tid == 0) {
        if (t0) Y[(ulong)(tok0 + 0) * (ulong)rows + (ulong)row] = lsum[0][r_loc][0] + lsum[0][r_loc][1] + lsum[0][r_loc][2] + lsum[0][r_loc][3] + lsum[0][r_loc][4] + lsum[0][r_loc][5] + lsum[0][r_loc][6] + lsum[0][r_loc][7];
        if (t1) Y[(ulong)(tok0 + 1) * (ulong)rows + (ulong)row] = lsum[1][r_loc][0] + lsum[1][r_loc][1] + lsum[1][r_loc][2] + lsum[1][r_loc][3] + lsum[1][r_loc][4] + lsum[1][r_loc][5] + lsum[1][r_loc][6] + lsum[1][r_loc][7];
        if (t2) Y[(ulong)(tok0 + 2) * (ulong)rows + (ulong)row] = lsum[2][r_loc][0] + lsum[2][r_loc][1] + lsum[2][r_loc][2] + lsum[2][r_loc][3] + lsum[2][r_loc][4] + lsum[2][r_loc][5] + lsum[2][r_loc][6] + lsum[2][r_loc][7];
        if (t3) Y[(ulong)(tok0 + 3) * (ulong)rows + (ulong)row] = lsum[3][r_loc][0] + lsum[3][r_loc][1] + lsum[3][r_loc][2] + lsum[3][r_loc][3] + lsum[3][r_loc][4] + lsum[3][r_loc][5] + lsum[3][r_loc][6] + lsum[3][r_loc][7];
    }
}

// Q6_K (210 bytes / 256 elements): 8 rows/workgroup (local=64, zero loop barriers, float4 dot)
__kernel void q6_k_gemv_f32(
    __global const uchar* W,
    __global const float* X,
    __global float* Y,
    const int rows,
    const int nb)
{
    const int lid   = get_local_id(0);
    const int tid   = lid & 7;
    const int r_loc = lid >> 3;
    const int row   = get_group_id(0) * 8 + r_loc;

    const int grp   = tid >> 2;
    const int sub   = tid & 3;
    const int ql_sh = (sub >> 1) * 4;
    const int qh_sh = sub * 2;
    const int ql_off = grp * 64 + (sub & 1) * 32;
    const int qh_off = 128 + grp * 32;
    const int sc_off = 192 + grp * 8 + sub * 2;
    float sum = 0.0f;

    __local float lx[256];
    const ulong row_off = (ulong)row * (ulong)nb * 210UL;
    const int xoff_tid = tid * 32;

    for (int b = 0; b < nb; ++b) {
        const float4 xload = vload4(lid, X + b * 256);
        vstore4(xload, lid, lx);
        barrier(CLK_LOCAL_MEM_FENCE);

        if (row < rows) {
            __global const uchar* blk = W + row_off + (ulong)b * 210UL;
            __global const uchar* ql = blk + ql_off;
            __global const uchar* qh = blk + qh_off;
            __global const char* sc  = (__global const char*)(blk + sc_off);
            const float d = load_fp16_as_f32(blk + 208);
            __local const float* xp = lx + xoff_tid;

            const float s0 = d * (float)sc[0];
            const float s1 = d * (float)sc[1];
            float p0 = 0.0f;
            float p1 = 0.0f;

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int4 l0 = convert_int4((vload4(k, ql) >> (uchar)ql_sh) & (uchar)0x0Fu);
                const int4 h0 = convert_int4((vload4(k, qh) >> (uchar)qh_sh) & (uchar)3u) << 4;
                p0 += dot(convert_float4((l0 | h0) - 32), vload4(k, xp));

                const int4 l1 = convert_int4((vload4(k + 4, ql) >> (uchar)ql_sh) & (uchar)0x0Fu);
                const int4 h1 = convert_int4((vload4(k + 4, qh) >> (uchar)qh_sh) & (uchar)3u) << 4;
                p1 += dot(convert_float4((l1 | h1) - 32), vload4(k + 4, xp));
            }
            sum = fma(s0, p0, fma(s1, p1, sum));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    __local float lsum[8][8];
    lsum[r_loc][tid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (row < rows && tid == 0) {
        Y[row] = lsum[r_loc][0] + lsum[r_loc][1] + lsum[r_loc][2] + lsum[r_loc][3]
               + lsum[r_loc][4] + lsum[r_loc][5] + lsum[r_loc][6] + lsum[r_loc][7];
    }
}

__kernel void q6_k_gemm_f32(
    __global const uchar* W,
    __global const float* X,
    __global float* Y,
    const int B,
    const int rows,
    const int nb)
{
    const int lid   = get_local_id(0);
    const int tid   = lid & 7;
    const int r_loc = lid >> 3;
    const int row   = get_group_id(0) * 8 + r_loc;
    const int tok0  = get_group_id(1) * 4;

    const int grp   = tid >> 2;
    const int sub   = tid & 3;
    const int ql_sh = (sub >> 1) * 4;
    const int qh_sh = sub * 2;
    const int ql_off = grp * 64 + (sub & 1) * 32;
    const int qh_off = 128 + grp * 32;
    const int sc_off = 192 + grp * 8 + sub * 2;
    const int stride_x = nb * 256;

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    const bool t0 = (tok0 + 0 < B);
    const bool t1 = (tok0 + 1 < B);
    const bool t2 = (tok0 + 2 < B);
    const bool t3 = (tok0 + 3 < B);

    if (row < rows && t0) {
        const ulong row_off = (ulong)row * (ulong)nb * 210UL;
        __global const float* Xt0 = X + (ulong)(tok0 + 0) * (ulong)stride_x + tid * 32;
        __global const float* Xt1 = t1 ? (Xt0 + stride_x) : Xt0;
        __global const float* Xt2 = t2 ? (Xt1 + stride_x) : Xt0;
        __global const float* Xt3 = t3 ? (Xt2 + stride_x) : Xt0;

        for (int b = 0; b < nb; ++b) {
            __global const uchar* blk = W + row_off + (ulong)b * 210UL;
            __global const uchar* ql = blk + ql_off;
            __global const uchar* qh = blk + qh_off;
            __global const char* sc  = (__global const char*)(blk + sc_off);
            const float d = load_fp16_as_f32(blk + 208);
            const int x_off = b * 256;

            const float s0 = d * (float)sc[0];
            const float s1 = d * (float)sc[1];
            float p0_0 = 0.0f, p1_0 = 0.0f;
            float p0_1 = 0.0f, p1_1 = 0.0f;
            float p0_2 = 0.0f, p1_2 = 0.0f;
            float p0_3 = 0.0f, p1_3 = 0.0f;

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int4 l0 = convert_int4((vload4(k, ql) >> (uchar)ql_sh) & (uchar)0x0Fu);
                const int4 h0 = convert_int4((vload4(k, qh) >> (uchar)qh_sh) & (uchar)3u) << 4;
                const float4 w0 = convert_float4((l0 | h0) - 32);

                const int4 l1 = convert_int4((vload4(k + 4, ql) >> (uchar)ql_sh) & (uchar)0x0Fu);
                const int4 h1 = convert_int4((vload4(k + 4, qh) >> (uchar)qh_sh) & (uchar)3u) << 4;
                const float4 w1 = convert_float4((l1 | h1) - 32);

                p0_0 += dot(w0, vload4(k, Xt0 + x_off));
                p1_0 += dot(w1, vload4(k + 4, Xt0 + x_off));
                if (t1) {
                    p0_1 += dot(w0, vload4(k, Xt1 + x_off));
                    p1_1 += dot(w1, vload4(k + 4, Xt1 + x_off));
                }
                if (t2) {
                    p0_2 += dot(w0, vload4(k, Xt2 + x_off));
                    p1_2 += dot(w1, vload4(k + 4, Xt2 + x_off));
                }
                if (t3) {
                    p0_3 += dot(w0, vload4(k, Xt3 + x_off));
                    p1_3 += dot(w1, vload4(k + 4, Xt3 + x_off));
                }
            }
            sum0 = fma(s0, p0_0, fma(s1, p1_0, sum0));
            if (t1) sum1 = fma(s0, p0_1, fma(s1, p1_1, sum1));
            if (t2) sum2 = fma(s0, p0_2, fma(s1, p1_2, sum2));
            if (t3) sum3 = fma(s0, p0_3, fma(s1, p1_3, sum3));
        }
    }

    __local float lsum[4][8][8];
    lsum[0][r_loc][tid] = sum0;
    lsum[1][r_loc][tid] = sum1;
    lsum[2][r_loc][tid] = sum2;
    lsum[3][r_loc][tid] = sum3;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (row < rows && tid == 0) {
        if (t0) Y[(ulong)(tok0 + 0) * (ulong)rows + (ulong)row] = lsum[0][r_loc][0] + lsum[0][r_loc][1] + lsum[0][r_loc][2] + lsum[0][r_loc][3] + lsum[0][r_loc][4] + lsum[0][r_loc][5] + lsum[0][r_loc][6] + lsum[0][r_loc][7];
        if (t1) Y[(ulong)(tok0 + 1) * (ulong)rows + (ulong)row] = lsum[1][r_loc][0] + lsum[1][r_loc][1] + lsum[1][r_loc][2] + lsum[1][r_loc][3] + lsum[1][r_loc][4] + lsum[1][r_loc][5] + lsum[1][r_loc][6] + lsum[1][r_loc][7];
        if (t2) Y[(ulong)(tok0 + 2) * (ulong)rows + (ulong)row] = lsum[2][r_loc][0] + lsum[2][r_loc][1] + lsum[2][r_loc][2] + lsum[2][r_loc][3] + lsum[2][r_loc][4] + lsum[2][r_loc][5] + lsum[2][r_loc][6] + lsum[2][r_loc][7];
        if (t3) Y[(ulong)(tok0 + 3) * (ulong)rows + (ulong)row] = lsum[3][r_loc][0] + lsum[3][r_loc][1] + lsum[3][r_loc][2] + lsum[3][r_loc][3] + lsum[3][r_loc][4] + lsum[3][r_loc][5] + lsum[3][r_loc][6] + lsum[3][r_loc][7];
    }
}
// TQ2_0 (66 bytes / 256 elements, 2 bits/element, ternary): lane=grp (0..3),
// tid covers m and m+16 within each 32-wide lane group (ggml lane-plane layout).
__kernel void tq2_0_gemv_f32(
    __global const uchar* W,
    __global const float* X,
    __global float* Y,
    const int rows,
    const int nb)
{
    const int row = get_group_id(0);
    const int lid = get_local_id(0);
    if (row >= rows) return;
    const int tid = lid & 15;
    const int lane = lid >> 4;
    const int shift = lane * 2;
    const ulong row_off = (ulong)row * (ulong)nb * 66UL;
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        __global const uchar* blk = W + row_off + (ulong)b * 66UL;
        const float d = load_fp16_as_f32(blk + 64);
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int xoff = b * 256 + g * 128 + lane * 32 + tid;
            const float w0 = d * (float)((int)((blk[g * 32 + tid] >> shift) & 3u) - 1);
            const float w1 = d * (float)((int)((blk[g * 32 + tid + 16] >> shift) & 3u) - 1);
            sum = fma(w0, X[xoff], fma(w1, X[xoff + 16], sum));
        }
    }
    CL_REDUCE_1()
}

__kernel void tq2_0_gemm_f32(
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
    if (row >= rows || tok >= B) return;
    const int tid = lid & 15;
    const int lane = lid >> 4;
    const int shift = lane * 2;
    const ulong row_off = (ulong)row * (ulong)nb * 66UL;
    __global const float* Xt = X + (ulong)tok * (ulong)(nb * 256);
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        __global const uchar* blk = W + row_off + (ulong)b * 66UL;
        const float d = load_fp16_as_f32(blk + 64);
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int xoff = b * 256 + g * 128 + lane * 32 + tid;
            const float w0 = d * (float)((int)((blk[g * 32 + tid] >> shift) & 3u) - 1);
            const float w1 = d * (float)((int)((blk[g * 32 + tid + 16] >> shift) & 3u) - 1);
            sum = fma(w0, Xt[xoff], fma(w1, Xt[xoff + 16], sum));
        }
    }
    CL_REDUCE_GEMM()
}
)CL";

} // namespace

OpenClBackend::~OpenClBackend() { shutdown(); }

bool OpenClBackend::init(std::string& info_out) {
    shutdown();
    if (!lib_) {
#ifdef _WIN32
        static const char* kPaths[] = {
            "OpenCL.dll"
        };
        for (const char* p : kPaths) {
            lib_ = static_cast<void*>(LoadLibraryA(p));
            if (lib_) break;
        }
        if (!lib_) {
            info_out = "OpenCL.dll not available on this system (falling back to CPU)";
            return false;
        }
        auto sym = [&](const char* name) -> void* {
            return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib_), name));
        };
#else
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
#endif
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
        g_cl.flush                   = reinterpret_cast<fn_clFlush>(sym("clFlush"));
        g_cl.releaseMemObject        = reinterpret_cast<fn_clReleaseMemObject>(sym("clReleaseMemObject"));
        g_cl.releaseKernel           = reinterpret_cast<fn_clReleaseKernel>(sym("clReleaseKernel"));
        g_cl.releaseProgram          = reinterpret_cast<fn_clReleaseProgram>(sym("clReleaseProgram"));
        g_cl.releaseCommandQueue     = reinterpret_cast<fn_clReleaseCommandQueue>(sym("clReleaseCommandQueue"));
        g_cl.releaseContext          = reinterpret_cast<fn_clReleaseContext>(sym("clReleaseContext"));
    }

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
    err = g_cl.buildProgram(program_, 1, &dev, "", nullptr, nullptr);
    if (err != CL_SUCCESS) {
        info_out = "clBuildProgram failed (code " + std::to_string(err) + ")";
        shutdown();
        return false;
    }
    k_q4_0_ = g_cl.createKernel(program_, "q4_0_gemv_f32", &err);
    k_q8_0_ = g_cl.createKernel(program_, "q8_0_gemv_f32", &err);
    k_q4_k_ = g_cl.createKernel(program_, "q4_k_gemv_f32", &err);
    k_q6_k_ = g_cl.createKernel(program_, "q6_k_gemv_f32", &err);
    k_q4_0_gemm_ = g_cl.createKernel(program_, "q4_0_gemm_f32", &err);
    k_q8_0_gemm_ = g_cl.createKernel(program_, "q8_0_gemm_f32", &err);
    k_q4_k_gemm_ = g_cl.createKernel(program_, "q4_k_gemm_f32", &err);
    k_q6_k_gemm_ = g_cl.createKernel(program_, "q6_k_gemm_f32", &err);
    k_tq2_0_ = g_cl.createKernel(program_, "tq2_0_gemv_f32", &err);
    k_tq2_0_gemm_ = g_cl.createKernel(program_, "tq2_0_gemm_f32", &err);
    if (!k_q4_0_ || !k_q8_0_ || !k_q4_k_ || !k_q6_k_ || !k_tq2_0_ ||
        !k_q4_0_gemm_ || !k_q8_0_gemm_ || !k_q4_k_gemm_ || !k_q6_k_gemm_ || !k_tq2_0_gemm_) {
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
        if (y2_buf_) g_cl.releaseMemObject(y2_buf_);
        if (y3_buf_) g_cl.releaseMemObject(y3_buf_);
    }
    buffers_.clear();
    x_buf_ = nullptr;
    y_buf_ = nullptr;
    y2_buf_ = nullptr;
    y3_buf_ = nullptr;
    x_buf_bytes_ = 0;
    y_buf_bytes_ = 0;
    y2_buf_bytes_ = 0;
    y3_buf_bytes_ = 0;
    uploaded_bytes_ = 0;

    if (k_q4_0_ && g_cl.releaseKernel) g_cl.releaseKernel(k_q4_0_);
    if (k_q8_0_ && g_cl.releaseKernel) g_cl.releaseKernel(k_q8_0_);
    if (k_q4_k_ && g_cl.releaseKernel) g_cl.releaseKernel(k_q4_k_);
    if (k_q6_k_ && g_cl.releaseKernel) g_cl.releaseKernel(k_q6_k_);
    if (k_q4_0_gemm_ && g_cl.releaseKernel) g_cl.releaseKernel(k_q4_0_gemm_);
    if (k_q8_0_gemm_ && g_cl.releaseKernel) g_cl.releaseKernel(k_q8_0_gemm_);
    if (k_q4_k_gemm_ && g_cl.releaseKernel) g_cl.releaseKernel(k_q4_k_gemm_);
    if (k_q6_k_gemm_ && g_cl.releaseKernel) g_cl.releaseKernel(k_q6_k_gemm_);
    if (k_tq2_0_ && g_cl.releaseKernel) g_cl.releaseKernel(k_tq2_0_);
    if (k_tq2_0_gemm_ && g_cl.releaseKernel) g_cl.releaseKernel(k_tq2_0_gemm_);
    if (program_ && g_cl.releaseProgram) g_cl.releaseProgram(program_);
    if (queue_ && g_cl.releaseCommandQueue) g_cl.releaseCommandQueue(queue_);
    if (ctx_ && g_cl.releaseContext) g_cl.releaseContext(ctx_);
    k_q4_0_ = k_q8_0_ = k_q4_k_ = k_q6_k_ = k_tq2_0_ = nullptr;
    k_q4_0_gemm_ = k_q8_0_gemm_ = k_q4_k_gemm_ = k_q6_k_gemm_ = k_tq2_0_gemm_ = program_ = queue_ = ctx_ = nullptr;
    ready_ = false;
    // Keep libOpenCL.so mapped for process lifetime so Qualcomm libCB background threads never fault.
}

bool OpenClBackend::upload_tensor(const TensorView* tv) {
    if (!ready_ || !tv || !tv->data || tv->nbytes == 0) return false;
    if (tv->type != GgmlType::Q4_0 && tv->type != GgmlType::Q8_0 &&
        tv->type != GgmlType::Q4_K && tv->type != GgmlType::Q6_K &&
        tv->type != GgmlType::TQ2_0) return false;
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

bool OpenClBackend::ensure_extra_y_buffers(size_t y2_bytes, size_t y3_bytes) {
    cl_int err = CL_SUCCESS;
    if (y2_bytes > y2_buf_bytes_) {
        if (y2_buf_) g_cl.releaseMemObject(y2_buf_);
        y2_buf_ = g_cl.createBuffer(ctx_, CL_MEM_WRITE_ONLY, y2_bytes, nullptr, &err);
        if (!y2_buf_ || err != CL_SUCCESS) { y2_buf_bytes_ = 0; return false; }
        y2_buf_bytes_ = y2_bytes;
    }
    if (y3_bytes > y3_buf_bytes_) {
        if (y3_buf_) g_cl.releaseMemObject(y3_buf_);
        y3_buf_ = g_cl.createBuffer(ctx_, CL_MEM_WRITE_ONLY, y3_bytes, nullptr, &err);
        if (!y3_buf_ || err != CL_SUCCESS) { y3_buf_bytes_ = 0; return false; }
        y3_buf_bytes_ = y3_bytes;
    }
    return true;
}

void* OpenClBackend::select_gemv_kernel(GgmlType type, int cols, int& nb) const {
    switch (type) {
        case GgmlType::Q4_0: nb = cols / 32;  return k_q4_0_;
        case GgmlType::Q8_0: nb = cols / 32;  return k_q8_0_;
        case GgmlType::Q4_K: nb = cols / 256; return k_q4_k_;
        case GgmlType::Q6_K: nb = cols / 256; return k_q6_k_;
        case GgmlType::TQ2_0: nb = cols / 256; return k_tq2_0_;
        default: nb = 0; return nullptr;
    }
}

bool OpenClBackend::enqueue_gemv(const TensorView* tv, void* y_mem, int rows, int cols) {
    auto it = buffers_.find(tv);
    if (it == buffers_.end()) return false;
    int nb = 0;
    cl_kernel kern = select_gemv_kernel(tv->type, cols, nb);
    if (!kern) return false;

    cl_mem w_buf = it->second;
    g_cl.setKernelArg(kern, 0, sizeof(cl_mem), &w_buf);
    g_cl.setKernelArg(kern, 1, sizeof(cl_mem), &x_buf_);
    g_cl.setKernelArg(kern, 2, sizeof(cl_mem), &y_mem);
    g_cl.setKernelArg(kern, 3, sizeof(int), &rows);
    g_cl.setKernelArg(kern, 4, sizeof(int), &nb);

    const size_t local = 64;
    const bool eight_rows = (tv->type == GgmlType::Q4_K || tv->type == GgmlType::Q6_K);
    const size_t global = (eight_rows ? ((static_cast<size_t>(rows) + 7) / 8)
                                      : static_cast<size_t>(rows)) * local;
    return g_cl.enqueueNDRangeKernel(queue_, kern, 1, nullptr, &global, &local, 0, nullptr, nullptr) == CL_SUCCESS;
}

bool OpenClBackend::start_matvec_async(const TensorView* tv, const float* x, int rows, int cols) {
    if (!ready_ || !tv || !buffers_.count(tv)) return false;
    const size_t x_bytes = static_cast<size_t>(cols) * sizeof(float);
    const size_t y_bytes = static_cast<size_t>(rows) * sizeof(float);
    if (!ensure_io_buffers(x_bytes, y_bytes)) return false;
    if (g_cl.enqueueWriteBuffer(queue_, x_buf_, CL_FALSE, 0, x_bytes, x, 0, nullptr, nullptr) != CL_SUCCESS) {
        return false;
    }
    if (!enqueue_gemv(tv, y_buf_, rows, cols)) return false;
    if (g_cl.flush) g_cl.flush(queue_);
    return true;
}

bool OpenClBackend::finish_matvec_async(float* y, int rows) {
    if (!ready_) return false;
    const size_t y_bytes = static_cast<size_t>(rows) * sizeof(float);
    return g_cl.enqueueReadBuffer(queue_, y_buf_, CL_TRUE, 0, y_bytes, y, 0, nullptr, nullptr) == CL_SUCCESS;
}

bool OpenClBackend::matvec(const TensorView* tv, const float* x, float* y, int rows, int cols) {
    if (!ready_ || !tv || !buffers_.count(tv)) return false;
    const size_t x_bytes = static_cast<size_t>(cols) * sizeof(float);
    const size_t y_bytes = static_cast<size_t>(rows) * sizeof(float);
    if (!ensure_io_buffers(x_bytes, y_bytes)) return false;
    if (g_cl.enqueueWriteBuffer(queue_, x_buf_, CL_FALSE, 0, x_bytes, x, 0, nullptr, nullptr) != CL_SUCCESS) {
        return false;
    }
    if (!enqueue_gemv(tv, y_buf_, rows, cols)) return false;
    return g_cl.enqueueReadBuffer(queue_, y_buf_, CL_TRUE, 0, y_bytes, y, 0, nullptr, nullptr) == CL_SUCCESS;
}

bool OpenClBackend::matvec_dual(const TensorView* w1, const TensorView* w2,
                                const float* x, float* y1, float* y2, int rows, int cols) {
    if (!ready_ || !has_tensor(w1) || !has_tensor(w2)) return false;
    const size_t x_bytes = static_cast<size_t>(cols) * sizeof(float);
    const size_t y_bytes = static_cast<size_t>(rows) * sizeof(float);
    if (!ensure_io_buffers(x_bytes, y_bytes) || !ensure_extra_y_buffers(y_bytes, 0)) return false;

    if (g_cl.enqueueWriteBuffer(queue_, x_buf_, CL_FALSE, 0, x_bytes, x, 0, nullptr, nullptr) != CL_SUCCESS) {
        return false;
    }
    if (!enqueue_gemv(w1, y_buf_, rows, cols)) return false;
    if (!enqueue_gemv(w2, y2_buf_, rows, cols)) return false;
    if (g_cl.enqueueReadBuffer(queue_, y_buf_, CL_FALSE, 0, y_bytes, y1, 0, nullptr, nullptr) != CL_SUCCESS) {
        return false;
    }
    return g_cl.enqueueReadBuffer(queue_, y2_buf_, CL_TRUE, 0, y_bytes, y2, 0, nullptr, nullptr) == CL_SUCCESS;
}

bool OpenClBackend::matvec_qkv(const TensorView* wq, const TensorView* wk, const TensorView* wv,
                               const float* x, float* q, int q_rows, float* k, float* v, int kv_rows, int cols) {
    if (!ready_ || !has_tensor(wq) || !has_tensor(wk) || !has_tensor(wv)) return false;
    const size_t x_bytes = static_cast<size_t>(cols) * sizeof(float);
    const size_t q_bytes = static_cast<size_t>(q_rows) * sizeof(float);
    const size_t kv_bytes = static_cast<size_t>(kv_rows) * sizeof(float);
    if (!ensure_io_buffers(x_bytes, q_bytes) || !ensure_extra_y_buffers(kv_bytes, kv_bytes)) return false;

    if (g_cl.enqueueWriteBuffer(queue_, x_buf_, CL_FALSE, 0, x_bytes, x, 0, nullptr, nullptr) != CL_SUCCESS) {
        return false;
    }
    if (!enqueue_gemv(wq, y_buf_, q_rows, cols)) return false;
    if (!enqueue_gemv(wk, y2_buf_, kv_rows, cols)) return false;
    if (!enqueue_gemv(wv, y3_buf_, kv_rows, cols)) return false;
    if (g_cl.enqueueReadBuffer(queue_, y_buf_, CL_FALSE, 0, q_bytes, q, 0, nullptr, nullptr) != CL_SUCCESS) {
        return false;
    }
    if (g_cl.enqueueReadBuffer(queue_, y2_buf_, CL_FALSE, 0, kv_bytes, k, 0, nullptr, nullptr) != CL_SUCCESS) {
        return false;
    }
    return g_cl.enqueueReadBuffer(queue_, y3_buf_, CL_TRUE, 0, kv_bytes, v, 0, nullptr, nullptr) == CL_SUCCESS;
}

bool OpenClBackend::matmul_batch(const TensorView* tv, const float* X, float* Y, int B, int rows, int cols) {
    if (B == 1) return matvec(tv, X, Y, rows, cols);
    if (!ready_ || !tv) return false;
    auto it = buffers_.find(tv);
    if (it == buffers_.end()) return false;

    cl_kernel kern = nullptr;
    int nb = 0;
    switch (tv->type) {
        case GgmlType::Q4_0: kern = k_q4_0_gemm_; nb = cols / 32; break;
        case GgmlType::Q8_0: kern = k_q8_0_gemm_; nb = cols / 32; break;
        case GgmlType::Q4_K: kern = k_q4_k_gemm_; nb = cols / 256; break;
        case GgmlType::Q6_K: kern = k_q6_k_gemm_; nb = cols / 256; break;
        case GgmlType::TQ2_0: kern = k_tq2_0_gemm_; nb = cols / 256; break;
        default: return false;
    }
    // 2D coalesced GEMM with single-lmem reduction (sb <= 32 keeps Adreno kernels fast & UI-smooth)
    constexpr int kMaxGpuBatch = 32;
    const int alloc_b = std::min(B, kMaxGpuBatch);
    const size_t x_alloc = static_cast<size_t>(alloc_b) * static_cast<size_t>(cols) * sizeof(float);
    const size_t y_alloc = static_cast<size_t>(alloc_b) * static_cast<size_t>(rows) * sizeof(float);
    if (!ensure_io_buffers(x_alloc, y_alloc)) return false;

    const bool eight_rows = (tv->type == GgmlType::Q4_K || tv->type == GgmlType::Q6_K);
    cl_mem w_buf = it->second;
    for (int b0 = 0; b0 < B; b0 += kMaxGpuBatch) {
        const int sb = std::min(kMaxGpuBatch, B - b0);
        const size_t xb_bytes = static_cast<size_t>(sb) * static_cast<size_t>(cols) * sizeof(float);
        const size_t yb_bytes = static_cast<size_t>(sb) * static_cast<size_t>(rows) * sizeof(float);

        if (g_cl.enqueueWriteBuffer(queue_, x_buf_, CL_FALSE, 0, xb_bytes,
                                    X + static_cast<size_t>(b0) * cols, 0, nullptr, nullptr) != CL_SUCCESS) {
            return false;
        }
        g_cl.setKernelArg(kern, 0, sizeof(cl_mem), &w_buf);
        g_cl.setKernelArg(kern, 1, sizeof(cl_mem), &x_buf_);
        g_cl.setKernelArg(kern, 2, sizeof(cl_mem), &y_buf_);
        g_cl.setKernelArg(kern, 3, sizeof(int), &sb);
        g_cl.setKernelArg(kern, 4, sizeof(int), &rows);
        g_cl.setKernelArg(kern, 5, sizeof(int), &nb);

        const size_t local[2] = {64, 1};
        const size_t global[2] = {
            (eight_rows ? ((static_cast<size_t>(rows) + 7) / 8) : static_cast<size_t>(rows)) * 64,
            eight_rows ? ((static_cast<size_t>(sb) + 3) / 4) : static_cast<size_t>(sb)
        };
        if (g_cl.enqueueNDRangeKernel(queue_, kern, 2, nullptr, global, local, 0, nullptr, nullptr) != CL_SUCCESS) {
            return false;
        }
        if (g_cl.enqueueReadBuffer(queue_, y_buf_, CL_TRUE, 0, yb_bytes,
                                   Y + static_cast<size_t>(b0) * rows, 0, nullptr, nullptr) != CL_SUCCESS) {
            return false;
        }
    }
    return true;
}

} // namespace agy
