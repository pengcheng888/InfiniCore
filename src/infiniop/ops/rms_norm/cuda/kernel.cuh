#ifndef __RMS_NORM_CUDA_KERNEL_H__
#define __RMS_NORM_CUDA_KERNEL_H__

template <typename Tdata>
struct alignas(8) rmsnormVec4 {
    Tdata value[4];
};

template <unsigned int BLOCK_SIZE, typename Tcompute, typename Tdata, typename Tweight>
__device__ void rmsnormBlock(
    Tdata *__restrict__ y,
    ptrdiff_t stride_y_batch,
    ptrdiff_t stride_y_nhead,
    const Tdata *__restrict__ x,
    ptrdiff_t stride_x_batch,
    ptrdiff_t stride_x_nhead,
    const Tweight *__restrict__ w,
    size_t nhead,
    size_t dim,
    float epsilon) {
    // Each block takes care of one head in one batch
    // Each thread deals with every block_size element in the row
    size_t batch_idx = blockIdx.x / nhead;
    size_t head_idx = blockIdx.x % nhead;

    auto y_ptr = y + batch_idx * stride_y_batch + head_idx * stride_y_nhead;
    auto x_ptr = x + batch_idx * stride_x_batch + head_idx * stride_x_nhead;
    auto w_ptr = w;

    // Block-reduce sum of x^2
    Tcompute ss = op::common_cuda::reduce_op::sumSquared<BLOCK_SIZE, Tdata, Tcompute>(x_ptr, dim);

    // Thread_0 computes RMS=1/sqrt(ss/dim+epsilon) and stores in shared memory
    __shared__ Tcompute rms;
    if (threadIdx.x == 0) {
        rms = Tcompute(rsqrtf(ss / Tcompute(dim) + epsilon));
    }
    __syncthreads();

    for (size_t i = threadIdx.x; i < dim; i += BLOCK_SIZE) {
        y_ptr[i] = Tdata(Tcompute(x_ptr[i]) * Tcompute(w_ptr[i]) * rms);
    }
}

template <unsigned int WARPS_PER_BLOCK, typename Tcompute, typename Tdata, typename Tweight>
__device__ void rmsnormWarp(
    Tdata *__restrict__ y,
    ptrdiff_t stride_y_batch,
    ptrdiff_t stride_y_nhead,
    const Tdata *__restrict__ x,
    ptrdiff_t stride_x_batch,
    ptrdiff_t stride_x_nhead,
    const Tweight *__restrict__ w,
    size_t total_rows,
    size_t nhead,
    size_t dim,
    float epsilon) {
    // One warp handles one normalized row.
    const size_t row = blockIdx.x * WARPS_PER_BLOCK + threadIdx.y;
    if (row >= total_rows) {
        return;
    }

    const size_t batch_idx = row / nhead;
    const size_t head_idx = row % nhead;
    auto y_ptr = y + batch_idx * stride_y_batch + head_idx * stride_y_nhead;
    auto x_ptr = x + batch_idx * stride_x_batch + head_idx * stride_x_nhead;
    auto w_ptr = w;

    Tcompute ss = 0;
    for (size_t i = threadIdx.x; i < dim; i += 32) {
        const Tcompute value = Tcompute(x_ptr[i]);
        ss += value * value;
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        ss += __shfl_xor_sync(0xffffffff, ss, offset);
    }

    const Tcompute rms = Tcompute(rsqrtf(ss / Tcompute(dim) + epsilon));
    for (size_t i = threadIdx.x; i < dim; i += 32) {
        y_ptr[i] = Tdata(Tcompute(x_ptr[i]) * Tcompute(w_ptr[i]) * rms);
    }
}

template <unsigned int ROWS_PER_BLOCK, typename Tcompute, typename Tdata, typename Tweight>
INFINIOP_CUDA_KERNEL rmsnormVectorizedWarpKernel(
    Tdata *__restrict__ y,
    ptrdiff_t stride_y_batch,
    ptrdiff_t stride_y_nhead,
    const Tdata *__restrict__ x,
    ptrdiff_t stride_x_batch,
    ptrdiff_t stride_x_nhead,
    const Tweight *__restrict__ w,
    size_t total_rows,
    size_t nhead,
    size_t dim,
    float epsilon) {
    constexpr size_t lanes_per_row = 32;
    constexpr size_t elems_per_lane = 4;

    // On gfx936 a 64-lane wavefront contains two adjacent 32-lane rows.
    // Each lane owns four contiguous elements, so a dim-128 row uses one
    // 8-byte load/store per tensor instead of four scalar accesses.
    const size_t row = blockIdx.x * ROWS_PER_BLOCK + threadIdx.y;
    if (row >= total_rows || dim != lanes_per_row * elems_per_lane) {
        return;
    }

    const size_t batch_idx = row / nhead;
    const size_t head_idx = row % nhead;
    auto y_ptr = y + batch_idx * stride_y_batch + head_idx * stride_y_nhead;
    auto x_ptr = x + batch_idx * stride_x_batch + head_idx * stride_x_nhead;

    const size_t element_offset = threadIdx.x * elems_per_lane;
    const rmsnormVec4<Tdata> x_vec =
        *reinterpret_cast<const rmsnormVec4<Tdata> *>(x_ptr + element_offset);
    const rmsnormVec4<Tweight> w_vec =
        *reinterpret_cast<const rmsnormVec4<Tweight> *>(w + element_offset);

    Tcompute values[elems_per_lane];
    Tcompute ss = 0;
#pragma unroll
    for (size_t i = 0; i < elems_per_lane; ++i) {
        values[i] = Tcompute(x_vec.value[i]);
        ss += values[i] * values[i];
    }

#pragma unroll
    for (int offset = lanes_per_row / 2; offset > 0; offset >>= 1) {
        ss += __shfl_xor_sync(0xffffffff, ss, offset);
    }

    const Tcompute rms = Tcompute(rsqrtf(ss / Tcompute(dim) + epsilon));
    rmsnormVec4<Tdata> y_vec;
#pragma unroll
    for (size_t i = 0; i < elems_per_lane; ++i) {
        y_vec.value[i] = Tdata(values[i] * Tcompute(w_vec.value[i]) * rms);
    }
    *reinterpret_cast<rmsnormVec4<Tdata> *>(y_ptr + element_offset) = y_vec;
}

#endif
