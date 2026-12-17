#include "../../../devices/moore/moore_common.h"
#include "add_rms_norm_moore.h"

#include "../../../devices/moore/moore_kernel_common.h"
#include <cub/block/block_reduce.cuh>

#include "../../../reduce/cuda/reduce.cuh"

#include "../cuda/kernel.cuh"

// Kernel function template for add_rms_norm on Moore platform
template <unsigned int BLOCK_SIZE, typename Tcompute, typename Tdata, typename Tweight>
INFINIOP_MOORE_KERNEL add_rmsnormKernel(
    Tdata *__restrict__ y,
    Tdata *__restrict__ residual_out,
    ptrdiff_t stride_y_batch,
    ptrdiff_t stride_y_nhead,
    ptrdiff_t stride_residual_out_batch,
    ptrdiff_t stride_residual_out_nhead,
    const Tdata *__restrict__ a,
    ptrdiff_t stride_a_batch,
    ptrdiff_t stride_a_nhead,
    const Tdata *__restrict__ b,
    ptrdiff_t stride_b_batch,
    ptrdiff_t stride_b_nhead,
    const Tweight *__restrict__ w,
    size_t nhead,
    size_t dim,
    float epsilon) {
    add_rmsnormBlock<BLOCK_SIZE, Tcompute>(
        y, residual_out,
        stride_y_batch, stride_y_nhead,
        stride_residual_out_batch, stride_residual_out_nhead,
        a, stride_a_batch, stride_a_nhead,
        b, stride_b_batch, stride_b_nhead,
        w, nhead, dim, epsilon);
}

namespace op::add_rms_norm::moore {

namespace {
constexpr unsigned int kHiddenSize = 4096;
constexpr unsigned int kThreads = MOORE_BLOCK_SIZE_1024;
constexpr unsigned int kValues = kHiddenSize / kThreads;

// One contiguous row per block. Keep the same reduction order as add_rmsnormBlock.
// The sum of squares uses FP32, but the second pass must use the rounded residual.
INFINIOP_MOORE_KERNEL addRmsNormInplace4096(
    __mt_bfloat16 *input, __mt_bfloat16 *residual, const __mt_bfloat16 *weight, float epsilon) {
    const size_t row = static_cast<size_t>(blockIdx.x) * kHiddenSize;
    __mt_bfloat16 values[kValues];
    float sum_squared = 0.0f;
#pragma unroll
    for (unsigned int i = 0; i < kValues; ++i) {
        const size_t idx = row + threadIdx.x + i * kThreads;
        const float sum = float(input[idx]) + float(residual[idx]);
        values[i] = __mt_bfloat16(sum);
        residual[idx] = values[i];
        sum_squared += sum * sum;
    }

    using BlockReduce = cub::BlockReduce<float, kThreads>;
    __shared__ typename BlockReduce::TempStorage temp_storage;
    __shared__ float rms;
    sum_squared = BlockReduce(temp_storage).Sum(sum_squared);
    if (threadIdx.x == 0) {
        rms = rsqrtf(sum_squared / float(kHiddenSize) + epsilon);
    }
    __syncthreads();

#pragma unroll
    for (unsigned int i = 0; i < kValues; ++i) {
        const unsigned int col = threadIdx.x + i * kThreads;
        input[row + col] = __mt_bfloat16(float(values[i]) * float(weight[col]) * rms);
    }
}
} // namespace

// Internal opaque structure for Moore device handle
struct Descriptor::Opaque {
    std::shared_ptr<device::moore::Handle::Internal> internal;
    size_t inplace_rows = 0;
};

// Destructor
Descriptor::~Descriptor() {
    delete _opaque;
}

// Create descriptor for add_rms_norm operator
infiniStatus_t Descriptor::create(
    infiniopHandle_t handle,
    Descriptor **desc_ptr,
    infiniopTensorDescriptor_t y_desc,
    infiniopTensorDescriptor_t residual_out_desc,
    infiniopTensorDescriptor_t a_desc,
    infiniopTensorDescriptor_t b_desc,
    infiniopTensorDescriptor_t weight_desc,
    float epsilon) {
    auto result = AddRMSNormInfo::create(y_desc, residual_out_desc, a_desc, b_desc, weight_desc, epsilon);
    CHECK_RESULT(result);
    auto info = result.take();

    auto *opaque = new Opaque{reinterpret_cast<device::moore::Handle *>(handle)->internal()};
    const size_t heads = info.ndim() == 3 ? info.shape[1] : 1;
    if (info.atype == INFINI_DTYPE_BF16 && info.wtype == INFINI_DTYPE_BF16 && info.dim() == kHiddenSize
        && opaque->internal->maxThreadsPerBlock() == kThreads
        && heads > 0 && info.shape[0] <= static_cast<size_t>(opaque->internal->gridSizeX()) / heads
        && a_desc->isContiguous() && b_desc->isContiguous()
        && y_desc->isContiguous() && residual_out_desc->isContiguous()) {
        opaque->inplace_rows = info.shape[0] * heads;
    }
    *desc_ptr = new Descriptor(
        opaque,
        std::move(info),
        0,
        handle->device, handle->device_id);
    return INFINI_STATUS_SUCCESS;
}

// Launch kernel with different data types
template <unsigned int BLOCK_SIZE>
infiniStatus_t launchKernel(
    uint32_t batch_size, size_t nhead, size_t dim,
    void *y, infiniDtype_t atype, ptrdiff_t stride_y_batch, ptrdiff_t stride_y_nhead,
    void *residual_out, ptrdiff_t stride_residual_out_batch, ptrdiff_t stride_residual_out_nhead,
    const void *a, ptrdiff_t stride_a_batch, ptrdiff_t stride_a_nhead,
    const void *b, ptrdiff_t stride_b_batch, ptrdiff_t stride_b_nhead,
    const void *w, infiniDtype_t wtype,
    float epsilon,
    musaStream_t musa_stream) {

#define LAUNCH_KERNEL(Tdata, Tweight, Tcompute)                                                                  \
    add_rmsnormKernel<BLOCK_SIZE, Tcompute, Tdata, Tweight><<<batch_size * nhead, BLOCK_SIZE, 0, musa_stream>>>( \
        reinterpret_cast<Tdata *>(y),                                                                            \
        reinterpret_cast<Tdata *>(residual_out),                                                                 \
        stride_y_batch,                                                                                          \
        stride_y_nhead,                                                                                          \
        stride_residual_out_batch,                                                                               \
        stride_residual_out_nhead,                                                                               \
        reinterpret_cast<const Tdata *>(a),                                                                      \
        stride_a_batch,                                                                                          \
        stride_a_nhead,                                                                                          \
        reinterpret_cast<const Tdata *>(b),                                                                      \
        stride_b_batch,                                                                                          \
        stride_b_nhead,                                                                                          \
        reinterpret_cast<const Tweight *>(w),                                                                    \
        nhead,                                                                                                   \
        dim,                                                                                                     \
        epsilon)

    // Handle different data type combinations
    if (atype == INFINI_DTYPE_F16 && wtype == INFINI_DTYPE_F16) {
        LAUNCH_KERNEL(half, half, float);
    } else if (atype == INFINI_DTYPE_F16 && wtype == INFINI_DTYPE_BF16) {
        LAUNCH_KERNEL(half, __mt_bfloat16, float);
    } else if (atype == INFINI_DTYPE_F16 && wtype == INFINI_DTYPE_F32) {
        LAUNCH_KERNEL(half, float, float);
    } else if (atype == INFINI_DTYPE_BF16 && wtype == INFINI_DTYPE_BF16) {
        LAUNCH_KERNEL(__mt_bfloat16, __mt_bfloat16, float);
    } else if (atype == INFINI_DTYPE_BF16 && wtype == INFINI_DTYPE_F16) {
        LAUNCH_KERNEL(__mt_bfloat16, half, float);
    } else if (atype == INFINI_DTYPE_BF16 && wtype == INFINI_DTYPE_F32) {
        LAUNCH_KERNEL(__mt_bfloat16, float, float);
    } else if (atype == INFINI_DTYPE_F32 && wtype == INFINI_DTYPE_F32) {
        LAUNCH_KERNEL(float, float, float);
    } else {
        return INFINI_STATUS_BAD_TENSOR_DTYPE;
    }

#undef LAUNCH_KERNEL

    return INFINI_STATUS_SUCCESS;
}

// Main calculation function
infiniStatus_t Descriptor::calculate(
    void *workspace, size_t workspace_size,
    void *y, void *residual_out, const void *a, const void *b, const void *weight,
    void *stream) const {

    // Check workspace size
    if (workspace_size < _workspace_size) {
        return INFINI_STATUS_INSUFFICIENT_WORKSPACE;
    }

    // A cached descriptor may be reused with different pointers on the next call.
    if (_opaque->inplace_rows && y == a && residual_out == b && y != residual_out) {
        addRmsNormInplace4096<<<_opaque->inplace_rows, kThreads, 0, reinterpret_cast<musaStream_t>(stream)>>>(
            static_cast<__mt_bfloat16 *>(y), static_cast<__mt_bfloat16 *>(residual_out),
            static_cast<const __mt_bfloat16 *>(weight), _info.epsilon);
        CHECK_MOORE(musaGetLastError());
        return INFINI_STATUS_SUCCESS;
    }

    // Extract tensor strides and dimensions
    auto stride_a_batch = _info.a_strides[0];
    auto stride_a_nhead = _info.a_strides[1];
    auto stride_b_batch = _info.b_strides[0];
    auto stride_b_nhead = _info.b_strides[1];
    auto stride_y_batch = _info.y_strides[0];
    auto stride_y_nhead = _info.y_strides[1];
    auto stride_residual_out_batch = _info.residual_out_strides[0];
    auto stride_residual_out_nhead = _info.residual_out_strides[1];
    auto dim = _info.dim();
    uint32_t batch_size = static_cast<uint32_t>(_info.shape[0]);
    size_t nhead = _info.shape.size() > 2 ? _info.shape[1] : 1;
    auto musa_stream = reinterpret_cast<musaStream_t>(stream);

    // Launch kernel with appropriate block size based on device capability
    if (_opaque->internal->maxThreadsPerBlock() == MOORE_BLOCK_SIZE_1024) {
        CHECK_STATUS(launchKernel<MOORE_BLOCK_SIZE_1024>(
            batch_size, nhead, dim,
            y, _info.atype, stride_y_batch, stride_y_nhead,
            residual_out, stride_residual_out_batch, stride_residual_out_nhead,
            a, stride_a_batch, stride_a_nhead,
            b, stride_b_batch, stride_b_nhead,
            weight, _info.wtype, _info.epsilon, musa_stream));
    } else if (_opaque->internal->maxThreadsPerBlock() == MOORE_BLOCK_SIZE_512) {
        CHECK_STATUS(launchKernel<MOORE_BLOCK_SIZE_512>(
            batch_size, nhead, dim,
            y, _info.atype, stride_y_batch, stride_y_nhead,
            residual_out, stride_residual_out_batch, stride_residual_out_nhead,
            a, stride_a_batch, stride_a_nhead,
            b, stride_b_batch, stride_b_nhead,
            weight, _info.wtype, _info.epsilon, musa_stream));
    } else if (_opaque->internal->maxThreadsPerBlock() == MOORE_BLOCK_SIZE_2048) {
        CHECK_STATUS(launchKernel<MOORE_BLOCK_SIZE_2048>(
            batch_size, nhead, dim,
            y, _info.atype, stride_y_batch, stride_y_nhead,
            residual_out, stride_residual_out_batch, stride_residual_out_nhead,
            a, stride_a_batch, stride_a_nhead,
            b, stride_b_batch, stride_b_nhead,
            weight, _info.wtype, _info.epsilon, musa_stream));
    } else {
        return INFINI_STATUS_DEVICE_ARCHITECTURE_NOT_SUPPORTED;
    }
    return INFINI_STATUS_SUCCESS;
}
} // namespace op::add_rms_norm::moore
