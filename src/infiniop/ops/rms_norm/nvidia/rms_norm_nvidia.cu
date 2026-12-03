#include "../../../devices/nvidia/nvidia_common.cuh"
#include "rms_norm_nvidia.cuh"

#include "../../../devices/nvidia/nvidia_kernel_common.cuh"
#include <cub/block/block_reduce.cuh>

#include "../../../reduce/cuda/reduce.cuh"

#include "../cuda/kernel.cuh"

#include <cstdint>

template <unsigned int BLOCK_SIZE, typename Tcompute, typename Tdata, typename Tweight>
INFINIOP_CUDA_KERNEL rmsnormKernel(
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
    rmsnormBlock<BLOCK_SIZE, Tcompute>(y, stride_y_batch, stride_y_nhead, x, stride_x_batch, stride_x_nhead, w, nhead, dim, epsilon);
}

template <unsigned int WARPS_PER_BLOCK, typename Tcompute, typename Tdata, typename Tweight>
INFINIOP_CUDA_KERNEL rmsnormWarpKernel(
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
    rmsnormWarp<WARPS_PER_BLOCK, Tcompute>(y, stride_y_batch, stride_y_nhead, x, stride_x_batch, stride_x_nhead, w, total_rows, nhead, dim, epsilon);
}

namespace op::rms_norm::nvidia {

namespace {

constexpr size_t RMSNORM_VECTOR_ELEMS_PER_LANE = 4;
constexpr size_t RMSNORM_VECTOR_LANES_PER_ROW = 32;

bool rmsnormVectorizedWarpSupported(
    infiniDevice_t device_type, size_t dim, int max_threads, int warp_size,
    infiniDtype_t atype, infiniDtype_t wtype, ptrdiff_t stride_y_batch,
    ptrdiff_t stride_y_nhead, ptrdiff_t stride_x_batch, ptrdiff_t stride_x_nhead,
    const void *y, const void *x, const void *w) {
    if (device_type != INFINI_DEVICE_HYGON || dim != 128 || max_threads < 1024 ||
        warp_size != 64) {
        return false;
    }
    if (atype != wtype ||
        (atype != INFINI_DTYPE_F16 && atype != INFINI_DTYPE_BF16)) {
        return false;
    }
    constexpr ptrdiff_t elements_per_vector =
        static_cast<ptrdiff_t>(RMSNORM_VECTOR_ELEMS_PER_LANE);
    if (stride_y_batch % elements_per_vector != 0 ||
        stride_y_nhead % elements_per_vector != 0 ||
        stride_x_batch % elements_per_vector != 0 ||
        stride_x_nhead % elements_per_vector != 0) {
        return false;
    }
    constexpr uintptr_t vector_alignment = alignof(rmsnormVec4<half>);
    return (reinterpret_cast<uintptr_t>(y) % vector_alignment) == 0 &&
           (reinterpret_cast<uintptr_t>(x) % vector_alignment) == 0 &&
           (reinterpret_cast<uintptr_t>(w) % vector_alignment) == 0;
}

} // namespace

struct Descriptor::Opaque {
    std::shared_ptr<device::nvidia::Handle::Internal> internal;
};

Descriptor::~Descriptor() {
    delete _opaque;
}

infiniStatus_t Descriptor::create(
    infiniopHandle_t handle,
    Descriptor **desc_ptr,
    infiniopTensorDescriptor_t y_desc,
    infiniopTensorDescriptor_t x_desc,
    infiniopTensorDescriptor_t w_desc,
    float epsilon) {
    auto result = RMSNormInfo::create(y_desc, x_desc, w_desc, epsilon);
    CHECK_RESULT(result);
    auto info = result.take();

    *desc_ptr = new Descriptor(
        new Opaque{reinterpret_cast<device::nvidia::Handle *>(handle)->internal()},
        std::move(info),
        0,
        handle->device, handle->device_id);
    return INFINI_STATUS_SUCCESS;
}

// launch kernel with different data types
template <unsigned int BLOCK_SIZE>
infiniStatus_t launchKernel(
    uint32_t batch_size, size_t nhead, size_t dim,
    void *y, infiniDtype_t atype, ptrdiff_t stride_y_batch, ptrdiff_t stride_y_nhead,
    const void *x, ptrdiff_t stride_x_batch, ptrdiff_t stride_x_nhead,
    const void *w, infiniDtype_t wtype,
    float epsilon,
    cudaStream_t cuda_stream) {

#define LAUNCH_KERNEL(Tdata, Tweight, Tcompute)                                                              \
    rmsnormKernel<BLOCK_SIZE, Tcompute, Tdata, Tweight><<<batch_size * nhead, BLOCK_SIZE, 0, cuda_stream>>>( \
        reinterpret_cast<Tdata *>(y),                                                                        \
        stride_y_batch,                                                                                      \
        stride_y_nhead,                                                                                      \
        reinterpret_cast<const Tdata *>(x),                                                                  \
        stride_x_batch,                                                                                      \
        stride_x_nhead,                                                                                      \
        reinterpret_cast<const Tweight *>(w),                                                                \
        nhead,                                                                                               \
        dim,                                                                                                 \
        epsilon)

    if (atype == INFINI_DTYPE_F16 && wtype == INFINI_DTYPE_F16) {
        LAUNCH_KERNEL(half, half, float);
    } else if (atype == INFINI_DTYPE_F16 && wtype == INFINI_DTYPE_BF16) {
        LAUNCH_KERNEL(half, __nv_bfloat16, float);
    } else if (atype == INFINI_DTYPE_F16 && wtype == INFINI_DTYPE_F32) {
        LAUNCH_KERNEL(half, float, float);
    } else if (atype == INFINI_DTYPE_BF16 && wtype == INFINI_DTYPE_BF16) {
        LAUNCH_KERNEL(__nv_bfloat16, __nv_bfloat16, float);
    } else if (atype == INFINI_DTYPE_BF16 && wtype == INFINI_DTYPE_F16) {
        LAUNCH_KERNEL(__nv_bfloat16, half, float);
    } else if (atype == INFINI_DTYPE_BF16 && wtype == INFINI_DTYPE_F32) {
        LAUNCH_KERNEL(__nv_bfloat16, float, float);
    } else if (atype == INFINI_DTYPE_F32 && wtype == INFINI_DTYPE_F32) {
        LAUNCH_KERNEL(float, float, float);
    } else {
        return INFINI_STATUS_BAD_TENSOR_DTYPE;
    }

#undef LAUNCH_KERNEL

    return INFINI_STATUS_SUCCESS;
}

template <unsigned int WARPS_PER_BLOCK>
infiniStatus_t launchWarpKernel(
    uint32_t batch_size, size_t nhead, size_t dim,
    void *y, infiniDtype_t atype, ptrdiff_t stride_y_batch, ptrdiff_t stride_y_nhead,
    const void *x, ptrdiff_t stride_x_batch, ptrdiff_t stride_x_nhead,
    const void *w, infiniDtype_t wtype,
    float epsilon,
    cudaStream_t cuda_stream) {

#define LAUNCH_WARP_KERNEL(Tdata, Tweight, Tcompute)                                                 \
    rmsnormWarpKernel<WARPS_PER_BLOCK, Tcompute, Tdata, Tweight><<<                                  \
        (batch_size * nhead + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK,                                \
        dim3(32, WARPS_PER_BLOCK, 1), 0, cuda_stream>>>(                                             \
        reinterpret_cast<Tdata *>(y),                                                                \
        stride_y_batch,                                                                             \
        stride_y_nhead,                                                                             \
        reinterpret_cast<const Tdata *>(x),                                                         \
        stride_x_batch,                                                                             \
        stride_x_nhead,                                                                             \
        reinterpret_cast<const Tweight *>(w),                                                       \
        static_cast<size_t>(batch_size) * nhead,                                                    \
        nhead,                                                                                      \
        dim,                                                                                        \
        epsilon)

    if (atype == INFINI_DTYPE_F16 && wtype == INFINI_DTYPE_F16) {
        LAUNCH_WARP_KERNEL(half, half, float);
    } else if (atype == INFINI_DTYPE_F16 && wtype == INFINI_DTYPE_BF16) {
        LAUNCH_WARP_KERNEL(half, __nv_bfloat16, float);
    } else if (atype == INFINI_DTYPE_F16 && wtype == INFINI_DTYPE_F32) {
        LAUNCH_WARP_KERNEL(half, float, float);
    } else if (atype == INFINI_DTYPE_BF16 && wtype == INFINI_DTYPE_BF16) {
        LAUNCH_WARP_KERNEL(__nv_bfloat16, __nv_bfloat16, float);
    } else if (atype == INFINI_DTYPE_BF16 && wtype == INFINI_DTYPE_F16) {
        LAUNCH_WARP_KERNEL(__nv_bfloat16, half, float);
    } else if (atype == INFINI_DTYPE_BF16 && wtype == INFINI_DTYPE_F32) {
        LAUNCH_WARP_KERNEL(__nv_bfloat16, float, float);
    } else if (atype == INFINI_DTYPE_F32 && wtype == INFINI_DTYPE_F32) {
        LAUNCH_WARP_KERNEL(float, float, float);
    } else {
        return INFINI_STATUS_BAD_TENSOR_DTYPE;
    }

#undef LAUNCH_WARP_KERNEL
    return INFINI_STATUS_SUCCESS;
}

template <unsigned int ROWS_PER_BLOCK, typename Tdata>
infiniStatus_t launchHygonVectorizedWarpKernel(
    uint32_t batch_size, size_t nhead,
    void *y, ptrdiff_t stride_y_batch, ptrdiff_t stride_y_nhead,
    const void *x, ptrdiff_t stride_x_batch, ptrdiff_t stride_x_nhead,
    const void *w, float epsilon, cudaStream_t cuda_stream) {
    rmsnormVectorizedWarpKernel<
        ROWS_PER_BLOCK, float, Tdata, Tdata><<<
        (batch_size * nhead + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK,
        dim3(RMSNORM_VECTOR_LANES_PER_ROW, ROWS_PER_BLOCK, 1), 0, cuda_stream>>>(
        reinterpret_cast<Tdata *>(y),
        stride_y_batch,
        stride_y_nhead,
        reinterpret_cast<const Tdata *>(x),
        stride_x_batch,
        stride_x_nhead,
        reinterpret_cast<const Tdata *>(w),
        static_cast<size_t>(batch_size) * nhead,
        nhead,
        RMSNORM_VECTOR_LANES_PER_ROW * RMSNORM_VECTOR_ELEMS_PER_LANE,
        epsilon);
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t Descriptor::calculate(
    void *workspace, size_t workspace_size,
    void *y, const void *x, const void *w,
    void *stream) const {

    if (workspace_size < _workspace_size) {
        return INFINI_STATUS_INSUFFICIENT_WORKSPACE;
    }

    auto stride_x_batch = _info.x_strides[0];
    auto stride_x_nhead = _info.x_strides[1];
    auto stride_y_batch = _info.y_strides[0];
    auto stride_y_nhead = _info.y_strides[1];
    auto dim = _info.dim();
    uint32_t batch_size = static_cast<uint32_t>(_info.shape[0]);
    size_t nhead = _info.shape.size() > 2 ? _info.shape[1] : 1;
    auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);

    const auto max_threads = _opaque->internal->maxThreadsPerBlock();
    const auto warp_size = _opaque->internal->warpSize();

    if (rmsnormVectorizedWarpSupported(
            device_type, dim, max_threads, warp_size, _info.atype, _info.wtype,
            stride_y_batch, stride_y_nhead, stride_x_batch, stride_x_nhead,
            y, x, w)) {
        constexpr unsigned int ROWS_PER_BLOCK = 32;
        if (_info.atype == INFINI_DTYPE_F16) {
            auto status = launchHygonVectorizedWarpKernel<ROWS_PER_BLOCK, half>(
                batch_size, nhead, y, stride_y_batch, stride_y_nhead, x,
                stride_x_batch, stride_x_nhead, w, _info.epsilon, cuda_stream);
            CHECK_STATUS(status);
        } else {
            auto status = launchHygonVectorizedWarpKernel<ROWS_PER_BLOCK, __nv_bfloat16>(
                batch_size, nhead, y, stride_y_batch, stride_y_nhead, x,
                stride_x_batch, stride_x_nhead, w, _info.epsilon, cuda_stream);
            CHECK_STATUS(status);
        }
        return INFINI_STATUS_SUCCESS;
    }

    // Pick the smallest power-of-two block that covers one normalized row.
    // This avoids wasting the device's maximum block size on small rows.
    if (dim <= CUDA_BLOCK_SIZE_128 && max_threads >= CUDA_BLOCK_SIZE_1024) {
        constexpr unsigned int WARPS_PER_BLOCK = 32;
        CHECK_STATUS(launchWarpKernel<WARPS_PER_BLOCK>(
            batch_size, nhead, dim, y, _info.atype, stride_y_batch, stride_y_nhead,
            x, stride_x_batch, stride_x_nhead, w, _info.wtype, _info.epsilon,
            cuda_stream));
    } else if (dim <= CUDA_BLOCK_SIZE_64 && max_threads >= CUDA_BLOCK_SIZE_64) {
        CHECK_STATUS(launchKernel<CUDA_BLOCK_SIZE_64>(batch_size, nhead, dim, y, _info.atype, stride_y_batch, stride_y_nhead, x, stride_x_batch, stride_x_nhead, w, _info.wtype, _info.epsilon, cuda_stream));
    } else if (dim <= CUDA_BLOCK_SIZE_128 && max_threads >= CUDA_BLOCK_SIZE_128) {
        CHECK_STATUS(launchKernel<CUDA_BLOCK_SIZE_128>(batch_size, nhead, dim, y, _info.atype, stride_y_batch, stride_y_nhead, x, stride_x_batch, stride_x_nhead, w, _info.wtype, _info.epsilon, cuda_stream));
    } else if (dim <= CUDA_BLOCK_SIZE_256 && max_threads >= CUDA_BLOCK_SIZE_256) {
        CHECK_STATUS(launchKernel<CUDA_BLOCK_SIZE_256>(batch_size, nhead, dim, y, _info.atype, stride_y_batch, stride_y_nhead, x, stride_x_batch, stride_x_nhead, w, _info.wtype, _info.epsilon, cuda_stream));
    } else if (dim <= CUDA_BLOCK_SIZE_512 && max_threads >= CUDA_BLOCK_SIZE_512) {
        CHECK_STATUS(launchKernel<CUDA_BLOCK_SIZE_512>(batch_size, nhead, dim, y, _info.atype, stride_y_batch, stride_y_nhead, x, stride_x_batch, stride_x_nhead, w, _info.wtype, _info.epsilon, cuda_stream));
    } else if (dim <= CUDA_BLOCK_SIZE_1024 && max_threads >= CUDA_BLOCK_SIZE_1024) {
        CHECK_STATUS(launchKernel<CUDA_BLOCK_SIZE_1024>(batch_size, nhead, dim, y, _info.atype, stride_y_batch, stride_y_nhead, x, stride_x_batch, stride_x_nhead, w, _info.wtype, _info.epsilon, cuda_stream));
    } else if (dim <= CUDA_BLOCK_SIZE_2048 && max_threads >= CUDA_BLOCK_SIZE_2048) {
        CHECK_STATUS(launchKernel<CUDA_BLOCK_SIZE_2048>(batch_size, nhead, dim, y, _info.atype, stride_y_batch, stride_y_nhead, x, stride_x_batch, stride_x_nhead, w, _info.wtype, _info.epsilon, cuda_stream));
    } else if (dim <= CUDA_BLOCK_SIZE_4096 && max_threads >= CUDA_BLOCK_SIZE_4096) {
        CHECK_STATUS(launchKernel<CUDA_BLOCK_SIZE_4096>(batch_size, nhead, dim, y, _info.atype, stride_y_batch, stride_y_nhead, x, stride_x_batch, stride_x_nhead, w, _info.wtype, _info.epsilon, cuda_stream));
    } else if (max_threads >= CUDA_BLOCK_SIZE_4096) {
        CHECK_STATUS(launchKernel<CUDA_BLOCK_SIZE_4096>(batch_size, nhead, dim, y, _info.atype, stride_y_batch, stride_y_nhead, x, stride_x_batch, stride_x_nhead, w, _info.wtype, _info.epsilon, cuda_stream));
    } else if (max_threads >= CUDA_BLOCK_SIZE_2048) {
        CHECK_STATUS(launchKernel<CUDA_BLOCK_SIZE_2048>(batch_size, nhead, dim, y, _info.atype, stride_y_batch, stride_y_nhead, x, stride_x_batch, stride_x_nhead, w, _info.wtype, _info.epsilon, cuda_stream));
    } else if (max_threads >= CUDA_BLOCK_SIZE_1024) {
        CHECK_STATUS(launchKernel<CUDA_BLOCK_SIZE_1024>(batch_size, nhead, dim, y, _info.atype, stride_y_batch, stride_y_nhead, x, stride_x_batch, stride_x_nhead, w, _info.wtype, _info.epsilon, cuda_stream));
    } else if (max_threads >= CUDA_BLOCK_SIZE_512) {
        CHECK_STATUS(launchKernel<CUDA_BLOCK_SIZE_512>(batch_size, nhead, dim, y, _info.atype, stride_y_batch, stride_y_nhead, x, stride_x_batch, stride_x_nhead, w, _info.wtype, _info.epsilon, cuda_stream));
    } else if (max_threads >= CUDA_BLOCK_SIZE_256) {
        CHECK_STATUS(launchKernel<CUDA_BLOCK_SIZE_256>(batch_size, nhead, dim, y, _info.atype, stride_y_batch, stride_y_nhead, x, stride_x_batch, stride_x_nhead, w, _info.wtype, _info.epsilon, cuda_stream));
    } else if (max_threads >= CUDA_BLOCK_SIZE_128) {
        CHECK_STATUS(launchKernel<CUDA_BLOCK_SIZE_128>(batch_size, nhead, dim, y, _info.atype, stride_y_batch, stride_y_nhead, x, stride_x_batch, stride_x_nhead, w, _info.wtype, _info.epsilon, cuda_stream));
    } else if (max_threads >= CUDA_BLOCK_SIZE_64) {
        CHECK_STATUS(launchKernel<CUDA_BLOCK_SIZE_64>(batch_size, nhead, dim, y, _info.atype, stride_y_batch, stride_y_nhead, x, stride_x_batch, stride_x_nhead, w, _info.wtype, _info.epsilon, cuda_stream));
    } else {
        return INFINI_STATUS_DEVICE_ARCHITECTURE_NOT_SUPPORTED;
    }
    return INFINI_STATUS_SUCCESS;
}
} // namespace op::rms_norm::nvidia
