#include "../../../devices/moore/moore_common.h"
#include "../../../devices/moore/moore_kernel_common.h"

#include "swiglu_moore_musa.h"
#include "swiglu_moore_musa_kernel.h"

#include <cstdint>

template <typename T, unsigned int BLOCK_SIZE>
INFINIOP_MOORE_KERNEL SwiGLUCuda(
    T *c,
    const T *a,
    const T *b,
    int length,
    size_t batch, size_t seq_len, size_t hidden_dim,
    ptrdiff_t c_strides_0, ptrdiff_t c_strides_1, ptrdiff_t c_strides_2,
    ptrdiff_t a_strides_0, ptrdiff_t a_strides_1, ptrdiff_t a_strides_2,
    ptrdiff_t b_strides_0, ptrdiff_t b_strides_1, ptrdiff_t b_strides_2) {
    SwiGLUCudaKernel<T, BLOCK_SIZE>(c, a, b, length, batch, seq_len, hidden_dim,
                                    c_strides_0, c_strides_1, c_strides_2,
                                    a_strides_0, a_strides_1, a_strides_2,
                                    b_strides_0, b_strides_1, b_strides_2);
}

namespace op::swiglu_cuda::moore {

namespace {
constexpr unsigned int kHidden = 12288;
constexpr unsigned int kThreads = 256;
constexpr unsigned int kPack = sizeof(uint4) / sizeof(__mt_bfloat16);
constexpr unsigned int kPacksPerRow = kHidden / kPack;
constexpr unsigned int kBlocksPerRow = kPacksPerRow / kThreads;
static_assert(kHidden % (kThreads * kPack) == 0, "Each row needs whole blocks");

// Gate and up are views of a fused projection. Their row strides are twice
// the output stride. Vectorize the loads and store, preserving BF16 rounding.
INFINIOP_MOORE_KERNEL swiGLUPackedBf16(
    uint4 *out, const uint4 *up, const uint4 *gate) {
    const size_t dst = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x;
    const size_t row = blockIdx.x / kBlocksPerRow;
    const size_t src = dst + row * kPacksPerRow;
    const uint4 up_pack = up[src];
    const uint4 gate_pack = gate[src];
    __mt_bfloat16 u[kPack], g[kPack], y[kPack];
    __builtin_memcpy(u, &up_pack, sizeof(up_pack));
    __builtin_memcpy(g, &gate_pack, sizeof(gate_pack));
#pragma unroll
    for (unsigned int i = 0; i < kPack; ++i) {
        const __mt_bfloat16 sig = sigmoid(g[i]);
        const float silu = __fmul_rn(float(g[i]), float(sig));
        y[i] = __float2bfloat16_rn(__fmul_rn(silu, float(u[i])));
    }
    uint4 result;
    __builtin_memcpy(&result, y, sizeof(result));
    out[dst] = result;
}

bool isPackedLayout(const SwiGLUCudaInfo &info) {
    return info.dtype == INFINI_DTYPE_BF16 && info.batch == 1 && info.hidden_dim == kHidden
        && info.a_strides_2 == 1 && info.b_strides_2 == 1 && info.c_strides_2 == 1
        && info.a_strides_1 == 2 * kHidden && info.b_strides_1 == 2 * kHidden
        && info.c_strides_1 == kHidden;
}
} // namespace

struct Descriptor::Opaque {
    std::shared_ptr<device::moore::Handle::Internal> internal;
    size_t packed_blocks = 0;
};

Descriptor::~Descriptor() {
    delete _opaque;
}

infiniStatus_t Descriptor::create(
    infiniopHandle_t handle,
    Descriptor **desc_ptr,
    infiniopTensorDescriptor_t c_desc,
    infiniopTensorDescriptor_t a_desc,
    infiniopTensorDescriptor_t b_desc) {

    auto info = SwiGLUCudaInfo::createSwiGLUCudaInfo(c_desc, a_desc, b_desc);
    CHECK_RESULT(info);

    auto layout = info.take();
    auto *opaque = new Opaque{reinterpret_cast<device::moore::Handle *>(handle)->internal()};
    if ((c_desc->ndim() == 2 || c_desc->ndim() == 3) && isPackedLayout(layout)
        && opaque->internal->maxThreadsPerBlock() >= kThreads
        && layout.seq_len <= static_cast<size_t>(opaque->internal->gridSizeX()) / kBlocksPerRow) {
        opaque->packed_blocks = layout.seq_len * kBlocksPerRow;
    }
    *desc_ptr = new Descriptor(opaque, layout, 0, handle->device, handle->device_id);
    return INFINI_STATUS_SUCCESS;
}

template <unsigned int BLOCK_SIZE, typename T>
infiniStatus_t calculate_swiglu_cuda(
    const SwiGLUCudaInfo &info,
    T *c,
    const T *a,
    const T *b,
    musaStream_t stream,
    void *workspace) {

    int length = (int)info.length;
    size_t batch = info.batch;
    size_t seq_len = info.seq_len;
    size_t hidden_dim = info.hidden_dim;
    ptrdiff_t c_strides_0 = info.c_strides_0;
    ptrdiff_t c_strides_1 = info.c_strides_1;
    ptrdiff_t c_strides_2 = info.c_strides_2;
    ptrdiff_t a_strides_0 = info.a_strides_0;
    ptrdiff_t a_strides_1 = info.a_strides_1;
    ptrdiff_t a_strides_2 = info.a_strides_2;
    ptrdiff_t b_strides_0 = info.b_strides_0;
    ptrdiff_t b_strides_1 = info.b_strides_1;
    ptrdiff_t b_strides_2 = info.b_strides_2;

    int num_blocks = (length + BLOCK_SIZE - 1) / BLOCK_SIZE;
    SwiGLUCuda<T, BLOCK_SIZE>
        <<<num_blocks, BLOCK_SIZE, 0, stream>>>(c, a, b, length, batch, seq_len, hidden_dim,
                                                c_strides_0, c_strides_1, c_strides_2,
                                                a_strides_0, a_strides_1, a_strides_2,
                                                b_strides_0, b_strides_1, b_strides_2);

    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t Descriptor::calculate(
    void *workspace,
    size_t workspace_size,
    void *c,
    const void *a,
    const void *b,
    void *stream_) const {

    if (workspace_size < _workspace_size) {
        return INFINI_STATUS_INSUFFICIENT_WORKSPACE;
    }

    musaStream_t stream = (musaStream_t)stream_;
    if (_info.length == 0) {
        return INFINI_STATUS_SUCCESS;
    }

    // A descriptor may be reused for different storage offsets.
    const auto addresses = reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)
                         | reinterpret_cast<uintptr_t>(c);
    if (_opaque->packed_blocks && addresses % sizeof(uint4) == 0 && c != a && c != b) {
        swiGLUPackedBf16<<<_opaque->packed_blocks, kThreads, 0, stream>>>(
            static_cast<uint4 *>(c), static_cast<const uint4 *>(a), static_cast<const uint4 *>(b));
        CHECK_MOORE(musaGetLastError());
        return INFINI_STATUS_SUCCESS;
    }

#define CALCULATE_SWIGLU_CUDA(BLOCK_SIZE, TDATA) \
    calculate_swiglu_cuda<BLOCK_SIZE, TDATA>(_info, (TDATA *)c, (const TDATA *)a, (const TDATA *)b, stream, workspace)
#define CALCULATE_SWIGLU_CUDA_WITH_BLOCK_SIZE(BLOCK_SIZE)            \
    {                                                                \
        if (_info.dtype == INFINI_DTYPE_F16)                         \
            return CALCULATE_SWIGLU_CUDA(BLOCK_SIZE, half);          \
        else if (_info.dtype == INFINI_DTYPE_F32)                    \
            return CALCULATE_SWIGLU_CUDA(BLOCK_SIZE, float);         \
        else if (_info.dtype == INFINI_DTYPE_BF16)                   \
            return CALCULATE_SWIGLU_CUDA(BLOCK_SIZE, __mt_bfloat16); \
        else                                                         \
            return INFINI_STATUS_BAD_TENSOR_DTYPE;                   \
    }

    if (_opaque->internal->maxThreadsPerBlock() == MOORE_BLOCK_SIZE_512) {
        CALCULATE_SWIGLU_CUDA_WITH_BLOCK_SIZE(MOORE_BLOCK_SIZE_512)
    } else if (_opaque->internal->maxThreadsPerBlock() == MOORE_BLOCK_SIZE_1024) {
        CALCULATE_SWIGLU_CUDA_WITH_BLOCK_SIZE(MOORE_BLOCK_SIZE_1024)
    } else if (_opaque->internal->maxThreadsPerBlock() == MOORE_BLOCK_SIZE_2048) {
        CALCULATE_SWIGLU_CUDA_WITH_BLOCK_SIZE(MOORE_BLOCK_SIZE_2048)
    } else {
        return INFINI_STATUS_DEVICE_ARCHITECTURE_NOT_SUPPORTED;
    }

    return INFINI_STATUS_SUCCESS;
}
} // namespace op::swiglu_cuda::moore
