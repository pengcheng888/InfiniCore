#include "../../../devices/moore/moore_common.h"
#include "../../../devices/moore/moore_kernel_common.h"
#include "../cuda/kernel.cuh"
#include "paged_caching_moore.h"

template <typename Tdata, int NUM_THREADS>
INFINIOP_MOORE_KERNEL pagedCaching(
    Tdata *k_cache, Tdata *v_cache,
    const Tdata *k, const Tdata *v,
    const int64_t *slot_mapping,
    const size_t head_size, const size_t v_head_size, const size_t block_size,
    const ptrdiff_t k_src_stride, const ptrdiff_t v_src_stride,
    const ptrdiff_t k_src_head_stride, const ptrdiff_t v_src_head_stride,
    const ptrdiff_t k_cache_block_stride, const ptrdiff_t v_cache_block_stride,
    const ptrdiff_t k_cache_head_stride, const ptrdiff_t v_cache_head_stride,
    const ptrdiff_t k_cache_slot_stride, const ptrdiff_t v_cache_slot_stride) {
    op::paged_caching::cuda::pagedCachingKernel<Tdata, NUM_THREADS>(
        k_cache, v_cache, k, v, slot_mapping, head_size, v_head_size,
        block_size, k_src_stride, v_src_stride,
        k_src_head_stride, v_src_head_stride,
        k_cache_block_stride, v_cache_block_stride, k_cache_head_stride, v_cache_head_stride, k_cache_slot_stride, v_cache_slot_stride);
}

namespace op::paged_caching::moore {
namespace {
// Eight BF16 values per 16-byte transaction, one 128-thread block per token.
// Keep the K and V strides independent: V can be a view into the QKV projection.
constexpr int kPack = 8;
constexpr int kHeadDim = 128;
constexpr int kHeads = 8;
constexpr int kPacksPerHead = kHeadDim / kPack;
constexpr int kThreads = kHeads * kPacksPerHead;

struct PackedStrides {
    ptrdiff_t token, head, cache_block, cache_head, cache_slot;
};

INFINIOP_MOORE_KERNEL pagedCachingBf16x8(
    uint4 *kc, uint4 *vc, const uint4 *k, const uint4 *v, const int64_t *slots,
    PackedStrides ks, PackedStrides vs, int block_shift) {
    const auto token = blockIdx.x;
    const int64_t slot = slots[token];
    if (slot < 0) {
        return;
    }
    const int head = threadIdx.x / kPacksPerHead;
    const int lane = threadIdx.x % kPacksPerHead;
    const int64_t block = slot >> block_shift;
    const int64_t offset = slot & ((int64_t{1} << block_shift) - 1);
    const auto kv = k[token * ks.token + head * ks.head + lane];
    const auto vv = v[token * vs.token + head * vs.head + lane];
    kc[block * ks.cache_block + head * ks.cache_head + offset * ks.cache_slot + lane] = kv;
    vc[block * vs.cache_block + head * vs.cache_head + offset * vs.cache_slot + lane] = vv;
}

bool canPack(const PagedCachingInfo &info) {
    if (info.dtype != INFINI_DTYPE_BF16 || info.num_kv_heads != kHeads
        || info.head_size != kHeadDim || info.v_head_size != kHeadDim
        || info.block_size == 0 || (info.block_size & (info.block_size - 1)) != 0) {
        return false;
    }
    for (auto stride : {info.k_src_stride, info.v_src_stride, info.k_src_head_stride, info.v_src_head_stride,
                        info.k_cache_block_stride, info.v_cache_block_stride, info.k_cache_head_stride,
                        info.v_cache_head_stride, info.k_cache_slot_stride, info.v_cache_slot_stride}) {
        if (stride <= 0 || stride % kPack != 0) {
            return false;
        }
    }
    return true;
}
} // namespace

// PIMPL struct definition
struct Descriptor::Opaque {
    std::shared_ptr<device::moore::Handle::Internal> internal;
    int block_shift = -1;
};

// Destructor implementation
Descriptor::~Descriptor() {
    delete _opaque;
}

// Static factory method implementation
infiniStatus_t Descriptor::create(
    infiniopHandle_t handle,
    Descriptor **desc_ptr,
    infiniopTensorDescriptor_t k_cache_desc,
    infiniopTensorDescriptor_t v_cache_desc,
    infiniopTensorDescriptor_t k_desc,
    infiniopTensorDescriptor_t v_desc,
    infiniopTensorDescriptor_t slot_mapping_desc) {

    auto info = PagedCachingInfo::create(k_cache_desc, v_cache_desc, k_desc, v_desc, slot_mapping_desc);
    CHECK_RESULT(info);

    auto layout = info.take();
    auto *opaque = new Opaque{reinterpret_cast<device::moore::Handle *>(handle)->internal()};
    if (canPack(layout) && k_cache_desc->ndim() == 4 && v_cache_desc->ndim() == 4
        && k_desc->stride(2) == 1 && v_desc->stride(2) == 1
        && k_cache_desc->stride(3) == 1 && v_cache_desc->stride(3) == 1
        && slot_mapping_desc->stride(0) == 1
        && opaque->internal->maxThreadsPerBlock() >= kThreads
        && layout.num_tokens <= static_cast<size_t>(opaque->internal->gridSizeX())) {
        opaque->block_shift = __builtin_ctzll(layout.block_size);
    }
    *desc_ptr = new Descriptor(opaque, layout, 0, handle->device, handle->device_id);

    return INFINI_STATUS_SUCCESS;
}

// The launchKernel function is a templated helper to encapsulate the MUSA kernel launch.
// It sets up grid/block dimensions and calls the device-side kernel.
template <int NUM_THREADS>
infiniStatus_t launchKernel(const PagedCachingInfo &info,
                            void *k_cache, void *v_cache,
                            infiniDtype_t dtype,
                            const void *k, const void *v,
                            const void *slot_mapping,
                            size_t num_tokens, size_t num_kv_heads, size_t head_size, size_t v_head_size, size_t block_size,
                            ptrdiff_t k_src_stride, ptrdiff_t v_src_stride,
                            ptrdiff_t k_src_head_stride, ptrdiff_t v_src_head_stride,
                            ptrdiff_t k_cache_block_stride, ptrdiff_t v_cache_block_stride,
                            ptrdiff_t k_cache_head_stride, ptrdiff_t v_cache_head_stride,
                            ptrdiff_t k_cache_slot_stride, ptrdiff_t v_cache_slot_stride,
                            musaStream_t stream) {

    // Grid dimension is 1D, with one block per token, as we decided.
    dim3 grid(uint64_t(num_kv_heads), uint64_t(num_tokens), 1);
    // Block dimension is 1D, using the number of threads specified at compile time.
    dim3 block(NUM_THREADS);

    // This kernel does not require dynamic shared memory.
    size_t shared_mem_size = 0;

    // Launch the device-side MUSA kernel.
    if (dtype == INFINI_DTYPE_F16) {
        pagedCaching<half, NUM_THREADS>
            <<<grid, block, shared_mem_size, stream>>>(
                (half *)k_cache,
                (half *)v_cache,
                (const half *)k,
                (const half *)v,
                (const int64_t *)slot_mapping,
                head_size,
                v_head_size,
                block_size,
                k_src_stride,
                v_src_stride,
                k_src_head_stride,
                v_src_head_stride,
                k_cache_block_stride,
                v_cache_block_stride,
                k_cache_head_stride,
                v_cache_head_stride,
                k_cache_slot_stride,
                v_cache_slot_stride);
    } else if (dtype == INFINI_DTYPE_BF16) {
        pagedCaching<__mt_bfloat16, NUM_THREADS>
            <<<grid, block, shared_mem_size, stream>>>(
                (__mt_bfloat16 *)k_cache,
                (__mt_bfloat16 *)v_cache,
                (const __mt_bfloat16 *)k,
                (const __mt_bfloat16 *)v,
                (const int64_t *)slot_mapping,
                head_size,
                v_head_size,
                block_size,
                k_src_stride,
                v_src_stride,
                k_src_head_stride,
                v_src_head_stride,
                k_cache_block_stride,
                v_cache_block_stride,
                k_cache_head_stride,
                v_cache_head_stride,
                k_cache_slot_stride,
                v_cache_slot_stride);
    } else if (dtype == INFINI_DTYPE_F32) {
        pagedCaching<float, NUM_THREADS>
            <<<grid, block, shared_mem_size, stream>>>(
                (float *)k_cache,
                (float *)v_cache,
                (const float *)k,
                (const float *)v,
                (const int64_t *)slot_mapping,
                head_size,
                v_head_size,
                block_size,
                k_src_stride,
                v_src_stride,
                k_src_head_stride,
                v_src_head_stride,
                k_cache_block_stride,
                v_cache_block_stride,
                k_cache_head_stride,
                v_cache_head_stride,
                k_cache_slot_stride,
                v_cache_slot_stride);
    } else {
        return INFINI_STATUS_BAD_TENSOR_DTYPE;
    }
    return INFINI_STATUS_SUCCESS;
}

// Execution method implementation
infiniStatus_t Descriptor::calculate(
    void *workspace, size_t workspace_size,
    void *k_cache, void *v_cache,
    const void *k, const void *v,
    const void *slot_mapping,
    void *stream_) const {

    musaStream_t stream = (musaStream_t)stream_;

    if (_info.num_tokens == 0) {
        return INFINI_STATUS_SUCCESS;
    }

    // Actual data pointers may change between executions of the same descriptor.
    const auto addresses = reinterpret_cast<uintptr_t>(k) | reinterpret_cast<uintptr_t>(v)
                         | reinterpret_cast<uintptr_t>(k_cache) | reinterpret_cast<uintptr_t>(v_cache);
    if (_opaque->block_shift >= 0 && addresses % sizeof(uint4) == 0) {
        const PackedStrides ks{_info.k_src_stride / kPack, _info.k_src_head_stride / kPack,
                               _info.k_cache_block_stride / kPack, _info.k_cache_head_stride / kPack,
                               _info.k_cache_slot_stride / kPack};
        const PackedStrides vs{_info.v_src_stride / kPack, _info.v_src_head_stride / kPack,
                               _info.v_cache_block_stride / kPack, _info.v_cache_head_stride / kPack,
                               _info.v_cache_slot_stride / kPack};
        pagedCachingBf16x8<<<_info.num_tokens, kThreads, 0, stream>>>(
            static_cast<uint4 *>(k_cache), static_cast<uint4 *>(v_cache),
            static_cast<const uint4 *>(k), static_cast<const uint4 *>(v),
            static_cast<const int64_t *>(slot_mapping), ks, vs, _opaque->block_shift);
        CHECK_MOORE(musaGetLastError());
        return INFINI_STATUS_SUCCESS;
    }

    // Dispatch logic based on the GPU's maximum threads per block.
    // This allows selecting the largest, most efficient block size the hardware supports.
    if (_opaque->internal->maxThreadsPerBlock() >= MOORE_BLOCK_SIZE_1024) {
        // Dispatch based on data type for a 1024-thread block.
        launchKernel<MOORE_BLOCK_SIZE_1024>(
            _info, k_cache, v_cache, _info.dtype, k, v, slot_mapping,
            _info.num_tokens, _info.num_kv_heads, _info.head_size, _info.v_head_size, _info.block_size,
            _info.k_src_stride, _info.v_src_stride,
            _info.k_src_head_stride, _info.v_src_head_stride,
            _info.k_cache_block_stride, _info.v_cache_block_stride,
            _info.k_cache_head_stride, _info.v_cache_head_stride,
            _info.k_cache_slot_stride, _info.v_cache_slot_stride,
            stream);
    } else if (_opaque->internal->maxThreadsPerBlock() >= MOORE_BLOCK_SIZE_512) {
        launchKernel<MOORE_BLOCK_SIZE_512>(
            _info, k_cache, v_cache, _info.dtype, k, v, slot_mapping,
            _info.num_tokens, _info.num_kv_heads, _info.head_size, _info.v_head_size, _info.block_size,
            _info.k_src_stride, _info.v_src_stride,
            _info.k_src_head_stride, _info.v_src_head_stride,
            _info.k_cache_block_stride, _info.v_cache_block_stride,
            _info.k_cache_head_stride, _info.v_cache_head_stride,
            _info.k_cache_slot_stride, _info.v_cache_slot_stride,
            stream);
    } else {
        // If the GPU is older and supports fewer threads, return an error.
        return INFINI_STATUS_DEVICE_ARCHITECTURE_NOT_SUPPORTED;
    }

    return INFINI_STATUS_SUCCESS;
}

} // namespace op::paged_caching::moore
