#include "infinicore/ops/vllm_qk_rope.hpp"

#ifdef ENABLE_MOORE_MATE_FLASH_ATTN
#include "infinicore/context/context.hpp"
#include "infinicore/graph/graph.hpp"
#include "infinicore/ops/moore/mate.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#endif

namespace infinicore::op {

#ifdef ENABLE_MOORE_MATE_FLASH_ATTN
namespace {
namespace mate = ::infini::ops::linked::tvm_ffi::moore::detail;

// Use the exported, checked TVM-FFI entry, never a mangled C++ launch symbol.
// Keep the library resident while a recorded device graph can still reference it.
void *plugin() {
    static const auto handle = []() -> void * {
        const char *path = std::getenv("INFINICORE_MOORE_QK_ROPE_SO");
        if (!path || !*path) {
            return nullptr;
        }
        if (*path != '/') {
            std::fprintf(stderr, "[InfiniCore] INFINICORE_MOORE_QK_ROPE_SO requires an absolute path, using separate ops\n");
            return nullptr;
        }
        mate::DlLibrary lib{dlopen(path, RTLD_NOW | RTLD_LOCAL)};
        if (!lib) {
            std::fprintf(stderr, "[InfiniCore] Cannot load %s: %s, using separate ops\n", path, dlerror());
            return nullptr;
        }
        return lib.release();
    }();
    return handle;
}

TVMFFISafeCallType resolve(const char *symbol) {
    auto handle = plugin();
    if (!handle) {
        return nullptr;
    }
    auto f = reinterpret_cast<TVMFFISafeCallType>(dlsym(handle, symbol));
    if (!f) {
        std::fprintf(stderr, "[InfiniCore] Missing %s in QK RoPE plugin, skipping this fusion\n", symbol);
    }
    return f;
}

TVMFFISafeCallType entry() {
    static const auto fn = resolve("__tvm_ffi_sgl_musa_fused_qk_rmsnorm_mrope");
    return fn;
}

TVMFFISafeCallType cache_entry() {
    static const auto fn = []() -> TVMFFISafeCallType {
        const char *flag = std::getenv("INFINICORE_MOORE_QK_ROPE_CACHE");
        if (!flag || std::strcmp(flag, "1") != 0) {
            return nullptr;
        }
        return resolve("__tvm_ffi_sgl_musa_fused_qk_rmsnorm_mrope_cache_out");
    }();
    return fn;
}

// Only descriptors are copied. The model/graph allocator owns the device memory.
struct View {
    int64_t shape[3]{};
    int64_t stride[3]{};
    DLTensor dl{};

    explicit View(const Tensor &x) {
        dl.data = const_cast<std::byte *>(x->data());
        dl.device = {kDLExtDev, static_cast<int32_t>(x->device().getIndex())};
        dl.dtype = x->dtype() == DataType::I64 ? DLDataType{kDLInt, 64, 1} : DLDataType{kDLBfloat, 16, 1};
        dl.ndim = static_cast<int32_t>(x->ndim());
        dl.shape = shape;
        dl.strides = stride;
        for (int i = 0; i < dl.ndim; ++i) {
            shape[i] = x->size(i);
            stride[i] = x->stride(i);
        }
    }
    View(const View &) = delete;
    tvm::ffi::TensorView get() const { return tvm::ffi::TensorView(&dl); }
};

class VllmQkRoPE : public graph::GraphOperator {
public:
    VllmQkRoPE(const Tensor &qo, const Tensor &ko, const Tensor &q, const Tensor &k,
               const Tensor &qw, const Tensor &kw, const Tensor &pos, const Tensor &cs, double eps)
        : q_(q), k_(k), qw_(qw), kw_(kw), pos_(pos), cs_(cs), qo_(qo), ko_(ko), eps_(eps) {
        // A text-only MRoPE view broadcasts one row of position IDs to all three axes.
        pos_.dl.ndim = 2;
        pos_.shape[1] = pos_.shape[0];
        pos_.shape[0] = 3;
        pos_.stride[0] = 0;
        pos_.stride[1] = 1;
    }

    void run() const override {
        mate::TvmStreamGuard guard(q_.dl.device, context::getStream());
        tvm::ffi::Function::InvokeExternC(nullptr, entry(), q_.get(), k_.get(), qw_.get(), kw_.get(),
                                          pos_.get(), cs_.get(), qo_.get(), ko_.get(),
                                          true, 64, 0, 0, false, eps_, false);
    }

protected:
    View q_, k_, qw_, kw_, pos_, cs_, qo_, ko_;
    double eps_;
};

class VllmQkRoPECache final : public VllmQkRoPE {
public:
    VllmQkRoPECache(const Tensor &qo, const Tensor &ko, const Tensor &q, const Tensor &k,
                    const Tensor &v, const Tensor &qw, const Tensor &kw, const Tensor &pos,
                    const Tensor &cs, const Tensor &kc, const Tensor &vc, const Tensor &slots, double eps)
        : VllmQkRoPE(qo, ko, q, k, qw, kw, pos, cs, eps), v_(v), kc_(kc), vc_(vc), slots_(slots) {}

    void run() const override {
        mate::TvmStreamGuard guard(q_.dl.device, context::getStream());
        tvm::ffi::Function::InvokeExternC(nullptr, cache_entry(), q_.get(), k_.get(), v_.get(),
                                          qw_.get(), kw_.get(), pos_.get(), cs_.get(), qo_.get(), ko_.get(),
                                          kc_.get(), vc_.get(), slots_.get(), true, 64, 0, 0, false, eps_, false);
    }

private:
    View v_, kc_, vc_, slots_;
};

bool compatible(const Tensor &q, const Tensor &k, const Tensor &qw, const Tensor &kw,
                const Tensor &pos, const Tensor &cs) {
    if (!q || !k || !qw || !kw || !pos || !cs || q->device().getType() != Device::Type::MOORE) {
        return false;
    }
    for (auto x : {&q, &k, &qw, &kw, &cs}) {
        if ((*x)->device() != q->device() || (*x)->dtype() != DataType::BF16
            || reinterpret_cast<uintptr_t>((*x)->data()) % 16 != 0) {
            return false;
        }
    }
    auto heads = [](const Tensor &x, int n) {
        return x->ndim() == 3 && x->size(1) == static_cast<size_t>(n) && x->size(2) == 128
            && x->stride(2) == 1 && x->stride(1) == 128 && x->stride(0) >= n * 128 && x->stride(0) % 8 == 0;
    };
    if (!heads(q, 32) || !heads(k, 8)) {
        return false;
    }
    const auto tokens = q->size(0);
    return tokens > 0 && tokens <= static_cast<size_t>(std::numeric_limits<int>::max() / 6144)
        && q->stride(0) <= 6144 && k->stride(0) <= 6144 && k->size(0) == tokens
        && qw->ndim() == 1 && qw->size(0) == 128 && qw->stride(0) == 1
        && kw->ndim() == 1 && kw->size(0) == 128 && kw->stride(0) == 1
        && cs->ndim() == 2 && cs->size(0) > 0 && cs->size(1) == 128 && cs->is_contiguous()
        && pos->device() == q->device() && pos->dtype() == DataType::I64
        && pos->ndim() == 1 && pos->size(0) == tokens && pos->stride(0) == 1;
}

bool compatible_cache(const Tensor &q, const Tensor &v, const Tensor &kc,
                      const Tensor &vc, const Tensor &slots) {
    for (auto x : {&v, &kc, &vc}) {
        if (!*x || (*x)->device() != q->device() || (*x)->dtype() != DataType::BF16
            || reinterpret_cast<uintptr_t>((*x)->data()) % 16 != 0) {
            return false;
        }
    }
    // The H128 cache-out kernel addresses each physical slot as one flat NHD row.
    return v->ndim() == 3 && v->size(0) == q->size(0) && v->size(1) == 8 && v->size(2) == 128
        && v->stride(2) == 1 && v->stride(1) == 128 && v->stride(0) >= 1024
        && v->stride(0) <= 6144 && v->stride(0) % 8 == 0
        && kc->ndim() == 2 && kc->size(0) > 0 && kc->size(1) == 1024 && vc->shape() == kc->shape()
        && kc->is_contiguous() && vc->is_contiguous() && kc->data() != vc->data()
        && slots && slots->device() == q->device() && slots->dtype() == DataType::I64
        && slots->ndim() == 1 && slots->size(0) == q->size(0) && slots->stride(0) == 1;
}
} // namespace
#endif

bool vllm_qk_rope_available() {
#ifdef ENABLE_MOORE_MATE_FLASH_ATTN
    return entry() != nullptr;
#else
    return false;
#endif
}

bool try_vllm_qk_rope(Tensor &q, Tensor &k, const Tensor &qw, const Tensor &kw,
                      const Tensor &positions, const Tensor &cos_sin, double eps) {
#ifdef ENABLE_MOORE_MATE_FLASH_ATTN
    if (!entry() || !std::isfinite(eps) || eps <= 0 || !compatible(q, k, qw, kw, positions, cos_sin)) {
        return false;
    }
    auto qo = Tensor::empty(q->shape(), q->dtype(), q->device());
    auto ko = Tensor::empty(k->shape(), k->dtype(), k->device());
    INFINICORE_GRAPH_OP_RECORD_OR_RUN(VllmQkRoPE, qo, ko, q, k, qw, kw, positions, cos_sin, eps);
    q = std::move(qo);
    k = std::move(ko);
    return true;
#else
    return false;
#endif
}

bool vllm_qk_rope_cache_available() {
#ifdef ENABLE_MOORE_MATE_FLASH_ATTN
    return cache_entry() != nullptr;
#else
    return false;
#endif
}

bool try_vllm_qk_rope_cache(Tensor &q, Tensor &k, const Tensor &v, const Tensor &qw, const Tensor &kw,
                            const Tensor &positions, const Tensor &cos_sin, const Tensor &k_cache,
                            const Tensor &v_cache, const Tensor &slot_mapping, double eps) {
#ifdef ENABLE_MOORE_MATE_FLASH_ATTN
    if (!cache_entry() || !std::isfinite(eps) || eps <= 0 || !compatible(q, k, qw, kw, positions, cos_sin)
        || !compatible_cache(q, v, k_cache, v_cache, slot_mapping)) {
        return false;
    }
    auto qo = Tensor::empty(q->shape(), q->dtype(), q->device());
    auto ko = Tensor::empty(k->shape(), k->dtype(), k->device());
    // Never retry after dispatch: the external operator may already have written KV slots.
    INFINICORE_GRAPH_OP_RECORD_OR_RUN(VllmQkRoPECache, qo, ko, q, k, v, qw, kw, positions, cos_sin,
                                     k_cache, v_cache, slot_mapping, eps);
    q = std::move(qo);
    k = std::move(ko);
    return true;
#else
    return false;
#endif
}

} // namespace infinicore::op
