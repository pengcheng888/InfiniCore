#if defined(ENABLE_MOORE_MATE_FLASH_ATTN)

#include "infinicore/ops/mha_kvcache.hpp"

#include "infinicore/adaptor/aten_adaptor.hpp"
#include "infinicore/ops/moore/mate.h"

#include <pybind11/pybind11.h>
#include <torch/csrc/utils/pybind.h>
#include <tvm/ffi/container/array.h>

#include <cmath>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <vector>

namespace infinicore::op::mha_kvcache_impl::flashattn_moore {

namespace py = pybind11;
namespace mate = ::infini::ops::linked::tvm_ffi::moore;
using mate::OptionalTensorView;

namespace {

class LocalMUSAStreamGuard {
public:
    explicit LocalMUSAStreamGuard(const c10::musa::MUSAStream &s)
        : prev_(c10::musa::getCurrentMUSAStream(s.device_index())) {
        c10::musa::setCurrentMUSAStream(s);
    }
    ~LocalMUSAStreamGuard() {
        c10::musa::setCurrentMUSAStream(prev_);
    }
    LocalMUSAStreamGuard(const LocalMUSAStreamGuard &) = delete;
    LocalMUSAStreamGuard &operator=(const LocalMUSAStreamGuard &) = delete;

private:
    c10::musa::MUSAStream prev_;
};

py::object PythonTensor(const std::optional<at::Tensor> &tensor) {
    return tensor.has_value() ? py::cast(*tensor) : py::none();
}

void CallCombine(mate::MateFmhaRuntime &runtime,
                 mate::detail::DlPackTensor &out,
                 mate::detail::DlPackTensor &lse,
                 const tvm::ffi::Array<tvm::ffi::Tensor> &accumulators,
                 int max_seqlen_q,
                 int num_splits) {
    auto *combine = runtime.Combine();
    if (num_splits > 1 && combine == nullptr) {
        throw std::runtime_error(
            "MATE selected split-KV execution without a combine kernel");
    }
    if (num_splits <= 1) {
        return;
    }

    tvm::ffi::Function::InvokeExternC(
        nullptr,
        combine->Entry(),
        OptionalTensorView{},
        OptionalTensorView{},
        tvm::ffi::Optional<int>{max_seqlen_q},
        tvm::ffi::TensorView(out.Get()),
        tvm::ffi::TensorView(lse.Get()),
        tvm::ffi::TensorView(accumulators[0]),
        tvm::ffi::TensorView(accumulators[1]),
        OptionalTensorView{},
        int{num_splits});
}

} // namespace

struct PlannedMeta {
    graph::GraphTensor out;
    graph::GraphTensor q;
    graph::GraphTensor k_cache;
    graph::GraphTensor v_cache;
    graph::GraphTensor seqlens_k;
    graph::GraphTensor block_table;
    std::optional<graph::GraphTensor> alibi_slopes;
    float scale;
    std::shared_ptr<mate::MateFmhaRuntime> runtime;
    std::optional<at::Tensor> internal_lse;
    std::mutex mutex;
};

void *plan(Tensor out,
           const Tensor &q,
           const Tensor &k_cache,
           const Tensor &v_cache,
           const Tensor &seqlens_k,
           const Tensor &block_table,
           std::optional<Tensor> alibi_slopes,
           float scale) {
    auto *p = new PlannedMeta{
        graph::GraphTensor(out),
        graph::GraphTensor(q),
        graph::GraphTensor(k_cache),
        graph::GraphTensor(v_cache),
        graph::GraphTensor(seqlens_k),
        graph::GraphTensor(block_table),
        alibi_slopes ? std::optional<graph::GraphTensor>(graph::GraphTensor(*alibi_slopes)) : std::nullopt,
        scale,
        std::make_shared<mate::MateFmhaRuntime>()};

    LocalMUSAStreamGuard guard(infinicore::adaptor::get_musa_stream());
    auto out_tensor = infinicore::adaptor::to_aten_tensor(p->out);
    auto q_4d = infinicore::adaptor::to_aten_tensor(p->q);
    auto at_k_cache = infinicore::adaptor::to_aten_tensor(p->k_cache);
    auto at_v_cache = infinicore::adaptor::to_aten_tensor(p->v_cache);
    auto at_seqlens_k = infinicore::adaptor::to_aten_tensor(p->seqlens_k);
    auto at_block_table = infinicore::adaptor::to_aten_tensor(p->block_table);

    auto at_q = q_4d;
    auto temp_out = at::empty_like(out_tensor);
    const int64_t batch_size = at_q.size(0);
    const int64_t num_heads = at_q.size(2);
    const int64_t num_kv_heads = at_k_cache.size(2);
    const bool pack_gqa = num_heads != num_kv_heads;

    p->internal_lse.emplace(
        at::empty({batch_size, num_heads, at_q.size(1)}, temp_out.options().dtype(at::kFloat)));
    auto &lse = *p->internal_lse;

    py::gil_scoped_acquire gil;
    try {
        mate::detail::ModuleRecorder recorder;
        recorder.Forward().attr("_fmha_fwd")(
            py::arg("q") = at_q,
            py::arg("k") = at_k_cache,
            py::arg("v") = at_v_cache,
            py::arg("k_new") = py::none(),
            py::arg("v_new") = py::none(),
            py::arg("q_v") = py::none(),
            py::arg("cu_seqlens_q") = py::none(),
            py::arg("cu_seqlens_k") = py::none(),
            py::arg("cu_seqlens_k_new") = py::none(),
            py::arg("seqused_q") = py::none(),
            py::arg("seqused_k") = at_seqlens_k,
            py::arg("max_seqlen_q") = 1,
            py::arg("max_seqlen_k") = py::none(),
            py::arg("page_table") = at_block_table,
            py::arg("kv_batch_idx") = py::none(),
            py::arg("leftpad_k") = py::none(),
            py::arg("rotary_cos") = py::none(),
            py::arg("rotary_sin") = py::none(),
            py::arg("seqlens_rotary") = py::none(),
            py::arg("q_descale") = py::none(),
            py::arg("k_descale") = py::none(),
            py::arg("v_descale") = py::none(),
            py::arg("softmax_scale") = scale,
            py::arg("is_causal") = false,
            py::arg("window_size_left") = -1,
            py::arg("window_size_right") = -1,
            py::arg("attention_chunk") = 0,
            py::arg("learnable_sink") = py::none(),
            py::arg("softcap") = 0.0F,
            py::arg("is_rotary_interleaved") = false,
            py::arg("scheduler_metadata") = py::none(),
            py::arg("num_splits") = 0,
            py::arg("pack_gqa") = pack_gqa,
            py::arg("mp_margin") = 0,
            py::arg("return_lse") = true,
            py::arg("lse") = lse,
            py::arg("out") = temp_out,
            py::arg("cp_world_size") = 1,
            py::arg("cp_rank") = 0,
            py::arg("cp_tot_seqused_k") = py::none(),
            py::arg("only_qv") = false);
        p->runtime->Load(recorder.ForwardName(), recorder.CombineName());
    } catch (const py::error_already_set &error) {
        delete p;
        throw std::runtime_error(
            std::string("[mha_kvcache/moore] MATE plan bootstrap failed: ") +
            error.what());
    }

    return p;
}

void run(void *planned_meta) {
    auto *p = reinterpret_cast<PlannedMeta *>(planned_meta);
    if (p->alibi_slopes.has_value()) {
        throw std::runtime_error(
            "[mha_kvcache/moore] ALiBi not supported by mate flash_attn_with_kvcache");
    }

    std::lock_guard<std::mutex> lock(p->mutex);

    LocalMUSAStreamGuard guard(infinicore::adaptor::get_musa_stream());

    auto out_tensor = infinicore::adaptor::to_aten_tensor(p->out);
    auto q_4d = infinicore::adaptor::to_aten_tensor(p->q);
    auto k_cache = infinicore::adaptor::to_aten_tensor(p->k_cache);
    auto v_cache = infinicore::adaptor::to_aten_tensor(p->v_cache);
    auto seqlens_k = infinicore::adaptor::to_aten_tensor(p->seqlens_k);
    auto block_table = infinicore::adaptor::to_aten_tensor(p->block_table);

    auto q = q_4d;
    auto out = out_tensor;

    const int64_t block_size = k_cache.size(1);
    const int64_t max_seq_len = block_table.size(1) * block_size;
    const int64_t batch_size = q.size(0);
    const int64_t num_heads = q.size(2);
    const int64_t num_kv_heads = k_cache.size(2);
    const bool pack_gqa = num_heads != num_kv_heads;

    if (!p->internal_lse.has_value()) {
        p->internal_lse.emplace(
            at::empty({batch_size, num_heads, q.size(1)}, out.options().dtype(at::kFloat)));
    }
    auto &lse = *p->internal_lse;

    auto &runtime = *p->runtime;

    mate::detail::DlPackTensor dl_q{q};
    mate::detail::DlPackTensor dl_k_cache{k_cache};
    mate::detail::DlPackTensor dl_v_cache{v_cache};
    mate::detail::DlPackTensor dl_seqlens_k{seqlens_k};
    mate::detail::DlPackTensor dl_block_table{block_table};
    mate::detail::DlPackTensor dl_out{out};
    mate::detail::DlPackTensor dl_lse{lse};

    const mate::detail::TvmStreamGuard tvm_stream_guard{
        dl_q.Get()->device,
        infinicore::adaptor::get_musa_stream().stream()};
    const mate::detail::TvmAllocatorGuard allocator_guard{
        runtime.Allocator()};

    auto result = tvm::ffi::Function::InvokeExternC(
        nullptr,
        runtime.Forward().Entry(),
        tvm::ffi::TensorView(dl_q.Get()),
        tvm::ffi::TensorView(dl_k_cache.Get()),
        tvm::ffi::TensorView(dl_v_cache.Get()),
        OptionalTensorView{},
        OptionalTensorView{},
        OptionalTensorView{},
        OptionalTensorView{},
        OptionalTensorView{},
        OptionalTensorView{},
        OptionalTensorView{},
        tvm::ffi::TensorView(dl_seqlens_k.Get()),
        tvm::ffi::Optional<int>{1},
        tvm::ffi::Optional<int>{},
        tvm::ffi::TensorView(dl_block_table.Get()),
        OptionalTensorView{},
        OptionalTensorView{},
        OptionalTensorView{},
        OptionalTensorView{},
        OptionalTensorView{},
        OptionalTensorView{},
        OptionalTensorView{},
        OptionalTensorView{},
        static_cast<float>(p->scale),
        false,
        int{-1},
        int{-1},
        int{0},
        0.0F,
        int{0},
        int{0},
        OptionalTensorView{},
        OptionalTensorView{},
        tvm::ffi::TensorView(dl_out.Get()),
        tvm::ffi::TensorView(dl_lse.Get()),
        int{1},
        int{0},
        OptionalTensorView{},
        OptionalTensorView{},
        false);

    const auto outputs = result.cast<tvm::ffi::Array<tvm::ffi::Any>>();
    const auto accumulators =
        outputs[0].cast<tvm::ffi::Array<tvm::ffi::Tensor>>();
    const auto actual_num_splits = outputs[1].cast<int>();
    CallCombine(runtime, dl_out, dl_lse, accumulators, 1, actual_num_splits);
}

void cleanup(void **planned_meta_ptr) {
    delete *reinterpret_cast<PlannedMeta **>(planned_meta_ptr);
    *planned_meta_ptr = nullptr;
}

static bool registered = []() {
    MhaKVCache::plan_dispatcher().registerDevice(Device::Type::MOORE, &plan);
    MhaKVCache::run_dispatcher().registerDevice(Device::Type::MOORE, &run);
    MhaKVCache::cleanup_dispatcher().registerDevice(Device::Type::MOORE, &cleanup);
    return true;
}();

} // namespace infinicore::op::mha_kvcache_impl::flashattn_moore

#endif // ENABLE_MOORE_MATE_FLASH_ATTN
