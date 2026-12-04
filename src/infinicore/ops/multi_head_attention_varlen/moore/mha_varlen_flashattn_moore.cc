#if defined(ENABLE_MOORE_MATE_FLASH_ATTN)

#include "infinicore/ops/mha_varlen.hpp"

#include "infinicore/adaptor/aten_adaptor.hpp"
#include "infinicore/ops/moore/mate.h"

#include <pybind11/pybind11.h>
#include <torch/csrc/utils/pybind.h>
#include <tvm/ffi/container/array.h>

#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace infinicore::op::mha_varlen_impl::flashattn_moore {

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
                 mate::detail::DlPackTensor &cu_seqlens_q,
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
        OptionalTensorView{tvm::ffi::TensorView(cu_seqlens_q.Get())},
        OptionalTensorView{},
        tvm::ffi::Optional<int>{max_seqlen_q},
        tvm::ffi::TensorView(out.Get()),
        tvm::ffi::TensorView(lse.Get()),
        tvm::ffi::TensorView(accumulators[0]),
        tvm::ffi::TensorView(accumulators[1]),
        OptionalTensorView{},
        int{num_splits});
}

std::string RuntimeCacheKey(const at::Tensor &q,
                             const at::Tensor &k_cache,
                             const std::optional<at::Tensor> &block_table,
                             int max_seqlen_q,
                             int max_seqlen_k,
                             float scale) {
    std::ostringstream key;
    key << "device:" << q.device().index()
        << ",q_dtype:" << q.scalar_type()
        << ",k_dtype:" << k_cache.scalar_type()
        << ",q_shape:" << q.sizes()
        << ",q_strides:" << q.strides()
        << ",k_shape:" << k_cache.sizes()
        << ",k_strides:" << k_cache.strides();
    if (block_table.has_value()) {
        key << ",block_shape:" << block_table->sizes()
            << ",block_strides:" << block_table->strides();
    }
    key << ",max_q:" << max_seqlen_q
        << ",max_k:" << max_seqlen_k
        << ",scale:" << scale;
    return key.str();
}

using RuntimeCache =
    std::map<std::string, std::shared_ptr<mate::MateFmhaRuntime>>;
std::mutex runtime_cache_mutex;
RuntimeCache runtime_cache;
std::mutex direct_lse_mutex;
std::map<std::string, at::Tensor> direct_lse_cache;

void InvokeRuntime(mate::MateFmhaRuntime &runtime,
                   const at::Tensor &out_tensor,
                   const at::Tensor &q_tensor,
                   const at::Tensor &k_cache,
                   const at::Tensor &v_cache,
                   const at::Tensor &cu_seqlens_q,
                   const at::Tensor &cu_seqlens_k,
                   const at::Tensor &block_table,
                   at::Tensor &lse,
                   const at::Tensor &seqused_k,
                   int max_seqlen_q,
                   int max_seqlen_k,
                   float scale,
                   const c10::musa::MUSAStream &stream) {
    mate::detail::DlPackTensor dl_q{q_tensor};
    mate::detail::DlPackTensor dl_k{k_cache};
    mate::detail::DlPackTensor dl_v{v_cache};
    mate::detail::DlPackTensor dl_cu_q{cu_seqlens_q};
    mate::detail::DlPackTensor dl_cu_k{cu_seqlens_k};
    mate::detail::DlPackTensor dl_block_table{block_table};
    mate::detail::DlPackTensor dl_out{out_tensor};
    mate::detail::DlPackTensor dl_lse{lse};
    mate::detail::DlPackTensor dl_seqused_k{seqused_k};

    const mate::detail::TvmStreamGuard tvm_stream_guard{
        dl_q.Get()->device,
        stream.stream()};
    const mate::detail::TvmAllocatorGuard allocator_guard{
        runtime.Allocator()};

    auto result = tvm::ffi::Function::InvokeExternC(
        nullptr,
        runtime.Forward().Entry(),
        tvm::ffi::TensorView(dl_q.Get()),
        tvm::ffi::TensorView(dl_k.Get()),
        tvm::ffi::TensorView(dl_v.Get()),
        OptionalTensorView{},
        OptionalTensorView{},
        OptionalTensorView{},
        tvm::ffi::TensorView(dl_cu_q.Get()),
        OptionalTensorView{},
        OptionalTensorView{},
        OptionalTensorView{},
        tvm::ffi::TensorView(dl_seqused_k.Get()),
        tvm::ffi::Optional<int>{max_seqlen_q},
        tvm::ffi::Optional<int>{max_seqlen_k},
        tvm::ffi::TensorView(dl_block_table.Get()),
        OptionalTensorView{},
        OptionalTensorView{},
        OptionalTensorView{},
        OptionalTensorView{},
        OptionalTensorView{},
        OptionalTensorView{},
        OptionalTensorView{},
        OptionalTensorView{},
        static_cast<float>(scale),
        true,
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
    CallCombine(runtime, dl_out, dl_lse, accumulators, dl_cu_q,
                max_seqlen_q, actual_num_splits);
}

} // namespace

struct PlannedMeta {
    graph::GraphTensor out;
    graph::GraphTensor q;
    graph::GraphTensor k;
    graph::GraphTensor v;
    graph::GraphTensor cum_seqlens_q;
    graph::GraphTensor cum_seqlens_k;
    std::optional<graph::GraphTensor> block_table;
    int max_seqlen_q;
    int max_seqlen_k;
    std::optional<graph::GraphTensor> alibi_slopes;
    float scale;
    std::shared_ptr<mate::MateFmhaRuntime> runtime;
    std::optional<at::Tensor> paged_seqused_k;
    std::optional<at::Tensor> internal_lse;
    std::mutex mutex;
};

void *plan(Tensor out,
           const Tensor &q,
           const Tensor &k,
           const Tensor &v,
           const Tensor &cum_seqlens_q,
           const Tensor &cum_seqlens_k,
           std::optional<Tensor> block_table,
           int max_seqlen_q,
           int max_seqlen_k,
           std::optional<Tensor> alibi_slopes,
           float scale) {
    auto *p = new PlannedMeta{
        graph::GraphTensor(out),
        graph::GraphTensor(q),
        graph::GraphTensor(k),
        graph::GraphTensor(v),
        graph::GraphTensor(cum_seqlens_q),
        graph::GraphTensor(cum_seqlens_k),
        block_table ? std::optional<graph::GraphTensor>(graph::GraphTensor(*block_table)) : std::nullopt,
        max_seqlen_q,
        max_seqlen_k,
        alibi_slopes ? std::optional<graph::GraphTensor>(graph::GraphTensor(*alibi_slopes)) : std::nullopt,
        scale,
        nullptr};

    LocalMUSAStreamGuard guard(infinicore::adaptor::get_musa_stream());

    auto out_tensor = infinicore::adaptor::to_aten_tensor(p->out);
    auto q_tensor = infinicore::adaptor::to_aten_tensor(p->q);
    auto k_cache = infinicore::adaptor::to_aten_tensor(p->k);
    auto v_cache = infinicore::adaptor::to_aten_tensor(p->v);
    auto cu_seqlens_q = infinicore::adaptor::to_aten_tensor(p->cum_seqlens_q);
    auto cu_seqlens_k = infinicore::adaptor::to_aten_tensor(p->cum_seqlens_k);
    auto block_table_tensor = p->block_table
        ? infinicore::adaptor::to_aten_tensor(*p->block_table)
        : at::Tensor{};

    p->paged_seqused_k.emplace(
        (cu_seqlens_k.slice(0, 1) - cu_seqlens_k.slice(0, 0, -1))
            .contiguous());

    p->internal_lse.emplace(
        at::empty({q_tensor.size(1), q_tensor.size(0)},
                  q_tensor.options().dtype(at::kFloat)));

    const bool pack_gqa = q_tensor.size(1) != k_cache.size(2);
    const auto runtime_key = RuntimeCacheKey(
        q_tensor, k_cache,
        p->block_table ? std::optional<at::Tensor>(block_table_tensor)
                       : std::nullopt,
        max_seqlen_q, max_seqlen_k, scale);
    {
        std::lock_guard<std::mutex> lock(runtime_cache_mutex);
        auto cached = runtime_cache.find(runtime_key);
        if (cached != runtime_cache.end()) {
            p->runtime = cached->second;
            return p;
        }
    }

    auto temp_out = at::empty_like(out_tensor);
    auto temp_lse = *p->internal_lse;

    py::gil_scoped_acquire gil;
    try {
        auto runtime = std::make_shared<mate::MateFmhaRuntime>();
        mate::detail::ModuleRecorder recorder;
        recorder.Forward().attr("_fmha_fwd")(
            py::arg("q") = q_tensor,
            py::arg("k") = k_cache,
            py::arg("v") = v_cache,
            py::arg("k_new") = py::none(),
            py::arg("v_new") = py::none(),
            py::arg("q_v") = py::none(),
            py::arg("cu_seqlens_q") = cu_seqlens_q,
            py::arg("cu_seqlens_k") = py::none(),
            py::arg("cu_seqlens_k_new") = py::none(),
            py::arg("seqused_q") = py::none(),
            py::arg("seqused_k") = *p->paged_seqused_k,
            py::arg("max_seqlen_q") = max_seqlen_q,
            py::arg("max_seqlen_k") = max_seqlen_k,
            py::arg("page_table") = block_table_tensor,
            py::arg("kv_batch_idx") = py::none(),
            py::arg("leftpad_k") = py::none(),
            py::arg("rotary_cos") = py::none(),
            py::arg("rotary_sin") = py::none(),
            py::arg("seqlens_rotary") = py::none(),
            py::arg("q_descale") = py::none(),
            py::arg("k_descale") = py::none(),
            py::arg("v_descale") = py::none(),
            py::arg("softmax_scale") = scale,
            py::arg("is_causal") = true,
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
            py::arg("lse") = temp_lse,
            py::arg("out") = temp_out,
            py::arg("cp_world_size") = 1,
            py::arg("cp_rank") = 0,
            py::arg("cp_tot_seqused_k") = py::none(),
            py::arg("only_qv") = false);
        runtime->Load(recorder.ForwardName(), recorder.CombineName());
        {
            std::lock_guard<std::mutex> lock(runtime_cache_mutex);
            auto [inserted, unused] = runtime_cache.emplace(runtime_key, runtime);
            (void)unused;
            p->runtime = inserted->second;
        }
    } catch (const py::error_already_set &error) {
        delete p;
        throw std::runtime_error(
            std::string("[mha_varlen/moore] MATE plan bootstrap failed: ") +
            error.what());
    }

    return p;
}

void run(void *planned_meta) {
    auto *p = reinterpret_cast<PlannedMeta *>(planned_meta);
    if (p->alibi_slopes.has_value()) {
        throw std::runtime_error(
            "[mha_varlen/moore] ALiBi not supported by mate flash_attn_varlen");
    }
    if (!p->block_table.has_value()) {
        throw std::runtime_error(
            "[mha_varlen/moore] dense KV is not supported by mate flash_attn_varlen");
    }

    std::lock_guard<std::mutex> lock(p->mutex);

    LocalMUSAStreamGuard guard(infinicore::adaptor::get_musa_stream());

    auto out_tensor = infinicore::adaptor::to_aten_tensor(p->out);
    auto q_tensor = infinicore::adaptor::to_aten_tensor(p->q);
    auto k_cache = infinicore::adaptor::to_aten_tensor(p->k);
    auto v_cache = infinicore::adaptor::to_aten_tensor(p->v);
    auto cu_seqlens_q = infinicore::adaptor::to_aten_tensor(p->cum_seqlens_q);
    auto cu_seqlens_k = infinicore::adaptor::to_aten_tensor(p->cum_seqlens_k);
    auto block_table = infinicore::adaptor::to_aten_tensor(*p->block_table);

    InvokeRuntime(*p->runtime,
                  out_tensor,
                  q_tensor,
                  k_cache,
                  v_cache,
                  cu_seqlens_q,
                  cu_seqlens_k,
                  block_table,
                  *p->internal_lse,
                  *p->paged_seqused_k,
                  p->max_seqlen_q,
                  p->max_seqlen_k,
                  p->scale,
                  infinicore::adaptor::get_musa_stream());
}

void cleanup(void **planned_meta_ptr);

void execute_direct(Tensor out,
                    const Tensor &q,
                    const Tensor &k,
                    const Tensor &v,
                    const Tensor &cum_seqlens_q,
                    const Tensor &cum_seqlens_k,
                    std::optional<Tensor> block_table,
                    int max_seqlen_q,
                    int max_seqlen_k,
                    std::optional<Tensor> alibi_slopes,
                    float scale) {
    if (alibi_slopes.has_value()) {
        throw std::runtime_error(
            "[mha_varlen/moore] ALiBi not supported by mate flash_attn_varlen");
    }
    if (!block_table.has_value()) {
        throw std::runtime_error(
            "[mha_varlen/moore] dense KV is not supported by mate flash_attn_varlen");
    }

    auto out_tensor = infinicore::adaptor::to_aten_tensor(out);
    auto q_tensor = infinicore::adaptor::to_aten_tensor(q);
    auto k_cache = infinicore::adaptor::to_aten_tensor(k);
    auto v_cache = infinicore::adaptor::to_aten_tensor(v);
    auto cu_seqlens_q = infinicore::adaptor::to_aten_tensor(cum_seqlens_q);
    auto cu_seqlens_k = infinicore::adaptor::to_aten_tensor(cum_seqlens_k);
    auto block_table_tensor = infinicore::adaptor::to_aten_tensor(*block_table);

    auto seqused_k =
        (cu_seqlens_k.slice(0, 1) - cu_seqlens_k.slice(0, 0, -1))
            .contiguous();

    const auto runtime_key = RuntimeCacheKey(
        q_tensor,
        k_cache,
        block_table_tensor,
        max_seqlen_q,
        max_seqlen_k,
        scale);
    std::shared_ptr<mate::MateFmhaRuntime> runtime;
    {
        std::lock_guard<std::mutex> lock(runtime_cache_mutex);
        auto cached = runtime_cache.find(runtime_key);
        if (cached != runtime_cache.end()) runtime = cached->second;
    }

    at::Tensor lse;
    {
        std::lock_guard<std::mutex> lock(direct_lse_mutex);
        const auto lse_key = runtime_key + ":"
            + std::to_string(reinterpret_cast<uint64_t>(out_tensor.data_ptr()));
        auto &cached_lse = direct_lse_cache[lse_key];
        if (!cached_lse.defined()) {
            cached_lse = at::empty({q_tensor.size(1), q_tensor.size(0)},
                                   q_tensor.options().dtype(at::kFloat));
        }
        lse = cached_lse;
    }

    if (runtime == nullptr) {
        auto temp_out = at::empty_like(out_tensor);
        const bool pack_gqa = q_tensor.size(1) != k_cache.size(2);

        py::gil_scoped_acquire gil;
        try {
            auto new_runtime = std::make_shared<mate::MateFmhaRuntime>();
            mate::detail::ModuleRecorder recorder;
            recorder.Forward().attr("_fmha_fwd")(
                py::arg("q") = q_tensor,
                py::arg("k") = k_cache,
                py::arg("v") = v_cache,
                py::arg("k_new") = py::none(),
                py::arg("v_new") = py::none(),
                py::arg("q_v") = py::none(),
                py::arg("cu_seqlens_q") = cu_seqlens_q,
                py::arg("cu_seqlens_k") = py::none(),
                py::arg("cu_seqlens_k_new") = py::none(),
                py::arg("seqused_q") = py::none(),
                py::arg("seqused_k") = seqused_k,
                py::arg("max_seqlen_q") = max_seqlen_q,
                py::arg("max_seqlen_k") = max_seqlen_k,
                py::arg("page_table") = block_table_tensor,
                py::arg("kv_batch_idx") = py::none(),
                py::arg("leftpad_k") = py::none(),
                py::arg("rotary_cos") = py::none(),
                py::arg("rotary_sin") = py::none(),
                py::arg("seqlens_rotary") = py::none(),
                py::arg("q_descale") = py::none(),
                py::arg("k_descale") = py::none(),
                py::arg("v_descale") = py::none(),
                py::arg("softmax_scale") = scale,
                py::arg("is_causal") = true,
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
            new_runtime->Load(recorder.ForwardName(),
                              recorder.CombineName());
            {
                std::lock_guard<std::mutex> lock(runtime_cache_mutex);
                auto [inserted, unused] =
                    runtime_cache.emplace(runtime_key, new_runtime);
                (void)unused;
                runtime = inserted->second;
            }
        } catch (const py::error_already_set &error) {
            throw std::runtime_error(
                std::string("[mha_varlen/moore] direct bootstrap failed: ") +
                error.what());
        }
    }

    InvokeRuntime(*runtime,
                  out_tensor,
                  q_tensor,
                  k_cache,
                  v_cache,
                  cu_seqlens_q,
                  cu_seqlens_k,
                  block_table_tensor,
                  lse,
                  seqused_k,
                  max_seqlen_q,
                  max_seqlen_k,
                  scale,
                  c10::musa::getCurrentMUSAStream(q_tensor.device().index()));
}

void cleanup(void **planned_meta_ptr) {
    delete *reinterpret_cast<PlannedMeta **>(planned_meta_ptr);
    *planned_meta_ptr = nullptr;
}

static bool registered = []() {
    MultiheadAttentionVarlen::plan_dispatcher().registerDevice(Device::Type::MOORE, &plan);
    MultiheadAttentionVarlen::run_dispatcher().registerDevice(Device::Type::MOORE, &run);
    MultiheadAttentionVarlen::cleanup_dispatcher().registerDevice(Device::Type::MOORE, &cleanup);
    return true;
}();

} // namespace infinicore::op::mha_varlen_impl::flashattn_moore

#endif // ENABLE_MOORE_MATE_FLASH_ATTN
