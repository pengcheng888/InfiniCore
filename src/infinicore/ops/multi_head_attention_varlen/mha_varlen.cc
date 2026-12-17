#include <algorithm>
#include <stdexcept>
#include "infinicore/graph/graph.hpp"
#include "infinicore/ops/mha_varlen.hpp"
#include "infinicore/context/context.hpp"
#include "../../utils.hpp"

#if defined(ENABLE_MOORE_MATE_FLASH_ATTN)
namespace infinicore::op::mha_varlen_impl::flashattn_moore {
void execute_direct(Tensor out,
                    const Tensor &q,
                    const Tensor &k,
                    const Tensor &v,
                    const Tensor &cum_seqlens_q,
                    const Tensor &cum_seqlens_kv,
                    std::optional<Tensor> block_table,
                    int max_seqlen_q,
                    int max_seqlen_k,
                    std::optional<Tensor> alibi_slopes,
                    float scale);
void execute_mubin(Tensor out,
                   const Tensor &q,
                   const Tensor &k,
                   const Tensor &v,
                   const Tensor &cum_seqlens_q,
                   const Tensor &cum_seqlens_k,
                   int max_seqlen_q,
                   int max_seqlen_k,
                   float scale);
}
#endif

namespace infinicore::op {

// MubinGraphOperator: custom GraphOperator wrapping execute_mubin.
// Records MUBIN attention into InfiniCore graphs for prefill graph replay.
class MubinGraphOperator : public infinicore::graph::GraphOperator {
public:
    MubinGraphOperator(Tensor out, Tensor q, Tensor k, Tensor v,
                       Tensor cu_q, Tensor cu_k,
                       int max_q, int max_k, float scale)
        : out_(std::move(out)), q_(std::move(q)), k_(std::move(k)),
          v_(std::move(v)), cu_q_(std::move(cu_q)), cu_k_(std::move(cu_k)),
          max_q_(max_q), max_k_(max_k), scale_(scale) {}

    bool is_device_graph_capture_safe() const override { return false; }
    void run() const override {
#if defined(ENABLE_MOORE_MATE_FLASH_ATTN)
        // The no-prefix self-attention path shares Q/K offsets. Bound CPU
        // metadata lets MATE launch with the actual batch and maximum length.
        const auto *offsets = graph::lookup_bound_host_int_array(cu_q_);
        if (offsets && cu_q_->data() == cu_k_->data() && offsets->size() > 1
            && offsets->size() <= cu_q_->numel() && offsets->front() == 0
            && offsets->back() > 0 && size_t(offsets->back()) <= q_->size(0)) {
            int64_t longest = 0;
            for (size_t i = 1; i < offsets->size(); ++i) {
                auto length = (*offsets)[i] - (*offsets)[i - 1];
                if (length < 0) {
                    throw std::invalid_argument("Non-monotonic MUBIN offsets");
                }
                longest = std::max(longest, length);
            }
            const auto cu = cu_q_->narrow({{0, 0, offsets->size()}});
            mha_varlen_impl::flashattn_moore::execute_mubin(
                out_, q_, k_, v_, cu, cu, longest, longest, scale_);
            return;
        }
        infinicore::op::mha_varlen_impl::flashattn_moore::execute_mubin(
            out_, q_, k_, v_, cu_q_, cu_k_, max_q_, max_k_, scale_);
#endif
    }

private:
    Tensor out_, q_, k_, v_, cu_q_, cu_k_;
    int max_q_, max_k_;
    float scale_;
};


INFINICORE_GRAPH_OP_DISPATCHERS_IMPL(MultiheadAttentionVarlen);

MultiheadAttentionVarlen::MultiheadAttentionVarlen(Tensor out,
                                                   const Tensor &q,
                                                   const Tensor &k,
                                                   const Tensor &v,
                                                   const Tensor &cum_seqlens_q,
                                                   const Tensor &cum_seqlens_kv,
                                                   std::optional<Tensor> block_table,
                                                   int max_seqlen_q,
                                                   int max_seqlen_k,
                                                   std::optional<Tensor> alibi_slopes,
                                                   float scale) {
    INFINICORE_ASSERT_TENSORS_SAME_DEVICE(out, q, k, v, cum_seqlens_q, cum_seqlens_kv);
    if (block_table.has_value()) {
        INFINICORE_ASSERT_TENSORS_SAME_DEVICE(out, block_table.value());
    }
    INFINICORE_GRAPH_OP_DISPATCH(out->device().getType(),
                                 out, q, k, v, cum_seqlens_q, cum_seqlens_kv, block_table, max_seqlen_q, max_seqlen_k, alibi_slopes, scale);
}

void MultiheadAttentionVarlen::execute(Tensor out,
                                       const Tensor &q,
                                       const Tensor &k,
                                       const Tensor &v,
                                       const Tensor &cum_seqlens_q,
                                       const Tensor &cum_seqlens_kv,
                                       std::optional<Tensor> block_table,
                                       int max_seqlen_q,
                                       int max_seqlen_k,
                                       std::optional<Tensor> alibi_slopes,
                                       float scale) {
#if defined(ENABLE_MOORE_MATE_FLASH_ATTN)
    if (!context::isGraphRecording()
        && out->device().getType() == Device::Type::MOORE) {
        mha_varlen_impl::flashattn_moore::execute_direct(out,
                                        q,
                                        k,
                                        v,
                                        cum_seqlens_q,
                                        cum_seqlens_kv,
                                        block_table,
                                        max_seqlen_q,
                                        max_seqlen_k,
                                        alibi_slopes,
                                        scale);
        return;
    }
#endif
    INFINICORE_GRAPH_OP_RECORD_OR_RUN(
        MultiheadAttentionVarlen,
        out, q, k, v, cum_seqlens_q, cum_seqlens_kv, block_table, max_seqlen_q, max_seqlen_k, alibi_slopes, scale);
}

Tensor mha_varlen(
    const Tensor &q,
    const Tensor &k,
    const Tensor &v,
    const Tensor &cum_seqlens_q,
    const Tensor &cum_seqlens_kv,
    std::optional<Tensor> block_table,
    int max_seqlen_q,
    int max_seqlen_k,
    std::optional<Tensor> alibi_slopes,
    float scale) {
    auto out_shape = q->shape();
    out_shape.back() = v->shape().back();
    auto out = Tensor::empty(out_shape, q->dtype(), q->device());
    mha_varlen_(out, q, k, v, cum_seqlens_q, cum_seqlens_kv, block_table, max_seqlen_q, max_seqlen_k, alibi_slopes, scale);
    return out;
}

void mha_varlen_(Tensor out,
                 const Tensor &q,
                 const Tensor &k,
                 const Tensor &v,
                 const Tensor &cum_seqlens_q,
                 const Tensor &cum_seqlens_kv,
                 std::optional<Tensor> block_table,
                 int max_seqlen_q,
                 int max_seqlen_k,
                 std::optional<Tensor> alibi_slopes,
                 float scale) {
    MultiheadAttentionVarlen::execute(out, q, k, v, cum_seqlens_q, cum_seqlens_kv, block_table, max_seqlen_q, max_seqlen_k, alibi_slopes, scale);
}

Tensor mha_varlen_mubin(const Tensor &q,
                        const Tensor &k,
                        const Tensor &v,
                        const Tensor &cum_seqlens_q,
                        const Tensor &cum_seqlens_k,
                        int max_seqlen_q,
                        int max_seqlen_k,
                        float scale) {
    auto out_shape = q->shape();
    out_shape.back() = v->shape().back();
    auto out = Tensor::empty(out_shape, q->dtype(), q->device());
    mha_varlen_mubin_(out, q, k, v, cum_seqlens_q, cum_seqlens_k,
                      max_seqlen_q, max_seqlen_k, scale);
    return out;
}

void mha_varlen_mubin_(Tensor out,
                       const Tensor &q,
                       const Tensor &k,
                       const Tensor &v,
                       const Tensor &cum_seqlens_q,
                       const Tensor &cum_seqlens_k,
                       int max_seqlen_q,
                       int max_seqlen_k,
                       float scale) {
#if defined(ENABLE_MOORE_MATE_FLASH_ATTN)
    if (out->device().getType() == Device::Type::MOORE) {
        if (!context::isGraphRecording()) {
            mha_varlen_impl::flashattn_moore::execute_mubin(
                out, q, k, v, cum_seqlens_q, cum_seqlens_k,
                max_seqlen_q, max_seqlen_k, scale);
            return;
        }
        auto mubin_op = std::make_shared<MubinGraphOperator>(
            out, q, k, v, cum_seqlens_q, cum_seqlens_k,
            max_seqlen_q, max_seqlen_k, scale);
        context::addGraphOperator(mubin_op);
        return;
    }
#endif
    throw std::runtime_error(
        "mha_varlen_mubin is only implemented for Moore FlashAttention");
}

} // namespace infinicore::op
