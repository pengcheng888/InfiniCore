#pragma once

#include "../tensor.hpp"

namespace infinicore::op {

// Opt in with an absolute INFINICORE_MOORE_QK_ROPE_SO path before model creation.
bool vllm_qk_rope_available();

// Replace the two views with fresh normalized, rotated outputs only on success.
// BF16 NeoX, full rotation, Qwen3-8B TP1. The caller owns KV cache updates.
bool try_vllm_qk_rope(Tensor &q, Tensor &k, const Tensor &qw, const Tensor &kw,
                      const Tensor &positions, const Tensor &cos_sin, double eps);

} // namespace infinicore::op
