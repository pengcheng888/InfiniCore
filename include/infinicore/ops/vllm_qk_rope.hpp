#pragma once

#include "../tensor.hpp"

namespace infinicore::op {

// Opt in with an absolute INFINICORE_MOORE_QK_ROPE_SO path before model creation.
bool vllm_qk_rope_available();

// Replace the two views with fresh normalized, rotated outputs only on success.
// BF16 NeoX, full rotation, Qwen3-8B TP1. The caller owns KV cache updates.
bool try_vllm_qk_rope(Tensor &q, Tensor &k, const Tensor &qw, const Tensor &kw,
                      const Tensor &positions, const Tensor &cos_sin, double eps);

// Opt in before model creation with INFINICORE_MOORE_QK_ROPE_CACHE=1.
bool vllm_qk_rope_cache_available();

// Write both flat [num_slots, 8 * 128] BF16 caches and return Q/K for attention.
// Supply valid, distinct physical slots or negative padding in an INT64 vector.
// A false return leaves Q, K and the caches untouched.
bool try_vllm_qk_rope_cache(Tensor &q, Tensor &k, const Tensor &v, const Tensor &qw, const Tensor &kw,
                            const Tensor &positions, const Tensor &cos_sin, const Tensor &k_cache,
                            const Tensor &v_cache, const Tensor &slot_mapping, double eps);

} // namespace infinicore::op
