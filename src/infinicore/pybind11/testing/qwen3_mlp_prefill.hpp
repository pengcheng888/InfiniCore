#pragma once

#include <pybind11/pybind11.h>

#include "infinicore/ops/linear.hpp"
#include "infinicore/ops/swiglu.hpp"

#include <optional>
#include <stdexcept>

namespace py = pybind11;

namespace infinicore::testing {

inline void qwen3_8b_mlp_prefill_(
    Tensor output,
    Tensor hidden_states,
    Tensor gate_up_weight,
    Tensor down_weight,
    Tensor gate_up_workspace,
    Tensor intermediate_workspace) {
    constexpr size_t kHiddenSize = 4096;
    constexpr size_t kIntermediateSize = 12288;
    constexpr size_t kFusedIntermediateSize = 2 * kIntermediateSize;
    constexpr size_t kNumHiddenLayers = 36;

    if (hidden_states.empty() || output.empty() || gate_up_weight.empty() ||
        down_weight.empty() || gate_up_workspace.empty() ||
        intermediate_workspace.empty()) {
        throw std::invalid_argument("qwen3_8b_mlp_prefill_: tensors must not be empty");
    }

    const auto &hidden_shape = hidden_states->shape();
    const auto &output_shape = output->shape();
    const auto &gate_up_shape = gate_up_workspace->shape();
    const auto &intermediate_shape = intermediate_workspace->shape();

    if (hidden_states->ndim() != 3 || hidden_shape[0] != 1 ||
        hidden_shape[2] != kHiddenSize || hidden_shape[1] == 0) {
        throw std::invalid_argument(
            "qwen3_8b_mlp_prefill_: hidden_states must have shape [1, num_tokens, 4096]");
    }
    if (output_shape != hidden_shape) {
        throw std::invalid_argument(
            "qwen3_8b_mlp_prefill_: output must have the same shape as hidden_states");
    }
    if (gate_up_weight->ndim() != 2 ||
        gate_up_weight->shape()[0] != kFusedIntermediateSize ||
        gate_up_weight->shape()[1] != kHiddenSize) {
        throw std::invalid_argument(
            "qwen3_8b_mlp_prefill_: gate_up_weight must have shape [24576, 4096]");
    }
    if (down_weight->ndim() != 2 || down_weight->shape()[0] != kHiddenSize ||
        down_weight->shape()[1] != kIntermediateSize) {
        throw std::invalid_argument(
            "qwen3_8b_mlp_prefill_: down_weight must have shape [4096, 12288]");
    }
    if (gate_up_shape != Shape{hidden_shape[0], hidden_shape[1], kFusedIntermediateSize}) {
        throw std::invalid_argument(
            "qwen3_8b_mlp_prefill_: gate_up_workspace must have shape [1, num_tokens, 24576]");
    }
    if (intermediate_shape != Shape{hidden_shape[0], hidden_shape[1], kIntermediateSize}) {
        throw std::invalid_argument(
            "qwen3_8b_mlp_prefill_: intermediate_workspace must have shape [1, num_tokens, 12288]");
    }

    const auto dtype = hidden_states->dtype();
    const auto device = hidden_states->device();
    if (output->dtype() != dtype || gate_up_weight->dtype() != dtype ||
        down_weight->dtype() != dtype || gate_up_workspace->dtype() != dtype ||
        intermediate_workspace->dtype() != dtype) {
        throw std::invalid_argument(
            "qwen3_8b_mlp_prefill_: all tensors must have the same dtype");
    }
    if (output->device() != device || gate_up_weight->device() != device ||
        down_weight->device() != device || gate_up_workspace->device() != device ||
        intermediate_workspace->device() != device) {
        throw std::invalid_argument(
            "qwen3_8b_mlp_prefill_: all tensors must be on the same device");
    }
    if (!output->is_contiguous() || !hidden_states->is_contiguous() ||
        !gate_up_weight->is_contiguous() || !down_weight->is_contiguous() ||
        !gate_up_workspace->is_contiguous() || !intermediate_workspace->is_contiguous()) {
        throw std::invalid_argument(
            "qwen3_8b_mlp_prefill_: all tensors must be contiguous");
    }

    for (size_t layer = 0; layer < kNumHiddenLayers; ++layer) {
        op::linear_(
            gate_up_workspace,
            hidden_states,
            gate_up_weight,
            std::nullopt);

        auto gate = gate_up_workspace->narrow({{2, 0, kIntermediateSize}});
        auto up = gate_up_workspace->narrow(
            {{2, kIntermediateSize, kIntermediateSize}});

        op::swiglu_(
            intermediate_workspace,
            up,
            gate);

        op::linear_(
            output,
            intermediate_workspace,
            down_weight,
            std::nullopt);
    }
}

inline void bind_qwen3_8b_mlp_prefill(py::module &m) {
    m.def(
        "qwen3_8b_mlp_prefill_",
        &qwen3_8b_mlp_prefill_,
        py::arg("output"),
        py::arg("hidden_states"),
        py::arg("gate_up_weight"),
        py::arg("down_weight"),
        py::arg("gate_up_workspace"),
        py::arg("intermediate_workspace"),
        R"doc(Runs 36 Qwen3-8B prefill MLP forwards in C++.)doc");
}

} // namespace infinicore::testing
