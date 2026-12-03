#pragma once

#include <pybind11/pybind11.h>

#include "testing/qwen3_mlp_prefill.hpp"

namespace py = pybind11;

namespace infinicore::testing {

inline void bind(py::module &m) {
    bind_qwen3_8b_mlp_prefill(m);
}

} // namespace infinicore::testing
