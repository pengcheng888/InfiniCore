# Moore S5000 平台改动原因说明

日期：2026-12-04

## 1. 范围和当前状态

本文梳理 `/workspace/InfiniCore` 当前 Moore S5000 相关改动、修改原因、验证结果和边界条件。

| 项目 | 状态 |
|---|---|
| 分支 | `pd-v0.2.9` |
| HEAD | `43b9051 moore rmsnorm fast path kernel if dim is 128` |
| 当前 mate 版本 | `0.2.8.post2` |
| staged 改动 | 8 个文件，`1241 insertions / 84 deletions` |
| staged 主题 | Moore FlashAttention 的 mate 0.2.8.post2 AOT/TVM-FFI 直连 |
| 已提交 Moore 修复 | RMSNorm 动态 block size 和 `dim <= 128` warp fast path |

RMSNorm 修复已在 `201a62f` 和 `43b9051` 提交；FlashAttention/mate 适配仍在 staged 区，尚未提交。本文将两者分开说明。

## 2. 修改背景

### 2.1 Python bridge 开销

原 Moore `mha_varlen` 和 `mha_kvcache` 路径为：

```text
InfiniCore C++
  -> Python wrapper infinicore.ops.moore_mate_flash_attn
  -> mate Python API
  -> FMHA kernel
```

该路径的问题：

1. steady-state 每次调用都经过 Python、pybind 参数转换和 Python object 生命周期管理。
2. 短序列 prefill 的 kernel 时间较小，host 开销占比高。
3. Python wrapper 不利于 graph capture 和生产部署。
4. 旧 `mha_kvcache` 会把 Python 返回结果保存在 `mate_state`，延长输出和中间 tensor 生命周期。

实测中，`mate 0.2.8.post2 AOT + pure TVM-FFI` 相比 Python wrapper 的 31 case 几何平均延迟为 `0.898x`，整体降低约 `10.2%`，短序列收益更明显。

### 2.2 mate ABI 和 AOT

不同 mate 版本的 FMHA TVM-FFI ABI 不兼容：

| mate 版本 | `fmha_fwd` 参数数量 | AOT 状态 |
|---|---:|---|
| `0.2.5` | 37 | 发布 wheel JIT-only |
| `0.2.8.post2` | 39 | 发布 wheel JIT-only；源码 AOT exact 可用 |

C++ 直连必须锁定 `0.2.8.post2`。混用 `0.2.5` 或 `0.1.3` 会造成参数错位、崩溃或错误结果。

选择源码构建的 `0.2.8.post2 AOT exact` 是为了避免 JIT 新 shape 首次编译和不可控冷启动。当前环境有 `7047` 个 AOT module、`0` 个 JIT compiled module。

### 2.3 InfiniCore paged varlen 集成开销

即使已有 runtime cache，原非 graph 调用仍每次执行：

```text
MultiheadAttentionVarlen::execute
  -> INFINICORE_GRAPH_OP_RECORD_OR_RUN
  -> new GraphOperator
  -> plan()
  -> new PlannedMeta
  -> GraphTensor / ATen / DLPack 转换
  -> run()
  -> cleanup()
```

这会重复执行 graph/plan/cleanup 生命周期，并重建内部 LSE 和 `seqused_k` 等中间 tensor。

### 2.4 RMSNorm launch 问题

Qwen3 的 `q_norm`/`k_norm` 使用 `head_dim=128`，原 Moore kernel 每行固定使用 1024 threads：

```text
1024 threads / 128 elements = 8x 线程浪费
```

`q_norm` shape 为 `(4096, 32, 128)`，会启动大量 block。禁用 `q_norm`/`k_norm` 后 prefill 提升约 `2.21x`，说明 RMSNorm kernel 是重要瓶颈。

## 3. staged 改动

### 3.1 构建和运行环境

修改文件：

```text
python/infinicore/ops/moore_mate_flash_attn.py
scripts/set_env_linux.sh
xmake.lua
```

主要变化：

1. Python wrapper 必需 mate 版本从 `0.1.3` 改为 `0.2.8.post2`。
2. 增加 `TVM_FFI_ROOT`，并把 TVM-FFI lib 加入 `LD_LIBRARY_PATH`。
3. `infinicore_cpp_api` 增加 TVM-FFI include/link/rpath，并链接 `dl`。

原因：C++ 侧使用 `tvm::ffi::Function::InvokeExternC`、`dlopen` 和 `dlsym`，必须保证编译、运行时库和 ABI 版本一致。

### 3.2 mate/TVM-FFI 辅助层

新增：

```text
include/infinicore/ops/moore/mate.h
src/infinicore/ops/moore/mate.h
```

两个文件当前完全相同。一个用于安装后的 public include，一个用于源码树 include 解析；后续建议收敛为一份，避免双拷贝漂移。

核心组件：

| 组件 | 作用 | 原因 |
|---|---|---|
| `DlSymbol` | 通过 `/proc/self/maps` 找已加载 module，再 `dlopen`/`dlsym` 得到 `__tvm_ffi_*` | 使用 MATE 实际选中的 AOT module，避免猜测库路径 |
| `DlPackTensor` | `at::Tensor` 到 DLPack 的 RAII 封装 | TVM-FFI 需要 DLPack，并避免泄漏 |
| `TvmStreamGuard` | 设置并恢复 TVM-FFI MUSA stream | 保证 kernel 在调用方 stream 上执行 |
| `TvmAllocatorGuard` | 设置并恢复 PyTorch DLPack allocator | MATE 内部 tensor 与 PyTorch 内存管理一致 |
| `ModuleRecorder` | 首次 Python bootstrap 并记录 forward/combine module 名 | 只用 Python 选择 module，steady-state 不进 Python |
| `MateFmhaRuntime` | 保存 forward/combine entry 和 allocator | 后续直接复用 C++ entry |

目标执行模式：

```text
首次调用：Python 选择 AOT module
后续调用：C++ TVM-FFI direct call
```

### 3.3 `mha_varlen` 非 graph direct 路径

修改文件：

```text
src/infinicore/ops/multi_head_attention_varlen/mha_varlen.cc
src/infinicore/ops/multi_head_attention_varlen/moore/mha_varlen_flashattn_moore.cc
```

主要变化：

1. `MultiheadAttentionVarlen::execute()` 增加 Moore 非 graph recording 分支。
2. 非 graph 时调用 `execute_direct()`。
3. graph recording 时仍走原 `INFINICORE_GRAPH_OP_RECORD_OR_RUN`。
4. direct path 不构造 `GraphOperator` 和 `PlannedMeta`。
5. 增加 shape/config 级 `MateFmhaRuntime` cache。
6. 增加 output 指针参与的内部 LSE cache。
7. 每次动态计算 `seqused_k`，避免内容过期。
8. split-KV 时直接调用 combine kernel。
9. 使用 PyTorch 当前 MUSA stream。

原因：消除非 graph 调用的 graph/plan/cleanup 和中间 tensor 重建开销，同时保留 graph capture 语义。

新路径为：

```text
MultiheadAttentionVarlen::execute
  -> Moore execute_direct
  -> TVM-FFI forward
  -> optional TVM-FFI combine
```

### 3.4 `mha_kvcache` decode/graph 路径

修改文件：

```text
src/infinicore/ops/mha_kvcache/moore/mha_kvcache_flashattn_moore.cc
```

主要变化：

1. `PlannedMeta` 中的 `py::object mate_state` 改为 `shared_ptr<MateFmhaRuntime>`。
2. `plan()` bootstrap 并加载 forward/combine entry。
3. `run()` 直接调用 TVM-FFI forward/combine。
4. 内部 LSE 存在 `PlannedMeta` 中并复用。
5. 增加 mutex 保护同一个 planned meta。
6. 输出 tensor 直接传给 TVM-FFI，不再 Python 返回后 `copy_`。

原因：graph 路径保留 plan/run 结构，但 run 内部去掉 Python wrapper、额外 Python result 生命周期和输出 copy。

## 4. 已提交 RMSNorm 修复

相关提交：

```text
201a62f fix moore s5000 rmsnorm
43b9051 moore rmsnorm fast path kernel if dim is 128
```

相关文件：

```text
src/infiniop/ops/rms_norm/moore/rms_norm_moore.mu
src/infiniop/ops/rms_norm/cuda/kernel.cuh
```

### 4.1 动态 block size

`201a62f` 将固定 block size 改为按 `dim` 选择最小覆盖行的 power-of-two block：

```text
block_size = min(maxThreadsPerBlock, next_pow2(dim))
```

可选 `64/128/256/512/1024/2048/4096`。该修改只改变 launch 配置，不改变数值逻辑。

### 4.2 `dim <= 128` warp fast path

`43b9051` 新增 warp-level fast path：

1. 一个 warp 处理一行。
2. 一个 block 包含 32 个 warp。
3. 使用 `__shfl_xor_sync` 做 warp reduce。
4. 不使用 `cub::BlockReduce` 和 shared memory。

对 `dim=128`，每 thread 处理 4 个元素，进一步降低 block 数量和调度开销。

## 5. 验证结果

### 5.1 paged varlen

31 case 几何平均：

| Mode | 修改后 / 修改前 |
|---|---:|
| dense | `1.001287x` |
| varlen | `1.002263x` |
| paged varlen | `0.405121x` |
| direct paged mate | `1.008062x` |

`paged_varlen` 平均延迟降低约 `59.5%`，其他三种模式变化约 1%，属于波动。

batch=1 前后对比：

| Input | 修改前 InfiniCore | 修改后 InfiniCore | direct paged |
|---:|---:|---:|---:|
| 512 | 0.412 ms | 0.113 ms | 0.162 ms |
| 1024 | 0.517 ms | 0.120 ms | 0.159 ms |
| 2048 | 0.560 ms | 0.273 ms | 0.271 ms |
| 4096 | 1.679 ms | 0.842 ms | 0.826 ms |
| 8192 | 5.946 ms | 2.963 ms | 2.929 ms |
| 16384 | 22.246 ms | 11.068 ms | 11.052 ms |

按根目录 peak 口径，direct paged / InfiniCore paged 为 `0.993x ~ 1.024x`，基本持平。batch=1 短序列中 InfiniCore C++ direct 快于 Python direct API，主要来自 Python wrapper host 开销差异。

数值验证：

```text
max_abs = 0.0
finite  = true
```

测试前后 GPU 0 空闲；测试中非零利用率来自 benchmark 自身，数据有效。

### 5.2 RMSNorm

Qwen3 `q_norm`，shape `(4096, 32, 128)`，BF16：

| 版本 | 耗时 | 相对 PyTorch |
|---|---:|---:|
| 修复前 | 7.980 ms | 182.68x |
| 动态 block | 1.108 ms | 25.31x |
| warp fast path | 0.310 ms | 7.11x |

Qwen3 `k_norm`，shape `(4096, 8, 128)`，BF16：

| 版本 | 耗时 | 相对 PyTorch |
|---|---:|---:|
| 修复前 | 2.0006 ms | 约 83x |
| 动态 block | 0.2802 ms | 15.31x |
| warp fast path | 0.0833 ms | 4.30x |

RMSNorm kernel 提升约一个数量级，但仍慢于 PyTorch，后续仍有优化空间。

## 6. 边界和维护风险

1. 首次调用仍需 Python bootstrap，目标是消除 steady-state Python 开销。
2. `mha_varlen` direct path 只在非 graph recording 时启用；graph recording 仍走原 GraphOperator 路径。
3. mate 版本强绑定 `0.2.8.post2`，不能混用其他 ABI。
4. AOT exact 需要源码构建产物，发布 wheel 本身是 JIT-only。
5. Moore `mha_varlen` 当前要求 `block_table`，dense KV 和 ALiBi 不支持。
6. runtime cache 和 LSE cache 会随 shape/config 增加占用显存，长生命周期服务需要关注规模。
7. `mate.h` 双拷贝内容一致，长期有漂移风险，建议收敛。
8. `mha_kvcache` decode 性能未包含在本次 prefill 汇总中，不能直接外推。

## 7. 编译安装

```bash
cd /workspace/InfiniCore
source scripts/set_env_linux.sh
xmake build _infinicore
xmake install
xmake install _infinicore
python -m pip install -e . --no-deps
```

只执行 `xmake install _infinicore` 可能不会更新 `/root/.infini/lib/libinfinicore_cpp_api.so`，导致运行时加载旧库。

## 8. 参考

```text
/workspace/InfiniLM/flash-attn-3case-2026.12.02.2105/mate-version-integration-comparison-20261203.md
/workspace/InfiniLM/flash-attn-3case-2026.12.02.2105/flash-attn-v2.8.3-moore-s5000-prefill-4case-mate-v0.2.8.post2-aot-exact-infinicore-non-graph-direct-20261203/README.md
/workspace/InfiniCore/fix-rmsnorm/2026-11-26-moore-s5000-rmsnorm-summary.md
```

本文整理时未重新运行 benchmark，性能数据引用 2026-12-03 已完成并经过 GPU 占用监控的测试结果。
