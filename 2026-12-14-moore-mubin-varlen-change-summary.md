# Moore MUBIN varlen FlashAttention 改动总结

日期：2026-12-14

## 1. 当前改动范围

本文记录 `/workspace/InfiniCore` 当前 staged changes 的修改原因、实现内容和验证结果。

当前仓库状态：

| 项目 | 值 |
|---|---|
| HEAD | `e6687bf` (`approve moore rope by warp`) |
| 分支状态 | detached HEAD |
| staged 文件数 | 9 |
| staged 变化 | `761 insertions / 0 deletions` |
| 当前改动主题 | 新增 Moore `mha_varlen_mubin_` 连续 K/V + MATE MUBIN varlen causal 路径 |

当前 staged 改动只包含 MUBIN varlen 路径和 vLLM 调用链分析文档。RoPE warp-per-row 优化已经在 HEAD `e6687bf` 中提交，不属于当前 staged diff。

## 2. 修改原因

### 2.1 对齐 vLLM 的 Moore prefill 快路径

根据 [qwen3_8b_prefill_flash_attn_mate_call_chain-20261211.md](qwen3_8b_prefill_flash_attn_mate_call_chain-20261211.md) 的分析，vLLM Moore 平台在纯 prefill 无前缀时走 branch 2/4：

```text
num_decodes == 0
num_prefills > 0
prefill_no_prefix
causal
not use_cascade
mubin prefill available
```

该分支的特点是：

1. 使用连续的新 Q/K/V。
2. 不传 `page_table` / `block_table`。
3. 不传 `seqused_k`。
4. MATE 自动选择 mubin 预编译 TCE kernel。

典型 kernel：

```text
bf16tce_flash_atten_512_256x128x128_varlen_causal.o
```

而 InfiniCore 原有 Moore `mha_varlen` 路径是 paged FmhaFwd：

```text
q / k / v
  -> paged KV cache
  -> block_table
  -> seqused_k
  -> MATE FmhaFwd
```

这条路径通用性强，但在纯 prefill 无前缀场景下会比 vLLM 的 mubin 路径慢。

### 2.2 保留原路径，新增显式快路径

本次修改没有替换原有 `mha_varlen_`。原因是：

1. 原路径仍需服务带前缀 prefill、chunked prefill、graph capture 和 fallback。
2. decode 走 `mha_kvcache_`，历史 KV 必须从 paged cache 读取。
3. MUBIN 只适合纯 prefill 无前缀的连续 K/V 输入。
4. 显式 API 可以让 InfiniLM 在调度层决定何时使用快路径，避免误用。

因此本次新增的是：

```text
mha_varlen_mubin_：纯 prefill 无前缀专用快路径
mha_varlen_：保留原 paged FmhaFwd 路径
```

## 3. 新增 API

### 3.1 C++ API

新增声明在 [include/infinicore/ops/mha_varlen.hpp](include/infinicore/ops/mha_varlen.hpp:46)：

```cpp
Tensor mha_varlen_mubin(const Tensor &q,
                        const Tensor &k,
                        const Tensor &v,
                        const Tensor &cum_seqlens_q,
                        const Tensor &cum_seqlens_k,
                        int max_seqlen_q,
                        int max_seqlen_k,
                        float scale);

void mha_varlen_mubin_(Tensor out,
                       const Tensor &q,
                       const Tensor &k,
                       const Tensor &v,
                       const Tensor &cum_seqlens_q,
                       const Tensor &cum_seqlens_k,
                       int max_seqlen_q,
                       int max_seqlen_k,
                       float scale);
```

两者区别：

1. `mha_varlen_mubin` 自动分配输出。
2. `mha_varlen_mubin_` 使用调用者提供的输出 tensor。

实现位于 [src/infinicore/ops/multi_head_attention_varlen/mha_varlen.cc](src/infinicore/ops/multi_head_attention_varlen/mha_varlen.cc:118)。

### 3.2 Python API

新增 Python wrapper：

```python
infinicore.mha_varlen_mubin(...)
infinicore.mha_varlen_mubin_(..., out=out)
```

相关文件：

```text
python/infinicore/ops/mha_varlen.py
python/infinicore/__init__.py
```

Python 层只做参数透传和输出管理，不承担 kernel 选择逻辑。

### 3.3 pybind11 绑定

新增绑定文件：

```text
src/infinicore/pybind11/ops/mha_varlen.hpp
```

绑定内容：

1. `mha_varlen_mubin`
2. `mha_varlen_mubin_`

这使得 C++ 新算子可以直接暴露给 Python benchmark 和后续上层集成。

## 4. MUBIN runtime

### 4.1 `MateMubinRuntime`

新增类位于 [include/infinicore/ops/moore/mate.h](include/infinicore/ops/moore/mate.h:272) 和 [src/infinicore/ops/moore/mate.h](src/infinicore/ops/moore/mate.h:272)。

职责：

1. 导入 `torch`。
2. 将 `at::kBFloat16` / `at::kHalf` 映射为 Python torch dtype。
3. 导入 MATE mubin API：

```python
mate.jit.mubin.flash_attention.flash_attention_api
```

4. 调用：

```python
_get_flash_attention_mubin_launch_plan(
    dtype, causal, is_varlen, head_dim, has_max_logits
)
```

5. 从返回值中提取：
   - kernel path
   - Python launch function
6. 将 Python TVM-FFI function handle 转成 C++ `tvm::ffi::Function`。
7. 保存 kernel path 和 launch function 供后续调用复用。

### 4.2 runtime cache

新增 cache：

```cpp
using MubinRuntimeCache =
    std::map<std::string, std::shared_ptr<mate::MateMubinRuntime>>;
```

cache key：

```text
dtype + head_dim
```

设计原因：

1. mubin launch plan 由 dtype、causal、varlen、head_dim 决定。
2. 当前实现固定 causal=true、varlen=true。
3. 因此同 dtype + head_dim 可以复用同一个 launch function。
4. 首次调用通过 Python bootstrap，后续调用不再进入 Python。

## 5. Moore 后端实现

新增核心函数：

```text
InvokeMubinRuntime()
execute_mubin()
```

位于 [src/infinicore/ops/multi_head_attention_varlen/moore/mha_varlen_flashattn_moore.cc](src/infinicore/ops/multi_head_attention_varlen/moore/mha_varlen_flashattn_moore.cc:197)。

### 5.1 输入校验

`execute_mubin()` 会检查：

1. 所有 tensor 必须在 Moore 设备上。
2. `q / k / v / out` 必须是 3D。
3. dtype 必须是 BF16 或 FP16。
4. q、k、v、out 的形状必须一致或满足 GQA 约束。
5. `cum_seqlens_q` 和 `cum_seqlens_k` 必须是同形状 int32。
6. `max_seqlen_q` 和 `max_seqlen_k` 必须为正。
7. 输出 tensor 必须连续。

不满足条件时直接抛出 runtime error。

### 5.2 tensor 转换

流程：

```text
InfiniCore Tensor
  -> infinicore::adaptor::to_aten_tensor
  -> contiguous()
  -> DlPackTensor
  -> tvm::ffi::TensorView
```

对 `q / k / v / cum_seqlens_q / cum_seqlens_k` 会执行 contiguous 转换。输出 tensor 要求本来就是连续的。

### 5.3 调用 MUBIN kernel

`InvokeMubinRuntime()` 会：

1. 分配内部 LSE：

```cpp
{q_heads, total_q_tokens}
```

2. 包装输入输出为 `DlPackTensor`。
3. 使用 `TvmStreamGuard` 将 TVM-FFI 当前 MUSA stream 设置为 PyTorch 当前 stream。
4. 调用 `runtime.Launch()`。

调用参数顺序与 MATE MUBIN launcher 匹配：

```text
kernel_path
q
k
v
softmax_scale
out
out_lse
input_cu_seqlen_q
input_cu_seqlen_k
max_seqlen_q
max_seqlen_kv
max_logits
```

### 5.4 与 FmhaFwd 路径的差异

| 项目 | `mha_varlen_` | `mha_varlen_mubin_` |
|---|---|---|
| K/V 来源 | paged KV cache | 连续新 K/V |
| block table | 有 | 无 |
| seqused_k | 有 | 无 |
| MATE backend | FmhaFwd AOT | MUBIN TCE |
| 适用场景 | 通用 prefill / graph / fallback | 纯 prefill 无前缀 |
| graph capture | 支持 | 不作为 graph operator |
| decode | 不适用 | 不适用 |

## 6. 调用链

新增调用链：

```text
infinicore.mha_varlen_mubin_
  -> pybind11
  -> infinicore::op::mha_varlen_mubin_
  -> Moore execute_mubin
  -> MateMubinRuntime
  -> MATE mubin launch plan
  -> tvm::ffi::Function
  -> MUBIN TCE kernel
```

首次调用：

```text
Python bootstrap
  -> _get_flash_attention_mubin_launch_plan
  -> 得到 kernel path / launch function
  -> cache
```

后续调用：

```text
C++ runtime cache
  -> 直接调用 tvm::ffi::Function
```

## 7. 与 InfiniLM 集成的关系

本次 InfiniCore staged diff 只新增算子能力。InfiniLM 侧另有集成修改，不在本仓库当前 diff 中。

InfiniLM 的集成逻辑是：

```cpp
if (attn_metadata.prefill_no_prefix
    && query->device().getType() == infinicore::Device::Type::MOORE) {
    infinicore::op::mha_varlen_mubin_(...);
} else {
    infinicore::op::mha_varlen_(...);
}
```

这意味着：

1. 纯 prefill 无前缀时使用连续 K/V + MUBIN。
2. 带 prefix / chunked prefill 仍走 paged FmhaFwd。
3. decode 仍走 `mha_kvcache_`。
4. InfiniLM 仍先执行 `paged_caching_`，将 K/V 写入 cache 供后续 decode 使用。

## 8. 新增调用链分析文档

新增文档：

```text
qwen3_8b_prefill_flash_attn_mate_call_chain-20261211.md
```

该文档记录 vLLM Moore 平台从 `Qwen3Attention.forward` 到 MATE MUBIN kernel 的完整调用链，并作为本次 InfiniCore 快路径设计的依据。

主要结论：

1. vLLM 纯 prefill 无前缀走 branch 2/4。
2. 该分支使用连续 K/V，不传 page table。
3. MATE auto backend 选择 mubin。
4. 最终 kernel 是预编译 TCE varlen causal kernel。

## 9. 验证结果

### 9.1 编译安装

已执行：

```bash
cd /workspace/InfiniCore
source scripts/set_env_linux.sh
xmake build _infinicore
xmake install
xmake install _infinicore
```

编译和安装均成功。

### 9.2 Python API 验证

已确认：

```text
hasattr(infinicore, "mha_varlen_mubin") == True
```

### 9.3 operator 性能

同口径 31 case operator benchmark 中，`mha_varlen_mubin_` 相比 `mha_varlen_` 的几何平均加速为：

```text
1.499x
```

分长度结果：

| Input | MUBIN / paged |
|---:|---:|
| 512 | 1.542x |
| 1024 | 1.518x |
| 2048 | 1.485x |
| 4096 | 1.474x |
| 8192 | 1.438x |
| 16384 | 1.362x |

原始数据：

```text
/workspace/InfiniLM/mubin_bench_results/summary.csv
```

### 9.4 模型级验证

在 InfiniLM 完整重建并使用完整模型后，graph 和非 graph 推理均可正常生成文本。

此前的乱码问题不是 MUBIN 算子导致，而是加载了旧的 skip-FFN 测试二进制。

## 10. 边界与后续事项

1. `mha_varlen_mubin_` 只支持 Moore。
2. 只支持 3D `q / k / v / out`。
3. 只支持 BF16 / FP16。
4. 只适合纯 prefill 无前缀。
5. 不支持 block table、ALiBi、sliding window、softcap。
6. causal 固定为 true。
7. 当前是显式 API，不会在 `mha_varlen_` 内自动 fallback。
8. 当前未实现 GraphOperator plan/run/cleanup。
9. MUBIN runtime cache 按 dtype + head_dim 复用。
10. 后续如需完整 vLLM branch 3/4 混合 step 支持，需要在 InfiniLM 调度层继续扩展。

## 11. 文件清单

| 文件 | 改动 |
|---|---|
| `include/infinicore/ops/mha_varlen.hpp` | 新增 C++ API 声明 |
| `include/infinicore/ops/moore/mate.h` | 新增 `MateMubinRuntime` |
| `python/infinicore/__init__.py` | 导出 `mha_varlen_mubin` |
| `python/infinicore/ops/mha_varlen.py` | 新增 Python wrapper |
| `qwen3_8b_prefill_flash_attn_mate_call_chain-20261211.md` | 新增 vLLM 调用链分析 |
| `src/infinicore/ops/moore/mate.h` | 同 public header，新增 `MateMubinRuntime` |
| `src/infinicore/ops/multi_head_attention_varlen/mha_varlen.cc` | 新增 C++ API 实现 |
| `src/infinicore/ops/multi_head_attention_varlen/moore/mha_varlen_flashattn_moore.cc` | 新增 Moore MUBIN 执行路径 |
| `src/infinicore/pybind11/ops/mha_varlen.hpp` | 新增 pybind11 绑定 |
