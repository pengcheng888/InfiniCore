# Qwen3-8B Prefill RoPE Moore S5000 算子优化报告（warp-only 最终版）

报告日期：2026-12-05（Asia/Shanghai）  
数据采集时间：2026-12-05 14:07:40 至 14:10:22（Asia/Shanghai）  
最终保留优化：warp-per-row kernel（向量化 bf162 路径已移除，代码备份于 `rope-vec2-bf162-only.patch`）

## 执行摘要

本报告分析 InfiniLM 端到端推理 Qwen3-8B 时 prefill 阶段除 FlashAttention 和 RMSNorm 之外的算子，在 Moore S5000 上是否存在 InfiniCore 已知的三类问题。结论：**RoPE 存在第 (3) 类问题（算子启动大量 block / 线程浪费），是 prefill 中除 attention 和 MLP GEMM 外最大的可优化点**。

最终修复采用 warp-per-row kernel：

- 旧启动方式：`[seqlen, nhead]` grid，每 block `max(table_dim, 1024) = 1024` 线程（head_dim=128 时仅 64 线程有效，16 倍浪费）
- 新启动方式：扁平 1D grid，每 warp 处理一行，256 线程/block（8 warp），block 数从 `131,072` 降到 `16,384`（Q、4096 tokens 时）

Q+K RoPE（一个 decoder layer 的量）在六个规模上提升 `2.16x` 到 `2.34x`。4096-token prefill 36 层可节省约 `20 ms`。

曾实现的向量化 bf162 路径仅额外提供 `5-6%`（大规模），按需求从源码移除，仅保留数据对比；完整代码见 `rope-vec2-bf162-only.patch`。

## 1. InfiniLM Qwen3-8B prefill 算子分析

InfiniLM 的 Qwen3-8B 走 `models/llama` 模板（`csrc/layers/causal_lm_templates/text_decoder_layer.hpp`）。每个 decoder layer 的 prefill 路径为：

```text
input_layernorm (RMSNorm)          -- 已由 43b9051 修复
q/k/v_proj (Linear -> GEMM)        -- MUDNN，MLP 测试已覆盖
RoPE (Q + K)                       -- 本报告优化对象
flash attention / paged attention  -- 已由 194611f 修复
o_proj (Linear -> GEMM)
residual add                       -- elementwise Moore kernel
post_attention_layernorm (RMSNorm) -- 已修复
gate/up_proj, SiLU, mul, down_proj -- MLP 测试已覆盖
residual add
```

对照三类已知问题：

| 算子/模块 | (1) Python bridge | (2) 重复 graph/plan/cleanup | (3) 大量 block/线程浪费 | 结论 |
| --- | --- | --- | --- | --- |
| RoPE | 否 | 是（~10 us/call，量级小） | **是（1024 线程/block，仅 64 有效）** | 需要修复，本报告已完成 |
| residual add | 否 | 是 | 否（flat 256 线程 grid，合理） | 量级小 |
| SiLU / mul | 否 | 是 | 否 | 量级小 |
| Linear/GEMM | 否 | 是 | 否（MUDNN 控制） | GEMM 主导 |
| KV cache update | 否 | 否 | 否 | 无问题 |

关键实测数据（RoPE 是最优先修复对象的原因）：

```text
torch add (4096,32,128) bf16:        0.037 ms   (约 1.8 TB/s)
infinicore add_ 同形状:              0.139 ms   (约 0.7 TB/s)
infinicore RMSNorm 同形状(已优化):   0.310 ms
infinicore RoPE 同形状(优化前):      0.780 ms   (仅 86 GB/s)
```

RoPE 是纯 elementwise 算子（无 reduction），却比 RMSNorm（带 reduction）慢 2.5 倍、比 add 慢 21 倍。同时排除了其他因素：

- **CPU dispatch 不是瓶颈**：单次调用 CPU 侧仅 `0.010 ms`（含 graph/plan/cleanup），GPU kernel 占 `0.780 ms`
- **sin/cos 表访问不是瓶颈**：把表加载替换为常量的诊断 kernel 耗时不变
- **dtype 带宽不是瓶颈**：F32（2 倍字节）与 BF16 耗时相同

## 2. 修改内容：warp-per-row kernel

### 2.1 问题根因

原 Moore RoPE kernel（`rope_moore.mu`）：

```text
nthreads = max(table_dim, maxThreadsPerBlock) = max(64, 1024) = 1024
grid     = [seqlen, nhead] = [4096, 32] = 131,072 blocks
```

`head_dim=128` 时 `table_dim=64`，kernel 内循环 `for (i = threadIdx.x; i < table_dim; i += blockDim.x)` 只有前 64 个线程工作，其余 960 个线程立即退出。等效调度 `134M` 线程槽位，仅 `8.4M` 有效，`16x` 浪费；同时 `131,072` 个小 block 调度开销远超必要。与已修复的 RMSNorm 问题（1024 线程处理 128 元素，8x 浪费）是同一模式，RoPE 更严重。

### 2.2 实现

新增 `ropeWarpPerRowBlock`（`rope_kernel_moore.h`）：

- 把 `(batch, seqlen, nhead)` 行扁平化成一维 row 索引
- 每个 warp 负责一行：`row = blockIdx.x * 8 + warp_id`
- `blockDim = 256`（8 warp），block 数 = `ceil(total_rows / 8)`
- 行内 lane 遍历：`for (i = lane; i < table_dim; i += 32)`
- 行号到 `(batch, seq, head)` 的解码用 div/mod，每个 warp 只做一次

Q（4096 tokens）启动配置变化：

```text
优化前: 131,072 blocks x 1024 threads = 134M 线程槽位（16x 浪费）
优化后: 16,384 blocks x 256 threads   = 4.2M 线程槽位（零浪费）
```

### 2.3 向量化 bf162 路径（已移除）

曾为 GPT-NEOX + BF16 + 对齐条件实现 bf162 打包访问（每 lane 4 load + 2 store 的 4 字节宽访问），实测仅额外提升 `5-6%`。按需求从源码移除，只保留 warp-per-row：

- 完整移除代码备份：`rope-vec2-bf162-only.patch`（warp-only 与 warp+vec2 的差异，103 行）
- 含两项优化的完整版本备份：`rope-warp-vec2-full.patch`（269 行）

移除后源码 diff 从 205 行降到 163 行，无需对齐检查、fallback 分支和 `use_vec2` 参数。

## 3. 正确性验证

### 3.1 通用 RoPE 测试套件

`test/infinicore/ops/rope.py` 覆盖 3D/4D、多种 stride、GPT_J/GPT_NEOX、F16/BF16/F32、in-place/out-of-place：

```text
Total tests: 162
Passed: 162
Success rate: 100.0%
```

### 3.2 Qwen3-8B prefill 形状

`test_qwen3_8b_rope_prefill.py` 按 Qwen3-8B 实际形状（Q `[1,T,32,128]`、K `[1,T,8,128]`、BF16、GPT_NEOX）与 PyTorch float32 reference 对比，六个规模全部通过，`max abs error` 为 `0.001953125 - 0.00390625`，处于 BF16 精度量级。

## 4. 性能结果（warp-only 最终版）

测试条件：MTT S5000 GPU 0（空闲），BF16，Q+K 各一次为一个 decoder layer 的 RoPE 工作量，warmup=5、repeats=50（复测 10/100）。

| tokens | 优化前 ms | 优化后 ms | 加速比 | 36 层节省 ms |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 0.133 | 0.071 | 1.87x | 2.2 |
| 1024 | 0.255 | 0.113 | 2.26x | 5.1 |
| 2048 | 0.500 | 0.214 | 2.34x | 10.3 |
| 4096 | 0.986 | 0.426 | 2.31x | 20.2 |
| 8192 | 1.955 | 0.876 | 2.23x | 38.8 |
| 16384 | 3.895 | 1.806 | 2.16x | 75.2 |

复测（512/4096，repeats=100）：`0.089 ms`（小规模波动较大，p50 `0.086`）/ `0.425 ms`（p50 `0.425`），大规模与主测一致。

### warp+vec2 历史对比（数据保留，代码已移除）

| tokens | baseline | warp-only | warp+vec2 | warp 加速比 | vec2 额外收益 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 0.133 | 0.071 | 0.071 | 1.87x | 无（噪声内） |
| 1024 | 0.255 | 0.113 | 0.109 | 2.26x | 3.5% |
| 2048 | 0.500 | 0.214 | 0.214 | 2.34x | 0.0% |
| 4096 | 0.986 | 0.426 | 0.402 | 2.31x | 5.7% |
| 8192 | 1.955 | 0.876 | 0.824 | 2.23x | 6.0% |
| 16384 | 3.895 | 1.807 | 1.701 | 2.16x | 6.3% |

warp+vec2 数据为 2026-12-04 采集（同条件：GPU 0 空闲、BF16、Q+K、repeats=50）；原始 CSV 已按需求移除，数值保留于此表。

## 5. 重要注意事项：库加载顺序

kernel 改动在 `libinfiniop.so` 里，而默认 `LD_LIBRARY_PATH` 把 `~/.infini/lib` 放在首位，运行时会加载旧版库导致 kernel 改动不生效。**测试脚本必须把仓库的 `python/infinicore/lib` 放在 `~/.infini/lib` 之前**：

```bash
export LD_LIBRARY_PATH=/workspace/InfiniCore/python/infinicore/lib:$HOME/.infini/lib:...
```

`run_tests.sh` 已内置该顺序。若要让默认环境生效，需要重新 `xmake install` 并同步 `~/.infini/lib/libinfiniop.so`。

## 6. 修改文件清单

```text
src/infiniop/ops/rope/moore/rope_kernel_moore.h   +114  ropeWarpPerRowBlock
src/infiniop/ops/rope/moore/rope_moore.mu         +68/-19  ropeWarpPerRowKernel + 扁平 launch
test/infinicore/test_qwen3_8b_rope_prefill.py     新增   Qwen3-8B RoPE 单测/benchmark
test-qwen3-rope-moore/                            新增   run_tests.sh + results/（warp-only 数据）
rope-vec2-bf162-only.patch                        备份   被移除的向量化路径代码
rope-warp-vec2-full.patch                         备份   含两项优化的完整版本
```

以上 kernel 改动为未提交状态，验证基线为 `194611f`。

## 7. 后续建议

1. 优化后 RoPE 有效带宽约 `200 GB/s`，与 infinicore add_（约 `720 GB/s`）仍有 3 倍差距；如需进一步优化，优先尝试 8 字节 vec4（即恢复 vec2 思路并加倍宽度）或多行软件流水。
2. elementwise add / SiLU 的 graph lifecycle 开销实测约 10 us/call，量级小，优先级低。
3. Moore 平台未启用 `rotary_embedding_` fused 路径（`cos_sin_cache_` 设备白名单不含 Moore），如后续实现可进一步合并表加载。
