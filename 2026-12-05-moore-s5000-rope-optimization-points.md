# Moore S5000 RoPE 优化点梳理

日期：2026-12-05（Asia/Shanghai）  
适用范围：`/workspace/InfiniCore`，分支 `pd-v0.2.9`，Moore Threads MTT S5000  
关联报告：`test-qwen3-rope-moore/README.md`（已完成优化的测试数据）

本文档梳理 Moore 平台 RoPE 算子的全部优化点：已完成项、已验证的负结果、未实施项，以及测试时的环境陷阱，作为后续迭代的工作清单。

## 1. 背景：RoPE 在 Qwen3-8B prefill 中的位置

InfiniLM 的 Qwen3-8B prefill 每个 decoder layer 执行：

```text
input_layernorm (RMSNorm)          -- 已优化（43b9051）
q/k/v_proj (Linear -> GEMM)        -- MUDNN
RoPE (Q + K)                       -- 本文对象，每层 2 次调用
flash attention / paged attention  -- 已优化（194611f）
o_proj (Linear -> GEMM)
residual add
post_attention_layernorm (RMSNorm)
MLP (gate/up + SiLU + mul + down)
residual add
```

36 层 x 2 次 RoPE = 72 次 kernel 调用。优化前 4096-token prefill 中 RoPE 总耗时约 `35.5 ms`（`0.986 ms/层`），是不可忽略的固定开销。

## 2. 问题根因（已完成分析）

### 2.1 已知三类问题在 RoPE 上的表现

| 问题类型 | RoPE 是否存在 | 实测量级 | 说明 |
| --- | --- | --- | --- |
| (1) Python bridge 开销 | 否 | 0 | C++ 侧 `infinicore::nn::RoPE::forward` 直调 `op::rope_`，无 Python 环节 |
| (2) 重复 graph/plan/cleanup | 是 | ~10 us/call | `INFINICORE_GRAPH_OP_RECORD_OR_RUN` 每次调用走 `make_shared -> plan -> GraphTensor x6 -> run -> cleanup`；descriptor 有缓存但生命周期仍在。CPU 侧仅 10 us，远小于 kernel 780 us |
| (3) 算子启动大量 block / 线程浪费 | **是（主因）** | 16x 线程浪费 | 见 2.2 |

### 2.2 Kernel 启动配置的具体浪费

优化前 `src/infiniop/ops/rope/moore/rope_moore.mu`：

```text
nthreads = max(table_dim, maxThreadsPerBlock) = max(64, 1024) = 1024
grid     = [seqlen, nhead] = [4096, 32] = 131,072 blocks
```

Qwen3-8B 的 `head_dim=128`，`table_dim = rotary_dim/2 = 64`。kernel 内循环：

```cpp
for (size_t i = threadIdx.x; i < table_dim; i += blockDim.x) { ... }
```

只有前 64 个线程有实际工作，其余 960 个线程立即退出：

```text
线程槽位总数:  131,072 blocks x 1024 threads = 134M
有效工作线程:  131,072 blocks x 64 threads   = 8.4M
线程浪费:      16x
```

这与已修复的 RMSNorm 问题（1024 线程处理 128 元素，8x 浪费）是同一模式，RoPE 更严重。

### 2.3 排除项（已用诊断实验验证）

| 假设 | 验证方式 | 结论 |
| --- | --- | --- |
| CPU dispatch 是瓶颈 | 测量 enqueue 耗时 `0.010 ms/call` vs GPU `0.780 ms` | 否，GPU kernel 主导 |
| sin/cos 表访问是瓶颈 | 把表加载替换为常量的诊断 kernel | 否，耗时不变 |
| dtype 带宽是瓶颈 | F32（2 倍字节）与 BF16 耗时相同 | 否 |
| DRAM 局部性 | 交换 grid x/y 维度 | 否（在正确库加载下未复测，优先级低） |

## 3. 已完成的优化

### 3.1 warp-per-row kernel（`ropeWarpPerRowBlock`）

**文件**：`src/infiniop/ops/rope/moore/rope_kernel_moore.h`（+140 行）

- 把 `(batch, seqlen, nhead)` 行扁平化成一维 row 索引
- 每个 warp 负责一行（一个 seq 位置的一个 head）
- `blockDim = 256`（8 warp），block 数 = `ceil(total_rows / 8)`
- 行内 lane 遍历：`for (i = lane; i < table_dim; i += 32)`

Q（4096 tokens）的启动配置变化：

```text
优化前: 131,072 blocks x 1024 threads = 134M 线程槽位
优化后: 16,384 blocks x 256 threads   = 4.2M 线程槽位
```

### 3.2 向量化 bf162 路径（GPT-NEOX + BF16）【已移除，代码备份】

**状态**：2026-12-05 应要求从源码中移除，只保留 warp-per-row。完整代码备份于 `rope-vec2-bf162-only.patch`（warp-only 与 warp+vec2 的差异）；含两项优化的完整版本备份于 `rope-warp-vec2-full.patch`。

**原实现文件**：同上

条件：`table_dim` 为偶数，且所有 stride / 指针 4 字节对齐（launch 侧做 `vectorizable` 检查，不满足自动回退标量路径）。

每个 lane 用打包访问处理相邻两个 item：

```text
x1 = bf162(x[off + 2*lane], x[off + 2*lane + 1])               # 前半
x2 = bf162(x[off + table_dim + 2*lane], ...)                    # 后半
sin/cos 按 bf162 打包加载，y 按 bf162 打包写回
```

内存指令数从每 lane `8 load + 4 store`（标量 2 字节）降为 `4 load + 2 store`（4 字节打包）。

### 3.3 性能结果

MTT S5000 GPU 0（空闲），BF16，Q+K 各一次 = 一个 decoder layer 的 RoPE，warmup=5、repeats=50，与旧 kernel 同条件对比：

| tokens | 优化前 ms | 优化后 ms | 加速比 | 36 层节省 ms |
| ---: | ---: | ---: | ---: | ---: |
| tokens | 优化前 | warp-only | warp+vec2 | warp 加速比 | vec2 额外收益 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 0.133 | 0.057 | 0.071 | 2.32x | 无（噪声内） |
| 1024 | 0.255 | 0.113 | 0.109 | 2.26x | 3.5% |
| 2048 | 0.500 | 0.214 | 0.214 | 2.34x | 0.0% |
| 4096 | 0.986 | 0.426 | 0.402 | 2.31x | 5.7% |
| 8192 | 1.955 | 0.873 | 0.824 | 2.24x | 6.0% |
| 16384 | 3.895 | 1.807 | 1.701 | 2.16x | 6.3% |

结论：warp-per-row 是主导优化（`2.16x-2.34x`，均值 `2.27x`）；vec2 仅在大规模额外提供 `5-6%`，512 规模两者持平。移除 vec2 后性能损失约 `6%`，但省去了对齐检查、fallback 分支和 `use_vec2` 参数，代码 diff 从 205 行降到 163 行。

正确性：`test/infinicore/ops/rope.py` 162/162 全过（3D/4D、多 stride、GPT_J/NEOX、F16/BF16/F32、in/out-of-place）；Qwen3-8B 实际形状六规模 `max abs error 0.002-0.004`（BF16 量级）。

## 4. 已验证的负结果

避免后续重复尝试：

| 方案 | 结果 | 原因分析 |
| --- | --- | --- |
| flat 1D kernel（每线程一个 item，带 div/mod 解码） | `1.165 ms`，比旧 kernel 更慢 | 每 item 3 次整数除法的开销超过收益 |
| 16 warps/block（512 线程） | `0.314 ms`，与 8 warps（`0.313 ms`）相同 | block 数减半但调度已非瓶颈 |
| 交换 grid x/y（DRAM 局部性） | 早期测试因库加载问题无效，未在正确环境复测 | warp-per-row 扁平 grid 本身已按 head 连续，优先级低 |

## 5. 未实施的优化点（按优先级）

### P1: 8 字节 vec4 打包访问

当前 bf162（4 字节）后有效带宽约 `210 GB/s`，infinicore elementwise add_ 同数据量约 `720 GB/s`，仍有 3 倍差距。

方案：每个 lane 处理 4 个 item，`x/sin/cos/y` 用 8 字节（4 x bf16）打包访问。`table_dim=64` 时 16 lane 即覆盖一行，可让一个 warp 处理 2 行以保持满 warp 利用率。

预期：接近 `400-500 GB/s`，再提升 `1.5-2x`。

### P2: Moore 侧实现 fused `rotary_embedding` 路径

`src/infinicore/nn/rope.cc` 里 `cos_sin_cache_` 快速路径的设备白名单不含 Moore：

```cpp
if ((device_.getType() == Device::Type::NVIDIA
     || device_.getType() == Device::Type::METAX
     || ... HYGON || ASCEND)
    && !mrope_section_) {
    INFINIOP_NN_BUFFER_INIT(cos_sin_cache, ...)
}
```

Moore 落到通用 `op::rope_`（分离 sin/cos 表）。`src/infiniop/ops/rotary_embedding` 在 infiniop 层没有 Moore 实现。

方案：为 Moore 实现 `rotary_embedding` op（vLLM 风格，合并 cos/sin 表），并把 Moore 加入白名单。收益是减少一半表加载和参数量；风险是需要新建 Moore kernel + 正确性矩阵。

### P3: 多行软件流水（每 warp 处理 R 行）

当前每 warp 一次只处理一行，sin/cos 依赖 `pos_id` 加载形成两级内存依赖链。若每 warp 批量处理 4-8 行，可交错不同行的 load，提高 memory-level parallelism。

方案：warp 内先批量读 `pos_ids[rows]`，再交错发射所有行的 x/sin/cos load，最后统一写回。实现复杂度中等。

### P4: RoPE graph lifecycle direct path

问题 (2) 实测仅 `~10 us/call`，量级小。若端到端 profile 后仍可见，可仿照 `mha_varlen` 的 direct 路径绕过 `INFINICORE_GRAPH_OP_RECORD_OR_RUN`。当前优先级最低。

### P5: graph capture 下的行为确认

`RoPE::execute` 在 graph recording 时会加入 graph operator 列表。新的扁平 launch 参数（`total_rows/seqlen/nhead/use_vec2`）都是 shape 常量，graph replay 时 shape 变化会走新 descriptor。需要在 InfiniLM 的 decode graph 场景下验证 capture/replay 正确性。

## 6. 测试基础设施与已知陷阱

### 6.1 库加载顺序（关键陷阱）

RoPE kernel 编译进 `libinfiniop.so`，而默认 `LD_LIBRARY_PATH` 把 `~/.infini/lib` 放在首位，运行时会加载旧版库，**kernel 改动完全不生效**。

```bash
# 正确顺序（run_tests.sh 已内置）
export LD_LIBRARY_PATH=/workspace/InfiniCore/python/infinicore/lib:$HOME/.infini/lib:...
```

若要让默认环境生效，需要 `xmake install` 后同步 `~/.infini/lib/libinfiniop.so`。调试 kernel 改动时建议先用 marker（写特殊值验证生效）再测性能。

### 6.2 测试入口

```bash
# Qwen3-8B 形状单测 + benchmark（Q [1,T,32,128], K [1,T,8,128], BF16, GPT_NEOX）
cd /workspace/InfiniCore
bash test-qwen3-rope-moore/run_tests.sh

# 通用 RoPE 测试套件（162 case）
cd test/infinicore
python3 ops/rope.py
```

### 6.3 间歇性 teardown 崩溃

RoPE 测试进程偶尔在写出完整 CSV 后于退出阶段触发 glibc `corrupted double-linked list`（`exit=134`）。复测未复现，数据有效；`run_tests.sh` 已加 `ulimit -c 0` + timeout 容错。值得后续用 ASan/valgrind 排查 MUDNN / torch_musa 退出路径。

## 7. 修改文件清单

```text
src/infiniop/ops/rope/moore/rope_kernel_moore.h   +140  ropeWarpPerRowBlock + bf162 向量化
src/infiniop/ops/rope/moore/rope_moore.mu         +86/-21  ropeWarpPerRowKernel + 扁平 launch + 对齐检查
test/infinicore/test_qwen3_8b_rope_prefill.py     新增   Qwen3-8B RoPE 单测/benchmark
test-qwen3-rope-moore/                            新增   run_tests.sh + results/ + README.md
```

以上 kernel 改动当前为未提交状态（`git status` 可见），验证基线为 `194611f`。
