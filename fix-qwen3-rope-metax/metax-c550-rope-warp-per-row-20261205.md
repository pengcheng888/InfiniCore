# InfiniCore MetaX C550 RoPE Warp-Per-Row 测试记录

更新时间：2026-12-05（Asia/Shanghai）

## 1. 范围与环境

- 仓库：`/workspace_codex/InfiniCore`
- 分支：`pd-v0.2.9`
- 基线提交：`e6687bfa34e4d761e0253e6e6edfe31252550e3d`
- 参考提交：`e6687bfa`，Moore S5000 RoPE warp-per-row 优化
- 平台：MetaX C550
- 测试卡：GPU 0
- 测试前状态：无进程占用，GPU 利用率 0%
- PyTorch：`2.4.0+metax3.2.1.3`
- 测试对象：InfiniOp RoPE 算子
- 典型 workload：Qwen3-8B prefill 的 Q/K RoPE

Qwen3-8B RoPE 形状：

```text
Q: (1, tokens, 32, 128)
K: (1, tokens, 8, 128)
dtype: BF16
algo: GPT_NEOX
```

## 2. 拉取与问题确认

执行：

```bash
git pull --rebase origin pd-v0.2.9
```

结果为 fast-forward：

```text
517eeb89..e6687bfa
```

最新 Moore 提交 `e6687bfa` 的核心修改是 `ropeWarpPerRowBlock`：

1. 将 `(batch, seqlen, nhead)` 行扁平化成一维 row。
2. 每个 32-lane warp 处理一行。
3. 每个 block 包含 8 个 warp，即 256 线程。
4. lane 内按 `table_dim` stride 遍历。

MetaX 原实现存在同样问题：

```cpp
int nthreads = std::max(int(info.table_dim), block_size);
```

C550 的 `maxThreadsPerBlock` 为 1024，Qwen3 `head_dim=128` 时：

```text
table_dim = head_dim / 2 = 64
nthreads = max(64, 1024) = 1024
```

每个 block 只有 64 个线程承担有效工作，其余 960 个线程立即退出：

```text
线程浪费 = 1024 / 64 = 16x
```

以 4096-token Q 为例：

```text
rows = 4096 * 32 = 131072
旧配置 = 131072 blocks x 1024 threads = 134,217,728 thread slots
有效线程 = 131072 x 64 = 8,388,608
```

因此 Moore 修复的问题在 MetaX C550 上同样存在。

## 3. 修改内容

修改文件：

```text
src/infiniop/ops/rope/metax/rope_metax.maca
test/infiniop/rope.py
test/infinicore/test_qwen3_8b_rope_prefill.py
```

### 3.1 MetaX kernel

新增 `ropeWarpPerRowBlock`：

1. 一个 warp 处理一个 `(batch, seq, head)` row。
2. `row = blockIdx.x * warps_per_block + warp_id`。
3. 行号解码为 `batch_idx / seq_idx / head_idx`。
4. 保留原 y/x stride、pos stride、GPT-J/GPT-NEOX 逻辑。
5. 保留 F16、BF16、F32、F64 分支。

新 launch 配置：

```text
kWarpSize = 32
kWarpsPerBlock = 8
nthreads = 256
nblocks = ceil(total_rows / 8)
```

4096-token Q 的配置变化：

```text
旧配置: 131072 blocks x 1024 threads
新配置: 16384 blocks x 256 threads
```

线程槽位从 134M 降到 4.2M，且每个 active lane 处理 2 个 item，没有空转线程。

### 3.2 未移植项

Moore 提交中曾测试过 bf162 向量化路径，但最终源码已移除，只保留备份 patch。MetaX 本次同样只移植最终版 warp-per-row，不引入 bf162 路径。

### 3.3 测试调整

`test/infiniop/rope.py` 新增 Qwen3 形状：

```text
(1, 512, 32, 128)
(1, 512, 8, 128)
(1, 4096, 32, 128)
(1, 4096, 8, 128)
```

`test/infinicore/test_qwen3_8b_rope_prefill.py` 将 `torch_musa` 导入改为可选。MetaX 环境没有 `torch_musa`，但 `torch.cuda` 可用，因此脚本可通过 `--device cuda:0` 启动。

## 4. 构建与安装

执行：

```bash
cd /workspace_codex/InfiniCore
xmake build infiniop-metax
xmake build infiniop && xmake install infiniop
xmake build _infinicore && xmake install _infinicore
xmake install infiniop
```

全部构建成功。

最终三处库一致：

```text
build/linux/x86_64/release/libinfiniop.so
/root/.infini/lib/libinfiniop.so
python/infinicore/lib/libinfiniop.so
```

最终 SHA-256：

```text
2c25a9ceccc7c29bc106d9c8d825e15e0b2d8cc2b060b63ba18eb083060f532a
```

性能基线使用修改前本地库：

```text
895ad5c40b2a38c8e57c19238293b709345550ac8f241ecbd6e2222d0e20f073
```

## 5. 数值测试

### 5.1 直连 InfiniOp 测试

执行：

```bash
cd /workspace_codex/InfiniCore
python test/infiniop/rope.py --metax
```

结果：

```text
Test passed!
```

覆盖内容包括：

- F16 / BF16 / F32
- GPT-J / GPT-NEOX
- 3D / 4D tensor
- contiguous / strided tensor
- out-of-place / in-place
- Qwen3 Q/K 的 512-token 和 4096-token 精确形状

该测试直接调用 `infiniopRoPE`，是本次 kernel 修改的主要数值验证。

### 5.2 高层 Python wrapper 既有问题

`test/infinicore/test_qwen3_8b_rope_prefill.py` 在 MetaX 上执行：

```bash
python test/infinicore/test_qwen3_8b_rope_prefill.py \
  --device cuda:0 --num-tokens 512
```

结果失败：

```text
rope output mismatch: max_abs_error=0.90625
```

使用修改前本地库运行同一命令，结果同样失败，错误值相同。因此该失败不是本次 MetaX warp kernel 引入的回归。

另执行：

```bash
python test/infinicore/ops/rope.py --metax
```

修改前后结果相同：

```text
Total tests: 162
Passed: 144
Failed: 18
```

失败集合也相同。该问题位于高层 Python RoPE wrapper / 测试调用链，需要单独排查；本次不将其作为 kernel 优化结果的一部分。

## 6. 性能测试

测试口径：

- 设备：MetaX C550 GPU 0
- dtype：BF16
- workload：Q 和 K 各调用一次 RoPE
- Q shape：`(1, tokens, 32, 128)`
- K shape：`(1, tokens, 8, 128)`
- warmup：5
- repeats：50
- 计时：CUDA event
- 基线：修改前本地 `libinfiniop.so`
- 新版本：warp-per-row 版本
- 汇总值：50 轮平均

| tokens | 修改前 avg | 修改后 avg | 提升 | 修改后 p50 | 修改后 p95 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 0.262185 ms | 0.097910 ms | 2.68x | 0.095104 ms | 0.102656 ms |
| 1024 | 0.495356 ms | 0.095468 ms | 5.19x | 0.094464 ms | 0.100864 ms |
| 2048 | 0.861727 ms | 0.145290 ms | 5.93x | 0.143872 ms | 0.151808 ms |
| 4096 | 1.657006 ms | 0.247557 ms | 6.69x | 0.246784 ms | 0.250368 ms |
| 8192 | 3.236623 ms | 0.466519 ms | 6.94x | 0.466688 ms | 0.470272 ms |

最终快速复测：

| tokens | 20 轮平均 |
| ---: | ---: |
| 512 | 0.129997 ms |
| 4096 | 0.265933 ms |
| 8192 | 0.493466 ms |

该复测与 50 轮数据在同一量级，结果稳定。

## 7. 分析

Q+K 的有效数据量按 BF16 read/write 计算：

```text
bytes = tokens * (32 + 8) * 128 * 2 * 2
```

4096-token 数据量约 80 MiB：

```text
修改前有效带宽: 约 51 GB/s
修改后有效带宽: 约 339 GB/s
```

8192-token 数据量约 160 MiB：

```text
修改后有效带宽: 约 360 GB/s
```

C550 的提升幅度高于 Moore S5000 报告中的约 2.2x。原因主要是：

1. C550 原实现在 `table_dim=64` 时固定启动 1024 线程，空转成本更高。
2. 原实现在 `head_dim=128` 下有 16x 线程槽位浪费。
3. 新实现将 block 数和线程槽位同时降低，调度压力显著减少。

直连 InfiniOp 数值测试全部通过，说明 warp-per-row 本身的 row 解码、stride、dtype 和 in-place 逻辑正确。高层 Python wrapper 的既有数值失败与本次 kernel 修改无关，但会影响端到端模型验证，应作为后续独立问题处理。

## 8. 文件

```text
infinicore-metax-rope-warp-per-row-20261205.patch
metax-c550-rope-warp-per-row-20261205.csv
metax-c550-rope-warp-per-row-20261205.md
README.md
SHA256SUMS
```
