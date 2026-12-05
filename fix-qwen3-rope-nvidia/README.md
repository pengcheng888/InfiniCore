# Qwen3-8B Prefill RoPE NVIDIA A100 warp-per-row 修复报告

报告日期：2026-12-05（Asia/Shanghai）
基线 commit：`e6687bfa34e4d761e0253e6e6edfe31252550e3d`
测试平台：NVIDIA A100-SXM4-80GB，物理 GPU 0

## 结论

Moore S5000 最新提交 `e6687bfa` 修复的 RoPE 问题在 NVIDIA 平台同样存在。

旧 NVIDIA launcher 与旧 Moore launcher 使用同一模式：

```text
grid     = [seqlen, nhead] 或 [seqlen, nhead, batch]
nthreads = max(table_dim, maxThreadsPerBlock)
```

Qwen3-8B 的 `head_dim=128` 对应 `table_dim=64`。A100 的 `maxThreadsPerBlock` 为 1024，因此每个 block 启动 1024 个线程，但 kernel 内只有前 64 个线程进入有效循环，其余 960 个线程立即退出，调度浪费 16 倍。

参考 Moore 的最终 warp-only 方案，NVIDIA 修改为一个 warp 处理一行：

```text
total rows = batch * seqlen * nhead
grid       = ceil(total_rows / 8)
block      = 8 warps = 256 threads
```

对 Q 的 4096 tokens，旧启动方式为 `131072 blocks x 1024 threads`；新方式为 `16384 blocks x 256 threads`。线程槽位从 `134.2M` 降到 `4.2M`，且每个 lane 都有实际工作。

## 修改内容

| 文件 | 修改 |
| --- | --- |
| `src/infiniop/ops/rope/cuda/kernel.cuh` | 新增 `ropeWarpPerRowBlock`，支持 3D/4D、GPT_J/GPT_NEOX、F16/BF16/F32/F64、batch/stride 和 out-of-place/in-place。 |
| `src/infiniop/ops/rope/nvidia/rope_nvidia.cu` | 新增 `ropeWarpPerRowKernel`，launcher 改为扁平 1D grid、8 warp/block；保留超大 grid 的形状检查。 |
| `test/infinicore/test_qwen3_8b_rope_prefill.py` | 将 `torch_musa` 改为仅在 `--device musa:*` 时导入，使同一脚本可在 NVIDIA 和 Moore 上运行。 |

GPT_J 的 BF16 warp 路径使用 `__low2float`/`__high2float` 提取 packed BF16，再按 float 计算，避免原 CUDA 共享路径中 BF16 转换语义不清晰的问题。

## 测试环境

| 项目 | 值 |
| --- | --- |
| 仓库 | `/workspace_40/InfiniCore` |
| 分支 | `pd-v0.2.9` |
| GPU | NVIDIA A100-SXM4-80GB，GPU 0 |
| 驱动 | `535.161.08` |
| CUDA | `13.0` |
| Python | `3.12.3` |
| PyTorch | `2.13.0+cu130` |
| dtype | BF16 |
| Q/K heads | 32 / 8 |
| head_dim | 128 |
| RoPE theta | 10000 |
| warmup | 5 |
| repeats | 50 |

测试期间 GPU 0 空闲。GPU 4-7 在测试结束后有其他进程占用，但未参与本次测试。

## 编译

构建时 shell 中存在过期的 `CUTLASS_HOME=/workspace/workspace_test/...`，会导致 xmake 引用错误路径。以下命令只是在子进程内移除该过期变量，没有修改用户环境：

```bash
env -u CUTLASS_HOME -u CUTLASS_ROOT -u CUTLASS_PATH \
    xmake build -y infiniop-nvidia
env -u CUTLASS_HOME -u CUTLASS_ROOT -u CUTLASS_PATH \
    xmake build -y infinicore_cpp_api
env -u CUTLASS_HOME -u CUTLASS_ROOT -u CUTLASS_PATH \
    xmake install -y infinicore_cpp_api
env -u CUTLASS_HOME -u CUTLASS_ROOT -u CUTLASS_PATH \
    xmake build -y _infinicore
env -u CUTLASS_HOME -u CUTLASS_ROOT -u CUTLASS_PATH \
    xmake install -y _infinicore
```

所有目标编译和安装成功。

## 正确性

1. `test/infinicore/ops/rope.py --nvidia`
   - 162/162 通过
   - 覆盖 3D/4D、多种 stride、in/out-of-place、GPT_J/GPT_NEOX、F16/BF16/F32
2. `test/infiniop/rope.py --nvidia`
   - 全部通过
   - direct 调用 `libinfiniop`，排除 Python RoPE 层影响
3. `test/infinicore/test_qwen3_8b_rope_prefill.py --device cuda:0`
   - 六个规模全部通过
   - Q/K 最大绝对误差为 BF16 量级，最大 `0.00390625`

## 性能

一次 timed call 包含 Q RoPE 和 K RoPE，即一个 decoder layer 的 RoPE 负载。

| token 数 | 旧 avg ms | 新 avg ms | 加速比 | 旧 p50 ms | 新 p50 ms | 旧 CV | 新 CV |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 0.094463 | 0.030767 | 3.070x | 0.095264 | 0.031360 | 3.168% | 11.863% |
| 1024 | 0.166119 | 0.044763 | 3.711x | 0.168976 | 0.045776 | 2.615% | 8.338% |
| 2048 | 0.314544 | 0.068217 | 4.611x | 0.316448 | 0.069568 | 1.131% | 5.670% |
| 4096 | 0.771019 | 0.121460 | 6.348x | 0.771616 | 0.122912 | 0.499% | 3.128% |
| 8192 | 1.551630 | 0.220367 | 7.041x | 1.551248 | 0.219680 | 0.191% | 1.384% |
| 16384 | 2.854197 | 0.417259 | 6.840x | 2.688768 | 0.416608 | 7.475% | 0.813% |

`4096` tokens 时，一个 decoder layer 的 Q+K RoPE 从 `0.771019 ms` 降到 `0.121460 ms`，节省 `0.649559 ms`。按 Qwen3-8B 的 36 层计算，仅 RoPE 可节省约 `23.38 ms`。

优化后的 4096-token Q+K 有效数据访问约 `125.8 MB`，对应约 `1.04 TB/s`；旧路径仅约 `163 GB/s`。新路径已明显进入 A100 HBM 带宽敏感区间，剩余差距主要来自 sin/cos 表访问、非连续 stride 和未向量化的 BF16 标量访问。

小规模 case 的新 CV 高于大规模 case，主要因为总耗时降到几十微秒后，单次 launch 和 event 采样波动占比变大。p50 与 avg 一致，未见系统性异常。

## 与 Moore 结果对比

Moore S5000 warp-per-row 的收益为 `2.16x-2.34x`；NVIDIA A100 为 `3.07x-7.04x`。差异来自硬件调度特性、旧路径在 A100 上的 block 数和线程浪费更昂贵，以及 A100 HBM 带宽更高。两边问题根因和修复方向一致。

## 结果文件

| 文件 | 内容 |
| --- | --- |
| `results/benchmark_summary.csv` | 修复前后汇总和加速比 |
| `results/baseline_rope_bf16_*.csv` | 修复前单规模统计 |
| `results/baseline_timings_bf16_*.csv` | 修复前 50 次逐次 timing |
| `results/rope_bf16_*.csv` | 修复后单规模统计 |
| `results/timings_bf16_*.csv` | 修复后 50 次逐次 timing |
