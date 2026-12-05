# Hygon BW1000 Qwen3-8B RoPE 修复

## 问题

最新 Moore 提交将 Qwen3 RoPE 从旧的多线程 block 启动方式改成 warp-per-row。Hygon 当前复用 `src/infiniop/ops/rope/nvidia/rope_nvidia.cu`，仍然使用旧 launch：`[seqlen, nhead, batch]` 个 block，每个 block 使用 `max(table_dim, max_threads_per_block)` 线程。Qwen3-8B 的 `head_dim=128` 时 `table_dim=64`，因此每个 1024 线程 block 中只有 64 个线程做有效计算，约 93.75% 线程直接退出。

BW1000 的硬件调度粒度是 64 lane wavefront，不是 CUDA/Moore 常见的 32 lane warp。因此本次没有照搬 `kWarpSize=32`，而是在 `ENABLE_HYGON_API` 编译路径中加入 wavefront-per-row：

- 每个 64-lane wavefront 处理一个 `(batch, seq, head)` row。
- 每 block 4 个 wavefront，即 256 线程。
- lane 以 `64` 为步长遍历 `table_dim`，Qwen3 GPT_NEOX 的前半和后半访问都保持 lane 连续。
- 非 Hygon 共享 NVIDIA 路径保留上游 32-lane warp-per-row launch，避免改变其他平台行为。

## 性能（2026-12-05 重新测试）

代码更新后，旧测试数据已删除。本次数据全部在 `941e35e1` 加当前工作区修改上重新采集。测试对象是底层 `rope_` 算子，而不是 `nn.RoPE` 的 Hygon fused fast path。每个 token 规模分别执行一次 Q `(1,T,32,128)` 和一次 K `(1,T,8,128)`，BF16、GPT_NEOX，`warmup=5`、`repeats=50`，物理 GPU 2。

| tokens | avg ms | p50 ms | min ms | p95 ms | p99 ms | us/token |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 0.136633 | 0.127520 | 0.119200 | 0.148640 | 0.363039 | 0.267 |
| 1024 | 0.131341 | 0.131200 | 0.130080 | 0.132479 | 0.137278 | 0.128 |
| 2048 | 0.223859 | 0.223680 | 0.222880 | 0.225440 | 0.228798 | 0.109 |
| 4096 | 0.406729 | 0.406080 | 0.405439 | 0.410560 | 0.413120 | 0.099 |
| 8192 | 0.777974 | 0.777760 | 0.776959 | 0.778560 | 0.786238 | 0.095 |
| 16384 | 1.515272 | 1.514878 | 1.513439 | 1.516159 | 1.531839 | 0.092 |

512 首轮 p99 出现 `0.363039 ms` 离群点；100 次 recheck 中，512/4096 平均分别为 `0.133648 ms` 和 `0.408336 ms`，p50 分别为 `0.132560 ms` 和 `0.407679 ms`，大规模结果稳定。逐次耗时和汇总 CSV 在 `results/` 中。

## 正确性

`test/infinicore/ops/rope.py --hygon` 共执行 162 个用例，全部通过。覆盖 `float16/float32/bfloat16`、`GPT_J/GPT_NEOX`、3D/4D shape、batch、非连续 stride、out-of-place 和 in-place。Qwen3 直接算子基准中，本次 BF16 最大绝对误差不超过 `0.00390625`。

## 构建

```bash
cd /workspace_v0.2.9/InfiniCore
source ~/.bashrc
source /.myenv.sh
export XMAKE_ROOT=y
xmake build -y infinicore_cpp_api
xmake install -y infinicore_cpp_api
xmake build -y _infinicore
xmake install -y _infinicore
```

完整复测脚本为 `./run_tests.sh`。可用 `HYGON_GPU_ID=<physical_gpu>` 指定物理卡。运行时必须把仓库 `python/infinicore/lib` 放在 `~/.infini/lib` 前面，否则可能加载旧 `libinfiniop.so`。
