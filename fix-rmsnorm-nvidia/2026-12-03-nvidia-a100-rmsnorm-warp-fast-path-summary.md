# NVIDIA A100 RMSNorm Warp Fast Path 测试记录

日期：2026-12-03

## 1. 背景

最新 Moore 提交 `43b9051f24881f718409489d965ee24954a80718` 在共享 CUDA kernel 中增加了 `rmsnormWarp`，并在 Moore launcher 中对 `dim <= 128` 启用 warp fast path。

NVIDIA 侧此前已经通过动态 block 修复了固定 1024 block 的问题，但没有使用这个新的 warp fast path。本次将 Moore 的 `dim <= 128` fast path 接入 NVIDIA RMSNorm。

## 2. 修改内容

修改文件：

```text
src/infiniop/ops/rms_norm/nvidia/rms_norm_nvidia.cu
```

新增：

```text
rmsnormWarpKernel
launchWarpKernel
```

启用条件：

```cpp
if (dim <= CUDA_BLOCK_SIZE_128 && max_threads >= CUDA_BLOCK_SIZE_1024) {
    constexpr unsigned int WARPS_PER_BLOCK = 32;
    launchWarpKernel<WARPS_PER_BLOCK>(...);
}
```

含义：

- `dim <= 128`：一行数据可以由一个 warp 处理。
- `max_threads >= 1024`：当前 fast path 使用 `dim3(32, 32, 1)`，即 32 个 warp、共 1024 线程。

该路径的特点：

```text
1 warp 处理 1 行
1 block 包含 32 个 warp
使用 __shfl_xor_sync 做 warp reduce
不使用 cub::BlockReduce
不使用 shared memory
```

如果设备不支持 1024 threads/block，则回退到原有动态 block 路径。

补丁：

```text
0002-nvidia-rmsnorm-warp-fast-path.patch
```

## 3. 测试环境

```text
GPU: NVIDIA A100-SXM4-80GB
GPU index: 3
CUDA capability: 8.0
maxThreadsPerBlock: 1024
PyTorch: 2.13.0+cu130
CUDA: 13.0
Python: 3.12
dtype: BF16
```

测试方法：

```text
warmup: 20
iterations: 100
固定行数: 131072
计时: CUDA Event
 correctness: 与 torch.nn.functional.rms_norm 对比
```

测试形状：

```text
(4096, 32, 32)
(4096, 32, 64)
(4096, 32, 96)
(4096, 32, 128)
```

## 4. 修复前后性能

| dim | 动态 block | warp fast path | 加速比 |
|---:|---:|---:|---:|
| 32 | 0.136581 ms | 0.078403 ms | 1.742x |
| 64 | 0.137408 ms | 0.085652 ms | 1.604x |
| 96 | 0.200793 ms | 0.096138 ms | 2.089x |
| 128 | 0.223304 ms | 0.108654 ms | 2.055x |

吞吐：

| dim | 动态 block | warp fast path |
|---:|---:|---:|
| 32 | 30.709 Gelem/s | 53.497 Gelem/s |
| 64 | 61.049 Gelem/s | 97.938 Gelem/s |
| 96 | 62.666 Gelem/s | 130.884 Gelem/s |
| 128 | 75.132 Gelem/s | 154.409 Gelem/s |

## 5. Qwen3 q_norm / k_norm

| 用例 | 动态 block | warp fast path | 加速比 |
|---|---:|---:|---:|
| q_norm `(4096, 32, 128)` | 0.211706 ms | 0.097445 ms | 2.173x |
| k_norm `(4096, 8, 128)` | 0.055662 ms | 0.025971 ms | 2.143x |

单层 `q_norm + k_norm`：

```text
动态 block: 0.267368 ms
warp path:  0.123416 ms
加速:       2.166x
```

按 36 层估算：

```text
36 * (0.267368 - 0.123416) = 5.18 ms
```

修复后吞吐：

```text
q_norm: 172.171 Gelem/s
k_norm: 161.500 Gelem/s
```

## 6. dim >= 256

warp fast path 只在 `dim <= 128` 时启用。`dim >= 256` 的结果与动态 block 基本一致：

| 用例 | 动态 block | warp fast path |
|---|---:|---:|
| dim 256 | 0.213082 ms | 0.213299 ms |
| dim 512 | 0.218717 ms | 0.218882 ms |
| dim 1024 | 0.247841 ms | 0.225187 ms |
| dim 2048 | 0.123328 ms | 0.123535 ms |
| dim 4096 | 0.084410 ms | 0.084671 ms |

这符合预期：本次优化不改变 `dim >= 256` 的执行路径。

## 7. 构建命令

```bash
cd /workspace_40/InfiniCore
export CUTLASS_HOME=/workspace_40/InfiniCore/third_party/cutlass/

xmake build -y infiniop-nvidia
xmake build -y infinicore_cpp_api
xmake install -y infinicore_cpp_api
xmake build -y _infinicore
xmake install -y _infinicore
```

## 8. 基准测试

```bash
cd /workspace_40/InfiniCore
PYTHONPATH=/workspace_40/InfiniCore/python \
LD_LIBRARY_PATH=/workspace_40/InfiniCore/python/infinicore/lib:/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib:/usr/local/lib/python3.12/dist-packages/torch/lib:/usr/local/cuda/compat/lib \
CUDA_VISIBLE_DEVICES=3 \
python3 fix-rmsnorm-nvidia/bench_nvidia_rmsnorm_dim_path.py
```

输出 CSV：

```bash
python3 fix-rmsnorm-nvidia/bench_nvidia_rmsnorm_dim_path.py \
  --output fix-rmsnorm-nvidia/nvidia-rmsnorm-dim-current.csv
```

## 9. 正确性验证

已运行：

```bash
cd /workspace_40/InfiniCore
CUDA_VISIBLE_DEVICES=3 \
INFINI_ROOT=/workspace_40/InfiniCore/python/infinicore \
LD_LIBRARY_PATH=/workspace_40/InfiniCore/python/infinicore/lib:/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib:/usr/local/lib/python3.12/dist-packages/torch/lib:/usr/local/cuda/compat/lib \
python3 test/infiniop/rms_norm.py --nvidia
```

结果：

```text
Test passed!
```

## 10. 结论

NVIDIA A100 上接入 Moore 的 `dim <= 128` warp fast path 后：

```text
dim 32:  1.742x
dim 64:  1.604x
dim 96:  2.089x
dim 128: 2.055x

q_norm: 2.173x
k_norm: 2.143x
```

该优化将 `dim <= 128` 的 RMSNorm 从“一行一个 block + BlockReduce”改为“一个 warp 处理一行”，显著减少 block 数量和同步开销。
