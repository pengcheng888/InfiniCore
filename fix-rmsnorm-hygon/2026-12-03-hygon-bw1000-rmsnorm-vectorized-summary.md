# Hygon BW1000 RMSNorm vectorized warp path 测试记录

日期：2026-12-03

## 1. 测试环境

- 平台：Hygon BW1000 / C-3000
- 架构：`gfx936`
- wavefront size：64
- `maxThreadsPerBlock`：1024
- CU 数量：80
- HIP：6.3.26113
- PyTorch：2.9.0
- 数据类型：BF16
- warmup：20
- iterations：100
- 基准库路径：`$HOME/.infini/lib`
- 正确性参考：`torch.nn.functional.rms_norm`
- 容差：`rtol=1e-2`，`atol=1e-2`

## 2. 实现范围

新增路径只在满足以下全部条件时启用：

- 设备为 `INFINI_DEVICE_HYGON`
- `dim == 128`
- `wavefront size == 64`
- `maxThreadsPerBlock >= 1024`
- activation 为 F16 或 BF16
- activation 和 weight dtype 相同
- y/x 的 batch 与 head stride 可被 4 元素整除
- y/x/weight 基址满足 8-byte 对齐

kernel 配置：

```text
32 lanes 处理 1 row
每 lane 处理 4 个连续元素
32 rows/block
1024 threads/block
BF16/F16 每 tensor 每 row 使用 1 次 8-byte vector load/store
```

在 gfx936 上，一个 64-lane wavefront 可以覆盖两个相邻 32-lane row，因此该实现保持
wave64 友好的两-row 映射，同时减少 memory instruction 数量。

## 3. Qwen3 q_norm / k_norm

固定元素数为 `16777216`。

| 版本 | q_norm `(4096,32,128)` | k_norm `(4096,8,128)` |
|---|---:|---:|
| 动态 block | 0.443020 ms | 0.114657 ms |
| scalar warp fast path | 0.160894 ms | 0.045190 ms |
| vectorized warp path | 0.110307 ms | 0.030884 ms |

吞吐：

| 版本 | q_norm | k_norm |
|---|---:|---:|
| 动态 block | 37.870 Gelem/s | 36.581 Gelem/s |
| scalar warp fast path | 104.275 Gelem/s | 92.816 Gelem/s |
| vectorized warp path | 152.095 Gelem/s | 135.807 Gelem/s |

加速比：

| 对比 | q_norm | k_norm |
|---|---:|---:|
| vectorized vs 动态 block | 4.016x | 3.713x |
| vectorized vs scalar warp | 1.459x | 1.463x |

PyTorch 参考耗时分别为 q_norm `0.452569 ms`、k_norm `0.118346 ms`。vectorized path
分别约为 PyTorch 的 `4.10x` 和 `3.83x`。

## 4. dim >= 256 回归

`dim >= 256` 不启用 vectorized path，性能保持在噪声范围内。

| dim | scalar warp | vectorized 后 | 变化 |
|---:|---:|---:|---:|
| 256 | 0.320763 ms | 0.320858 ms | +0.030% |
| 512 | 0.329811 ms | 0.329157 ms | -0.198% |
| 1024 | 0.386227 ms | 0.386265 ms | +0.010% |
| 2048 | 0.255326 ms | 0.255524 ms | +0.078% |
| 4096 | 0.170952 ms | 0.170897 ms | -0.032% |

## 5. 正确性

执行：

```bash
python3 test/infiniop/rms_norm.py --hygon
```

测试覆盖多组 shape、stride、F16/BF16 和 weight dtype 组合。结果：

```text
Test passed!
```

完整输出见 `hygon-bw1000-rmsnorm-vectorized-operator-test.log`。

## 6. 记录文件

- `hygon-bw1000-rmsnorm-scalar-warp.csv/log`：scalar warp fast path 结果
- `hygon-bw1000-rmsnorm-vectorized.csv/log`：vectorized warp path 结果
- `hygon-bw1000-rmsnorm-vectorized-operator-test.log`：完整算子测试输出
- `0002-hygon-rmsnorm-vectorized.patch`：当前 vectorized 实现补丁

## 7. 结论

BW1000 的 `dim=128` RMSNorm 可通过保持 32-lane row 映射并将 BF16/F16 访问向量化到
8-byte 获得额外收益。相对 scalar warp fast path，Qwen3 q_norm 提升 `1.459x`，
k_norm 提升 `1.463x`；`dim >= 256` 无回归。
