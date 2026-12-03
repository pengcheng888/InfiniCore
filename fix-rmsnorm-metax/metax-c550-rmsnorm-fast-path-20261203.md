# InfiniCore MetaX C550 RMSNorm Fast Path 测试记录

更新时间：2026-12-03（Asia/Shanghai）

## 1. 范围与环境

- 仓库：`/workspace_codex/InfiniCore`
- 分支：`pd-v0.2.9`
- 基线提交：`354f2285`
- 平台：MetaX C550
- 测试卡：GPU 0
- 测试前状态：无进程占用，GPU 利用率 0%
- 测试对象：InfiniOp RMSNorm 算子
- dtype：BF16
- weight dtype：BF16

本记录覆盖：

1. MetaX `dim <= 128` scalar warp fast path
2. MetaX `dim = 128` vectorized warp fast path
3. 不满足条件时的 scalar warp / dynamic block fallback
4. 数值验证、in-place 验证和 A/B 性能测试

## 2. 修改内容

修改文件：

```text
src/infiniop/ops/rms_norm/metax/rms_norm_metax.maca
test/infiniop/rms_norm.py
```

实现逻辑：

1. 将共享 CUDA kernel 头文件中的 `INFINIOP_CUDA_KERNEL` 映射为 MetaX kernel 宏。
2. 增加 `rmsnormWarpKernel` wrapper，一个 32-lane warp 处理一行。
3. 增加 `rmsnormVectorizedWarpKernel` launcher，每行 32 lane，每 lane 处理 4 个连续元素。
4. `dim = 128` 时，F16/BF16 每个指针使用 8-byte 向量 load/store。
5. 保留原 dynamic block path 作为 fallback。

vectorized path 的启用条件：

```text
dim == 128
warpSize == 64
maxThreadsPerBlock >= 1024
activation dtype == weight dtype
dtype 是 F16 或 BF16
x/y/w 指针 8-byte 对齐
3D shape 的 batch/head stride 可被 4 个元素整除
2D shape 的 batch stride 可被 4 个元素整除
```

不满足以上条件时：

1. `dim <= 128` 走 scalar warp path
2. 其余维度走原 dynamic block path

因此 mixed dtype、非对齐 stride、`dim >= 256` 等场景均保留原路径或 scalar warp fallback。

## 3. 构建与安装

执行命令：

```bash
cd /workspace_codex/InfiniCore
xmake build infiniop-metax
xmake build infiniop && xmake install infiniop
xmake build _infinicore && xmake install _infinicore
```

结果：

- `infiniop-metax` 构建成功
- `infiniop` 共享库构建并安装成功
- `_infinicore` Python 扩展构建并安装成功

最新 `libinfiniop.so` 三处一致：

```text
build/linux/x86_64/release/libinfiniop.so
/root/.infini/lib/libinfiniop.so
python/infinicore/lib/libinfiniop.so
```

SHA-256：

```text
f2b6c7b68679bd7f6e8040ad70cf911ca9404f8ef9b491213adb8ad022c49145
```

性能基线使用修改前的本地库：

```text
0dd7fc08eabed32482c063fa5a915ba732c50aa3c8a452c0e1b358647ac959c2
```

## 4. 数值验证

执行命令：

```bash
cd /workspace_codex/InfiniCore
python test/infiniop/rms_norm.py --metax
```

结果：

```text
Test passed!
```

覆盖内容包括：

- F16 / BF16 activation
- F16 / BF16 / F32 weight
- 2D / 3D shape
- contiguous 和 strided tensor
- `dim = 32 / 64 / 96 / 128 / 2048 / 3584 / 8192`
- 3D `dim=128` 对齐 stride
- 3D `dim=128` batch stride 不被 4 整除的 fallback
- Qwen3 q_norm/k_norm shape

额外 in-place 验证通过：

```text
(128, 128)
(4, 4, 96)
(4, 4, 128)
(4096, 8, 128)
```

## 5. 性能测试

测试口径：

- 设备：MetaX C550 GPU 0
- dtype：BF16
- weight dtype：BF16
- warmup：20
- timed iterations：100
- 重复轮数：3
- 汇总值：3 轮平均值
- 计时方式：CUDA event
- 基线：修改前本地 `libinfiniop.so`
- 新版本：vectorized/scalar warp fast path

### 5.1 Qwen3 q_norm / k_norm

| 用例 | shape | 修改前 | fast path 后 | 提升 |
| --- | --- | ---: | ---: | ---: |
| q_norm | `(4096, 32, 128)` | 0.355500 ms | 0.120202 ms | 2.96x |
| k_norm | `(4096, 8, 128)` | 0.092442 ms | 0.034028 ms | 2.72x |

单轮 wall/event 对照：

| 用例 | 修改前 wall | 修改前 event | 修改后 wall | 修改后 event |
| --- | ---: | ---: | ---: | ---: |
| q_norm | 0.356429 ms | 0.354496 ms | 0.119961 ms | 0.119250 ms |
| k_norm | 0.093151 ms | 0.092378 ms | 0.034040 ms | 0.033518 ms |

wall time 与 event time 基本一致，说明收益主要来自 kernel，而不是计时口径差异。

### 5.2 dim sweep

| 用例 | shape | 修改前 | fast path 后 | 提升 |
| --- | --- | ---: | ---: | ---: |
| dim32 | `(4096, 32, 32)` | 0.177612 ms | 0.086445 ms | 2.05x |
| dim64 | `(4096, 32, 64)` | 0.177852 ms | 0.120824 ms | 1.47x |
| dim96 | `(4096, 32, 96)` | 0.355389 ms | 0.177774 ms | 2.00x |
| dim128 | `(4096, 32, 128)` | 0.356011 ms | 0.120242 ms | 2.96x |
| dim256 | `(2048, 32, 256)` | 0.359423 ms | 0.359431 ms | 1.00x |

`dim=256` 走原 dynamic block fallback，耗时基本不变，说明未引入回归。

## 6. 分析

C550 的主要收益来自 `dim=128` 的 4 元素向量化访存：

```text
scalar path: 每 lane 多次 2-byte 标量访问
vector path: 每 lane 一次 8-byte 向量访问
```

同时 vector path 避免了 block reduce、shared memory 和 `__syncthreads`。对于 Qwen3 的 `head_dim=128`，q_norm 有效读写量约 64 MiB：

```text
修改前：约 189 GB/s 有效带宽
修改后：约 558 GB/s 有效带宽
```

`dim=32/64/96` 走 scalar warp path，收益来自减少 block 级调度和同步开销。`dim=256` 不启用 fast path，保持原 dynamic block 行为。

## 7. 历史数据处理

旧的 2026-11-26 dynamic-block 记录已从本目录删除。该记录中的 q_norm `0.006742 ms` 在当前 C550 环境不可复现，且对应的有效带宽不合理，因此本次分析不复用该数据。当前基线为同机、同调用路径、同 dtype、同 shape 下修改前本地库的实测结果。

## 8. 文件

```text
infinicore-metax-rmsnorm-fast-path-20261203.patch
metax-c550-rmsnorm-fast-path-20261203.csv
metax-c550-rmsnorm-fast-path-20261203.md
SHA256SUMS
```
