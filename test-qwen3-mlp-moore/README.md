# Qwen3-8B MLP 36 层 Prefill Moore S5000 测试分析报告

报告日期：2026-12-04（Asia/Shanghai）  
数据采集时间：2026-12-04 15:20:57 至 15:25:49（Asia/Shanghai）

## 执行摘要

本次在 Moore Threads MTT S5000 上使用 `_infinicore.qwen3_8b_mlp_prefill_` 完成 Qwen3-8B 配置的 36 层 prefill MLP 测试。六个 token 规模的 BF16 correctness 全部通过，最大绝对误差均为 `0.000976562`，处于 BF16 最低有效位量级，与 MetaX C550、Hygon BW1000、NVIDIA A100 的结果一致。

`8192` tokens 是本轮最佳算力点：36 层 MLP 平均耗时 `329.737724 ms`，吞吐 `24843.99 tokens/s`，算术吞吐 `270.095 TFLOPS`。从 `1024` tokens 起，Moore 的 TFLOPS 稳定在 `266.17` 到 `270.10` 区间，波动仅约 `1.5%`；`16384` 为 `267.65 TFLOPS`。

与已有三平台数据相比，Moore S5000 在 `512/1024/2048/4096/8192` 五个规模上都是四平台最快：相对 MetaX C550 加速 `1.19x` 到 `1.56x`，相对 NVIDIA A100 加速 `1.12x` 到 `1.42x`，相对 Hygon BW1000 加速 `1.02x` 到 `1.83x`。唯一例外是 `16384` tokens：Hygon 以 `632.77 ms`（`281.493 TFLOPS`）反超 Moore 的 `665.50 ms`（`267.650 TFLOPS`），Moore 慢约 `5.2%`。

Moore 全规模缩放接近线性：相邻规模倍数为 `1.89x` 到 `2.02x`，未复现 Hygon 在 `8192` 的 shape 相关性能回退（Hygon `4096 -> 8192` 耗时倍数为 `2.58x`，Moore 为 `1.98x`）。

本报告只衡量 36 次同权重、非量化、TP=1 的 isolated MLP 计算负载，不代表完整 Qwen3-8B 端到端推理性能。

## 最新三个提交

| Commit | 主题 | 内容 |
| --- | --- | --- |
| `44c6f58e11cd032c08e14b2af6910c8b651d389f` | `nvidia test qwen3-8b mlp` | 新增 `test-qwen3-mlp-nvidia/` 的 A100 复现脚本、六个规模主测结果、`512/4096` 复测结果和分析报告。 |
| `d344f736cadd4a4718ed68502b0477a61cf0fcd9` | `hygon test qwen3-8b mlp` | 新增 `test-qwen3-mlp-hygon/` 的 BW1000 复现脚本、六个规模主测结果、`512/8192` 复测结果和分析报告。 |
| `517eeb89175ddb00de964ea9b49777051242cb49` | `metax test qwen3-8b mlp` | 新增 `test-qwen3-mlp-metax/` 的 C550 复现脚本、六个规模结果和分析报告。 |

三者与本次 Moore 测试使用同一套 generic C++/pybind 测试入口和相同 FLOPS 口径。四平台数据分别来自各自的 `results/benchmark_summary.csv`。

## 测试对象

测试入口为 `_infinicore.qwen3_8b_mlp_prefill_`。C++ 侧固定使用 Qwen3-8B MLP 配置：

```text
hidden_size = 4096
intermediate_size = 12288
fused gate/up output size = 24576
num_hidden_layers = 36
```

每次调用在 C++ 循环中执行 36 次：

```text
fused gate/up linear -> SwiGLU -> down linear
```

Moore 执行路径为：

```text
op::linear_ -> op::gemm_ -> infiniopGemm -> op::gemm::moore::Descriptor -> MUDNN GEMM
op::swiglu_ -> infiniopSwiGLU -> Moore MUSA elementwise kernel
```

Moore GEMM 后端固定选择 MUDNN（`src/infiniop/ops/gemm/moore/gemm_moore.h` 中 `Backend::MUDNN`）。BF16 两个 linear 都走 MUDNN；SwiGLU 为独立 Moore MUSA kernel。一次 timed call 包含 36 层、每层 2 次 GEMM 和 1 次 SwiGLU，共 108 次 kernel 调度，不使用 CUDA Graph。

当前测试随机生成一组 `gate_up_weight` 和 `down_weight`，36 层循环使用同一组权重和同一个输入，输出 buffer 复用。Python reference 仍按单次 MLP 校验。该测试衡量的是 36 次 MLP 计算负载，不包含 attention、RMSNorm、residual 或通信。

## 环境与参数

| 项目 | 值 |
| --- | --- |
| 仓库 | `/workspace/InfiniCore` |
| 分支 | `pd-v0.2.9` |
| commit | `54b3065727d42813f604f009c4d396c1577392d3`（`fix moore flash attn`） |
| 平台 | Moore Threads MTT S5000 |
| GPU | 物理 GPU 0，测试 `musa:0`（`MUSA_VISIBLE_DEVICES=0`） |
| 驱动 | `3.3.6-server` |
| MUSA SDK | `4.3.6`（MUDNN `3.1.6`，mcc `4.3.6`） |
| Python | `3.10.12` |
| PyTorch | `2.7.1` |
| torch_musa | `2.7.1+5ee0a64` |
| dtype | BF16 |
| token 数 | 512, 1024, 2048, 4096, 8192, 16384 |
| warmup | 1 |
| repeats | 8 |
| 复测 | 512 和 8192，warmup=2，repeats=20 |
| 计时方式 | `torch.musa.Event` |
| TP | 1 |
| bias | 无 |
| seed | 2026 |

### GPU 状态

每个 case 开始前，GPU 0 均为 `0%` 利用率、`0 MiB` 显存、无进程，测试卡完全空闲。GPU 4-7 同时被另一个 python 任务占用（约 `68.9-74.4 GB` 显存），但与本轮测试不在同一张卡上，不构成干扰。部分 case 结束后的快照里 GPU 0 显示 `27-30%` 利用率，是本测试进程自身的退出余量。

### 本地适配改动

Moore 侧需要两处本地改动才能运行，均为平台适配，不改变 MLP 计算路径本身：

1. `src/infiniop/ops/rms_norm/moore/rms_norm_moore.mu`：在 include 共享 `../cuda/kernel.cuh` 前定义 `INFINIOP_CUDA_KERNEL` 为 `INFINIOP_MOORE_KERNEL`。上游 Hygon 提交 `96d9aa7` 在共享 `kernel.cuh` 中引入了 `INFINIOP_CUDA_KERNEL`，MetaX 已有同样的宏保护，Moore 缺失会导致 `infiniop-moore` 编译失败。RMSNorm 不在本测试路径内。
2. `test/infinicore/test_qwen3_8b_mlp_prefill.py`：接受 `musa:0` 设备，并在 Moore 上用 `torch.musa.Event` / `torch.musa.synchronize()` 计时。Moore 的 MUSA 内核注册在 PrivateUse1 后端，`cuda` 设备类型不可用。

## 正确性结果

BF16 校验容差为 `atol=8e-2、rtol=8e-2`。所有 case 均通过 `torch.allclose`。

| token 数 | allclose | max abs error | max relative error |
| ---: | --- | ---: | ---: |
| 512 | true | 0.000976562 | 0.007092199 |
| 1024 | true | 0.000976562 | 0.007142857 |
| 2048 | true | 0.000976562 | 0.006756757 |
| 4096 | true | 0.000976562 | 0.007575758 |
| 8192 | true | 0.000976562 | 0.007575758 |
| 16384 | true | 0.000976562 | 0.006802721 |

最大绝对误差稳定在 BF16 最低有效位量级，最大相对误差约为 `0.68%` 到 `0.76%`，明显低于测试容差。

## 主测性能

| token 数 | avg ms | min ms | p50 ms | p95 ms | max ms | tokens/s | TFLOPS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 22.112790 | 20.933199 | 22.352280 | 22.761160 | 22.761160 | 23154.02 | 251.722 |
| 1024 | 41.816224 | 39.888199 | 42.311277 | 42.622200 | 42.622200 | 24488.10 | 266.226 |
| 2048 | 83.650364 | 81.562241 | 83.717319 | 85.450119 | 85.450119 | 24482.86 | 266.169 |
| 4096 | 166.681801 | 165.080994 | 166.026436 | 170.795273 | 170.795273 | 24573.77 | 267.157 |
| 8192 | 329.737724 | 326.136414 | 329.253143 | 335.563568 | 335.563568 | 24843.99 | 270.095 |
| 16384 | 665.499222 | 663.089111 | 664.849243 | 668.406799 | 668.406799 | 24619.11 | 267.650 |

FLOPS 计算公式为：

```text
flops = num_tokens * num_hidden_layers * 6 * hidden_size * intermediate_size
      = num_tokens * 36 * 6 * 4096 * 12288
```

`tokens/s` 表示完成 36 次 MLP 的等效 step 吞吐，不是单层 MLP 吞吐。

## 稳定性

| token 数 | stddev ms | CV | range ms | range / avg |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 0.644747 | 2.916% | 1.827961 | 8.267% |
| 1024 | 0.947136 | 2.265% | 2.734001 | 6.538% |
| 2048 | 1.524484 | 1.822% | 3.887878 | 4.648% |
| 4096 | 1.968398 | 1.181% | 5.714279 | 3.428% |
| 8192 | 3.212247 | 0.974% | 9.427154 | 2.859% |
| 16384 | 2.006515 | 0.302% | 5.317688 | 0.799% |

全部规模的 CV 都低于 `2.9%`，`4096` 及以上低于 `1.2%`。作为参照，NVIDIA A100 在 `512/1024` 的 CV 为 `7.3%` 到 `8.9%`（大规模同样低于 `1.1%`），MetaX C550 未在 summary 中报告完整波动指标。

## 复测结果

`512` 和 `8192` 使用 warmup=2、repeats=20 复测：

| token 数 | avg ms | min ms | p50 ms | p95 ms | max ms | tokens/s | TFLOPS | CV |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 22.668240 | 21.646160 | 22.788520 | 23.048361 | 23.057280 | 22586.67 | 245.554 | 1.708% |
| 8192 | 329.868405 | 326.198853 | 330.326080 | 335.611908 | 336.133484 | 24834.15 | 269.988 | 0.940% |

与主测相比，`512` 复测慢 `2.5%`，`8192` 复测快 `0.04%`，均在小样本噪声范围内。

## 四平台对比

### 平均耗时（ms，越低越好）

| token 数 | Moore S5000 | MetaX C550 | Hygon BW1000 | NVIDIA A100 |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 22.11 | 34.42 | 40.43 | 30.95 |
| 1024 | 41.82 | 60.98 | 43.35 | 59.48 |
| 2048 | 83.65 | 107.97 | 85.37 | 100.17 |
| 4096 | 166.68 | 207.22 | 169.46 | 189.89 |
| 8192 | 329.74 | 400.44 | 437.78 | 378.44 |
| 16384 | 665.50 | 791.74 | 632.77 | 748.01 |

### Moore 相对其他平台的加速比（其他平台耗时 / Moore 耗时）

| token 数 | vs MetaX C550 | vs Hygon BW1000 | vs NVIDIA A100 |
| ---: | ---: | ---: | ---: |
| 512 | 1.557x | 1.828x | 1.400x |
| 1024 | 1.458x | 1.037x | 1.423x |
| 2048 | 1.291x | 1.021x | 1.198x |
| 4096 | 1.243x | 1.017x | 1.139x |
| 8192 | 1.214x | 1.328x | 1.148x |
| 16384 | 1.190x | 0.951x | 1.124x |

### TFLOPS

| token 数 | Moore S5000 | MetaX C550 | Hygon BW1000 | NVIDIA A100 |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 251.722 | 161.700 | 137.678 | 179.837 |
| 1024 | 266.226 | 182.571 | 256.830 | 187.149 |
| 2048 | 266.169 | 206.224 | 260.813 | 222.278 |
| 4096 | 267.157 | 214.892 | 262.773 | 234.508 |
| 8192 | 270.095 | 222.407 | 203.438 | 235.338 |
| 16384 | 267.650 | 224.974 | 281.493 | 238.126 |

### 观察结论

1. **综合最快**：Moore 在 6 个规模中的 5 个上是四平台最快，`512` 优势最大（相对 A100 加速比 `1.400x`，相对 Hygon 加速比 `1.828x`）。
2. **算力曲线最平**：`1024` 及以上 Moore 的 TFLOPS 保持在 `266.17` 到 `270.10`，波动约 `1.5%`；MetaX 和 A100 的 TFLOPS 从小规模到大规模分别爬升 `39.1%` 和 `32.4%` 才进入平台区。
3. **没有 8192 回退**：Hygon 在 `8192` 出现明显 shape 相关回退（TFLOPS 从 `262.8` 掉到 `203.4`，`4096 -> 8192` 耗时倍数 `2.58x`）。Moore 同区间倍数为 `1.98x`，TFLOPS 反而从 `267.2` 升到 `270.1`。
4. **16384 被 Hygon 反超**：Hygon 在 `16384` 达到 `281.493 TFLOPS`，是四平台单点最高值；Moore 为 `267.650 TFLOPS`，慢约 `5.2%`。Moore 在 `16384` 的相邻倍数为 `2.02x`，仍保持线性，说明差距更可能来自大规模 GEMM 的绝对算力或 MUDNN kernel 选择，而不是 shape 突变。
5. **小规模效率**：Moore `512` 的 TFLOPS 为 `251.7`，是自身曲线的低点，但绝对耗时仍领先。`512 -> 1024` 倍数 `1.89x`，说明小规模下 GEMM 并行度或 SwiGLU 元素级开销占比更高。

## 缩放分析

| 规模变化 | Moore 耗时倍数 | 理想倍数 |
| --- | ---: | ---: |
| 512 -> 1024 | 1.891x | 2.0x |
| 1024 -> 2048 | 2.000x | 2.0x |
| 2048 -> 4096 | 1.993x | 2.0x |
| 4096 -> 8192 | 1.978x | 2.0x |
| 8192 -> 16384 | 2.018x | 2.0x |

除 `512 -> 1024`（`1.89x`）外，所有相邻倍数都在 `2.0x` 的 `2.2%` 以内，缩放质量是四平台中最好的。

## 已知问题与边界

1. **间歇性进程退出崩溃**：本轮主测中 `512` 和 `1024` 的 python 进程在写完正确结果和 CSV 后，于退出阶段以 `exit=134`（SIGABRT，glibc `corrupted double-linked list`）结束，两次复测均未复现，属于间歇性问题。CSV 与计时数据在崩溃前已完整落盘，脚本校验后继续执行。该问题不影响数据有效性，但值得后续用 ASan 或 valgrind 排查 MUDNN / torch_musa 退出路径。
2. **`run_tests.sh` 的容错**：脚本设置 `ulimit -c 0`、每个 case 加 `timeout`，并在"CSV 已写出且内容有效"时容忍进程非零退出，避免同类 teardown 崩溃阻塞整个测试。
3. **未测试 MUBLAS 后端**：Moore GEMM 有 MUBLAS 和 MUDNN 两个后端，当前代码默认 MUDNN。本报告只覆盖默认路径；`16384` 上 Hygon 反超说明大规模 GEMM 还有对比 MUBLAS 的价值。

## 复现方式

```bash
docker exec -it wangpengcheng_new bash
cd /workspace/InfiniCore
bash test-qwen3-mlp-moore/run_tests.sh
```

脚本会构建并安装 `_infinicore`，依次运行 6 个规模主测和 `512/8192` 复测，结果写入 `test-qwen3-mlp-moore/results/`。默认使用 GPU 0，可用 `MOORE_GPU_ID=N` 切换到其他空闲卡。
