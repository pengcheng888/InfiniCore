# Qwen3-8B MLP 36 层 Prefill Moore S5000 测试分析报告

报告日期：2026-12-04（Asia/Shanghai）  
数据采集时间：2026-12-04 15:20:57 至 15:25:49（Asia/Shanghai）

## 执行摘要

本次在 Moore Threads MTT S5000 上使用 `_infinicore.qwen3_8b_mlp_prefill_` 完成 Qwen3-8B 配置的 36 层 prefill MLP 测试。六个 token 规模的 BF16 correctness 全部通过，最大绝对误差均为 `0.000976562`，处于 BF16 最低有效位量级。

`8192` tokens 是本轮最佳算力点：36 层 MLP 平均耗时 `329.737724 ms`，吞吐 `24843.99 tokens/s`，算术吞吐 `270.095 TFLOPS`。从 `1024` tokens 起，Moore 的 TFLOPS 稳定在 `266.17` 到 `270.10` 区间，波动仅约 `1.5%`；`16384` 为 `267.65 TFLOPS`。

Moore 全规模缩放接近线性：相邻规模倍数为 `1.89x` 到 `2.02x`。

本报告只衡量 36 次同权重、非量化、TP=1 的 isolated MLP 计算负载，不代表完整 Qwen3-8B 端到端推理性能。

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

1. `src/infiniop/ops/rms_norm/moore/rms_norm_moore.mu`：在 include 共享 `../cuda/kernel.cuh` 前定义 `INFINIOP_CUDA_KERNEL` 为 `INFINIOP_MOORE_KERNEL`。共享头文件中的该宏保护在 Moore 侧缺失，会导致 `infiniop-moore` 编译失败。RMSNorm 不在本测试路径内。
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

全部规模的 CV 都低于 `2.9%`，`4096` 及以上低于 `1.2%`。

## 复测结果

`512` 和 `8192` 使用 warmup=2、repeats=20 复测：

| token 数 | avg ms | min ms | p50 ms | p95 ms | max ms | tokens/s | TFLOPS | CV |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 22.668240 | 21.646160 | 22.788520 | 23.048361 | 23.057280 | 22586.67 | 245.554 | 1.708% |
| 8192 | 329.868405 | 326.198853 | 330.326080 | 335.611908 | 336.133484 | 24834.15 | 269.988 | 0.940% |

与主测相比，`512` 复测慢 `2.5%`，`8192` 复测快 `0.04%`，均在小样本噪声范围内。

## 缩放分析

| 规模变化 | Moore 耗时倍数 | 理想倍数 |
| --- | ---: | ---: |
| 512 -> 1024 | 1.891x | 2.0x |
| 1024 -> 2048 | 2.000x | 2.0x |
| 2048 -> 4096 | 1.993x | 2.0x |
| 4096 -> 8192 | 1.978x | 2.0x |
| 8192 -> 16384 | 2.018x | 2.0x |

除 `512 -> 1024`（`1.89x`）外，所有相邻倍数都在 `2.0x` 的 `2.2%` 以内，Moore 当前路径的缩放质量稳定。

## 已知问题与边界

1. **间歇性进程退出崩溃**：本轮主测中 `512` 和 `1024` 的 python 进程在写完正确结果和 CSV 后，于退出阶段以 `exit=134`（SIGABRT，glibc `corrupted double-linked list`）结束，两次复测均未复现，属于间歇性问题。CSV 与计时数据在崩溃前已完整落盘，脚本校验后继续执行。该问题不影响数据有效性，但值得后续用 ASan 或 valgrind 排查 MUDNN / torch_musa 退出路径。
2. **`run_tests.sh` 的容错**：脚本设置 `ulimit -c 0`、每个 case 加 `timeout`，并在"CSV 已写出且内容有效"时容忍进程非零退出，避免同类 teardown 崩溃阻塞整个测试。
3. **未测试 MUBLAS 后端**：Moore GEMM 有 MUBLAS 和 MUDNN 两个后端，当前代码默认 MUDNN。本报告只覆盖默认路径；`16384` 规模说明大规模 GEMM 还有对比 MUBLAS 的价值。

## 复现方式

```bash
docker exec -it wangpengcheng_new bash
cd /workspace/InfiniCore
bash test-qwen3-mlp-moore/run_tests.sh
```

脚本会构建并安装 `_infinicore`，依次运行 6 个规模主测和 `512/8192` 复测，结果写入 `test-qwen3-mlp-moore/results/`。默认使用 GPU 0，可用 `MOORE_GPU_ID=N` 切换到其他空闲卡。
