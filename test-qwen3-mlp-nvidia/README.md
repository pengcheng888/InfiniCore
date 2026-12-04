# Qwen3-8B MLP 36 层 Prefill NVIDIA A100 测试分析报告

报告日期：2026-12-04（Asia/Shanghai）  
数据采集时间：2026-12-04 11:04:09 至 11:07:14（Asia/Shanghai）

## 执行摘要

本次在 NVIDIA A100-SXM4-80GB 上使用 `_infinicore.qwen3_8b_mlp_prefill_` 完成 Qwen3-8B 配置的 36 层 prefill MLP 测试。六个 token 规模的 BF16 correctness 全部通过，最大绝对误差均为 `0.000976562`，处于 BF16 最低有效位量级。

`16384` tokens 是当前最佳性能点：36 层 MLP 平均耗时 `748.011368 ms`，吞吐 `21903.41 tokens/s`，算术吞吐 `238.126 TFLOPS`。按 A100 SXM4 BF16 dense Tensor Core 峰值 `312 TFLOPS` 计算，该规模达到约 `76.3%` 峰值。

与已有数据相比，A100 在全部规模上都快于 MetaX C550，加速比为 `1.0251x` 到 `1.1122x`。与 Hygon BW1000 相比，A100 在 `512` 和 `8192` 更快，在 `1024/2048/4096/16384` 更慢。A100 没有复现 Hygon 的 `8192` shape 相关性能回退：`4096 -> 8192` 的耗时倍数为 `1.9929x`，`8192 -> 16384` 为 `1.9766x`，均接近线性。

本报告只衡量 36 次同权重、非量化、TP=1 的 isolated MLP 计算负载，不代表完整 Qwen3-8B 端到端推理性能。

## 最新三个提交

| Commit | 主题 | 内容 |
| --- | --- | --- |
| `d344f736cadd4a4718ed68502b0477a61cf0fcd9` | `hygon test qwen3-8b mlp` | 新增 `test-qwen3-mlp-hygon/` 的 Hygon BW1000 复现脚本、六个规模主测结果、`512/8192` 复测结果和分析报告。 |
| `517eeb89175ddb00de964ea9b49777051242cb49` | `metax test qwen3-8b mlp` | 新增 `test-qwen3-mlp-metax/` 的 MetaX C550 复现脚本、六个规模结果和分析报告。 |
| `0936e6f7b73783ecdb17464fa6a47c921ec3bb1f` | `test qwen3-8b mlp` | 新增 `_infinicore.qwen3_8b_mlp_prefill_` pybind 测试入口、C++ 36 层 MLP 计算逻辑、Python correctness/benchmark 脚本和使用文档。 |

三者使用同一套 generic C++/pybind 测试入口和相同 FLOPS 口径。MetaX 和 Hygon 的数据分别来自 `test-qwen3-mlp-metax/results/benchmark_summary.csv` 和 `test-qwen3-mlp-hygon/results/benchmark_summary.csv`。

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

NVIDIA 执行路径为：

```text
op::linear_ -> op::gemm_ -> infiniopGemm -> cublasLtMatmul
```

BF16 两个 linear 都使用 cuBLASLt；SwiGLU 为独立 kernel。因此一次 timed call 包含 36 层、每层 2 次 GEMM 和 1 次 SwiGLU，共 108 次 kernel 调度，不使用 CUDA Graph。

当前测试随机生成一组 `gate_up_weight` 和 `down_weight`，36 层循环使用同一组权重和同一个输入，输出 buffer 复用。Python reference 仍按单次 MLP 校验。该测试衡量的是 36 次 MLP 计算负载，不包含 attention、RMSNorm、residual 或通信。

## 环境与参数

| 项目 | 值 |
| --- | --- |
| 仓库 | `/workspace_40/InfiniCore` |
| 分支 | `pd-v0.2.9` |
| commit | `d344f736cadd4a4718ed68502b0477a61cf0fcd9` |
| 平台 | NVIDIA A100-SXM4-80GB |
| GPU | 物理 GPU 0，测试 `cuda:0` |
| 驱动 | `535.161.08` |
| CUDA | `13.0` |
| Python | `3.12.3` |
| PyTorch | `2.13.0+cu130` |
| dtype | BF16 |
| token 数 | 512, 1024, 2048, 4096, 8192, 16384 |
| warmup | 1 |
| repeats | 8 |
| 复测 | 512 和 4096，warmup=2，repeats=20 |
| 计时方式 | `torch.cuda.Event` |
| TP | 1 |
| bias | 无 |
| seed | 2026 |

本次运行没有设置 `CUDA_VISIBLE_DEVICES`，也没有修改 `PYTHONPATH` 或 `LD_LIBRARY_PATH`。构建时发现 shell 继承了过期的 `CUTLASS_HOME=/workspace/workspace_test/InfiniCore/third_party/cutlass/`，导致第一次完整重建在 `int8_gemm_kernel.cuh` 找不到 `cutlass/cutlass.h`。当前仓库内 `third_party/cutlass/include/cutlass/cutlass.h` 实际存在，`run_tests.sh` 对 xmake 命令临时移除 `CUTLASS_HOME/CUTLASS_ROOT/CUTLASS_PATH`，让构建使用 `/workspace_40/InfiniCore/third_party/cutlass`。该处理只作用于单条命令，没有修改用户环境。

每个 case 开始前，脚本检查 GPU 0 的显存和利用率，并记录完整 `nvidia-smi` 状态。测试只使用 GPU 0；期间其他 GPU 上出现的无关进程不影响本次数据。

## 正确性结果

BF16 校验容差为 `atol=8e-2、rtol=8e-2`。所有 case 均通过 `torch.allclose`。

| token 数 | allclose | max abs error | max relative error |
| ---: | --- | ---: | ---: |
| 512 | true | 0.000976562 | 0.007751938 |
| 1024 | true | 0.000976562 | 0.007575758 |
| 2048 | true | 0.000976562 | 0.006756757 |
| 4096 | true | 0.000976562 | 0.007352941 |
| 8192 | true | 0.000976562 | 0.007518797 |
| 16384 | true | 0.000976562 | 0.007462686 |

最大绝对误差稳定在 BF16 最低有效位量级，最大相对误差约为 `0.68%` 到 `0.78%`，明显低于测试容差。

## 主测性能

| token 数 | avg ms | min ms | p50 ms | p95 ms | max ms | tokens/s | TFLOPS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 30.951720 | 28.199648 | 31.060319 | 33.662529 | 33.662529 | 16541.89 | 179.837 |
| 1024 | 59.484944 | 55.926464 | 56.463552 | 64.906723 | 64.906723 | 17214.44 | 187.149 |
| 2048 | 100.167752 | 99.870338 | 99.873886 | 101.774979 | 101.774979 | 20445.70 | 222.278 |
| 4096 | 189.888000 | 188.565475 | 188.769379 | 193.278458 | 193.278458 | 21570.61 | 234.508 |
| 8192 | 378.435802 | 376.750641 | 377.999207 | 381.185547 | 381.185547 | 21647.00 | 235.338 |
| 16384 | 748.011368 | 746.085022 | 748.020172 | 749.085693 | 749.085693 | 21903.41 | 238.126 |

FLOPS 计算公式为：

```text
flops = num_tokens * num_hidden_layers * 6 * hidden_size * intermediate_size
      = num_tokens * 36 * 6 * 4096 * 12288
```

`tokens/s` 表示完成 36 次 MLP 的等效 step 吞吐，不是单层 MLP 吞吐。

## 稳定性

| token 数 | stddev ms | CV | range ms | range / avg |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 2.741850 | 8.858% | 5.462881 | 17.650% |
| 1024 | 4.365385 | 7.339% | 8.980259 | 15.097% |
| 2048 | 0.668890 | 0.668% | 1.904641 | 1.901% |
| 4096 | 2.098922 | 1.105% | 4.712983 | 2.482% |
| 8192 | 1.711258 | 0.452% | 4.434906 | 1.172% |
| 16384 | 1.043919 | 0.140% | 3.000671 | 0.401% |

`512` 和 `1024` 的 CV 偏高，但不是随机噪声：逐次 timing 呈明显两段。`512` 的前 4 次约 `33.5-33.7 ms`，之后稳定在约 `28.2 ms`；`1024` 的前 3 次约 `64.5-64.9 ms`，之后稳定在约 `56 ms`。`warmup=2` 后 `512` 仍有相同模式，说明这是可重复的初始化、kernel/后端状态或硬件状态变化，不是单次异常。

`512` 和 `4096` 使用 `warmup=2、repeats=20` 复测：

| token 数 | 主测 avg ms | 复测 avg ms | 变化 | 复测 p50 ms | 复测 CV |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 30.951720 | 29.417013 | -4.956% | 28.223936 | 7.457% |
| 4096 | 189.888000 | 190.936748 | +0.552% | 190.580681 | 0.633% |

为了与 MetaX/Hygon 已有报告保持相同统计口径，平台对比使用主测 `warmup=1、repeats=8` 的平均值，而不是挑选后半段 steady-state 数据。

## 扩展性

| token 变化 | 实际耗时倍数 | 理想线性倍数 |
| --- | ---: | ---: |
| 512 -> 1024 | 1.9219x | 2x |
| 1024 -> 2048 | 1.6839x | 2x |
| 2048 -> 4096 | 1.8957x | 2x |
| 4096 -> 8192 | 1.9929x | 2x |
| 8192 -> 16384 | 1.9766x | 2x |

`4096` 之后扩展性接近线性。`8192` 没有出现 Hygon 报告中的明显 shape 回退，`8192 -> 16384` 也保持 `1.9766x`。`1024 -> 2048` 的 `1.6839x` 主要受 `1024` 前几次高耗时影响；即使按 `1024` 的 p50 计算，扩展倍数仍约为 `1.77x`，小规模仍处于效率爬升区间。

## 三平台对比

下表使用三个平台的主测结果，均为 BF16、TP=1、36 层、`warmup=1、repeats=8`。`A100 / MetaX speed` 和 `A100 / Hygon speed` 表示 A100 的等效吞吐加速比，大于 1 表示 A100 更快。

| token 数 | A100 ms | MetaX ms | Hygon ms | A100 / MetaX | A100 / Hygon | A100 TFLOPS | MetaX TFLOPS | Hygon TFLOPS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 30.951720 | 34.423456 | 40.429628 | 1.1122x | 1.3062x | 179.837 | 161.700 | 137.678 |
| 1024 | 59.484944 | 60.976736 | 43.345961 | 1.0251x | 0.7287x | 187.149 | 182.571 | 256.830 |
| 2048 | 100.167752 | 107.965409 | 85.368100 | 1.0778x | 0.8523x | 222.278 | 206.224 | 260.813 |
| 4096 | 189.888000 | 207.221632 | 169.462803 | 1.0913x | 0.8924x | 234.508 | 214.892 | 262.773 |
| 8192 | 378.435802 | 400.438660 | 437.777817 | 1.0581x | 1.1568x | 235.338 | 222.407 | 203.438 |
| 16384 | 748.011368 | 791.740128 | 632.772766 | 1.0585x | 0.8459x | 238.126 | 224.974 | 281.493 |

结论分三段：

1. A100 相对 MetaX 在所有规模都快 `2.5%` 到 `11.2%`。
2. A100 相对 Hygon 在 `512` 快 `30.6%`，在 `8192` 快 `15.7%`；后者对应 Hygon 自身的 `8192` shape 回退。
3. 在 `1024/2048/4096/16384`，A100 分别慢 `27.1%`、`14.8%`、`10.8%`、`15.4%`。Hygon `16384` 达到 `281.493 TFLOPS`，A100 为 `238.126 TFLOPS`。

## 分析与结论

1. NVIDIA A100 上 Qwen3-8B MLP 测试编译、安装、correctness 和性能测试全部成功。
2. `16384` tokens 是最佳吞吐点，达到 `21903.41 tokens/s` 和 `238.126 TFLOPS`，约为 A100 BF16 dense 峰值的 `76.3%`。
3. A100 的 `8192` 表现正常，`4096 -> 8192` 为 `1.9929x`，没有 Hygon 上 `2.5833x` 的 shape 相关回退。
4. 小规模 `512/1024` 存在可重复的前几次高耗时，导致平均时间高于 steady-state。由于已有平台报告采用相同平均口径，本报告不替换数据；如需专门比较 steady-state，应提高 warmup、丢弃前几次 repeat 或锁定时钟。
5. 大规模 A100 低于 Hygon 的主要嫌疑是 BF16 GEMM kernel/heuristic 选择和 108 次非 graph 化 kernel 调度。当前 NVIDIA GEMM 使用 `cublasLtMatmul` 且未显式传算法，后续可用 `nsys`/`ncu` 查看 kernel 名称、tile、占用率和 L2/HBM 指标，再对比 cuBLASLt heuristic 返回的候选算法。
6. 更长期的优化方向包括：为固定 Qwen3 MLP shape 建立算法选择缓存，评估 gate/up GEMM 与 SwiGLU 融合，以及用 CUDA Graph 降低 36 层循环的调度开销。
7. 本报告是 isolated MLP 计算负载，不能直接外推为完整 Qwen3-8B 端到端推理性能。

## 结果文件

| 文件 | 内容 |
| --- | --- |
| `run_tests.sh` | NVIDIA 构建安装、六个主测规模和两个复测规模的完整复现脚本 |
| `results/environment.log` | commit、GPU、Python、PyTorch、CUDA、warmup、repeats 和 token 数 |
| `results/benchmark_summary.csv` | 六个主测规模汇总 |
| `results/benchmark_bf16_*.csv` | 单 case 主测汇总 |
| `results/timings_bf16_*.csv` | 主测逐次 timing |
| `results/recheck_benchmark_bf16_*.csv` | `512/4096` 复测汇总 |
| `results/recheck_timings_bf16_*.csv` | `512/4096` 复测逐次 timing |
