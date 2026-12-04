# Qwen3-8B MLP 36 层 Prefill Hygon BW1000 测试分析报告

报告日期：2026-12-04（Asia/Shanghai）  
数据采集时间：2026-12-03 19:12:50

## 执行摘要

本次使用 `_infinicore.qwen3_8b_mlp_prefill_` 在 Hygon BW1000 上完成 Qwen3-8B 配置的 36 层 prefill MLP 测试。六个 token 规模的全部 correctness case 通过，BF16 最大绝对误差均为 `0.000976562`，处于 BF16 最低有效位量级。

`16384` tokens 是当前最佳性能点：36 层 MLP 平均耗时 `632.772766 ms`，吞吐 `25892.39 tokens/s`，算术吞吐 `281.493 TFLOPS`。与同测试的 MetaX C550 数据相比，Hygon 在 `1024/2048/4096/16384` 更快；`512` 和 `8192` 更慢。其中 `8192` 的性能回退经 `warmup=2、repeats=20` 复测后仍然存在，两次平均耗时只差 `-0.0026%`，应按稳定的 shape 相关问题处理，而不是测量噪声。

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

当前测试随机生成一组 `gate_up_weight` 和 `down_weight`，36 层循环使用同一组权重和输入，输出 buffer 复用。因此它衡量 36 次 MLP 计算负载，不是包含 36 组不同权重、attention、RMSNorm、residual 或通信的完整 decoder 推理。Python reference 仍按单次 MLP 校验。

## 环境与测试参数

| 项目 | 值 |
| --- | --- |
| 仓库 | `/workspace_v0.2.9/InfiniCore` |
| 分支 | `pd-v0.2.9` |
| commit | `517eeb89175ddb00de964ea9b49777051242cb49` |
| 平台 | Hygon BW1000 / `gfx936` |
| GPU index | 2，通过 `CUDA_VISIBLE_DEVICES` 选择 |
| Python | 3.10.12 |
| PyTorch | 2.9.0 |
| HIP | 6.3.26113 |
| dtype | BF16 |
| token 数 | 512, 1024, 2048, 4096, 8192, 16384 |
| warmup | 1 |
| repeats | 8 |
| 计时方式 | `torch.cuda.Event` |
| TP | 1 |
| bias | 无 |
| seed | 2026 |

## 复现命令

以下命令在 `wangpengcheng` 容器内执行。自动脚本默认使用 GPU 2；如需换卡，设置 `HYGON_GPU_ID`。

编译和安装：

```bash
source ~/.bashrc
source /.myenv.sh
export XMAKE_ROOT=y
cd /workspace_v0.2.9/InfiniCore
xmake build -y infinicore_cpp_api
xmake install -y infinicore_cpp_api
xmake build -y _infinicore
xmake install -y _infinicore
```

完整复现六个规模和两个异常点复测：

```bash
source ~/.bashrc
source /.myenv.sh
cd /workspace_v0.2.9/InfiniCore
./test-qwen3-mlp-hygon/run_tests.sh
```

脚本会重建 `test-qwen3-mlp-hygon/results/`。如只复跑 `8192` 单个规模，使用：

```bash
source ~/.bashrc
source /.myenv.sh
cd /workspace_v0.2.9/InfiniCore
export PYTHONPATH=$PWD/python
export LD_LIBRARY_PATH=$HOME/.infini/lib:$PWD/python/infinicore/lib:/opt/dtk/lib:/usr/local/lib/python3.10/dist-packages/torch/lib:$LD_LIBRARY_PATH
CUDA_VISIBLE_DEVICES=2 python3 test/infinicore/test_qwen3_8b_mlp_prefill.py \
  --num-tokens 8192 \
  --dtype bfloat16 \
  --bench \
  --warmup 1 \
  --repeats 8 \
  --csv test-qwen3-mlp-hygon/results/benchmark_bf16_8192.csv \
  --timings-csv test-qwen3-mlp-hygon/results/timings_bf16_8192.csv
```

`512` 和 `8192` 的 20 次复测命令与主测试相同，仅将输出路径中的 `benchmark_` 和 `timings_` 改为 `recheck_benchmark_` 和 `recheck_timings_`，并使用 `--warmup 2 --repeats 20`。

Python 侧已完成 torch tensor 到 InfiniCore tensor 的包装，计时调用不包含 wrapper 创建；但包含 pybind 入口、C++ 36 层循环和 108 次 kernel 调度。

FLOPS 计算公式为：

```text
flops = num_tokens * num_hidden_layers * 6 * hidden_size * intermediate_size
      = num_tokens * 36 * 6 * 4096 * 12288
```

## 正确性结果

BF16 校验容差为 `atol=8e-2、rtol=8e-2`。所有 case 均通过 `torch.allclose`。

| token 数 | allclose | max abs error | max relative error |
| ---: | --- | ---: | ---: |
| 512 | true | 0.000976562 | 0.007751938 |
| 1024 | true | 0.000976562 | 0.007575758 |
| 2048 | true | 0.000976562 | 0.007042253 |
| 4096 | true | 0.000976562 | 0.007352941 |
| 8192 | true | 0.000976562 | 0.007575758 |
| 16384 | true | 0.000976562 | 0.007462686 |

最大绝对误差稳定在 BF16 最低有效位量级，最大相对误差约为 `0.70%` 到 `0.78%`，远低于测试容差。

## 性能结果

| token 数 | avg ms | min ms | p50 ms | p95 ms | max ms | tokens/s | TFLOPS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 40.429628 | 40.011330 | 40.542208 | 40.710690 | 40.710690 | 12663.98 | 137.678 |
| 1024 | 43.345961 | 42.782040 | 43.425081 | 43.435959 | 43.435959 | 23623.89 | 256.830 |
| 2048 | 85.368100 | 84.815598 | 85.437279 | 85.510323 | 85.510323 | 23990.23 | 260.813 |
| 4096 | 169.462803 | 169.024963 | 169.495842 | 169.633286 | 169.633286 | 24170.50 | 262.773 |
| 8192 | 437.777817 | 437.225708 | 437.853470 | 438.075287 | 438.075287 | 18712.69 | 203.438 |
| 16384 | 632.772766 | 631.173035 | 632.807404 | 634.162354 | 634.162354 | 25892.39 | 281.493 |

`p95` 和 `p99` 使用 nearest-rank 方法。由于 repeats 为 8，`p95` 取第 8 个样本，因此表中 `p95` 等于 max；`p99` 也等于 max。稳定性分析应重点看 avg、p50、stddev、CV 和 range。

## 稳定性

| token 数 | stddev ms | CV | range ms | range / avg |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 0.269254 | 0.666% | 0.699360 | 1.730% |
| 1024 | 0.227967 | 0.526% | 0.653919 | 1.509% |
| 2048 | 0.226354 | 0.265% | 0.694725 | 0.814% |
| 4096 | 0.185449 | 0.109% | 0.608323 | 0.359% |
| 8192 | 0.260347 | 0.059% | 0.849579 | 0.194% |
| 16384 | 0.918248 | 0.145% | 2.989319 | 0.472% |

所有 case 的 CV 不超过 `0.666%`，原始计时结果稳定。`512` 和 `8192` 又用 `warmup=2、repeats=20` 复测：

| token 数 | 首测 avg ms | 复测 avg ms | 变化 |
| ---: | ---: | ---: | ---: |
| 512 | 40.429628 | 40.496192 | +0.1646% |
| 8192 | 437.777817 | 437.766232 | -0.0026% |

复测确认两个异常点都可重复。`8192` 尤其稳定，说明该性能回退不是单次调度或环境波动造成的。

## 扩展性

| token 变化 | 实际耗时倍数 | 理想线性倍数 |
| --- | ---: | ---: |
| 512 -> 1024 | 1.0721x | 2x |
| 1024 -> 2048 | 1.9695x | 2x |
| 2048 -> 4096 | 1.9851x | 2x |
| 4096 -> 8192 | 2.5833x | 2x |
| 8192 -> 16384 | 1.4454x | 2x |

`512 -> 1024` 的计算量翻倍后耗时只增加 `7.21%`，说明小规模下固定调度开销、kernel 启动和 GEMM shape 效率对总时间影响明显。`1024 -> 2048` 和 `2048 -> 4096` 接近线性。

`4096 -> 8192` 明显偏离线性。若按 `2048 -> 4096` 的扩展趋势估算，`8192` 约应在 `336 ms` 量级；实际为 `437.777817 ms`。`4096` 的单 token 时间约为 `41.37 us`，而 `8192` 增大到约 `53.44 us`，高约 `29.2%`。随后 `8192 -> 16384` 只用了 `1.4454x` 时间，说明 `16384` 命中了更高效的 GEMM/kernel 选择。

因此，当前最重要的 Hygon MLP 优化点是 `8192` token 的 GEMM 路径；`512` 的固定开销是次优先级。应使用 rocprof/hipBLASLt 或 DTK 提供的 profiler 抓取 `4096/8192/16384` 的 gate_up 和 down GEMM kernel 名称、占用率、wavefront 数和显存访问指标，比较后端 kernel 选择。短期可验证 padding、transposed/prepacked weight、不同 GEMM backend 或不同 tile/split-k 配置；中期可评估 gate_up GEMM 与 SwiGLU 的融合，减少中间写读。

## MetaX C550 对比

两平台使用同一 generic C++/pybind 测试和相同 FLOPS 口径。MetaX 数据来自 `test-qwen3-mlp-metax/results/benchmark_summary.csv`。

| token 数 | Hygon avg ms | MetaX avg ms | Hygon / MetaX 时间 | Hygon 加速比 | Hygon TFLOPS | MetaX TFLOPS | TFLOPS 比值 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 40.429628 | 34.423456 | 1.1745x | 0.8514x | 137.678 | 161.700 | 0.8514x |
| 1024 | 43.345961 | 60.976736 | 0.7109x | 1.4067x | 256.830 | 182.571 | 1.4067x |
| 2048 | 85.368100 | 107.965409 | 0.7907x | 1.2647x | 260.813 | 206.224 | 1.2647x |
| 4096 | 169.462803 | 207.221632 | 0.8178x | 1.2228x | 262.773 | 214.892 | 1.2228x |
| 8192 | 437.777817 | 400.438660 | 1.0932x | 0.9147x | 203.438 | 222.407 | 0.9147x |
| 16384 | 632.772766 | 791.740128 | 0.7992x | 1.2512x | 281.493 | 224.974 | 1.2512x |

结果分三段：

1. `512`：Hygon 慢约 `17.5%`，主要需要排查小 batch GEMM 和固定调度开销。
2. `1024/2048/4096/16384`：Hygon 分别快约 `40.7%`、`26.5%`、`22.3%`、`25.1%`，当前形态整体有利。
3. `8192`：Hygon 慢约 `9.3%`，且复测稳定，是和该平台扩展性异常一致的优化目标。

## 结论

1. Hygon BW1000 上 Qwen3-8B 36 层 prefill MLP 编译、安装、运行和正确性测试全部成功。
2. `16384` tokens 是当前最大规模和最佳吞吐点，达到 `281.493 TFLOPS`。
3. `1024/2048/4096/16384` 相对 MetaX C550 有明确性能优势。
4. `8192` 存在可复现的 shape 相关性能回退，应优先做 GEMM kernel profiling 和后端选择优化。
5. `512` 的算术吞吐较低，属于小规模固定开销敏感区间，可作为第二优先级优化。
6. 本报告只反映 isolated MLP 计算负载，不代表完整 Qwen3-8B 端到端推理性能。

## 结果文件

| 文件 | 内容 |
| --- | --- |
| `run_tests.sh` | Hygon 编译、安装、六个主测试和两个异常点复测脚本 |
| `results/environment.log` | Git、GPU、Python、PyTorch、HIP、warmup、repeats、层数和 token 数 |
| `results/benchmark_summary.csv` | 六个 case 的性能汇总 |
| `results/benchmark_bf16_*.csv` | 单 case 性能汇总 |
| `results/benchmark_bf16_*.log` | 单 case correctness 和 benchmark 输出 |
| `results/timings_bf16_*.csv` | 主测试 8 次逐次 timing |
| `results/recheck_benchmark_bf16_512.csv` | `512` token 20 次复测汇总 |
| `results/recheck_benchmark_bf16_8192.csv` | `8192` token 20 次复测汇总 |
| `results/recheck_timings_bf16_*.csv` | 异常点 20 次逐次复测 timing |
