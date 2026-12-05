# Qwen3-8B MLP 36 层 Prefill MetaX C550 测试报告

报告日期：2026-12-03 18:38:24（Asia/Shanghai）

## 测试对象

本次测试入口为 `_infinicore.qwen3_8b_mlp_prefill_`。C++ 侧使用 Qwen3-8B 配置：

```text
hidden_size = 4096
intermediate_size = 12288
num_hidden_layers = 36
```

一次调用循环执行 36 次：

```text
fused gate/up linear -> SwiGLU -> down linear
```

当前测试只随机生成一组 `gate_up_weight` 和 `down_weight`，每个循环使用同一组权重和同一个输入，输出 buffer 复用。由于 36 次计算互相独立且输入权重相同，最终输出等价于单次 MLP 输出；Python reference 仍按单次 MLP 校验。该测试衡量 36 次 MLP 计算负载，不是带 36 组不同权重的完整顺序 decoder，也不包含 attention、RMSNorm、residual 或通信。

| 项目 | 值 |
| --- | --- |
| hidden size | 4096 |
| intermediate size | 12288 |
| fused gate/up output size | 24576 |
| num hidden layers | 36 |
| TP | 1 |
| bias | 无 |
| dtype | BF16 |
| seed | 2026 |

## 环境与编译

| 项目 | 值 |
| --- | --- |
| 仓库 | `/workspace_codex/InfiniCore` |
| 分支 | `pd-v0.2.9` |
| commit | `2400c93ea8f52160fc361e3d40d27ea5532fab49` |
| GPU | MetaX C550，物理 GPU 1 |
| Python | 3.10.10 |
| PyTorch | `2.4.0+metax3.2.1.3` |

编译命令：

```bash
xmake build -P /workspace_codex/InfiniCore _infinicore
xmake install -P /workspace_codex/InfiniCore _infinicore
```

结果：

```text
build ok, spent 129.024s
install ok
```

编译只有 pybind11 API 和 xmake 规则的弃用警告，没有编译错误。

## GPU 空闲监听

脚本通过 `mx-smi` 选择 GPU，条件为进程表中没有该 GPU 的进程且利用率为 0%。本次完整有效运行选择 GPU 1。每个 token case 开始前都会重新检查 GPU 1 是否空闲，完整记录见 `results/gpu_wait.log`。

## 测试过程

复现命令：

```bash
source /.myenv.sh
cd /workspace_codex/InfiniCore
./test-qwen3-mlp-metax/run_tests.sh
```

| 参数 | 值 |
| --- | --- |
| token 数 | 512, 1024, 2048, 4096, 8192, 16384 |
| num hidden layers | 36 |
| warmup | 1 |
| repeats | 8 |
| dtype | BF16 |
| 计时方式 | `torch.cuda.Event` |

计时前，Python 已完成 torch-to-InfiniCore tensor 包装，因此 timed call 不包含 wrapper 创建；但包含 pybind 入口、C++ 36 层循环和 108 次 kernel 调度。

## 正确性结果

所有 case 均通过 `torch.allclose`，容差为 BF16 `atol=8e-2`、`rtol=8e-2`。

| token 数 | allclose | max abs error | max relative error |
| ---: | --- | ---: | ---: |
| 512 | true | 0.000976562 | 0.007751938 |
| 1024 | true | 0.000976562 | 0.007575758 |
| 2048 | true | 0.000976562 | 0.006756757 |
| 4096 | true | 0.000976562 | 0.007352941 |
| 8192 | true | 0.000976562 | 0.007575758 |
| 16384 | true | 0.000976562 | 0.007462686 |

最大绝对误差均为 0.000976562，是 BF16 最低有效位量级；最大相对误差在 0.68% 到 0.78% 之间，明显低于测试容差。

## 性能结果

每个 case 为 1 次 warmup 后的 8 次 repeat 统计，一次调用包含 36 次 MLP。

| token 数 | avg ms | min ms | p50 ms | p95 ms | max ms | tokens/s | TFLOPS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 34.423456 | 32.665089 | 34.656256 | 34.737152 | 34.737152 | 14873.58 | 161.700 |
| 1024 | 60.976736 | 58.271233 | 61.304449 | 61.561855 | 61.561855 | 16793.29 | 182.571 |
| 2048 | 107.965409 | 104.918274 | 108.368385 | 108.589058 | 108.589058 | 18969.04 | 206.224 |
| 4096 | 207.221632 | 204.287750 | 207.634048 | 207.710983 | 207.710983 | 19766.28 | 214.892 |
| 8192 | 400.438660 | 397.154816 | 400.649612 | 401.470978 | 401.470978 | 20457.57 | 222.407 |
| 16384 | 791.740128 | 788.280090 | 792.138245 | 792.628967 | 792.628967 | 20693.66 | 224.974 |

FLOPS 计算：

```text
flops = num_tokens * num_hidden_layers * 6 * 4096 * 12288
      = num_tokens * 36 * 6 * 4096 * 12288
```

`tokens/s` 表示完成 36 次 MLP 的等效 step 吞吐，不是单层 MLP 吞吐。逐次 timing 保存在 `results/timings_bf16_*.csv`，每个文件均为 8 行。

## 稳定性分析

| token 数 | stddev ms | CV | range ms | range / avg |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 0.712560 | 2.070% | 2.072063 | 6.019% |
| 1024 | 1.097580 | 1.800% | 3.290622 | 5.397% |
| 2048 | 1.236063 | 1.145% | 3.670784 | 3.400% |
| 4096 | 1.186527 | 0.573% | 3.423233 | 1.652% |
| 8192 | 1.394791 | 0.348% | 4.316162 | 1.078% |
| 16384 | 1.409465 | 0.178% | 4.348877 | 0.549% |

token 数越大，CV 越低。8192 和 16384 的 CV 分别为 0.348% 和 0.178%，结果稳定。512 的绝对 range 约 2.07 ms，在 34.42 ms 总耗时中占 6.02%，主要来自较短 case 对单次调度波动更敏感。

本脚本的 p95 和 p99 使用 nearest-rank 方法。由于 repeats 为 8，p95 取第 8 个样本，因此 p95 等于 max；p99 也等于 max。分析稳定性时应重点看 avg、p50、CV 和 range。

## 扩展性分析

| token 变化 | avg 时间倍数 | 理想线性倍数 |
| --- | ---: | ---: |
| 512 -> 1024 | 1.7714x | 2x |
| 1024 -> 2048 | 1.7706x | 2x |
| 2048 -> 4096 | 1.9193x | 2x |
| 4096 -> 8192 | 1.9324x | 2x |
| 8192 -> 16384 | 1.9772x | 2x |

小规模 case 的耗时增长低于 2x，说明固定调度开销仍明显。2048 之后接近线性，8192 到 16384 达到 1.9772x。吞吐从 14873.58 tokens/s 提升到 20693.66 tokens/s，总提升约 39.1%；8192 到 16384 仅再提升约 1.2%，说明大规模下已接近稳态吞吐。

## 结论

1. C++ 侧已按 Qwen3-8B 配置固定 `num_hidden_layers=36`，一次调用执行 36 次 MLP。
2. 编译、安装和六个规模的 BF16 测试全部成功。
3. 所有 correctness case 均通过，误差符合 BF16 精度预期。
4. 16384 tokens 时 36 次 MLP 平均耗时 791.740128 ms，吞吐 20693.66 tokens/s，算术吞吐 224.974 TFLOPS。
5. 2048 之后接近线性扩展；8192 到 16384 的时间倍数为 1.9772x。
6. 该数据是 36 次同权重 MLP 计算负载，不代表完整 Qwen3-8B 端到端推理性能。

## 结果文件

| 文件 | 内容 |
| --- | --- |
| `results/environment.log` | Git、GPU、Python、PyTorch、warmup、repeats、层数和 token 数 |
| `results/build.log` | 编译输出 |
| `results/install.log` | 安装输出 |
| `results/gpu_selection.log` | 实际选择的 GPU |
| `results/gpu_wait.log` | 选卡和每个 case 前的 `mx-smi` 监听记录 |
| `results/benchmark_summary.csv` | 六个 case 的性能汇总 |
| `results/benchmark_bf16_*.csv` | 单 case 性能汇总 |
| `results/benchmark_bf16_*.log` | 单 case correctness 和 benchmark 输出 |
| `results/timings_bf16_*.csv` | 单 case 8 次逐次 timing |

旧数据已删除，当前 `results/` 只包含本次 36 层计算的有效数据。
