# Qwen3-8B Prefill MLP 36 层计算 C++ 单测说明

更新日期：2026-12-03 18:38:24（Asia/Shanghai）

## 目的

`test_qwen3_8b_mlp_prefill.py` 用于测试 Qwen3-8B prefill MLP 的 36 次前向计算：

```text
fused gate/up linear -> SwiGLU -> down linear
```

测试不加载模型权重，也不依赖 InfiniLM 的模型配置、量化、TP 通信或 workspace manager。输入、权重和输出 buffer 均由 Python 侧随机初始化或预分配；完整计算链路由 InfiniCore C++ pybind 扩展执行。

Qwen3-8B 配置为：

```text
hidden_size = 4096
intermediate_size = 12288
num_hidden_layers = 36
```

C++ 侧一次调用会循环执行 36 次 MLP。所有循环复用同一组随机权重和同一个输入，因此输出等价于单次 MLP，用于校验数值路径；性能统计的是 36 次 MLP 计算量。该测试不是带 36 组不同权重的完整顺序 decoder，也不包含 attention、RMSNorm、residual 或通信。

## 文件说明

| 文件 | 说明 |
| --- | --- |
| `test_qwen3_8b_mlp_prefill.py` | Python 测试入口，负责 case 初始化、调用、校验和 benchmark |
| `../../src/infinicore/pybind11/testing/qwen3_mlp_prefill.hpp` | C++ 计算入口和 pybind 绑定 |
| `../../src/infinicore/pybind11/testing.hpp` | test-only 绑定注册入口 |
| `../../src/infinicore/pybind11/infinicore.cc` | `_infinicore` 模块入口，接入 testing 绑定 |

## 计算边界

Python 侧职责：

1. 根据 `--num-tokens` 构造随机 hidden states。
2. 随机生成 `gate_up_weight` 和 `down_weight`。
3. 预分配 fused gate/up、intermediate 和 output buffer。
4. 将 torch tensor 包装为 InfiniCore tensor，并直接调用 `_infinicore.qwen3_8b_mlp_prefill_`。
5. 用 PyTorch reference 校验输出。
6. 执行 event 计时 benchmark，输出 JSON、CSV 和逐次 timing CSV。

C++ 侧职责：

```cpp
constexpr size_t num_hidden_layers = 36;

for (size_t layer = 0; layer < num_hidden_layers; ++layer) {
    op::linear_(gate_up_workspace, hidden_states, gate_up_weight, std::nullopt);

    auto gate = gate_up_workspace->narrow({{2, 0, intermediate_size}});
    auto up = gate_up_workspace->narrow(
        {{2, intermediate_size, intermediate_size}});

    op::swiglu_(intermediate_workspace, up, gate);

    op::linear_(output, intermediate_workspace, down_weight, std::nullopt);
}
```

`swiglu(up, gate)` 的参数顺序保持与 InfiniLM `MLP::forward` 一致，语义为 `up * silu(gate)`。Qwen3-8B MLP 不使用 bias，因此两个 linear 均不传 bias。

## Qwen3-8B 形状

| 项目 | 值 |
| --- | --- |
| hidden size | 4096 |
| intermediate size | 12288 |
| fused gate/up output size | 24576 |
| num hidden layers | 36 |
| TP | 1 |
| bias | 无 |
| 默认 dtype | `bfloat16` |

Tensor 形状：

```text
hidden_states:          [1, num_tokens, 4096]
gate_up_weight:         [24576, 4096]
down_weight:            [4096, 12288]
gate_up_workspace:      [1, num_tokens, 24576]
intermediate_workspace: [1, num_tokens, 12288]
output:                 [1, num_tokens, 4096]
```

`num_tokens` 就是 prefill token 数。测试固定 batch 维为 1，用第二维表示 flattened prefill token 数。

## 构建与安装

修改 C++ pybind 绑定后需要重建并安装 `_infinicore`：

```bash
source /.myenv.sh
cd /workspace_codex/InfiniCore
xmake build _infinicore
xmake install _infinicore
```

只修改 Python 测试脚本时不需要重新编译。

## 正确性测试

运行 BF16 默认 case：

```bash
source /.myenv.sh
cd /tmp
CUDA_VISIBLE_DEVICES=0 python \
  /workspace_codex/InfiniCore/test/infinicore/test_qwen3_8b_mlp_prefill.py \
  --num-tokens 512
```

运行 F32 case：

```bash
CUDA_VISIBLE_DEVICES=0 python \
  /workspace_codex/InfiniCore/test/infinicore/test_qwen3_8b_mlp_prefill.py \
  --num-tokens 512 \
  --dtype float32
```

Python reference 为：

```python
gate_up = torch.nn.functional.linear(hidden, gate_up_weight)
gate, up = gate_up.chunk(2, dim=-1)
intermediate = torch.nn.functional.silu(gate) * up
output = torch.nn.functional.linear(intermediate, down_weight)
```

校验项：

1. 输出 shape 必须为 `[1, num_tokens, 4096]`。
2. 输出必须全部 finite。
3. 输出必须与 reference `allclose`。
4. 打印最大绝对误差和最大绝对误差位置的相对误差。

容差：

| dtype | atol | rtol |
| --- | ---: | ---: |
| `bfloat16` | `8e-2` | `8e-2` |
| `float32` | `1e-4` | `1e-4` |

## 性能测试

运行 4096 token 的 BF16 benchmark：

```bash
CUDA_VISIBLE_DEVICES=0 python \
  /workspace_codex/InfiniCore/test/infinicore/test_qwen3_8b_mlp_prefill.py \
  --num-tokens 4096 \
  --bench \
  --warmup 1 \
  --repeats 8 \
  --csv /tmp/qwen3-8b-mlp-prefill-4096.csv \
  --timings-csv /tmp/qwen3-8b-mlp-prefill-4096-timings.csv
```

统计字段：

```text
avg_ms
min_ms
p50_ms
p95_ms
p99_ms
max_ms
tokens_per_s
tflops
```

计时使用 `torch.cuda.Event`。Python 侧会在 benchmark 前一次性完成 torch-to-InfiniCore tensor 包装，因此 timed call 不包含 tensor wrapper 创建；但 timed call 仍包含 pybind 入口调用开销，以及 C++ 36 层循环中的 108 次 kernel 调度。

FLOPS 计算：

```text
flops = num_tokens * num_hidden_layers * 6 * hidden_size * intermediate_size
      = num_tokens * 36 * 6 * 4096 * 12288
```

其中第一次 fused gate/up linear 输出 `2 * intermediate_size`，第二次 down linear 输出 `hidden_size`。

## 已验证结果

2026-12-03 18:38:24（Asia/Shanghai）在 MetaX C550 GPU 1 上验证。测试前通过 `mx-smi` 确认 GPU 1 无进程且利用率为 0%；每个 case 开始前再次确认。参数为 BF16、36 层、1 次 warmup、8 次 repeat。

### 正确性

| token 数 | allclose | max abs error | max relative error |
| ---: | --- | ---: | ---: |
| 512 | true | 0.000976562 | 0.007751938 |
| 1024 | true | 0.000976562 | 0.007575758 |
| 2048 | true | 0.000976562 | 0.006756757 |
| 4096 | true | 0.000976562 | 0.007352941 |
| 8192 | true | 0.000976562 | 0.007575758 |
| 16384 | true | 0.000976562 | 0.007462686 |

### 性能

| token 数 | avg ms | min ms | p50 ms | p95 ms | max ms | tokens/s | TFLOPS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 34.423456 | 32.665089 | 34.656256 | 34.737152 | 34.737152 | 14873.58 | 161.700 |
| 1024 | 60.976736 | 58.271233 | 61.304449 | 61.561855 | 61.561855 | 16793.29 | 182.571 |
| 2048 | 107.965409 | 104.918274 | 108.368385 | 108.589058 | 108.589058 | 18969.04 | 206.224 |
| 4096 | 207.221632 | 204.287750 | 207.634048 | 207.710983 | 207.710983 | 19766.28 | 214.892 |
| 8192 | 400.438660 | 397.154816 | 400.649612 | 401.470978 | 401.470978 | 20457.57 | 222.407 |
| 16384 | 791.740128 | 788.280090 | 792.138245 | 792.628967 | 792.628967 | 20693.66 | 224.974 |

### 稳定性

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

### 扩展性

| token 变化 | avg 时间倍数 | 理想线性倍数 |
| --- | ---: | ---: |
| 512 -> 1024 | 1.7714x | 2x |
| 1024 -> 2048 | 1.7706x | 2x |
| 2048 -> 4096 | 1.9193x | 2x |
| 4096 -> 8192 | 1.9324x | 2x |
| 8192 -> 16384 | 1.9772x | 2x |

小规模 case 的耗时增长低于 2x，说明固定调度开销仍明显。2048 之后接近线性，8192 到 16384 达到 1.9772x。吞吐从 14873.58 tokens/s 提升到 20693.66 tokens/s，总提升约 39.1%；8192 到 16384 仅再提升约 1.2%，说明大规模下已接近稳态吞吐。

## 注意事项

1. 测试不加载权重，随机权重只用于数值路径验证，不代表真实模型精度或端到端性能。
2. 该测试是 36 次同权重、非量化、TP=1 的 MLP 计算负载，不包含 residual、RMSNorm、attention 或完整 Qwen3 decoder layer。
3. 使用 `CUDA_VISIBLE_DEVICES` 选择物理 GPU，脚本内部使用 `cuda:0`。这是为了避免 Python `from_torch` 对非 0 设备索引的映射歧义。
4. 该脚本当前没有接入 `test/infinicore/run.py` 的通用 operator 自动发现，需要直接运行。
