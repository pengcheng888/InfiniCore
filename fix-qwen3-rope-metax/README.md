# InfiniCore MetaX C550 RoPE Warp-Per-Row

更新时间：2026-12-05（Asia/Shanghai）

## 内容

本目录记录 Moore `e6687bfa` RoPE warp-per-row 优化在 MetaX C550 上的分析、移植、编译、数值验证和 A/B 性能测试。

| 文件 | 说明 |
| --- | --- |
| `infinicore-metax-rope-warp-per-row-20261205.patch` | MetaX 源码与测试补丁 |
| `metax-c550-rope-warp-per-row-20261205.csv` | Q+K 性能数据 |
| `metax-c550-rope-warp-per-row-20261205.md` | 完整测试过程、结果与分析 |
| `SHA256SUMS` | 文件校验值 |

## 结果摘要

| tokens | 修改前 | warp-per-row 后 | 提升 |
| ---: | ---: | ---: | ---: |
| 512 | 0.262185 ms | 0.097910 ms | 2.68x |
| 1024 | 0.495356 ms | 0.095468 ms | 5.19x |
| 2048 | 0.861727 ms | 0.145290 ms | 5.93x |
| 4096 | 1.657006 ms | 0.247557 ms | 6.69x |
| 8192 | 3.236623 ms | 0.466519 ms | 6.94x |

测试条件：BF16，Q+K 各一次，warmup 5，50 轮 CUDA event 取平均。

直连 InfiniOp 数值测试：

```bash
cd /workspace_codex/InfiniCore
python test/infiniop/rope.py --metax
```

结果为 `Test passed!`。

注意：`test/infinicore/test_qwen3_8b_rope_prefill.py` 和 `test/infinicore/ops/rope.py --metax` 在修改前后均有相同的既有高层 wrapper 失败；这不是本次 kernel 修改引入的回归，详见完整报告。

## 应用补丁

```bash
cd /workspace_codex/InfiniCore
git apply fix-qwen3-rope-metax/infinicore-metax-rope-warp-per-row-20261205.patch
```

当前工作区已包含该修改时，可反向校验：

```bash
git apply --check --reverse fix-qwen3-rope-metax/infinicore-metax-rope-warp-per-row-20261205.patch
```
