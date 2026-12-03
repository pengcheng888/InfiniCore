# InfiniCore MetaX C550 RMSNorm Fast Path

更新时间：2026-12-03（Asia/Shanghai）

测试时间：2026-12-03（Asia/Shanghai）

## 内容

本目录记录 InfiniCore MetaX C550 RMSNorm 的 warp/vectorized fast path 修复、数值验证和 A/B 性能测试结果。旧的 2026-11-26 动态 block 数据已删除。

| 文件 | 说明 |
| --- | --- |
| `infinicore-metax-rmsnorm-fast-path-20261203.patch` | InfiniCore 源码与测试用例补丁 |
| `metax-c550-rmsnorm-fast-path-20261203.csv` | q_norm/k_norm 和 dim sweep A/B 性能数据 |
| `metax-c550-rmsnorm-fast-path-20261203.md` | 完整分析、构建、验证与测试报告 |
| `SHA256SUMS` | 本目录文件校验值 |

## 结果摘要

| 用例 | shape | 修改前 | fast path 后 | 提升 |
| --- | --- | ---: | ---: | ---: |
| q_norm | `(4096, 32, 128)` | 0.355500 ms | 0.120202 ms | 2.96x |
| k_norm | `(4096, 8, 128)` | 0.092442 ms | 0.034028 ms | 2.72x |

测试口径为 BF16、warmup 20、100 iterations、3 轮取平均、CUDA event 计时。`dim=256` 回归测试为 1.00x。

验证命令：

```bash
cd /workspace_codex/InfiniCore
python test/infiniop/rms_norm.py --metax
```

全量 RMSNorm 数值测试通过。

## 应用补丁

补丁基于 InfiniCore `pd-v0.2.9` 分支的当前源码生成，在仓库根目录执行：

```bash
git apply fix-rmsnorm-metax/infinicore-metax-rmsnorm-fast-path-20261203.patch
```

当前工作区已经包含该修改时，可用反向校验确认补丁与源码一致：

```bash
git apply --check --reverse fix-rmsnorm-metax/infinicore-metax-rmsnorm-fast-path-20261203.patch
```
