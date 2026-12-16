# MUBIN Graph Operator & LSE Cache 改动说明

日期：2026-12-16
Commit：`231a38c7`
分支：`pd-v0.2.9`

## 1. 改动背景

InfiniLM 在 Moore S5000 上实现了 bucketed prefill graph mode（见 InfiniLM 的
PagedCompiler 改动）。该功能要求模型 forward 中的所有算子都能被
InfiniCore 的 graph 机制正确捕获和回放。

`mha_varlen_mubin_()` 原来的实现**不检查 `isGraphRecording()`**，在 graph
capture 期间直接调用 `execute_mubin()` 执行 kernel。这导致 MUBIN attention
在 graph capture 时被执行但不被记录——graph replay 时 attention 缺失，
输出错误。

本 commit 解决该问题，并附带一项在 graph replay 路径上仍然生效的性能优化
（LSE tensor 缓存）。

## 2. MubinGraphOperator（mha_varlen.cc，+34 行）

### 2.1 类定义

```cpp
class MubinGraphOperator : public infinicore::graph::GraphOperator {
public:
    MubinGraphOperator(Tensor out, Tensor q, Tensor k, Tensor v,
                       Tensor cu_q, Tensor cu_k,
                       int max_q, int max_k, float scale)
        : out_(std::move(out)), q_(std::move(q)), k_(std::move(k)),
          v_(std::move(v)), cu_q_(std::move(cu_q)), cu_k_(std::move(cu_k)),
          max_q_(max_q), max_k_(max_k), scale_(scale) {}

    void run() const override {
#if defined(ENABLE_MOORE_MATE_FLASH_ATTN)
        infinicore::op::mha_varlen_impl::flashattn_moore::execute_mubin(
            out_, q_, k_, v_, cu_q_, cu_k_, max_q_, max_k_, scale_);
#endif
    }

private:
    Tensor out_, q_, k_, v_, cu_q_, cu_k_;
    int max_q_, max_k_;
    float scale_;
};
```

- 继承 `infinicore::graph::GraphOperator`，覆写 `run()`。
- 构造时持有 Tensor 引用（out/q/k/v/cu_q/cu_k）和标量参数。
- `run()` 在 graph replay 时被 `Graph::run()` 调用，转发给
  `execute_mubin()`。

### 2.2 mha_varlen_mubin_() 的分发逻辑

```cpp
void mha_varlen_mubin_(Tensor out, ...) {
    if (out->device().getType() == Device::Type::MOORE) {
        if (!context::isGraphRecording()) {
            // Eager 路径：直接执行（原行为，不变）
            execute_mubin(out, q, k, v, ...);
            return;
        }
        // Graph recording：创建 GraphOperator 并记录（不执行）
        auto op = std::make_shared<MubinGraphOperator>(out, q, k, v, ...);
        context::addGraphOperator(op);
        return;
    }
    ...
}
```

| 模式 | 行为 |
|---|---|
| Eager（非 recording） | 直接调 `execute_mubin()`，行为与改动前完全一致 |
| Graph recording | 创建 `MubinGraphOperator` 并加入 graph，**不执行 kernel** |
| Graph replay | `Graph::run()` → `MubinGraphOperator::run()` → `execute_mubin()` |

### 2.3 Tensor 引用的生命周期

`MubinGraphOperator` 持有的 Tensor 引用指向 graph 的 input tensors。
InfiniLM 在每次 replay 前通过 `copy_from()` 将实际数据写入这些 tensors，
MUBIN kernel 因此读到的是当次的实际输入。这些引用通过 shared_ptr RAII
管理，graph 销毁时自动释放。

## 3. LSE Tensor Cache（mha_varlen_flashattn_moore.cc，+15 行）

### 3.1 改动位置

`InvokeMubinRuntime()` 内部——该函数在 eager 路径和 graph replay 路径
上**每次 MUBIN 调用都会执行**。

### 3.2 改动前

```cpp
at::Tensor lse = at::empty(
    {q_tensor.size(1), q_tensor.size(0)},
    q_tensor.options().dtype(at::kFloat));
```

每次调用都分配新的 LSE tensor。

### 3.3 改动后

```cpp
static thread_local at::Tensor cached_lse;
static thread_local int64_t cached_d0 = -1, cached_d1 = -1;
const auto lse_d0 = q_tensor.size(1);
const auto lse_d1 = q_tensor.size(0);
if (cached_d0 != lse_d0 || cached_d1 != lse_d1 || !cached_lse.defined()) {
    cached_lse = at::empty({lse_d0, lse_d1},
                            q_tensor.options().dtype(at::kFloat));
    cached_d0 = lse_d0;
    cached_d1 = lse_d1;
}
at::Tensor &lse = cached_lse;
```

shape 未变时复用缓存的 tensor，避免重复分配。

### 3.4 为什么有效

在 GPU 上有排队 kernel 时，`at::empty()` 不是简单 malloc——
stream-ordered allocator 需要协调 GPU 内存状态，实测单次开销可达
~5 ms。LSE tensor 的 shape（num_heads × total_tokens）在同一 bucket 的
replay 之间保持不变，缓存命中率 100%，每次 MUBIN 调用节省约 5 ms。

### 3.5 线程安全

`static thread_local` 保证每个线程拥有独立缓存，无竞争。

## 4. 撤回说明

以下四项改动曾包含在同一开发分支中，经分析确认对 prefill graph replay
路径无贡献（graph replay 不经过入口函数），已撤回：

- RoPE execute_direct
- PagedCaching execute_direct
- AddRMSNorm execute_direct
- RMSNorm 2-slot output cache

这些优化仅在 eager fallback 路径上生效，收益有限，撤回后代码更简洁。

## 5. 验证

| 测试 | 结果 |
|---|---|
| 编译 | build ok |
| 单请求 prefill graph（52 tokens） | 882 ms，输出正确 |
| 多请求 prefill graph（batch=2） | 832 ms，输出正确 |
| 多请求 prefill graph（batch=4） | 745 ms，输出正确 |
| Eager 路径回归 | 行为不变（直接调 execute_mubin） |

测试环境：Moore S5000 80GB，MUSA 5.2.0，mate 0.2.8.post2，
Qwen3-8B bf16，TP=1。
