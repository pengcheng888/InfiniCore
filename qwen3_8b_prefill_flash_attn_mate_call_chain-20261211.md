# Qwen3-8B Prefill 阶段 Flash Attention 调用链路分析(vLLM → MATE,Moore Threads MUSA)

> 分析日期:2026-12-10;**2026-12-11 已按本容器代码逐项复核并校订**(校订内容以【校订】标注,完整清单见文末第 9 节)
> 环境:容器 `wangpengcheng_vllm`(容器 hostname **mccx**)@ 宿主机 **S5000-172.22.162.96**(主机名 qiyuan,8 × MTT S5000,宿主驱动 **mthreads 5.2.0**(mtgpu build 3df6cad-dirty),容器内 musa runtime 5.2.0)。【校订:原文标注"服务器 mccx / driver 3.3.6-server"——mccx 实为容器 hostname(非服务器名),"3.3.6-server"与本环境不符(本机宿主为 mthreads 5.2.0,容器 musa_runtime 亦为 5.2.0,未找到任何 3.3.6 标识),应为文档产出环境(外部容器)的驱动标识】
> 软件栈:vLLM **v0.28.0**(`/vllm-workspace/third_party/vllm`)+ vllm_musa **0.1.24** 源码插件(`/vllm-workspace/vllm_musa`,经 vLLM platform plugin 机制加载,非 pip 包)+ flash_attn_3 **0.2.7+musa**(MATE-FMHA 的 FA3 兼容 wrapper,commit f4342ab)+ **mate 0.2.7 / mate-mubin 0.2.7**(MUSA AI Tensor Engine)+ torch **2.11.0.post2+musa5.2.0** / torch_musa + torchada 0.1.95 + apache-tvm-ffi **0.1.11.post1+musa.1**。【校订:原文"vllm-musa 0.1.28"有误,实际 `/vllm-workspace/vllm_musa/__init__.py` 中 `__version__ = "0.1.24"`;tvm-ffi 实际版本为 0.1.11.post1+musa.1】
> 模型:`/data-aisoft/mechdancer/models/Qwen3-8B`(36 层,32 Q heads / 8 KV heads,head_dim=128,bf16)
> 分析方法:离线推理 `enforce_eager=True`(**cuda graph 禁用**)+ `gpu_memory_utilization=0.5`,用 monkey-patch 在调用链每一层记录完整 Python 调用栈(脚本 `/home/wangpengcheng/trace_prefill_attn.py`,日志 `/home/wangpengcheng/prefill_trace.log`)。按需求,本文从 **attn 模块**开始记录,引擎/调度侧帧只作概述。【校订:本文档由外部容器产出;上 述 trace 脚本与日志**不在本容器**(本容器未挂载 /home/wangpengcheng),trace 侧数字(第 2 节计数等)沿用原文、未在本容器复测】

---

## 1. 结论:一步到底的调用链路

从 `Qwen3Attention.forward` 到 Moore 的 MATE 库,实测完整链路(括号内为实测栈帧 `文件:行号`):

```
Qwen3Attention.forward                                    (vllm/model_executor/models/qwen3.py:168, self.attn(q, k, v))
  └─ Attention.forward                                    (vllm/model_executor/layers/attention/attention.py:564, 统一注意力层)
       └─ torch.ops.vllm.unified_attention_with_output     (torch/_ops.py:1269, torch custom op 分发)
            └─ unified_attention_with_output               (attention.py:764, op 实现, 经 kv_transfer_utils.py:40 wrapper)
                 └─ FlashAttentionImpl.forward             (vllm_musa/v1/attention/backends/flash_attn.py:1247)
                    │  "MUSA branch 2/4":纯 prefill、无已缓存前缀 → 不带 page_table
                    └─ flash_attn_varlen_func              (vllm_musa/v1/attention/backends/fa_utils.py:38, MUSA 适配层)
                         └─ flash_attn_3.interface.flash_attn_varlen_func   (flash_attn_3/interface.py:277, FA3 兼容 API)
                              │  flash_attn_3 = "A Python wrapper of MATE-FMHA"
                              └─ mate.mha_interface.flash_attn_varlen_func  (mate/mha_interface.py:732, MATE API 入口)
                                   └─ FlashAttnVarlenFunc.apply → .forward  (torch/autograd/function.py:596 → mha_interface.py:505)
                                        │  backend="auto" → _check_valid_asm_input() 通过 → 选择 "mubin"
                                        └─ flash_atten_varlen_asm_mubin     (mate/jit/mubin/flash_attention/flash_attention_api.py)
                                             ├─ FlashAttentionMubinDispatcher.get_asm_id(bf16, causal, varlen, headdim=128)
                                             │    → kernel_map.json → 选定预编译内核
                                             ├─ render_mubin_launcher()  (mate/jit/mubin/launcher.py, jinja2 生成 C launcher)
                                             └─ launch(kernel_path, q, k, v, …)   (TVM-FFI ffi.Function → C launcher)
                                                  └─ 加载并启动 mubin 目标码:
                                                       bf16tce_flash_atten_512_256x128x128_varlen_causal.o
                                                       (mate_mubin/mubin/flash_attention/fbd1a6df…/mubin/)
                                                        → MUSA 驱动下发 → MTT S5000 TCE 计算单元执行
```

一句话总结:**vLLM 的 Qwen3 注意力模块 → vLLM 统一 Attention 层(custom op)→ vllm_musa 的 FlashAttentionImpl(纯 prefill 无前缀分支)→ flash_attn_3(FA3 兼容 API,即 MATE-FMHA wrapper)→ mate.mha_interface(autograd Function,auto 分发)→ mubin 预编译 TCE 内核(bf16tce_flash_atten_512_256x128x128_varlen_causal.o)→ TVM-FFI 启动 → S5000 硬件**。全程未走 MUTLASS/JIT 计算内核路径,也没有走 paged FmhaFwd(计算内核为预编译 .o;仅外层 launcher 壳按需 JIT 生成一次并缓存)。

实测栈中另有一层 `torchada/_patch.py:2132 wrapper`。【校订:该层是 torchada 对 FA3 接口的 **`only_qv` 参数丢弃包装层**(`_drop_only_qv` 的内层 wrapper,`return original(*args, **kwargs)` 纯透传,经 `_patch.py:2171` 的 `setattr(flash_attn_interface, ...)` 挂接到各 FA3 入口函数,用于剥掉 FA3 调用中传入的 `only_qv` 参数)。原文将其称为"out_dtype backport 补丁层"**有误**——torchada 的 out_dtype backport 是另一处针对 `torch.mm/torch.bmm` 的补丁(引擎启动日志 `MUSA out_dtype backport armed for torch.mm, torch.bmm` 可证),与本注意力链路无关】

---

## 2. 实测证据

> 【校订:本节数字来自产出原文档的外部容器 trace 运行,本容器未复测;与代码结构(36 层)自洽】

### 2.1 运行配置

- `enforce_eager=True`(cuda graph 关闭,vLLM 日志确认:`Enforce eager set, disabling torch.compile and CUDAGraphs` / `Cudagraph is disabled under eager mode`)
- `gpu_memory_utilization=0.5`(日志确认:预算 39.96 GiB,权重 16.58 GiB,KV cache 22.39 GiB,163,008 tokens)
- backend 选择日志:`MUSA platform use FLASH_ATTN with version 3`、`Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'TRITON_ATTN']`(两条日志在本容器亦逐字出现 ✓)

### 2.2 真实 prefill 批次(2 个 prompt:"Hello, my name is" + "The capital of France is")

- 两条 prompt 合并为**一个 prefill batch**,共 10 个 token(无 chunked prefill 拆分)
- 每层注意力张量:`q = (10, 32, 128) bf16`(total_tokens=10,num_heads=32,head_dim=128),`hidden_states = (10, 4096)`
- 36 层(Qwen3-8B)逐层触发,`causal=True`,**无 page_table / block_table、无 seqused_k**(无已缓存前缀)

### 2.3 调用计数(全部 1:1 贯通)

| 标记 | 层级 | 次数 | 说明 |
|---|---|---|---|
| A0 `Qwen3Attention.forward` | 模型 attn 模块 | 468 | 36 层 × 13 次前向 = profile 1 + warmup 4 + prefill 1 + decode 7 |
| A1 `Attention.forward` | vLLM 统一层 | 468 | 与 A0 一一对应 |
| B0 `FlashAttentionImpl.forward` | vllm_musa backend | 468 | 与 A1 一一对应 |
| **B1 `flash_attn_varlen_func`** | prefill 分支 | **72** | 36 层 × 2 次 prefill 类前向(引擎 warmup 2048-token 批 + 真实 10-token 批) |
| B2 → B3 → B5 → B6 | fa_utils → FA3 → mate → mubin | **各 72** | **与 B1 完全 1:1,全部落到 mubin 内核** |
| B6t `_flash_attn_forward`(MUTLASS) | mate mutlass 路径 | 0 | 未触发 |
| B7t `_fmha_fwd`(JIT) | mate JIT 路径 | 0 | 未触发 |
| B1d `flash_attn_with_kvcache` | decode 分支 | 360 | 36 层 × 10 步 = warmup 3 步 + 真实 decode 7 步;走 paged KV,与 prefill 分流(详见第 5 节) |

### 2.4 MATE mubin 内核选择(实测日志)

```
MATE-MUBIN-LAUNCH-PLAN dtype=torch.bfloat16 causal=True varlen=True headdim=128
  -> kernel_path=/usr/local/lib/python3.10/dist-packages/mate_mubin/mubin/flash_attention/
     fbd1a6df72047350033cb4c524dd8145b8f18698/mubin/bf16tce_flash_atten_512_256x128x128_varlen_causal.o
  launch_fn=ffi.Function          ← TVM-FFI( apache-tvm-ffi 0.1.11.post1+musa.1 )
```

> 【校订:该内核文件已在本容器验证存在,路径逐字符一致 ✓;kernel_map.json / dispatcher / launcher / jinja 模板均在本容器确认存在 ✓】

### 2.5 实测完整调用栈(prefill 路径,自 attn 模块起;栈帧由内向外读)

```
vllm/v1/worker/gpu/model_runner.py:1739           execute_model          ← 引擎侧(按需求略述)
torch/nn/modules/module.py:1790                    _call_impl
vllm/model_executor/models/qwen3.py:325            forward                ← Qwen3ForCausalLM.forward
vllm/compilation/decorators.py:507                 __call__
vllm/model_executor/models/qwen2.py:419            forward                ← Qwen3Model.forward(Qwen3 复用 Qwen2Model)
torch/nn/modules/module.py:1790                    _call_impl
vllm/model_executor/models/qwen3.py:238            forward                ← Qwen3DecoderLayer.forward
torch/nn/modules/module.py:1790                    _call_impl
vllm/model_executor/models/qwen3.py:168            forward                ← ★ Qwen3Attention.forward(self.attn(q,k,v))
torch/nn/modules/module.py:1790                    _call_impl
vllm/model_executor/layers/attention/attention.py:564 forward            ← ★ Attention.forward(torch.ops 调用行)
torch/_ops.py:1269                                 __call__               ← torch.ops.vllm.unified_attention_with_output
vllm/model_executor/layers/attention/kv_transfer_utils.py:40 wrapper
vllm/model_executor/layers/attention/attention.py:764 unified_attention_with_output
vllm_musa/v1/attention/backends/flash_attn.py:1247 forward               ← ★ FlashAttentionImpl.forward(纯 prefill 分支)
vllm_musa/v1/attention/backends/fa_utils.py:38     flash_attn_varlen_func
torchada/_patch.py:2132                            wrapper                ← torchada only_qv 参数丢弃包装层(校订,见第 1 节)
flash_attn_3/interface.py:277                      flash_attn_varlen_func
mate/mha_interface.py:732                          flash_attn_varlen_func ← ★ MATE API 入口
torch/autograd/function.py:596                     apply
mate/mha_interface.py:505                          forward                ← ★ FlashAttnVarlenFunc.forward(mubin 分支调用行)
mate/jit/mubin/flash_attention/flash_attention_api.py  flash_atten_varlen_asm_mubin ← ★ MUBIN 内核启动
    → dispatcher(kernel_map.json) → launch plan → ffi.Function(TVM-FFI) → 设备内核
```

(完整原始栈见 `/home/wangpengcheng/prefill_trace.log`,含引擎侧全部帧。【校订:该日志在外部容器,本容器不存在】)

---

## 3. 逐层解析

### 3.1 模型侧:`Qwen3Attention.forward`(`vllm/model_executor/models/qwen3.py:65/153`)

```python
def forward(self, positions, hidden_states):
    qkv, _ = self.qkv_proj(hidden_states)          # QKV 投影
    q, k, v = qkv.split(...)                        # 32 Q / 8 KV heads
    q = self.q_norm(q_by_head)...; k = self.k_norm(...)   # QK-RMSNorm
    q, k = self.rotary_emb(positions, q, k)         # RoPE
    attn_output = self.attn(q, k, v)                # ← :168,进入 vLLM 统一注意力层
    output, _ = self.o_proj(attn_output)
```

> 【校订:与容器内代码逐行核对一致 ✓(qwen3.py:160-170:QK-RMSNorm → RoPE → :168 `self.attn(q, k, v)` → o_proj)】

### 3.2 vLLM 统一注意力层:`Attention.forward`(`vllm/model_executor/layers/attention/attention.py:218/478`)

把 `(num_tokens, hidden)` 的 q/k/v reshape 成 `(num_tokens, heads, head_dim)`,分配输出,然后经 **torch custom op** 分发到后端(`:564`):

```python
torch.ops.vllm.unified_attention_with_output(query, key, value, output, encoded, ...)
```

custom op 的 Python 实现(attention.py:764,经 `kv_transfer_utils.py:40` 的 KV-transfer 装饰器)按 layer name 查到当前后端实现并调用——即 `FlashAttentionImpl.forward`。

> 【校订:行号核对一致 ✓(类 :218、forward :478、ops 调用 :564、impl.forward 调用 :764、kv_transfer_utils 的透传 wrapper :40);另确认 :560-562 先经 `torch.ops.vllm.unified_kv_cache_update` 把 K/V 写入 paged KV cache ✓】

### 3.3 vllm_musa 后端:`FlashAttentionImpl.forward`(`vllm_musa/v1/attention/backends/flash_attn.py:989/1081`)

MUSA 平台插件(`vllm_musa/platform.py`)注册 `AttentionBackendEnum.FLASH_ATTN`,引擎启动时选定(`Using FLASH_ATTN ... version 3`,即 flash_attn_3 包)。

forward 里对 prefill/decode 分流(四个分支注释分别位于 flash_attn.py:1212/1244/1282/1334),我们的场景命中的是**"MUSA branch 2/4"**(`:1247` 起的调用行;源码注释原文):

```python
elif (num_decodes == 0 and num_prefills > 0
      and attn_metadata.prefill_no_prefix       # 每个请求 context_len==0,无已缓存前缀
      and attn_metadata.causal
      and not attn_metadata.use_cascade
      and self._mubin_prefill_ok):
    # MUSA branch 2/4 - pure prefill with no cached prefix: attend the
    # contiguous new K/V (no block_table/seqused_k) so mate routes to the
    # fast mubin varlen_causal TCE kernel, not the slow paged FmhaFwd.
    flash_attn_varlen_func(q=..., k=..., v=..., out=...,
        cu_seqlens_q=..., cu_seqlens_k=..., max_seqlen_q=..., max_seqlen_k=...,
        softmax_scale=self.scale, causal=True, num_splits=...)
```

> 【校订:与容器内代码逐字核对一致 ✓(条件六项、注释原文、调用行 1247、`cu_seqlens_k=cu_seqlens_q`——无前缀时 K 与 Q 共用 cu_seqlens)】

关键点:纯 prefill(无前缀)时 K/V 是**连续新张量**,不传 `page_table`,所以 mate 能路由到快速 mubin 内核;混合/带前缀的 prefill 则走 paged 路径(`FmhaFwd`)。K/V 同时由 `unified_kv_cache_update` 写入 paged KV cache(供后续 decode 使用)✓。

### 3.4 MUSA 适配层:`fa_utils.flash_attn_varlen_func`(`vllm_musa/v1/attention/backends/fa_utils.py`)

薄包装:拒绝 MUSA 不支持的 `dropout_p≠0` / `alibi_slopes`,丢弃 `fa_version`,然后直通(`:38`):

```python
from flash_attn_interface import flash_attn_varlen_func as _musa_flash_attn_varlen_func
...
return _musa_flash_attn_varlen_func(*args, **kwargs)
```

`flash_attn_interface`(dist-packages 顶层 shim)re-export `flash_attn_3.interface` 的同名函数。栈中的 `torchada/_patch.py:2132` 是 torchada(MUSA torch 适配补丁包)对该接口的 **`only_qv` 参数丢弃包装层**(`_drop_only_qv`,纯参数透传,挂接于 `_patch.py:2171`)。【校订:原文称其为"out_dtype backport 包装层"有误,见第 1 节校订说明】

> 【校训:fa_utils.py 代码逐行核对一致 ✓(import/拒 dropout/丢 fa_version/拒 alibi/:38 直通);shim 文件存在且内容为 re-export ✓】

### 3.5 Moore FA3 兼容 API:`flash_attn_3.interface.flash_attn_varlen_func`(`flash_attn_3/interface.py:229`)

pip 元数据自述:**"A Python wrapper of MATE-FMHA to support Flash Attention 3"**,与 mate 同仓库同版本(github.com/MooreThreads/mate,commit f4342ab)。【校订:METADATA 逐字核对一致 ✓,Commit ID f4342ab7c481d6d7cff510f373546a4fa7cfe90d,Build 2026-09-08】这一层做 FA3 参数语义归一化(sinks/lse/block_table→page_table 等),然后调用 MATE(`:277`):

```python
from mate.mha_interface import flash_attn_varlen_func as mate_flash_attn_varlen_func
...
return mate_flash_attn_varlen_func(q=q, k=k, v=v, ..., causal=causal, ...)
```

### 3.6 MATE API 入口:`mate.mha_interface.flash_attn_varlen_func`(`mate/mha_interface.py:626`)

MATE = **MUSA AI Tensor Engine**(Moore Threads 的生成式 AI 算子集中库)。入口函数打包参数后进入 autograd Function(`:732`):

```python
return FlashAttnVarlenFunc.apply(q, k, v, cu_seqlens_q, ..., backend, ...)
```

`FlashAttnVarlenFunc.forward`(`:329`)是核心分发器:

```python
select_backend = backend                      # 默认 "auto"
if select_backend == "auto":
    enable_mubin = _check_valid_asm_input(q, k, v, ..., page_table, window_size, softcap, cp_world_size)
    select_backend = "mubin" if enable_mubin else "mutlass"
```

> 【校订:分发代码核对一致 ✓(mha_interface.py:367-391)】

`_check_valid_asm_input`(`:24`)的 mubin 准入条件,本例全部满足:

- q/k/v 均为 MUSA 张量、**bf16/fp16** 同 dtype ✓(Qwen3-8B bf16)
- 3D/4D、headdim 满足 **qk==v 且 ≤128** 或 **(qk=192, v=128) 的 MLA 形状**(Qwen3-8B head_dim=128/128 ✓)【校订:原文仅写"qk headdim==v headdim 且 ≤128",漏了 192/128 的 MLA 分支(对应 mubin 的 256x64_192_128_* 内核);对本例结论无影响】
- `page_table is None`(branch 2/4 不分页)✓、`seqused_q/k is None` ✓
- 无滑动窗口、无 qv、无 softcap、无 learnable_sink、`attention_chunk==0`、CP=1 ✓【校订:补 `attention_chunk==0` 一项】

于是 `select_backend="mubin"`(`:505`):

```python
if not skip_kernel_launch_if_dry_run():
    flash_atten_varlen_asm_mubin(q, k, v, softmax_scale, out, softmax_lse, causal,
                                 cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k)
```

(若走 `mutlass`,则 `_flash_attn_forward`(`:230`)→ `mate.jit.attention.fmha._fmha_fwd` 的 JIT 编译内核——本次实测 **0 次触发**。)

### 3.7 MUBIN 预编译内核启动:`flash_atten_varlen_asm_mubin`(`mate/jit/mubin/flash_attention/flash_attention_api.py:48`)

1. **Dispatch**:`_get_flash_attention_mubin_launch_plan(dtype, is_causal, is_varlen, headdim_qk)`(functools.cache)→ `FlashAttentionMubinDispatcher` 按 `kernel_map.json` 把 `(bf16, causal=True, varlen=True, 128)` 映射到具体内核:

   ```
   mate_mubin/mubin/flash_attention/fbd1a6df…/mubin/bf16tce_flash_atten_512_256x128x128_varlen_causal.o
   ```

   (`mate-mubin` 0.2.7 包携带的预编译目标码;`fbd1a6df…` 是内容哈希目录。【校订:本容器已验证该文件及 kernel_map.json 存在,路径一致 ✓】)

2. **Launch**:`render_mubin_launcher`(`mate/jit/mubin/launcher.py`)用 jinja2 模板(模板路径 = `MATE_TEMPLATE_DIR/mubin/flash_attention/launch_kernel_template.jinja`,实际位于 `mate/data/csrc/templates/mubin/flash_attention/launch_kernel_template.jinja`【校订:已验证存在 ✓】)按内核名/规格渲染 C launcher 源码,`get_mubin_launch_function` 生成启动函数(实测为 **TVM-FFI `ffi.Function`**,链接 tvm_ffi/musa 库);随后:

   ```python
   launch(kernel_path, q, k, v, softmax_scale, out, out_lse,
          cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_kv)
   ```

3. C launcher 加载 `.o`(mubin 目标码)并通过 MUSA 驱动接口把内核下发到设备。

> 【校订:flash_attention_api.py 的 dispatch/launch 结构核对一致 ✓(函数 :48、launch plan :25-45、dispatcher/kernel_map :19-21);launcher.py 的模板解析逻辑(`MATE_TEMPLATE_DIR / "mubin" / family / "launch_kernel_template.jinja"`)核对一致 ✓】

### 3.8 内核名解读:`bf16tce_flash_atten_512_256x128x128_varlen_causal`

- `bf16tce`:bf16 数据类型的 **TCE**(Tensor Compute Engine,S5000 计算单元)内核(`htce` 前缀为另一变体;kernel_map 中还有 `*_persistence` 非变长版本)
- `512`:kernel 线程块/发射规模;`256x128x128`:tile/block 切分规格(与 headdim 128、GQA 8 KV heads 的 packing 相配)
- `varlen`:变长序列(多请求合批,cu_seqlens 索引)
- `causal`:因果掩码 —— prefill 语义

同目录可用内核(部分):`bf16tce_flash_atten_512_256x128x128_{varlen,causal_persistence,varlen_causal,persistence}.o`、`bf16tce_flash_atten_512_256x64_192_128_*`(192/128 MLA 形状)等。【校订:同目录清单已验证存在 ✓,另含 `htce_*` 变体与 `*_varlen_nomask` 等】

---

## 4. 与 decode 路径的对比(实测)

| | prefill(本文) | decode |
|---|---|---|
| backend 分支 | branch 2/4:纯 prefill 无前缀 | `flash_attn_with_kvcache`(vllm_musa flash_attn.py) |
| K/V 来源 | 连续新 K/V,无 page_table | paged KV cache,带 `page_table` + `cache_seqlens` |
| mate 入口 | `flash_attn_varlen_func` → mubin `varlen_causal` | `mate.flash_attn_with_kvcache` → paged `FmhaFwd` |
| 实测次数 | 72(36 层 × 2 次 prefill 型前向) | 360(36 层 × 10 步 = warmup 3 + 真实 decode 7) |

带已缓存前缀的 prefill(chunked prefill / prefix cache 命中)同样会落入 paged `FmhaFwd` 慢路径——这正是 branch 2/4 注释强调"无前缀才走 mubin 快速内核"的原因。

> 【校订:分支结构核对一致 ✓(branch 1/4 纯 decode @:1212 内调用 `flash_attn_with_kvcache`、3/4 混合 @:1282、4/4 paged 回退 @:1334)】

## 5. 追加分析:prefill 与 decode 是分开计算还是合并计算?

> 结论:在本示例脚本的离线推理运行中,**prefill 与 decode 完全分开计算**——分属不同的 engine step、不同的模型前向,attention 走不同分支与不同内核,全程未发生合并;但**请求之间始终合批**(prefill 多请求一次 varlen 内核算完,decode 多序列一次 with_kvcache 算完)。

### 5.1 实测 step 结构(由注意力调用计数反推)

每次模型前向恰好产生 36 次注意力调用(Qwen3-8B 36 层),整个运行共 13 次前向(468 = 36×13),generate 阶段分布如下:

| 前向 | attention 调用 | 触发分支 | varlen / with_kvcache |
|---|---|---|---|
| 引擎 init:profile 1 次 + warmup 4 次(1 次 2048-token prefill 型 + 3 次 decode 型;非用户请求) | 36×5=180 | — | warmup 占 B1 36 次、B1d 108 次 |
| **真实 prefill step × 1** | 36 | branch 2/4(纯 prefill,无前缀) | **36 次 varlen,0 次 with_kvcache** |
| **decode step × 7** | 36×7=252 | decode 分支 | **0 次 varlen,252 次 with_kvcache** |

**交叉判据**:若存在 prefill/decode 合并的混合 step,同一个 36 层前向内会**同时**出现 `flash_attn_varlen_func` 与 `flash_attn_with_kvcache` 两种调用(即 5.4 的 branch 3/4 行为)。实测 generate 阶段 varlen 共 36 次、with_kvcache 共 252 次,**没有任何一次前向同时包含两者**——两个阶段严格分离。

### 5.2 代码层面的印证

真实 prefill 命中 branch 2/4,其进入条件本身就要求该 step 内没有 decode 请求:

```python
elif (num_decodes == 0 and num_prefills > 0     # ← 纯 prefill step
      and attn_metadata.prefill_no_prefix ...):
    flash_attn_varlen_func(...)                  # → mubin varlen_causal TCE 内核
```

decode step 相反(`num_prefills == 0`):每层一次 `flash_attn_with_kvcache`,每序列仅 1 个 query token,从 paged KV cache 按 block_table 读取历史 K/V。

### 5.3 为什么本脚本是"分开"的(调度器视角)

- `llm.generate()` 开始时,所有 prompt 都是**新请求**(scheduler 的 waiting 队列),不存在任何 running decode → 第一个 step 必然是纯 prefill;prompt 总 token 数(10)远小于 `max_num_batched_tokens=16384`,不触发分块(启动日志:`Chunked prefill is enabled with max_num_batched_tokens=16384`);
- 此后没有新请求到达 → 后续 step 全部是纯 decode;
- 即:离线、短 prompt、无并发的负载**不存在 prefill 与 decode 在时间上重叠的机会**。

注意区分概念:**"分开计算" ≠ "逐请求单独算"**。batch 内始终合批——prefill 的 10 个 token(2 个 prompt 各 5 个)由**一次** varlen 内核调用完成(`cu_seqlens=[0,5,10]`);decode 每步 2 个序列的 query(各 1 token)由**一次** `with_kvcache` 调用完成。

### 5.4 什么情况下会合并(branch 3/4)

vllm_musa backend 实现了混合 step 分支(`flash_attn.py` "MUSA branch 3/4 - mixed decode+prefill step" @:1282):当调度器把 **chunked prefill 的块与 running decode 放进同一个 step**时(典型场景:服务态持续有新请求与 decode 并存,或长 prompt 超过 token 预算被拆块),该次前向内 decode token 走 `flash_attn_with_kvcache`(paged KV)、prefill token 走 `flash_attn_varlen_func`,输出按 `[decode | prefill]` 拼接——那才是"合并到一起计算"。本示例的负载不满足触发条件,故全程分离。

---

## 6. 示例脚本的修改说明(`basic_qwen3_8b.py`,同目录)

本次分析对示例脚本新增(原版备份为 `basic_qwen3_8b.py.orig`):

- `--enable-cuda-graph`:cuda graph 开关,**默认禁用**(等价 `enforce_eager=True`);
- `--gpu-memory-utilization`:显存利用率,**默认 0.5**。

本次链路分析即运行在"默认禁用 cuda graph + 0.5 显存"配置下(分析期间确认:`Cudagraph is disabled under eager mode`)。

> 【校订:`basic_qwen3_8b.py` 与 `basic_qwen3_8b.py.orig` **不在本容器**——本文档由外部容器提供。本容器 `examples_offline_inference/` 目录下现有的脚本是 `basic.py`、`basic_qwen3_8b_nvidia.py`、`basic_qwen3_8b_moore.py`(其中 moore 版自带同样的 `--disable-cuda-graph`/`--gpu-memory-utilization` 参数)】

## 7. 复现方法

```bash
# 容器内运行追踪(默认 eager + 0.5 显存)
docker exec -e VLLM_ENABLE_V1_MULTIPROCESSING=0 wangpengcheng_vllm \
    python /home/wangpengcheng/trace_prefill_attn.py
# 查看结果
docker exec wangpengcheng_vllm less /home/wangpengcheng/prefill_trace.log
```

MATE 自带 API 日志亦可用:`MATE_LOGLEVEL=<级别>`(级别越高越详细,10 级附带张量 dump,配合 `MATE_LOGDEST` / `MATE_DUMP_DIR`)。

> 【校订:`trace_prefill_attn.py` 与 `prefill_trace.log` **不在本容器**(本容器未挂载 /home/wangpengcheng,该路径不存在)——它们位于产出本文档的外部容器。本容器如需类似追踪,可参照本文第 1 节链路对相应层做 monkey-patch;`MATE_LOGLEVEL` 环境变量在本容器同样可用】

## 8. 关键文件索引

| 层 | 文件(容器内路径) |
|---|---|
| 模型 attn 模块 | `/vllm-workspace/third_party/vllm/vllm/model_executor/models/qwen3.py` |
| 统一注意力层 / custom op | `/vllm-workspace/third_party/vllm/vllm/model_executor/layers/attention/attention.py` |
| MUSA FA backend | `/vllm-workspace/vllm_musa/v1/attention/backends/flash_attn.py`、`fa_utils.py` |
| FA3 兼容 API(MATE-FMHA wrapper) | `/usr/local/lib/python3.10/dist-packages/flash_attn_3/interface.py`(shim:`flash_attn_interface.py`) |
| MATE API / 分发 | `/usr/local/lib/python3.10/dist-packages/mate/mha_interface.py` |
| MUBIN 内核分发/启动 | `/usr/local/lib/python3.10/dist-packages/mate/jit/mubin/flash_attention/flash_attention_api.py`、`launcher.py` |
| MUBIN jinja 模板 | `/usr/local/lib/python3.10/dist-packages/mate/data/csrc/templates/mubin/flash_attention/launch_kernel_template.jinja` |
| 预编译内核二进制 | `/usr/local/lib/python3.10/dist-packages/mate_mubin/mubin/flash_attention/fbd1a6df…/mubin/*.o` + `kernel_map.json` |
| 追踪脚本 / 日志 | `/home/wangpengcheng/trace_prefill_attn.py`、`/home/wangpengcheng/prefill_trace.log`(**位于外部容器,本容器不存在**) |

## 9. 校订记录(2026-12-11,按本容器代码复核)

**复核方法**:在本容器(`wangpengcheng_vllm` @ S5000-172.22.162.96)对文档引用的全部 `文件:行号` 与代码片段逐项 grep/sed 比对,并核对 pip 元数据、包版本、内核文件存在性。

**核对通过(未改动)**:

- 调用链整体结构与每一层的行号:qwen3.py:168/238/325 ✓、qwen2.py:419(层调用行)✓、attention.py:218/478/564/764 ✓、kv_transfer_utils.py:40 ✓、flash_attn.py:989(类)/1081(forward)/1212/1244/1282/1334(四个分支)/1247(branch 2/4 调用行)✓、fa_utils.py:38 ✓、flash_attn_3/interface.py:229(def)/277(mate 调用)✓、mate/mha_interface.py:24/230/327-329/505/626/732 ✓、flash_attention_api.py:48 ✓;
- branch 2/4 六项进入条件与注释原文逐字一致 ✓;`cu_seqlens_k=cu_seqlens_q`(无前缀)✓;`unified_kv_cache_update` 写入 paged KV ✓;
- mate auto→mubin/mutlass 分发逻辑(367-391)✓;`skip_kernel_launch_if_dry_run` + `flash_atten_varlen_asm_mubin` 调用(503-512)✓;
- mubin dispatch(kernel_map.json)、launcher 渲染(jinja 模板实存于 `mate/data/csrc/templates/mubin/flash_attention/`)✓;
- 内核文件 `fbd1a6df…/mubin/bf16tce_flash_atten_512_256x128x128_varlen_causal.o` 及同族变体(bf16tce/htce、persistence、192_128 MLA 形状)实存 ✓;
- flash_attn_3 元数据("A Python wrapper of MATE-FMHA"、commit f4342ab、github.com/MooreThreads/mate)✓;顶层 shim `flash_attn_interface.py` 为 re-export ✓;
- 包版本 flash_attn_3 0.2.7+musa、mate 0.2.7、mate-mubin 0.2.7 ✓;vLLM 0.28.0 ✓。

**修正的 6 处**:

1. **vllm_musa 版本**:原文"vllm-musa 0.1.28" → 实际 **0.1.24**(`/vllm-workspace/vllm_musa/__init__.py`);且它是 `/vllm-workspace` 下的源码插件(经 vLLM platform plugin 机制加载),pip 中并无该包;
2. **torchada/_patch.py:2132 的定性**:原文"FA3 接口的 out_dtype backport 补丁层" → 实际为 **`_drop_only_qv` 包装层**(丢弃 FA3 调用中的 `only_qv` 参数,`_patch.py:2128/2171` 挂接);out_dtype backport 是 torchada 针对 `torch.mm/torch.bmm` 的另一补丁,与本链路无关(第 1 节、3.4 节已改);
3. **环境头**:原文"服务器 mccx / driver 3.3.6-server" → mccx 是**容器** hostname(宿主机为 S5000-172.22.162.96/qiyuan);本环境宿主驱动为 **mthreads 5.2.0**(mtgpu build 3df6cad-dirty)、容器 musa runtime 5.2.0,未见任何 "3.3.6-server" 标识(应为产出环境的驱动版本);tvm-ffi 实际为 **0.1.11.post1+musa.1**(非 0.1.11);
4. **`_check_valid_asm_input` 的 headdim 条件不完整**:除"qk==v 且 ≤128"外,还允许 **(qk=192, v=128) 的 MLA 形状**(is_192_128 分支,对应 256x64_192_128_* 内核);并补充 `attention_chunk==0` 条件(第 3.6 节已补;对 Qwen3-8B 128/128 的结论无影响);
5. **外部文件引用加注**:`/home/wangpengcheng/trace_prefill_attn.py`、`prefill_trace.log`、`basic_qwen3_8b.py(.orig)` 均不在本容器(文档由外部容器产出;本容器对应示例脚本为 basic.py / basic_qwen3_8b_nvidia.py / basic_qwen3_8b_moore.py)——第 6/7/8 节已加注;
6. **trace 侧计数标注**:第 2 节的调用计数(468/72/360 等)与第 5 节的 step 结构来自外部容器的 trace 运行,本容器未复测(与代码结构 36 层自洽),已加注说明。

**总体结论**:该文档的调用链分析**准确**——链路结构、行号、分支条件、mate/mubin 机制、内核选择均与本容器代码一致;上述修正均为版本号/环境标识/条件补全/包装层定性等外围信息,不影响主体结论(vLLM → vllm_musa branch 2/4 → FA3 wrapper → MATE auto→mubin → 预编译 TCE varlen_causal 内核)。
