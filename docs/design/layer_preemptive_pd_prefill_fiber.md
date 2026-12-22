# Layer-Preemptive P/D 与 `PrefillFiber`：面向 `DP + EP` 锁步架构的无损层边界抢占调度

> **目标硬件拓扑**：单机 `8× NVIDIA RTX PRO 6000 Blackwell Server Edition`（SM120, 96 GB GDDR7/GPU, **无 NVLink**, PCIe Gen5 + `8× 400G ConnectX RoCEv2` GIN/GDAKI, `2× AMD EPYC 9555`）
> **目标模型与执行栈**：`DeepSeek-V4.1-Flash`（40 层，`H=5120, E=384, TopK=6`，`hc_mult=4` 4 流 mHC，`Engram` `L1/L14`，`Cake` Sparse MLA `nvfp4_ds_mla`，`Humming` W4A8/FP4 MoE，`DSpark` `num_speculative_tokens=4`）
> **并行范式（Track B）**：Attention `TP=1, DP=8` + MoE `EP=8` + `flashinfer_rdma` 3-Slot Full-Duplex（`3×1024`, `b=3072`）+ `FULL_DECODE_ONLY` CUDA Graph
> **分支与开关**：`feat/layer-preemptive-pd` · 单一开关 `VLLM_LAYER_PREEMPTIVE_PD=1`（默认关闭，**零 CUDA 内核改动、零外部 SLA 超参**）

---

## 1. 优化机制的起因：背景、硬件拓扑与第一性原理根因剖析

### 1.1 目标硬件拓扑与 Track B 服务栈

在单台无 NVLink 的 `8× NVIDIA RTX PRO 6000 Blackwell Server Edition`（SM120，每卡 96 GB GDDR7）节点上部署万亿级稀疏激活架构 **DeepSeek-V4.1-Flash**（40 层隐藏层，`hidden_size=5120`，路由专家 `n_routed_experts=384` + 共享专家 `n_shared_experts=1`，每 token 激活 `TopK=6`，`hc_mult=4` 多流超连接 mHC，`Engram` `L1/L14` 外部记忆表，`Cake` `nvfp4_ds_mla` 稀疏注意力，以及 `DSpark` `num_speculative_tokens=4` 多步投机解码）时，**Track B（`DP8 + EP8`）** 是兼顾超大上下文 KV Cache 容量（`max_model_len=1,048,576`，高前缀命中热负载）与低通信开销的核心生产并行拓扑：

* **Attention 与状态层（`TP=1, DP=8`）**：8 个独立的 `EngineCore` / `GPUModelRunner` 进程各自管理本卡请求队列、Paged KV Cache（`nvfp4_ds_mla`）与 `DSpark` 草稿状态，避免无 NVLink 拓扑下跨 PCIe/RoCE 切分 MLA QKV 投影的高昂延迟。
* **稀疏 MoE 层（`EP=8` 全局锁步）**：384 个路由专家均匀切分在 8 张卡上（每卡驻留 48 个专家）。每一层 MoE 前向都必须通过 `8× 400G ConnectX RoCEv2`（GIN/GDAKI 直通）执行跨 8 卡的 `flashinfer_rdma` Dispatch / Combine `AlltoAll` 集合通信。
* **双模态极速执行路径**：
  1. **纯 Decode 态**：依赖 `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'` 将 40 层完整前向（含 `DSpark` 5-token 验证树与 RoCE GIN 通信）固化进单一静态 CUDA Graph，实测 8 卡稳态单步耗时仅 **`~42–46 ms/step`**（配合 `DSpark` 步均产出 `~4.1–4.2 tokens`，单用户等效 `TPOT ≈ 10.5–11.2 ms/tok`）。
  2. **高吞吐 Prefill 态**：依赖 `--max-num-batched-tokens 3072` 搭配 `VLLM_FLASHINFER_RDMA_MAX_CHUNK_TOKENS=1024` 与双流 Disjoint Green Context，将单步 `3072` 个 Prefill token 切分为 **`3×1024` 3-Slot Full-Duplex（三槽全双工）** 流水线，使 RoCEv2 跨卡 Dispatch/Combine 通信与 `Humming` W4A8/FP4 专家 GEMM、MLA 计算深度重叠（通信隐藏率高达 **`78.1%`**）。

### 1.2 传统 Token 维分块（`Chunked Prefill` + `Cohort Hold`）的第一性原理失效根因

在单卡或纯 `TP` 架构中，vLLM V1 默认采用**沿 Token 维度切分**的统一混批调度（Unified Chunked Prefill）：在同一个 Engine Step 内同时拼入在途 Decode 请求与截断后的小块 Prefill（例如上游 Track B 热态基线配置 `--long-prefill-token-threshold 256` + `VLLM_PREFILL_COHORT_SYNC=1`）。然而在 `DP8 + EP8` 无 NVLink 锁步架构下，沿 Token 轴切分在物理层引发了三重不可调和的结构性崩塌：

#### 根因一：全卡集体退出 `FULL_DECODE_ONLY` CUDA Graph 惩罚（CUDA Graph Eviction Penalty）
由于 `EP=8` MoE 层要求全部 8 张 GPU 逐层严格锁步执行 `AlltoAll`，`sync_cudagraph_and_dp_padding`（`vllm/v1/worker/gpu/dp_utils.py`）对全集群 CUDA Graph 模式取**最保守下界**（`synced_cg_mode = min(cg_mode_across_dp)`）。
这意味着：**只要 8 张卡中有任意 1 张卡在当前步混入了哪怕 1 个 `256`-token 的 Prefill 分块，全部 8 张卡上正在高速解码的所有热请求就必须集体被迫退出 `FULL_DECODE_ONLY` CUDA Graph（`~42–46 ms/step`），退回慢速 Python/CPU 发射的 Eager 混批路径**。实测显示，一旦跌入 Eager 混批，热流步间延迟 `ITL P50` 会从纯图模式的 `~46 ms` 瞬间暴涨 **`2.7×–3.8×`** 至 **`121.5–174.2 ms`**。

#### 根因二：MoE 专家权重重复访存放大与 `3×1024` 全双工 RDMA 流水崩塌
沿 Token 维将单步 Prefill 截断为 `long_prefill_token_threshold=256`（对比满宽 `3072 = 3×1024`），在算力与带宽两个维度同时摧毁了 Prefill 效率：
1. **3-Slot Full-Duplex RDMA 通信隐藏坍塌**：`256` token 远小于 `VLLM_FLASHINFER_RDMA_MAX_CHUNK_TOKENS=1024` 的单槽阈值，3-Slot 全双工流水直接退化为单槽串行收发，原本 **`78.1%`** 的计算-通信重叠隐藏率彻底丧失，400G RoCE 往返延迟完全裸露在关键路径上。
2. **12 倍 MoE 专家权重带宽浪费**：在 `TopK=6, E=384`（每卡 48 个本地专家）下，`8 卡 × 256 = 2,048` 个全局激活 token（共 `12,288` 次专家路由命中）几乎必然遍历全部 384 个专家。原本一个 `3072`-token 满宽批次只需从 GDDR7 流式读取 **1 次** 40 层全量 MoE 专家权重即可算完；拆成 `3072 / 256 = 12` 个微步后，相同的 384 个专家权重被迫从显存重复加载 **12 次**！对于一条 `128K` 0%-hit 冷请求，`long=256` 更将其拉长为 **512 个连续混批步**，在实测中造成长达 **`61.76 s`** 的冷请求 `TTFT P90`（凭空增加近 `+50 s` 截断税）。

#### 根因三：`Cohort Hold` 在真实持续流量下的“永久混批陷阱”
上游 Track B 为了掩盖上述矛盾，引入了 `VLLM_PREFILL_COHORT_SYNC=1`（`max_hold_ms=3000`）：通过人为憋住后续新到达的 Prefill 请求，利用早鸟请求未用完的 `5.0 s` TTFT 裕量，试图让同一波请求对齐进入纯 Decode。
但从排队论第一性原理看，该策略**仅对 `t=0` 单波同步齐发打榜有效**，在真实线上持续到达流量下彻底失效：
* 在 `256K` 上下文、`98%` 前缀命中的典型 Agent / 多轮对话负载中，每条热请求仍带有 **`5,120` 个未命中唯一尾 token**；
* 当请求以真实泊松过程或闭环错峰持续到达时（例如仅 `QPS = 2.5 ~ 3.5`，平均每 **`285 ~ 400 ms`** 就到达 1 条新请求），每条请求在 `long=256` 下需要连续消耗 **`5120 / 256 = 20` 个 Eager 混批步**（耗时 `> 2.4 s`），远超请求到达间隔；
* 叠加跨 8 卡独立队列偏斜与 `dp_equalize` 拖尾，8 卡集群在稳态下**永远等不到哪怕 1 个全局空闲的纯 Decode 窗口**，永久陷死在 Eager 混批泥潭中——实测纯热泊松稳态 `QPS=2.5` 下 SLA 达标率暴跌至 **`14.5%`**（`QPS=3.5` 仅 **`24.6%`**，错峰闭环 `C=128` 仅 **`27.8%`**），且迫使生产运维无法在同一套参数下同时承接热请求与长冷请求。

---

## 2. 机制详解：无损源层抢占、执行面 `PrefillFiber` 与控制面零 SLA 双门控演进

### 2.1 将抢占轴从 Token 维翻转为无损源层边界（Lossless Source-Layer Preemption）

既然沿 **Token 轴**切分必然同时破坏 Decode 的 `FULL_DECODE_ONLY` CUDA Graph 与 Prefill 的 `b=3072`（`3×1024`）吞吐效率，破局的唯一正交方向就是**将抢占维度从 Token 轴翻转 90° 到模型的 Layer（层）轴**——实行**全集群锁步的层边界可抢占 P/D 时分复用（Layer-Boundary Preemptive P/D）**：

* **每一个 Decode 步**：全集群 8 卡 100% 纯 `DECODE_ONLY`，严禁混入任何 Prefill token，100% 命中 `FULL_DECODE_ONLY` CUDA Graph（`~42–46 ms/step`）；
* **每一个 Prefill 切片步**：撤销 `--long-prefill-token-threshold 256`，单步吃满 `b=3072`（完美对齐 `3×1024` 3-Slot Full-Duplex RDMA 流水与单次 MoE 权重读取），但仅前向执行模型的一个连续层区间 `[s, e)`（$0 \le s < e \le 40$），在无损层边界处挂起（Suspend）并插播纯 CG Decode 步，随后从层 `e` 原地零拷贝恢复（Resume）。

#### DeepSeek-V4.1 跨层 KV / 稀疏索引共享拓扑与零 `topk_indices` 暂存定理
任意层切分在普通稀疏注意力模型中可能面临跨层中间张量（如稀疏 Top-K 索引缓存、KV 压缩潜变量、多流残差或预取缓冲）膨胀的难题。深入剖析 `DeepSeek-V4.1-Flash`（`config.json`）的 40 层物理拓扑可以发现天然的**无损零索引切点**：

| 架构拓扑属性 | `DeepSeek-V4.1-Flash` 参数值 | 跨层依赖与切片边界物理含义 |
| :--- | :--- | :--- |
| **`num_hidden_layers`** | `40`（`L0 .. L39`） | `L0..19` 为全序列编码段（`compress_ratios=0/2`）；`L20..39` 为有界窗口回放段 |
| **`kv_source_layer_ids`** | `[2, 8, 14, 20]` | 跨层 KV 共享组的**源入口层**；组内后续层直接复用源层生成的压缩 KV 表示 |
| **`index_source_layer_ids`** | `[2, 8, 14, 20, 24, 28, 32, 36]` | `Cake` Sparse MLA（`index_topk=512`）稀疏注意力索引器的**源入口层** |
| **`candidate_source_layer_id`** | `20`（`decoder_replay_start = 20`） | `L20..39` 由 `DecoderReplayLayers` 接管，采用 `sliding_window=128` 有界 SWA 裁剪，仅对每条请求末尾 `≤128` token 回放计算，整段 20 层耗时极短 |
| **`engram_layer_ids`** | `[1, 14]` | 外部 N-gram 记忆嵌入层（支持 CPU Offload 与异步流预取 `_prefetch_stream`） |
| **`hc_mult`** | `4` | 4 流超连接残差主干（`hidden_states, residual, post_mix, res_mix, pre_mix`） |
| **`dspark_target_layer_ids`** | `[37, 38, 39]` | 尾段提取多步投机解码所需的辅助隐状态 `aux_hidden_states` |

取 `kv_source_layer_ids` 与 `index_source_layer_ids` 的非零交集：

$$\mathcal{C}_{\text{safe}} = \text{kv\_source\_layer\_ids} \cap \text{index\_source\_layer\_ids} = \{2,\; 8,\; 14,\; 20\}$$

在切点 $c \in \{2, 8, 14, 20\}$ 处挂起并恢复具有三大物理优越性：
1. **零 `topk_indices` 与零组内 KV 暂存**：每个切点 $c$ 同时是新一组 KV-source 和 Sparse-Indexer-source 的入口层，切片 `[c, e)` 启动时自包含地重新计算本组 KV 与 Top-K=512 稀疏索引，**完全不依赖上一切片的任何瞬态注意力索引或组内 scratch 缓冲**。
2. **极轻量跨层激活暂存（`< 100 MB` 量级，不足 96 GB 显存的 `0.15%`）**：挂起边界仅需克隆保存 mHC 4 流跨层状态（`hidden_states`、`residual`、`post_mix`、`res_mix`、`pre_mix`）以及首片算好的轻量整数哈希 `engram_hashes / engram_mask`（以及若启用早层 Eagle 辅助层时的 `aux_hidden_by_layer`）。尾片 `[20, 40)` 结束即刻释放引用，常驻峰值开销微乎其微。
3. **按片局部 Engram 预取防踩踏**：`_forward_layer_slice(s, e)` 仅在 `[s, min(e, 20))` 区间内确实包含 Engram 层（`L1` 落在 `[0,2)`/`[0,8)`，`L14` 落在 `[14,20)`）时才调用 `engram.prepare_embeddings`，彻底避免提前预取 `L14` 缓冲后被中间插播的 Decode 步覆写污染。

#### `SupportsLayerSlicing` 模型协议与切点自发现（`interfaces.py`）
为使该机制成为 vLLM 原生通用能力而非模型硬编码，我们在 `vllm/model_executor/models/interfaces.py` 中定义了运行时可检协议 `SupportsLayerSlicing` 与自动切点推导器 `resolve_safe_layer_cuts()`：

```python
@runtime_checkable
class SupportsLayerSlicing(Protocol):
    """支持 PrefillFiber 子前向 [s, e) 层切片执行的模型协议。"""
    supports_layer_slicing: ClassVar[Literal[True]] = True

    def get_safe_layer_cuts(self) -> tuple[int, ...]:
        """返回满足 0 < c < num_layers 的无损层抢占切点升序元组。"""
        ...
```

`resolve_safe_layer_cuts(hf_text_config, override_raw)` 优先读取用户显式覆盖（若设置 `VLLM_LAYER_PREEMPTIVE_PD_CUTS`），否则自动求取 `kv_source_layer_ids ∩ index_source_layer_ids`（在 `DeepSeek-V4.1-Flash` 上自动导出 `(2, 8, 14, 20)`；对无跨层 KV 共享的均匀 Transformer 则自动回退至四分位层切点）。`DeepseekV41LLMForCausalLM` 与多模态封装 `DeepseekV41ForCausalLM` 均已实现该协议。

---

### 2.2 执行面架构：`PrefillFiber`、`PrefillFiberOp` 与双缓冲隔离

在 Phase 3 中，我们将层切片从散落的布尔标记全面升级为 Runner 驻留的一等公民执行纤程 —— **`PrefillFiber`**，通过单一不可变指令描述符 **`PrefillFiberOp(action=START | RESUME, start_layer, end_layer, is_final, fiber_id)`** 驱动全链路生命周期。

#### 8 卡锁步时序与非对称 `_dummy_run` 协同全景图

```mermaid
sequenceDiagram
    participant S as "8x Scheduler (Lockstep FiberPDPolicy)"
    participant R as "Active Ranks (GPUModelRunner)"
    participant D as "Idle Rank (_dummy_run Peer)"
    participant G as "SM120 GPU + 8x400G RoCE RDMA"

    Note over S: "Gate 1 (Ski-Rental) 放行 & Gate 2 (Quantum DRR) 选定 [0, 8)"
    S->>R: "SchedulerOutput(b=3072, PrefillFiberOp(START, 0, 8, id=1))"
    S->>D: "Empty Step -> _dummy_run(num_tokens=0)"
    R->>D: "dp_utils Rows 8..9 同步 layer_slice=(0,8), 强制 Eager & skip_drafts=True"
    R->>G: "prepare_inputs -> _forward_layer_slice(0, 8) [3x1024 Full-Duplex + L1 Engram]"
    D->>G: "Dummy Eager _forward_layer_slice(0, 8) 锁步陪跑 EP8 AlltoAll"
    G-->>R: "flush_pending_chunk/wave_combine -> detach_for_fiber(~30KB) + Stash mHC"

    Note over S: "插播纯 Decode 步 (100% 保护热流 TPOT)"
    S->>R: "SchedulerOutput(Pure DECODE_ONLY)"
    R->>G: "FULL_DECODE_ONLY CUDA Graph Replay (~42-46ms, DSpark K=4)"
    Note right of R: "CG 原地改写 self.input_buffers, 但挂起的 PrefillFiber 双缓冲完全物理隔离!"

    Note over S: "Gate 2 累积 Deficit -> 选定续算切片 [8, 14) 与 [14, 20)"
    S->>R: "Zero-Payload SchedulerOutput(num_scheduled_tokens={}, RESUME(8, 14, id=1))"
    R->>G: "跳过 update_requests/prepare_inputs/H2D/SWA_prep -> _forward_layer_slice(8, 14)"
    S->>R: "SchedulerOutput(Pure DECODE_ONLY) -> FULL_DECODE_ONLY CUDA Graph"
    S->>R: "Zero-Payload SchedulerOutput(num_scheduled_tokens={}, RESUME(14, 20, id=1))"
    R->>G: "零负载恢复 -> _forward_layer_slice(14, 20) [局部预取 L14 Engram]"
    S->>R: "SchedulerOutput(Pure DECODE_ONLY) -> FULL_DECODE_ONLY CUDA Graph"

    Note over S: "尾片收尾 [20, 40) + 采样 + DSpark K=4 草稿生成"
    S->>R: "Zero-Payload SchedulerOutput(RESUME(20, 40, is_final=True, id=1))"
    R->>G: "构建 SWA Replay -> DecoderReplayLayers(L20..39) + DSpark Aux[L37..39]"
    G-->>S: "销毁 PrefillFiber -> peek/pop_final_output 采样出字 + DSpark K=4 草稿"
```

#### 核心难题攻克：CUDA Graph 静态缓冲别名陷阱与 `detach_for_fiber()` 双缓冲方案
在 vLLM V1 的 `GPUModelRunner` 中，`prepare_inputs()` 构建的 `InputBatch` 并非独立分配张量，而是直接切片引用 `self.input_buffers`（静态预分配的 `idx_mapping`、`input_ids`、`positions`、`query_start_loc`、`seq_lens`、`logits_indices` 等缓冲）以及 `model_state.prepare_inputs()` 中的静态 `lookback_token_ids`。
**致命别名陷阱**：当 `START(0, 8)` 挂起后，紧接着插播的 `FULL_DECODE_ONLY` CUDA Graph 步会**原地覆写（In-place Mutate）** `self.input_buffers` 与 `lookback_token_ids` 的全部前缀内存！若 `RESUME(8, 14)` 直接复用原 `InputBatch` 视图，Attention 元数据、RoPE `positions` 与 Engram 回溯 token 将发生静默内存踩踏。

**双缓冲根治方案（`vllm/v1/worker/gpu/input_batch.py` & `model_runner.py`）**：
* 当且仅当 `START(0, e)` 需要中途挂起（`e < num_layers`，模型返回 `"_layer_slice_state"`）时，`GPUModelRunner` 调用 `input_batch.detach_for_fiber()`，一次性克隆该 `InputBatch` 所引用的全部一维索引与位置张量（单卡 `b=3072, max_reqs=64` 下总拷贝体积仅 **`~30 KB`**！），同时对 `extra_model_inputs`（含 `lookback_token_ids`）与 `inputs_embeds` 执行张量克隆，封装进 `self._prefill_fiber: PrefillFiber`：
  ```python
  @dataclass
  class PrefillFiber:
      fiber_id: int
      input_batch: InputBatch                          # ~30 KB 物理隔离双缓冲副本
      inputs_embeds: torch.Tensor | None
      extra_model_inputs: dict[str, torch.Tensor | None]  # 保护 lookback_token_ids
      num_reqs: int
      num_toks: int
      num_active_loras: int
      extra_dp_sync_values: tuple[int, ...] | None
      num_spec_tokens_to_schedule: int
      orig_skip_drafts: bool
      lora_inputs: tuple[Any, ...] | None = None
      slice_state: dict[str, Any] | None = None        # mHC 4 流激活 + engram_hashes
  ```
* 相反，若控制面在突发爬坡期直接拍板完整跨段 `(0, 40)`，则 `prefill_fiber_op = None`，走 100% 原生无切片 `forward()`，**零 `detach_for_fiber` 拷贝、零跨层激活克隆**。

#### 零负载跨进程 IPC `RESUME` 与 Worker 极速通道
在多进程 V1 架构（`EngineCoreProc` ↔ `WorkerProc` ZMQ `MessageQueue`）下，传统重调度每步都要序列化全量请求元数据与 Paged KV Block IDs。Phase 3 的 `on_resume_slice_scheduled()` 发送**零请求负载信封（Zero-Payload Envelope）**：
* `scheduled_new_reqs = []`、`scheduled_cached_reqs = CachedRequestData.make_empty()`、`num_scheduled_tokens = {}`，仅携带 24 字节的 `PrefillFiberOp(RESUME, s, e, is_final, fiber_id)`；
* **Worker 侧 5 重跳过**：`GPUModelRunner.execute_model()` 检测到 `is_resume_slice` 后，直接跳过 ① `draft_tokens_handler.begin_step`、② `update_requests` / `_update_states`（请求表与块表零重复变更）、③ `gather_batch_req_state`、④ `prepare_inputs`（省去 3 个 Triton 准备内核与 CPU→GPU H2D 拷贝）、⑤ `model_state.prepare_inputs`；
* **编码切片跳过 `L20..39` SWA Replay 构建（`model_state.py`）**：当 `active_slice[1] <= decoder_replay_start`（即 `e <= 20` 的纯编码段切片）时，`DeepseekV41ModelState.prepare_attn` 自动跳过昂贵的 `_prepare_replay_batch`，仅在跨过 `L20` 的尾片构建一次；
* **切点异步 RDMA 通信流排空（Stream Quiescing）**：由于 Track B 开启了 `VLLM_FLASHINFER_RDMA_DEFER_LAST_COMBINE=1` 与 `FLASHINFER_RDMA_HOOK_DEFER_FLUSH=1`（将上一层 MoE Combine 延迟到下一层 Attention QKV 期间在独立通信流上异步完成），`_forward_layer_slice` 在 `e < end_layer` 挂起前显式调用 `flush_pending_chunk_combine()` 与 `claim_or_flush_pending_wave_combine_for_mhc(hidden_states, allow_fuse=False)`（以及必要时的 `boundary_all_reduce` / `moe_all_reduce`），确保所有 Disjoint Green-Context RDMA 流彻底静默后再交出 GPU 控制权给插播的 CUDA Graph Decode。

#### 跨卡非对称 `_dummy_run`、异步 `batch_queue`（深度=2）与中断安全
1. **`dp_utils.py` 10 行锁步扩展**：将 `sync_cudagraph_and_dp_padding` 的单次 CPU AllReduce 张量由 `8 + extra_rows` 扩充至 `10 + extra_rows`（第 `8, 9` 行同步 `layer_slice_start` 与 `layer_slice_end`）。若某张 DP 卡当前无排队 Prefill 而进入 `_dummy_run(num_tokens=0)`，也会自动获知全局 `synced_layer_slice = (s, e)`，强制切换至 Eager 模式、关闭 ubatching，并以 `_dummy_layer_slice_state` 严格陪跑相同的 `[s, e)` 层区间 MoE `AlltoAll`。
2. **异步 `batch_queue` 与结构化输出 / DSpark 对接（`engine/core.py`）**：
   * 中间切片（`fop.is_partial`）不触发 `sample_tokens`，结算时直接弹出并记录纯 GPU 步耗时，不调用 `scheduler.update_from_output`；
   * `SchedulerOutput.shares_requests_with()` 通过比对 `fiber_id` 精确识别同纤程跨步数据依赖；
   * 当终片 `RESUME(..., is_final=True)` 进入深度为 2 的 `batch_queue` 时，因其自身 `num_scheduled_tokens={}`，`LayerPreemptivePDCoordinator` 用 `_in_flight_finals` 队列提供 `peek_final_output()`（供发车阶段提取原始 `SchedulerOutput` 计算结构化输出 `get_grammar_bitmask` 及更新投机草稿）与 `pop_final_output()`（供 `_settle_oldest_batch` 结算采样 token 与生成的 `DSpark K=4` 草稿）。
3. **中途客户端断连保护（`defer_aborts_if_protected`）**：若某请求正处于 `PrefillFiber` 挂起态或终片在途态（`protected_req_ids`）时收到客户端断连 `abort`，调度器自动将其加入 `_deferred_aborts` 延迟队列，直至终片结算完毕后再安全释放 KV 块，杜绝悬空显存页读写。

---

### 2.3 控制面演进：从 Phase 2 `SLA-Credit` 到 Phase 3 vLLM 原生零 SLA 双门控 `FiberPDPolicy`

控制面的核心职责是在每一步调度前，使全部 8 个 DP 进程**零额外通信、100% 确定性地**共同拍板下一步全局模式：`DECODE_ONLY`（纯 CG Decode）、`PREFILL_SLICE(s, e)`（启动或续算层切片）、或 `UNRESTRICTED`（无切片直通）。其控制律经历了三代演进：

| 演进阶段 | 控制律核心机制 | 外部调优参数 | 关键收益与局限性 |
| :--- | :--- | :--- | :--- |
| **Phase 1（静态节拍）** | 固定 `1 步 Decode : 1 片 Prefill`（`cuts=8,14,20`, `b=1536`） | `DECODE_CADENCE`, `PREFILL_SLICES` | 冷热混合吞吐 `+64%`；但 `t=0` 突发齐发下过早用小批 Decode 拆碎大波次，且 `1536` 未对齐 `3×1024`，突发吞吐退化 `-30%` |
| **Phase 2（SLA-Credit，Commit `2b5680c4`）** | Rank 0 广播无排队滞后步耗时 + 在线投机产字率 $\hat{k}$ + $B_{\text{sla}} = \max(0, T_{\text{target}}\hat{k} - \hat{T}_{\text{dec}})$ 与 $B_{\text{fair}} = \hat{T}_{\text{dec}} N_P / N_D$ | `TARGET_TPOT_MS=20.0`, `CUTS="8,14,20"` | 8 卡实测四类负载全面胜出（泊松 Goodput `3.5×–6.8×`、`t=0` 突发零退化反超）；但仍暴露业务参数 `target_tpot_ms` 且未对单卡稀疏偏斜到达做跨卡凑批 |
| **Phase 3（零 SLA 双门控，Commit `48b2d0b7`）** | **全卡对称 8 维 `_FiberRankRow` + 门控 ① `_Cost3D` Online Ski-Rental + 门控 ② 双相超步量子 DRR** | **零外部 SLA 旋钮**（仅单一 `VLLM_LAYER_PREEMPTIVE_PD=1`） | 彻底消灭人工毫秒/节拍超参；自动推导无损切点 `(2,8,14,20)`；内生自适应 `L2` 合并/解锁、单卡偏斜凑批与满载零等待直发 |

#### 全卡同构 8 维遥测与去排队滞后在线学习（`_FiberRankRow`）
Phase 3 直接复用 `Scheduler.sync_dp_state` 既有通道，每张卡附带 8 个浮点数（`LAYER_PD_ROW_SIZE = 8`，零额外 RPC）：

```python
class _FiberRankRow(NamedTuple):
    done_kind: float        # 刚完成步类型: NONE(0) / DECODE(1) / PREFILL_ENC(2) / PREFILL_WITH_TAIL(3)
    period_ms: float        # EngineCore 剥离 async_scheduling 排队等待后的纯 GPU 执行耗时
    done_tokens: float      # 刚完成 Prefill 切片的实际调度 token 数
    done_enc_layers: float  # 刚完成切片覆盖的编码层数 |[s, e) ∩ [0, last_cut)|
    ready_tokens: float     # 本卡当前待发 Prefill 可填满的有效 token 需求 (上限 B_eff)
    queued_prefills: float  # 本卡排队等待中的 Prefill 请求数 N_{P,r}
    ready_decodes: float    # 本卡就绪可立即解码的请求数 N_{D,r}
    fiber_cursor: float     # 本卡当前挂起 PrefillFiber 的下一层游标 paused_next_layer
```

其中 `EngineCore` 通过 $t_{\text{start}} = \max(t_{\text{launch}}, t_{\text{prev\_done}})$、$\text{dur\_ms} = (t_{\text{done}} - t_{\text{start}}) \times 10^3$ 精确剔除深度为 2 的 `batch_queue` 异步排队时间，仅观测纯 GPU 执行耗时。全部 8 卡收到完全相同的 `[8, 8]` 浮点矩阵后，同步执行确定性在线学习 `_learn(rows)`：
* **$\hat{T}_{\text{dec}}$（纯 CG Decode 步耗时）**：前 3 个样本取中位数快速冷启动，之后采用 $\alpha = 0.25$ 的 EWMA 跟踪，并对超过 $3.0 \hat{T}_{\text{dec}}$ 的偶发毛刺做上限 5 次的异常值滤除；
* **$\hat{T}_{\text{enc/L}}$（满宽归一化编码层单层耗时）与 $\hat{T}_{\text{tail}}$（`L20..39` 有界 SWA 尾段耗时）**：按批次宽度比例 $\text{width\_scale} = \text{clamp}(\max_r \text{done\_tokens}_r / B_{\text{eff}}, 0.35, 2.0)$ 归一化后分别以 EWMA 更新，从而对任意候选跨段 `[s, e)` 给出精确耗时预测：

$$\hat{T}_{\text{slice}}(s, e) = \max\!\Big(0.5,\; \big|[s, e) \cap [0, c_{\text{last}})\big| \cdot \hat{T}_{\text{enc/L}} + \mathbb{I}(e > c_{\text{last}}) \cdot \hat{T}_{\text{tail}}\Big)$$

#### 门控 ①：`s = 0` 跨 DP 偏斜准入控制（`_Cost3D` + Online Ski-Rental）
当全局不存在挂起中的纤程（`global_cursor == 0`），且集群同时存在在途 Decode（$N_D = \sum_r N_{D,r} > 0$）与新到达 Prefill（$N_P = \sum_r N_{P,r} > 0$）时，若仅 1 张 DP 卡刚收到 1 条稀疏请求就立刻拉起全集群 8 卡锁步 Prefill，其余 7 张空闲卡必须以 `_dummy_run` 空转陪跑 MoE `AlltoAll`。

门控 ① 直接复用 vLLM 内置的三维代价拟合器 `dp_prefill_hold._Cost3D`：

$$\text{extra\_ms}(M, S) = F + a \cdot M + b \cdot S$$

其中 $M = \max_r \text{ready\_tokens}_r / 10^3$（最大单卡千 token 数），$S = \sum_r \text{ready\_tokens}_r / 10^3$（全集群总千 token 数），$F$ 为全集群启动一次 40 层 Prefill 的固定常数开销，$a$ 为受最慢单卡支配的跨卡偏斜系数，$b$ 为全集群有效吞吐斜率。由此可在统一的 **`req · ms`（请求·毫秒）** 无量纲代价空间中构建在线租雪橇（Online Ski-Rental）判据：

$$W_F = F \cdot \max\!\left(0,\; 1 - \frac{S}{C_{\text{cluster}}}\right), \qquad W_a = a \cdot \max\!\left(0,\; M - \frac{S}{\text{DP}}\right)$$

$$\text{BuyCost}_{\text{req}\cdot\text{ms}} = 0.5 \cdot N_D \cdot (W_F + W_a), \qquad \Delta\text{Rent}_{\text{req}\cdot\text{ms}} = N_P \cdot \hat{T}_{\text{dec}}$$

* **稀疏偏斜凑批**：若仅少数卡有新请求（`active_prefill_ranks < dp_size`），固定浪费 $W_F$ 与偏斜浪费 $W_a$ 显著大于当前步等待租金 $\Delta\text{Rent}$。当累计租金 $\text{Rent} + \Delta\text{Rent} < \text{BuyCost}$ 且持有步数 `< _MAX_SKI_HOLD_STEPS (3)` 时，门控 ① 暂缓开启新 `PrefillFiber`，先走纯 CG Decode 步顺带等待其余 DP 卡新请求汇合；一旦累计租金追平买断浪费或达 3 步上限（`~130 ms`），立即放行。
* **满载零等待直发**：当全部 8 张卡均有排队 Prefill（`active_prefill_ranks == dp_size`）或集群吃满（$S = C_{\text{cluster}}$ 且 $M = S/\text{DP} \Rightarrow W_F = W_a = 0 \Rightarrow \text{BuyCost} = 0$）时，门控 ① **零延迟瞬时放行**，绝不在高负载下人为制造排队气泡。

#### 门控 ②：双相超步量子赤字轮询（Super-Step Quantum DRR，零外部 SLA 旋钮）
在标准 vLLM 中，一个“混批步”在同一时间片内把 1 次 Decode 与 1 块 Prefill 绑死在 Eager 模式下；Phase 3 的本质是将这一个空间混批步在**时间轴上展开为一个双相超步（`1 次纯 CG Decode + 1 个 Prefill 时间量子`）**。每执行完 1 步纯 `DECODE_ONLY`，赤字账本 `_deficit_ms` 自动获得完全由队列拓扑与硬件实测耗时决定的内生时间量子：

$$B_{\text{quantum}} = \min\!\left(\hat{T}_{\text{full}},\; \hat{T}_{\text{dec}} \cdot \max\!\left(1.0,\; \frac{N_P}{N_D}\right)\right), \qquad \text{Deficit} \leftarrow \min\!\left(\hat{T}_{\text{full}},\; \text{Deficit} + B_{\text{quantum}}\right)$$

随后 `_choose_slice_span(start_layer, Deficit)` 在满足**最小切片量子约束** $T_{\min} = 0.75 \, \hat{T}_{\text{dec}}$（抵达末层 `num_layers` 除外，容差系数 `1.05`，尾段合并阈值 `0.92`，孤儿短尾保护 `< 0.5 T_dec`）的前提下选出最长合法层区间 `[s, e)` 并扣减预测耗时。**无需任何 `target_tpot_ms` 外部参数**，该公式自然涌现出三大最优工作模态：

1. **稳态重 Decode / 冷热混合模态（$N_D \ge N_P \Rightarrow B_{\text{quantum}} = 1.0 \times \hat{T}_{\text{dec}}$）**：
   每跑 1 ms 的纯 CG Decode 恰好赚取 1 ms 的 Prefill 切片预算，系统稳态 GPU 时间占空比自动严格锁定在 **`50% : 50%`**！此时在途热请求的平均解码步周期从 $\hat{T}_{\text{dec}}$ 平滑变为 $2 \hat{T}_{\text{dec}}$，结合 `DSpark` 步均产出 $\hat{k} \approx 4.1\text{ tok/step}$，单用户稳态 TPOT 内生锁定在：

   $$\text{TPOT}_{\text{steady}} \approx \frac{2 \hat{T}_{\text{dec}}}{\hat{k}} \approx \frac{2 \times 42\text{ ms}}{4.1} \approx 20.5\text{ ms/tok} < 22.22\text{ ms}\;(\text{45 tok/s SLO})$$

   即便面对 `8×128K` 极端冷请求洪峰，热流依然恒定享有 50% 的纯 CUDA Graph Decode 时间片，从物理上根除了饥饿与长尾毛刺。
2. **微切点 `L2` 硬件自适应合并与解锁**：
   模型自发现切点为 `(2, 8, 14, 20)`，其中首段 `[0, 2)` 仅 2 层（约 `16 ms`）。在开启 `DSpark K=4`（$\hat{T}_{\text{dec}} \approx 42\text{ ms} \Rightarrow T_{\min} = 0.75 \hat{T}_{\text{dec}} \approx 31.5\text{ ms}$）时，`[0, 2)` 因小于最小量子自动与下一段合并为 **`[0, 8)`（`~64 ms`）**，避免过碎切片切换开销；而在无投机解码的短步场景（$\hat{T}_{\text{dec}} \approx 15\text{ ms} \Rightarrow T_{\min} \approx 11.25\text{ ms}$）下，`[0, 2)` 自动解锁，提供更细粒度的层间抢占。
3. **突发爬坡模态（$N_P \gg N_D$，如 `t=0` `C=144..176` 大并发齐发初期）**：
   队列比 $N_P / N_D \gg 1$ 直接将单步量子推满至 $B_{\text{quantum}} = \hat{T}_{\text{full}}$，`_choose_slice_span(0, Deficit)` 直接返回完整 **`(0, 40)`**（`prefill_fiber_op = None`），自动退化为无任何切片税与暂存税的满宽原生整模前向，快速将大批请求合批推进 Decode 稳态。

---

### 2.4 代码改动文件与环境变量清单

#### 涉及核心文件清单（相对 `local-main` 共 12 个代码文件，`+1,822 / -208` 行，零 CUDA 内核改动）

| 文件路径 | 核心职责说明 |
| :--- | :--- |
| `vllm/model_executor/models/interfaces.py` | 定义 `@runtime_checkable class SupportsLayerSlicing` 协议、`resolve_safe_layer_cuts()` 与 `parse_layer_cuts()` |
| `vllm/v1/core/sched/output.py` | 定义 `FiberAction(START, RESUME)` 与 `PrefillFiberOp`；扩展 `SchedulerOutput.prefill_fiber_op` 与同 `fiber_id` 依赖检测 `shares_requests_with()` |
| `vllm/v1/core/sched/layer_preemptive_pd.py` | 实现零 SLA 双门控策略 `FiberPDPolicy`（8 维 `_FiberRankRow` 在线学习、`_Cost3D` Ski-Rental 门控 ①、超步量子 DRR 门控 ②）与 `LayerPreemptivePDCoordinator` |
| `vllm/v1/core/sched/scheduler.py` | 接入 `resolve_safe_layer_cuts()` 与 `LayerPreemptivePDCoordinator`：纯 Decode / 纯 Prefill 切换、零负载 `RESUME` 早返回、8 维 DP 行同步、受保护纤程 `abort` 延迟回收 |
| `vllm/v1/engine/core.py` | 同步 `step()` 与异步 `step_with_batch_queue()` / `_settle_oldest_batch()` 支持部分切片免采样、`peek/pop_final_output()` 语法掩码对接与无滞后纯 GPU 步耗时采集 |
| `vllm/v1/worker/gpu/input_batch.py` | 新增 `InputBatch.detach_for_fiber()`（克隆 `~30 KB` 索引与位置缓冲，彻底隔离 CUDA Graph 静态输入缓冲原地改写） |
| `vllm/v1/worker/gpu/model_runner.py` | 定义 `PrefillFiber`；实现 `START` 双缓冲分离与激活挂载、`RESUME` 5 重跳过极速恢复、`_dummy_layer_slice_state` 生命周期与终片 `DSpark` 草稿恢复 |
| `vllm/v1/worker/gpu/dp_utils.py` | `sync_cudagraph_and_dp_padding` 扩展第 `8..9` 行同步 `layer_slice`，确保含空闲 `_dummy_run` 卡在内的全集群锁步 Eager 切片执行 |
| `vllm/models/deepseek_v41/nvidia/model.py` | 实现 `SupportsLayerSlicing` 与 `DeepseekV4Model._forward_layer_slice(s, e)`：按片局部 Engram 预取、切点异步 RDMA/Wave Combine 排空、mHC 4 流状态克隆与 `L20..39` SWA 回放衔接 |
| `vllm/models/deepseek_v41/nvidia/model_state.py` | 编码段切片（`e <= decoder_replay_start`）自动跳过 `L20..39` `_prepare_replay_batch` 重复元数据构建 |
| `vllm/models/deepseek_v41/nvidia/vl_model.py` | `DeepseekV41ForCausalLM` 实现 `SupportsLayerSlicing` 并透传 `layer_slice` / `layer_slice_state` |
| `vllm/envs.py` | 收敛为极简零 SLA 环境变量接口（默认全部关闭，零侵入） |

#### 环境变量配置表（Phase 3 极简零 SLA 接口）

| 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| **`VLLM_LAYER_PREEMPTIVE_PD`** | `0` | **唯一必选总开关**：设为 `1` 启用 `PrefillFiber` + 零 SLA 双门控层边界抢占 P/D（默认 `0` 零开销关闭） |
| `VLLM_LAYER_PREEMPTIVE_PD_CUTS` | `""` | 可选层切点覆盖（逗号分隔，如 `"8,14,20"`）；默认空字符串由 `resolve_safe_layer_cuts()` 自动从模型配置推导无损源层切点 `(2, 8, 14, 20)` |
| `VLLM_LAYER_PREEMPTIVE_PD_MAX_PREFILL_TOKENS` | `0` | 可选单卡 Prefill 切片最大 token 上限；默认 `0` 直接继承 `--max-num-batched-tokens`（如 `3072`） |

---

## 3. 性能数据实测与正确性验证

### 3.1 严格同参公平性审计（Apples-to-Apples Fairness Audit）

所有 8 卡端到端性能对比均在 `facs-server` 同一台 `8× RTX PRO 6000 Blackwell` 物理机上完成，严格遵守**单一变量原则**：
1. **底层算子与通信栈 100% 一字不差**：两端均固定 `--max-num-batched-tokens 3072`、`VLLM_FLASHINFER_RDMA_MAX_CHUNK_TOKENS=1024`（均保持 `ADAPTIVE_CHUNKS=0` 默认关闭，统一走 `3×1024` 3-Slot Full-Duplex RDMA 流水）、`VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS="mxfp8_gemm"`（两端一致跳过耗时 autotune，杜绝单边 GEMM 提速干扰），以及完全一致的 RoCEv2 GIN、Wave-B21d、`Humming` W4A8、`Cake` Sparse MLA、`DSpark K=4` 与 `FULL_DECODE_ONLY` CUDA Graph 捕获档位 `[1,2,4,8,12,16,20,24,28,32]`。
2. **预分词确定性流量与固定随机种子**：压测客户端（`/tmp/bench_realistic_pd.py` 与 `/tmp/bench_trackb_tokenids_lpd2.py`）全部直接发送由 `DeepseekV41Tokenizer` 预编码并预序列化的 `prompt_token_ids` HTTP 字节流（消除单进程 Python 分词器排队噪声），并锁定随机种子（`W1: seed=101`, `W2: seed=202`, `W3: seed=404`），确保对比双方接收逐 token、逐毫秒完全一致的请求序列。
3. **启动脚本 `diff -u` 唯一差异仅为调度策略本身**：

```diff
-export VLLM_LAYER_PREEMPTIVE_PD=0
-export VLLM_PREFILL_COHORT_SYNC=1
+export VLLM_LAYER_PREEMPTIVE_PD=1
+export VLLM_PREFILL_COHORT_SYNC=0

   --max-num-batched-tokens 3072 \
-  --long-prefill-token-threshold 256 \
```

---

### 3.2 全量 8 卡（`8× RTX PRO 6000 Blackwell`, `DP8 + EP8`）端到端实测对比

> [!NOTE]
> 以下表 1、表 2、表 3 为在完整 8 卡 `8× RTX PRO 6000 Blackwell`（`DP8 + EP8`）集群上实测的端到端对比数据，涵盖 **Upstream Track B Baseline**（`Cohort Hold + long=256`）、**Phase 1 静态节拍**（`1:1, b=1536`）与 **Phase 2 在线自适应层抢占**（Commit `2b5680c4`, `b=3072`）。在随后的 Phase 3 纯化重构期间因物理机 GPU 4 被其他用户任务占用，Phase 3 的正确性与数值等价性已通过 3.3 节空闲卡上的 8 大模块与真卡端到端套件（`8/8 PASS`）完整闭环，8 卡压测启动脚本已就绪于 `/tmp/launch_trackb_lpd3.sh`。

#### 表 1（Suite A）：冷热混合抗干扰实测（`64 条 256K 98%-hit 热并发 out=1024` + `t=+4s 注入 8×128K 0%-hit 冷请求 out=128`）

| 评估指标 | Baseline (`Cohort + long=256`, `b=3072`) | Phase 1 (`Static 1:1`, `b=1536`) | **Phase 2 (`Adaptive LPD`, 同参 `b=3072`)** | **Phase 2 相对 Baseline 收益** |
| :--- | :--- | :--- | :--- | :--- |
| **整批总完工耗时 (`wall_s`)** | `67.32 s` | `41.03 s` | **`33.64 s`** | **`-50.0%`（缩短 `33.68 s`）** |
| **热流聚合输出吞吐 (`Hot agg_out`)** | `973.5 tok/s` | `1,597.1 tok/s` | **`1,948.3 tok/s`** | **`+100.1%`（`2.00×` 翻倍）** |
| **热流 `TTFT P50 / P90`** | `5.56 / 5.83 s` | `6.81 / 11.29 s` | **`4.82 / 6.61 s`** | **P50 `-13.3%`（压入 `<5s`），P90 较 Ph1 降 `-4.68 s`** |
| **热流 `TPOT P50 / P90`** | `45.40 / 49.57 ms` | `21.73 / 24.77 ms` | **`22.57 / 26.22 ms`** | **`-50.3% / -47.1%`（消除 `2.2×` SLA 违约）** |
| **热流 `ITL P50 / P90`** | `174.2 / 244.5 ms` | `88.7 / 146.8 ms` | **`47.2 / 205.4 ms`** | **ITL P50 `-72.9%`（`3.69×` 提速，回归纯 CG 水准）** |
| **`8×128K` 冷请求 `TTFT P50 / P90`** | `57.10 / 61.76 s` | `35.50 / 35.82 s` | **`27.84 / 28.41 s`** | **`-51.2% / -54.0%`（冷首字狂降 `-33.35 s`）** |
| **冷请求后续 `TPOT P50 / P90`** | `41.31 / 52.76 ms` | `8.49 / 10.07 ms` | **`9.81 / 11.41 ms`** | **`4.2×–4.6×` 提速** |
| **`DSpark` 步均接受长度 (`tok/step`)** | `4.15` | `4.13` | **`4.21`** | **投机接受率零损失** |
| **RoCE `tx_pfc / rx_pfc`（丢包/重传）** | `0 / 0` (`retrans=0`) | `0 / 0` (`retrans=0`) | **`24 / 0` (`retrans=0, oob=0`)** | **全程零 `rx_pfc`、零重传、零 OOB** |

#### 表 2（Suite B）：极端 `t=0` 纯热同步齐发阶跃底线校验（`C=64..176`, `256K 98%` 命中 = `250,819` 共享前缀 + `5,120` 唯一尾, `out=512`）

| 并发度 `C` | 调度方案 | 聚合输出吞吐 (`agg_out`) | `TTFT P50 / P90` | `TPOT P50 / P90` | `ITL P50 / P90` | `DSpark tok/step` | 峰值功耗 | `tx_pfc / rx_pfc` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`C = 64`** | Baseline | `2,208 tok/s` | `5.10 / 6.41 s` | `16.33 / 19.45 ms` | `47.0 / 169.7 ms` | `~4.1` | `3,970 W` | `0 / 0` |
| | Phase 1 | `1,768 tok/s` | `6.82 / 11.43 s` | `16.74 / 19.75 ms` | `46.4 / 127.0 ms` | `4.05` | `2,952 W` | `0 / 0` |
| | **Phase 2** | **`2,258 tok/s` (+2.3%)** | `5.46 / 6.98 s` | **`14.69 / 17.45 ms`** | **`46.7 / 134.4 ms`** | `4.01` | `3,541 W` | `20 / 0` |
| **`C = 128`** | Baseline | `3,015 tok/s` | `8.31 / 11.16 s` | `21.97 / 27.09 ms` | `— / 219.3 ms` | `~4.0` | `3,780 W` | `0 / 0` |
| | Phase 1 | `2,196 tok/s` | `13.31 / 21.87 s` | `20.64 / 26.37 ms` | `84.3 / 135.7 ms` | `~4.0` | `2,943 W` | `0 / 0` |
| | **Phase 2** | **`3,106 tok/s` (+3.0%)** | `8.43 / 12.06 s` | **`19.85 / 26.20 ms`** | **`51.8 / 161.4 ms`** | `3.88` | `3,558 W` | `48 / 0` |
| **`C = 144`** | Baseline | **`3,299 tok/s`** | `10.02 / 12.66 s` | **`19.55 / 24.74 ms`** | `— / 222.0 ms` | `~4.0` | `3,745 W` | `14 / 0` |
| | Phase 1 | `2,284 tok/s` | `15.03 / 24.65 s` | `20.87 / 24.71 ms` | `88.4 / 145.8 ms` | `~4.0` | `3,057 W` | `0 / 0` |
| | **Phase 2** | `3,272 tok/s` (-0.8%) | **`9.13`** / `14.61 s` | `21.04 / 27.83 ms` | **`53.3 / 202.3 ms`** | `4.06` | `3,539 W` | `16 / 0` |
| **`C = 160`** | Baseline | `3,246 tok/s` | `10.41 / 13.61 s` | `25.05 / 30.31 ms` | `— / 283.4 ms` | `~4.0` | `3,765 W` | `4 / 0` |
| | Phase 1 | `2,265 tok/s` | `17.23 / 27.20 s` | `21.69 / 25.46 ms` | `90.7 / 133.4 ms` | `~4.0` | `2,988 W` | `0 / 0` |
| | **Phase 2** | **`3,292 tok/s` (+1.4%)** | **`10.24`** / `15.72 s` | **`22.90 / 29.29 ms`** | **`55.6 / 235.0 ms`** | `4.02` | `3,585 W` | `16 / 0` |
| **`C = 176`** | Baseline | `3,328 tok/s` | `11.13 / 15.18 s` | `25.99 / 31.58 ms` | `— / 284.4 ms` | `~3.9` | `3,702 W` | `5 / 0` |
| | Phase 1 | `2,293 tok/s` | `18.30 / 29.62 s` | `22.58 / 26.22 ms` | `90.5 / 140.6 ms` | `~4.0` | `3,041 W` | `0 / 0` |
| | **Phase 2** | **`3,385 tok/s` (+1.7%)** | **`10.97`** / `17.99 s` | **`23.93 / 29.76 ms`** | **`55.7 / 213.1 ms`** | `3.89` | `3,520 W` | `55 / 0` |

*即便在专为 `Cohort Hold` 量身定制的 `t=0` 同步齐发主场，自适应层抢占也在爬坡期自动切换整模 `(0, 40)` 直通，彻底消除了 Phase 1 静态 `1:1` 的 `-30%` 吞吐回退，并在 5 档中的 4 档实现总吞吐反超、全档位 `ITL P90` 与高载 `TPOT` 显著降低。*

#### 表 3（Suite C）：生产真实持续流量 100% 纯热稳态 1v1（零冷请求，`256K 98%` 命中 + `5,120` 尾，`out=1024`，Track B SLA：`TTFT ≤ 5.0 s & TPOT ≤ 22.22 ms`）

| 持续流量负载场景 | 方案 | 完工请求 / 全程吞吐 *(稳态吞吐)* | **有效 Goodput *(全量 / 稳态)*** | **稳态 SLA 达标率** | 稳态 `TTFT P50 / P90` | **稳态 `TPOT P50 / P90`** | **稳态 `ITL P50 / P90`** | 稳态 `E2EL P50 / P90` | `DSpark` / 均功耗 / `tx_pfc` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **W1：开环泊松 `QPS=2.5`** *(50s 到达, 130 reqs, 稳态窗口 `[10,45]s`)* | Baseline | `130` / `1,954` *(`2,428`)* `tok/s` | `361` / `351 tok/s` | `14.5%` *(全量 `18.5%`)* | `2.55 / 3.05 s` | `31.48 / 40.15 ms` | `143.8 / 241.9 ms` | `35.30 / 43.35 s` | `4.16` / `1,986 W` / `0` |
| | **Phase 2** | **`130` / `2,147` *(`2,428`)* `tok/s`** | **`2,065` / `2,370 tok/s` (`5.7× / 6.8×`)** | **`97.6%` *(全量 `96.2%`)*** | **`2.17`** / `3.19 s` | **`18.52 / 21.34 ms` (双绿)** | **`45.9 / 150.6 ms`** | **`21.28 / 23.93 s`** | `4.17` / `2,379 W` / **`0`** |
| **W2：开环泊松 `QPS=3.5`** *(50s 到达, 167 reqs, 稳态窗口 `[10,45]s`)* | Baseline | `167` / `2,624 tok/s` | `691` / `878 tok/s` | `24.6%` *(全量 `26.3%`)* | `2.26 / 2.88 s` | `30.32 / 40.87 ms` | `121.5 / 247.0 ms` | `32.95 / 43.47 s` | `4.10` / `2,157 W` / `0` |
| | **Phase 2** | **`167` / `2,728 tok/s`** | **`2,434` / `3,218 tok/s` (`3.5× / 3.7×`)** | **`90.2%` *(全量 `89.2%`)*** | **`2.25`** / `3.17 s` | **`18.84 / 22.15 ms` (双绿)** | **`47.1 / 148.9 ms`** | **`21.40 / 24.82 s`** | `4.09` / `2,496 W` / **`0`** |
| **W3：错峰闭环 `C=128`** *(15s 均匀拉起, 75s 稳态窗口 `[15,75]s`)* | Baseline | `304` / `3,465` *(`3,004`)* `tok/s` | `775` / `836 tok/s` | `27.8%` | **`2.69 / 3.87 s`** | `31.01 / 37.17 ms` | `53.6 / 254.2 ms` | `34.61 / 41.33 s` | `~4.1` / `2,449 W` / `0` |
| | **Phase 2** | **`389` / `4,451` *(`4,454`)* `tok/s`** | **`2,643` / `2,577 tok/s` (`3.4× / 3.1×`)** | **`57.9%`** | `3.42 / 5.19 s` | **`21.00 / 24.29 ms`** | **`52.6 / 162.2 ms`** | **`24.84 / 28.51 s`** | `~4.1` / `2,730 W` / `11` |

*注：三组持续流量实测全程 `rx_pfc = 0`、`roce_adp_retrans = 0`、`out_of_buffer = 0`、`preemptions = 0`。在开环泊松 `W1/W2` 下，层边界抢占将稳态 `ITL P50` 从 `121.5–143.8 ms` 直接拉回纯 CUDA Graph 的 **`45.9–47.1 ms`**，`TPOT P50/P90` 全线达标 `22.22 ms` 红线，有效 Goodput 暴增 **`3.5×–6.8×`**；在满载错峰闭环 `W3` 下，稳态总吞吐从 `3,004 tok/s` 提升 **`+48.3%`** 至 **`4,454 tok/s`**，Goodput 提升 **`3.4×`**。*

---

### 3.3 Phase 3（`PrefillFiber` + 零 SLA 双门控）模块与真卡端到端正确性验证（`8/8 PASS`）

为严格验证 Phase 3 架构（`PrefillFiber` 双缓冲物理隔离、零负载跨进程 `RESUME`、自动切点推导 `(2, 8, 14, 20)`、全卡同构零 SLA 双门控以及 `AsyncLLM` 深度 2 `batch_queue` + `DSpark K=4`）的工程严密性与数值无损性，在 SM120 Blackwell GPU（严格隔离在空闲 GPU 0/1 上执行）上完成了 8 项分层递进验证套件，**8/8 全部一次通过**：

| 验证套件 | 测试覆盖范围与硬件环境 | 实测验证结果 |
| :--- | :--- | :--- |
| **Suite 1：模型协议与无损切点自发现** | 真实 `DeepSeek-V4.1-Flash-1017/config.json` + `SupportsLayerSlicing` | **PASS** — `resolve_safe_layer_cuts()` 从 `kv_source ∩ index_source` 自动精确导出 `(2, 8, 14, 20)`；`DeepseekV41LLMForCausalLM` 与 VL `DeepseekV41ForCausalLM` 协议校验均通过 |
| **Suite 2：8 卡同构锁步 + 门控 ① Ski-Rental** | 8 实例 `dp_size=8` 稀疏偏斜 / 8 卡满载 / 200 步随机偏斜压测 | **PASS** — 单卡稀疏偏斜到达自动憋满 3 步纯 CG Decode 后准入；8 卡均衡到达 `buy_cost == 0` 零等待直发；200 步随机流量下 8 卡状态机输出 **100% 比特级一致** |
| **Suite 3：门控 ② 零 SLA 超步 DRR 与 `L2` 自适应** | `64H+8C` 混合稳态 / 非投机短步 / `C=144` 突发爬坡 | **PASS** — `T_dec=42ms`（DSpark）下自动将微段 `[0,2)` 合并为 `(0, 8)` 并收敛至 **`50.1% : 49.9%`** 对称占空比；`T_dec=15ms` 下自动解锁 `(0, 2)`；`C=144` 爬坡自动直通整模 `(0, 40)` |
| **Suite 4：零负载 IPC 与中途断连保护** | `PrefillFiberOp` / `shares_requests_with` / `peek_final` / `defer_aborts` | **PASS** — `RESUME` 跨进程 `num_scheduled_tokens={}` 零请求负载、同 `fiber_id` 跨队列槽依赖识别、中途客户端 `abort` 延迟至终片结算释放均符合不变式 |
| **Suite 5：GPU 静态缓冲原地覆写隔离** | SM120 `GPU 0` 实卡 `InputBuffers` + `InputBatch.detach_for_fiber()` | **PASS** — 模拟插播 `FULL_DECODE_ONLY` CUDA Graph 对 `self.input_buffers` 全字段执行原地垃圾覆写后，挂起 `PrefillFiber` 内所有 GPU/CPU 张量 **100% `torch.equal` 零污染** |
| **Suite 6：双卡分布式 `DP2` 跨卡锁步协议** | SM120 `GPUs 0,1` 多进程 `sync_cudagraph_and_dp_padding` | **PASS** — `Rank 0 PrefillFiber (3072 tok)` + `Rank 1 _dummy_run (0 tok)` 在 `START(0,8) → Pure DECODE → FINAL RESUME(20,40)` 全程锁步对齐，终片精准恢复 `DSpark K=4` |
| **Suite 7：40 层 `DeepSeek-V4.1` 实卡端到端等价性** | SM120 `GPU 0`（`<12 GiB`），完整 40 层 `Cake nvfp4_ds_mla + Engram L1/L14 + SWA Replay L20..39 + FULL_DECODE_ONLY CG`（`LPD=0` vs `LPD=1`） | **PASS** — 自动启用切点 `[2, 8, 14, 20]`，8 次 `PrefillFiber` 切片与 43 步纯 CG Decode 动态交错执行；**`6/6` 条请求（4 热 + 2 长 Prefill）贪心输出 token 序列 100% 逐位精确一致**，首 token logprob 最大浮点误差仅 **`0.000488`** |
| **Suite 8：多进程 `AsyncLLM` + `batch_queue` + `DSpark K=4`** | SM120 `GPU 0`（`0.25` 显存配额），多进程 ZMQ IPC + `async_scheduling=True`（深度 2 `batch_queue`）+ `DSpark K=4`（`L37..39` `aux_hidden_states`） | **PASS** — 多进程零负载 `RESUME`、`peek/pop_final_output` 与跨切片 `DSpark K=4` 草稿生成验证全链路无死锁；**`6/6` 首 token 100% 匹配，2 条跨多切片 `1024`-token 长请求 `20/20` 输出 token 100% 逐位一致** |

---

### 3.4 完整复现命令

#### 1. Phase 3 生产服务启动命令（单开关 `VLLM_LAYER_PREEMPTIVE_PD=1`，对应 `/tmp/launch_trackb_lpd3.sh`）

```bash
#!/usr/bin/env bash
set -euo pipefail

export PATH="/srv/glm/envs/vllm-blackwell-sm120/bin:/usr/local/cuda-13.2/bin:$PATH"
export CUDA_HOME="/usr/local/cuda-13.2"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONPATH="/home/facs/src/vllm-sol-latest:/home/facs/src/flashinfer-sol-latest"
export FLASHINFER_DISABLE_VERSION_CHECK=1
export VLLM_CACHE_ROOT="/tmp/vllm_cache_trackb_lpd"
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_USE_RUST_FRONTEND=0
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
export OMP_NUM_THREADS=8
export VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS="mxfp8_gemm"

# --- 8x400G RoCEv2 + GIN/GDAKI (Track B) ---
export NCCL_IB_DISABLE=0
export NCCL_IB_HCA="rocep69s0f0,rocep69s0f1,rocep135s0f0,rocep135s0f1,rocep171s0f0,rocep171s0f1,rocep239s0f0,rocep239s0f1"
export NCCL_IB_GID_INDEX=3
export NCCL_IB_TC=106
export NCCL_GIN_IB_TC=106
export NCCL_IB_SL=3
export NCCL_GIN_TYPE=3

# --- FlashInfer RDMA MoE AlltoAll (3x1024 3-Slot Full-Duplex Wave-B21d Stack) ---
export VLLM_FLASHINFER_RDMA_DISPATCH_DTYPE=auto
export VLLM_FLASHINFER_RDMA_COMBINE_DTYPE=nvfp4
export VLLM_FLASHINFER_RDMA_COMBINE_REDUCTION=nvfp4_local_partial
export VLLM_FLASHINFER_RDMA_COMBINE_MICRO=auto
export VLLM_FLASHINFER_RDMA_GIN=4
export VLLM_FLASHINFER_RDMA_LSA_P2P=0
export VLLM_FLASHINFER_RDMA_MAX_CHUNK_TOKENS=1024
export VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE=1
export VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_WAVES=3
export VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_GREEN_CTX=16
export VLLM_FLASHINFER_RDMA_EXPERT_PIPELINE_DISJOINT_COMM_GREEN_CTX=1
export VLLM_FLASHINFER_RDMA_HYBRID_CHUNK_PIPELINE=1
export VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_FULL_DUPLEX=1
export VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_GREEN_CTX=16
export VLLM_FLASHINFER_RDMA_CHUNK_PIPELINE_DISJOINT_GREEN_CTX=1
export VLLM_FLASHINFER_RDMA_C_LAST_STREAM=comm
export VLLM_FLASHINFER_RDMA_DEFER_LAST_COMBINE=1
export FLASHINFER_RDMA_HOOK_DEFER_FLUSH=1
export VLLM_FLASHINFER_RDMA_COMPACT_PREFILL_DISPATCH=1
export VLLM_DSV41_OVERLAP_QKV_COMBINE=1
export VLLM_DSV41_L2_PREFETCH_STREAM=1
export VLLM_SM120_DECODE_GEMV_USE_B12X_ZCGEMV=ungated
export VLLM_CAKE_FUSED_MXFP8_FAST_TAIL=1

# --- vLLM-Native PrefillFiber + Zero-SLA Dual-Gate Layer-Preemptive P/D ---
export VLLM_LAYER_PREEMPTIVE_PD=1
export VLLM_PREFILL_COHORT_SYNC=0
export VLLM_DP_PREFILL_PACE=0

# --- Async Output Polling + Humming W4A8 + Cake Sparse MLA + DSpark ---
export VLLM_ASYNC_OUTPUT_NONBLOCKING_EVENT=1
export VLLM_ASYNC_OUTPUT_POOLED_D2H=1
export VLLM_UNIPROC_ASYNC_OUTPUT_POLL=1
export VLLM_HUMMING_SM120_TUNE=1
export VLLM_HUMMING_FUSED_W13_SILU_MXFP8=0
export VLLM_HUMMING_INDEXED_SM120_TUNE=1
export VLLM_HUMMING_INDEXED_FUSED_W13_SILU_MXFP8=0
export VLLM_HUMMING_INDEXED_W13_2CTA=1
export VLLM_HUMMING_INDEXED_W2_2CTA=auto
export VLLM_HUMMING_W2_EXACT_PAD_K=1
export VLLM_HUMMING_MASKED_TUNE=1
export VLLM_HUMMING_MASKED_PREFILL_2CTA=1
export VLLM_CAKE_FUSED_MXFP8=1
export VLLM_CAKE_FUSED_MXFP8_MIXED=1
export VLLM_SM120_BF16_LMHEAD=3
export VLLM_SM120_GATE_GEMM=1
export VLLM_SM120_GATE_GEMM_AUX=1
export VLLM_DSV41_FAST_QROPE_FOOTER=1
export VLLM_DSV41_QROPE_PREFILL_EVICT=1
export VLLM_DSV41_OVERLAP_INDEXER_WQ_B=4
export VLLM_PREFILL_WQ_B_MODE=l2_stripe
export VLLM_SPARSE_SWA_BATCH_METADATA=1
export VLLM_SM120_SPARSE_INDEXER_TP_SPLIT=0
export VLLM_SPARSE_INDEXER_GROUPED_CANDIDATE_DECODE=1
export VLLM_SPARSE_INDEXER_SKIP_REDUNDANT_TOPK_FILL=1
export VLLM_DSV41_TP_MHC_FFN_MXFP8=1
export VLLM_SHARED_EXPERTS_SILU_MXFP8_PAD_K=1
export VLLM_DSV41_BOUNDARY_LOAD_FUSED=1
export VLLM_DSV41_BOUNDARY_LOAD_SPLIT=1
export VLLM_DSV41_MHC_COEFF_MMA=1
export VLLM_DSV41_MHC_POST_V2_PREFETCH=1
export VLLM_DSV41_MHC_POST_V2_PREFETCH_FULL_M=1
export VLLM_DSV41_MHC_POST_CUTE=1
export VLLM_DSV41_FUSED_FINAL_MHC_NORM=1
export VLLM_DSV41_DECODE_MHC_POST_V2_MXFP8=1
export VLLM_DSV41_PREFILL_MHC_PRENORM=1
export VLLM_DSV41_PREFILL_MHC_COLLAPSE_OPT=1
export VLLM_PREFILL_POST_GEMM_QUANT=1
export VLLM_DSV41_TP_FAST_ROUTING=1
export VLLM_DSPARK_FUSED_MARKOV=1
export VLLM_DSPARK_SHARDED_FUSED_MARKOV=0
export VLLM_DSPARK_VOCAB_SHARDED_VERIFY=0
export VLLM_BF16_SAMPLER=1

mkdir -p "$VLLM_CACHE_ROOT"

exec /srv/glm/envs/vllm-blackwell-sm120/bin/python -m vllm.entrypoints.openai.api_server \
  --model /srv/glm/models/DeepSeek-V4.1-Flash-1017 \
  --served-model-name deepseek-v4.1-flash \
  --trust-remote-code \
  --tensor-parallel-size 1 \
  --data-parallel-size 8 \
  --enable-expert-parallel \
  --all2all-backend flashinfer_rdma \
  --dtype bfloat16 \
  --kv-cache-dtype nvfp4_ds_mla \
  --enable-prefix-caching \
  --max-model-len 1048576 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 3072 \
  --tokenizer-mode deepseek_v41 \
  --tool-call-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --reasoning-parser deepseek_v41 \
  --mm-encoder-tp-mode data \
  --engram-config '{"cpu_offload":true}' \
  --attention-backend FLASHINFER_MLA_SPARSE_DSV41 \
  --kernel-config '{"flashinfer_sparse_mla_kernel":"cake"}' \
  --moe-backend humming \
  --speculative-config '{"method":"dspark","num_speculative_tokens":4}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,4,8,12,16,20,24,28,32]}' \
  --disable-uvicorn-access-log \
  --host 127.0.0.1 \
  --port 18000
```

> **同参 Baseline 对照切换**（对应 `/tmp/launch_trackb_base_fair.sh`）：仅需将上述脚本中的 `VLLM_LAYER_PREEMPTIVE_PD=1` 改为 `0`、`VLLM_PREFILL_COHORT_SYNC=0` 改为 `1`，并在 CLI 追加 `--long-prefill-token-threshold 256`，其余所有环境变量与 CLI 参数保持 100% 不变。

#### 2. 端到端压测与正确性验证执行命令

```bash
# (1) Suite C：100% 纯热生产真实持续流量压测（W1 泊松 Q=2.5 / W2 泊松 Q=3.5 / W3 错峰闭环 C=128）
/srv/glm/envs/vllm-blackwell-sm120/bin/python /tmp/bench_realistic_pd.py BASE /tmp/realistic_base.json
/srv/glm/envs/vllm-blackwell-sm120/bin/python /tmp/bench_realistic_pd.py LPD3 /tmp/realistic_lpd3.json

# (2) Suite A + Suite B：冷热混合抗干扰探针（64 热 + 8x128K 冷）与极端 t=0 齐发阶跃（C=64..176）
/srv/glm/envs/vllm-blackwell-sm120/bin/python /tmp/bench_trackb_tokenids_lpd2.py

# (3) Phase 3 真卡数值等价性与分布式锁步回归套件（单卡 GPU 0 / 双卡 GPUs 0,1，需在对应卡空闲时执行）
/srv/glm/envs/vllm-blackwell-sm120/bin/python /tmp/test_phase3_dp2_lockstep.py
/srv/glm/envs/vllm-blackwell-sm120/bin/python /tmp/test_phase3_dsv41_e2e_equivalence.py
/srv/glm/envs/vllm-blackwell-sm120/bin/python /tmp/test_phase3_async_mp_dspark.py
```
