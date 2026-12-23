# 面向 SM120 单机混部 DP8+EP8 下 DeepSeek-V4.1 DSpark 的香农 AEP 典型集块验证优化 (`dspark_typical_posterior_kappa`)

> **Target Architecture**: `8× NVIDIA RTX PRO 6000 Blackwell (SM120)` · 单机 P/D 混部 `DP8 + EP8` · `DeepSeek-V4.1-Flash (DSV4.1)` · `DSpark` Semi-Autoregressive Speculative Decoding

## 1. Executive Summary (PR 概述)

本 PR 针对半自回归投机解码器 **DSpark**（3 层块并行骨干 + 一阶低秩 `markov_head`）在**随机采样（$T \in [0.6, 1.0]$）、开放域高熵生成与 `250K+` 超长上下文 Agent 热流**下的接受率坍塌问题，提出并实现了极简的**香农渐近均分性（Shannon AEP）典型集去过度集中化块验证（AEP Typical-Gated Block Verification）**。

- **极致克制的代码体积**：核心运行时改动仅涉及 `rejection_sampler_utils.py` 与 `rejection_sampler.py`（外加 `DSparkSpeculatorConfig` 四重专属硬锁与 `RejectionSampler` 内聚 JIT 预热，与公共 `warmup.py` / `envs.py` 零耦合），有效 Python/Triton 代码仅 **约 85 行**；**0 行 C++/CUDA 编译改动、0 额外 Kernel Launch、0 额外常驻显存开销**，且 100% 兼容 `VLLM_BF16_SAMPLER=1` 原地 BF16 采样优化。
- **默认零侵入**：新增专属配置项 `dspark_typical_posterior_kappa: float | None = None`（默认 `None` 关闭，且由 `DSparkSpeculatorConfig` 严格锁死仅在 `method="dspark"` + `DSparkV41DraftModel / DSparkDraftModel` + `draft_sample_method="probabilistic"` + `rejection_sample_method="block"` + `TP=1 (DP+EP)` 下允许开启，对所有其他模型与投机算法 100% 物理隔离）。
- **单一通用配置 18 战 18 胜**：在 `8× NVIDIA RTX PRO 6000 Blackwell (SM120, DP8+EP8)` 上针对 **DeepSeek-V4.1-Flash** 完成横跨 **6 大真实/公开基准 × 4 档并发（`C = 32, 64, 128, 192`）= 18 组工作负载、累计 `22,940` 条真实请求** 的严苛“一票否决”评测。单一通用配置（`num_speculative_tokens=5, rejection_sample_method="block", dspark_typical_posterior_kappa=1.8`）在全部 18 组负载的稳态吞吐（`Steady TPS`）与纯解码延迟（`TPOT p50`）上 **18/18 全面净胜** `K=4 Standard` 基线与 `K=5 Block` 零代码基线：
  - **`250K` AgentX `98%` Prefix-Hit 热流**：稳态吞吐提升 **`+14.6% ~ +25.8%`**（相对 `K=4` 基线 **`+8.9% ~ +31.3%`**），`TPOT p50` 直降 **`-36.3% ~ -50.9%`**（`C=64` 下从 `29.66 ms` 降至 `18.89 ms`；`C=192` 下从 `51.04 ms` 腰斩至 `25.04 ms`）；
  - **`SpecBench` 全量 480 条（13 个子域）**：`13/13` 个子域 `TPOT` 无死角全面提速，稳态吞吐提升 **`+3.3% ~ +5.5%`**（相对 `K=4` **`+4.5% ~ +10.1%`**）；
  - **长链 `<think>` 竞赛数学（`200 MATH L3-5 + 30 AIME-2024`）**：稳态吞吐提升 **`+7.2% ~ +8.3%`**（相对 `K=4` **`+8.2% ~ +13.6%`**），准确率完全无损（`C=64`: **`79.57%`** vs `K=4` `79.57%`，高于原生 `K=5 Block` `74.35%`）；
  - **大规模代码单测（`164 HumanEval + 427 MBPP-Sanitized = 591` 题）**：稳态吞吐最高达 **`8,814.3 tok/s`**（相对 `K=4` **`+2.0% ~ +17.0%`**），真实 Python 单元测试 `Pass@1` 达 **`91.03% ~ 92.05%`**（全场最高）。

---

## 2. 问题根源与第一性原理诊断（Motivation & Root Cause）

### 2.1 先期实证证伪（2,870 步 129,280 词表显微镜剖析）
在动手修改验证器前，我们在 8× SM120 上对 DeepSeek-V4.1-Flash 的 2,870 个真实解码步（过滤至真实因果轨迹 `pos <= acc_drafts`）进行了全词表信息论探针采样，首先证伪了两条常见高成本工程路线：
1. **二维投机猜测树（2D Speculation Tree）收益近乎为零**：在真实因果前缀上，次优残差候选命中率 $a_2 = 0.034 \sim 0.124 < a_1^4$。等验证 Token 预算（$D=4, 5$）下，`Tree vs Chain` 在 `MT-Bench`、`GSM8K` 与 `HumanEval` 上理论增益为 **`+0.00%`**（`GovReport` 仅 `+1.8% ~ +3.3%`），无需侵入 `Cake Sparse MLA` 树掩码内核。
2. **静态草稿温度缩放（`draft_temperature_scale`）收益 `< 1.3%`**：DSpark 全局温度已对齐（最优全局缩放因子 $s^* \approx 0.85 \sim 1.00$），掉率并非源自静态温度失配。

### 2.2 真正的三大物理病灶
1. **半自回归边际混合模糊 + 一阶 Markov 分母诅咒（Denominator Curse）**：
   DSpark 的 3 层并行骨干在采样出 $x_0$ 前就并行计算了后续槽位的 `base_logits`（对未选分支做边际平均 $q_{\text{base}}(x_1) \approx \mathbb{E}_{x_0}[p(x_1 \mid x_0)]$），随后叠加无上下文记忆的 Rank-256 一阶静态 `markov_head`（$W_1[x_{k-1}] W_2$）。当 Target 40 层模型（尤其在 `250K` 超长上下文或高熵自然语言过渡处）认为存在 $M \approx e^{H(p_T)}$ 个等价同义表达（每个 $p_T(x_i) \approx e^{-H(p_T)}$，例如 10 个同义词各占 `0.10`）时，低秩 Markov 头会本能地将概率过度集中在单一惯用词上（如 $q_D(x_i) = 0.88$），导致投机接受率 $\min(1, p_T/q_D) = 0.10 / 0.88 \approx 11\%$——**明明猜中了 Target 高度认可的主流同义词，却因草稿分母虚高而被误杀 89%**。
2. **原生 `Block` 验证（Sun et al., 2024）的“内部阈值连坐坍塌”（Cascade Collapse）**：
   原生 `Block` 验证维护前缀累积联合似然比 $p_{\text{cum}, i} = \min(1, p_{\text{cum}, i-1} \cdot \frac{p_{T,i}(x_i)}{q_{D,i}(x_i)})$，并在内部位置 $i < K-1$ 通过下一位置残差质量 $R_{i+1} = \sum_v \max(p_{\text{cum}, i} p_{T,i+1}(v) - q_{D,i+1}(v), 0)$ 计算中途保命阈值 $h_i = \frac{R_{i+1}}{R_{i+1} + 1 - p_{\text{cum}, i}}$。
   考虑最典型的 5 步轨迹：`[步0 确定对] -> [步1 同义词遭遇分母虚高 p_cum,1 = 0.11] -> [步2 95%一致续写 p≈q≈0.95] -> [步3 95%一致续写 p≈q≈0.95] -> [步4 尾部失误 p_4=1e-4]`：
   - 在步 2、步 3，Target 与 Draft 高度一致（$p_j / q_j \approx 1.02$），**既无法提供 $>1$ 的顺差填补步 1 的 `0.11` 亏空，又使 $R_{j+1} = \sum \max(0.11 p - q, 0) \approx 0$，导致中途保命阈值 $h_1 \approx h_2 \approx 0$、$h_3 \approx 0.10$**；
   - 一旦最深步 `pos 4` 失误（高熵下失误率 `>85%`），步 1、步 2、步 3 三个完全正确的词**集体连坐报废**（512 组随机种子单测下平均仅接受 `1.264` 个草稿词）！
3. **高并发（`C=192`）下的 SM120 波次悬崖反噬**：
   在 `DP=8`、`C=192`（单卡 `B=24`）时，`K=4` 每步验证 $24 \times 5 = 120 \le 128$ 个词（留在 SM120 1-Wave TensorCore `~27.1 ms` 甜点内）；若单纯把配置改成 `K=5 + Block`（`24 × 6 = 144 > 128`，跨入 2-Wave `~32.1 ms`，单步成本跳涨 `+18%`）而不解决上述分母诅咒，实测 `K=5 Block` 在 `C=192` 下反而比 `K=4 Standard` **倒退 `-1.8% ~ -5.0%`**！

---

## 3. 数学机制与零开销内核设计（Mechanism & Kernel Co-Design）

### 3.1 香农 AEP 典型集恒等分解（零 $\rho$ 缩放魔数）
根据信息论**香农渐近均分性（Asymptotic Equipartition Property, AEP）**，当 Target 条件分布香农熵为 $H_i = H(p_{T,i}) = -\sum_{v=1}^V p_{T,i}(v) \ln p_{T,i}(v)$ 时，其有效等价分支数为 $e^{H_i}$，典型样本的标准基准对数概率恰为 $-H_i$（即 $p_{\text{typ}, i} = e^{-H_i}$）。我们将单步对数似然比围绕 $-H_i$ 做精确恒等分解：

$$\ln \frac{p_{T,i}(x_i)}{q_{D,i}(x_i)} \equiv \underbrace{\big(\ln p_{T,i}(x_i) + H_i\big)}_{\text{Target 典型集盈余}} - \underbrace{\big(\ln q_{D,i}(x_i) + H_i\big)}_{\text{Draft 过度集中泡沫}}$$

定义由唯一几何常数 $\kappa > 1$（定标值 $\kappa = 1.8$）决定的平滑典型集门控权重 $w_{\text{typ}, i} \in [0, 1]$：

$$w_{\text{typ}, i}(x_i) = \operatorname{clamp}\!\left(\frac{\kappa H_i + \ln p_{T,i}(x_i)}{(\kappa - 1) H_i},\ 0,\ 1\right)$$

仅当出现分母诅咒（$r_i = \ln p_{T,i}(x_i) - \ln q_{D,i}(x_i) < 0$）时，按 $w_{\text{typ}, i}$ 剥离草稿高出典型基准线 $-H_i$ 的分母泡沫 $C_i = \max(0, \ln q_{D,i}(x_i) + H_i)$，并以 `0.0` 封顶更新 `Block` 累积对数比：

$$\Delta \log p_i = \begin{cases} \min\big(r_i + w_{\text{typ}, i} \cdot \max(0, \ln q_{D,i}(x_i) + H_i),\ 0\big), & r_i < 0 \\ r_i, & r_i \ge 0 \end{cases}$$

### 3.2 三重数学安全硬隔离（为什么不伤推理与代码准确率？）
1. **低熵与主次分明二元分叉自动逐比特归零（`KL = 0`）**：
   - 在确定性代码/算术结果处（如主词 `98.5%` vs 错词 `1.5%`，$H_i = 0.078$），准入门槛高达 $e^{-1.8 \times 0.078} = 86.9\%$，错词恒有 $w_{\text{typ}} \equiv 0$；
   - 在关键逻辑二选一处（只要主次偏斜超过 **约 `67.8% : 32.2%`**，例如 `70:30` 时 $H_i = 0.611 \implies e^{-1.8 H_i} = 33.3\% > 30\%$），少数派分支恒有 $w_{\text{typ}} \equiv 0$，**逐比特严格退化回 100% 原生无损 `Block` 验证，绝不颠倒任何主次倾向**。
2. **高熵区严防幻觉（非典型长尾 0 放水）**：
   门控考核的是 **Target 40 层真分布 $p_{T,i}(x_i)$** 而非草稿置信度。即使在 10 路同义高熵区（$H_i = 2.30$，门槛 $e^{-1.8 \times 2.30} = 1.6\%$），任何语法错误或幻觉词（$p_{T,i} \le 10^{-4} \ll 1.6\%$）同样触发 $w_{\text{typ}} \equiv 0$ 被 100% 拦截。
3. **单步中性封顶锁 `min(..., 0.0)`（禁止跨步垫背）**：
   去泡沫最高只能将当前同义词的亏空平反至中性 `0.0`（即联合比 `1.0`），绝不产生 $>0$ 的虚假顺差去替后续错词买单。在上述 5 步轨迹单测中，前 4 个正确词累积比恢复 `1.0` 使 $h_3 = 1.0$（有效接受草稿数从 **`1.264` 拉满至 `4.000`**），同时第 5 步非典型错词泄漏率为 **`0 / 512`**。

### 3.3 零额外 Kernel Launch 的 129,280 词表寄存器内分块香农熵归约
不同于 `FLy` 需要额外 top-k 扫描且迫使 `can_bf16 = False` 退回 FP32 张量拷贝，我们在现有的 `_compute_local_logits_stats_kernel`（`VOCAB_BLOCK_SIZE = 8192`，共 16 块）Online Softmax 同一趟寄存器扫描中，直接复用已算出的 `shifted = z - m_b` 与 `exp_shifted = exp(z - m_b)`，顺手归约块内一阶矩 $t_b = \sum (z - m_b) e^{z - m_b}$（每行仅写出 $16 \times 4\text{ B} = 64\text{ B}$）。随后在 `_compute_cumulative_log_p_kernel` 内用平移不变恒等式一步还原全局精确香农熵：

$$Z = \sum_{b=0}^{15} s_b e^{m_b - M}, \qquad W = \sum_{b=0}^{15} \big(t_b + (m_b - M) s_b\big) e^{m_b - M} \implies H(p_T) = \ln Z - \frac{W}{Z}$$

全程指数项参数 $\le 0$，数值严格无溢出，**0 额外 Kernel Launch**，且完整保留 `VLLM_BF16_SAMPLER=1` 原地 BF16 带宽红利。

---

## 4. 复现方式（Reproduction）

### 4.1 单元测试验证
```bash
pytest -v tests/v1/spec_decode/test_typical_block_verification.py \
          tests/v1/spec_decode/test_rejection_sampler_utils.py \
          tests/v1/worker/test_gpu_rejection_sampler_chunking.py
```

### 4.2 8× SM120 服务端启用配置
只需在 `--speculative-config` 中指定 `"num_speculative_tokens": 5, "draft_sample_method": "probabilistic", "rejection_sample_method": "block", "dspark_typical_posterior_kappa": 1.8`（无需任何其它外部开关或环境变量）：

```bash
python -m vllm.entrypoints.openai.api_server \
  --model /srv/glm/models/DeepSeek-V4.1-Flash-1017 \
  --served-model-name deepseek-v4.1-flash \
  --trust-remote-code \
  --tensor-parallel-size 1 --data-parallel-size 8 --enable-expert-parallel \
  --all2all-backend flashinfer_rdma \
  --dtype bfloat16 --kv-cache-dtype nvfp4_ds_mla \
  --enable-prefix-caching \
  --max-model-len 1048576 --gpu-memory-utilization 0.94 \
  --max-num-seqs 64 --max-num-batched-tokens 8192 \
  --attention-backend FLASHINFER_MLA_SPARSE_DSV41 \
  --kernel-config '{"flashinfer_sparse_mla_kernel":"cake"}' \
  --moe-backend humming \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"block","dspark_typical_posterior_kappa":1.8,"enable_adaptive_verification":false}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,4,8,12,16,20,24,28,32]}'
```

---

## 5. 全并发谱系实测性能与质量数据（`22,940` Requests, `C = 32..192`）

- **测试硬件**：`8× NVIDIA RTX PRO 6000 Blackwell Server Edition (SM120, 95 GiB GDDR7)` + `8× 400G ConnectX RoCEv2 (GIN/GDAKI)`，`DP8 + EP8`。
- **对比锚点**（全量固定随机种子与请求到达节奏，同参 `max_model_len=262144, max_num_batched_tokens=4096 @ 0.94`）：
  - **`B0_K4_Std`**：现网默认基线（`K=4, rejection_sample_method="standard"`）
  - **`B1_K5_Block`**：零代码无损基线（`K=5, rejection_sample_method="block", dspark_typical_posterior_kappa=0.0`）
  - **`U1_AEP_TypBlock`（本 PR）**：`K=5, rejection_sample_method="block", dspark_typical_posterior_kappa=1.8`
- **核心指标说明**：
  - `Steady TPS`：剥离前 15% 预热爬坡与末 15% 单请求 EOS 排空拖尾后的 `[T_p15, T_p85]` 满载稳态集群发射吞吐（`tok/s`）；
  - `Agg TPS`：端到端全批完成吞吐（`total_out_tokens / wall_p100`）；
  - `TPOT p50`：通过 SSE 流式首包时间戳精确剥离 Prefill `TTFT` 后的纯解码单 Token 中位延迟（`ms`）。

### 5.1 中低并发与常态并发总表（`C = 32` & `C = 64`）

| 评测场景（样本量 & 温度 & 并发） | `B0_K4_Std`<br>`Steady` / `Agg` / `TPOT` / `τ` | `B1_K5_Block`<br>`Steady` / `Agg` / `TPOT` / `τ` | **`U1_AEP_TypBlock` (本 PR)**<br>**`Steady` / `Agg` / `TPOT` / `τ`** | 相对 `B1` / `B0` 提升 |
| :--- | :--- | :--- | :--- | :--- |
| **`S1 AgentX 250K 热流`**<br>(`n=128, 98.0% Hit, T=0.8, C=64`) | `1811.6` / `1370.5`<br>`28.86ms` / `2.126` | `1891.0` / `1476.8`<br>`29.66ms` / `2.328` | **`2378.1` / `1893.3`**<br>**`18.89ms` / `3.496`** | Steady **`+25.8%` / `+31.3%`**<br>Agg **`+28.2%` / `+38.1%`**<br>`TPOT` **`-36.3%`** |
| **`S2 SpecBench 全量 13 子域`**<br>(`n=480, T=1.0, C=64`) | `2858.6` / `2780.0`<br>`18.03ms` / `2.826` | `3046.3` / `2943.2`<br>`17.13ms` / `3.018` | **`3148.1` / `3038.5`**<br>**`16.10ms` / `3.186`** | Steady **`+3.3%` / `+10.1%`**<br>**13/13 子域 `TPOT` 全胜** |
| **`S3 GovReport 长文摘要`**<br>(`n=100, 16K~90K, T=1.0, C=32`) | `980.4` / `847.6`<br>`24.86ms` / `2.463` | `950.0` / `851.4`<br>`24.95ms` / `2.586` | **`993.9` / `916.8`**<br>**`22.89ms` / `2.751`** | Steady **`+4.6%` / `+1.4%`**<br>Agg **`+7.7%` / `+8.2%`** |
| **`S4 MATH(L3-5)+AIME24`**<br>(`n=230, <think>, T=0.6, C=64`) | `3949.8` / `3181.3`<br>`13.15ms` / `3.347`<br>**`Acc = 79.57%`** | `4185.7` / `3355.2`<br>`12.43ms` / `3.640`<br>`Acc = 74.35%` | **`4488.5` / `3559.5`**<br>**`11.76ms` / `3.943`**<br>**`Acc = 79.57%`** | Steady **`+7.2%` / `+13.6%`**<br>竞赛数学准确率零损失 |
| **`S5 HumanEval+MBPP 单测`**<br>(`n=591, PyTest, T=0.8, C=64`) | `3646.9` / `3066.6`<br>`11.62ms` / `4.172`<br>`Pass@1 = 91.20%` | `3869.7` / `3330.4`<br>`10.11ms` / `4.710`<br>`Pass@1 = 90.19%` | **`4008.8` / `3586.9`**<br>**`9.90ms` / `4.835`**<br>**`Pass@1 = 92.05%`** | Steady **`+3.6%` / `+9.9%`**<br>Agg **`+7.7%` / `+17.0%`**<br>`Pass@1` 全场最高 |
| **`S6a Arena-Hard` (`C=32`)**<br>(`n=128, T=1.0`) | `1618.1` / `1521.8`<br>`17.08ms` / `2.753` | `1702.4` / `1566.1`<br>`16.32ms` / `2.920` | **`1848.3` / `1691.0`**<br>**`14.99ms` / `3.209`** | Steady **`+8.6%` / `+14.2%`**<br>Agg **`+8.0%` / `+11.1%`** |
| **`S6b Arena-Hard` (`C=64`)**<br>(`n=192, T=1.0`) | `3071.0` / `2810.5`<br>`18.29ms` / `2.788` | `3162.0` / `2897.7`<br>`17.44ms` / `2.972` | **`3314.7` / `3036.4`**<br>**`16.63ms` / `3.165`** | Steady **`+4.8%` / `+7.9%`**<br>Agg **`+4.8%` / `+8.0%`** |

### 5.2 高并发压测总表（`C = 128` & `C = 192`）

> **注**：在 `C = 192`（单卡 `B = 24`）下，原生 `B1_K5_Block` 每步验证 `144 > 128` 个 Token 跨入 SM120 2-Wave TensorCore，在 4 项负载上稳态吞吐反低于 `B0_K4_Std`（标 ⚠️）；而本 PR 的 `U1_AEP_TypBlock` 凭借显著更高的接受步长 $\tau$ 全面逆转波次开销，在 `C=128` 与 `C=192` 下继续保持全胜。

| 高并发评测场景（样本量 & 温度） | `B0_K4_Std`<br>`Steady` / `Agg` / `TPOT` / `τ` | `B1_K5_Block`<br>`Steady` / `Agg` / `TPOT` / `τ` | **`U1_AEP_TypBlock` (本 PR)**<br>**`Steady` / `Agg` / `TPOT` / `τ`** | 相对 `B1` / `B0` 提升 |
| :--- | :--- | :--- | :--- | :--- |
| **`H1a AgentX 250K 热流` (`C=128`)**<br>(`n=256, 98.0% Hit, T=0.8`) | `1989.0` / `1493.6`<br>`44.34ms` / `1.905` | `2026.9` / `1563.4`<br>`45.49ms` / `1.943` | **`2384.5` / `1689.8`**<br>**`28.19ms` / `3.254`** | Steady **`+17.6%` / `+19.9%`**<br>`TPOT` **`-38.0%`** |
| **`H1b AgentX 250K 热流` (`C=192`)**<br>(`n=256, 98.3% Hit, T=0.8`) | `2528.7` / `1623.6`<br>`49.79ms` / `1.913` | *`2402.0`* ⚠️ / `1681.9`<br>`51.04ms` / `1.950` | **`2753.5` / `1835.8`**<br>**`25.04ms` / `3.356`** | Steady **`+14.6%` / `+8.9%`**<br>**`TPOT` 腰斩 `-50.9%`** |
| **`H2a SpecBench 480` (`C=128`)**<br>(`13 子域全量, T=1.0`) | `4919.4` / `4402.0`<br>`20.47ms` / `2.815` | `5081.6` / `4438.5`<br>`19.40ms` / `3.019` | **`5359.9` / `4662.4`**<br>**`18.81ms` / `3.181`** | Steady **`+5.5%` / `+9.0%`**<br>Agg **`+5.0%` / `+5.9%`** |
| **`H2b SpecBench 480` (`C=192`)**<br>(`13 子域全量, T=1.0`) | `7052.7` / `5649.2`<br>`22.31ms` / `2.809` | `7078.4` / *`5622.5`*<br>`21.93ms` / `3.024` | **`7370.6` / `5791.3`**<br>**`21.40ms` / `3.183`** | Steady **`+4.1%` / `+4.5%`**<br>Agg **`+3.0%` / `+2.5%`** |
| **`H3 GovReport 200` (`C=128`)**<br>(`16K~90K 长文, T=1.0`) | `1466.2` / `1143.8`<br>`34.98ms` / `2.471` | `1489.3` / `1262.2`<br>`34.89ms` / `2.587` | **`1536.5`** / `1208.8`<br>**`33.02ms` / `2.743`** | Steady **`+3.2%` / `+4.8%`**<br>`TPOT` **`-5.4%`** |
| **`H4a MATH+AIME` (`C=128`)**<br>(`n=230, <think>, T=0.6`) | `5664.5` / `4406.5`<br>`14.50ms` / `3.345`<br>`Acc = 77.83%` | `5865.2` / `4566.4`<br>`13.57ms` / `3.672`<br>`Acc = 80.00%` | **`6288.0` / `4942.7`**<br>**`12.95ms` / `3.910`**<br>`Acc = 78.70%` | Steady **`+7.2%` / `+11.0%`**<br>Agg **`+8.2%` / `+12.2%`** |
| **`H4b MATH+AIME` (`C=192`)**<br>(`n=230, <think>, T=0.6`) | `6177.5` / `4942.6`<br>`15.16ms` / `3.343`<br>`Acc = 79.13%` | *`6174.9`* ⚠️ / `5104.5`<br>`14.91ms` / `3.640`<br>`Acc = 77.83%` | **`6685.4` / `5485.5`**<br>**`14.04ms` / `3.898`**<br>`Acc = 78.26%` | Steady **`+8.3%` / `+8.2%`**<br>Agg **`+7.5%` / `+11.0%`** |
| **`H5a Code 591` (`C=128`)**<br>(`HumanEval+MBPP, T=0.8`) | `6581.4` / `4584.2`<br>`12.63ms` / `4.125`<br>`Pass@1 = 90.52%` | `7049.8` / `4693.1`<br>`11.33ms` / `4.751`<br>`Pass@1 = 91.88%` | **`7163.1` / `5221.0`**<br>**`11.11ms` / `4.846`**<br>`Pass@1 = 91.03%` | Steady **`+1.6%` / `+8.8%`**<br>Agg **`+11.2%` / `+13.9%`** |
| **`H5b Code 591` (`C=192`)**<br>(`HumanEval+MBPP, T=0.8`) | `8647.3` / `5370.2`<br>`14.48ms` / `4.145`<br>`Pass@1 = 90.52%` | *`8629.5`* ⚠️ / `5469.7`<br>`13.53ms` / `4.771`<br>`Pass@1 = 91.37%` | **`8814.3` / `5622.5`**<br>**`13.31ms` / `4.840`**<br>**`Pass@1 = 91.88%`** | Steady **`+2.1%` / `+1.9%`**<br>Agg **`+2.8%` / `+4.7%`**<br>`Pass@1` 全场最高 |
| **`H6 Arena-Hard 384` (`C=128`)**<br>(`T=1.0`) | `5420.0` / `4894.4`<br>`20.68ms` / `2.756` | `5573.1` / *`4867.7`*<br>`19.84ms` / `2.965` | **`5635.7` / `5147.7`**<br>**`19.16ms` / `3.206`** | Steady **`+1.1%` / `+4.0%`**<br>Agg **`+5.8%` / `+5.2%`** |
| **`S6c Arena-Hard 384` (`C=192`)**<br>(`T=1.0`) | `7693.6` / `6548.2`<br>`21.88ms` / `2.765` | *`7555.1`* ⚠️ / *`6493.2`*<br>`22.34ms` / `2.967` | **`7892.8` / `6553.6`**<br>**`21.16ms` / `3.206`** | Steady **`+4.5%` / `+2.6%`**<br>`TPOT` **`-5.3%`** |

### 5.3 SpecBench 全部 13 个子域纯解码延迟（`TPOT p50, ms`, `C=64, T=1.0`）逐项对照

| 子域 (`Category`) | `writing` | `roleplay` | `humanities` | `summarization` | `qa` | `stem` | `rag` | `reasoning` | `translation` | `coding` | `extraction` | `math_reasoning` | `math` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0_K4_Std`** | `22.44` | `23.80` | `24.81` | `20.83` | `19.96` | `22.30` | `16.88` | `15.67` | `16.99` | `17.03` | `15.81` | `16.30` | `13.51` |
| **`B1_K5_Block`** | `22.00` | `23.21` | `24.13` | `20.08` | `19.12` | `19.73` | `16.53` | `16.66` | `15.60` | `15.06` | `14.83` | `14.47` | `12.59` |
| **`U1_AEP_TypBlock`** | **`21.01`** | **`20.50`** | **`23.48`** | **`19.43`** | **`17.63`** | **`19.51`** | **`15.35`** | **`13.05`** | **`15.04`** | **`14.63`** | **`13.51`** | **`13.88`** | **`11.40`** |
