# GLaQ: Grounding Latent Queries in Visual Evidence for Multimodal Reasoning

>
> **论文信息**
> - **标题**: GLaQ: Grounding Latent Queries in Visual Evidence for Multimodal Reasoning
> - **作者**: Zesheng Yang, Lingling Zhang, Xinyu Zhang, Cheng Zhang, Pengyu Li, Heng Wang, Lin Wu
> - **机构**: Xi'an Jiaotong University / Xidian University
> - **发表时间**: 2026年8月 (arXiv:2608.15517v2)
> - **基座模型**: Qwen2.5-VL-7B-Instruct
> - **任务**: 在不调用外部视觉工具、不做自回归 latent rollout 的条件下，用固定数量的上下文条件查询直接回看原图视觉 token，完成细粒度多模态感知与推理
> - **代码**: 文中未提供

---

## 1. 问题与背景

### 痛点: 现有解决方案的缺陷

#### 1.1 文本 CoT 会把视觉证据压成语言瓶颈

多模态大语言模型的 chain-of-thought 通常把中间步骤写成自然语言。这带来一个基本问题：==细粒度视觉属性、空间关系和局部证据必须先被 verbalize（文本化），才能在后文被复用==。在这个转换过程中，低层视觉细节容易被压缩或丢失。

这不是说文本 CoT 无效，而是说它对视觉推理的接口不完整：文本 rationales 擅长表达命题、关系和答案级中间结论，但==对颜色、纹理、小物体、局部计数、密集空间结构等证据，文字常常不足以替代原始视觉表示。==

#### 1.2 Thinking-with-images 依赖==外部操作和预定义工具==

显式视觉推理方法通过裁剪、放大、搜索、绘图或执行程序来重新访问图像。它们确实能恢复局部证据，但存在明显代价：

| 方法类型 | 代表方法 | 主要缺陷 |
| --- | --- | --- |
| 局部区域访问 | V*, ZoomEye | 依赖定位与重访机制，增加推理时处理 |
| 工具调用 / RL 工具选择 | DeepEyes, ToolsRL | 需要预定义工具 API，泛化受工具空间限制 |
| 程序化图像操作 | Visual Sketchpad, Thyme, CodeVision, CodeDance | 需要外部执行器、额外图像处理和中间结果传递 |

这些方法的优点是把视觉证据重新显式化；缺点是==证据获取被绑定在外部操作序列上==，系统复杂度和延迟随之上升。

#### 1.3 自回归视觉 latent 推理存在信息增益塌缩

连续视觉 latent reasoning 不再把中间视觉状态转成文本，而是保留在 hidden state 或 soft token 中。现有方法大多自回归生成 latent sequence：后一个 latent 依赖前一个 latent。

论文的 Figure 1 用 pairwise cosine similarity 指出：

- 辅助图像 token 的 pairwise 相似度较异质，说明不同视觉 token 承载不同信息；
- 自回归 latent sequence 后段出现高相似块，说明==后面的 latent 可能重复已有内容，而不是补充新的视觉证据==；
- 这与近期工作中的 information-gain collapse、reconstruction mismatch、latent bypass 现象一致。

> **关键判断**: 语言适合顺序生成，但视觉证据检索不一定适合顺序构造。latent 序列作为内部推理空间，更需要多个查询同时、直接、互补地访问原始视觉表示。

### 核心假设

> **假设**: 如果用一组固定长度的查询槽位先由当前图文上下文 contextualize，再通过轻量模块直接 ground 到原始图像 token，最后把 grounded queries 作为 soft visual prompts 重新注入解码器，那么模型可以在不使用外部工具、不进行自回归 latent rollout 的情况下恢复局部视觉证据，并让文本推理利用这些证据。

### 训练来源

| 项目          | 设置                                                   |
| ----------- | ---------------------------------------------------- |
| 基座模型        | Qwen2.5-VL-7B-Instruct                               |
| 视觉编码器       | 论文明确使用 frozen visual encoder 得到原图 token `V`          |
| 新增模块        | 可学习 query slots + 两层 LQFormer + projector            |
| SFT Stage 1 | 80K Visual-CoT 短答案样本，条件是 Qwen2.5-VL-7B 原图失败但辅助局部视图成功 |
| SFT Stage 2 | 30K Zebra-CoT visual-search 交错轨迹                     |
| RL 数据       | 10K 来自 DeepEyes 和 Thyme，去除重复、主观题和答案不可抽取样本            |
| 推理设置        | 原始 benchmark 图像；不使用辅助 ROI 视图；deterministic decoding  |

论文没有给出完整可训练参数清单、优化器、学习率、硬件和训练 epoch；这些应视为==文中未提及==。

---

## 2. 概览和贡献

### 一句话定位

**GLaQ 把连续视觉 latent reasoning 从“逐个生成 latent 状态”改成“==固定 K 个查询槽位联合向原图取证==”**：先用当前上下文形成证据请求，再让每个查询通过 cross-attention 直接读取源视觉 token，最后把检索到的 soft visual prompts 注回模型生成答案。

### 核心贡献 (Key Contributions)

> **贡献一：提出 ==grounded latent query 接口==**
> 前作将 latent token 自回归展开，使后状态依赖前状态并产生冗余；GLaQ 改为插入固定 `K×d` 的 query block，让全部查询在同一图文前缀下 contextualize，并通过 LQFormer 共同访问原始视觉 token，形成 ==contextualize → ground → reinject== 路径。

> **贡献二：设计 ==ROI 引导的 latent query 自蒸馏==**
> 仅靠直接 grounding 不能规定查询应该找什么证据。GLaQ 用辅助 ROI view 上的 EMA teacher 为同一批 contextualized queries 提供逐槽位对齐目标，把局部证据监督迁移到只看原图的 student 路径；推理时 teacher 和 ROI view 都被移除。

> **贡献三：用 ==DePO 联合优化文本动作和连续查询动作**==
> 标准 token-level RL 只能优化离散文本 token。GLaQ 采用 DePO，把 post-LQFormer 的 grounded queries 视为连续动作，用任务级奖励同时优化文本生成和视觉取证，而不是为 latent 添加人为奖励。

> **贡献四：在五个视觉感知 / 推理基准上系统验证**
> GLaQ-7B 相对 Qwen2.5-VL-7B 在 V*, HRBench-4K, HRBench-8K, MME-RealWorld-Lite, MMVP 上提升 ==5.99–9.66%==，并在所有基准上领先被比较的 visual latent 方法。

---

## 3. 模型方法

### 3.1 两阶段前向: contextualize → ground → reinject

GLaQ 的推理不是让模型生成一串 latent token，而是在模型输出 `<latent_start>` 时插入一整块可学习查询：

```
<latent_start>, q_1, ..., q_K, <latent_end>

Q = [q_1, ..., q_K] ∈ R^(K×d)
```

其中 `K` 个 query slots 是连续可学习 embedding，边界 token 仍是普通文本目标。`K=16` 是主设置。==（这16个latent token在此时相当于占位符，但该占位符文中并没有表明是什么，也就是我们并不知道一开始是全0的token还是高斯噪声。）==

给定==原图 `I`== 和文本前缀 `x`，frozen visual encoder （Qwen2.5VL-7B的VIT）先得到视觉 token：

```
V = f_v(I) = [v_1, ..., v_N] ∈ R^(N×d)
```

MLLM 在 `(x, V)` 上解码。触发 latent block 后，GLaQ 执行两阶段前向：

```
第一遍 contextualize:
U_Q = M_θ(x, V; Q)

这一遍的向前也就是将占位符和前面的文本token还有问题一起重新放进MLLM里面去，让前面的文本推理token和答案进行推理影响到占位符，取出经过一轮推理之后的占位符的隐藏层，后续对原图进行查询。

第二遍 ground:
Z_Q = F_φ(U_Q, V)

这一步的LQFormer相当于用占位符的隐藏层去原图的embedding中对原始视觉 token V 做 cross-attention，生成携带相关视觉证据的连续 grounded queries Z_Q。

第三遍 reinject / resume decoding:
p_θ(y_t | y_<t, x, V, Z_Q)
   = M_θ(y_t | y_<t, x, V; Z_Q)
   
这一遍的向前就是将查询到的最相关的token替换掉latent token中的占位符继续向前放入MLLM中进推理。
```

符号解释：

- `x`: 当前文本前缀，包括问题和已生成的推理文本；
- `V`: 原始图像经 frozen encoder 得到的 `N` 个视觉 token；
- `Q`: 初始可学习 query block；
- `U_Q`: 第一遍 MLLM 前向后得到的上下文条件查询状态，表示“当前推理需要什么视觉证据”；
- `F_φ`: LQFormer，把证据请求 grounding 到原图 token；
- `Z_Q`: grounded queries，作为第二遍生成中的 soft visual prompts；
- `M_θ`: 多模态语言模型；
- `θ, φ`: MLLM 和 LQFormer 的参数。

这个设计有两个关键点。第一，`Q` 不是答案表示，而是==证据请求模板==；它先被当前上下文改写成 `U_Q`，因此同一个 slot 在不同问题、不同推理步骤下可以请求不同视觉证据。第二，`Z_Q` 不依赖前一个 grounded query，所有查询都直接 cross-attend 到同一个 `V`，避免自回归 latent 链中的信息源漂移和后段冗余。

> **作者思维过程**: 与其让 latent 自己“想象”中间图像，不如把 latent 定义为一组上下文相关的问题，然后回到原始视觉 token 中取证据。这样 latent 推理保留连续表示，同时重新获得显式 thinking-with-images 的证据访问能力。

如果一条轨迹中有多个 grounded-query blocks，每个 block 都按同样过程处理，并使用该位置之前的可用上下文。因此 Stage 2 可以学习在多步视觉搜索中何时插入新的查询块。

### 3.2 LQFormer: 轻量查询接地器

LQFormer 的输入是 contextualized queries `U_Q` 和源视觉 token `V`。主设置只有 `L=2` 层，最终输出经过 RMSNorm：

```
Ū_ℓ = U_ℓ + CrossAttn_ℓ(RMSNorm(U_ℓ), V)
Ũ_ℓ = Ū_ℓ + SelfAttn_ℓ(RMSNorm(Ū_ℓ))
U_{ℓ+1} = Ũ_ℓ + FFN_ℓ(RMSNorm(Ũ_ℓ))

Z_Q = RMSNorm(U_L)
```

每一层中：

- `CrossAttn`: query 来自 contextualized latent queries，key/value 来自原始视觉 token `V`；
- `SelfAttn`: 让 `K` 个 query slots 交换互补证据，避免多个槽位重复检索同一区域；
- `FFN`: 精炼 grounded states；
- `RMSNorm`: 稳定每层输入分布。

这个模块的定位很重要：==它只让 query slots 与视觉 token 交互，不修改视觉编码器，也不直接改造 MLLM decoder==。因此新的检索行为被集中在一个轻量 adapter 中，避免为了学习视觉取证而破坏原模型的视觉-语言对齐。

### 3.3 SFT: ROI 引导的 latent query 自蒸馏
==该阶段不训vlm的vit==，其他的参数都进行训练，包括vlm的参数。
#### 3.3.1 教师模型与监督信号

GLaQ 使用成对视图：

- student 路径：只看原始完整图像；
- teacher 路径：看问题相关的 ROI / auxiliary reasoning view；
- 两条路径接收同一组 contextualized queries `U_Q`。

teacher LQFormer 是 student LQFormer 的 ==EMA 版本==：

```
Z_stu = F_φ(U_Q, f_v(I))
Z_tea = StopGrad(F_φ̄(U_Q, f_v(I_roi)))
φ̄ ← τφ + (1 - τ)φ
```
逐渐拉近教师与学生之间的距离
符号解释：

- `I`: 原始完整图像；
- `I_roi`: 与任务相关的局部辅助视图；
- `φ`: student LQFormer 参数；
- `φ̄`: EMA teacher LQFormer 参数；
- `τ`: EMA momentum；
- `StopGrad`: teacher 不回传梯度。

论文没有给出 `τ` 的数值。

由于两条路径的 `U_Q` 和 slot 顺序相同，第 `k` 个 student query 可以直接对齐第 `k` 个 ROI-view teacher query。projector `g_ψ` 将 student query 映射到对齐空间并归一化：

```
p̂_{b,k} = norm(g_ψ(z^stu_{b,k}))
t̂_{b,k} = norm(z^tea_{b,k})
```

对包含 `B` 个 query blocks 的响应，槽位级对齐损失为：

```
L_latent =
  (1 / BK) Σ_{b=1}^{B} Σ_{k=1}^{K}
      ||p̂_{b,k} - t̂_{b,k}||_2^2

等价形式:
L_latent =
  (1 / BK) Σ_b Σ_k [2 - 2 cos(p̂_{b,k}, t̂_{b,k})]
```

这个损失只作用于 projector 后的预测空间，==不要求 student queries 直接重建 dense visual tokens==。student 只需要在 full-image grounding 路径中达到与 ROI teacher 等价的方向性证据表示。

#### 3.3.2 联合文本监督

latent alignment 告诉查询取什么，但模型还必须学会如何使用查询结果。文本部分采用 next-token prediction：

```
L_ntp =
  -(1/T) Σ_{t=1}^{T}
      log p_θ(y_t | y_<t, x, V, Z_Q,<t)
```

总损失：

```
L = λ_latent L_latent + L_ntp
λ_latent = 0.3
```

内部连续 query slots 不参与 vocabulary supervision；只有周围文本和 latent 边界 token 参与普通 next-token 预测。

#### 3.3.3 两阶段 SFT 数据

| 阶段 | 数据 | 目标 |
| --- | --- | --- |
| Stage 1 | 80K Visual-CoT 短答案样本；仅保留基座原图失败、辅助视图成功的样本 | 每条轨迹在答案前放一个 query block，让 full-image student 对齐局部视图 teacher |
| Stage 2 | 30K Zebra-CoT visual-search 交错轨迹 | 在多步推理文本之间插入多个 query blocks，学习何时再次取证 |

Stage 2 从 Stage 1 checkpoint 出发，EMA LQFormer teacher 由 student LQFormer 初始化，student-side projector 随机重新初始化。Stage 1 先建立稳定的 grounding 通路，Stage 2 再把该通路嵌入多步视觉搜索轨迹。

> **设计洞察**: GLaQ 监督的不是“生成什么图像”，而是“查询应当变成什么证据表示”。ROI teacher 只在训练时提供方向性目标，推理时完全不依赖局部裁剪或外部工具。

### 3.4 RL: DePO 联合优化离散文本与连续查询

经过 SFT 后，GLaQ 的 rollout 中有两类动作：

1. categorical text tokens: 普通离散 token；
2. continuous grounded queries: post-LQFormer 的 `Z_Q`。

标准 token-level policy optimization 只能直接处理第一类。GLaQ 采用来自 HyLaR 的 ==DePO (Decoupled Policy Optimization)==，将 `Z_Q` 视为连续动作。固定 `K` 槽位布局保证 old policy、current policy 和 reference policy 中对应 latent action 可以逐位对齐。

论文给出的目标概念上为：

```
J(Θ) =
  J_DePO^text(P_text; ϵ_l^text, ϵ_h^text)
  + α J_DePO^latent(P_latent; ϵ_l^latent, ϵ_h^latent)
  - β_text D_KL^text
  - β_latent D_KL^latent
```

其中：

- `Θ = (θ, φ, Q)`: 可训练策略参数；
- `P_text`: 文本 token 位置；
- `P_latent`: 查询槽位位置，每个 query block 贡献 `K` 个连续动作；
- text 侧使用 categorical likelihood ratios；
- latent 侧用 old policy 记录 rollout queries，current/reference policies 通过 GLaQ 两阶段路径重新计算查询方向；
- 连续查询使用 von Mises–Fisher density ratios；
- KL 项采用 scaled-cosine 形式；
- 文本和 latent 使用不同 clipping range；
- `α, β` 和 clipping / KL 超参数数值文中未给出。

RL 奖励不是复杂的 latent heuristic，而是任务级加权奖励：

```
R(o_i) = (1 - λ_fmt) R_acc(o_i) + λ_fmt R_fmt(o_i)
λ_fmt = 0.1
```

- `R_acc`: 答案是否正确；
- `R_fmt`: 是否输出 `\boxed{}` 格式；
- `λ_fmt = 0.1`: 主要奖励仍然来自答案正确性。

每个 prompt 采样 `G` 个响应，使用 GRPO 式 group-normalized advantages。论文明确==没有单独的 latent-reasoning reward==，因此不会因为“多用了 latent”而获得奖励，而是只有当 grounded queries 帮助最终答案正确时才被强化。

### 3.5 关键参数与设置

| 类别 | 设置 | 解释 |
| --- | --- | --- |
| Query slots | `K=16` | 主设置；消融显示 16 在五个基准上均优于 8 和 32 |
| LQFormer layers | `L=2` | 轻量 grounding adapter |
| latent loss weight | `λ_latent=0.3` | Stage 1 消融中最稳健 |
| SFT 数据 | 80K + 30K | Visual-CoT 短答案 + Zebra-CoT visual search |
| RL 数据 | 10K | DeepEyes / Thyme 筛选后可验证样本 |
| RL format weight | `λ_fmt=0.1` | 任务正确性优先 |
| 视觉编码器 | frozen | 保留源图像表示与预训练对齐 |
| 推理 | 只用原图，deterministic decoding | 不依赖 teacher / ROI view / 外部工具 |

### 整体方法 motivation 小结

```
痛点: 自回归 latent 重复已有状态
  ↓
改成固定 K slots 联合表示证据请求
  ↓
痛点: query 本身不知道该找什么
  ↓
ROI teacher 提供逐槽位对齐目标
  ↓
痛点: SFT 只能给 grounding prior，不能保证查询结果服务最终任务
  ↓
DePO 用任务奖励同时优化文本 token 和连续 grounded queries
  ↓
结果: 无外部工具、无 ROI 依赖推理，直接从原图 token 取局部证据
```

因此 GLaQ 不是简单增加 latent token 数量。它的核心主张是：==收益来自重新获得对源视觉 token 的直接、上下文条件化访问，以及固定容量查询块内部的协调==。

---

## 4. 实验

### 4.1 主结果: 五个基准全面超过基座

| 方法 | V* Overall | HRBench-4K Overall | HRBench-8K Overall | MME-RW-Lite Overall | MMVP Overall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-VL-7B | 76.44 | 67.38 | 63.75 | 43.82 | 65.67 |
| + text-only SFT | 80.63 | 68.38 | 62.88 | 49.92 | 69.67 |
| LVR | 81.15 | 69.25 | 64.88 | 50.03 | 72.00 |
| SkiLa | 80.10 | 71.63 | 67.63 | 51.54 | 73.33 |
| Monet | 81.15 | 71.25 | 67.25 | 50.18 | 68.00 |
| HyLaR | 81.15 | 73.13 | 67.25 | 47.33 | 73.67 |
| ==**GLaQ-7B**== | ==**85.34**== | ==**73.37**== | ==**70.37**== | ==**53.31**== | ==**75.33**== |
| Δ vs Qwen | **+8.90** | **+5.99** | **+6.62** | **+9.49** | **+9.66** |

关键结论：

- GLaQ 相对基座的整体提升为 ==5.99–9.66%==；
- 在论文比较的 visual latent methods 中，GLaQ 在五个基准上均排名第一；
- 在 V* 上，GLaQ 达到 ==85.34==，超过 ZoomEye 83.77、DeepEyes 83.25 和 Thyme 82.20；
- 在 MME-RealWorld-Lite 上，GLaQ 达到 ==53.31==，同时超过所有被比较开源模型和 thinking-with-images 方法；
- 在 HRBench 上，GLaQ 仍低于 Thyme 等部分工具方法，但已经超过全部被比较的 visual latent 方法。

论文还指出一个分辨率相关现象：

| HRBench 类别 | 4K 提升幅度 | 8K 提升幅度 |
| --- | ---: | ---: |
| Single-instance | +6.75 | +10.00 |
| Cross-instance | +5.25 | +3.25 |

解释是：GLaQ 对==单实例局部证据恢复==特别有效，高分辨率下单实例细节更容易丢失，重新回看源 token 的收益变大；而跨实例整合需要同时协调多个对象和关系，仍然更难。

### 4.2 训练阶段贡献: SFT grounding 与 RL 任务优化互补

| 模型 | V* | HR-4K | HR-8K | MME-Lite | MMVP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-VL-7B | 76.44 | 67.38 | 63.75 | 43.82 | 65.67 |
| text-only SFT | 80.63 | 68.38 | 62.88 | 49.92 | 69.67 |
| GLaQ-SFT | 82.72 | 71.13 | 65.63 | 51.80 | 70.00 |
| GLaQ-SFT + text-only GRPO | 84.82 | 72.00 | 69.38 | 52.42 | 74.00 |
| ==**GLaQ-7B / +DePO**== | ==**85.34**== | ==**73.37**== | ==**70.37**== | ==**53.31**== | ==**75.33**== |

阶段解读：

1. `GLaQ-SFT > text-only SFT`: 说明增益不只来自文本数据微调，==ROI 监督经过 grounded-query pathway 确实转移了额外视觉信息==。
2. `GLaQ-SFT` 只在部分基准上领先前作，说明 SFT 建立了 grounding prior，但没有完成任务级自适应。
3. 从 matched `text-only GRPO` 到 DePO，五个基准分别提升：

| 基准 | text-only GRPO | +DePO | Δ |
| --- | ---: | ---: | ---: |
| V* | 84.82 | 85.34 | +0.52 |
| HR-4K | 72.00 | 73.37 | +1.37 |
| HR-8K | 69.38 | 70.37 | +0.99 |
| MME-Lite | 52.42 | 53.31 | +0.89 |
| MMVP | 74.00 | 75.33 | +1.33 |

这证明 grounded queries 不是被动表示，而是==可以被任务奖励优化的连续视觉取证动作==。

### 4.3 组件消融: LQFormer 是核心，EMA teacher 是关键监督

| 配置 | V* | HR-4K | HR-8K | MME-Lite | MMVP |
| --- | ---: | ---: | ---: | ---: | ---: |
| GLaQ full | **85.34** | **73.37** | **70.37** | **53.31** | **75.33** |
| GLaQ-SFT | 82.72 | 71.13 | 65.63 | 51.80 | 70.00 |
| + text-only GRPO | 84.82 | 72.00 | 69.38 | 52.42 | 74.00 |
| w/o EMA teacher | 80.15 | 69.38 | 62.75 | 47.99 | 67.67 |
| w/o LQFormer | 78.54 | 67.13 | 62.38 | 46.87 | 66.67 |
| text-only SFT | 80.63 | 68.38 | 62.88 | 49.92 | 69.67 |

最重要的观察：

- 去掉 EMA teacher 后，性能大幅下降，说明==局部视图监督是 LQFormer 学到“取什么证据”的必要信号==；
- 去掉 LQFormer 后，性能甚至低于 text-only SFT。虽然 first-pass query states 仍被作为 soft prompts 复用，但它们不再重新访问原图 token；
- 因此，仅插入连续 query states 不够，收益来自==renewed, context-conditioned access to source visual tokens==。

### 4.4 `λ_latent` 敏感性

| `λ_latent` | V* | HR-4K | HR-8K | MME-Lite | MMVP |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 80.10 | 68.75 | 63.00 | 47.84 | 70.67 |
| 0.1 | 81.15 | 69.75 | 65.88 | 48.98 | 71.33 |
| ==**0.3**== | ==**82.20**== | ==**70.13**== | ==**66.38**== | ==**49.19**== | ==**73.67**== |
| 0.5 | 80.58 | 70.63 | 65.75 | 48.72 | 72.67 |
| 1.0 | 78.01 | 68.75 | 64.75 | 48.67 | 72.00 |

结论：`λ_latent=0.3` 在五个基准中最稳健；只有 HRBench-4K 在 0.5 更高。论文将其解释为==latent self-distillation 应作为辅助 grounding regularizer，而不是主任务==。权重过大会迫使 student 逼近 ROI-conditioned teacher，可能抑制模型根据任务自适应生成答案。

### 4.5 Query slot 数量 `K`

| `K` | V* | HR-4K | HR-8K | MME-Lite | MMVP |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 78.01 | 68.75 | 65.00 | 47.99 | 73.33 |
| ==**16**== | ==**82.20**== | ==**70.13**== | ==**66.38**== | ==**49.19**== | ==**73.67**== |
| 32 | 78.53 | 68.50 | 63.75 | 49.09 | 70.00 |

`K` 的收益不是单调的。16 个槽位在所有基准上最优；32 在 V* 和 MME-Lite 上高于 8，但在两个 HRBench 和 MMVP 上低于 8。作者认为这是==证据覆盖与表示冗余==的权衡：槽位越多容量越大，但它们都 attend 同一个视觉 token 池，且没有被显式约束专业化，过弱或重叠的查询可能稀释 reinjected signal。

还要注意作者自己的提醒：`K` 扩大的是一次 visual lookup 的容量，不等于增加新的观察次数或推理步骤，因此==不应解释为 test-time scaling==。

### 4.6 效率: 准确率与吞吐同时改善

论文在同一个 V* 191 个样本、同一设置下评估端到端 generation throughput，定义为：

```
throughput = total generated tokens / total wall-clock time
```

时间包括所有视觉和语言模型操作。

| 对比对象 | V* accuracy gain | Throughput gain |
| --- | ---: | ---: |
| Qwen2.5-VL-7B | +8.90 | +7.62% |
| DeepEyes | +2.09 | +20.11% |
| HyLaR | +4.19 | +5.70% |

图 3 的核心信息是：GLaQ 把 accuracy–throughput frontier 推向右上方。固定 `K` 使每个 query block 的 grounding 开销有界，不像 variable-length latent rollout 那样随 latent 数量增加而线性增加；同时它不做外部图像操作和重复图像处理。

论文没有给出图中各方法的具体 tokens/s 数值、硬件配置或重复次数，因此无法从文本精确复原绝对吞吐。

### 4.7 图表解读

#### Figure 1: 为什么自回归 latent 有问题

Figure 1 对比三类表示的 within-set pairwise cosine similarity heatmap：thinking-with-images / auxiliary image tokens、autoregressive latent tokens、GLaQ grounded queries。

图中辅助图像 token 的相似度结构较分散；自回归 latent 后段出现明显高相似块，暗示后状态重复共享内容；GLaQ 的 grounded queries 更异质，整体结构更接近辅助图像 token。这是论文对“直接、联合 grounding 能缓解冗余”的定性证据。

#### Figure 2: 训练与推理路径

左半部分展示两阶段推理：MLLM 先 contextualize query block，LQFormer 将其 ground 到原图 token，grounded block 再替换初始 query block 进入第二遍生成。右半部分展示 SFT：full-image student 与 ROI-view EMA teacher 对同一 contextualized queries 建立逐槽位对齐，同时 next-token prediction 训练响应生成；teacher 只在训练中存在。

---

## 5. 局限性与未来方向

### 作者自承的不足

结论部分明确承认三点：

1. 只评估了==一个 7B backbone==，尚不确定模型规模和骨干变化下的表现；
2. 使用==固定 query capacity==，没有自适应分配查询数量；
3. 训练依赖==辅助 localized-view supervision==，未来需要减少对局部视图的依赖。

作者提出的未来方向包括 model scaling、adaptive query allocation、以及降低 localized-view 依赖的 grounding objectives。

### 作为专家, 我认为还有这些盲点

#### 1. Figure 1 的冗余证据主要是定性 heatmap，不是充分因果证据

Figure 1 展示 AR latent 的 pairwise similarity 更高，但这只能说明表示相似，不直接证明信息量低。若能报告每对 query 的信息增益、互信息、检索区域 IoU、slot-to-region 多样性，或对 grounded queries 做干预 / 替换 / masking 实验，会更能支撑“GLaQ 恢复互补证据”的结论。

#### 2. ROI teacher 的质量与偏差没有被量化审计

SFT Stage 1 保留“原图失败、辅助视图成功”的样本，这确实保证局部视图有监督价值，但也引入选择偏差：数据会更偏向基座可被 ROI 修复的失败模式。论文没有报告 ROI 视图的人工审计比例、错误定位率、teacher 与 student 表示错配的失败案例，以及这些辅助视图是否携带答案相关信息。缺少这些检查，很难判断 GLaQ 学到的是通用取证策略，还是特定 visual-search 数据分布上的对齐。

#### 3. DePO 的实现细节和稳定性缺乏透明度

论文给出 DePO 的目标形式，但没有报告 `α`、`β`、不同 clipping ranges、KL 系数、EMA momentum、学习率、rollout 数量、训练步数和硬件。连续动作上的 von Mises–Fisher density ratio 也可能对方差、归一化和 optimizer 敏感。没有多 seed 方差或失败案例，难以判断 +0.52 这类小幅提升是否稳健。

#### 4. 基准偏细粒度感知，缺少通用能力和幻觉回归测试

五个主基准都强调局部视觉证据、高分辨率或细粒度差异，这与方法动机高度匹配。但 GLaQ 修改了推理接口并插入 soft prompts，应进一步报告通用 VQA、OCR、chart、document understanding、hallucination 和 safety benchmark，证明新增 grounding 不会引入“过度看局部”的偏差或对象幻觉。

#### 5. 效率对比缺少绝对系统细节

论文用 total generated tokens / wall-clock time 定义 throughput，并把视觉和语言操作都计入，这是合理的整体指标。但工具方法的延迟高度依赖实现、并行策略、图像分辨率、缓存和 API 调用；论文未给出硬件、软件版本、batch 设置和多次运行方差。仅凭 Figure 3 的相对提升，难以判断优势来自算法机制还是工程实现差异。

#### 6. 固定 `K` 与槽位专业化之间仍有张力

消融显示 `K=32` 会造成冗余，但 GLaQ 没有显式的 slot diversity、coverage 或 specialization 约束。若任务需要跨实例整合，固定 16 个槽位可能不足；若任务只需一个小属性，16 个槽位又可能浪费。自适应查询数量和槽位去冗余是明显的下一步。

### 对它的启发

- 可以把 latent reasoning 拆成“生成证据请求”和“从源模态取证据”两个接口；后者未必需要自回归生成。
- ROI teacher 的价值在于提供槽位级方向目标，而不是要求 dense reconstruction。这种对齐目标对其他连续 latent 方法也有参考价值。
- RL 奖励应尽量保持在任务层面；为 latent 使用频率设置显式奖励可能诱导形式化使用而非真实信息增益。
- `K` 消融提醒我们：latent 容量不是越大越好，==slot diversity 和任务需求匹配==可能比 token 数量更关键。

---

> **精读备注**: GLaQ 与 DeepLatent 都批评自回归视觉 latent 的冗余，并采用 query / latent module 直接访问原始图像特征；差别在于 GLaQ 强调固定查询块的 context-conditioned source grounding，并用 ROI-view EMA teacher 做槽位级自蒸馏，而 DeepLatent 更强调并行 latent grid、随机调制和连续空间 GRPO。与 GAP 相比，GLaQ 处理的不是输出 hidden state 与输入 embedding 的范数 / 子空间错配，而是==信息源错配==：让查询重新回到源视觉 token，而不是在 latent 链内部继续传播。与工具式 thinking-with-images 相比，GLaQ 的关键取舍是放弃外部裁剪和执行的灵活性，换取有界内部 grounding 与更高吞吐。
