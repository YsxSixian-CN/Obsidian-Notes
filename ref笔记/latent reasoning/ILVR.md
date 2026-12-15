# INTERLEAVED LATENT VISUAL REASONING

> **论文信息**
> - **标题**: Interleaved Latent Visual Reasoning with Selective Perceptual Modeling
> - **作者**: Shuai Dong, Siyuan Wang, Xingyu Liu, Chenglin Li, Haowen Hou, Zhongyu Wei（中国地质大学、上海创智、USC、复旦等）
> - **发表时间**: 2026年1月, arXiv: 2502.56506v3
> - **代码**: https://github.com/XD111ds/ILVR
> - **基础模型**: Qwen2.5-VL-7B 
> - **任务**: 让 MLLM 在推理过程中交替生成文本和潜在视觉表征，以动态状态演化 + 精准感知建模解决多步视觉推理

---

## 1. 问题与背景

### 痛点：现有视觉推理范式的核心缺陷

#### (1) Interleaved Image-Text Reasoning 的计算瓶颈

现有"交替图像-文本推理"范式在文本 CoT 中插入中间视觉图像来增强多模态理解与规划，但分两大流派，各有硬伤：

- **工具型（Tool-based）**: 用外部工具静态操作输入图像（高亮关键区域、画辅助线、变换图像风格等）。==依赖单一视觉状态，无法建模演化场景==。以国际象棋谜题为例，静态放大或预测终局都绕过了逐步行棋的合法性验证（如路径是否被阻挡），容易出错。
- **生成型（Generative）**: 用统一模型动态生成中间或==未来状态的图像==。但将视觉生成与推理塞进同一模型通常会==损害推理性能==，且两条路都面临同一致命问题：**迭代重新编码像素级稠密图像的计算代价极高**，严重阻碍多步推理。

#### (2) Latent Visual Reasoning 的两大局限

受 LLM latent reasoning（如 Coconut、CODI）启发，latent visual reasoning 范式用潜在表征替代显式图像来避免像素级处理开销，但现有方法有两个根本缺陷：

**缺陷一：单步、非交替结构**

LVR 和 Mirage 只生成一次潜在表征——要么针对输入图像的某个区域（LVR），要么针对所有行动结束后的终局状态（Mirage）。==在推理过程中视觉信息始终是静态的==，无法建模中间演化状态。如图1(a)的棋局，仅靠静态放大棋子或预测终局，无法验证每步行棋的合法性（如路径是否被阻挡），导致错误预测。

**缺陷二：特征过度压缩**

Mirage 将整张稠密视觉特征图激进压缩到极少的 latent token 中。如图1(b)的密集计数任务，这种过度压缩==丢弃了关键的感知细节==，直接导致幻觉计数。本质是用"全局特征对齐"替代了"选择性感知识别"，丢失了推理所需的细粒度信号。

### 核心假设

> **假设**: 如果潜在视觉推理的根本瓶颈在于"单步静态"和"过度压缩"，那么可以通过==交替式（interleaved）的潜在生成 + 选择性感知建模（selective perceptual modeling）== 来统一动态状态演化与精准感知——每步推理时，由 momentum teacher 从 helper image 中自适应蒸馏最相关的视觉特征作为监督目标，引导模型自主生成上下文感知的视觉信号。

---

## 2. 概览和贡献

### 一句话定位

本文提出 **ILVR（Interleaved Latent Visual Reasoning）**，一个将文本推理与动态演化的潜在视觉表征交替生成的框架，通过 momentum teacher 引导的自适应特征选择机制，在不依赖外部监督的前提下，==统一了动态状态演化与精准感知建模==，解决了 latent visual reasoning 中"单步静态"和"过度压缩"两大痛点。

### 核心贡献 (Key Contributions)

> **贡献一：交替式文本-潜在推理范式**
> 前人怎么做 → LVR / Mirage 只在推理起始生成一次潜在表征，所有后续步骤退化为纯文本推理，视觉信息静态脱节。
> 本文怎么改 → 提出 ILVR 框架，在推理过程中将文本生成与连续更新的潜在视觉表征交替排列，==每个潜在段都捕捉当前推理步最相关的视觉线索==，实现了动态状态演化。

> **贡献二：自适应选择机制（Momentum Teacher）**
> 前人怎么做 → Mirage 用 mean pooling 将全图压缩到固定 latent；Sketchpad 强制对齐全图 256 个视觉 token。
> 本文怎么改 → 用 momentum teacher（训练模型的 EMA 副本）基于当前推理上下文构造 query，从 helper image 的 patch 特征中==动态选择 top-K 最相关特征==作为监督目标，避免过度压缩，且完全自监督，无需外部标注。

> **贡献三：==效率与泛化优势**==
> 前人怎么做 → 工具型和生成型方法需反复重编码像素稠密图像，推理极慢。
> 本文怎么改 → ILVR 全程在 latent space 中更新紧凑潜在状态，绕过像素级重编码和中间图像生成，实现 8-18 倍推理加速；且仅在 10k 子集上训练就超越在 180k 全量数据上训练的 Bagel-Zebra。

---

## 3. 模型方法

### 整体框架

```
推理流程 (Inference):

输入图像 + 问题
       ↓
┌──────────────────────────────────────────────┐
│  MLLM 自回归生成统一序列:                       │
│                                                │
│  [文本推理 Step 1]                              │
│  → <|latent_start|>                            │
│  → 潜在表征 z_{1,1}, ..., z_{1,K}    │
│  → <|latent_end|>                              │
│  → [文本推理 Step 2]                            │
│  → <|latent_start|>                            │
│  → 潜在表征 z_{2,1}, ..., z_{2,K}    │
│  → <|latent_end|>                              │
│  → ...                                         │
│  → [最终答案]                                   │
└──────────────────────────────────────────────┘
       ↓
   最终文本响应
```

> **关键设计哲学**: 文本是"显式推理"——可读、可验证；潜在表征是"隐式感知"——紧凑、高效。两者交替构成一个完整的推理-感知循环：文本推理确定"我需要看什么"，潜在表征提供"我看到了什么"，每步都在演化。

---
### 3.0 训练数据

1、 COMT
3.4k 样本
COMT 的核心特征是==输出本身就是多模态的==——不光输入有图，推理过程中也会产生中间图像。它要求模型在思维链中交替输出文本和图像。
数据格式（ILVR 训练前，数据集原始格式）：
```
用户输入: 原始图像 + 问题（如"左右两张图有多少处差异？"）
模型输出（ground-truth 轨迹）:
  [文本] "先裁出两张图不同的区域..."
  [helper image: 左边差异区域的裁剪图]
  [文本] "发现了4处差异。继续看..."
  [helper image: 另一块差异区域的裁剪图]
  [文本] "又发现4处。总共15处。"
```

2、 Zebra-CoT
- 总数据量：182,384 样本（论文里约称 180k）
- ILVR 只用了 10k 子集做 OOD 训练
- Zebra-CoT 是一个大规模的交错文本-图像推理轨迹数据集，核心是逻辑连贯的交错推理链。涵盖四大类任务，都是"画图/视觉推理能自然帮助思考"的场景
- 数据格式与COMT相同。
3、 Visual-CoT
- 总数据量：438k QA 对
- ILVR 用了 80k 子集
- 数据格式：
```
每个样本包含：
  原始图像 + 问题 + 中间 bounding box 标注 + 最终答案

  例：
  问题："戴墨镜的人帽子是什么颜色？"
  BBox: [x1, y1, x2, y2]（标注了头部区域）
  答案："白色"
```
通过裁剪出bbox的区域作为helper image进行构造监督数据。


### 3.1 交替==监督构造== (Interleaved Supervision Construction)

训练目标是让模型学会在潜在段位置生成有意义的潜在表征。

核心思路：用 teacher 模型从 ground-truth 的 helper image 中提取==最相关的视觉特征作为回归监督目标。==

==也就是教师模型仅仅提供latent的监督信号，这个latent的监督信号来自于训练集里面的helper image构成的候选集，然后通过上下文信息与全局信息进行对latent监督信号query的构造。==

整体的候选思路和毕业论文的提示token的候选思路有一定的相似。

teacher和student模型均选取的是同一个模型==Qwen2.5-VL-7B==

##### 第一步：候选视觉特征生成

Teacher 首先用冻结的 vision encoder 编码 ==helper image==
这里通过Multimodal Projector（一个可学习的线性层）将ViT编码过后的图像对齐到LLM 的语言/推理空间∈ R^3584
得到稠密 patch 特征池：
```
C_i = f_vis(I_i) = {c_{i,j} ∈ {R^H}_{j=1}^{P_i}}

  其中:
  H    = hidden dimension（隐藏维度，3584）
  P_i  = helper image I_i 编码后的 patch 数量
```
==C_i构成候选池，为挑出给latent做监督的教师tokens做准备。==
##### **第二步：空间聚合（Spatial Aggregation）**: 

==高分辨率图像的个别 patch 可能只捕捉局部纹理而非语义概念。==引入阈值 L 进行自适应密度调整。也就是==有些图片的patch太多了，可能只能表达一部分的纹理，但不能完全表达视觉上的某一区域的特征，因此对于过大的patch数量需要进行缩小，使每一个patch都能表达视觉上面的语义概念==：

```
C'_i = GroupMean(C_i, L),  如果 P_i ≥ L   (patch 过多 → 局部窗口池化)
C'_i = C_i,                如果 P_i < L    (patch 足够 → 保留细粒度)

GroupMean: 将 P_i 个 patch 序列聚合为 L 个语义单元
L = 784 (OOD 实验中的目标组大小)
```

group mean：

```
假设原图编码出 P_i = 3136 个 patch（56×56 网格）
目标 L = 784

GroupMean 做法：
  把 56×56 的 patch 网格划分成若干个空间窗口
  每个窗口内的 patch 做平均 → 压成 1 个特征
  3136 个 patch → 784（28*28） 个特征
  
把相邻 patch 融合成更大的语义单元
```

> **设计动机**: 解决"高分辨率 helper image 的 patch 过多导致选择噪声大"的问题。GroupMean 确保后续选择操作始终在语义稳健的特征上进行，不受输入分辨率波动的影响。

#### Teacher 引导的选择性感知建模

Teacher 构造上下文感知的 ==query `q_i`，从候选池 C'_i 中选出 top-K 最相关特征作为监督集 Z_i。==

#### ==第三步：**Query 构造==（精细化的三路融合）**:

```
全局意图 (Global Intent):
  r_txt = MeanPooling(输入文本的最终层 hidden states)
  r_img = TextGuidedAttention(输入图像的 patch 特征)  # 文本引导的图文注意力
  u     = (1/2)(r_txt + r_img)  ∈ R^3584   # 全局意图向量
u代表的是整个任务的视觉目标是什么。

局部推理上下文 (Local Reasoning Context):
  q_text[1,i] = Average(step 1 到 step i 的所有文本推理 hidden states∈ R^3584)
  q_text代表的是模型此刻需要什么，在推理什么。
  
  z̄[1,i-1]   = Average(step 1 到 step i-1 的所有潜在推理（helper image）的 hidden states∈ R^3584)
  z̄[1,i-1]代表的是模型上一步看到了什么，前面的latent（辅助图像的hidden state）是什么。
  

最终 Query:
  q_i = Average(u, q_text[1,i], z̄[1,i-1])
```

TextGuidedAttention()：关于这个的具体过程与公式，文中没有给出明确的解释，到底是怎么进行TextGuidedAttention的。
找到他的代码过后让agent读了一下，其实就是对图像做文本的交叉注意力。

> **设计洞察**: 这不是简单的"全局平均池化"，而是三路解耦融合：全局意图（u）回答"整个问题的视觉目标是什么"，当前文本推理（q_text）回答"此刻我在推理什么"，上一步潜在状态（z̄）回答"上一步我看到了什么"。==这种层次化 query 设计确保选择的是"此刻最需要的"视觉信号，而非"泛泛相关的"视觉信号==。

#### 第四步：选择Top-K

```
对 C'_i 中每个特征 c'_j 计算 cos(q_i, c'_j)
取 top-K 个最相似特征 → 监督集 Z_i = {z_1, ..., z_K}
k在实验中为8
```

#### 最后：Momentum Teacher Model

> 采用==自监督策略==：teacher 是训练模型（student）的 momentum 副本，即参数的时间平滑版。这保证了监督信号稳定，且与 student 演化的表征空间良好对齐。

```
Momentum 更新:
  θ_m ← τ · θ_m + (1 - τ) · θ

  其中:
  θ_m  = momentum teacher 参数
  θ    = student 模型参数（当前正在训练的模型）
  τ    = EMA 衰减因子（本文 τ = 0.999）
```

> **设计动机**: 不用外部固定 teacher（如 CLIP）是因为 ILVR 的潜在表征空间在训练中持续演化，固定 teacher 的特征空间会与 student 脱节。Momentum teacher 作为 student 的"慢速镜像"，提供稳定但同步的监督信号。
> ==student 变强 → teacher 慢慢跟上 → teacher 给出的监督信号变好 → student 被更好的信号训练 → student 进一步变强。==


---

### 3.2 ==两阶段SFT==训练策略 (Two-Stage Learning)

#### Stage 1: 交替文本-潜在联合监督

> 第一阶段强制精准感知建模：teacher 选出的特征 Z_i 作为 teacher-forced 输入和监督，训练 student 的 K 个 `<|latent_pad|>` 位置。

```
联合损失:

L_S1 = L_CE(X_text) + λ_sim · (1/K) Σ_i Σ_{t∈T_i} (1 - cos(h_{t-1}, z_t))

  其中:
  L_CE(X_text)    = 文本 token 的标准交叉熵损失
  T_i             = 推理步 i 的 latent token 索引集合
  h_{t-1}         = student 在 latent 位置 t-1 的 hidden state
  为什么不是h_t,因为h_{t-1}代表的当下latent，因为是上一个hidden state直接作为当下生成latent的输入，因此要与h_{t-1}做对齐
  z_t             = teacher 在位置 t 选出的目标特征
  λ_sim           = 对齐权重（本文 λ_sim = 1）

  核心思想: 1 - cos(h_{t-1}, z_t) 是余弦相似度距离
           鼓励 student 生成的 hidden state 与 teacher 选出的视觉特征对齐
```

> **设计动机**: 这一步是"教会模型在潜在段该编码什么"。student 通过 teacher forcing 学到：给定当前推理上下文，潜在段应该包含与 teacher 从 helper image 中选出的特征一致的视觉信息。==cosine 相似度损失比 MSE 更适合——因为它只约束方向不约束幅度，给 hidden state 留有余量==。

#### Stage 2: 纯文本监督 + 潜在松弛（==用去掉teacher的latent监督的SFT替代RL==）

> 第二阶段移除严格的对齐约束，让模型自由探索潜在推理过程（不再强制student输出latent，因为latent的监督已经被取消了），将潜在状态作为后续 token 的内部先验。

```
L_S2 = L_CE(X_text)

  变化:
  1. 移除 latent alignment loss
  2. 将自生成的 hidden state 直接作为下一个潜在位置的输入
  3. 仅优化文本部分
```

> **设计动机**: Stage 1 用 teacher forcing 装上了"感知拐杖"，但推理时是没有 teacher 的。Stage 2 的松弛让模型从"模仿 teacher 的选择"过渡到==自主决定潜在内容==——这类似于"先学规则再自由发挥"，避免推理时对 teacher 的依赖。两阶段的对比可见实验结果：Stage 2 全面优于 Stage 1。

#### 训练超参数

| 超参数 | Stage 1 | Stage 2 |
|---|---|---|
| Learning Rate | 1×10⁻⁵ | 1×10⁻⁵ |
| Batch Size | 1 | 1 |
| Gradient Accumulation | 8 | 1 |
| Latent Tokens (K) | 8 | 8 |
| Align Weight (λ_sim) | 1.0 | N/A |
| EMA Decay (τ) | 0.999 | N/A |
| Epochs (IID) | 15 | 15 |
| Epochs (OOD) | 2 | 1.5 |

硬件: 8× NVIDIA H200 GPU, DeepSpeed Zero-3, AdamW + cosine LR scheduler, weight decay 0.01。Judge 模型: Qwen2.5-VL-72B（开放式评估）。

#### 整体方法 Motivation 小结

ILVR 的设计逻辑链可以用一句话贯穿：==用交替结构解决"静态"，用选择性感知解决"压缩"==。交替式文本-潜在生成让视觉信息随推理动态演化；momentum teacher 的 top-K 特征选择确保每步潜在段都精准编码当前推理所需的视觉信号，而非过度压缩的全局摘要。两阶段训练则实现了从"teacher-guided 对齐"到"自主潜在推理"的平滑过渡。

---

## 4. 实验

### 数据集

| 数据集       | 划分             | 关键特征                                   |
| --------- | -------------- | -------------------------------------- |
| COMT      | IID (3.4k/400) | 原子操作：==细粒度==感知任务（创建、删除、选择、更新）          |
| VSP       | IID (1k/400)   | 序列规划：==长跨度视觉状态变化跟踪==                   |
| Zebra-CoT | OOD (10k/-)    | 复杂推理：科学（物理、图）、逻辑（棋、密码、迷宫）、3D（计数、规划、具身） |

OOD 设置的特点是==任务类型不匹配==：训练用 Zebra-CoT 科学和视觉逻辑子集，但测试在 EMMA BENCH（额外覆盖数学、化学、编程）、VisuLogic（位置、定量、风格推理）和 held-out 2D 推理上。
### 测试的模型：

Standard baselines:
Zero-shot  → 不微调，直接推理（Qwen2.5-VL-7B  原始能力）
Direct-FT  → 微调，但只训练"直接给答案"，不训练推理过程
CoT-FT     → 微调，训练完整的文本 CoT 推理（有中间推理步骤，但纯文本，无 latent）

Latent reasoning:
Mirage     → 单步 latent，全图 mean pool 压缩
==(Stage1)是只做到stage1，stage2是完全体==
### 主要结果

**表1: IID （训练集和测试集是一个大的数据集）性能对比（COMT 和 VSP）**

| 方法                    | 范式                  | COMT Avg (Qwen2.5) | VSP Avg (Qwen2.5) | COMT Avg (Qwen3) | VSP Avg (Qwen3) |
| --------------------- | ------------------- | ------------------ | ----------------- | ---------------- | --------------- |
| Zero-shot             | Direct Ans.         | 38.8               | 19.0              | 37.0             | 19.0            |
| Direct-FT             | Direct Ans.         | 53.0               | 72.0              | 64.5             | 60.8            |
| CoT-FT                | Text CoT            | 55.8               | 47.0              | 59.8             | 61.8            |
| Mirage (Stage1)       | Single-step         | 48.5               | 65.8              | 58.0             | 71.3            |
| **ILVR (Stage1)**     | **Interleaved**     | 57.0               | 77.3              | 64.8             | 75.0            |
| Mirage (Stage2)       | Single-step         | 56.0               | 76.0              | 65.3             | 78.3            |
| ==**ILVR (Stage2)**== | ==**Interleaved**== | ==**60.8**==       | ==**81.5**==      | ==**70.5**==     | ==**82.8**==    |

**关键发现**:
- ILVR 在两个 backbone 上均全面领先，Qwen3-VL-8B 上 COMT 达 ==70.5%（+5.2%）==、VSP 达 ==82.8%（+4.5%）==
- 交替式文本-潜在推理带来一致且与 backbone 无关的增益
- Stage 2 全面优于 Stage 1，验证了"潜在松弛"策略的有效性

**表2: OOD 泛化对比（EMMA BENCH / VisuLogic / Zebra-CoT）**
数据集：
1、EMMA
专注于==推理==
覆盖四个学科：

```
Chemistry（化学）→ 化学方程式推理，要追踪分子结构变化
Coding（编程）   → 代码逻辑追踪，要逐行看程序执行流程
Math（数学）     → 几何/图论推理，要分析图形结构
Physics（物理）  → 物理过程推理，要理解状态变化
```

2、VisuLogic
1,000 道人工验证的题目
该数据集针对==纯视觉推理==，刻意堵死"语言推理捷径"。很多 benchmark 你靠文本推理就能绕过看图，VisuLogic 不行，不看图就答不了。

| 模型                | 范式                              | EMMA Avg     | VisLog Avg   | Zebra Avg    | **Total**    |
| ----------------- | ------------------------------- | ------------ | ------------ | ------------ | ------------ |
| VisionR1          | Reasoning (RL)纯用RL训练不用SFT       | 24.3         | 15.2         | 45.0         | 29.5         |
| PixelReasoner     | Tool-use（模型直接检视和操作图像像素）         | 23.5         | 23.4         | 45.5         | 31.6         |
| Bagel-Zebra       | 用Zebra-cot微调的Bagel（字节seed的mllm） | 28.0         | 28.9         | -            | -            |
| CoT-FT            | Text CoT                        | 27.8         | 25.9         | 44.0         | 33.6         |
| Mirage            | Single-step                     | 27.0         | 26.6         | 47.3         | 34.3         |
| **ILVR (Stage2)** | **Interleaved**                 | ==**33.3**== | ==**29.3**== | ==**47.8**== | **==37.5==** |


**关键发现**:
- ILVR 总均 ==37.5%==，超 Mirage +3.2%、VisionR1 +8.0%、PixelReasoner +5.9%
- ==仅在 10k 子集上训练==，却在 EMMA BENCH 和 VisuLogic 上超越了用 180k 全量数据训练的 Bagel-Zebra（EMMA: 33.3 vs 28.0；VisLog: 29.3 vs 28.9）
- 击败了大量使用 RL 的 SOTA 推理模型，且无需任务特定微调

### 消融实验

**表3: 交替范式 + 选择机制消融**
数据集和实验2的ood是一样的
==没有和基座模型去比就很奇怪==

| 推理范式                   | 感知机制          | Total Avg           |
| ---------------------- | ------------- | ------------------- |
| Single-step (Mirage)   | Mean Pooling  | 31.5                |
| Single-step（单步ILVR）    | Selective     | 32.4 (+0.9)         |
| **Interleaved (ILVR)** | **Selective** | **==34.8 (+3.3)==** |

结论：选择性感知从 31.5% 提升到 32.4%（+0.9%），交替范式进一步提升到 34.8%（+2.4%），==两者缺一不可==。


**表4: 对齐权重 λ_sim 敏感性**
==就是文本和latent的loss中latent前面的那个系数==
数据集和第二个实验一致

| λ_sim | Total Avg    |
| ----- | ------------ |
| 0.1   | 31.8         |
| 0.5   | 33.3         |
| **1** | **==34.8==** |
| 2     | 31.6         |
| 10    | 33.6         |


结论：==λ_sim = 1 最优==。过小削弱潜在监督和感知锚定，过大过度约束潜在表征、阻碍适配后续推理步。

**Latent Size K 分析** (Fig.3): K = 8 在所有 benchmark 上最优。K 更小则表征能力不足，K 更大则引入冗余内容削弱逐步更新。
![[photo/ILVR/Pasted image 20260813200947.png]]
### 效率分析

| 方法            | 平均推理时间 (s/样本) |
| ------------- | ------------- |
| VisionR1      | ==416.7==     |
| PixelReasoner | 322.5         |
| Bagel-Zebra   | 296.5         |
| **ILVR**      | **==42.3==**  |

ILVR 实现了 ==8-18 倍推理加速==。原因是 ILVR 通过更新紧凑潜在状态完成多步推理，绕过了反复像素级处理和中间图像生成——这恰恰是上述 baseline 运行时间的主要来源。

---

## 5. 局限性与未来方向

#### (1) ==缺少 RL== 直接优化潜在轨迹
> 当前训练依赖 SFT 式的对齐监督，未引入 RL 直接优化潜在轨迹（latent trajectory）。整合 RL 可能进一步增强多步规划能力。

#### (2) 潜在表征不可读
> 虽然 attention map 提供了间接洞察，但生成的潜在表征本身==不直接人类可读==。探索将 latent 解码回像素空间的机制仍是开放挑战。

### 作为专家，我认为还有这些盲点

#### (1) K 固定为常数的僵化
> K = 8 是全局最优，但不同推理步的视觉复杂度差异巨大（简单计数 vs 复杂棋局）。==固定 K 是一刀切==——简单步浪费预算，复杂步可能不够。LVR 的消融已显示"LatentEnd 自由终止"策略不稳定，但 ILVR 未探索如"软终止"（基于 entropy 或置信度的动态 K）等替代方案。对应章节: 3.1 / Fig.3。

#### (2) Momentum Teacher 和 候选选择方式的僵硬
> 1、Momentum teacher 是 student 的 EMA 副本，但训练初期 student 能力弱，teacher 给出的"最相关特征"可能质量差，形成==弱-弱的确认偏差循环==。论文未报告 Stage 1 前几个 epoch 的 teacher 选择质量分析。
> 2、构造候选池之后的query构造阶段的方法过于僵硬，例如在做前面text都做出了哪些推断的信号这一方面，应更考虑近期所关注的区域，也就是注意力应该放在近期的文本上，但该文章将前面所有的text 的hidden state进行平均，绝对的照顾全局的推理，较为直接，不太合适。

#### (3) Helper Image 依赖限制了"纯自主"性
> 训练阶段的监督目标来自 ground-truth interleaved 轨迹中的 helper image。这意味着模型学习的是=="如何从已有中间图像中选特征"而非"从零想象中间状态"==。Stage 2 虽然松弛了对齐，但潜在内容仍受 Stage 1 学到的 helper image 模式约束。对应章节: 3.2 / 3.3。


> **延伸思考**: ILVR 的 momentum teacher 选择机制本质上是一种"推理时蒸馏"——能否将这个机制与 RL 结合？即用 RL 信号直接优化"选择什么特征"而非"对齐到什么特征"，可能突破当前 SFT 上限。

---

> **精读备注**: ILVR 是本文件夹中 latent reasoning 系列的关键一环。与 LVR（单步、BBox 引导）和 Mirage（单步、全图压缩）相比，ILVR 的核心进步在于==交替性（interleaved）==——让潜在视觉表征随推理步骤动态演化，而非一次性注入。与 SLVR（语义增强、多查询对齐）相比，ILVR 更关注"何时选什么"（momentum teacher 的上下文感知选择），而 SLVR 更关注"潜在表征编码什么"（属性级语义监督）。技术路线上，ILVR 的 momentum teacher + 两阶段训练更接近 MoCo 式自蒸馏，而 SLVR 的多查询策略更接近对比学习。可延伸的思路：将 ILVR 的交替结构与 SLVR 的语义增强结合——交替式生成语义富集的潜在表征。
