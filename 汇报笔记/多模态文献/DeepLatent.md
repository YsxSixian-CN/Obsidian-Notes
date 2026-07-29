# DeepLatent: Think with Images via Parallel Latent Visual Reasoning

>
> **论文信息**
> - **标题**: DeepLatent: Think with Images via Parallel Latent Visual Reasoning
> - **作者**: Dongchen Lu¹, Zhimo Li², Mao Shu¹, Huo Cao¹ (¹Baidu Inc. ²Peking University)
> - **发表时间**: 2026年5月 (arXiv:2605.00662v1)
> - **代码**: https://github.com/ludc506/DeepLatent
> - **基座模型**: Qwen2.5-VL-7B

---

## 1. 问题与背景

### 痛点：现有解决方案的缺陷

"Thinking with Images"（让模型在推理过程中动态更新视觉状态）是 VLM（Vision-Language Model，视觉-语言模型）的新前沿。但现有工作沿两条路线分化，各有硬伤：

#### (1) 工具辅助方法（Tool-assisted）的缺陷

通过外部工具（裁剪、放大、OCR、可执行代码等）对图像做显式操作。

- **高延迟**：每一步工具调用都要重新编码图像，推理慢（Thyme 单步 2375ms，DeepEyes 3324ms）
- **操作类型受限**：只能调用预定义的工具 API，灵活性差

#### (2) 潜在视觉推理（Latent Visual Reasoning）的缺陷

不调用外部工具，而是在自回归（AR，Autoregressive）框架内生成隐式视觉 token 来内化中间视觉推理。

- **性能不如工具方法**：在 HRBench 等高分辨率基准上最多落后 5%
- **latent token 信息含量低**：Li et al. (2026) 的实证分析指出，先前工作的 latent token 存在严重的 **token 间同质性（inter-token homogeneity）**，包含的有效视觉信息很有限

#### (3) ==AR 范式的两个系统性偏差==（本文核心洞察）

作者把"latent token 信息量低"这个现象，追溯到 AR 生成范式的两个根本性偏差：

| 偏差 | 含义 | 后果 |
| --- | --- | --- |
| **结构不匹配（Structural Mismatch）** | 图像是连续的 2D 场，语义来自空间邻域；而 AR 是单向因果链，把图像压成 1D 序列 | latent 难以捕捉空间语义 |
| **信息源偏离（Information Source Deviation）** | AR 中后期的 latent 主要以**更早的 latent 隐藏状态**为条件，而非以图像特征为条件 | 信息流从"图像→latent"变成了"latent→latent"；且这些 latent 状态与视觉编码器输出的分布差异巨大，削弱了预训练的视觉-语言对齐 |

### 核心假设

> **假设**：如果 (1) 让所有 latent **并行生成**，消除 AR 的结构不匹配；(2) 让每一个 latent 都**直接锚定在原始图像特征**上，消除信息源偏离——那么 latent token 就能携带真正有效的视觉信息，从而逼近甚至超越工具辅助方法的性能，同时保持潜在推理的效率优势。

---

## 2. 概览和贡献

### 一句话定位

**DeepLatent 是一个"并行 + 图像锚定"的潜在视觉推理框架**，用一个专用的 LatentFormer 在单次前向传播中并行生成所有 latent state，并让每个 latent 都直接从原始图像特征中提取信息，同时配套连续空间的强化学习算法来优化这些 latent。

### 核心贡献 (Key Contributions)

> **贡献一：==并行潜在推理框架==**
> 提出 LatentFormer，用可学习的 2D latent query（潜在查询）通过多层交叉注意力直接在图像特征上构建 latent grid（潜在网格），一次前向传播生成全部 latent。打破了此前 latent 方法"逐 token 自回归生成"的串行范式，同时解决结构不匹配与信息源偏离两大偏差。

> **贡献二：连续空间强化学习算法**
> 设计了连续空间的 GRPO（Group Relative Policy Optimization，组相对策略优化）。标准 GRPO 只能优化离散文本 token，==本文把动作空间扩展到包含连续的 modulation（调制）参数==，直接在 embedding 空间优化 latent 质量。

> **贡献三：==DeepLatent-180K 数据集**==
> 构建了一个专为潜在视觉推理设计的大规模数据集，通过三阶段自动化筛选流水线保证每条样本都**严格需要**中间视觉推理（没有中间图就答不对），并补充了高分辨率图像。

---

## 3. 模型方法

### 整体架构概览

```
输入: 问题图像 I₀ + 问题 q
       ↓
┌──────────────────────────────────────────────────┐
│  Qwen2.5-VL (ViT + LLM)                          │
│  正常生成文本 token……                              │
│  当 LLM 输出 <latent> 时，中断自回归解码           │
└──────────────────────────────────────────────────┘
       ↓ 注入 3 个可学习 embedding
┌──────────────────────────────────────────────────┐
│  LatentFormer (专用、轻量)                         │
│   • 2D latent grid (可学习) × 图像特征 交叉注意力   │
│   • 三个调制参数: scale / latent / image           │
│   → 并行生成 latent grid Z                         │
└──────────────────────────────────────────────────┘
       ↓ 单次前向，插回序列
序列形式: <latent> e_s e_l e_i Z </latent>  → 文本生成继续
```

与传统 AR latent 方法的关键区别（Figure 1 的核心对比）：

| 维度           | AR latent（如 Monet）        | DeepLatent           |
| ------------ | ------------------------- | -------------------- |
| **生成方式**     | 自回归，==逐 token 串行==        | LatentFormer 并行，单次前向 |
| **信息来源**     | 后期 latent 依赖前期 latent 隐状态 | 每个 latent 直接锚定原始图像特征 |
| **是否对齐 VLM** | latent 分布偏离编码器输出          | latent 始终基于图像特征      |

### 3.1 Latent 构建：三个调制状态

当 LLM 发出 `<latent>` token 时，中断自回归解码，注入三个可学习 embedding，LLM 据此产生三个隐藏状态：

| 隐藏状态 | 角色 | 作用 |
| --- | --- | --- |
| **h_s**（scale-control，尺度控制） | 决定 latent 空间尺度 | 经 latent scale head 预测 grid 高宽（两个独立离散分布） |
| **h_l**（latent-modulation，潜在调制） | 驱动视觉搜索 | 调制 latent query，定位相关区域 |
| **h_i**（image-modulation，图像调制） | 执行隐式视觉编辑 | 调制问题图像特征，合成辅助结构 |

三者**严格解耦（decoupled）**，各管一类。

#### 空间 latent query

维护一个可学习的 latent 网格 `L ∈ R^(M_H×M_W×d)` 作为 LatentFormer 的查询模板，最大尺寸 `M_H = M_W = 16`（最多 256 个 token / latent block）。

- **训练时**用 GT grid 尺寸 `(H*_z, W*_z)`（由 assistant image 特征维度推导）
- **推理时**用预测的尺寸 `(Ĥ_z, Ŵ_z)`

```
尺度预测:
  p̂_H = MLP_h(h_s),  Ĥ_z = argmax(p̂_H)
  p̂_W = MLP_w(h_s),  Ŵ_z = argmax(p̂_W)
  → 将 L 空间缩放到 H_z × W_z × d
```

#### 随机仿射调制（Stochastic Affine Modulation，Eq.3）— 关键细节

这是本文一个精巧的设计。对每个调制状态 `h_x (x ∈ {l, i})`，独立 MLP 预测**逐通道**调制参数 `[γ_x, β_x, logσ_x] ∈ R^(1×1×3d)`，对 latent query 和图像特征分别做：

```
L̃ = γ_l ⊙ L + β_l + σ_l ⊙ ε_l        (latent query 调制)
     系数×特征+偏移+随机噪声
Ĩ = γ_i ⊙ I₀ + β_i + σ_i ⊙ ε_i        (图像特征调制)

其中 ε_l, ε_i 是 i.i.d. N(0,1) 噪声
```
==经过随机仿射调制之后，L̃与Ĩ的数据格式依然是embedding的数据类型==
**L̃**：一张 `(H_z, W_z, d)` 的"二维网格"。
**Ĩ**：图像特征。ViT 编码图像后通常输出 `(N_img, d)`，即 N_img 个 d 维向量排成一条序列（比如 256 个视觉 token）；或者也排成 `(H_img, W_img, d)` 的网格。两种排列只是"同一个东西换个摆法"。

**设计合理性（非常重要）**：
- 把**确定性仿射变换**（`γ⊙·+β`）和**重参数化的随机扰动**（`σ⊙ε`）耦合在一起
- 注入的噪声在训练时充当**隐式正则化器（implicit regularizer）**，促进 latent 空间更平滑、提升泛化
- **推理时省略随机项**，保证确定性执行
- 这个随机性还有一个"附带"的好处：它自然地为后面的连续空间 RL 定义了**高斯动作分布**（见 3.3），可谓一箭双雕

### 3.2 LatentFormer 结构（Eq.4）

一个轻量的 latent transformer，K 个堆叠 block（默认 **1 层**）。从初始网格 `Z⁽⁰⁾ = L̃` 出发，每个 block：

```
Z' = Z⁽ᵏ⁻¹⁾ + SelfAttn( R_2D(Z⁽ᵏ⁻¹⁾) )              # 自注意力精炼
Z⁽ᵏ⁾ = Z' + CrossAttn( R_2D(Z'), R_2D(Ĩ), Ĩ )        # 与图像特征交叉注意力

# R_2D(·) 表示 2D-RoPE（二维旋转位置编码）
# 最终 Z = Z⁽ᴷ⁾ ∈ R^(H_z × W_z × d)，展平为 H_z·W_z 个 latent token
```

注意：交叉注意力始终面向**被调制的图像特征 Ĩ**，这就是"图像锚定"的实现——每个 latent 都直接从图像拿信息，而非从前一个 latent 拿。

### 三阶段训练流水线（整体）

```
SFT Stage 1: 交错图文训练（带 assistant image）+ 缓存 teacher 视觉状态
       ↓
SFT Stage 2: 用 latent block 替换 assistant image，LatentFormer 蒸馏重建 teacher 状态
       ↓
RL Stage:    连续空间 GRPO，联合优化文本生成 + latent 调制
```

#### SFT Stage 1：交错推理（Interleaved Reasoning，Eq.1）

用带 assistant image（助手图像，即推理过程中作为中间视觉上下文的图）的图文交错轨迹，做标准 next-token prediction：

```
L_S1 = - Σ_t∈T  log p_θ( y_t | y_<t, q, I₀, I_{1:N} )
```

训练完后，==对同样轨迹做一次前向，**缓存每个 assistant image 对应的 LLM 隐藏状态**==，作为 Stage 2 的 =="teacher 视觉状态（teacher visual states）"==。

> 要点：蒸馏目标是**带 assistant image 时 LLM 自己产生的隐藏状态**，而不是原始视觉特征。即让 latent 去"模拟"模型看到真图时的内部状态。

#### SFT Stage 2：Latent 蒸馏（Eq.5-8）

把==轨迹里的 assistant image 换成 latent block==，让 LatentFormer 在只有问题图 `I₀` + 推理上下文的条件下，重建 Stage 1 缓存的 teacher 状态。损失由三项组成：

```
1) 文本 next-token 预测:
   L_CE = - Σ_t∈T log p_θ(y_t | y_<t, q, I₀, Z_{1:N})

2) 蒸馏对齐（余弦相似度损失，Eq.6）:
   L_Align = (1/|D||P|) Σ_d Σ_p [ 1 - cos(h^T_{d,p}, h^S_{d,p}) ]
   # h^T, h^S 分别为 teacher / student 在选定层 d、对齐位置 p 的隐藏状态

3) latent 尺度监督（Eq.7）:
   L_Scale = CE(p̂_H, H*_z) + CE(p̂_W, W*_z)

总损失:
   L_S2 = L_CE + λ_Align·L_Align + λ_Scale·L_Scale
```

**关键超参数**：`λ_Align = 4.0`，`λ_Scale = 0.5`。对齐损失权重远大于尺度损失，说明作者把"latent 能否重建 teacher 状态"视为核心目标。

### 3.3 连续空间强化学习（Continuous-Space GRPO）— 核心创新

**动机**：SFT 蒸馏有上限。RL 可以进一步优化"何时调用 latent"（离散决策）和"如何调制 latent"（连续决策）。但标准 GRPO 只能优化离散 token，无法直接优化连续调制参数。

**做法**：扩展动作空间，同时包含：
- **离散动作**：文本 token、`<latent>` token
- **连续动作**：`MLP_l`、`MLP_i` 产生的调制输出

随机仿射调制（Eq.3）天然定义了高斯动作分布。策略 `π_θ` 让调制 MLP 预测高斯参数，rollout 采样得到 `L̃_old`、`Ĩ_old`，其对数概率（Eq.9）：

```
log π_θ(L̃_old) = log N( L̃_old; μ^l_θ, (σ^l_θ)² )
log π_θ(Ĩ_old) = log N( Ĩ_old; μ^i_θ, (σ^i_θ)² )

# μ^l_θ = γ_{θ,l} ⊙ L + β_{θ,l}， μ^i_θ = γ_{θ,i} ⊙ I₀ + β_{θ,i}
```

采样后的调制被**冻结的 latent 模块**确定性地映射成 Z，所以 **Z 本身不作为 RL 动作**（只优化调制参数，不动 LatentFormer 本体）。

**重要性比与 KL（Eq.13-16）**：

```
连续动作的比率:
  r(θ) = exp( log π_θ(a_old) − log π_old(a_old) )
  # 用对角高斯密度计算

连续动作的 KL（闭式解）:
  D_KL(π_θ ∥ π_ref) = ½ Σ_j [ log(σ²_ref,j / σ²_θ,j)
                              + (σ²_θ,j + (μ_θ,j − μ_ref,j)²) / σ²_ref,j − 1 ]

离散 token（含 <latent>，它在共享词表里）用标准 categorical 比率与 KL
```

**GRPO 目标（Eq.10-11）**：

```
优势归一化:  A^(g) = (R(g) − mean({R^(j)})) / std({R^(j)})

J(θ) = E[ (1/G) Σ_g (1/|M(g)|) Σ_t∈M(g)
          min( r_{g,t}·A^(g), clip(r_{g,t}, 1−ε, 1+ε)·A^(g) )
          − β_KL·D_KL(π_θ ∥ π_ref) ]
```

其中 `M(g)` 索引轨迹 g 中的所有策略动作（文本、`<latent>`、连续调制）。

**奖励设计**：

```
R = 0.9·R_Acc + 0.1·R_Format
# R_Acc: 最终答案正确=1（由大 VLM 判定），错误=0
# R_Format: 使用 \boxed{} 格式=1
```

> 关键设计：**冻结视觉编码器、LatentFormer、MLP_s**，RL 阶段只更新 LLM 和两个调制 MLP（MLP_l、MLP_i）。目的是保住 SFT 学到的 latent 构建能力，只让 RL 微调"怎么调制"。

### 3.4 ==DeepLatent-180K 数据集==

现有交错数据集两个问题：很多样本==没有中间图也能答对==（对潜在推理没有监督价值）；Visual Search 数据==分辨率不够==。

**数据构成**（两大类交错样本 + 单图样本，共约 180K）：

| 类别 | 子类型 | 说明 |
| --- | --- | --- |
| **Visual Search（视觉搜索）** | Crop（裁剪）、Refocus（重聚焦） | 聚焦相关区域 |
| **Visual Synthesis（视觉合成）** | Checkers、Jigsaw、Geometry、Maze、Physics、Tetris、Connect Four | 构造中间状态（拼图、迷宫、棋盘等） |

**数据来源**：现有 VLM 数据集（Zebra-CoT、ReFocus、CogCoM、Thyme-SFT）+ 高分辨率图像（SAM-1B、FineRS、V*、InfoVQA、PosterSum，用 ==Qwen3-VL-32B== 生成 QA
（
高分辨率图像
    → Qwen3-VL-32B 针对局部细节【生成 QA】
    → Thyme-7B 把 QA【展开成带助手图的交错轨迹】
    → 然后才进入筛选
））。

**三阶段自动化筛选流水线**（保证每条样本都"必须有中间视觉推理"）：

```
Step 1 推理评估:    Qwen3-VL-32B 评估完整轨迹，丢弃答案错误/逻辑有缺陷的（没说具体方法）
       ↓
Step 2 助手图验证:  Qwen3-VL-32B检查每个 assistant image
                   • 一致性(与中间文本视觉对齐) + 充分性(证据足以推出答案)
                   （没说一致性和充分性的具体检测方法）
       ↓
Step 3 必要性过滤:  让 Qwen2.5-VL-7B 在【看不到 assistant image】的情况下答题
                   → 能答对 = 简单样本，丢弃！
                   → 答不对 = 严格需要中间视觉推理，保留
```

> 这个"必要性过滤"很关键：它把数据集收敛到"不进行中间视觉推理就做不对"的硬样本上，让 latent 真正有用武之地。

---

## 4. 实验

### 4.1 主要基准对比（Table 1，13 个基准，三大类）

> 所有数值为准确率（%）。DeepLatent* = SFT Stage 2 仅用视觉搜索子集；DeepLatent = 用完整 DeepLatent-180K。

| 模型 | V* | HR4K | HR8K | MME-RW | MME-RW-Lite | VisualProbe-H | OCRBench | ChartQA | MMStar | RWQA | VisuLogic | TreeBench | BabyVision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-VL-7B（基座） | 76.5 | 68.8 | 65.3 | 57.3 | 44.3 | 23.9 | 86.4 | 86.2 | 61.9 | 67.4 | 20.0 | 37.0 | 12.9 |
| InternVL3-8B | 81.2 | 70.0 | 69.3 | 61.2 | 48.6 | – | 88.0 | 86.0 | 68.2 | 70.8 | 24.9 | 38.5 | 12.9 |
| **Tool-based** | | | | | | | | | | | | | |
| Thyme-7B | 82.2 | 77.0 | 72.0 | 64.8 | 55.2 | – | 86.3 | 86.1 | 65.9 | 70.2 | 23.4 | – | – |
| DeepEyes-7B | 85.6 | 75.1 | 72.6 | 64.1 | 53.2 | 35.1 | – | – | – | – | – | 37.5 | – |
| Pixel-Reasoner-7B | 84.3 | 74.0 | 66.9 | 64.4 | – | 28.8 | – | – | – | – | – | 39.0 | – |
| **Latent** | | | | | | | | | | | | | |
| LVR-7B | 81.7 | 70.8 | 63.0 | – | 50.6 | – | – | – | – | 67.7 | – | 39.0 | – |
| Monet-7B | 83.3 | 71.0 | 68.0 | – | 55.5 | – | – | – | – | – | – | – | – |
| CoVT-7B | 78.5 | 72.5 | 69.9 | 63.3 | – | – | – | – | – | 71.8 | – | – | – |
| DeepLatent-SFT-7B | 84.3 | 76.4 | 73.6 | 63.1 | 52.4 | 35.0 | 85.3 | 84.2 | 63.6 | 71.0 | 24.8 | 37.9 | 14.4 |
| DeepLatent-RL-7B* | 85.3 | 77.9 | 74.1 | 64.1 | 54.1 | 37.7 | 86.2 | 85.9 | 64.1 | 70.6 | 24.5 | 37.3 | 14.9 |
| **DeepLatent-RL-7B** | **84.8** | **77.3** | **74.0** | **64.2** | **53.7** | **38.7** | 86.4 | 86.4 | **65.0** | **71.5** | **25.3** | **39.0** | **16.2** |
| **Δ vs Qwen2.5-VL** | **+8.3** | **+8.5** | **+8.7** | **+6.9** | **+9.4** | **+14.8** | +0.0 | +0.2 | **+3.1** | **+4.1** | **+5.3** | **+2.0** | **+3.3** |

**关键观察**：

1. **高分辨率感知大幅领先**：V*/HR4K/HR8K 较基座提升 8.3–8.7%，且**超过 Thyme（HR4K +0.3、HR8K +2.0）和 DeepEyes（VisualProbe-H +3.6）**——即 latent 范式首次追平/超过工具方法。
2. **VisualProbe-Hard 提升最猛（+14.8%）**，这是最考验细粒度视觉感知的基准，说明"图像锚定"的 latent 确实携带了有效视觉信息。
3. **通用能力不退化**：OCRBench / ChartQA 基本持平（+0.0 / +0.2），证明视觉推理的增益没有以牺牲通用多模态理解为代价。

### 4.2 空间视觉推理（Table 2）

| 模型 | Jigsaw | Multi-view | VSP |
| --- | --- | --- | --- |
| Qwen2.5-VL-7B | 52.0 | 45.9 | 13.5 |
| InternVL3-8B | 50.0 | 51.1 | – |
| LVR-7B | 52.0 | 46.6 | – |
| Monet-7B | 50.0 | 47.4 | – |
| Mirage-7B | – | – | 76.0 |
| **DeepLatent-RL-7B** | **68.0** | **59.4** | **83.7** |

- Jigsaw（拼图）较最强对比方法 +16.0%，Multi-view（多视角）+8.3%，VSP（空间规划）超过 Mirage +7.7%。

### 4.3 视觉思考效率（Table 3）— 本文一大卖点

| 模型 | TPLT（每 latent token 时间） | Latent Tokens（每 block） | Thought Time（单步） |
| --- | --- | --- | --- |
| Thyme-7B（工具） | – | – | 2375ms |
| DeepEyes-7B（工具） | – | – | 3324ms |
| Monet-7B（AR latent） | 34.9ms | 6.5 | 227ms |
| **DeepLatent-RL-7B** | **1.0ms** | 82.7 | **86.1ms** |

- 比 Monet **每 token 快 35×**、单步快 2.6×——尽管 DeepLatent 每块产生的 latent token 是 Monet 的 **12.7 倍**（82.7 vs 6.5）。并行 + 单次前向是效率来源。
- 比工具方法 Thyme 快 27×、DeepEyes 快 38×。

### 4.4 消融实验

#### (a) CoT 模态消融（Table 4，DeepLatent-SFT）

| 配置 | V* | HR4K | MME-RW-Lite | MMStar |
| --- | --- | --- | --- | --- |
| Qwen2.5-VL-7B | 76.5 | 68.8 | 44.3 | 61.9 |
| +Text-only CoT | 81.3 | 72.3 | 50.2 | 63.2 |
| +Visual-only CoT | 80.7 | 71.1 | 47.5 | 57.5 |
| +Interleaved CoT †（无蒸馏） | 82.1 | 73.4 | 51.3 | 63.3 |
| +Interleaved CoT（完整） | **84.3** | **76.4** | **52.4** | **63.6** |

**结论**：
- **Text-only CoT > Visual-only CoT**：纯视觉 latent 单独用反而不如纯文本 CoT，说明视觉 latent 必须**和文本 CoT 配合**才有效。
- 蒸馏损失不可或缺（去掉 † 后多项下降）。

#### (b) LatentFormer 参数消融（Table 5）

| 配置 | V* | HR4K | MMStar | VisuLogic |
| --- | --- | --- | --- | --- |
| 0 层（无 LatentFormer，直接喂 latent） | 83.2 | 74.8 | 62.8 | 22.7 |
| **1 层（默认）** | 84.3 | 76.4 | 63.6 | 24.8 |
| 2 层 | 84.3 | 76.8 | 63.7 | 25.0 |
| 无 latent 调制 | 82.7 | 75.1 | 62.9 | 22.9 |
| 无 image 调制 | 83.2 | 76.0 | 63.4 | 23.6 |

**结论**：
- **1 层就拿到大部分增益**，2 层仅边际提升 → LatentFormer 可以很轻量。
- 去掉 LatentFormer（直接把可学习 latent 喂进 LLM，不抽取图像特征）→ HR4K −1.6%、VisuLogic −2.1%，证明交叉注意力（图像锚定）的必要性。
- **latent 调制比 image 调制更关键**（去掉分别掉 1.4% / 0.7%）。

#### (c) 并行 vs 自回归 latent（Figure 4）

- **并行生成**随 latent token 数增加单调上升，~256 token 接近饱和；**AR 生成**在 ~16 token 处达峰，再增加迅速退化，到 576 token 时并行仍稳定。
- 尺度分配：小预算下 Fixed（固定最大尺寸）略好；大尺寸下 Dynamic（动态预测尺寸）更好（能保留 assistant image 宽高比）。

#### (d) RL 优化策略消融（Table 6）— † = RL 阶段不冻结 LatentFormer

| 配置 | V* | HR4K | MMStar | VisuLogic |
| --- | --- | --- | --- | --- |
| DeepLatent-SFT | 84.3 | 76.4 | 63.6 | 24.8 |
| +TextGRPO（只优化文本/<latent>） | 83.8 | 76.5 | 63.4 | 24.6 |
| +TextGRPO † | 83.2 | 75.3 | 63.1 | 23.6 |
| +JointGRPO（联合优化连续调制） | **84.8** | **76.8** | **65.0** | **25.3** |
| +JointGRPO † | 84.3 | 76.1 | 64.7 | 24.9 |

**结论**：
- **纯 TextGRPO 无一致提升**；用标准 GRPO 更新 LatentFormer 反而退化 1.0%（† 行），说明标准 GRPO 会破坏已学的 latent 视觉语义。
- **JointGRPO（本文方法）较 SFT 平均 +0.7%**，MMStar 上 +1.4%；冻结 LatentFormer 时增益更稳。

### 4.5 注意力可视化（Figure 5）

在 LLM 的第 8/16/24 层做 latent-to-image attention 可视化（任务：识别图中的 "ATTENTION" 标牌）：
- **DeepLatent** 在各层都稳定聚焦在 queried 标牌区域；
- **Monet** 注意力散落到背景区域。
→ 图像锚定的并行 latent 保留了更清晰的空间证据。

### 关键超参数一览（附录）

| 阶段 | 关键设置 |
| --- | --- |
| **SFT** | lr=1e-5，batch=1，grad accum=16，weight decay=0.01，Stage1/2 各 1 epoch，max latent 16×16，max latent blocks=5，Stage1 像素 6000×28×28 / Stage2 2500×28×28，λ_Align=4.0，λ_Scale=0.5 |
| **RL** | lr=1e-6，batch=64，rollout=8，temp=0.5，max resp 2048，训练样本 10K，1 epoch，准确率阈值 0.6 |
| **推理** | temp=0.5，top_p=0.5，top_k=5，max_image_pixels=16384×28×28 |
| **硬件** | 8× NVIDIA A800 GPU |

---

## 5. 局限性与未来方向

### 作者（隐含）承认的不足

> 论文**未单独设立 Limitations 章节**，以下为从正文/消融中归纳：

1. **RL 增益有限**：JointGRPO 较 SFT 平均仅 +0.7%。文中也尝试了 latent-invocation reward（鼓励使用 `<latent>`），虽然能让触发次数从 ~25 升到 ~40/100 样本，但**不带来性能提升**，反而使模型生成无意义的多个 latent block，故最终未采用——说明"何时调用 latent"仍未被很好地解决。
2. **数据以单图为主**：DeepLatent-180K 以单图样本为主，多图/多视角推理（Multi-view 仅 59.4%）的提升空间仍在。
3. **Dynamic 尺度并非全胜**：小预算下 Fixed 反而更好，Dynamic 的优势要到大尺寸才体现，尺度预测策略仍有改进空间。

### 作为专家，我认为的潜在盲点

1. **蒸馏目标的"循环依赖"风险**：teacher 视觉状态是"带 assistant image 时 LLM 自己的隐藏状态"，而非真实视觉特征。student latent 实际是在模仿模型看图后的内部反应，如果 teacher 本身有偏差（如对 assistant image 的理解不准），偏差会被 latent 继承。这是一种"自我蒸馏"，而非向更可靠的视觉信号对齐。

2. **必要性过滤的循环性**：Step 3 用 Qwen2.5-VL-7B（即被训练的基座）判断"没有中间图能否答对"来筛数据。这意味着课程完全由基座模型的**当前弱点**定义——基座已经会的被剔除，可能遗漏对更难样本的覆盖；且筛选模型与训练模型同源，存在确认偏差。

3. **答案正确性奖励依赖裁判模型**：R_Acc 由大 VLM 判定对错，裁判模型自身的误差会注入奖励信号，尤其在边界/主观题上。文中未报告裁判一致性或与 GT 的吻合度。

4. **连续动作的高斯假设是简化**：把调制参数建模为对角高斯，忽略了通道间的相关性。对于图像这种强结构化信号，各向同性噪声可能过于粗糙。

5. **缺少失败案例分析**：论文全是聚合指标，没有 case study 揭示 latent 在哪些问题上失效、生成的 latent grid 到底"看到"了什么（除 Figure 5 的注意力图外）。对可解释性贡献有限。

6. **横向比较的不完全公平**：Table 1 中不少对比方法（LVR/Monet/CoVT/DeepEyes 等）大量单元格为 "–"，使得"全面领先"的结论在部分列上无法严格验证。

### 对我的启发

- **随机仿射调制的双重用途很巧妙**：同一个 `σ⊙ε` 既当训练正则化，又为连续 RL 提供可微的高斯动作分布。这种"一处设计服务两个目标"的思路值得借鉴——能否在其他需要"探索 + 正则"的地方（如 CoLVR 的对比负样本构造）复用？
- **"冻结 LatentFormer、只调调制参数"的 RL 策略**呼应了 CoLVR 的发现：直接用标准 RL 动 latent 本体会破坏已学语义。两个工作从不同角度指向同一个结论：**latent 本体要稳，调节要轻**。
- 并行生成 + 2D-RoPE 的组合，是否可以启发我们在 SFT 阶段就让 latent grid 显式建模"空间注意力图"，把隐式的视觉搜索变成可解释的注意力分布？
- 一个可验证的延伸：必要性过滤若改用更强的裁判（如更大模型或集成），是否会改变数据分布进而改变最终性能？这是低成本可做的对照实验。
