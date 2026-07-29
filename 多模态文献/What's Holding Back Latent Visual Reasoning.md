# What's Holding Back Latent Visual Reasoning?

> **论文信息**
> - **标题**: What's Holding Back Latent Visual Reasoning?（是什么阻碍了潜在视觉推理？）
> - **作者**: André G. Viveiros, Nuno Gonçalves, André F.T. Martins, Matthias Lindemann
> - **机构**: Instituto Superior Técnico（里斯本大学高等技术学院）、Instituto de Telecomunicações、TransPerfect、Carnegie Mellon University
> - **性质**: ⚠️ 这是一篇**诊断/分析性论文（analytical paper）**，不是提出新模型的论文。它系统检验"潜在视觉推理到底有没有起作用"，并定位了两类失效模式。本文的诊断主体 **LanteRn** 正是作者团队自己的工作（ref [17]），故对其实现最熟悉。
> - **arXiv**: 2506.15484v2（2026 年 5 月）
> - **代码/数据**: 项目名 **LanteRn**，模型与数据集公开

---

## 1. 问题与背景

### 痛点：潜在视觉推理（Latent Visual Reasoning）的"成色存疑"

前作（LVR、Monet、ILVR、LanteRn）都报告"潜在视觉推理能带来性能提升"，给人一种"让模型在连续潜在 token（latent token）里做视觉思维链（visual CoT）确实有用"的印象。但本文作者认为：**没人真正检验过这些 latent token 到底编码了什么、对最终预测有没有因果作用（causal effect）。**

作者通过因果干预实验，发现现有方法存在**两类核心缺陷**：

> **缺陷一：Latent Bypass（潜在旁路）**
> 模型在推理时**基本忽略**自己生成的 latent token。把 latent 换成完全无信息的"假 token（dummy token）"，精度几乎不变；甚至**直接删掉** latent block 精度也不掉。即 latent token 对最终答案**几乎没有因果贡献**。

> **缺陷二：Latent Representation Collapse（潜在表示坍塌）**
> 即便在能让模型依赖 latent 的诊断数据集上，模型**自己生成的 latent 也"塌缩"成一个狭窄区域**——不同样本生成的 latent 彼此高度相似（余弦相似度 0.8~0.98），却离对应的 ground-truth（真值/oracle）latent 很远。

### 核心假设

> **假设链**：
> 1. 若模型**真的依赖** latent，对 latent 做破坏性干预（intervention）应导致精度显著下降；
> 2. 模型不依赖 latent，**根因在训练数据**——当前数据集的"中间图像（intermediate image）"多为原图裁剪子区域（subregion），信息可从原图轻易恢复，latent 因此对解题"没有增量贡献"，训练时模型自然学会**绕过**它们；
> 3. 当中间图像携带**无法从原图恢复的非平凡信息**（如几何旋转）时，模型**能够**学会依赖 latent；但推理时**无法准确生成**这些 latent，导致坍塌。

---

## 2. 概览和贡献

### 一句话定位

本文用因果干预（causal intervention）与诊断数据集（diagnostic dataset）系统证明：**四个主流潜在视觉推理模型（LVR / Monet / ILVR / LanteRn）的 latent token 对最终答案几乎没有因果作用**，并指出两个瓶颈——训练数据让 latent 变得多余（旁路）、推理时生成的 latent 坍塌失真。

### 核心贡献（Key Contributions）

> **贡献一：揭示 Latent Bypass 现象**
> 对四个现成（off-the-shelf）模型做干预，证明它们在生成答案时**基本上绕过了 latent token**——用无信息 token 替换 latent 后精度维持不变。

> **贡献二：定位根因——训练数据缺乏"增量信息"**
> 指出旁路问题主要诱因是训练数据：以图像子区域作中间监督时，信息可从原图直接恢复，模型无动力使用 latent。通过 **Masked Training** 与 **Tetris 类旋转诊断数据集**，证明当中间信息是非平凡视觉变换时，模型**可以**学会依赖 latent。

> **贡献三：揭示 Latent Representation Collapse 现象**
> 用检索精度（Retrieval）、无关自偏好（USP）、相似度几何分析，证明推理时生成的 latent **坍塌成彼此高度相似、却远离真值**的窄区域。

---

## 3. 模型方法

> ⚠️ 本文"方法"不是新模型架构，而是**一套诊断方法论（diagnostic methodology）**：统一训练框架回顾 → 四模型差异拆解 → 因果干预设计 → 诊断数据集设计 → 潜在表示几何分析。

### 3.0 被诊断对象的统一训练框架

四个被分析模型（LVR、Monet、ILVR、LanteRn）都遵循同一范式：在标准自回归解码中插入 latent 推理段，用特殊 token `latent_start`（Lₛ）和 `latent_end`（Lₑ）界定。进入 Lₛ 后，模型停止生成离散文本 token，转而**直接输出连续隐藏状态（hidden states）**作为 latent，经固定步数（如 6~12 步）后插入 Lₑ，恢复文本生成。

**统一训练目标（式 1）**：

```
L = -(1/T) Σ log P_θ(y_t | y_<t, z, x)        ← Next Token Prediction（下一 token 预测）
      + (γ/K) Σ ℓ(ẑ_k, z*_k)                   ← Latent Alignment（潜在对齐）
```

- `γ`：控制潜在对齐项权重；`K`：latent token 数量
- `ℓ`：均方误差（MSE）或余弦距离（cosine distance）
- 教师强制（teacher forcing）下 `z := z*`（喂真值 latent），否则 `z := ẑ`（喂生成 latent）

训练通常分两阶段：**阶段一**用 oracle latent（从中间图像算得的真值 latent）做对齐监督；**阶段二**去掉对齐损失、改用强化学习（RL）优化下游任务，监督只施加在文本 token 上。**本文聚焦阶段一**（因为它负责引入视觉潜在推理能力）。

### 3.1 四个模型的核心差异（全文最重要的对照）

这四个模型虽然都叫"潜在视觉推理"，但在 **oracle latent 怎么算、训练时喂不喂真值、用什么数据**三方面差别很大。看懂这张表，后面的实验才看得明白。

| 模型（规模） | oracle latent 来源 | 训练时是否喂 oracle（teacher forcing） | 训练数据 | 关键特征 |
|------------|-------------------|------------------------------|---------|---------|
| **LVR**（7B） | 从**全图**过冻结视觉编码器，再**选取目标子区域**对应的 embedding（保留全局上下文），平均池化为 K 个 latent | 是（两阶段：SFT 对齐 → RL） | VisCoT | 保留全局上下文 |
| **LanteRn**（3B） | 把每个中间图像**独立**过冻结视觉编码器 + 平均池化（不依赖原图） | 是（两阶段：SFT → RL） | VisCoT | 可灵活处理多样中间输入；实现清晰 → **被选作诊断主体** |
| **ILVR**（7B） | 生成**多块** K 个 latent block（而非单块），对每块施加对齐损失 | 是，用**动量教师**（momentum teacher，在线参数的指数移动平均 EMA）提供稳定目标 | COMT、VSP | 多块 + 动量教师 |
| **Monet**（7B） | 中间图像为裁剪子区域；先微调成"交错图文输入"，再用该模型作**教师**蒸馏 latent 监督 | **否**——不喂 oracle，直接把生成的 ẑ 作为下一步输入（**free-running**，自回归式） | VisCoT | 唯一不依赖 oracle、唯一用教师蒸馏的方法 |

> **这张表要记住两个"唯一"**：
> - **Monet 是唯一不喂 oracle 的方法**（free-running），所以它 oracle 与生成 latent 的行为都"自成一派"——后面坍塌分析里它会成为例外。
> - **ILVR 是唯一不用 VisCoT 的方法**（用 COMT/VSP），数据形态也不同（视觉理据 visual rationale，而非边界框子区域）。

**被评估的 checkpoint（Table 6）**：

| Checkpoint | 规模 | 训练阶段/变体 |
|-----------|-----|-------------|
| LVR-7B | 7B | Base |
| ILVR | 7B | SFT-Stage2 |
| LanteRn-3B-SFT | 3B | SFT |
| LanteRn-3B-RL | 3B | RL |
| Monet-SFT-7B | 7B | SFT（Stage2 / Stage3 两个子阶段） |
| Monet-RL-7B | 7B | RL |

### 3.2 数据来源差异（同样关键）

| 数据集 | 用作 | 形态 | 用于哪个模型 |
|-------|-----|------|------------|
| **VisCoT** [13] | **训练数据** | 带"关键子区域边界框（bounding box）"标注的中间图像 | LVR、LanteRn、Monet 的主数据源 |
| **COMT** [3] | **训练数据** | 视觉理据（visual rationale）：保留原图内容、做最小修改（如遮挡某物体但保留场景） | ILVR 主数据源 |
| **VSP** [22] | **训练数据** | 空间规划任务，视觉理据 | ILVR 主数据源 |
| **BLINK** [6] | **评测基准** | 感知密集，专注目标定位（object localization）与空间推理 | 全部四模型（干预实验） |
| **V\* Bench** [21] | **评测基准** | 细粒度视觉细节搜索 + 相对空间推理 | 全部四模型（干预实验） |
| **VisCoT（留出集）** | **评测** | 带 ground-truth 中间图像，可算 oracle | 干预 + 坍塌分析（300 样本） |
| **Tetris-like**（本文合成） | 训练 + 评测 | 几何旋转类比题（非平凡变换） | 仅 LanteRn 重训 |

> **作者对数据的判断**：VisCoT/COMT/VSP 的中间图像都是"**原图内容的子集或轻微修改**"，信息可从原图直接恢复——这正是 latent 变"多余"的根源。选 BLINK 与 V\* 作评测，是因为它们**与训练数据对齐**，避免"本来就没监督"的场景干扰判断。

### 3.3 因果干预实验设计（核心诊断手段）

标准推理解码 `P_θ(y | z = ẑ, x)`。为检验 latent 的因果作用，作者用**无信息 token z′** 替换 ẑ，从 `P_θ(y | do(z = z′), x)` 解码。若某种 z′ 完全不含正确答案信息而模型仍答对，说明它**不依赖** latent。

```
┌──────────────────────────────────────────────────────────────┐
│  标准序列:  [图像, 问题] → Lₛ → [ẑ₁...ẑ_K] → Lₑ → 答案        │
└──────────────────────────────────────────────────────────────┘
                              ↓ 干预：把 ẑ 换成 z′

  1. Random Subregion（随机子区域）: 取无关图像子区域,按训练流程构造 oracle latent
     → 分布内但任务无关（最"温和"的干预）
  2. Zeros（零向量）: z′ = [Lₛ, 0_{1:K}, Lₑ]  → 常数零,分布外
  3. Noise（噪声）: z′ = [Lₛ, ε_{1:K}, Lₑ], ε_k ~ N(0,1)  → 高斯噪声,分布外
  4. Skip Latents（跳过潜在段）: z′ = [Lₛ, Lₑ]  → 直接关掉 latent 通道,回到纯文本生成（最强干预）
```

补充：还测了 **Oracle Latents（真值 latent）** 注入，看"喂最好的 latent"能否提升精度。

### 3.4 诊断数据集设计（证明"数据是根因"）

用 LanteRn 作诊断主体，设计三个对照：

**(a) Pause Tokens（停顿 token 基线）**：把 oracle latent 换成占位 token（placeholder）训练，保持同样步数与算力，但**无法**看到中间图像信息。若喂真值 latent 的 LanteRn 与该基线精度相同，说明 latent 没带来增量。

**(b) Masked Training（遮挡训练）**：
```
原始: [完整原图] + [子区域中间图像]  → 中间图像信息可从原图恢复 → latent 多余
遮挡: [把相关区域涂黑的原图] + [保留原中间图像] → 解题信息只能从 oracle latent 获得 → 强制依赖
```
这是理想化设定（原图本身不足以解题），用来**解耦**"是建模方法不行"还是"模型其实能用 latent"。

**(c) Tetris-like Rotations（俄罗斯方块类旋转）**：中间图像不是裁剪，而是**无法从原图恢复的非平凡变换（旋转）**。
```
已知 A → B 是某旋转（如顺时针 90°），问 C 应用同样旋转后是哪个选项?
   ┌──┐        ┌────┐        ┌──┐
   │A │   →    │ B  │        │C │   →  ? (四选一,含多个似是而非的旋转)
   └──┘        └────┘        └──┘
中间图像 = C 旋转后的正确结果(去色,模拟人脑"想象")
```

### 3.5 潜在表示几何分析（诊断坍塌）

在留出样本上，对每个模型算 oracle latent `z*(i)` 与生成 latent `ẑ(i)`，用四个指标刻画：

```
指标 1: Retrieval @1/@5/@10（检索精度）
   ẑ(i) 与所有 oracle 按余弦相似度排序,看匹配真值 z*(i) 是否进 top-1/5/10
指标 2: USP（Unrelated Self-generated Preference,无关自偏好,%）
   ẑ(i) 离"另一个样本的生成 latent ẑ(j)"比离"自己的真值 z*(i)"更近的频率
指标 3/4: Sim Within Pred / Oracle（生成/真值集合内平均两两相似度）
   对比两者分布的"多样性"
```

---

## 4. 实验

> 本节按"**实验目的 → 用什么数据集/模型 → 关键结果 → 说明什么**"逐块拆解。建议对照 §3.1 模型表与 §3.2 数据集表阅读。

### 4.0 实验全景：谁在哪套数据上做了什么

| 实验 | 回答的问题 | 评测数据 | 评测模型 |
|-----|---------|---------|---------|
| 4.1 干预实验（Table 1） | latent 有没有因果作用（下限） | **VisCoT** 留出集 | ILVR、LVR、LanteRn、Monet（多阶段） |
| 4.2 干预实验（Table 5/Fig 3） | 同上，更广基准 | **BLINK + V\* Bench** | 同上（6 个模型×阶段） |
| 4.3 Oracle 上限（Table 1） | 喂真值 latent 会不会涨 | **VisCoT** | 同 4.1 |
| 4.4 Pause Tokens（Table 2） | 看 latent 有没有增量信息 | **VisCoT**（过滤版） | **仅 LanteRn** |
| 4.5 Masked Training（Table 2） | 强制依赖后模型能不能用 latent | **VisCoT**（涂黑版） | **仅 LanteRn** |
| 4.6 Tetris（Table 3） | 非平凡中间信息下表现 | **Tetris-like**（合成） | **仅 LanteRn 重训** |
| 4.7 坍塌分析（Table 4/Fig 6） | 生成的 latent 差在哪 | **VisCoT**（300 样本） | ILVR、LVR、LanteRn、Monet |

> **数据集规模速查**：VisCoT 过滤版原始 143,024 样本，用 Qwen3-VL-235B 过滤掉"光看问题就能答"的样本后**减少约 30%**，留出 **5k** 作评测；坍塌分析用 **300** 样本；Tetris 共 **8K+** 组合，**4000 训练 / 400 评测**。

### 4.1 干预实验（Table 1，VisCoT）：latent 几乎没有因果作用

**数据集**：VisCoT 留出集（带 ground-truth 中间图像，可算 oracle）。
**模型**：ILVR（RL/SFT）、LVR（RL/SFT）、LanteRn、Monet，共 6 个 checkpoint×阶段组合。

| 干预方式 | ILVR-RL | ILVR-SFT | LVR-RL | LVR-SFT | LanteRn | Monet |
|---------|:---:|:---:|:---:|:---:|:---:|:---:|
| Random Subregion | 64 | 73 | 82 | 78 | 81 | 75 |
| Noise | 61 | 74 | 82 | 80 | 82 | 71 |
| Zeros | 59 | 76 | 82 | 79 | 85 | 41 |
| Skip Latents | 60 | 78 | 82 | 79 | 83 | 78 |
| **Standard Inference（标准推理）** | 62 | 73 | 83 | 78 | 83 | 76 |
| **Oracle Latents（喂真值）** | 63 | 77 | 83 | 79 | 86 | 77 |

> **解读**：每一行（每种干预）精度都和标准推理几乎一样；即便喂**真值 oracle latent**（最后一行），相比标准推理也只**微弱提升**（LanteRn 83→86 最明显，其余几乎不动）。Monet 对 Zeros 敏感（41），但 Skip Latents（78）仍能维持——说明它对"某种无信息替换"照样扛得住。
>
> **作者的核心论点**：不需要证明"所有替换都没影响"，只要**存在一种无信息替换能维持精度**，就足以说明达到该精度**不需要 latent**。

### 4.2 干预实验（Table 5 / Figure 3，BLINK + V\*）：换基准结论不变

**数据集**：BLINK（感知密集，目标定位+空间推理）与 V\* Bench（细粒度细节搜索+相对空间推理）。
**模型**：ILVR-7B、LVR-7B、LanteRn-3B、Monet-7B，各取 SFT/RL 阶段。

**BLINK 子集（准确率）**：

| 干预 | ILVR-SFT | ILVR-RL | LVR-RL | LVR-SFT | LanteRn-RL | Monet-SFT |
|-----|:---:|:---:|:---:|:---:|:---:|:---:|
| Noise | 0.62 | 0.75 | 0.67 | 0.65 | 0.61 | 0.57 |
| Random Subregion | 0.59 | 0.70 | 0.67 | 0.65 | 0.61 | 0.59 |
| Skip Latents | 0.60 | 0.73 | 0.65 | 0.65 | 0.60 | 0.57 |
| **Standard Inference** | 0.63 | 0.68 | 0.65 | 0.65 | 0.63 | 0.60 |
| Zeros | 0.61 | 0.76 | 0.66 | 0.62 | 0.64 | 0.50 |

**V\* 子集（准确率）**：

| 干预 | ILVR-SFT | ILVR-RL | LVR-RL | LVR-SFT | LanteRn-RL | Monet-SFT |
|-----|:---:|:---:|:---:|:---:|:---:|:---:|
| Noise | 0.60 | 0.81 | 0.70 | 0.64 | 0.80 | 0.76 |
| Random Subregion | 0.61 | 0.81 | 0.71 | 0.63 | 0.79 | 0.77 |
| Skip Latents | 0.46 | 0.81 | 0.71 | 0.62 | 0.78 | 0.78 |
| **Standard Inference** | 0.63 | 0.80 | 0.72 | 0.63 | 0.82 | 0.75 |
| Zeros | 0.65 | 0.80 | 0.70 | 0.60 | 0.80 | 0.77 |

> **解读**：模式与 Table 1 完全一致。以 LVR-RL 在 V\* 为例：Noise/Random/Skip/Zeros 分别 0.70/0.71/0.71/0.70，标准推理 0.72——**纹丝不动**。唯一个别"打疼"点：ILVR 在 V\* 上 Skip Latents 掉到 0.46（因为 ILVR 依赖多块 latent，直接掐掉冲击较大），但同一模型换 Noise/Zeros 又恢复到 0.60/0.65。Figure 3 把这张表画成柱状图，结论一句话：**每个模型×数据集组合，总有一种干预把精度维持在 2 个百分点内。**

> **Latent Bypass（小结）**：现成模型绕过了 latent token，它们对最终答案几乎没有因果作用。该结论**跨四个模型、两套基准、SFT 与 RL 两阶段都成立**。

### 4.3 Pause Tokens（Table 2，Std 列）：即便喂真值，也和不看 latent 一样

**数据集**：VisCoT（过滤版，剔除"光看问题就能答"的样本，留出 5k 评测）。
**模型**：**仅 LanteRn**（因实现清晰）。

| 干预/方式 | Std（标准数据） |
|----------|:---:|
| Oracle Latents（喂真值 latent） | **79** |
| Pause Tokens（不看中间图像的基线） | **79** |

> 喂真值 latent 的 LanteRn 与"完全看不到中间图像信息"的 pause 基线，精度同为 **79%**。**说明基于子区域的中间图像对解题没有实质帮助**，印证"数据让 latent 多余"。

### 4.4 Masked Training（Table 2，Masked 列）：强制依赖后，干预才真正"打疼"模型

**数据集**：VisCoT（把原图相关区域涂黑 + 保留原中间图像）。
**模型**：**仅 LanteRn**。

| 干预方式 | Std（不遮挡） | Masked（遮挡训练） |
|---------|:---:|:---:|
| Oracle Latents | 79 | **75** |
| Random Subregion | 78 | **61** |
| Noise | 79 | **59** |
| Zeros | 80 | **59** |
| Pause Tokens | 79 | **59** |

> **解读**：Masked 设定下，喂真值 latent 能到 75%，一旦换成无信息 token，精度**暴跌到 59~61**（Pause 基线也只有 59）。**这是全文第一个 oracle 与干预明显拉开差距的设定**，证明：当中间图像提供"原图无法恢复"的增量信息时，模型**会**真正依赖 latent。问题不在"用不用得起来"，而在"以前的数据没逼它用"。（Masked 的 oracle 75% 略低于 Std 79%，是因为涂黑原图让任务整体变难。）

### 4.5 Tetris 旋转（Table 3）：能"用"latent，但"生成"不出好 latent

**数据集**：Tetris-like（本文合成）。8K+ 组合 → 4000 训练 / 400 评测；形状来自 polyomino（多联方块）三族：pentomino（五连块，41%）、hexomino（六连块，35%）、tetromino（四连块/俄罗斯方块，24%）；四选项标签均衡（a/b/c/d ≈ 25%）；变换为旋转（如顺时针 270°/90°/180°、恒等 identity）。去色以剥离无关信息，贴近人类心理旋转（mental rotation）。
**模型**：**仅 LanteRn**（基座 Qwen2.5-VL-3B 重训）。

| Latent 来源 | Acc.↑ |
|------------|:---:|
| **Oracle Latents（真值）** | **0.86** |
| Standard Inference（模型自生成） | 0.33 |
| Random Inter. Image | 0.30 |
| Noise | 0.26 |
| Zeros | 0.25 |
| Pause Tokens | 0.34 |

> **解读（承上启下的关键表）**：
> - 喂真值 latent → 0.86，模型**能**用 latent 解非平凡旋转；
> - 模型**自己生成**的 latent（标准推理）只有 0.33，跟随机猜（四选一≈0.25）、Pause 基线（0.34）**几乎一样**；
> - 即：**模型具备"用 latent"的能力，却丧失了"生成好 latent"的能力**——直接引出坍塌分析。

**复现配置（Appendix F/G，Table 7）**：

| 类别 | 参数 | 值 |
|-----|-----|----|
| 模型 | model_id | Qwen2.5-VL-3B |
| | latent_size | 8 |
| 训练 | num_train_epochs | 15 |
| | learning_rate | 1e-5 |
| | lr_scheduler / warmup | cosine / 0.05 |
| | γ（潜在对齐权重） | 0.05 |
| | latent_loss_type | mse |
| | 精度 | bf16 |
| 冻结 | vision_tower / merger | 冻结；llm 不冻结 |
| | per_device_batch / grad_accum | 6 / 8 |
| | max_train_samples | 4000 |
| 硬件 | | 4× NVIDIA GH200（98GB） |

### 4.6 Latent Representation Collapse（Table 4 + Figure 6）：生成 latent 全部"塌缩"

**数据集**：VisCoT 留出 **300 样本**。
**模型**：ILVR、LVR、LanteRn（SFT/RL）、Monet（SFT/RL）。

| 模型 | Retrieval@1 ↑ | @5 ↑ | @10 ↑ | USP% ↓ | Sim 内(生成) | Sim 内(真值) |
|------|:---:|:---:|:---:|:---:|:---:|:---:|
| ILVR | 0.3 | 3.8 | 6.9 | 99.0 | 0.82 | 0.33 |
| LVR | 3.3 | 6.3 | 10.0 | 99.6 | 0.85 | 0.22 |
| LanteRn-SFT | 0.3 | 4.3 | 6.3 | 100.0 | 0.98 | 0.60 |
| LanteRn-RL | 0.3 | 3.0 | 5.7 | 100.0 | 0.97 | 0.60 |
| Monet-SFT | 1.0 | 2.7 | 7.0 | 100.0 | 0.91 | 0.96 |
| Monet-RL | 2.0 | 2.7 | 7.0 | 100.0 | 0.91 | 0.96 |
| Random Baseline | 0.3 | 1.6 | 3.3 | 50.0 | – | – |

> **解读**：
> - **Retrieval 极低**：即便看 top-10，命中率也 ≤10%——生成的 latent 几乎检索不到对应真值；
> - **USP 接近 100%**：生成的 latent 几乎总是离"别的样本的生成 latent"更近，而离自己的真值更远；
> - **Sim 内(生成) 0.8~0.98**：生成的 latent **彼此高度相似**；真值 latent 更分散（更多样）；
> - **Figure 6**：沿 latent 步骤看相邻步相似度，生成的 latent **随时间越来越像**（坍塌加深），真值 latent 保持低且稳定。
> - **Monet 是例外**：其真值 latent 自己也会随时间变相似（Sim 内真值高达 0.96），因为 Monet 是唯一用教师模型**自回归**生成 oracle 的方法。

> **Latent Representation Collapse（小结）**：生成的 latent 坍塌成高度相似、却远离真值的窄区域。该结论**跨四个模型、SFT 与 RL 阶段都成立**。

### 4.7 关键图表解读（Figure 1 与 Figure 3）

**Figure 1（最重要）**：latent 有没有用取决于其**内容**。
- (a) 当 latent 只是编码原图的一个**子区域**（如"小狗在干什么"），几乎不提供额外信号 → 模型忽略 latent；
- (b) 当 latent 捕获**任务相关的非平凡处理**（如空间旋转关系，"答案是 C"），才给模型真正的整合动力。
→ 立论：**latent 的价值取决于它是否携带"原图无法直接得到"的增量信息。**

**Figure 3**：标准推理 vs 四种干预的精度柱状图。直观传达"无论怎么换掉 latent，精度红线（标准推理）都几乎不动"，部分情况干预甚至**略高于**标准推理。

---

## 5. 局限性与未来方向

### 5.1 作者自己承认的不足

> **范围有限**：虽在两个模型规模（3B / 7B）与两个训练阶段（SFT / RL）上结果一致，但**监督信号或基座模型的根本性不同设计**会在多大程度上改变"何时绕过 latent"，仍是开放问题；领域发展太快，全面分析所有模型不现实。
> **诊断数据集的现实性**：Tetris 类几何变换只是"一个合理的领域"；**什么样的综合真实世界数据集能真正 kickstart（启动）潜在视觉推理，仍是未解难题**。作者呼吁未来工作把"是否绕过 latent"纳入评测常规项。

### 5.2 作者给出的未来方向（两大支柱）

1. **让 oracle latent 更有用**（解决 Latent Bypass）：设计训练数据时，中间步骤要提供"有益的脚手架（scaffolding）"，可用 pause token 基线在数据构建阶段就做检测——若 pause 基线已经能解，说明 latent 多余。
2. **提升 latent token 预测精度**（解决 Collapse）：监测"生成 latent 内部相似度"与"生成 vs 真值相似度"作为坍塌预警。

### 5.3 作为专家，我看到的潜在盲点

- **干预设计偏"替换"而非"扰动"**：四种干预都是**整体替换** latent。更细粒度的因果探针（如方向性/分量级干预、激活修补 activation patching）能更精确刻画 latent 到底编码了哪些维度——目前只能得出"整体没用"，定位颗粒度较粗。
- **诊断主体高度集中于 LanteRn**：Masked / Tetris / Pause 三个对照**都用 LanteRn**。但 LanteRn 独立编码中间图像、不保留全局上下文，其依赖模式能否外推到 LVR/Monet/ILVR 仍待验证；Tetris 结论仅声称"generalizes beyond subregion regimes"，未在其余三者上重训对照。
- **坍塌的因果方向未厘清**：是"对齐监督本身导致坍塌"，还是"两阶段切换、RL 阶段监督只压在文本 token"所致？作者未做"阶段对照"（如固定架构、单独消融对齐损失 γ 与 RL）来分离责任，而 CoLVR 等同期工作已把矛头指向"硬对齐（hard alignment）"，本文对此着墨不足。
- **Masked 设定的生态效度（ecological validity）**：涂黑原图使"原图不足以解题"，偏离真实分布。它证明"模型能依赖 latent"，却没回答"在真实分布下如何构造自然的、不可恢复的中间信息"——这恰是作者自承的开放难题，结论与证据间存在缺口。
- **评估基准可能与训练目标错配**：BLINK / V\* 与 VisCoT 训练数据对齐，便于检验"训练好的能力有没有用上"；但 latent 推理的核心卖点是"复杂空间/组合推理"，仅用感知密集基准可能**低估**了 latent 在长程推理中的潜在价值。
- **未对比"文本 CoT"基线**：缺少"等算力的文本思维链"对照，难判断问题出在"潜在空间本身"还是"当前训练范式"。Zhang et al.（文本 latent 的 Coconut 分析）与 Dilgren & Wiegreffe 的发现暗示 latent 在数学推理中作用更大——本文未在数学/多步推理上补充对照。

> **对我的启发**：
> - 本文把"瓶颈"拆成**数据侧（旁路）+ 生成侧（坍塌）**两条线，与 LVR、CoLVR 的诊断形成互补——LVR/CoLVR 关心"怎么训得更好"，本文关心"现在到底有没有在工作"。后续做 latent 推理，应**先把 pause-token 诊断和相似度几何监测纳入常规**，再谈改进。
> - Tetris 实验给出可复现的"最小可用诊断数据集"思路：**用几何变换（旋转/反射）这类"原图无法恢复的非平凡变换"作中间监督**，比子区域更能逼出 latent 的因果作用。
> - 坍塌分析与 CoLVR 的"角度扰动 + 对比学习"方向一致：若生成 latent 坍塌，可借鉴 CoLVR 的对比目标，在**不强制硬对齐**的前提下扩展潜在空间多样性；但本文 Tetris 显示"标准推理仅 0.33"，提示**生成质量本身**才是更硬的瓶颈。
> - 开放点：能否把本文"两支柱"统一成**端到端目标**——数据构建时自动剔除 pause-token 可解的样本（保证增量信息），训练时同时约束"生成 latent 的多样性 + 与真值的对齐"？这接近 LVR 笔记中"SFT/RL 合并"的设想，而本文的几何分析为"多样性约束"提供了更具体的监测指标。

> **⚠️ 数据可信度提示**：Table 1 与 Table 5 的列头（模型×训练阶段）在 PDF 文本提取中略有歧义，上表按最合理的 ILVR(RL/SFT)、LVR(RL/SFT)、LanteRn、Monet 顺序排列；若你对照原表 PDF 发现某列对不上，以原文图表为准。
