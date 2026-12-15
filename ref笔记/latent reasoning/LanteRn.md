# LanteRn: Latent Visual Structured Reasoning

 > **论文信息**
 > - **标题**: LanteRn: Latent Visual Structured Reasoning
 > - **作者**: André G. Viveiros, Nuno Gonçalves, Matthias Lindemann, André F. T. Martins（Instituto de Telecomunicações / Instituto Superior Técnico, Lisboa / Carnegie Mellon University）
 > - **发表**: ICLR 2026 Workshop on Multimodal Intelligence
 > - **arXiv**: 2603.25629（2026 年 3 月）

---

##  1. 问题与背景

 ### 痛点：现有解决方案的缺陷

 当前 LMMs（Large Multimodal Models，大型多模态模型）的推理过程"几乎是纯语言的"（predominantly linguistic）。作者把现有范式分成几类，逐一指出缺陷：

 **(1) "Thinking about images"（关于图像的思考）——用文本承载一切**
 - 视觉输入只在开头编码一次，之后所有推理都在文本空间进行。
 - 把高维感知信息硬塞进**低带宽（low-bandwidth）**的符号媒介（文本）里，在需要细粒度空间/视觉理解的任务上必然失真（perception-heavy benchmarks 上纯文本 CoT 抓不住细节）。

 **(2) "Thinking with images"（借助图像思考）的两条支线**
 - **工具型（tool-based）**：推理时调用外部视觉模块（裁剪 cropping、检测 detection、图像生成 image generation）。缺陷：只能用**预定义工具（predefined tools）**，且有显著计算开销。
 - **显式生成图像（explicit image generation）**：在推理链中真的去生成中间图像。缺陷：把中间"视觉思想"强制表达成像素，大量算力浪费在与任务无关的**逼真细节（photorealistic details）**上。

 **(3) 已有的 Latent visual reasoning（潜在视觉推理）**
 - 代表工作：**LVR**（Li et al., 2025）、**Machine Mental Imagery / Mirage**（Yang et al., 2025b）。它们在潜在空间维护并操纵连续视觉表示，避免显式生图。
 - **但作者认为其核心不足是：主要是"附加（append）"潜在视觉表示来辅助下游解码**，而没有把潜在推理组织成一个**可迭代精炼的交错（interleaved）过程**——潜在表示"用一次"就结束，没有和文本反复交替、逐轮打磨。

 ### 核心假设

 > **假设**：如果让模型在推理过程中**自己生成、并自注意力（attend to）连续的"视觉思想"向量（visual thought embeddings）**，==把它们与文本交错排列==，那么推理就能直接发生在模型的视觉特征空间里——既不依赖外部工具，也不必把中间思想降维成像素或文字。进一步假设：SFT 阶段可用模型**自己的视觉编码器（vision encoder）当 teacher** 为潜在状态提供监督；RL 阶段则能把潜在表示从"忠实复现视觉"推向"对任务有用"。

 ---

## 2. 概览和贡献

 ### 一句话定位

 **LanteRn 是一个让 LMM 把"语言"与"紧凑的潜在视觉表示"交错交织、从而让视觉推理直接发生在潜在空间（latent space）的训练框架**，通过"SFT 把潜在状态锚定到视觉特征 + RL 把潜在推理对齐到任务效用"两阶段训练。

 ### 核心贡献（Key Contributions）

1、==**交错式（interleaved）==潜在结构化推理范式**：区别于此前"附加型"的潜在方法，LanteRn 把推理建模为一条**文本 token 与潜在视觉块交替出现**的混合轨迹（hybrid trajectory），允许对内部视觉表示做迭代精炼，实现感知与语言的更紧耦合。
2、**以视觉编码器为 teacher 的 SFT 监督策略**：用模型自身冻结的视觉编码器提取 ROI 特征、平均池化得到 K 个目标向量，作为潜在块的 MSE 回归目标——解决了"无法人工标注高维向量"的难题。
3、 ==**Latent-aware GRPO + Latent state replay（潜在状态重放）**==：把潜在推理建模成带**混合动作空间（hybrid action space：离散文本 + 连续潜在向量）**的序贯决策问题；并提出 latent state replay 来稳定**重要性采样比（importance sampling ratio）**。
4、 **3B 模型达到 7B 量级的感知性能**：在 VisCoT / V\* / Blink 三个感知密集型基准上，RL 后的 LantErn-RL-8 在多个子任务上与 7B 模型持平（parity），说明潜在视觉推理可能是比单纯堆参数更高效的路径。

 ---

## 3. 模型方法

### 3.1 建模：混合推理轨迹（Hybrid Trajectory）

 推理被建模为一条混合轨迹 τ = [s₁, s₂, ..., s_T]，每个状态 s_t 要么在**离散词表 V**（文本模式），要么在**连续潜在空间 R^d**（视觉潜在模式，d 为隐藏维度）。

 基于 **Qwen2.5-VL** 架构，扩展词表加入三个控制 token：`<|lvr_start|>`、==`<|lvr_sep|>`==（没解释干嘛的，sep通常可能意思就是分隔符吧）、`<|lvr_end|>`，作为模式切换的门控信号：

 - **文本模式（Text Mode）**：正常自回归，隐藏状态 h_t 经 LM head 预测词表分布。
 - **视觉潜在模式（Visual Latent Mode）**：一旦生成 `<|lvr_start|>`，接下来的 **K 步**（K 为固定超参）模型**绕过 LM head，直接输出最后一层 transformer 的未投影隐藏状态（unprojected hidden states）**，得到 z₁..z_K 这一块"思想"嵌入；K 步后用 `<|lvr_end|>` 结束，回到文本模式。

 > 关键设计：潜在向量作为"内部推理上下文"，模型可自注意力到自己的高维视觉思想，而不必把它 verbalize（言说）成文字。（注：这里用"未投影"的隐藏态，与 LVR 论文"LLM 原生潜空间已足够、无需额外投影头"的结论一致。）

 整体流程（以 Figure 1 为例，"自行车前面是什么?"）：

 ```
 图像 + 问题
    ↓ Vision Encoder → 图像嵌入；Text Embedding → 文本嵌入
    ↓ 拼接送入 LLM
 "首先，我需要定位自行车的位置"      (Pre-visual thought · 文本模式)
    ↓ 生成 <|lvr_start|>            (模型自动决定何时进入潜在推理)
    ↓ 输出 K 个潜在向量 [z1..zK]     (Visual Latent Mode)
    ↓ <|lvr_end|>
 "自行车前面的是一个停车计时器"      (Post-visual thought · 文本模式)
 ```

### 3.2 SFT：把潜在状态锚定到视觉（以视觉编码器为 teacher）

 **核心难点**：==无法获得"潜在思想"的人工标注（高维向量）。解决思路——用模型自己的预训练视觉编码器当 teacher。==

 **目标构造**（训练样本 (I, Q, A, T)，T 为引用了某些视觉区域的推理轨迹，B 为 T 中相关区域的边界框集合）：
 1. 对每个区域 b ∈ B，用视觉编码器提取特征图：`F_b = VisionEncoder(I, b)` （式 1）
 2. ==做**平均池化（average pooling）**，得到固定长度序列：`Z_target = Pool(F_b) ∈ R^(K×d)` （式 2）==
 
    - ==使用Yang et al. 2025b 的池化方法。对 ROI进行视觉编码后得到  patch 特征，聚合成 K 个目标向量 [z_target^(1), ..., z_target^(K)]。（文中是8个）==
    - 
    - ==关于这个池化方法如下所示==
    - 第一步将图像放进VLM得到patch级的特征，
    - 第二步把N个patch压缩成K个向量。**对原始 patch 特征做平均池化**。
    - 视觉编码器输出的 patch 通常是**二维网格**排列的(比如一张图被切成 H×W 个 patch。 自适应平均池化把这个 H×W 网格,重新划分网格(比如要 K 个输出,就划分成a\*b=K个),每个网格里的 patch **取平均**,得到一个向量。

 **混合目标函数（Hybrid Objective）**：
 - ==`L_LanteRn = L_text + γ · L_latent` （式 3），γ 为权重（实验取 0.1）。==
 - **L_text**：非潜在 token 的下一 token 交叉熵（CE），保住语言流畅度。==(其中包括答案，235B模型生成的pre-visual thought，post-visual thought。)==
 - **L_latent**：让模型在潜在模式生成的 K 个隐藏态 H_gen = [h_gen^(1)..h_gen^(K)] 回归目标 Z_target，用 MSE：

   `L_latent = (1/K) · Σ_i ‖h_gen^(i) − z_target^(i)‖₂²` （式 4）

 > 直觉：最小化 ‖h_gen − z_target‖²，等价于让 LLM 学会"在潜在空间里**想象（imagine）**出回答问题所需的视觉内容"，即把视觉编码器对 ROI 的感知蒸馏进 LLM。

 **数据构造（关键细节）**：
 - 基于 **Visual-CoT** 数据集构造。
 - 用大模型 ==**Qwen3-VL-235B-Thinking**== 作参考模型，为每个"图像-问题"对生成结构化推理轨迹，含三段：==① pre-visual thought（需要看什么的文本计划）；② visual grounding（与 ground-truth 对齐的 ROI 边界框）；③ post-visual thought（基于 ROI 内容的文本推断）==。
 - **边界框只用于从冻结的视觉编码器提取回归目标，训练时绝不把边界框本身暴露给模型。**


### 3.3 RL（和LVR的一模一样）

 **Policy Optimization with Hybrid Action Spaces（混合动作空间）**：
 - 采用 **GRPO**（Group Relative Policy Optimization）。GRPO 是 PPO 风格、靠组内归一化奖励来稳定训练的方法
 - 与标准 LLM-RL 不同，这里动作空间是**混合**的：既可能是离散文本 token，也可能是连续潜在向量 z ∈ R^d。
 - **概念挑战**：==策略梯度传统定义在类别分布（离散）上。作者**不显式定义潜在向量上的概率密度**，而是把潜在生成当作"调节后续文本生成的中间计算"，==优化只作用于离散文本 token 的似然，梯度经标准反向传播穿过潜在状态传回去（沿用 Li et al. 2025、Yang et al. 2025b 的可微潜在推理思路）。

 **Latent-aware GRPO 目标**（式 5，对离散文本 token 求 GRPO，潜在状态作上下文条件变量）：

 ```
 J(θ) = E_{o_i ~ π_θold} [ (1/G) Σ_i (1/|o_i|) Σ_t
          ( min( r_{i,t}(θ)·Â_i , clip(r_{i,t}(θ),1−ε,1+ε)·Â_i ) − β·D_KL(π_θ ‖ π_ref) ) ]
 ```
 - `π_θ(y_{i,t}) ≡ π_θ(y_{i,t} | q, I, h̃_latent, y_{i,<t})`
 - `r_{i,t}(θ) = π_θ(y_{i,t}) / π_θold(y_{i,t})` 为重要性比，`Â_i` 为组内归一化优势。

 **Latent State Replay（潜在状态重放，关键工程创新）**：
 - **问题**：潜在向量由策略动态生成，参数微小更新就会导致潜在轨迹显著**漂移（drift）**，从而破坏重要性采样比的稳定性。
 - **做法**：策略更新时，强制模型**条件化在采样阶段记录的精确潜在向量 H_rollout** 上。这样概率比反映的是"固定内部推理轨迹下文本策略的变化"，同时梯度仍能回传到负责生成潜在状态的参数。
 - **实现**：扩展 TRL 的 `GRPOTrainer` 以支持 latent replay（rollout 阶段记录连续隐藏态，更新阶段重新注入）。

 **奖励设计（稀疏结果导向）**：
 - **Accuracy Reward R_acc**：最终文本答案是否匹配 ground truth（二元），主驱动信号。
 - **Format Reward R_fmt**：结构奖励，鼓励显式使用 `<think></think>`、潜在定界符 `<|lvr_start|>/<|lvr_end|>`、`<answer></answer>` 等标签。作用是防止模型退化成纯文本推理、强制保留潜在块。
 - 总奖励为两者加权和。

 **超参（SFT / RL）**：
 - **SFT**：AdamW，lr=1e-5，余弦调度，warmup ratio 0.05，γ=0.1，视觉编码器冻结；变体 K∈{4,8,16,32}。
 - **RL**：lr=5e-6，warmup 0.03，K=8，KL 系数 β=0.1，G=4 rollouts，温度 T=0.6，top-p=0.85，accuracy / format 奖励权重各 1.0。

 ---

## 4. 实验

### 4.1 基准与设置

 - **VisCoT**（子集）：带详细推理轨迹 + 关注区域边界框的多模态 CoT。
 - **V\***（Wu & Xie, 2023）：真实场景下的视觉搜索（visual search）能力。报告 V\*（总）、V\*_DA（Direct Attribution，直接归因）、V\*_RP（Relative Position，相对位置）。
 - **Blink**（子集，Fu et al., 2024）：核心视觉感知技能，文本先验极难解决。报告 Blink（总）、Blink_OL（Object Localization，目标定位）、Blink_RP（相对位置）。
 - 两阶段：SFT 初始化 → RL（在 LantErn-SFT-8 上）精炼。
 - 基线：Qwen2.5-VL-3B（裸模型）、**LantErn-NTP**（同架构、同数据，但把中间推理当普通离散文本 token、不绕过 LM head、无潜在回归损失——用于隔离"连续潜在表示"的贡献）。
 - **不与 LVR/Mirage 直接对比**：作者解释它们用 ~7B 骨干，而本文用 3B，规模差异太大，不构成受控比较。

### 4.2 SFT 结果（Table 1）

 （数值均为准确率 accuracy）

 | Model | VisCoT | V\* | V\*_DA | V\*_RP | Blink | Blink_OL | Blink_RP |
 |---|---|---|---|---|---|---|---|
 | Qwen2.5-VL-3B | 0.66 | 0.70 | 0.75 | 0.63 | 0.65 | 0.48 | 0.81 |
 | LantErn-NTP-4 | 0.80 | 0.72 | 0.71 | 0.72 | 0.60 | 0.45 | 0.72 |
 | LantErn-SFT-4 | 0.80 | 0.62 | 0.68 | 0.57 | 0.61 | 0.51 | 0.72 |
 | LantErn-SFT-8 | 0.81 | 0.65 | 0.71 | 0.60 | 0.60 | 0.52 | 0.68 |
 | LantErn-SFT-16 | 0.80 | 0.60 | 0.65 | 0.55 | 0.54 | 0.53 | 0.55 |
 | LantErn-SFT-32 | 0.79 | 0.72 | 0.72 | 0.71 | 0.58 | 0.49 | 0.66 |

 **关键观察**：
 1. **VisCoT 上所有 LanteRn 变体都超过 3B 基线**（0.79~0.81 vs 0.66），有超越监督数据的泛化；但和纯文本的 NTP 基线（0.80）相当——说明**单靠 SFT 的潜在锚定，任务级收益主要来自数据/结构，而非潜在表示本身**。
 2. **SFT 主要改善感知型技能**：如 LantErn-SFT-8 把 Blink_OL 从 0.45（NTP）提到 0.52，目标定位更强。
 3. **关系型子集（V\*_RP、Blink_RP）持平甚至变差**：说明 SFT 后的潜在表示还没被可靠用于复杂推理。
 4. **性能不随 K 单调上升**：Blink_RP 从 K=4 的 0.72 掉到 K=32 的 0.66，存在"潜在容量 vs 有效推理"的权衡，提示固定 K 是个局限。

 > **结论**：SFT 提供了感知结构，但不足以产生稳定的任务级提升 → 引出 RL 阶段。

### 4.3 RL 结果（Table 2）

 | Model | VisCoT | V\* | V\*_DA | V\*_RP | Blink | Blink_OL | Blink_RP |
 |---|---|---|---|---|---|---|---|
 | Qwen2.5-VL-3B | 0.66 | 0.70 | 0.75 | 0.63 | 0.65 | 0.48 | 0.81 |
 | NTP-RL | 0.82 | 0.66 | 0.75 | 0.57 | 0.64 | 0.47 | 0.80 |
 | **LantErn-RL-8** | **0.83** | **0.71** | **0.76** | **0.67** | **0.68** | **0.54** | **0.81** |

 **关键数据**（相对 NTP-RL）：
 - **Blink_RP：0.68（SFT）→ 0.81（RL）**，最大涨幅，出现在 OOD、感知密集型基准上。
 - **V\*_RP：0.57 → 0.67**；**Blink_OL：0.47 → 0.54**。
 - LantErn-RL-8 在所有基准上一致超过 base 和 NTP-RL。

 > **作者的核心论断**：RL 是潜在状态**从"感知忠实复现"转向"任务驱动内部视觉表示"**的阶段——即 RL 让潜在表示不再只是"像视觉"，而是"对解题有用"。并强调在多个基准上 3B 模型与 7B 模型持平，说明潜在视觉推理是比堆参数更省算力的替代方案。

### 4.4 图表解读

 **Figure 1（框架图）**：展示 LanteRn 的交错推理——文本嵌入（Text Embeddings）与潜在嵌入（Latent Embeddings）在序列中交替，中间用 Latent Start/End 嵌入做定界；图像嵌入（Image Embeddings）在底部贯穿。例子"自行车前面是什么?"先文本推理（"先定位自行车"）→ 模型自动输出特殊 token 进入潜在推理 → 再回到文本给出"停车计时器（parking meter）"。**核心传达的信息是：模型自己决定何时进入潜在推理，潜在块作为"视觉思想"穿插在语言之中。**

 ---

## 5. 局限性与未来方向

 ### 作者自承的不足

 1. **依赖轨迹质量/多样性**：交错潜在推理高度依赖多模态轨迹的质量与多样性，而当前数据集中在**狭窄的视觉域（narrow visual domain）**。
 2. **固定 latent token 数**：用固定 K 个潜在 token；未来应支持**动态尺寸的潜在块（dynamically sized latent blocks）**，按任务复杂度自适应。
 3. **缺乏对潜在依赖的深入分析**：需要可视化（visualize）潜在表示、理解其效用与和生成文本对齐情况的方法（目前只是黑箱）。

 ### 作为专家，我认为还有这些盲点

 - **没和 LVR/Mirage 直接比**：虽以"规模不同"为由回避，但导致 LanteRn 相对前人的真实增量难以量化；"3B 持平 7B"也**未指明是哪个 7B 模型、附上具体数字**，论断偏弱。
 - **增益的统计可信度存疑**：所有结果看起来是单次运行，无方差/误差棒，部分子任务绝对提升很小（如 Blink_OL 仅 +0.07），是否显著未知。
 - **Latent state replay 是双刃剑**：它通过"固定潜在轨迹"来稳定重要性比，但代价是**这次更新里潜在生成策略几乎不被直接优化**（只靠梯度回传）。这可能正是 RL 增益偏温和的根源，作者未充分讨论。
 - **SFT 阶段潜在块"有没有用"存疑**：VisCoT 上 SFT 与 NTP 持平（都 0.80），关系型子集甚至更差，让人怀疑 SFT 的潜在块是在做事还是徒增容量；好处几乎要等到 RL 才显现。
 - **K=8 是事后选的**：性能对 K 非单调，选 8 偏经验性，更像过拟合/不稳定而非有原则的容量选择。
 - **奖励纯结果导向**：只有 accuracy + format，无过程监督（process supervision）；很难把提升归因于"更好的视觉推理"而非"更好地利用文本捷径"。
 - **评测偏感知密集型**：没在纯文本推理占优的通用 VQA 上测，潜在推理的泛化性与必要性仍待验证。
 - **V\* 引用前后不一致**：正文引 Cheng et al. 2025（video 版），4.2 又引 Wu & Xie 2023（guided visual search 版），基准可能存在混淆——小问题，但影响可复现性。

 ### 对它的启发（可延伸的实验思路）

 - 把 latent state replay 换成**对潜在生成策略的显式策略梯度**（如在潜在向量上定义高斯策略并估计其 log-prob），让潜在策略也直接进入重要性比，看增益是否更稳。
 - 给 SFT 的潜在块加一个**轻量 probing head**，把潜在状态投影到可解释概念空间，验证它到底编码了什么（回应作者"黑箱"的痛点）。
 - 用**动态终止/可变 K**（类似 LVR 探索的 Fixed-Token vs Latent-End 策略）替代固定 K，按任务难度自适应潜在容量。
 - 在 SFT 阶段对潜在状态向量加入**对比约束**（参考 CoLVR 的角度扰动负样本思路），缓解关系型子集退化。
