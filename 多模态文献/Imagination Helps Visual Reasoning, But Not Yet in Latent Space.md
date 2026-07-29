# Imagination Helps Visual Reasoning, But Not Yet in Latent Space

> **论文信息**
> - **标题**: Imagination Helps Visual Reasoning, But Not Yet in Latent Space
> - **作者**: You Li, Chi Chen, Yanghao Li, Fanhu Zeng, Kaiyu Huang, Jinan Xu, Maosong Sun（北京交通大学 + 清华大学）
> - **发表会议**: ICML 2026（PMLR 306, Seoul, South Korea）
> - **arXiv**: 2606.22766v2（2026 年 6 月）
> - **通讯作者**: Chi Chen, Yanghao Li

---

## 1. 问题与背景

### 痛点

视觉推理（Visual Reasoning）目前主要有三条技术路线，本文的"痛点"是针对其中**潜在视觉推理（Latent Visual Reasoning, LVR）这条最新路线提出根本性质疑**：

#### 1.1 工具增强推理（VR with Tools）的局限

- **工具集僵化（Rigid）**: 中间观察图像只能来自固定的工具集（zoom-in 放大、drawing 画线/框等），覆盖面窄。
- **与人类"原生想象"存在鸿沟**: 工具产出的是被严格定义的操作结果，无法像人脑那样自由地"脑补"视觉内容。

#### 1.2 潜在视觉推理（LVR）的"黑箱"问题（本文核心痛点）

为弥补上述鸿沟，LVR（以 Mirage、LVR、Monet 为代表）让模型在 **MLLM 的隐藏状态（hidden states）** 中直接进行推理，将最后一层隐状态当作 latent token 来承载视觉语义。表面上效果很好，但作者指出：

- **机制不清**: 模型到底有没有在潜在空间里做"深思熟虑的推理"？还是走了捷径（shortcut）？
- **latent token 行为存疑**: 这些 latent token 是否真的编码了有效的视觉信息、是否真的影响了最终答案？现有工作**缺乏严格的设计验证**。

> 一句话：**LVR 看起来很美，但"它到底有没有真的在想"——没人用因果方法严格查证过。**

### 核心假设

> **假设（研究框架）**: 可以用 **因果中介分析（Causal Mediation Analysis）** 把整个推理过程建模成一条因果链 **X → Z → Y**：输入 X 为 treatment（处理），latent token Z 为 mediator（中介），最终答案 Y 为 outcome（结果）。通过系统性干预 X 和 Z，就能判断 latent token 究竟在因果链中扮演什么角色。

本文要检验（并最终**证伪**）的隐含命题是：*latent token 是视觉想象的有效载体*。结论是——**"还没到那一步（Not Yet）"**。

---

## 2. 概览和贡献

### 一句话定位

本文是一篇**诊断性（diagnostic）论文**：它用因果中介分析系统性地"证伪"了当前潜在视觉推理方法的有效性——发现 latent token 既不随输入变化、也不影响输出、且语义贫乏；随后提出一个简单但更有效的**文本空间想象方法 CapImagine**，证明"想象确实有助于视觉推理，但目前还不在潜在空间里"。

### 核心贡献（Key Contributions）

> **贡献一：系统性因果诊断**
> 首次用 Causal Mediation Analysis 框架系统研究潜在视觉推理中的 latent token，通过干预（intervention）与探测（probing）揭示：**latent token 对因果推理过程的贡献几乎可以忽略**。

> **贡献二：提出文本空间想象方法 CapImagine**
> 不依赖潜在变量，而是把中间图像带来的语义变化**转写成文本描述**，让模型在文本空间里"想象"。该方法展现出比潜在空间方法**更强的因果性**。

> **贡献三：全面超越潜在空间方法**
> 在多个视觉中心基准（vision-centric benchmarks）上大幅领先潜在空间基线，证明了文本空间想象的强有效性与通用性。
> 在多个视觉中心基准（vision-centric benchmarks）上大幅领先潜在空间基线，证明了文本空间想象的强有效性与通用性。

---

## 3. 模型方法

> **本文方法分两大块**：前半（§3）是"诊断"——用因果分析拆穿 latent token 的失效；后半（§4）是"开方"——提出 CapImagine。两者共享同一套因果分析框架，形成"诊断 → 验证"的闭环。

### 3.1 问题形式化与因果建模（Formulation）

给定输入图像集合 {I_i}_{i=0}^N 和问题 q，联合输入记为 X = ({I_i}, q)。模型可在"解码正常文本"与"生成 latent token"两种模式间切换。推理形式化为：

```
h_i = M(E(x); y_{<i}),  y_0 = ∅                                    (1)
y_i = I(i ∈ L)·φ(h_i) + I(i ∉ L)·E(Decode(h_i))                    (2)
```

- L：latent token 的索引集合；φ(h_i) 是可选的投影层（projection layer）；E(·) 是嵌入过程（embedding）；指示函数 I(·) 决定当前步是否处于 latent 模式。
- 实践中 latent token 数量通常**预先固定**：模型输出 `<|latent_start|>` 后进入 latent 模式，把上一步隐状态作为下一步输入，直到该隐状态被解码为 `<|latent_end|>` 才退回正常文本生成。

作者把整体推理过程抽象为因果链：

```
X  ──→  Z  ──→  Y
(输入)  (latent token)  (答案)        (3)
```

随后通过两类干预 P(Z | do(X)) 和 P(Y | do(Z)) 来厘清 latent token 的作用。

**关键细节·被分析的三个基线模型**：为了让诊断有代表性，作者选了三类代表：
- **Monet**（基于蒸馏的通用模型，限制梯度只回传到 latent token）
- **LVR**（用图像特征作监督的通用模型）
- **Mirage**（用图像特征但面向特定任务微调，代表 task-specific 场景）

### 3.2 X → Z 因果分析：latent token 高度同质化

**目标**：在输入 X 上做实例级扰动（整体改变输入序列），看 latent token Z 怎么变，即 P(Z | do(x))。从两个角度分析：

#### 3.2.1 实例间分析（Inter-instance）

- 在固定位置采样**不同实例**的 latent token，计算余弦相似度（cosine similarity）。
- **发现**：不同实例、甚至不同任务之间，同一位置的 latent token 相似度都**持续很高**——说明它们几乎没编码来自图像或问题的信息。而且**越往后生成相似度越高**（逐步退化）。
- 对照：文本 token / 图像 token / MLLM 内部表征的跨实例相似度都很低，说明它们才是"有信息量"的。

#### 3.2.2 实例内分析（Intra-instance）

- 在单个实例内沿推理位置观察所有 latent token。
- **发现**：三种模型都出现**渐进退化（progressive degeneration）**——随着自回归步数增加，LLM backbone 对 latent state 的修改越来越小，token 收敛到高度相似的统一表征。
  - LVR 退化最快（第二步就坍塌）；
  - Monet 前几步语义较丰富，第五步后逐步失独特性；
  - Mirage 把长视觉 token 压成少数几个 latent token，全程独特性都极低；
  - 对比之下，**文本推理的隐状态相似度明显更低**，状态转移清晰。

> **结论（Finding 1）**：latent token 在不同实例/任务间高度相似，并随推理进行逐步坍塌成几乎一致的状态。**X → Z 这条链断了**。

### 3.3 Z → Y 因果分析：干预 + 探测

即便 latent token 退化，它是否还能帮模型得到答案？作者先**直接干预 Z**，再做**探测分析**。

#### 3.3.1 对 latent token 的干预（Intervention on Z）

**Monet**：把所有位置、所有实例的 latent token **强制设为同一个共享张量（shared identical tensor）**——极端强干预。
**Mirage**：除上述外，还试了更多策略：(1) 注入高斯噪声；(2) 整体替换为高斯噪声；(3) 全部置为接近 0 的小值。为避免 OOD 偏移，噪声的均值/方差被刻意匹配到原 latent token 的经验分布。

**结果**（详见 §4 的 Table 4）：
- Monet 上，V* 反而**略升 0.5%**，HR-Bench-4K 仅降 1.0%、MME-RW-Lite 仅降 0.7%——**几乎无波动**。
- Mirage 上，除了 stage-2 变体"全部置零"导致重复输出而暴跌（-41.5%）外，其余极端改动（含整体换成高斯噪声）**都只带来可忽略的变化**。

> **结论（Finding 2）**：对 latent token 做根本性改动，只引起答案的极小变化。**Z → Y 这条链也断了**。

#### 3.3.2 latent token 的探测分析（Probing on Z）

聚焦 Monet（其 latent 监督来自图像 + 文本联合优化，最有希望编码有效语义）。从 V* 采样图像-问题对，取推理时生成的 latent 嵌入 {Z_i}，针对同一图像区域构造 30 道多选 VQA 问题（同区域、不同属性）。若 latent 真的抓到了关键视觉语义，就该能解出这些衍生问题。

**结果**：
- 直接把 latent token 当**唯一输入**时，性能很弱，**甚至低于纯文本瞎猜（blind guess）基线**；
- 而一旦提供原图，Monet 和 Qwen3-VL-32B 都能达到 ~76.67% 的强表现（也侧面证明人工构造的衍生问题是高质量、一致的）。

> **结论（Finding 3）**：latent token 编码的视觉语义很有限，不足以独立支撑下游推理。

#### 3.3.3 小结（Summary）

高度同质的 latent token（Finding 1）对最终预测贡献微小；模型很可能走了**隐式捷径绕过潜在视觉推理通路**（Finding 2）；其编码的语义也很贫乏（Finding 3）。目前 latent token 的表现更像是 **soft prompt / 占位符（placeholder）**，而非视觉想象或推理的真正载体。

### 3.4 CapImagine：文本空间想象方法（开方）

既然 latent 想象失效，作者探索：**把中间图像带来的语义变化转写成文本**，让模型在文本空间完成想象。

#### 核心思想

现有 LVR 想把交错多模态（interleaved）数据里的"中间视觉思考"内化进 latent token；CapImagine 反其道而行，**把这些视觉变换显式地写成文本描述**，迫使模型基于原图去"想象"那个变换，就像中间图真的存在一样。

```
潜在空间方法：  [图像] → <|latent_start|> [latent tokens] <|latent_end|> → [答案]
CapImagine：    [图像] → <think_image> 用文字描述"放大/高亮/标注了哪里" </think_image> → [答案]
```

与以往纯文本推理不同的是，CapImagine 的描述**锚定在具体的中间视觉证据（grounded in concrete intermediate visual evidence）**，而不是凭空长链推理。

#### 数据构造流水线（基于 Monet-SFT-125K 严格对齐）

为保证与 Monet 公平对比，CapImagine 用**同一份数据源** Monet-SFT-125K 做改写，分四步：

1. **Caption Generation（描述生成）**：用 Qwen3-VL-4B 给中间图像生成简洁准确的描述。
   - 对 Visual-CoT / Zebra-CoT 的视觉搜索子集（聚焦放大关键区域）：把原图 + 高亮区域喂给模型，生成聚焦该区域的描述。
   - 对 Refocus / CogCoM 子集（直接做标注/画辅助线等图像操作）：同时给原图和处理后的图，让模型描述两者差异、点出被揭示的关键信息（如标注的数值、高亮文字实体）。
2. **Reasoning Chain Modification（推理链修改）**：直接把改写文本插回原轨迹会"生硬、不连贯"，于是再用 MLLM **全局打磨推理链**，修正不一致、提升流畅度，让新描述自然融入。
3. **Data Filtering（数据过滤）**：Monet-SFT-125K 里 94.88% 来自 Visual-CoT，质量本身偏低，存在两类问题——①最终答案与新视觉观察冲突（推理与答案对不齐）；②问题过于模糊/根本无法作答。作者用 MLLM 对每条做质量评估（推理正确性 + 问题模糊度），过滤掉明显有缺陷的实例，人工抽查确认有效。**最终保留 17K 高质量实例**。
4. **Manual Quality Check（人工质检）**。

> **关键合理性说明**：从 125K 砍到 17K 会引入"数据量差异"的混淆变量，所以作者专门设计了**数据对等消融（§5.3 Comparison under Data Parity）**——用同样这 17K 子集去训练 Monet，证明 CapImagine 的优势来自"方法/范式"而非"数据量更小"。

#### 训练设置

- 基于 **Qwen2.5-VL-7B**，用 Monet 代码库做 **CoT-SFT** 微调。
- 硬件：8 × A800-80G，batch size 1，梯度累积 16。
- 为缓解训练不稳定、激发数据潜力，选取训练中**表现最好的 checkpoint**。

---

## 4. 实验

### 4.1 评测设置

- **基准**：高分辨率感知基准 **V\***、**HR-Bench-4K / 8K**、**MME-RealWorld-Lite**（细粒度感知）；加上 **BLINK**（Jigsaw、多视角）、**Hyperphantasia**、**STARE**（抽象视觉推理/想象）、**TableVQA**（图表/表格泛化）。
- **基线四类**：
  1. 开源模型：InternVL3-8B、Qwen2.5-VL-7B（后者为所有 imagination 基线的 backbone）；
  2. 工具增强推理：DeepEyes、PixelReasoner（RL 增强 zoom-in）；
  3. 想象类方法：LVR、Monet（潜在空间）；
  4. 文本空间推理：PAPO、Vision-R1、R1-OneVision（长链纯文本）。
  另报 GPT-4o。Monet 用 LLM-as-a-judge 提取答案以与先前工作对齐。

### 4.2 主要结果（Table 1）

| 模型 | V* Overall | HR-Bench-4K | HR-Bench-8K | MME-RW-Lite Overall | BLINK-Jigsaw |
|------|------------|-------------|-------------|---------------------|--------------|
| GPT-4o | 67.5 | 59.0 | 55.5 | 52.0 | 55.3 |
| Qwen2.5-VL-7B | 76.4 | 68.0 | 63.8 | 45.8 | 62.7 |
| PixelReasoner | 80.6 | 72.9 | 66.9 | 49.7 | — |
| DeepEyes | **90.0** | 75.1 | 72.6 | 53.2 | — |
| LVR | 81.7 | 70.8 | 63.0 | 50.6 | 52.0 |
| Monet | 83.3 | 71.0 | 68.0 | 46.9 | 50.0 |
| **CapImagine** | **85.9** | **74.1** | **70.7** | **54.8** | **64.7** |

> 数值为准确率（%）；CapImagine 与 Monet 同源数据、同 backbone，对比最干净。

**关键观察**：
1. **V* 上 +2.6%**（85.9 vs 83.3），**HR-Bench 平均提升约 3.44%**；MME-RealWorld-Lite 上 CapImagine 54.8 vs Monet 46.9，显著拉开（论文称在 MME-RW-Lite 上领先约 4.9%）。
2. **抽象视觉推理提升巨大**：Jigsaw / 多视角（需重建全局结构、跨视角空间推理）上 CapImagine 比 LVR、Monet **高出 10 分以上**（Jigsaw 64.7 vs 50.0）。
3. **TableVQA（Table 2）**：CapImagine Overall 70.7 vs Monet 64.8（**+6.1%**），证明文本想象也泛化到图表/表格。
4. 对比工具方法：CapImagine 大幅领先 PixelReasoner，但**仍略逊于 DeepEyes**（V* 90.0）——说明"直接重放图像"（image replay）仍提供文本无法完全替代的互补收益。

**图表解读（Figure 2）**：这是全文最核心的图。它把诊断框架画成四块——
- **(b) X→Z**：Inter-instance（跨实例同位置 latent 相似度高）+ Intra-instance（单实例内逐步坍塌），对比文本/图像 token 的低相似度，直观显示 latent 的同质化。
- **(c) Z→Y**：Intervention（干预 Z 后答案几乎不变）+ Probing（latent-only 掉到瞎猜以下，给图才恢复到 ~76.67%）。
四块合起来就是"latent token 既不随输入变、也不影响输出、语义还贫乏"的完整证据链。

### 4.3 因果有效性：CapImagine 反过来"因果很强"

论文对 CapImagine 也做了同样的因果中介分析（§5.4 + Table 3），作为对照：

| 模型 / V* Avg | 原始 | 干预 do(Z) | Δ |
|---------------|------|-----------|-----|
| Monet | 82.7 | 83.3 | +0.5（几乎不变） |
| **CapImagine** | **85.9** | **22.5** | **-63.4（暴跌）** |

- **Inter/Intra-instance（Figure 4）**：CapImagine 的文本想象 token 跨实例相似度**很低**（强 X→Z 依赖），单实例内连续 token **多样性高**（每个想象 token 编码不同语义）。
- **干预 Z（Table 3）**：篡改想象内容后性能**暴跌到随机猜测以下**（V* 22.5，Attr 20.0，HR-Bench-4K 24.0）。

> 即：从因果中介角度看，CapImagine 的文本想象过程对最终预测有**强得多、更直接**的因果影响，是端到端推理的核心环节——与 latent token 形成鲜明反差。

### 4.4 消融实验（§5.3，严格对照）

| 变体 | 说明 | V* |
|------|------|-----|
| CapImagine（完整） | — | 85.9 |
| + w/o Rewriting | 想象描述换成单个 `<think_image>` token | 82.7（-3.13%） |
| + w/o Filtering | 直接在原 125K 上训（并消除训练-推理不一致） | 82.7 |
| Monet + w/subset | 用同样的 17K 子集训 Monet | 79.6 |

- **数据改写有效**：去掉文本想象描述（只用占位 token），V* 掉 3.13%，证明"文本驱动想象"是关键。
- **数据过滤必要**：不经质量过滤性能持续下降。值得注意的是，**消除训练-推理不一致后，直接在 Monet-SFT-125K 上 SFT 就能逼近 Monet（后者还多一个 Policy Optimization 阶段）**——这进一步质疑了 latent 在视觉想象中的角色。
- **数据对等（Data Parity）**：用同一 17K 子集训练 Monet 只得 79.6，**明显落后 CapImagine**，证明在严格数据对等条件下，显式文本空间推理仍优于当前潜在空间范式。

### 4.5 其他基准（附录 C）

- **文本空间基线对比（Table 5）**：CapImagine 在 V*（85.9）、HR-Bench（72.4）、MME-RW-Lite（54.8）、BLINK（54.8）上**全面领先** PAPO / Vision-R1 / R1-OneVision / LLaVA-OneVision。
- **STARE（Table 6）**：CapImagine Overall 40.7 vs Monet 35.3、Qwen2.5-VL 36.7，在空间感知/计数等更复杂场景仍领先。
- **Hyperphantasia（Table 7）**：CapImagine 在 Easy 档整体优于 Monet（如 Connect-the-Dots），但该基准对所有模型都很难，提升空间有限。

### 4.6 效率（§5.5，Figure 5）

尽管 CapImagine 的文本想象序列较长，但其推理速度**与 Monet 相当**，且比工具方法 DeepEyes**快约 2 倍**，同时性能相当——实现了效果与效率的较好平衡。

---

## 5. 局限性与未来方向

### 作者自承的不足（Appendix E）

1. **推理延迟更高**：文本空间方法因自回归解码更长序列，比潜在空间方法**延迟更高**（尽管实测仍与 Monet 相当、快于 DeepEyes）。
2. **CapImagine 不是最优解，而是"验证探针"**：它的作用主要是**暴露当前潜在范式的因果缺口**，而非终极方案。自然语言在粒度（granularity）上**天生不及高维潜在空间的理论信息容量**。
3. **真正开放的问题**：如何在潜在空间里**严格构造高质量、具因果性的推理链**（引用 Zhang et al., 2026; Zeng et al., 2025）仍是未解难题。

### 作者的立场澄清（Appendix D）

> 本文**不是在范式层面否定潜在推理**。"NOT YET（还没到）"的范围是：分析**当前代表性 LVR 实现**为何还没实现强因果的潜在推理。根因是**表征退化（representation degeneration）**，解决它需要**全新的训练范式来正则化潜在空间**，是高价值的未来工作，而非一个小补丁就能修复。

### 作为专家，我认为的潜在盲点

1. **"latent 失效"可能源自特定监督设计，而非潜在空间本身**：被诊断的三种方法（Monet/LVR/Mirage）都属于 SFT/蒸馏式、用预定义视觉特征做硬监督的方法。它们的同质化坍塌很可能正是 CoLVR 等工作指出的"硬对齐 + 潜在空间坍塌"症状。换句话说，本文证伪的是**"这一类实现"**，而非"潜在推理"范式——作者在 Appendix D 也承认了这一点。这意味着**用对比学习/正则化拉开潜在空间**（如 CoLVR 的 contrastive optimization）仍可能是正解，本文恰好为这类方法提供了因果层面的"问题定义"。
2. **CapImagine 的增益里有"数据质量"的成分**：从 125K 砍到 17K、又用 Qwen3-VL-4B 重新生成描述，数据本身被显著"提纯"。虽然 Data Parity 消融（同 17K 训 Monet）控制了数据量，但**生成式描述带来的额外语义监督**并未完全解耦——CapImagine 的胜利里，"更好的数据"和"文本范式"两个因素仍部分耦合。
3. **探测分析依赖 30 道人工衍生题**：Probing 用同一区域、不同属性的 30 道多选题来判断 latent 编码了什么。但 latent 可能编码的是"非命题化"的连续视觉特征（颜色、纹理、空间关系），这类信息很难用离散多选题捕捉——**探测题的覆盖面**会低估 latent 的真实信息量。
4. **工具方法 DeepEyes 仍占优**：在 V*（90.0 vs 85.9）等任务上，直接重放真实图像仍胜过文本想象，说明**"看真图"的感知带宽**是文本描述难以完全替代的，文本想象存在信息损失的天花板。
5. **效率-效果权衡**：文本想象虽快于 DeepEyes，但越细粒度的视觉属性（连续颜色、精确几何）越难用文字准确表达，文本范式的**可扩展性上限**值得进一步检验。

### 对我的启发

- 本文给出的因果诊断框架（X→Z→Y 的干预 + 探测）**完全可以拿来检验我们自己的潜在推理方法**：训练完后，直接量 latent token 的跨实例/跨任务相似度，再做"全部置成同一张量/换高斯噪声"的干预——如果答案几乎不变，就说明我们的 latent 也是"占位符"。这应成为我们方法的**必备 sanity check**。
- 本文指出的根因是**表征退化**，而 CoLVR 的对比优化、角度扰动正样本恰恰是在**对抗坍塌、拉开潜在空间**。把本文的因果分析当作"问题定义"，把 CoLVR 这类方法当作"候选解"，可以做一篇"**用因果中介分析证明对比优化真正激活了潜在推理通路**"的闭环工作。
- CapImagine 的"文本描述锚定中间视觉证据"是一条值得借鉴的低风险基线：在比较潜在方法时，**文本空间想象应作为强 baseline**，否则改进的相对意义存疑。
- 一个可验证的实验想法：在我们现有 latent 方法上，对比"latent-only 推理"与"给原图 + latent"的准确率差距；若差距极大（说明模型其实靠原图而非 latent），就是潜在推理失效的直接证据，反之则说明 latent 确实在起作用。

---
