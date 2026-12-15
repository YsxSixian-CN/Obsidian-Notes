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

#### 1.1 ==工具增强==推理（VR with Tools）的局限

- **工具集僵化（Rigid）**: 中间观察图像只能来自固定的工具集（zoom-in 放大、drawing 画线/框等），覆盖面窄。
- **与人类"原生想象"存在鸿沟**: 工具产出的是被严格定义的操作结果，无法像人脑那样自由地"脑补"视觉内容。

#### 1.2 潜在视觉推理==（LVR）的"黑箱"==问题（本文核心痛点）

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
> 首次用 Causal Mediation Analysis 框架系统研究潜在视觉推理中的 latent token，通过干预（intervention）与探测（probing）揭示：==**latent token 对因果推理过程的贡献几乎可以忽略**。==

> **贡献二：提出文本空间想象方法 CapImagine**
> 不依赖潜在变量，而是==把中间图像带来的语义变化**转写成文本描述**，让模型在文本空间里"想象"。==该方法展现出比潜在空间方法**更强的因果性**。

> **贡献三：全面超越潜在空间方法**
> 在多个视觉中心基准（vision-centric benchmarks）上大幅领先潜在空间基线，==证明了文本空间想象的强有效性与通用性。==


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

### 3.2 ==X → Z 因果分析：latent token 高度同质化==

**目标**：==在输入 X 上做实例级扰动（整体改变输入序列），看 latent token Z 怎么变==，即 P(Z | do(x))。从两个角度分析：

#### 3.2.1 实例间分析（Inter-instance）
![[photo/Imagination Helps Visual Reasoning, But Not Yet in Latent Space/Pasted image 20260814173451.png]]
- 在固定位置采样**==不同实例（从不同的数据集的实例中采样）==**的 latent token（==也就是100个同位置的latent之间做相似度得到100×100的相似度矩阵，再可视化出来==），计算余弦相似度（cosine similarity）。
- **发现**：不同实例、甚至不同任务之间，同一位置的 latent token 相似度都**持续很高**——说明它们几乎没编码来自图像或问题的信息。而且**越往后生成相似度越高**（逐步退化）。
- 对照：==文本 token / 图像 token / MLLM 内部表征（太笼统，文中没有表明这是什么意思，个人理解是最后一层hidden state中的向量）的跨实例相似度都很低==，说明它们才是"有信息量"的。==槽点：文本token和图像token之间的相似度都很低这是合理的，明显 MLLM 内部表征比前两个的相似度提高，更何况latent本就是hidden state里面提取出来的，因此相似度高是正常的。==

#### 3.2.2 实例内分析（Intra-instance）
![[photo/Imagination Helps Visual Reasoning, But Not Yet in Latent Space/Pasted image 20260814173442.png]]
- 在单个实例内沿推理位置观察所有 latent token。
- **发现**：三种模型都出现**渐进退化（progressive degeneration）**——随着自回归步数增加，LLM backbone 对 latent state 的修改越来越小，token 收敛到高度相似的统一表征。
  - LVR 退化最快==（第二步就坍塌）==；==LVR实验里面最好的是8steps，非要拿16steps。。。==
  - Monet 前几步语义较丰富，==第五步后逐步失独特性；==
  - Mirage 把长视觉 token 压成少数几个 latent token，==全程独特性都极低；==
  - 对比之下，**文本推理的隐状态相似度明显更低**，状态转移清晰。

> **结论（Finding 1）**：latent token 在不同实例/任务间高度相似，并随推理进行逐步坍塌成几乎一致的状态。**X → Z 这条链断了**。

### 3.3 ==Z → Y 因果分析==：干预 + 探测

即便 latent token 退化，它是否还能帮模型得到答案？作者先**直接干预 Z**，再做**探测分析**。

#### 3.3.1 对 latent token 的干预（Intervention on Z）

**Monet**：==把所有位置、所有实例的 latent token **强制设为同一个共享张量==（shared identical tensor）**——极端强干预。
**Mirage**：除上述外，还试了更多策略：==(1) 注入高斯噪声；(2) 整体替换为高斯噪声；(3) 全部置为接近 0 的小值。==为避免 OOD 偏移，==噪声的均值/方差被刻意匹配到原 latent token 的经验分布。==

![[photo/Imagination Helps Visual Reasoning, But Not Yet in Latent Space/Pasted image 20260814165725.png|700]]

**结果**（详见 §4 的 Table 4）：
- Monet 上，V* 反而**略升 0.5%**，HR-Bench-4K 仅降 1.0%、MME-RW-Lite 仅降 0.7%——**几乎无波动**。
==monet上面的实验只能证明在细粒度感知方面（仅仅是V*数据集）用相同的的latent token进行替换能够提升一定的水平。因此不能证明latent无效，文章夸大了对于latent的贬低。==
- Mirage 上，除了 stage-2 变体"全部置零"导致重复输出而暴跌（-41.5%）外，其余极端改动（含整体换成高斯噪声）**都只带来可忽略的变化**。
- τ表示固定张量，ϵ ∼ N (0, σ2 )代表高斯噪声，μ是接近于零的小常数。
==这个实验使用高斯噪声替换掉latent（Zi = ϵ ∼ N (0, σ^2））虽然效果下降，但和marige的对比差不多，几乎不变。槽点：在时间上来说，视觉latent是从去年开始兴起的，模型没有那么多。目前流行的模型做了2-3个，但是作为一个小数据量的模型来说，改变latent实验结果没有大的区别是可以理解的。这样的分析在所选取的模型数量是不够的，为什么不对Monet也做和mirage相同的操作呢？其中疑点有点多，我猜测应该是对monet做了和mirage相同的操作，但是monet的结果相对于自己模型对比是下降很多的，所以没有展示。并不认为这篇文章可以强有力的说明latent的无用功。==

> **结论（Finding 2）**：对 latent token 做根本性改动，只引起答案的极小变化。**Z → Y 这条链也断了**。

#### 3.3.2 latent token 的探测分析（Probing on Z）

聚焦 Monet（其 latent 监督来自图像 + 文本联合优化，最有希望编码有效语义）。从 ==V*== 采样图像-问题对，取推理时生成的 latent 嵌入 {Z_i}，==针对同一图像区域构造 30 道多选 VQA 问题==（同区域、不同属性）。若 latent 真的抓到了关键视觉语义，就该能解出这些衍生问题。
![[photo/Imagination Helps Visual Reasoning, But Not Yet in Latent Space/Pasted image 20260814175839.png]]
**结果**：
- ==直接把 latent token 当**唯一输入**时，性能很弱，**甚至低于纯文本瞎猜（blind guess）基线**；==
- 而一旦提供原图，Monet 和 Qwen3-VL-32B 都能达到 较好的表现

> **结论（Finding 3）**：latent token 编码的视觉语义很有限，不足以独立支撑下游推理。
> ==个人观点：==
> ==1、完全依赖于latent不给模型看图这完全不合理，latent应该是辅助模型理解图片的ROI，现在不给图直接给latent这中辅助无效是正常的，和盲猜对比更是无稽之谈==
> ==2、为什么对比Qwen3-32B的模型，而不是Qwen2.5-7B的模型。。。。。。两个参数量差太多了，对比没有意义。==

#### 3.3.3 小结（Summary）

高度同质的 latent token（Finding 1）对最终预测贡献微小；模型很可能走了**隐式捷径绕过潜在视觉推理通路**（Finding 2）；其编码的语义也很贫乏（Finding 3）。==目前 latent token 的表现更像是 **soft prompt / 占位符（placeholder）**，而非视觉想象或推理的真正载体。（并不认同）==

### 3.4 CapImagine：文本空间想象方法（开方）

既然 latent 想象失效，作者探索：**把中间图像带来的语义变化转写成文本**，让模型在文本空间完成想象。

#### 核心思想

现有 LVR 想把交错多模态（interleaved）数据里的"中间视觉思考"内化进 latent token；CapImagine 反其道而行，==**把这些视觉变换显式地写成文本描述**==，==迫使模型基于原图去"想象"那个变换，就像中间图真的存在一样。==

```
潜在空间方法：[图像] → <|latent_start|> [latent tokens] <|latent_end|> → [答案]

CapImagine：[图像] → <think_image> 用文字描述"放大/高亮/标注了哪里" </think_image> → [答案]
```

与以往纯文本推理不同的是，CapImagine 的描述==**锚定在具体的中间视觉证据（grounded in concrete intermediate visual evidence）**==，而不是凭空长链推理。

#### 数据构造流水线（基于 Monet-SFT-125K 严格对齐）

为保证与 Monet 公平对比，CapImagine 用**同一份数据源** Monet-SFT-125K 做改写，分四步：

1. **==Caption Generation（描述生成）==**：用 Qwen3-VL-4B 给中间图像生成简洁准确的描述。
   - 对 **Visual-CoT / Zebra-CoT** 的视觉搜索子集（聚焦放大关键区域）：把原图 + 高亮区域喂给模型，**生成聚焦该区域的描述**。
   - 对 **Refocus / CogCoM** 子集（直接做标注/画辅助线等图像操作）：同时给原图和处理后的图，**让模型描述两者差异、点出被揭示的关键信息**（如标注的数值、高亮文字实体）。
2. ==**Reasoning Chain Modification（推理链修改）**==：直接把改写文本插回原轨迹会"生硬、不连贯"，于是再用 MLLM **全局打磨推理链**，修正不一致、提升流畅度，让新描述自然融入。（==**文中没有说具体方法**）==
3. **Data Filtering（数据过滤）**：Monet-SFT-125K 里 94.88% 来自 Visual-CoT，质量本身偏低，存在两类问题——==①最终答案与新视觉观察冲突；②问题过于模糊/根本无法作答。==作者用 MLLM 对每条做质量评估（推理正确性 + 问题模糊度），过滤掉明显有缺陷的实例。
4. **Manual Quality Check（人工质检）**。==（**文中同样没说具体方法**）==人工抽查确认有效。**最终保留 17K 高质量实例**。

> **关键合理性说明**：从 125K 砍到 17K 会引入"数据量差异"的混淆变量，所以作者专门设计了**数据对等消融（§5.3 Comparison under Data Parity）**——用同样这 17K 子集去训练 Monet，证明 CapImagine 的优势来自"方法/范式"而非"数据量更小"。

#### 训练设置

- 基于 **Qwen2.5-VL-7B**，==用 Monet 代码库做 **CoT-SFT** 微调。==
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

| 模型                 | V* Overall   | HR-Bench-4K  | HR-Bench-8K  | MME-RW-Lite Overall | BLINK-Jigsaw |
| ------------------ | ------------ | ------------ | ------------ | ------------------- | ------------ |
| GPT-4o             | 67.5         | 59.0         | 55.5         | 52.0                | 55.3         |
| Qwen2.5-VL-7B      | 76.4         | 68.0         | 63.8         | 45.8                | 62.7         |
| PixelReasoner      | 80.6         | 72.9         | 66.9         | 49.7                | —            |
| DeepEyes           | **90.0**     | 75.1         | 72.6         | 53.2                | —            |
| LVR                | 81.7         | 70.8         | 63.0         | 50.6                | 52.0         |
| ==Monet==          | ==83.3==     | ==71.0==     | ==68.0==     | ==46.9==            | ==50.0==     |
| ==**CapImagine**== | ==**85.9**== | ==**74.1**== | ==**70.7**== | ==**54.8**==        | ==**64.7**== |

> 数值为准确率（%）；CapImagine 与 Monet 同源数据、同 backbone，对比最干净。

**关键观察**：
1. **V* 上 +2.6%**（85.9 vs 83.3），**HR-Bench 平均提升约 3.44%**；MME-RealWorld-Lite 上 CapImagine 54.8 vs Monet 46.9，显著拉开（论文称在 MME-RW-Lite 上领先约 4.9%）。
2. **抽象视觉推理提升巨大**：Jigsaw / 多视角（需重建全局结构、跨视角空间推理）上 CapImagine 比 LVR、Monet **高出 10 分以上**（Jigsaw 64.7 vs 50.0）。
3. **TableVQA（Table 2）**：CapImagine Overall 70.7 vs Monet 64.8（**+6.1%**），证明文本想象也泛化到图表/表格。
4. 对比工具方法：CapImagine 大幅领先 PixelReasoner，但**仍略逊于 DeepEyes**（V* 90.0）——说明"直接重放图像"（image replay）仍提供文本无法完全替代的互补收益。

### 4.3 因果有效性：CapImagine 反过来"因果很强"

论文对 CapImagine 也做了同样的因果中介分析（§5.4 + Table 3），作为对照：

| 模型 / V* Avg        | 原始           | 干预 do(Z)     | Δ                 |
| ------------------ | ------------ | ------------ | ----------------- |
| ==Monet==          | ==82.7==     | ==83.3==     | ==+0.5（几乎不变）==    |
| ==**CapImagine**== | ==**85.9**== | ==**22.5**== | ==**-63.4（暴跌）**== |

- **Inter/Intra-instance（Figure 4）**：CapImagine 的文本想象 token 跨实例相似度**很低**（强 X→Z 依赖），单实例内连续 token **多样性高**（每个想象 token 编码不同语义）。
- **干预 Z（Table 3）**：篡改想象内容后性能**暴跌到随机猜测以下**（V* 22.5，Attr 20.0，HR-Bench-4K 24.0）。

> 即：从因果中介角度看，CapImagine 的文本想象过程对最终预测有**强得多、更直接**的因果影响，是端到端推理的核心环节——与 latent token 形成鲜明反差。
> ==槽点：有没有可能视觉的语义空间和文本的语义空间在相关性的表达上面是不同的。因此latent替换为文本描述之后的tokens相似度本来就低了，并且文本tokens与本来在hidden state的范数和语义空间上的latent做对比本来就不太公平。==

### 4.4 消融实验（§5.3，严格对照）

| 变体               | 说明                                 | V*           |
| ---------------- | ---------------------------------- | ------------ |
| CapImagine（完整）   | —                                  | 85.9         |
| + w/o Rewriting  | 想象描述换成==单个 `<think_image>` token== | 82.7（-3.13%） |
| + w/o Filtering  | ==直接在原 monet125K数据集 上训==           | 82.7         |
| Monet + w/subset | 用同样的 17K 子集训 Monet                 | 79.6         |

- **数据改写有效**：去掉文本想象描述（只用占位 token），V* 掉 3.13%，证明"文本驱动想象"是关键。
- **数据过滤必要**：不经质量过滤性能持续下降。值得注意的是，**消除训练-推理不一致后，直接在 Monet-SFT-125K 上 SFT 就能逼近 Monet（后者还多一个 Policy Optimization 阶段）**——这进一步质疑了 latent 在视觉想象中的角色。
- **数据对等（Data Parity）**：用同一 17K 子集训练 Monet 只得 79.6，**明显落后 CapImagine**，证明在严格数据对等条件下，显式文本空间推理仍优于当前潜在空间范式。

### 4.5 其他基准（附录 C）
![[photo/Imagination Helps Visual Reasoning, But Not Yet in Latent Space/Pasted image 20260814184857.png]]
PAPO:在 GRPO / DAPO 这类 RLVR 目标里加入 Implicit Perception Loss，用 KL 约束让模型“边推理边感知”。代表“感知感知的 text-space RL reasoning
Vision-R1:先用 200K 多模态 CoT 数据做 cold-start SFT，再用 GRPO 强化学习训练推理能力。代表“长文本推理 / multimodal RL reasoning
R1-OneVision:把图像转成 formal textual representation，再用语言模型做形式化推理。代表“视觉信息文本化”路线
LLaVA-OneVision:一个通用开源多模态大模型家族
- **文本空间基线对比（Table 5）**：CapImagine 在 V*（85.9）、HR-Bench（72.4）、MME-RW-Lite（54.8）、BLINK（54.8）上**全面领先** PAPO / Vision-R1 / R1-OneVision / LLaVA-OneVision。

![[photo/Imagination Helps Visual Reasoning, But Not Yet in Latent Space/Pasted image 20260814184851.png]]
STARE：一个专门测**空间认知和视觉模拟**的数据集，原始论文规模约为 **4K instances**。
该数据集的主要任务是==测量模型在空间感知与推理方面的能力==
- **STARE（Table 6）**：CapImagine Overall 40.7 vs Monet 35.3、Qwen2.5-VL 36.7，在空间感知/计数等更复杂场景仍领先。

### 4.6 效率（§5.5，Figure 5）
![[photo/Imagination Helps Visual Reasoning, But Not Yet in Latent Space/Pasted image 20260814184544.png]]

attr和spa代表V\*的子集

尽管 CapImagine 的文本想象序列较长，但其推理速度**与 Monet 相当**，且比工具方法 DeepEyes**快约 2 倍**，同时性能相当——实现了效果与效率的较好平衡。

---

## 5. 局限性与未来方向

### 作者自承的不足（Appendix E）

1. **推理延迟更高**：文本空间方法因自回归解码更长序列，比潜在空间方法**延迟更高**（尽管实测仍与 Monet 相当、快于 DeepEyes）。
2. **CapImagine 不是最优解，而是"验证探针"**：它的作用主要是**暴露当前潜在范式的因果缺口**，而非终极方案。自然语言在粒度（granularity）上**天生不及高维潜在空间的理论信息容量**。
3. **真正开放的问题**：如何在潜在空间里**严格构造高质量、具因果性的推理链**仍是未解难题。

### 作者的立场澄清（Appendix D）

> 本文**不是在范式层面否定潜在推理**。"NOT YET（还没到）"的范围是：分析**当前代表性 LVR 实现**为何还没实现强因果的潜在推理。根因是**表征退化（representation degeneration）**，解决它需要**全新的训练范式来正则化潜在空间**，是高价值的未来工作，而非一个小补丁就能修复。

---
