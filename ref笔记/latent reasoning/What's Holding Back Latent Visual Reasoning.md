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
> 模型在推理时**基本忽略**自己生成的 latent token。==把 latent 换成完全无信息的"假 token（dummy token）"，精度几乎不变==；甚至**直接删掉** latent block 精度也不掉。即 latent token 对最终答案**几乎没有因果贡献**。

> **缺陷二：==Latent Representation Collapse（潜在表示坍塌）**==
> 即便在能让模型依赖 latent 的诊断数据集上，模型**自己生成的 latent 也"塌缩"成一个狭窄区域**——==不同样本生成的 latent 彼此高度相似（余弦相似度 0.8~0.98）==，却离对应的 ground-truth（真值/oracle）latent 很远。

### 核心假设

> **假设链**：
> 1. 若模型**真的依赖** latent，对 latent 做破坏性干预应导致精度显著下降；==(Z to Y)==
> 2. 模型不依赖 latent，**根因在==训练数据**——当前数据集的"中间图像（intermediate image）"多为原图裁剪子区域（subregion），信息可从原图轻易恢复，==latent 因此对解题"==没有增量贡献=="，训练时模型自然学会**绕过**它们；
> 3. 当中间图像携带**无法从原图恢复的非平凡信息**（如几何旋转）时，模型**能够**学会依赖 latent；但推理时==**无法准确生成**这些 latent，导致坍塌。==

---

## 2. 概览和贡献

### 一句话定位

本文用因果干预（causal intervention）与诊断数据集（diagnostic dataset）系统证明：**四个主流潜在视觉推理模型（LVR / Monet / ILVR / LanteRn）的 latent token 对最终答案几乎没有因果作用**，并指出两个瓶颈——训练数据让 latent 变得多余（旁路）、推理时生成的 latent 坍塌失真。

### 核心贡献（Key Contributions）

> **贡献一：揭示 Latent Bypass 现象**
> 对四个现成（off-the-shelf）模型做干预，证明==它们在生成答案时**基本上绕过了 latent token**——用无信息 token 替换 latent 后精度维持不变。==

> **贡献二：定位根因——训练数据缺乏"增量信息"**
> 指出旁路问题主要诱因是训练数据：以图像子区域作中间监督时，信息可从原图直接恢复，模型无动力使用 latent。通过 **Masked Training** 与 **Tetris 类旋转诊断数据集**，==证明当中间信息是非平凡视觉变换时，模型**可以**学会依赖 latent。==

> **贡献三：揭示 Latent Representation Collapse 现象**
> 用检索精度（Retrieval）、无关自偏好（USP）、相似度几何分析，==证明推理时生成的 latent **坍塌成彼此高度相似、却远离真值**的窄区域。==

---
## 3. 诊断设计与实验解读（方法 × 实验合并）

> ⚠️ 本文没有新模型。它的「方法」就是**一串诊断实验**。所以这一节把诊断配置和实验结果合在一起讲：先弄清六种 latent 条件和 VisCoT 留出集，再逐个实验看「怎么做 → 结果 → 说明什么」。

### 3.0 诊断总逻辑：六个实验是一条追问链

```
① 换掉 latent 掉不掉分？   → 不掉（模型没用它）
② 喂完美 latent 涨不涨？   → 不涨（问题更深）
③ 为什么没用？             → 怀疑数据没增量（Pause Tokens）
④ 模型不行还是数据不行？   → 强制依赖试试（Masked Training）
⑤ 换有增量的数据呢？       → 能用了，但自生成崩了（Tetris）
⑥ 自生成到底差在哪？       → 坍塌（几何分析）
```

### 3.1 被诊断对象：==四个模型==的区别

| 模型（规模）          | oracle latent 来源                                                   | 训练时是否喂 oracle                             | 训练数据     | 关键特征               |
| --------------- | ------------------------------------------------------------------ | ----------------------------------------- | -------- | ------------------ |
| **LVR**（7B）     | 从**全图**过冻结视觉编码器，再**选取目标子区域**对应 embedding（保留全局上下文），平均池化为 K 个 latent | 是（两阶段：SFT 对齐 → RL）                        | VisCoT   | 保留全局上下文            |
| **LanteRn**（3B） | 把每个中间图像**独立**过冻结视觉编码器 + 平均池化                                       | 是（两阶段：SFT → RL）                           | VisCoT   | 实现清晰 → **被选作诊断主体** |
| **ILVR**（7B）    | 生成**多块** K 个 latent block，对每块施加对齐损失                                | 是，用**动量教师**（EMA）提供稳定目标                    | COMT、VSP | 多块 + 动量教师          |
| **Monet**（7B）   | 中间图像为裁剪子区域；先微调成「交错图文输入」，再用该模型作**教师**蒸馏 latent 监督                   | **否**——直接把生成的 ẑ 作为下一步输入（**free-running**） | VisCoT   | 唯一不喂 oracle 的方法    |

> **记两个「唯一」**：Monet 是唯一不喂 oracle 的（free-running）；ILVR 是唯一不用 VisCoT 的（用 COMT/VSP）。

### 3.2 涉及的==数据集==

| 数据集                 | 用作      | 形态                            | 用于哪个模型            |
| ------------------- | ------- | ----------------------------- | ----------------- |
| **VisCoT**          | 训练数据    | 带关键子区域边界框标注的中间图像              | LVR、LanteRn、Monet |
| **COMT / VSP**      | 训练数据    | 视觉理据（最小修改）                    | ILVR              |
| **BLINK**           | 评测基准    | 感知密集：目标定位 + 空间推理              | 四模型干预实验           |
| **V\* Bench**       | 评测基准    | 细粒度视觉细节搜索 + 相对空间推理            | 四模型干预实验           |
| **VisCoT（留出集）**     | 评测      | 带 ground-truth 中间图像，可算 oracle | 干预 + 坍塌分析         |
| **Tetris-like（合成）** | 训练 + 评测 | 几何旋转类比题                       | 仅 LanteRn 重训      |

> **规模速查**：VisCoT 过滤版原始 143,024 样本，剔除「光看问题就能答」的约 30% 后，留 5k 评测；坍塌分析用 300 样本；Tetris 共 8K+ 组合，4000 训练 / 400 评测。

### 3.3 读所有实验表之前：六种 latent 条件

**VisCoT 留出集是什么**：VisCoT 的 held-out（留出）测试划分——与训练同分布、但模型训练时没见过的样本。关键是它**自带标注的关键子区域**，可以把 ground-truth 中间图像过对应框架算出 oracle latent z\*。为什么必须用它：因果检验要在**分布内**做才公平；若在模型没见过的任务上测「换掉 latent 不掉分」，可能是模型本来就不会，而不是 latent 没用。

| 条件                           | latent 段实际是什么                     | 信息量          | 检验什么                |
| ---------------------------- | --------------------------------- | ------------ | ------------------- |
| **Standard Inference（标准推理）** | 模型自己生成的 ẑ                         | 未知           | 基线：正常推理能到多少         |
| **Oracle Latents（喂真值）**      | ==从 ground-truth 中间图像算出的 z\*==    | 完全正确         | 上限：喂最好的 latent 能涨多少 |
| **Random Subregion（随机子区域）**  | ==取**无关图像**的子区域==，按训练同流程构造 latent | 任务无关但**分布内** | 分布内的假信息会不会骗到模型      |
| **Zeros（零向量）**               | ==全 0 向量==                        | 无信息、分布外      | 常数输入                |
| **Noise（噪声）**                | ==高斯噪声 ε~N(0,1)==                 | 无信息、分布外      | 随机输入                |
| **Skip Latents（跳过潜在段）**      | ==直接 Lₛ→Lₑ==，中间什么都没有              | **通道整个删除**   | 最强干预：完全不要 latent    |
==槽点：Oracle Latents有必要吗？如果latent的目的仅仅是因为比tool增强的方式推理效率更高的话那么个人认为latent的意义没有那么重大。在工业用途上，tool增强的方式（例如裁剪），tokens生成效率几乎可以忽略。==

> **判断规则**：若存在**任意一种**无信息条件的精度 ≈ Standard Inference，就说明该精度**不需要 latent** 就能达到——模型在绕过它。

### 3.4 实验①：干预实验——latent 有没有因果作用

**诊断配置**：用上表六种条件，在 ==VisCoT 留出集（Table 1）和 BLINK + V\* Bench==上测四个模型、多个训练阶段。

| 干预方式                   |  ILVR  |  LVR   | LanteRn-RL（完整体） | LanteRn-SFT（只做到SFT） | Monet-RL（完整体） | Monet-SFT（只做到SFT） |
| ---------------------- | :----: | :----: | :-------------: | :-----------------: | :-----------: | :---------------: |
| Random Subregion       | ==64== |   73   |       82        |         78          |      81       |        75         |
| Noise                  |   61   |   74   |       82        |       ==80==        |      82       |        71         |
| Zeros                  |   59   |   76   |       82        |         79          |      85       |        41         |
| Skip Latents           |   60   | ==78== |       82        |         79          |      83       |      ==78==       |
| **Standard Inference** |   62   |   73   |     ==83==      |         78          |      83       |        76         |
| **Oracle Latents**     |   63   |   77   |     ==83==      |         79          |  ==**86**==   |        77         |

> **解读**：每种干预的精度都和标准推理几乎一样；即便喂**真值 oracle**，也只微弱提升（最明显的 Monet-RL 83→86）。Monet-SFT 对 Zeros 敏感（41），但 Skip Latents（78）仍维持——说明它对某种无信息替换照样扛得住。

> **Latent Bypass 实锤**：现成模型绕过了 latent token，它们对最终答案几乎没有因果作用。该结论跨四个模型、两套基准、SFT 与 RL 两阶段都成立。

### 3.5 实验②：Pause Tokens&masked——oracle 没有增量信息

**诊断配置**：用同样的 VisCoT（过滤版）训一个基线，**同样步数、同样算力**，但==把 oracle latent 换成**占位 token**==——只有位置，看不到任何中间图像信息。若它和喂真值 latent 的模型精度一样，说明 latent 没带来增量。
模型：lanteRN
Masked的意思是把原图里解题需要的区域**涂黑**，但保留原中间图像不涂黑。
![[photo/What's Holding Back Latent Visual Reasoning/Pasted image 20260816235922.png|448]]

==pause token的意思是提供占位的token（没说具体由什么构成），没有含义。==

> **解读**：一模一样。在理想条件下（分布内、有真值），**看 latent 和不看完全等效**——因为 VisCoT 的中间图像就是原图子区域，原图里本来就有，latent 没提供任何增量。


### 3.7 实验④：Tetris——能用但造不出
![[photo/What's Holding Back Latent Visual Reasoning/Pasted image 20260817000705.png|411]]
**诊断配置**：合成几何旋转类比题（A→B 是某种旋转，问 C 做同样旋转后是哪个选项）；

中间图像是 C 旋转后的正确结果。

Oracle提供正确旋转后的 C 图像编码成 latent。

8K+ 组合，4000 训练 / 400 评测，去色逼模型只看结构。
**仅重训 LanteRn**（Qwen2.5-VL-3B，latent_size=8，15 epochs，lr=1e-5，γ=0.05，MSE，bf16，冻结视觉塔与 merger，4×GH200）。


> **解读（全文转折点）**：真值 0.86 说明模型**能**用 latent 解非平凡旋转——第一个瓶颈（旁路）解决了；但自生成只有 0.33，跟随机猜（≈0.25）和 Pause（0.34）差不多——==模型**会用但造不出来**。直接引出坍塌分析。==

==槽点：我觉得有待商榷，文章作者认为latent一定造出来就是为了贴近真值的hidden state。但latent的含义不是为了进行更好的视觉推理，提供有用的视觉信息呢？提供有用的视觉信息并不一定意味着latent要完全贴近辅助图像的真值。==

### 3.8 实验⑤：坍塌几何分析——生成的 latent 差在哪

**诊断配置**：在 VisCoT 筛选出 300 样本，对每个模型算 oracle z\*(i) 与生成 ẑ(i)，

用四个指标：
Retrieval@1/5/10（生成的能不能检索到自己的真值）：
拿模型生成的  $\hat z_i$  去所有 300 个 oracle latent 里检索

==300个oracle latent z*(i) 和300个ẑ(i)，每一个生成 ẑ(i)对300个oracle latent z*(i) 做相似度计算，看生成latent对应的序号的真值latent排在300个真值latent的第几==

```
Retrieval@1 = 自己的真值z\*(i) 是不是第一名
Retrieval@5 = 自己的真值z\*(i) 是不是前五名
Retrieval@10 = 自己的真值z\*(i) 是不是前十名
```

USP:
用不同实例的同一个模型生成的latent之间做相似度计算，求和后平均。


Sim Within Pred/Oracle（集合内两两相似度）。
pred：
同一样例生成的一组latent tokens 之间的相似度。
oracle：
同一样例一组的oracle latent tokens之间的相似度。


![[photo/What's Holding Back Latent Visual Reasoning/Pasted image 20260817000917.png|671]]

random baseline：指的是“完全没有对应关系、随机检索时的理论机会水平”。它不是一个额外训练的模型，而是用来给前几行模型结果做参照的 chance level。
|指标                |随机水平计算|Table 4 数值|
|---                  |---               |---                |
|Retrieval@1   |\(1/300\)        |0.3%            |
|Retrieval@5   |\(5/300\)        |1.6%            |
|Retrieval@10 |\(10/300\)      |3.3%            |

`USP` 的 random baseline 是 50%。因为 USP 判断的是：
![[photo/What's Holding Back Latent Visual Reasoning/Pasted image 20260902014122.png]]
如果两边只是随机比较，没有系统偏好，那么左边大于右边的概率大约就是一半，所以 baseline 是 50%。

> **解读**：即便看 top-10 命中率也 ≤10%；USP 接近 100%——生成的 latent 几乎总是离「别的生成 latent」更近，离自己的真值更远；生成集合内部相似度 0.82~0.98，而真值更分散。Figure 6 还显示相邻步的生成 latent 随时间越来越像（坍塌加深）。**Monet 是例外**：它的真值本身也高相似（0.96），因为它是唯一用教师自回归生成 oracle 的方法。



---

## 4. 局限性与未来方向

### 4.1 作者自己承认的不足

> **范围有限**：虽在 3B / 7B 两个规模与 SFT / RL 两个阶段上结果一致，但监督信号或基座模型的根本性不同设计会在多大程度上改变「何时绕过 latent」仍是开放问题。
> **诊断数据集的现实性**：Tetris 类几何变换只是一个合理领域；什么样的综合真实世界数据集能真正 kickstart 潜在视觉推理仍是未解难题。

### 4.2 作者给出的未来方向（两大支柱）

1. **让 oracle latent 更有用**（解决 Bypass）：中间步骤要提供有益脚手架；可用 pause token 基线在数据构建阶段筛查——若 pause 已能解，说明 latent 多余。
2. **提升 latent token 预测精度**（解决 Collapse）：监测生成 latent 内部相似度与生成 vs 真值相似度，作为坍塌预警。

### 4.3 专家视角的潜在盲点

- **干预偏「整体替换」**：四种干预都是整体替换，缺方向性/分量级探针（如 activation patching），只能得出「整体没用」，定位颗粒度较粗。
- **诊断主体集中于 LanteRn**：Pause / Masked / Tetris 都只用 LanteRn，其独立编码中间图像的模式能否外推到 LVR / Monet / ILVR 待验证。
- **坍塌因果未厘清**：是对齐监督导致坍塌，还是两阶段切换、RL 只压文本 token？未做阶段对照消融 γ 与 RL。
- **Masked 生态效度**：涂黑原图偏离真实分布，证明「能依赖」但没回答真实场景如何构造自然增量。
- **基准错配风险**：BLINK / V\* 偏感知密集，可能低估 latent 在长程空间/组合推理中的价值。
- **缺文本 CoT 对照**：没有等算力文本思维链基线，难判断问题在潜在空间本身还是训练范式。
