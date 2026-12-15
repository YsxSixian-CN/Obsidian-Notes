# Machine Mental Imagery: Empower Multimodal Reasoning with Latent Visual Tokens

> **论文信息**
> - **标题**: Machine Mental Imagery: Empower Multimodal Reasoning with Latent Visual Tokens
> - **作者**: Zeyuan Yang*, Xueyang Yu*, Delin Chen, Maohao Shen, Chuang Gan (*UMass Amherst; MIT; *共同一作)
> - **发表时间**: 2025年6月 (arXiv:2506.17218v1)
> - **代码**: https://github.com/UMass-Embodied-AGI/Mirage
> - **基座模型**: Qwen2.5-VL-7B-Instruct；小模型实验使用 Qwen2.5-VL-3B-Instruct
> - **任务**: 让 VLM 在文本推理轨迹中插入==latent visual token==，以“机器心理意象”完成视觉空间推理，而不生成显式图像。
>

---

## 1. 问题与背景

### 痛点：现有解决方案的缺陷

#### (1) ==文本 CoT 把视觉推理强行语言化==

VLM 通常只在文本空间解码。即使输入是图像，中间推理也必须被 verbalize 成文字。这对自然场景问答尚可，但对拼图、空间规划、视角变换这类任务并不友好：人不会在脑中渲染完整照片，而是提取轮廓、相对位置、路径和局部连续性等任务相关视觉线索。

因此，文本 CoT 有两个具体限制：
- **推理模态不匹配**: 视觉结构操作被压缩成离散语言描述，容易丢失空间细节。
- **轨迹变长且间接**: 模型需要先描述视觉状态，再用语言推理，视觉信息在 token 化过程中被稀释。

#### (2) 显式图像生成路线成本高，且与推理目标冲突

另一条路线是让统一多模态模型在推理过程中==生成真实图像 token==，例如 Anole、MVoT 等。但论文认为这条路存在三个问题：

| 方法类型          | 代表                                                | 缺陷                          |
| ------------- | ------------------------------------------------- | --------------------------- |
| 显式图文交错生成      | Anole                                             | 需要==大规模像素/图像 token 监督，训练重== |
| 生成中间状态图       | MVoT                                              | ==图像合成目标与逻辑推理目标不完全一致==      |
| ==工具==/图像生成辅助 | Visual Sketchpad、Thinking with Generated Images 等 | 需要外部工具或解码器，难以自然内嵌到自回归推理轨迹   |

作者的核心判断是：==图像生成能力不等于视觉推理能力==。生成一张完整图片要求颜色、纹理、光照和像素一致性；而推理时往往只需要“缺口边缘是否连续”“路径下一步是否会掉洞”“视角左转后目标在哪一侧”。两者目标不同，强行让一个模型同时优化，可能损害推理质量。

#### (3) LLM latent reasoning 不能直接迁移到视觉任务

Coconut 等 LLM latent reasoning 工作说明连续隐藏状态可以作为推理中介，不需要显式 CoT。但==在 VLM 中，文本子空间与视觉子空间并不天然对齐==。若直接让 latent token 自由演化，它可能漂移到无视觉含义的区域。

本文消融也支持这一点：去掉第一阶段视觉 grounding 后，VSP Spatial Planning 平均准确率从 0.58 降到 0.52；若只做第一阶段硬对齐而去掉第二阶段放松，则进一步降到 0.21。这说明视觉 latent 需要先锚定，再放松。

### 核心假设

> **假设**: VLM 不必生成像素级中间图像。如果把 helper image 的视觉特征压缩成少量连续 latent token，并在自回归文本轨迹中重用这些隐藏状态，那么模型可以在==接近视觉流形==的内部表示中完成多模态推理；先用图像 embedding 对齐保证视觉性，再用文本任务损失放松约束，让 latent token 服务于最终答案。

### 训练来源

- **基座模型**: Qwen2.5-VL-7B，继续微调；除 vision encoder 外，其余组件均可训练。
- **小模型泛化**: Qwen2.5-VL-3B。
- **数据合成模型**: Qwen2.5-VL-32B 生成 textual thoughts；SAT 的 helper image 由 CogVideoX-5B 生成候选视角帧。
- **数据规模**: 每个任务通常 1,000 个 SFT 样本、2,000 个 RL 样本；VSP 每个样本生成 3 条推理轨迹，因此 SFT 轨迹数为 3,000。COMT Mathematical Geometry 使用 820 个训练样本、200 个测试样本。

---

## 2. 概览和贡献

### 一句话定位

**Mirage 是一个机器心理意象框架**: 它让 VLM 在文本推理中插入由隐藏状态重铸而成的==compact latent visual token==，先从压缩 helper image embedding 蒸馏获得视觉 grounding，再移除视觉损失让 latent 由文本目标端到端优化，最后用 GRPO 对齐任务奖励，全程不生成显式图像。

### 核心贡献 (Key Contributions)

> **贡献一: ==提出 latent visual token 的图文交错推理形式==**
> 前人多模态 CoT 往往插入图像 crop、bounding box、显式图像 token 或工具调用；本文改为让模型输出少量连续视觉 embedding，把“心理意象”作为文本轨迹中的中间状态，避免外部图像解码器和像素级生成。

> **贡献二: 设计==两阶段 grounding-then-relaxation（与ILVR相同）== 训练**
> 前人 latent reasoning 要么缺少视觉约束，要么强制 latent 匹配完整图像表示；本文 Stage 1 用压缩 helper image embedding 和 cosine loss 锚定视觉子空间，Stage 2 去掉视觉监督、只保留文本 CE，使梯度穿过自生成的连续 latent token，让它们从“复现图像”转向“服务答案”。

> **贡献三: 证明 latent visual reasoning 对空间任务有一致增益**
> 在 VSP、COMT、BLINK-Jigsaw、SAT 上，Mirage 相比 direct SFT、CoT SFT、GRPO、CoT SFT+GRPO 以及显式统一模型均取得优势；消融进一步说明视觉 grounding 与任务放松缺一不可。

---

## 3. 模型方法

### 整体流程

```
输入 x = 原始图像 + 问题
        ↓
任务特定工具生成 helper image I
        ↓
Qwen2.5-VL-32B 生成 o = o_pre ⊕ I ⊕ o_post
        ↓
Stage 1: Joint Supervision for Latent Grounding
  - 压缩 I 的 patch embeddings 到 k 个目标向量
  - 文本 token 用 CE 训练
  - latent token 用 cosine loss 对齐压缩视觉向量
        ↓
Stage 2: Text-Only Supervision with Latent Relaxation
  - latent token 由模型自回归生成
  - 移除视觉对齐损失
  - 文本 CE 的梯度穿过连续 latent token
        ↓
GRPO: correctness + format reward
  - 显式优化文本 token 概率
  - latent token 只作为可微中间变量传递梯度
```

这个设计的关键不是“加几个特殊 token”，而是把三种监督顺序化：
1. helper image 先提供==外部视觉锚点==；
2. 自生成 latent 再接管上下文；
3. RL 最后把整条轨迹推向正确答案。

### 3.1 合成带 helper image 的多模态轨迹

对一个视觉推理样本，输入记为 `x`，ground-truth answer 记为 `y`。论文首先用任务特定工具构造 helper image `I`，它显式包含解题所需的视觉状态：

| 任务                      | Helper image 构造                                          |
| ----------------------- | -------------------------------------------------------- |
| VSP Spatial Reasoning   | 用 OpenAI Gym 渲染执行部分/完整动作序列后的 agent 状态                    |
| VSP Spatial Planning    | 在初始地图上用红箭头标出一条合法路径                                       |
| BLINK-Jigsaw            | 将一个候选 patch 插入缺失区域，形成候选完整图                               |
| SAT GoalAim / ObjM（重推理） | 用 CogVideoX-5B 根据动作描述生成目标视角视频，采样 9 帧后由 VLM 选择最有信息量的一帧    |
| COMT Geometry           | 数据集本身提供 interleaved multimodal reasoning trajectory，直接使用 |

随后把 `x, y, I` 输入大推理 VLM `M（qwen2.5）`，提示它生成一条包含 helper image 的逐步推理：

```
o = M(x, y, I)
  = o_pre ⊕ I ⊕ o_post
```

符号解释：
- `x`: 原始输入图像和问题；
- `y`: ground-truth answer，只用于合成训练轨迹，不作为测试输入；
- `I`: helper image；
- `o_pre`: helper image 之前的文字推理；
- `o_post`: helper image 之后的文字推理；
- `⊕`: 序列拼接。

这样得到的监督序列不是普通 text-only CoT，而是天然包含“文字 → 视觉状态 → 文字”的交错结构。Mirage 训练时把这个显式 `I` 替换成 k 个 latent visual token，让模型学会在推理内部生成类似视觉状态的表示。

> **关键洞察**: helper image 不是为了让模型学会画图，而是作为蒸馏目标，告诉模型“在这个推理位置，哪些视觉信息应该被内部保留”。

### 3.2 SFT Stage 1: Joint Supervision for Latent Grounding

第一阶段要解决的问题是：VLM 的文本解码器不会天然输出有视觉含义的连续 token。因此，论文先用 helper image 的 patch-level features 作为监督。

对 helper image `I`，先用 VLM 的视觉编码得到 patch embeding：

```
{e_1, ..., e_n} = f_θ(I)
```

再压缩成 k 个视觉摘要向量：

```
{ê_1, ..., ê_k} = Compress({e_1, ..., e_n})
```

其中 `Compress(·)` 用==average pooling==实现。这个选择非常朴素，但对应心理意象的假设：推理不需要复现所有 patch，只需要保留任务相关的紧凑视觉摘要。

latent 对齐损失使用 ==cosine similarity==：

```
L_visual = Σ_j ℓ_cos( ê_j, g_θ(o_pre, ê_1:j-1) )
g_θ(o_pre, ê_1:j-1) 其实也就是vlm现在生成的新的latent token
```

符号解释：
- `ê_j`: 第 j 个压缩后的目标视觉向量；
- `g_θ(...)`: 模型在第 j 个 latent 位置产生的最后一层 hidden state；
- `o_pre`: latent 之前的文字推理上下文；
- `ê_1:j-1`: 已经生成或已被条件化的前 j-1 个 latent 向量；
- `ℓ_cos`: cosine 相似度损失，越相似越好。

文字部分使用标准 next-token cross entropy。`o_pre` 只条件于输入和之前的文字；`o_post` 额外条件于 k 个目标 latent 向量：

```
L_text =
  Σ_{i=1}^{|o_pre|}
    ℓ_CE( o_pre,i , f_θ(x, o_pre,<i) )
  +
  Σ_{i=1}^{|o_post|}
    ℓ_CE( o_post,i , f_θ(x, o_pre, {ê_j}_{j=1}^k, o_post,<i) )
```

Stage 1 总损失：

```
L_1 = L_visual + γ · L_text
```

默认 `γ = 10^-1`，即视觉对齐项权重相对更大。这个设置有意==让 latent token 先进入视觉子空间，而不是被文本目标过早拉走。==

> **设计动机**: 如果一开始就只靠文本损失，latent 会缺乏视觉语义；如果始终强制匹配 helper image，latent 又只能变成图像特征重建器，无法针对答案生成做自适应调整。

### 3.3 SFT Stage 2: Text-Only Supervision with Latent Relaxation

==第二阶段完全移除 `L_visual`，只保留文本 CE==。关键变化是：后续推理不再使用来自真实 helper image 的 `ê_j`，而是使用模型自己生成的 latent 向量：

```
e_j = f_θ(x, o_pre, e_<j)
```

Stage 2 损失：

```
L_2 =
  Σ_{i=1}^{|o_pre|}
    ℓ_CE( o_pre,i , f_θ(x, o_pre,<i) )
  +
  Σ_{i=1}^{|o_post|}
    ℓ_CE( o_post,i , f_θ(x, o_pre, {e_j}_{j=1}^k, o_post,<i) )
```


这带来一个重要转变：

| 阶段      | latent 监督来源                  | 目标                    |
| ------- | ---------------------------- | --------------------- |
| Stage 1 | 压缩 helper image embedding    | 让 latent 靠近视觉子空间      |
| Stage 2 | 无直接 latent loss，通过文本 CE 间接优化 | 让 latent 变成对答案有用的视觉先验 |

论文的消融说明这两步不是可有可无。只保留 Stage 1 时，latent 被硬对齐约束，性能低；只保留 Stage 2 时，latent 缺少视觉 grounding，会漂移到不适合 VLM 推理的区域。

### 3.4 RL

两阶段 SFT 后，论文使用 ==GRPO== 继续优化。对每个 query 采样多条响应，并以组内相对优势更新策略。与传统文本 RL 不同的是，Mirage 的轨迹中同时有离散文本 token 和连续 latent visual token。

marige这篇文章出现的比较早因此使用的还是原始的GRPO。通过新旧答案的文字tokens的softmax函数生成的概率作为比率来间接影响latent的生成。

奖励设计：

```
R = σ_f · R_format + σ_c · R_correct

R_correct = 1, 若最终答案正确
          = 0, 否则

R_format = 1, 若包含 <think>...</think> 且答案写成 \boxed{}
          = 0, 否则

σ_f = 0.1
σ_c = 0.9
```

实现上：
- 对文本 token，显式优化其 categorical action probability；
- 对 latent visual token，不作为离散动作显式优化；
- 文本生成依赖连续 latent，因此奖励带来的梯度可以穿过 latent；
- latent token 上的 KL divergence 被省略，避免对连续表示施加额外分布约束。

> **作者的取舍**: RL 的目标不是让 latent 模仿某个分布，而是让已经 grounding 过的 latent 在最终任务奖励下继续微调。这个设计保留了 Stage 2 的灵活性，但也意味着 latent 策略本身缺少显式概率约束。



数据配置如下：

| 任务                    | SFT 样本/轨迹 | RL 样本 | 测试样本 |
| --------------------- | --------: | ----: | ---: |
| VSP Spatial Reasoning |     3,000 | 2,000 |  400 |
| VSP Spatial Planning  |     3,000 | 2,000 |  400 |
| BLINK-Jigsaw          |     1,000 | 2,000 |  150 |
| SAT                   |     1,000 | 2,000 |  500 |
| COMT Geometry         |       820 |     - |  200 |

效率上，以 VSP Spatial Reasoning 为例：

| 训练方式 | 单张 H100 时间 |
| --- | ---: |
| Stage 1 | 约 3.5 h |
| Stage 2 | 约 7.2 h |
| text-only CoT SFT | 约 5.5 h |

### 整体方法 motivation 小结

Mirage 的方法链可以概括为：==先造视觉锚，再学内部意象，最后按任务奖励放松==。helper image 把“应有视觉状态”外化，average pooling 把它变成少量紧凑目标；Stage 1 用 cosine loss 让隐藏状态进入视觉流形；Stage 2 断开显式视觉监督，让文本 CE 的梯度把 latent 从图像重建目标推向答案生成目标；GRPO 再利用可验证奖励优化整条图文交错轨迹。相比显式图像生成，这条路线把视觉推理限制在一个很小的连续空间里，更接近作者所说的人类 mental imagery。

---

## 4. 实验

### 4.1 主要设置

论文评估四类空间推理能力：

| 基准                         | 测什么                       |
| -------------------------- | ------------------------- |
| VSP Spatial Reasoning      | 给定地图和动作序列，判断最终状态（做选择题）    |
| VSP Spatial Planning       | 在网格地图中规划到达目标的动作序列         |
| BLINK-Jigsaw               | 从候选 patch 中选出能补全参考图像的缺失部分 |
| SAT Synthetic / Real       | GoalAim、ObjM 等静态与动态空间关系推理 |
| COMT Mathematical Geometry | 数学几何中的形式化空间推理             |
SAT的子集：`
1、GoalAim:合成图像给定当前视角和一个目标物体，判断自己应该往左还是往右转、大概转多少度才能面向目标ObjM合成图像
2、Object Movement:判断物体在两帧/动作后相对相机是变近、变远、更左、更右，还是没动
3、Avg.:合成图像Mirage 表里 `GoalAim` 和 `ObjM` 两个子任务的平均分
4、SAT Real:真实图像测动态空间推理从合成数据到真实图像的泛化能力，混合多个动态空间子任务



测试集示例：
1、VSP Spatial Reasoning
```
Question:
Given a FrozenLake map and action sequence: UP,
decide whether the agent safely reaches the gift.

Choices:
A. Action Success.
B. Action Failed: Falling into the Hole.
C. Action Failed: Agent Safe.

Answer:
A
```
2、VSP Spatial Planning
```
Question:
Given a fully observable grid map, devise the shortest safe action plan
from start to goal while avoiding holes.
Valid actions: L, R, U, D.

Map:
[
  [0, 0, 0, 0, 0],
  [-1, 0, -1, -1, -1],
  [0, 0, 0, 0, 0],
  [1, 0, 0, 0, 0],
  [2, -1, 0, -1, 0]
]

Answer:
\boxed{DOWN}
```
3、BLINK-Jigsaw
```
Question:
Given the first image with the lower-right corner missing,
which of the second or third image is the missing part?

Choices:
(A) the second image
(B) the third image

Answer:
(A) the second image
```
4、SAT Synthetic / Real
```
Question:
If I turn right by 33 degrees, will I be facing away from
the dark-frame red plaid blanket red near mark 2 in the image?

Choices:
yes
no

Answer:
no
```
5、COMT Mathematical Geometry
```
Question:
In △ABC, line BD bisects AC perpendicularly.
∠A is equal to 20°.
The degree measure of ∠CBD is ().

Choices:
A. 20°
B. 30°
C. 60°
D. 70°

Answer:
D. 70°
```
主要 baseline 包括 

无latent类：
zero-shot（原始 Qwen2.5-VL，不做任务微调）、
direct SFT（只用训练集的输入和最终答案微调，不用 CoT）
CoT SFT（用合成的文本推理链微调，无 latent visual token）
GRPO（不做 SFT ，直接 RL，无latent）
CoT SFT+GRPO（无latent）

Anole（**一个开源、自回归、原生多模态模型，用来生成图文交错内容**。使用同样多模态监督）
MVoT（生成动作 / 状态图像的统一模型路线，在cot中生成可视化的图片）

ours（direct）：有latent，但是没有cot的推理性文字，做了SFT不做RL
ours（cot）：有latent有完整的cot，做了SFT不做RL
+w/ GRPO : 完整版。
### 4.2 VSP 主结果

![[photo/Mirage/Pasted image 20260829015256.png]]


关键结论：
1. 相比 Direct SFT，Mirage Direct 在 Spatial Reasoning 上提升 **+0.03**，在 Spatial Planning 上提升 **+0.11**。
2. 相比 CoT SFT+GRPO，Mirage+GRPO 分别提升 **+0.02** 和 **+0.07**。
3. 显式图像 token 路线在同样 1,000 样本设置下明显失效：Anole Spatial Planning 仅 0.01，MVoT 仅 0.11。
4. Spatial Planning 中 Direct SFT 强于 CoT SFT，说明==某些感知/路径任务不一定受益于冗长文字推理==；但插入 latent visual token 后，Direct 与 CoT 两种形式都提升，说明瓶颈确实部分在视觉中介而非仅在语言解释。

### 4.3 COMT、Jigsaw、SAT 结果

| 方法         |         COMT |       Jigsaw | SAT Synthetic GoalAim | SAT Synthetic ObjM | SAT Synthetic Avg. |     SAT Real |
| ---------- | -----------: | -----------: | --------------------: | -----------------: | -----------------: | -----------: |
| Zero-Shot  |         0.63 |         0.58 |                  0.50 |               0.63 |               0.57 |         0.49 |
| Direct SFT |         0.71 |         0.87 |                  0.95 |               0.95 |               0.95 |         0.67 |
| CoT SFT    |         0.75 |         0.83 |                  0.97 |               0.90 |               0.94 |         0.66 |
| GRPO       |            - |         0.85 |                  0.85 |               0.80 |               0.83 |         0.71 |
| SFT + GRPO |            - |         0.86 |                  0.93 |               0.85 |               0.89 |         0.65 |
| **Mirage** | ==**0.77**== | ==**0.88**== |          ==**0.98**== |       ==**0.98**== |       ==**0.98**== | ==**0.72**== |

Mirage 在所有报告列上均为最高，但除相对 zero-shot 外，相对最强 SFT/RL baseline 的提升多为 0.01-0.05：COMT 比 CoT SFT 高 **+0.02**，Jigsaw 比 Direct SFT 高 **+0.01**，SAT Synthetic 比 Direct SFT / CoT SFT 高 **+0.03/+0.04**，SAT Real 比 GRPO 高 **+0.01**。这说明在其他任务上的优势更“稳”而不是大幅刷新。

### 4.4 两阶段消融

在 ==VSP Spatial Planning== 上：

| 方法           |  Level 3 |  Level 4 |  Level 5 |  Level 6 |     Avg. |
| ------------ | -------: | -------: | -------: | -------: | -------: |
| Mirage 完整两阶段 | ==0.75== | ==0.63== | ==0.53== | ==0.39== | ==0.58== |
| w/o Stage 1  |     0.69 |     0.58 |     0.46 |     0.36 |     0.52 |
| w/o Stage 2  |     0.38 |     0.19 |     0.16 |     0.09 |     0.21 |

解释：

- **去掉 Stage 1**：latent 缺少视觉 grounding，只靠文本损失自由演化，平均下降 **0.06**。
- **去掉 Stage 2**：latent 被迫匹配压缩图像特征，无法针对任务调整，平均大幅下降 **0.37**。
- 这说明 VLM 的视觉与文本子空间差异足够大，直接套用 LLM Coconut 式自由 latent 并不成立。

### 4.5 latent 数量 k 与损失权重 γ

VSP Spatial Reasoning 上的结果：

|   k |   γ |         Avg. |
| --: | --: | -----------: |
|   2 | 0.1 |         0.86 |
|   4 | 0.1 |     ==0.87== |
|   6 | 0.1 | ==**0.88**== |
|   8 | 0.1 |         0.75 |
|   4 | 0.5 |         0.84 |
|   4 | 1.0 |         0.83 |
γ是stage1 文本loss的系数。
两个观察：

1. `k=2~6` 都较稳，`k=6` 最好，说明少量 latent 足以承载任务相关视觉摘要。
2. `k=8` 掉到 0.75，较 `k=6` 下降 **0.13**。作者将其归因于自回归 latent 序列变长后的误差累积；这也暴露了 Mirage 串行 latent 生成的上限。

γ 变大时文本项相对权重更高、视觉对齐相对减弱，性能从 0.87 降到 0.83，说明第一阶段不能把视觉 grounding 稀释掉。

### 4.6 小模型泛化

基座换成 Qwen2.5-VL-3B 后：
![[photo/Mirage/Pasted image 20260829021225.png]]

3B 上的增益更大，尤其在 SAT Real 上达到 **0.64**，比最强 text-only/RL baseline 高约 **+0.10**。作者将其解读为：当基础模型容量较小时，显式图像生成或长文本推理更吃力，紧凑 latent visual cue 的收益相对更明显。

---

## 5. 局限性与未来方向

### 作者自承的不足

1. **Synthetic data quality**: 方法依赖生成的 interleaved trajectory 和 helper image；轨迹质量决定性能上限，附录也承认 prompt 生成的 thought 偶尔不理想。
2. **统一模型扩展未解决**: Mirage 在推理 VLM 的 latent space 内部操作；统一模型中图文 token 生成经过联合预训练，其 aligned feature space 是否能进一步帮助 latent reasoning 仍是开放问题。
3. **任务范围偏窄**: 实验主要集中在 spatial reasoning，尚未扩展到更广的多模态任务或纯文本任务。

### 作为专家，我认为还有这些盲点

#### (1) Helper image 使用了强 privileged information，构造高度任务定制

VSP 的红箭头路径直接来自 ground-truth action；Jigsaw 的 helper image 插入候选 patch；SAT 依赖文本生成目标视角。这些 helper image 不只是普通数据增强，而是把答案的关键空间状态显式外化。这样做能形成好的蒸馏目标，但也意味着==每个任务都需要手工设计视觉 oracle==。论文没有测试在没有 ground-truth path、没有候选拼图、没有可控视频生成器时，方法如何自动获得等价 helper image。

可验证实验：用随机路径、错误 patch、 shuffled helper image 或随机图像 embedding 替换目标，比较 Stage 1 收敛和最终性能，才能量化视觉目标本身的信息贡献。

#### (2) Average pooling 的目标过粗，可能丢失空间结构

论文将 n 个 patch feature 平均池化为 k 个向量。对 Jigsaw 这类依赖局部连续性的任务，平均池化可能抹掉位置、边缘和局部轮廓。性能提升说明该目标有效，但并不说明 k 个向量保留了完整空间信息；模型可能主要学到了全局语义或答案相关捷径。

可验证实验：比较 average pooling、attention pooling、区域化 pooling、多尺度 patch pooling，以及对 latent 做 spatial probing / retrieval。如果 spatial probing 无法恢复目标位置或边缘属性，那么“mental imagery”的解释就要打折扣。

#### (3) t-SNE 是描述性证据，不足以证明视觉因果性

Figure 7 显示 latent 靠近 visual cluster，但 t-SNE 的邻域关系受 perplexity、采样规模和尺度影响。文中每个数据集只采 100 个样本，且没有量化距离分布、cross-validated probing accuracy 或 causal intervention。latent “靠近视觉簇”不等于“编码了正确的空间关系”。

可验证实验：训练线性探针预测 helper image 的路径方向、patch 边缘一致性或视角变化；再做 latent perturbation，观察相应空间判断是否按预期改变。

#### (4) RL 部分对连续 latent 的处理缺少直接消融

论文说文本 token 被显式优化，latent token 通过梯度传递，并省略 latent KL。但缺少几个关键对照：
- detach latent，阻断梯度；
- 保留 latent KL；
- 将 latent 作为显式连续动作优化；
- 比较 RL 前后 latent-to-visual 距离变化。

因此，GRPO 的收益来自“更好的文本策略”还是“更好的 latent 视觉先验”并不完全清楚。

#### (5) 统计稳健性和跨任务迁移未充分评估

每类 SFT 数据只有 820–1,000 个原始样本，测试集也较小，例如 Jigsaw 150、COMT 200。论文固定 seed=42，但没有报告多 seed 方差或置信区间，也没有展示在某个任务上训练后迁移到其他空间任务的能力。对于 0.01–0.03 级别的差距，需要更强统计支持。

### 对它的启发

这篇论文最有价值的不是平均池化本身，而是==监督目标的分阶段切换==：先用外部视觉状态定义 latent 的语义，再放开直接匹配，让任务目标塑造内部表示。这个思想可以延伸为：

1. 用可执行环境的未来状态、目标图像或规划轨迹作为视觉蒸馏目标；
2. 在 Stage 2 加入轻量探针，防止 latent 漂移出视觉流形；
3. 把 hard image alignment 改成软约束或对比约束，兼顾视觉 grounding 与探索能力；
4. 对不同空间关系学习多个专用 latent slot，而不是统一 average pooling。

>
> **精读备注**: 和同目录的 DeepLatent、CoLVR 放在一起看，Mirage 是 latent visual reasoning 中的一个早期简洁基线：它证明“少量连续视觉 token 可以替代显式中间图像”，但也暴露了 AR latent 的同质化、平均池化过粗和硬对齐限制。DeepLatent 之后转向并行 latent grid 并让每个 latent 直接锚定原始图像特征；CoLVR 则进一步批评 hard alignment 导致潜在空间坍塌，用 SFT/RL 两阶段的对比目标增强探索。Mirage 的核心位置在于提出“grounding-then-relaxation”的训练逻辑，为后续更复杂的 latent visual reasoning 方法提供了出发点。
>
