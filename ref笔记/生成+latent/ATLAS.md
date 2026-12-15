 # ATLAS: Think, Plan, Paint — Layout-Aware Reasoning for Controllable Image Generation
 
 >
> **论文信息**
> - **标题**: Think, Plan, Paint: Layout-Aware Reasoning for Controllable Image Generation in Unified Models
> - **作者**: Junhao Liu\*, Jian-Wei Zhang, Tao Huang, Miles Yang, Zhao Zhong†, Liefeng Bo
> - **机构**: 北京大学计算机学院 / 腾讯混元（Hunyuan, Tencent）
> - **发表时间**: 2026 年，arXiv:2602.07461v1 [cs.CV]
> - **基座模型**: ==BAGEL (7B)== 与 ==HunyuanImage 3.0 (80B)==——均为 Transfusion-style 统一 MLLM（自回归 Transformer 处理文本/布局 token，扩散解码器生成连续图像 latent）
> - **任务**: 用"Think, Plan, Paint"三阶段范式（显式空间推理链 → layout 规划 → 条件图像生成），提升统一 MLLM 在复杂空间指令下的可控图像生成；同一 layout 接口统一支持编辑与理解。
> - **与「研究方向：reasoning for generation」相关性**: 高。它是 ==显式（explicit）推理== 路线在 layout-based 生成中的标杆工作，与同文件夹 LatentMorph（隐式/latent reasoning）和 Thinking Pixel（递归 latent 推理）形成"显式 vs 隐式推理增强生成"的直接对比。
 
 ---
 
## 1. 问题与背景
 
 ### 痛点：现有可控图像生成的三类缺陷
 
 作者从"layout 作为中间表示"和"统一 MLLM"两条线索出发，梳理出现有方案的三层缺陷：
 
 #### (1) Pipeline 方案：规划与生成割裂
 
 用外部 LLM 推断 layout 再喂给下游生成器（代表：LayoutGPT、LayerCraft）。==规划与视觉感知隔离在两个模型中，文本推理阶段无法看到图像特征==，导致误差级联传播。
 
 #### (2) Adapter 方案：被动注入、无规划能力
 
 将==空间条件==（depth map、canny edge、bounding box）通过 adapter 注入冻结的扩散模型（代表：ControlNet、GLIGEN、BoxDiff、T2I-Adapter）。本质上是被动的，==需要用户预先定义 layout==，模型本身无法从文本"自主规划"。
 
 #### (3) 已有统一方案（PlanGen）：缺显式推理、layout 仅作控制信号
 
 PlanGen 在单一模型内整合规划与生成，但仍有两个硬伤：
 - **规划是直接映射**：从 prompt 直接预测坐标，==没有显式推理来分解对象、计数、空间关系，复杂指令下布局不完整或不一致==。
 - **layout 仅作辅助控制信号**：而==非贯穿规划/生成/编辑/理解的共享空间表示==。
 
 > 论文的核心论点：==layout== 不应只是"控制信号"，而应成为==跨模态桥梁（cross-modal bridge）==——用文本模态的推理能力去结构化视觉模态，让显式的 layout 表示充当生成过程的一扇"透明窗口"，将黑箱工作流转为可解释、可编辑的流程。
 
 ### 核心假设
 
 > 如果在统一 MLLM 中引入"Think → Plan → Paint"的显式三阶段范式——先用文本推理链分解空间语义，再用 Shared Positional Tokens 将推理结果落地为精确 layout，最后以 layout 为条件做扩散去噪生成——就能让模型系统性地处理复杂空间指令（计数、属性绑定、相对位置），同时让 layout 成为贯穿生成/编辑/理解的统一接口。
 
 ### 训练来源
 
 - **基座**：两个预训练好的统一 MLLM——==BAGEL (7B)== 和 ==HunyuanImage 3.0 (80B)==，均为 Transfusion-style 架构（AR Transformer + diffusion decoder）。本文是==后训练（post-training / instruction tuning）==，不引入新预训练。
 - **训练数据**：==500 万样本==混合集，包含四种格式：
   - Think-Plan-Paint 四元组 (T, R, L, I_tgt)：学复杂空间推理（数据由 Qwen3-VL-235B-A22B 辅助构造，人工抽检：500 条布局标注 ==95.3%== 准确率，200 条推理链 ==93.5%== 准确率）
   - Layout-Only (T, L, I_tgt)：标准 grounded generation
   - Image-Only (T, I_tgt)：大规模文图对，维持通用生成质量
   - 多模态理解 (I, T, L) + 图像编辑 (I_src, T, L, I_tgt) 数据
 - **硬件**：256 × GPU（每卡 96GB），规模相当大。
 
 ---
 
## 2. 概览和贡献
 
 ### 一句话定位
 
 **ATLAS 是一个把"Think, Plan, Paint"显式推理范式嵌入统一 MLLM 的框架**：模型先像人一样"想"（Layout-Aware CoT 推理空间约束），再"规划"（用 Shared Positional Tokens 生成 label-box 布局序列），最后"画"（以 prompt+推理+布局为条件做扩散去噪生成），并额外用 RL 对齐生成与布局，让 layout 成为贯穿生成、编辑、理解的统一空间接口。
 
 ### 核心贡献 (Key Contributions)
 
 > **贡献一：显式"Think, Plan, Paint"范式——首次在统一 MLLM 中引入 ==layout-aware 显式推理链==**==
> 前人（PlanGen）把 layout 生成当作文本→坐标的直接映射，没有显式推理；ATLAS 先做 Layout-Aware Chain-of-Thought (CoT) 分解对象语义和空间约束，再据此规划布局。将 layout 从"控制信号"升级为跨模态桥梁。
>
> *创新点*：把"先推理再规划"的显式过程嵌入统一模型内部，而非外挂 LLM，避免 pipeline 方案的误差传播。
 
 > **贡献二：Shared Positional Tokens——==统一的空间词表==，打通四类任务**
> 前人各任务用不同的空间表示格式（生成用 box、编辑用 mask、理解用坐标文本）；ATLAS 引入2000 个专用坐标 token（1000 个 x 轴 + 1000 个 y 轴），使同一个 label-box 格式同时服务于生成、编辑、理解三个阶段，建立统一空间词表。
>
> *创新点*：==将连续坐标"token 化"为离散语言 token==，让空间位置成为模型词汇表中的一等公民（first-class vocabulary），而非用文本拼数字。
 
 > **贡献三：==RL-based Layout Alignment==（Flow-GRPO）——对齐 Paint 与 Plan**
> 前人布局生成与图像生成之间没有显式反馈闭环；ATLAS 用Flow-GRPO对 Paint 阶段做强化学习微调，用 5 个加权 ==reward==（位置 IoU-F1、语义对齐、区域计数、负区域抑制、图像质量）让生成物体忠实落入规划框内。
>
> *创新点*：将 GRPO 思路从离散 token 扩展到 flow matching / diffusion 生成，实现"布局约束→生成结果"的闭环对齐。
 
 > **贡献四：7B/80B 双规模验证 + 自建 ATLAS-Reasoning 基准**
> 在两个不同 backbone、两个参数量级上验证可扩展性；引入 ATLAS-Reasoning 基准（500 条需多步推理的复杂 prompt），填补了"复杂空间推理生成"评测的空白。80B 达到接近 GPT-Image-1 / NanoBananaPro 的水平。
 
 ---
 
## 3. 模型方法
 
### 3.1 统一架构：Transfusion-style MLLM + Shared Positional Tokens
 
 ATLAS 建在两个统一 MLLM 上。两者的共同特点是 Transfusion-style 架构：文本/布局/推理 token 走自回归（next-token prediction），图像走连续 latent 的扩散去噪（diffusion），两类损失联合训练。
 
 **Shared Positional Tokens**（核心创新之一）：
 
 ```
 V_pos = V_x ∪ V_y
 V_x = {<pos_x_0>, ..., <pos_x_999>}    # 1000 个 x 轴坐标 token
 V_y = {<pos_y_0>, ..., <pos_y_999>}    # 1000 个 y 轴坐标 token
 
 # 量化函数：将归一化坐标 u ∈ [0,1] 映射到 1000 个离散索引
 q(u) = min(⌊1000u⌋, 999)
 
 # 一个 bounding box b_i = (x1, y1, x2, y2) 表示为 4 个坐标 token：
 box → τ_x(q(x1)), τ_y(q(y1)), τ_x(q(x2)), τ_y(q(y2))
 
 # 示例：<pos_x_267><pos_y_75><pos_x_665><pos_y_999>
 ```
 
 每个物体表示为 label-box 对 (c_i, b_i)：先写语义标签 c_i，再跟 4 个坐标 token。==这 2000 个新 token 被加入模型词表（这样就可以将位置信息加入到词表中来在语义空间解决位置信息的问题）==，贯穿 Think / Plan / Paint / 编辑 / 理解全程。
 
 > **设计动机**：前人用纯文本数字表示坐标（如 "x=0.27, y=0.07"），模型需要从字符级别"学习"数字的数值含义，且不同任务格式割裂；==专用坐标 token 让空间位置成为语言词表中的原生概念==，模型可以在 CoT 推理时直接引用坐标（如"牛在左下角 <pos_x_267><pos_y_75>..."），同时统一了生成与理解的输入输出格式。
 
### 3.2 推理：

3.2.1Think 阶段：Layout-Aware Chain-of-Thought
 
 在生成任何布局之前，ATLAS 先启动 Think 过程：
 
 - ==分解场景实体==：识别 prompt 中显式或隐含提及的对象
 - ==推断隐含空间约束==：从对象语义推导相对大小（如"大象比狗大"），从对象间关系推导位置
 - ==纳入视觉先验==：利用 Shared Positional Tokens 在推理链中直接引用空间坐标
 
 生成的推理链 R 是一段结构化的 CoT 文本，例如：
 ```
 First, Identify Key Objects and Their Roles.
   The primary subject is the cow ...
 Second, Reason About Relative Size from Object Semantics. ...
 Then, Reason About Relative Position from Inter-Object Relations. ...
 In summary, I should put a black and white cow, at ...
 ```
 
 > **motivation**：直接从 prompt 预测坐标（PlanGen 做法）在复杂指令下会遗漏对象或搞错计数——因为没有"推理"这个中间步骤来检查逻辑一致性。Think 阶段让模型像人一样先想清楚"放什么、放几个、怎么排"，再落到具体坐标。
 
3.2.2 Plan 阶段：Grounded Layout Generation
 
 以推理链 R 为条件，模型生成布局序列：
 
 ```
 L = {(c_i, b_i)}_{i=1}^{n}
 
 # 每个 (c_i, b_i) 遵循 Shared Positional Tokens 的 label-box 格式
 # 例如：a cow <pos_x_100><pos_y_200><pos_x_400><pos_y_600>
 #       a dog <pos_x_700><pos_y_150><pos_x_900><pos_y_500>
 ```
 
 不是从 prompt 直接预测坐标，而是==基于前序推理决定哪些物体该被 ground、它们的框应如何满足推理出的空间关系、计数和属性==。
 
 > **关键设计**：生成的 layout L 是一个==可检查、可编辑的可执行场景计划（executable scene plan）==——用户可以直接修改坐标或增删对象，模型据此重新生成，而非依赖"位置惯性"。这为 RQ3 的 Layout Shift Test 和编辑功能奠定基础。
 
3.2.3 Paint 阶段：Conditioned Image Synthesis + RL Alignment
 
 **基础生成**：backbone 以完整前序序列（prompt T + 推理 R + 布局 L）为条件，从随机 latent noise 出发做扩散去噪，生成图像 I。


### 3.3 SFT 训练（监督微调）

#### 3.3.1 ==训练数据构造==：四元组 (T, R, L, I_tgt) 的来源

SFT 数据的核心是让模型学会"看到 prompt → 输出推理链 R → 输出布局 L → 生成目标图像 I_tgt"这整条链。每一条训练样本是一个四元组，其中各组件的构造方法不同：

**① I_tgt（目标图像）：来自公开图文数据集**

直接采用已有的文图配对数据（以及专门收集的复杂空间指令数据），这部分是现成的原料。

**② L（布局）：Qwen3-VL-235B 自动标注，只标 prompt 相关物体**

用 ==Qwen3-VL-235B== 同时看文本 T 和图像 I_tgt：

```
输入: prompt T + 目标图 I_tgt
输出: 只标注 prompt 中"要求或暗示"的物体 bounding box

示例:
  prompt: "画一头牛"
  图中实际有: 牛、草地、树、围栏、天空
  L 只标: a cow <pos_x_50><pos_y_100><pos_x_380><pos_y_750>

  草地、树、围栏不进 L（prompt 没要求它们的具体位置）
```

**③ R（推理链）：Qwen3-VL 反向合成"解题过程"**

==不是让模型从 T 正向推出 R，而是先知道答案 L，再让 Qwen3-VL 写出"从 T 推到 L 的中间步骤"。==

```
Qwen3-VL 看到的:
  T = "牛在左边，狗在右边"
  L = 牛的框在左边，狗的框在右边

Qwen3-VL 要写的 R:
  "这个 prompt 提到了两只动物。
   牛应该在左边，因为 'on the left' 直接指定了位置。
   狗在右边。
   牛通常比狗大，所以牛的框应该更大更宽..."
```

**④ 质检过滤：两道防线**

- **第一道（LLM 自动过滤）**：用另一个 LLM 检查每条 R：
  - R 的结论和 L 一致吗？（R 说"猫在左边"但 L 里猫在右边 → 扔掉）
  - 推理过程有逻辑错误吗？（有 → 扔掉）
- **第二道（人工抽检）**：2 位作者人工检查：
  - 500 条布局标注 → ==95.3%== 准确
  - 200 条推理链 → ==93.5%== 准确

**⑤ ==四种数据格式混合（防止过度依赖完整管线）**==

| 数据类型               | 格式                   | 用途                      |
| ------------------ | -------------------- | ----------------------- |
| ① Think-Plan-Paint | (T, R, L, I_tgt)     | 学复杂空间推理（主力）             |
| ② Layout-Only      | (T, L, I_tgt)        | 学"不推理直接出布局"（简单场景不用长篇推理） |
| ③ Image-Only       | (T, I_tgt)           | 维持通用文生图能力（不被空间推理带偏）     |
| ④ 编辑 + 理解          | (I_src, T, L, I_tgt) | 学图像编辑和多模态理解             |

==混合原因==：如果只有①，模型对每个 prompt 都生成长推理链，简单任务也过度思考；如果缺③，通用生成能力退化；缺④，编辑/理解场景不会用布局 token。消融显示去掉 MMU 数据后全维度大幅掉分。

个人认为这种格式混合的训练对模型的SFT训练来说效果可能并没有那么的好，测试的时候仍然是走完所有的管线，全部都按照T到R到L来进行promote的提升。

#### 3.3.2 训练时的序列结构

纯文生图的序列：

```
[T 的 token] [R 的推理 token] [L 的布局 token] [<boi>] [z₁ z₂ ... z_N]
 原始prompt    Think输出          Plan输出       开始标记   图像latent
 ─────────── 自回归生成 ───────────→          ── 扩散去噪 ──→
```

图像编辑任务的序列：

```
[I_src latent] [T 的 token] [R] [L] [<boi>] [z₁ ... z_N]
 先看原图        再读指令     推理怎么改          生成新图
```

I_src 在纯文生图时==为空==，序列里没有它的 token。

#### 3.3.3 联合优化目标（Loss 详解）

```
L_total = L_txt(R, L | T, I_src) + λ · L_diff(I_tgt | T, R, L, I_src)
```

**L_txt（文字损失）：标准 NTP（next token prediction），作用于推理和布局 token**

```
对于 R 中的每个 token r_i：
  L_txt += −log P(r_i | T, r₁, ..., r_{i−1})

对于 L 中的每个 token l_j：
  L_txt += −log P(l_j | T, R, l₁, ..., l_{j−1})
```

==含义==：模型学的是"看到 T 之后，第一个推理词应该输出什么、第二个是什么、...、然后布局的第一个坐标 token 是什么..."。和训练一个普通 LLM 写作文完全一样，只是"作文"的结构被固定为"先分析、再出坐标"。

**==L_diff（扩散损失）==：velocity prediction ==MSE==，作用于图像 latent**

==也就是对于每一步去噪过程中的latent去和一步一步加了噪声的原始图像做MSE的对齐。==

```
训练时:
  1. 把目标图 I_tgt 送进 VAE encoder → 干净 latent z₀
  2. 随机采噪声强度 t 和噪声向量 ε
     z_t = α_t · z₀ + (1 − α_t) · ε
  3. 把 [T, R, L, z_t] 整体喂进 Transformer
     → 图像位置输出预测 v̂
  4. L_diff = || v̂ − v_true ||²
     (v_true 是 ground truth velocity，从 z₀ 和 ε 可算出)
```

==含义==：模型学"给定前序文字条件（T+R+L）和一个带噪的 latent，预测去噪方向"。

**λ 的作用**

λ 平衡文字 loss 和图像 loss 的相对权重。λ 太大 → 模型只顾学画画，推理退化；λ 太小 → 推理很强但画画退化。论文==沿用基座模型预训练时的设定==（说明这个值已在 BAGEL（λ=4） / HunyuanImage 3.0 预训练中被调好）。

#### 3.3.5 哪些参数被训练

| 参数                                          | 训不训    | 原因                        |
| ------------------------------------------- | ------ | ------------------------- |
| Transformer 主干（attention + FFN + LayerNorm） | 训练     | 要学会新的推理-规划-生成流程           |
| 文字 token embedding 层（含 2000 新坐标 token）      | 训练     | 新坐标 token 初始随机，需要从头学      |
| 图像 latent 输入/输出投影层                          | 训练     | 需要学会在新条件（T+R+L）下处理 latent |
| timestep embedding                          | 训练     | 需要适应新的条件组合                |
| VAE encoder                                 | ==冻结== | 只在训练时用来编码输入图像，与空间推理无关     |
| VAE decoder                                 | ==冻结== | 已充分预训练，负责 latent→像素，不需要改  |

ATLAS 是==全参数微调（full fine-tuning）==，不是 LoRA。500 万样本上完整更新所有可训练参数。

### 3.4 RL 训练（Flow-GRPO 布局对齐）

#### 3.4.1 Flow-GRPO 的基本原理

==flowgrpo的比率：==

==旧模型输出预测: μ_old = Transformer(z_t)== 
==在μ_old上面加入高斯噪声生成动作a（实际上就是生成图像一步一步去噪过程中的latent，每一张图像就是将前面n步的latent（动作）进行相乘形成该张图片最终的比率），加高斯噪声的目的是让模型能够让 RL 有“探索”能力，起始噪声只提供起点多样性，动作噪声让同一起点也能尝试不同去噪路径。==
==然后对于新旧策略的值作为高斯中心，让生成的动作a去μ_old和μ_new上面分别采样，他们的比值作为比率。==

Flow-GRPO 是把 GRPO（Group Relative Policy Optimization）从离散 token 扩展到 flow matching / diffusion 生成的版本。核心流程：

```
1. 取一个条件 (T, R, L) 或 (T, L)

2. 用当前策略（模型）采样一组 G=16 张图像:
   I₁, I₂, ..., I₁₆  ← 每张从不同随机噪声出发生成

3. 对每张图算 5 个 reward 的加权和:
   r(Iⱼ) = w_pos·r_pos + w_sem·r_sem + w_cnt·r_cnt
         + w_neg·r_neg + w_qua·r_qua

4. 组内归一化算 advantage:
   Aⱼ = (r(Iⱼ) − mean) / std
   → reward 高于组均值的图获得正 advantage（被鼓励）
   → reward 低于组均值的图获得负 advantage（被抑制）

5. 用 policy gradient 更新模型:
   高 advantage 的生成轨迹 → 增大概率
   低 advantage 的生成轨迹 → 减小概率

6. 加 KL 惩罚防止偏离 SFT 模型太远:
   Loss = −A·log π + 0.01 · KL(π ‖ π_SFT)
```

==Group-relative 的优势==：不需要训练一个额外的 value network（critic），直接用组内相对排名作为 advantage，训练更稳定。

该模型会每次rollout16次。
#### 3.4.2 五个 Reward 的详细定义

**① r_pos（布局位置 reward）：物体是否在规划框内**

```
流程:
  1. 用检测器（文章中并没有说用哪个检测器）从生成图 I 中提取物体框
  2. 将检测到的框与输入布局 L 中的框做匹配
     (按语义标签 + 空间重叠 IoU 匹配)
  3. 算 IoU-based F1:

     r_pos = 2 · Precision · Recall / (Precision + Recall + ε)

  Precision = 正确匹配的检测框数 / 检测到的总框数
  Recall    = 正确匹配的规划框数 / 规划的总框数
```

==直觉==：Plan 说牛在框 A、狗在框 B → 生成后检测器找到的牛框和 A 的 IoU 高、狗框和 B 的 IoU 高 → r_pos 高。如果牛跑到了狗的位置 → r_pos 低。

**② r_sem（语义对齐 reward）：图像整体是否贴题**

```
r_sem = σ(τ · cos(E_text(T), E_image(I)))

E_text, E_image = CLIP 的文本/图像编码器（CLIP会把图像压缩至文本的语义空间中来，因此可以直接对比文本和图像的余弦相似度）
cos(·)          = 余弦相似度
σ(·)            = sigmoid，压到 (0,1) 范围
τ               = 温度参数
```

==直觉==：用 CLIP 判断生成的图和 prompt 在语义上像不像。防止 RL 只顾物体位置而忽略了整体画面质量。

**③ r_cnt（区域计数 reward）：每个区域的物体数量是否正确**

```
布局 L 有 N 个区域（框），第 j 个区域期望有 c_j 个目标物体，
检测器在该区域实际检测到 ĉ_j 个:

r_cnt = (1/N) · Σⱼ max(0, 1 − |ĉ_j − c_j| / max(c_j, 1))

示例:
  区域 1 期望 2 只猫，检测到 2 只 → 贡献 = 1
  区域 2 期望 3 个苹果，检测到 2 个 → 贡献 = 1 − 1/3 = 0.67
  区域 3 期望 1 只狗，检测到 0 只 → 贡献 = 0
  r_cnt = (1 + 0.67 + 0) / 3 = 0.56
```

==直觉==：专治"数错"的问题。如果 Plan 说 6 只苹果、模型画了 5 只，r_cnt 直接扣分。

**④ r_neg（负区域 reward）：不该出现物体的地方有没有多出来的东西**

```
r_neg = 1 − N_unmatched / max(N_pred, 1)

N_unmatched = 没有被匹配到 L 中任何规划框的目标物体数
N_pred      = 检测器找到的总目标物体数
```
检测器会识别所有的目标物体。
==直觉==：惩罚"幽灵物体"。如果 Plan 只列了牛和狗，但生成的图里多了一只猫 → 这只猫是 unmatched → r_neg 下降。

**⑤ r_qua（图像质量 reward）：画面好不好看**

```
r_qua = σ(s_quality(I))

s_quality(I) = 图像偏好模型（文章中没有提到用的具体是哪个模型）的打分
σ(·)         = sigmoid 归一化
```

==直觉==：防止 RL 为了追求布局精确而牺牲画面质量（比如把物体硬贴到框里但构图很丑）。

#### 3.4.3 RL 训练流程

```
SFT 模型（已学会 Think-Plan-Paint）
        ↓
┌── RL 迭代循环 ──────────────────────────┐
│                                         │
│  1. 从训练集采样条件 (T, R, L)           │
│                                         │
│  2. 用当前模型生成 G=16 张图像            │
│     (每张从不同随机噪声出发)              │
│                                         │
│  3. 用检测器/CLIP/质量模型对每张图         │
│     算 5 个 reward 的加权和               │
│                                         │
│  4. 组内归一化 → advantage               │
│                                         │
│  5. Policy gradient 更新模型参数          │
│     (只更新图像生成相关的梯度)            │
│                                         │
│  6. KL 惩罚防止过度偏离 SFT 模型          │
│                                         │
└── 重复直到收敛 ──────────────────────────┘
        ↓
最终 ATLAS 模型
```

==RL 只精炼 Paint 阶段==（Think 和 Plan 的文字生成在 RL 期间不再更新），因为在 inference 时 Think/Plan 已经给出了固定的条件，RL 的目标是让"给定条件后的图像生成"更忠实。



#### 3.4.4 RL 超参数

| 参数             | 值             | 含义                         |
| -------------- | ------------- | -------------------------- |
| 算法             | ==Flow-GRPO== | GRPO 扩展到 flow matching 的版本 |
| 学习率            | 1e-6          | 远小于 SFT（2.5e-5），防止破坏已有能力   |
| Group size (G) | ==16==        | 每个条件采 ==16 张图做组内比较==       |
| Clip range     | 0.2           | PPO-style 裁剪，限制单步更新幅度      |
| KL coefficient | 0.01          | 惩罚偏离 SFT 模型的程度             |

==消融中 RL 的贡献==：去掉 RL 后 Spatial 仅从 86.01 降到 85.83（−0.18），Numeracy 从 83.41 降到 80.83（−2.58）。==RL 的边际收益相对有限==，但在计数维度有可测量的提升，且经统计检验（α=0.01）确认改进显著。

### 3.5 整体方法 motivation 小结

> 作者的逻辑链是——① layout 不只是控制信号而是跨模态桥梁 → ② 但直接 prompt→坐标缺推理，复杂指令出错 → ③ 引入 Think 做 CoT 分解 → ④ 用 Shared Positional Tokens 让坐标成为原生语言概念，统一生成/编辑/理解 → ⑤ 先 SFT 让模型学会完整流程 → ⑥ 再 Flow-GRPO 闭环对齐布局与生成。每步设计都在回应前人的具体缺陷。

### 关键训练参数汇总

| 参数 | ATLAS-7B | ATLAS-80B |
|---|---|---|
| 基座 | BAGEL | HunyuanImage 3.0 |
| SFT 训练样本 | 5M | 5M |
| SFT Batch size | 256 | 1536 |
| SFT 学习率 | 2.5e-5 | 1e-4 |
| RL 学习率 | 1e-6 | 1e-6 |
| RL group size | 16 | 16 |
| RL clip range | 0.2 | 0.2 |
| RL KL coef | 0.01 | 0.01 |
| 硬件 | 256 × GPU (96GB) | 256 × GPU (96GB) |
### 3.6 训练数据
![[photo/ATLAS/Pasted image 20260830021943.png]]
可能是因为这篇文章比较新，文章作者没有详细描述数据集的来源，之说了用了==500 万混合样本。。。==
 
## 4. 实验
 
### 4.1 主结果：T2I-CompBench + ATLAS-Reasoning（Table 1）
#### 模型介绍：
#### 通用文生图模型：
1、SDXL：传统潜空间扩散模型，U-Net 去噪，双文本编码器（CLIP + OpenCLIP）。它内部没有语言模型，不理解“推理”，全靠文本嵌入对齐。放在表里代表“上一代扩散基线”。
2、SD3.5：把 U-Net 换成 **MM-DiT**（多模态 Diffusion Transformer），训练方式改成**整流流匹配**，文本侧用双 CLIP + T5。架构上已经和现代 MLLM 的 DiT 很接近，但仍然是纯生成模型，没有显式规划。
3、FLUX.2-Dev：当前最强的闭源/商用扩散模型之一，流匹配 Transformer 路线，文本渲染和指令遵循都很强。它是“天花板参照物”，ATLAS-80B 在 T2I-CompBench 上和它基本一个水平。
4、NanoBananaPro（闭源）
5、GPT-Image-1（闭源）
6、show-O2：一个 Transformer 同时做多模态理解和生成，文本走自回归、图像潜变量走扩散式生成，支持文/图/视频。它在表里的作用是代表“统一模型里没有显式布局推理”的路线。

#### 布局类方法：
LayoutGPT、GenArtist：
外挂一个 LLM 规划布局，再交给下游生成器画。问题是**规划和视觉感知是割裂的**：LLM 没看过像素，凭语言先验瞎写坐标，错了没法靠训练修正，误差逐级传播。
#### 布局类统一mllm：
PlanGen：核心是把“空间理解”和“空间生成”统一到布局这个中间表示上，一个模型先生成框再生成图，用交错生成把两者连起来。**它和 ATLAS 的差距就在“Think”**：PlanGen 是 prompt 直接翻译成布局，ATLAS 是 prompt → 推理链 R（拆物体、数数量、推空间约束）→ 布局 L → 图。
ATLAS-7B
ATLAS-80B

#### 数据介绍：
1、T2I-compbench

| 维度             | 测什么         | 典型样例                                                    |
| -------------- | ----------- | ------------------------------------------------------- |
| Color 颜色绑定     | 颜色是否绑对到指定物体 | "a white car and a red motorcycle"（别把红白搞混）              |
| Shape 形状绑定     | 几何属性是否绑对    | "a square suitcase and a round clock"                   |
| Texture 材质绑定   | 材质是否绑对      | "a wooden table and a glass cup"                        |
| Spatial 空间关系   | 物体相对位置      | "a book on top of a table"、"a dog to the left of a cat" |
| Non-Spa. 非空间关系 | 动作、部分-整体、交互 | "a man riding a horse"、"a man wearing a hat"            |
| Numeracy 数数    | 物体数量        | "three dogs and two cats"（数量不能错）                        |
每个维度标准配置约 1000 条 prompt。评估方式论文附录 E 写得很细：==用 Qwen3-VL-235B 当裁判==，按维度用不同打分模板。属性绑定是 1–4 分（物体是否存在 + 属性对不对），空间/非空间/数数是 1–5 分（逐条判断约束是否满足）。这个基准的**目的**是证明 ATLAS 加了布局推理之后，“常规组合能力”没有丢，还能打平专用生成模型。

2、ATLAS-Reasoning 

这是作者自己构造的难题集，有大约500条数据。专门测**多步推理**：一条 prompt 里同时纠缠“计数 + 属性 + 链式空间关系”，必须先想清楚才能画对。论文里给的样例都很有代表性：

- “街上有六个苹果，**只有两个**是绿的”：先推理出 6 个物体、4 非绿 + 2 绿的属性分配，再规划摆放。
- “野餐桌在中间，包在左边，冷藏箱在右边，杯子在桌子**下方**”：多个参照系并存。
- “五个橘子俯视摆放，左边竖排两个，右边竖排三个”：计数 + 布局拓扑（论文 Figure 5）。
- “猫骑车，鸟站在猫背上，蝴蝶在鸟的**右边**”：空间链式叠加。
- 最难的一类：“羊群聚在一起，狗在羊群右边，小羊在狗和羊群**之间**且更靠近羊，饲料桶在羊群**前方**”——相对距离 + 三元关系。

**目的**：T2I-CompBench 的约束大多是“一句话一个约束”，而这里必须串联推理。

![[photo/ATLAS/Pasted image 20260830025412.png]]

 **关键解读**：
 
 - 相对基座 ==BAGEL → ATLAS-7B==：Spatial +7.68、Numeracy +12.58、ATLAS-Reasoning Spatial +20.3。空间与计数维度涨幅最大，正是 Think+Plan 的目标。
 - ==相对 PlanGen==（唯一已有 layout-based 统一 MLLM）：ATLAS-7B 六维平均 +56.59%，ATLAS-Reasoning Spatial 从 25.43 跃至 72.31（+184%）。论文称两个规模平均 +65.31%。
 - ==ATLAS-80B Spatial 99.17 几乎满分（证明了layout的创新方法有用）==，超越 GPT-Image-1（94.17）、接近 NanoBananaPro（98.53）。
 - 注意 BAGEL(Think) 在 Color/Shape/Numeracy 上反而低于 BAGEL（89.42 vs 91.11 等）——单独加 Think 而无完整 Plan+Paint+RL 管线时，推理 token 占用注意力却不被有效利用，在非空间维度引入噪声。说明 Think 的收益依赖完整管线的配合。
 
### 4.2 布局规划评测（Table 2）
 ![[photo/ATLAS/Pasted image 20260830025425.png]]
rule-based是纯几何计算，逐条硬核对错，直接由程序判定物体是否在设定的框里面，比qwen3更加的严格。因此模型效果略有下降。
w/o think的意思是跳过推理，直接把 prompt 翻译成布局框，也就是除去了R的部分。
 **关键解读**：
 
 - Think 阶段对 7B 布局规划的提升远大于 80B：7B 提升 +14.99（67.31→82.30），80B 仅 +5.77（83.68→89.45）。作者归因于大模型已足够强，不依赖显式 CoT 就能处理大部分空间排列。
- ATLAS-Reasoning 上 Think 提升更大（7B：34.56→54.72，+20.16），说明任务越难、CoT 价值越高。
 
### 4.3 精确控制：Layout Shift Consistency（Table 3）
![[photo/ATLAS/Pasted image 20260830025438.png]]
实验数据T2I-compbench，但实验模型只有7B和plangen，可能后续有更多的对比模型？
 
 测试方法（==Adjacency Shift==）：将目标物体的框平移到原位旁边（IoU≈0），==要求模型在新位置生成、旧位置"擦除"。==ATLAS 的 HR@0.5 高 10+ 个百分点，证明它严格遵循用户修改的 layout，而非靠"位置惯性"。
 
### 4.4 多功能性：编辑与理解
 
 **指令引导编辑（ImgEdit-Bench, Table 5）**：
 该测试集测试的内容是给你一张图 + 一条编辑指令，你能不能改对
|任务             |含义                                |例子                                 |
|---               |---                                   |---                                   |
|Add             |往图里加物体                  |“把果汁放到他左手边”         |
|Adjust         |调整已有物体的属性/状态|“把玩具的眼睛改成绿色”    |
|Extract        |抽取/分离某元素              |提取前景物体                    |
|Replace       |替换物体                          |“把桌上的酒换成可乐”       |
|Remove      |删掉物体                          |“移走离植物远的那把椅子” |
|Background|换背景                             |换成海边背景                    |
|Style            |风格化                             |转成水彩风                        |
|Hybrid         |混合多种编辑的复合指令  |同时改多个东西                  |
|Action          |改动作/交互                    |让人物跳起来                     |
![[photo/ATLAS/Pasted image 20260830025503.png]]
 Replace 涨幅最大（+1.36），Add 和 Remove 也显著提升——显式 Plan 阶段让结构性操控更精确。注意 ATLAS 无需手动写 negative prompt 就能自然移除物体，因为它把更新后的 layout 当作完整指令。

正文只说“在 ImgEdit-Bench 上评估编辑能力，对比 ATLAS-7B 和基座 BAGEL-7B”，没有给出裁判模板。

### 4.5 消融实验（Table 4, 基于 ATLAS-7B）
![[photo/ATLAS/Pasted image 20260830025454.png]]
 
 **逐项解读**：
 
 - **w/o Think**：Spatial 暴跌 −10.84，Numeracy 暴跌 −21.08——Think 是空间推理与计数能力的最大功臣。没有它，模型退化回"盲猜坐标"。
 - **w/o Plan**：Numeracy 最低（61.08），说明 显式布局序列对精确计数至关重要——没有逐物体标注的 layout，模型容易数错。
 - **w/o Shared Tokens**（==用文本+数字代替专用坐标 token==）：Spatial −4.85, Numeracy −10.39——专用坐标词表让模型更好地"理解"空间。
 - **w/o MMU data**：全维度大幅下降（Color 91.29, Texture 88.81, Spatial 79.83）——多模态理解数据对生成能力的迁移出乎意料地关键，暗示空间理解与生成共享底层能力。
 ==也就是去除了同时输入图像和文本的数据，最后一类训练数据类型。==
 - **w/o RL**：影响最小（Spatial −0.18），==RL 的边际收益相对有限==，但作者用统计检验（α=0.01）确认改进仍显著。
 
 ---
 
## 5. 局限性与未来方向
 
 ### 作者自承的不足
 
 1. **bounding box 的表达能力有限**（Appendix B）：作者明确承认==方框只是 layout 的一种表示==，无法表达遮挡、形状细节、深度、精细空间关系（如"A 部分在 B 后方"）。探索更丰富的 layout 接口是未来方向。
 2. **潜在的误用风险**（Broader Impacts）：更强的可控生成降低了制造误导性/有害视觉内容的门槛，建议部署时配合内容溯源与安全过滤。
 
 ### 作为专家，我认为还有这些盲点
 
 - **所有 RL reward 依赖外部模型，存在系统性 reward hacking 风险**：r_pos 靠目标检测器（Qwen3-VL / GroundingDINO）判位置、r_sem 靠 CLIP、r_qua 靠偏好模型。==若检测器在遮挡/小物体上漏检，模型会被错误惩罚==；更危险的是，模型可能学到"取悦检测器/CLIP"而非真正忠实于布局。消融显示 RL 贡献最小（w/o RL Spatial 仅 −0.18），侧面暗示这 5 个 reward 可能没提供足够干净的梯度信号。
 
 - **Think 数据全部由 Qwen3-VL-235B 合成，推理质量受限于教师模型**：ATLAS 的推理链 R 是 Qwen3-VL ==生成的==，推理步骤的风格、深度、逻辑模式都是模仿 Qwen3-VL。人工抽检 200 条（93.5%）是==小样本==，无法保证全量质量。模型可能学到"模仿教师推理模式"而非真正发展更强的空间推理能力——==存在知识蒸馏的天花板==。
 
 - ==ATLAS-Reasoning 基准是自建的==：ATLAS 声称优势最大的基准（ATLAS-Reasoning Spatial）由作者自己构造（500 条复杂 prompt），可能无意中偏向 ATLAS 的推理风格。虽然也评测了竞品，但==自评偏差（self-evaluation bias）== 不可忽视。
 
 - **Think 在大模型上收益递减，暗示天花板效应**：80B 上 Think 仅提升布局规划 +5.77（vs 7B 的 +14.99）。说明大模型已"内化"空间推理，显式 CoT 的边际价值随规模递减——==ATLAS 范式在更大规模上是否仍有意义== 值得追问。
 
 - **BAGEL(Think) 在非空间维度退化未被解释**：Table 1 中 BAGEL(Think) 的 Color/Shape/Numeracy 低于 BAGEL 原版（如 Color 89.42 vs 91.11），说明==单独加 Think 会分散模型对属性绑定的注意力==。虽然完整 ATLAS 管线克服了这点，但作者没有讨论这一"Think 的副作用"。
 
 - **没有与同期 latent reasoning 方法横向对比**：同文件夹 LatentMorph、Thinking Pixel 代表了"隐式推理增强生成"的路线。ATLAS 选择了==显式文本 CoT==，但论文没有讨论显式 vs 隐式推理在生成中的权衡——显式推理可解释但增加 token 开销，隐式推理高效但不可读。这是一个==重要的路线缺失==。
 
 - **方差与多次种子缺失**：Appendix D.2 提到对主结果做了 paired bootstrap 显著性检验（α=0.01），但==消融实验（Table 4）的各维度没有报告误差棒或多次运行==，w/o Think 的 Numeracy 从 83.41 跌到 62.33，如此大的 drop 是否稳定需存疑。
 
 ### 对它的启发（可延伸的实验思路）
 
 - 将 Shared Positional Tokens 替换/扩展为==更丰富的 layout 接口==（如分割掩码、3D 深度 token、遮挡关系 token），验证作者自承的"box 表达能力有限"能否被突破。
 - 把 Think 推理链从 Qwen3-VL 合成数据换为==人工标注的高质量推理链==，或加入 ==self-play / rejection sampling== 让模型自己生成更优推理，突破蒸馏天花板。
 - 在 ==80B→200B+== 规模上验证 Think 的边际收益是否继续递减，或是否存在 sweet spot。
 - 对比 ==显式 CoT（ATLAS）vs 隐式 latent reasoning（LatentMorph / Thinking Pixel）== 在同一组 benchmark 上的表现与推理开销，为"生成中该用哪种推理范式"提供实证。
 
 ---
 
 > **附：精读备注** —— 本文与同文件夹的 LatentMorph 和 Thinking Pixel 构成了=="显式 vs 隐式推理增强图像生成"的三方对比==：LatentMorph 把推理==完全留在隐空间==（不解码成文本），Thinking Pixel 在扩散去噪中对视觉 token 做==递归稀疏精炼==（MoE 适配器递归），而 ATLAS 走的是==完全显式==路线——用文本 CoT 推理 + 离散 layout token，全程可读、可编辑、可控。三者的取舍很清晰：ATLAS 牺牲了推理效率（需生成大量文本+坐标 token）换取==可解释性和用户可控性==；LatentMorph / Thinking Pixel 牺牲了可解释性换取效率（推理时间↓44%、零显式解码）。值得追问：能否在同一框架内"按需切换"显式与隐式推理——简单指令走隐式快通道，复杂空间指令触发显式 Think？这可能是两条路线融合的方向。另外，ATLAS 用==layout（bounding box）== 作为跨模态桥梁，而 LatentMorph 用 ==KV cache 注入==、Thinking Pixel 用 ==joint attention 递归==，三者的"空间信息传递介质"截然不同，后续可对比哪种介质在哪些任务类型上更有效。
