# Think-Then-Generate: Reasoning-Aware Text-to-Image Diffusion with LLM Encoders

 >
> **论文信息**
> - **标题**: Think-Then-Generate: Reasoning-Aware Text-to-Image Diffusion with LLM Encoders
> - **作者**: Siqi Kou*, Jiachun Jin*, Zetong Zhou*（共同一作）, Ye Ma, Yugang Wang, Quan Chen, Peng Jiang, Xiao Yang, Jun Zhu, Kai Yu, Zhijie Deng†
> - **机构**: Shanghai Jiao Tong University / Kuaishou Technology / Tsinghua University
> - **发表时间**: 2026 年 2 月（arXiv: 2602.13310v1）
> - **基础模型**: Qwen-Image（Qwen2.5-VL 编码器 + MM-DiT 骨干）
> - **任务**: 将 LLM 文本编码器从被动特征提取器变为主动推理代理——先 CoT 推理并重写 prompt，再用重写后的 embedding 条件化扩散生成

---

## 1. 问题与背景

### 痛点：LLM 编码器被"浪费"了——沦为文本-像素映射器

本文的研究对象是**配备 LLM 文本编码器的 T2I 扩散模型**。作者指出一个行业级的浪费现象：当前最强的 T2I 模型（Qwen-Image、FLUX、Seedream 4.0、GPT-4o 等）虽然都已引入 LLM 甚至 VLM 作为文本编码器，但训练时几乎无一例外地将 ==LLM **冻结**==，只用它提取文本特征。也就是说，LLM 内置的世界知识和推理能力完全没有被利用。痛点可以拆成三层：

#### (1) 架构层面：LLM 编码器仅被当作冻结的特征提取器

在 Qwen-Image 这类架构中，==Qwen2.5-VL 被冻结后，只输出一个文本 embedding 作为 DiT 的条件输入==。这意味着它退化为一个"更好的 CLIP"——编码能力变强了，但==推理能力（reasoning）和世界知识（world knowledge）完全沉睡==。

#### (2) 能力层面：只能做"字面生成"，==做不了"概念生成"==

作者把生成任务分为两种：
- ==字面生成（literal / descriptive）==："一只红色的猫"——直接编码就能做。
- ==概念生成（conceptual）==："说明一台机器如何运转"、"庆祝耶稣诞生的节日"、"在黑板上展示解方程 2x-4=10 的完整步骤"——需要推理出"到底该画什么"再画。

冻结编码器 + 描述性数据训练的模型，==只能做字面生成，做概念生成时会闹笑话==：比如 prompt 说"庆祝耶稣诞生的节日"，模型真的画了个耶稣而不是圣诞庆祝场景；说"冰激凌晒一小时后"，模型把冰激凌放在太阳底下而不画融化效果。

#### (3) 现有后训练框架无法"解冻" LLM 编码器的推理

现有的 RL for diffusion 方法（Flow-GRPO、Dance-GRPO、DDPO 等）虽然能给扩散模型做强化学习，但==全部冻结文本编码器、只优化 DiT 解码器==。原因之一是 GRPO 用于扩散模型需要特殊的 Flow-GRPO 变体（把确定性 ODE 转为 SDE 才能探索），技术门槛高；之二是==没有现成框架能同时优化 LLM 和 DiT 两套不同生成范式==（自回归 token 生成 vs 连续去噪）。这就是 T2G 要解决的最后一个瓶颈。

### 核心假设

> **核心假设**：如果让 LLM 编码器从"被动编码器"升级为"主动推理者"——先对原始 prompt 做 CoT 推理，再用推理结果重写出一个更描述性的 refined prompt，然后用 refined prompt 的 embedding 条件化 DiT——那么就能把 LLM 的世界知识"注入"到图像生成中。但有一个前提：==SFT 激活推理能力后，embedding 空间不能崩==（否则 DiT 就没法用了）。作者用 t-SNE 验证了这个前提成立（Figure 3），然后才敢继续做联合优化。

### 训练来源

基底为预训练好的 ==Qwen-Image==（T2I）和 ==Qwen-Image-Edit==（编辑），LLM 编码器初始化自 ==Qwen2.5-VL==，DiT 骨干初始化自 ==MM-DiT==。本文完全是 ==后训练（post-training）==，不引入新预训练数据。具体分两阶段：

- **Stage 1 SFT**：用 ==Gemini-2.5== 蒸馏出 7,000 条 `raw prompt -> [CoT] -> refined prompt` 数据，微调 Qwen2.5-VL 激活 think-then-rewrite 模式。图像编辑任务额外用 UniREdit-Data-100K 扩充。
- **Stage 2 Dual-GRPO**：从上述数据集中采样，联合优化 LLM 和 DiT，用图像奖励做端到端 RL。

---

## 2. 概览和贡献

### 一句话定位

**T2G 是一个把 LLM 编码器从"冻结的特征提取器"变成"会推理会重写 prompt 的主动代理"的后训练范式**——先 SFT 激活 CoT 推理与 prompt 重写能力，再用 Dual-GRPO 把 LLM 和 DiT 当作一个复合策略联合优化，使文本推理和图像渲染在图像奖励信号下协同进化。

### 核心贡献 (Key Contributions)

作者在 Introduction 中提出三条贡献，逐条解读相对前人的创新：

> **贡献一：==提出 think-then-generate (T2G) 范式，将 LLM 编码器从特征提取器升级为推理代理==**
> LLM 编码器先做 ==CoT 推理 + 重写 prompt==，再用重写后的 embedding 条件化 DiT。（Section 3.1）
>
> *创新点*：此前所有 RL-for-diffusion 方法（Flow-GRPO、Dance-GRPO、DDPO、Diffusion-SDPO）都冻结文本编码器，只优化 DiT。T2G 首次让 LLM 编码器本身参与强化学习优化，用图像奖励来纠正 LLM 的推理错误（如把粽子错误地归为端午节食物会被惩罚）。

> **贡献二：==Dual-GRPO——将 LLM 和 DiT 视为复合策略，设计阶段特异性奖励与分层采样==**
> 把 LLM + DiT 组成一个复合策略，在单次 rollout 中用 J×K 分层采样同时计算两者的 group-relative advantage；LLM 用语义对齐奖励 R1，DiT 用美学+物理一致性+语义奖励 R2。（Section 3.2-3.3）
>
> *创新点*：标准 GRPO 用 outcome-based reward 给所有中间步骤赋相同奖励，忽略了"推理阶段"和"渲染阶段"对最终结果的影响维度不同。Dual-GRPO 为两个阶段分别定制奖励函数，使 LLM 专注于"画什么"，DiT 专注于"画得好不好"。

> **贡献三：==SFT 保全 embedding 空间的关键发现==**
> 用 t-SNE 验证 SFT 后 Qwen2.5-VL 的 embedding 分布几乎不变（Figure 3），这意味着==DiT 仍能与编码后的 embedding 兼容==，不会因 SFT 而崩坏。（Section 3.1）
>
> *创新点*：这是一个==消除了"解冻 LLM 会毁掉 DiT"顾虑的工程发现==。此前大家不敢动 LLM 编码器，怕 SFT 把 embedding 空间漂移到 DiT 不认识的地方。作者用数据证明"只加 CoT 推理模式、不改底层表征"的 SFT 是安全的。

---

## 3. 模型方法

### 3.1 Stage 1: SFT——推理行为激活 (Reasoning-aware Behavior Activation)

#### 设计动机：为什么不能直接 GRPO？

LLM 编码器虽然内置推理能力，但==没有经过"推理 -> 重写 prompt -> 服务图像生成"的范式训练==。如果直接上 GRPO，LLM 不知道该怎么生成对 DiT 有用的 CoT——可能生成一堆 DiT 渲染不了的无用 token。所以必须先 SFT 教会它 think-then-rewrite 模式。

#### SFT 数据构造

给定原始 prompt 集合 Q = {q}（7,000 条，==需要世界知识和推理才能生成的概念性 prompt==，如"画出端午节的传统食物"），用 ==Gemini-2.5== 做以下蒸馏：

```
raw prompt (q)
  -> Gemini-2.5 CoT 推理：<think> 需要特定知识... </think>
  -> Gemini-2.5 根据Cot生成描述性 refined prompt
  
对于gemini生成数据的过程中，并没有接触到数据集中的真实图像，只是让Gemini去重写prompt和生成cot
最终格式：q -> [long CoT] -> refined prompt
```

然后在这 7,000 条数据上微调 Qwen2.5-VL。
7000条原始数据的来源文章没有说明。。。。。
![[photo/T2G/Pasted image 20260831002602.png]]

#### 关键工程洞察：SFT 不毁 embedding 空间

> 这是全文最关键的"可行性发现"（用引用块强调）：==SFT 后 Qwen2.5-VL 的 text embedding 分布几乎没变==。作者用 t-SNE 将 SFT 前后的 embedding 投影到低维空间（Figure 3），发现两个分布 ==完全重叠（totally overlap）==。
>![[photo/T2G/Pasted image 20260830225451.png|621]]
> 这说明 SFT 只是在编码器上"加了一层推理 + 重写的行为模式"，==没有破坏底层表征结构==，因此 DiT 仍然能稳定地消费 SFT 后的 embedding 输出。如果没有这个发现，整个 T2G 范式就不成立——你不可能在毁掉 DiT 兼容性的前提下去做联合优化。

==SFT阶段的loss就是传统的NTP（next token prediction）对[long CoT] -> refined prompt这一系列的文字token进行监督训练，并不涉及到后面DiT的部分。==

### 3.2 Stage 2: Dual-GRPO——LLM-DiT 复合策略联合优化

这是全文最核心的技术创新。
该RL对llm以及DiT的所有参数进行训练调整。
#### 复合策略建模

==把 LLM 编码器 p_phi 和 DiT 解码器 p_lambda 组合成一个统一的复合策略==，其中 theta = {phi, lambda}：

```
# 复合策略（式 5）
#   t <= l   (推理阶段)：LLM 生成文本 token z
pi_theta(o_t | s_t) = p_phi(z_t | z_{<t}, q)
#   t >  l   (渲染阶段)：DiT 生成图像 token x
pi_theta(o_t | s_t) = p_lambda(x_t | x_{t-1}, z_hat)

# 完整 rollout 轨迹（式 6）
o = {z_1, ..., z_l, x_{l+1}, ..., x_{l+m}}
#      └── LLM 推理 ──┘  └── DiT 去噪 ──┘
```

其中 `l` 是推理预算（reasoning budget），即 LLM 生成 token 的数量；`m` 是 DiT 去噪步数。`z_hat` 是 LLM 对 refined prompt 的编码 embedding，作为 DiT 的条件。

#### 分层采样 (Hierarchical Rollout)

==在一次 rollout 中同时为 LLM 和 DiT 生成 group-relative advantage==：

```
用户 prompt q
  |-- 从 p_phi_old 采样 J 条推理序列 {z_j}_{j=1}^{J}
  |     |-- z_1 --> z_hat_1 --> 从 p_lambda_old 采样 K 张图 {x_{1,k}}
  |     |-- z_2 --> z_hat_2 --> 从 p_lambda_old 采样 K 张图 {x_{2,k}}
  |     +-- ...
  +-- 共 J*K 张图，共享同一 prompt q
```

> **设计动机**：分层采样让 ==LLM 的推理质量和 DiT 的渲染质量可以解耦评估==。对于同一条推理 z_j 下的 K 张图，它们的奖励差异来自 DiT 的随机性（Flow-GRPO 的 SDE 探索）；对于不同 z_j 之间的差异，则反映了 LLM 推理的好坏。

#### Dual-GRPO 目标

总优化目标（式 7）：

![[photo/T2G/Pasted image 20260831005221.png]]
把 LLM 参数记为 `ϕ`，DiT 参数记为 `λ`

1、提示词部分loss
其中 L_t(phi) 是 LLM 的 GRPO 损失（式 8）
关于llm的grpo，和普通的grpo没有区别，比率仍然是llm不同策略间输出token的概率的比值。
但与普通llm的grpo不同的是==reward来自于生成图像，从而影响优势函数==。T2G 会用`ẑ_j`，让 DiT 生成 `K` 张图，然后用这 `K` 张图与原始 prompt `q` 的平均语义一致性来给这条推理 trace 打分：
训练时==J=5，K=16。==

![[photo/T2G/Pasted image 20260831005439.png]]
reward：
![[photo/T2G/Pasted image 20260831010210.png]]
这个reward的意思是让每一条rollout的refine prompt生成的k个图像与原始prompt q去做语义上面的相似程度的计算，然后算出均值作为reward，接着就能算出每条rollout出来的优势函数的分数。==R_sem在文中并没有提及是用什么具体的方法进行评分的，不过我猜大概是CLIP这样的模型进行语义相似的评价。（让codex查看了一下代码，大概是由 Qwen2.5-VL 看图，按 DeepSeek-R1 生成的问题-标准逐项打分）==

2、DiT部分损失
L_t(lambda) 是 DiT 的 Flow-GRPO 损失（式 9）：
关于Flow-GRPO其中最大的区别就是比率的区别，将比率替换为动作在新旧策略中的高斯分布采样所得到的概率，与ATLAS的flow-grpo是一致的，但是reward上面也做了更新。
`R_aes`：美学质量。（文章并未明确说明，且code中并没有明确解释）
`R_con`：物理一致性。（文章并未明确说明，且code中并没有明确解释）
`R_sem`：语义一致性。（与llm的RL阶段的reward是一样的）

因为是在每个llm输出的refine prompt上面做rollout，rollout出K个图像。本文对每个 `j`，只在它自己的 `K` 张 sibling images 内部归一化。因此J个refine prompt的优势函数也可以被视作

              R2_j,k - mean_k(R2_j,1, ..., R2_j,K)
Â2_j,k = ------------------------------------------------
              std_k(R2_j,1, ..., R2_j,K)


![[photo/T2G/Pasted image 20260831005445.png]]

reward：

![[photo/T2G/Pasted image 20260831010756.png]]
reward 中的omega123具体的参数数值并没有说明。



#### 奖励调度器 (Scheduler)

作者设计了两种调度器：

| 调度器                | 设计                                                          | T2I-ReasonBench Acc.                |
| ------------------ | ----------------------------------------------------------- | ----------------------------------- |
| **Balanced**（本文采用） | beta_1(tau) = beta_2(tau) = 0.5，全程联合优化                      | **69.8**                            |
| Staged             | 早期 beta_1=1, beta_2=0（只训 LLM）；后期 beta_1=0, beta_2=1（只训 DiT） | <69.8（文中称 consistently outperforms） |
![[photo/T2G/Pasted image 20260831012036.png]]
> **动机**：==联合优化（balanced）优于分阶段（staged）==，因为联合优化能让 prompt 重写和视觉渲染之间形成更紧密的协调（tighter coordination）。分阶段策略在第一阶段训完 LLM 后冻结，失去了 DiT 对推理质量的反馈信号。

### 3.3 Image Editing

#### 1. 分支定位：Image Editing 不是 T2I 模型顺手换任务，而是单独一条后训练分支

论文实验设置写得很明确：T2I 任务是后训练 ==Qwen-Image==，Image Editing 任务后训练 ==Qwen-Image-Edit==。因此分支不是拿 T2I 分支的 7,000 条 prompt 训出来的同一个 checkpoint 再直接测试，而是从对应的图像编辑底座出发，单独做 T2G 式 post-training。

但它也不是"只微调一个孤立的 Qwen-VL"。`Qwen-Image-Edit` 本身是一个复合系统：

```text
源图 + raw editing instruction
    ↓
Qwen2.5-VL / LLM encoder
    ↓
看图 + 理解编辑指令 + 生成 CoT
    ↓
总结成 refined prompt / reasoning-aware conditioning
    ↓
MM-DiT image-editing generator
    ↓
edited image
```

因此，T2G 在 Image Editing 里的重点确实是：把原来的

```text
源图 + 编辑指令 → 直接编辑
```

改成

```text
源图 + 编辑指令 → VLM 视觉理解与推理 → CoT → refined prompt → DiT 编辑生成
```

这正对应编辑任务的核心难点：模型必须先理解源图中已有对象、空间关系、状态和指令隐含的变化，再决定"编辑后应该变成什么"。不过 T2G 不是只训练视觉理解，因为最终的外观一致性、物理合理性和画质仍要由 DiT 渲染阶段保证。

#### 2. SFT 训练集：UniREdit-Data-100K

Image Editing 的 SFT 数据来自 ==UniREdit-Data-100K==。论文将其描述为：一个专门为 image editing 构建的大规模合成数据集，带有高质量 CoT reasoning 标注。

| 项目       | 论文信息                                                                           |
| -------- | ------------------------------------------------------------------------------ |
| 数据来源     | UniREdit-Data-100K                                                             |
| 规模       | ==100K 条 image-editing raw user instructions==                                 |
| 原始内容     | ==面向图像编辑任务的 raw instruction + 对应高质量 CoT 标注==，属于大规模合成数据                         |
| T2G 额外增强 | 用 ==Gemini-2.5== 根据每条 raw instruction 和已有 CoT 总结出 refined prompt               |
| 最终训练格式   | `raw editing instruction + source image condition → long CoT → refined prompt` |

这里和 T2I 分支的数据构造有一个关键区别：

```text
T2I 分支：
7,000 raw prompts
→ Gemini-2.5 生成 CoT
→ Gemini-2.5 生成 refined prompt

Image Editing 分支：
UniREdit-Data-100K 中已有 raw instruction + CoT
→ Gemini-2.5 只负责根据 raw instruction + corresponding CoT 总结 refined prompt
```

也就是说，Image Editing 的 CoT 不是由 T2G 作者重新用 Gemini 全量生成的，而是复用了 UniREdit-Data-100K 里已有的高质量 CoT 标注；Gemini-2.5 主要做"CoT → refined prompt"的总结和改写。

论文原文只说 Gemini 的输入是 ==raw instruction and corresponding CoT==，==没有明确说明 Gemini 在这一步是否看了源图==。因此这里不能断言"Gemini 看了真实图像"，也不能断言完全没看，只能按论文明确写出的事实理解：它的任务是给每条 raw instruction 和已有 CoT 总结一个 refined prompt。

关于训练集的具体类别分布，T2G 论文只说明它是 image-editing 数据集，并带有 CoT reasoning 标注，==没有给出 100K 内部的任务类型比例、来源图像分布或字段级统计==。从任务性质看，它应服务于 reasoning-based editing，但不能把 UniREditBench 中 real-world / game-world 的比例直接搬过来说训练集也是同样比例。

#### 3. SFT 方法：让 Qwen-Image-Edit 学会 think-then-edit

SFT 的目标不是重新训练一个编辑模型，而是激活 `Qwen-Image-Edit` 中 Qwen2.5-VL encoder 的 T2G 行为。增强后的数据形式可以理解为：

```text
输入：
  source image + raw editing instruction

监督输出：
  long CoT
  refined editing prompt
```

训练时，监督信号主要落在 CoT 和 refined prompt 的文本 token 上，形式上仍然是 ==next-token prediction==。也就是说，模型学习的是：

1. 先观察源图和编辑指令；
2. 推理这个编辑指令隐含的语义变化；
3. 显式写出中间推理过程；
4. 最后压缩成一个对 DiT 更有用、更具体、更可执行的 refined prompt。

#### 4. Dual-GRPO：从 100K 中抽 5,000 条 raw prompts

Image Editing 的 RL 阶段沿用 T2G 的 ==Dual-GRPO==。作者从 UniREdit-Data-100K 中随机选择 ==5k raw user prompts== 进行训练。

其 rollout 结构与 T2I 分支一致：

```text
source image + raw editing instruction
    ↓
采样 J = 5 条 CoT / refined prompt
    ↓
每条 refined prompt 生成 K = 16 张候选 edited images
    ↓
用 image-grounded rewards 给最终编辑图像打分
    ↓
同时更新 VLM/LLM encoder 和 DiT
```

其中 `J = 5`、`K = 16` 来自论文的总体 implementation details。论文没有单独说明 editing 分支改用了别的数值，因此合理理解是编辑分支沿用同一套 rollout 设置，但这属于按总体设置的推断。

在 editing 任务中，VLM 的 reward 仍然来自"这条 CoT / refined prompt 引导出的图像好不好"，DiT 的 reward 仍然包含语义对齐、物理一致性和美学质量等最终图像评价。换句话说：

- VLM 学的是：怎么从源图和编辑指令中推理出正确的编辑意图；
- DiT 学的是：怎么把这个编辑意图渲染成保持一致性、合理且高质量的编辑结果；
- 两者的对齐信号都来自最终 edited image，而不是只来自文本匹配。

需要注意：方法章节的 reward 公式是按 T2I 形式写的，论文 ==没有单独给出 editing-specific reward 的公式==，也没有明确说明 R_sem 在编辑任务中如何同时考虑源图外观一致性。外观一致性在 UniREditBench / RISEBench 的评价阶段被明确考察，但训练 reward 里是否显式加入同样指标，论文没有说清。

---

## 4. 实验

### 4.1 实验设置概览

作者在三类任务上验证 T2G 范式的通用性：
1. **T2I 推理生成**（WISE + T2I-ReasonBench）——验证世界知识推理与概念理解
2. **图像编辑**（UniREdit-Bench + RISEBench）——验证推理指令理解
3. **用户研究**（46 prompt 对比 Qwen-Image / Bagel / GPT-4o）

对比基线分三类：4 个扩散模型（FLUX.1-dev、SD-3.5-medium/large、Qwen-Image）、6 个统一多模态模型（Bagel、Uni-CoT、Janus-Pro、HunyuanImage-3.0、T2I-R1、Emu3）、2 个闭源（Gemini-2.0、GPT-4o）。

### 4.2 T2I: WISE（Table 1）——核心结果
模型介绍：
大厂模型：
Bagel w/CoT：Bagel 加显式 CoT 推理
HunyuanImage-3.0：腾讯 Hunyuan 图像生成模型
GPT 4o：OpenAI 闭源多模态模型
Qwen-Image：T2G 的原始基座模型
Janus-Pro-7B（deepseek团队）：统一多模态理解/生成模型
SD-3.5-medium：传统/专用 diffusion
SD-3.5-large：传统/专用 diffusion
FLUX.1-dev：开源/开放权重 diffusion 模型

cot方法：
T2I-R1：带 RL/reasoning 思路的 T2I 模型，主要是在 Janus-Pro 这类统一生成模型上做 semantic-level / token-level CoT
Uni-CoT：统一多模态 CoT 生成方法，也是在文本的语义空间内做cot推理。

本文消融模型：
Ours w/o SFT+GRPO：原始 Qwen-Image 加 thinking system prompt，不做 SFT 和 GRPO
Ours w/o GRPO：只做 SFT，不做 Dual-GRPO
Ours|完整 T2G：SFT + Dual-GRPO

数据集介绍：
WISE benchmark：该数据集有1,000 个精心构造的 prompt，覆盖 25 个子领域，主要考察图像生成模型是否能利用 world knowledge 和推理能力，而不是只做字面 text-to-pixel 映射。

| 表格类别      | Prompt 数量 | 所属大领域                     | 含义   |
| --------- | --------- | ------------------------- | ---- |
| Cultural  | 400       | Cultural Common Sense     | 文化常识 |
| Time      | 167       | Spatio-Temporal Reasoning | 时间推理 |
| Space     | 133       | Spatio-Temporal Reasoning | 空间推理 |
| Biology   | 100       | Natural Science           | 生物知识 |
| Physics   | 100       | Natural Science           | 物理知识 |
| Chemistry | 100       | Natural Science           | 化学知识 |

表里面的分数是
WiScore =(0.7 * Consistency + 0.2 * Realism + 0.1 * Aesthetic Quality) / 2
三个分数都是 `0, 1, 2` 三档。将原始 prompt+ WISE 自带的 explanation+生成图像给到GPT-4o，让gpt4o去输出三个评价指标的离散化分数。

| 指标                    | 含义                    | 主要看什么                               |
| --------------------- | --------------------- | ----------------------------------- |
| **Consistency**       | 生成图像是否符合 prompt 的语义意图 | 是否画对了对象、属性、关系、隐含世界知识；是否遗漏或违背 prompt |
| **Realism**           | 图像是否真实、物理上可信          | 光影、材质、结构、空间关系、物理规律，是否像真实照片          |
| **Aesthetic Quality** | 图像是否美观、有艺术质量          | 构图、色彩搭配、视觉风格、画面吸引力                  |

![[photo/T2G/Pasted image 20260831213602.png]]

**关键解读**：
- ==**Overall：0.61 -> 0.79，相对基座提升 +30%**==，==逼近 GPT-4o（0.80），仅差 0.01==。
- ==在开源模型中遥遥领先==：超 Uni-CoT（0.75）+0.04，超 Bagel w/CoT（0.70）+0.09。
- WISE 分领域看，==Chemistry（化学）从 0.35 -> 0.66==，==Physics（物理）从 0.67 -> 0.85==——这两个最需要世界知识的维度涨幅最大，验证了"激活 LLM 推理"的核心价值。
- 仅加 thinking system prompt（不做任何训练）就 ==从 0.61 涨到 0.65==（w/o SFT+GRPO），说明 Qwen2.5-VL 编码器==本身已内置可被 prompt 激活的推理能力==，只是没有被系统性地利用。

### 4.3 T2I: T2I-ReasonBench（Table 2）

T2I-ReasonBench 是一个专门测“推理驱动文生图”的 benchmark，总共 **800 条 prompt**，四个维度各 **200 条**

| 维度                   | 数量  | 测试内容                                                  |
| -------------------- | --- | ----------------------------------------------------- |
| Idiom Interpretation | 200 | 理解成语/习语的隐含意义，避免字面作画。比如 “break the ice” 不能画成真的砸冰。      |
| Textual Image Design | 200 | 根据高层设计意图生成文字丰富的图像，如海报、菜单、图表、书封、票据等，要求文字和版式合理。         |
| Entity-Reasoning     | 200 | 从描述推理出具体实体。比如“1996 年第一只由成体体细胞克隆的哺乳动物”应推出 Dolly sheep。 |
| Scientific-Reasoning | 200 | 应用物理、化学、生物、天文知识生成符合科学规律的图像。比如铁粉在条形磁铁周围应形成磁场曲线。        |

评价是两阶段自动评价：

1. ==**DeepSeek-R1 先生成题目和评分标准**==  
    它根据原始 prompt 和该维度的真实含义，==为每条 prompt 生成若干 question-criterion pairs==。通常包括 ==3-5 个 reasoning questions 和 1-3 个 quality questions==
    
2. ==**Qwen2.5-VL 看生成图像并打分**==  
    Qwen2.5-VL 先描述图像，再逐题回答并给分。每个问题分数是 `1 / 0.5 / 0`。Reasoning questions 平均成 **Reasoning Accuracy / Acc.**，Quality questions 平均成 **Image Quality / Qual.**。


![[photo/T2G/Pasted image 20260831231625.png]]

**关键解读**：
- ==Acc.：57.8 -> 68.3，==**超越 Gemini-2.0（64.8）**==，仅次于 GPT-4o（78.7）==。
- 四个维度中 ==Textual Image Design（文字图像设计）涨幅最大==：66.5 -> 75.2，这类任务最需要"理解概念后转化为视觉描述"。
- Qual.（图像质量）：87.5 -> 92.2，说明推理增强没有牺牲画质。

### 4.4 消融实验（Table 4）——SFT 与 GRPO 各自的贡献
![[photo/T2G/Pasted image 20260831231701.png]]

| 表中模型             | 有没有 SFT | 有没有 Dual-GRPO | 具体含义                                                                    |
| ---------------- | ------- | ------------- | ----------------------------------------------------------------------- |
| `w/o SFT`        | 没有      | 没有            | 原始 Qwen-Image 加一个 thinking system prompt，让它在推理时先生成 CoT / refined prompt |
| `w/o SFT + GRPO` | 没有      | 有             | 不先做 T2G 格式监督训练，直接在原始 Qwen-Image + thinking prompt 上做 Dual-GRPO          |
| `w/ SFT`         | 有       | 没有            | 只做 SFT，让模型学会 `raw prompt -> CoT -> refined prompt` 的 T2G 模式             |
| `w/ SFT + GRPO`  | 有       | 有             | 完整 T2G 流程：先 SFT 学会推理格式，再用图像反馈做 Dual-GRPO 联合优化 LLM 和 DiT                 |

**关键解读**：
- ==SFT 是主要驱动力==：从 0.65 -> 0.74（+0.09），因为 SFT 教会了模型"推理 -> 重写 -> 服务生成"的完整模式。
- ==GRPO 在 SFT 之上稳定加 +0.05==（0.74 -> 0.79），因为 GRPO 用图像奖励纠正了 SFT 阶段无法捕捉的推理-渲染对齐问题。
- ==没有 SFT 直接上 GRPO 也能涨==（0.65 -> 0.70），但不如先 SFT 再 GRPO，说明 SFT 提供了更好的初始化。

### 4.5 图像编辑（Table 3）
数据：

| 测试集           | T2G 报告规模      | 测试内容                                         | 与训练数据关系                                              |
| ------------- | ------------- | -------------------------------------------- | ---------------------------------------------------- |
| UniREditBench | 2,700 samples | 真实世界 + 游戏世界中的 reasoning-based editing        | T2G 的编辑训练数据来自 UniREdit-Data-100K，因此这是偏 in-domain 的测试 |
| RISEBench     | 327 prompts   | temporal / causal / spatial / logical 四类推理编辑 | 独立 benchmark，更接近 out-of-distribution 测试              |
1、UniREditBench：
真实世界部分测试单物体变化和多物体交互，例如视角变化、姿态调整、时间演化、材料变化、碰撞变形、机械反应、介质相互作用等。游戏世界部分测试模型能否遵守人为规则，例如迷宫、Sokoban、数独、井字棋、文字搜索、Pacman、Jewel2、Space Invader、3D 结构重建等。
UniREditBench 的评价方式是 **dual-reference evaluation**，也就是 judge 同时看文本参考和 ground-truth 编辑图像。它用 ==**GPT-4.1 作为 VLM judge**==，从三个维度打分：

| 维度                    | 含义                 |
| --------------------- | ------------------ |
| Instruction Following | 编辑结果是否符合指令和隐含推理意图  |
| Visual Consistency    | 未被指令要求修改的区域是否保持一致  |
| Visual Quality        | 图像是否真实、无伪影、物理/逻辑合理 |
每个维度都是 **1 到 5 分**。原始加权分是：

```
S_raw = 0.5 * Instruction Following
      + 0.3 * Visual Consistency
      + 0.2 * Visual Quality
```
最终的分数都会缩放至100分

**2. RISEBench**

T2G 论文正文写 RISEBench 是 **327 prompts**，测试四类推理编辑：

| 类别                 | 测试内容                          |
| ------------------ | ----------------------------- |
| Temporal Reasoning | 时间演化，比如生命进程、环境循环、材料状态变化、社会变化  |
| Causal Reasoning   | 因果变化，比如外力导致变形、碰撞损坏、化学/生物/物理变化 |
| Spatial Reasoning  | 空间关系、视角、几何、3D 结构、组件组装         |
| Logical Reasoning  | 规则化推理，比如数独、迷宫、井字棋、数学推导、模式预测   |
RISEBench 官方代码的加权方式是：

```
Temporal / Causal / Spatial:
S_raw = 0.3 * Appearance Consistency
      + 0.5 * Instruction Reasoning
      + 0.2 * Visual Plausibility

Logical:
S_raw = 0.3 * Appearance Consistency
      + 0.7 * Instruction Reasoning
```

| 指标                         | 评价什么                    | 典型问题                             |
| -------------------------- | ----------------------- | -------------------------------- |
| **Instruction Reasoning**  | 模型有没有正确理解并执行编辑指令的隐含推理意图 | 编辑后的图像是否符合指令真正想要的结果              |
| **Appearance Consistency** | 源图中与指令无关的内容有没有被保留       | 除指令要求的改变外，其他人物、背景、布局、颜色、风格是否保持一致 |
| **Visual Plausibility**    | 输出图像本身是否真实、清晰、结构合理      | 有没有模糊、扭曲、物理不合理、生成伪影              |

同样是按1-5分进行打分，但是最终的分数都会缩放至100分
RISEBench 也是用 ==**GPT-4.1 作为 judge**==。

![[photo/T2G/Pasted image 20260831231642.png]]


**关键解读**：
- ==UniREdit：56.5 -> 68.7，==**超越 Gemini-2.5-Flash-Image（68.3）**==，仅次于 GPT-Image-1==。
- ==RISEBench：8.9 -> 23.9，提升 +15==——推理编辑能力的涨幅极为显著。
- 在 RISEBench 分维度（Table 6，附录）：==Logical（逻辑推理编辑）从 2.4 -> 30.0==，是涨幅最大的子维度，直击推理编辑痛点。


---

## 5. 局限性与未来方向

### 作者自承的不足

论文没有独立的 Limitations 章节，但从行文可提取以下几点：

1. **CoT 推理仍依赖外部蒸馏**：SFT 数据由 ==Gemini-2.5== 生成，推理质量受限于 Gemini 的能力天花板，且可能继承其偏见/错误（文中提到 GRPO 能惩罚"把粽子归为端午节食物"这类错误，说明蒸馏数据本身含噪声）。
2. **仅在 Qwen-Image 家族验证**：方法只在 Qwen-Image（T2I）和 Qwen-Image-Edit（编辑）上实验，==对其他架构（如 FLUX、SD3）的通用性未验证==。
3. **安全继承**：作为后训练方法，T2G 继承基座模型的全部安全风险，可能被用于 deepfake。

### 作为专家，我认为还有这些盲点

- **推理路线与同文件夹其他论文本质不同——但文中未充分讨论**：==T2G 的推理是显式文本 CoT（explicit text-based reasoning）==，生成离散文本 token 再编码为 embedding 条件化 DiT。这与 ==Thinking Pixel（latent MoE 递归精炼）== 和 ==LatentMorph（latent KV-cache 注入）== 的"全程在隐空间推理"路线根本不同。LatentMorph / Thinking Pixel 的核心论点恰恰是"解码成文本会丢信息（information loss）"，而 T2G 选择了相反的路线——==用显式文本解码来利用 LLM 的世界知识==。这个路线选择本身值得深究：==到底哪种路线对"概念生成"更有效？文中没有与 latent reasoning 方法做横向对比==。

- **奖励函数依赖外部模型——reward hacking 风险未讨论**：R_sem / R_aes / R_con 全部依赖外部 reward model 评分。尤其 ==WISE 的 Physics（0.85）和 Chemistry（0.66）分数==，==是否存在 reward model 对特定视觉模式的高估？== 全文没有讨论 reward hacking 的可能性，也没有用独立评估来检验 reward model 的可靠性。

- **计算开销完全未量化**：每次 rollout 需生成 ==J×K = 80 张图==（5 推理 × 16 图），且 Dual-GRPO 需同时维护 LLM 和 DiT 两套参数的 reference policy。==全文未报告 FLOPs / 训练时间 / 显存消耗 / 推理延迟==，也没有与单阶段优化（只训 DiT）的开销对比。"轻量后训练"的 claim 缺乏定量支撑。

- **消融中"thinking prompt"的增益被低估了**：w/o SFT（仅加 thinking system prompt，无任何训练）就从 0.61 涨到 0.65（+6.6%）。==这说明 Qwen2.5-VL 编码器本身就有推理能力，只需一个 system prompt 就能部分激活==。但文中将此作为消融基线一笔带过，没有深入分析=="免费激活"的上限在哪里==，以及 SFT/GRPO 相对这个免费基线的边际收益是否划算（SFT 贡献 +0.09，但需要 7k 条蒸馏数据 + 微调；GRPO 贡献 +0.05，但需要 80 张图/rollout 的重计算）。

- **SFT 数据规模偏小，泛化性存疑**：T2I 仅用 ==7,000 条== Gemini 蒸馏数据。WISE 有 1,000 个 prompt、T2I-ReasonBench 有 800 个 prompt——==测试集规模与训练集规模在同一数量级==，过拟合风险不可忽视。文中没有报告训练集与测试集的 prompt 分布差异，也没有做 cross-domain 泛化测试。

- **"SFT 不毁 embedding"的验证仅依赖 t-SNE 定性可视化**：Figure 3 的 t-SNE 是==定性==证据，==没有定量指标==（如 embedding 余弦相似度、最近邻保持率、DiT 生成 FID 对比）。t-SNE 是非线性降维，"看起来重叠"不等于"分布一致"。如果有微小的漂移恰好影响了 DiT 对特定概念的渲染，t-SNE 可能看不出来。

- ==**最关键的盲点：推理质量到底来自 LLM 本身还是 T2G 训练？**==：Qwen2.5-VL 是在超大规模数据上预训练的 VLM，==本身就有极强的世界知识和推理能力==。T2G 做的 SFT 只是"教会它输出格式"（CoT + refined prompt），GRPO 只是"用图像奖励对齐推理与渲染"。==真正的"推理"是预训练带来的，T2G 只是激活和对齐==。文中把性能提升归功于 T2G 范式，但没有消融"换一个推理能力更弱的编码器（如纯 CLIP）后 T2G 还有没有效"——如果换了弱编码器就不行了，那 T2G 的贡献就不是"激发推理"而是"利用已有推理"。

### 对它的启发（可延伸的实验思路）

- **与 latent reasoning 路线横向对比**：在相同基座上，对比 T2G（显式文本 CoT）与 LatentMorph / Thinking Pixel（隐空间推理）在 WISE / T2I-ReasonBench 上的表现，验证"显式 vs 隐式推理"哪条路线更适合概念生成。
- **替换奖励模型做 reward hacking 检验**：用人类评估或独立 benchmark 替换 R_sem / R_aes / R_con，检查 WISE 分数是否会显著变化。
- **报告完整的计算成本**：FLOPs / 训练时长 / 显存 / 推理延迟，与 Flow-GRPO（只训 DiT）对比，定量回答"联合优化 LLM 值不值"。
- **换弱编码器做消融**：用 CLIP 或较小的 LLM 替换 Qwen2.5-VL，看 T2G 范式是否仍有效，隔离"预训练推理能力"与"T2G 训练"各自贡献。
- **用定量指标验证 embedding 保持性**：补充 embedding 余弦相似度、KNN 保持率等，替代 t-SNE 定性图。

---

> **附：精读备注** —— 本文与同文件夹中 Thinking Pixel、LatentMorph 的关键区别：那两篇做的是 ==隐空间推理（latent reasoning）==——Thinking Pixel 在扩散 attention 层内做 MoE 递归精炼视觉 token，LatentMorph 在自回归生成的 KV cache 中注入隐式推理——==全程不解码成文本==，理论优势是避免信息损失。而 T2G 走了相反的路线：==用显式文本 CoT 推理==，解码成离散 token 再编码为 embedding 条件化 DiT，理论优势是可以直接利用 LLM 的世界知识（隐空间方法没有这个来源）。三者同属"把推理引入图像生成"，但技术路线（显式文本 CoT vs 隐空间精炼）和架构切入点（编码器 vs attention 层 vs KV cache）完全不同。一个值得追问的方向：==能否把 T2G 的显式推理（获取世界知识）与 LatentMorph / Thinking Pixel 的隐空间精炼（避免信息损失）结合==？比如先用 T2G 式的 LLM 推理获取世界知识，再在 DiT 内部用 latent reasoning 做视觉层面的迭代精炼。
