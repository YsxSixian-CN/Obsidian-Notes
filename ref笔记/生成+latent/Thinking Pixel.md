 # The Thinking Pixel: Recursive Sparse Reasoning in Multimodal Diffusion Latents

 >
> **论文信息**
> - **标题**: The Thinking Pixel: Recursive Sparse Reasoning in Multimodal Diffusion Latents
> - **作者**: Yuwei Sun, Yuxuan Yao, Hui Li, Siyu Zhu（¹ Shanghai Academy of AI for Science, ² Fudan University 复旦大学）
> - **发表时间**: 2026 年 4 月（arXiv:2604.25299v1）
> - **基座模型**: DiT-XL/2（class-conditioned）+ Stable Diffusion 3-medium（SD3，text-to-image）
> - **任务**: 扩散模型（Diffusion Model）中的递归式潜在推理，用于提升条件生成 / 文生图的语义对齐

---

## 1. 问题与背景

### 痛点：现有解决方案的缺陷

本文的研究对象是**扩散模型（Diffusion Models）**——即"大模型生成图"这一侧。作者认为，扩散模型虽然在 high-fidelity（高保真）数据合成上==***（图的精美程度，也就是图好不好看）***==已经很强，但其在 ==结构化、多步推理（structured multi-step reasoning）== 方面的能力，尤其是 ==text following（文本遵循 / prompt 对齐）== 能力 ***==（图能不能贴近提示的文本，也就是图听不听话）==***，仍然严重不足。具体痛点可以拆成三层：

#### (1) 扩散模型缺乏"递归式潜在推理"

语言模型那边早已用 ==Chain-of-Thought (CoT，思维链)==、==Test-time Latent Reasoning（测试时潜在推理）== 等策略，通过"显式生成中间推理步骤"或"递归地更新内部状态"来增强复杂理解。但==这类递归式 latent-step 推理几乎只停留在语言域，在 text-to-image 这类多模态生成任务里几乎无人探索==。

#### (2) 视觉 token 的"连续性"是迁移潜推理的根本障碍

作者一针见血地指出了迁移难在哪：

> 与离散的语言 token 不同，==视觉信息是连续的（continuous）、非离散的（non-discrete）==，无法像文字那样高效地在其潜在空间上"推理"；若强行递归处理，又会"computationally expensive and data-hungry"（计算昂贵、数据饥渴）。

这正是本文要解决的核心矛盾：**如何在扩散模型的连续视觉潜在空间里，引入类似 LLM 的递归推理，又不至于把算力和数据需求撑爆。**

#### (3) 现有 MMDiT 对条件信息的处理是"整块式（monolithic）"的

SD3 这类 ==Multimodal Diffusion Transformers (MMDiTs，多模态扩散 Transformer)== 把视觉与文本通过 joint attention（联合注意力）融合，但作者认为现有架构对条件信息的处理方式是"monolithic / largely monolithic"——即==一次性、整块处理，缺乏结构化、模块化的迭代精炼过程==，denoising（去噪）过程中留有改进空间。

### 核心假设

> **核心假设（来自模块化人类认知 + 稀疏激活）**：如果借鉴 ==人类多模态认知的模块化、自适应特性==（即 Global Workspace Theory，GWT，全局工作空间理论——不同专门模块通过通信瓶颈竞争、稀疏激活），在扩散 Transformer 的 joint attention 层里嵌入一个==可递归、稀疏激活的 mixture-of-experts（MoE，混合专家）组件==，让视觉 token 在多个 ==latent steps（潜在步骤）== 内被迭代精炼，那么：模型就能在==以极低的额外算力（轻量共享神经模块）==为代价，显著提升条件对齐 / 文本遵循能力，并把"递归潜推理"这一语言域的优势成功迁移到视觉生成。

### 该模型是否在其他模型基础上继续训练？

**是，且是典型的"继续训练 / 微调"路线，而非从零训练。**

 - **文生图侧**：在 ==预训练好的 Stable Diffusion 3-medium (SD3)== 权重上 fine-tune（微调）。具体做法是用 LoRA (Low-Rank Adaptation，低秩适配) 做轻量适配，只训练低秩增量 `ΔW = BA`，冻结原模型权重。
 - 关键证据：作者明确写了"text-to-image (T2I) generation task, we finetune models"（文末 "fine-tuning on pretrained SD3 weights"），且超参表里 LoRA rank=128、原参数标记为 frozen。所以**它不是一个独立从零训练的新模型，而是给现有扩散底座"加装"了一个递归稀疏推理插件。**

---

## 2. 概览和贡献

### 一句话定位

**本文是一个"递归稀疏推理插件"——在扩散模型（DiT / SD3）的 joint attention 层里，插入一个由 gating network 动态选路、稀疏激活若干轻量 LoRA 神经模块的递归组件，让视觉 token 在多个 latent steps 内被迭代精炼，从而以极低算力代价把"语言域的递归潜在推理"迁移到文生图的条件对齐上。**

### 核心贡献 (Key Contributions)

作者在 Introduction 中列出三方面贡献，我逐条解读其相对前人的创新：

> **贡献一：==专为视觉扩散模型设计的递归稀疏推理框架==**
> 提出 recursive sparse reasoning framework，面向 DiTs 与 SD3。核心是用 ==condition-guided routing（条件引导的路由）== 策略，对输入视觉 token 做迭代式模块化处理，以增强条件对齐。（Section 3.2）
>
> *创新点*：在此之前，latent reasoning 几乎只服务于语言模型（PonderNet、Tiny Networks、HRM、Test-time Latent Reasoning），即便延伸到多模态（CoCoVa、MCOUT），也是用于 VLM 的**理解/问答**，==没有任何工作把 latent reasoning 用于扩散模型的条件生成与 vision-text 对齐==。本文是首次填补这一空白。

> **贡献二：==针对"结构布局层"的稀疏激活 + 稀疏选路机制（MOE）==**
> 专门锁定 ==joint attention 中负责 structural layout（结构布局）的层==，让一组神经模块在多个 latent steps 上稀疏激活，选路同时条件化于：当前视觉 token、扩散 timestep、条件信息（类标签 / 复杂文本 prompt embedding）。（Section 3.3）
>
> *创新点*：不同于一般 MoE（如 LLaDA-MoE、DyDiT）只做"静态/逐层"的专家分配，本文把 ==MoE 与递归（recursion）==结合——同一组共享模块在递归的每一步被动态重选，并通过 ==Gumbel-Softmax 的 winner-takes-all（赢家通吃）梯度分配== 来诱导模块涌现出不同的专门化功能。

> **贡献三：==为连贯的递归 token 精炼定制的微调策略（Lora）==**
> 提出定制（tailored）的 fine-tuning 策略，使递归模型能高效适配，并在 GenEval / DPG 上逐级提升 text-visual alignment；此外还展示了该框架向 ==视觉导航任务（FrozenLake）== 迁移的潜力。
>
> *创新点*：发现并解决了一个关键工程问题——==反复把输入喂给冻结的 base model 会累积伪影、破坏生成质量==，因此设计"中间步骤全用 LoRA 递归、仅最后一步融合 frozen base 输出"的方案，防止递归结果偏离原始分布。

---

## 3. 模型方法
### 3.1 未加入Moe和Lora的推理过程
┌─────────────────────────────────────────────────┐
│ timestep = 50（纯噪声）                        
│   ┌──────────────────────────────────────┐      │
│   │ block 1 ... block 11（正常，没改动）  
│   ├──────────────────────────────────────┤      │
│   │ block 12：★ 创新在这里 ★          
│   ├──────────────────────────────────────┤      │
│   │ block 13 ... block 24（正常）         
│   └──────────────────────────────────────┘      │
│   → 输出去噪预测 → 去一点噪声                 
├─────────────────────────────────────────────────┤
│ timestep = 49（再跑一遍，block 12 又开会）  
│   ...                                            
└─────────────────────────────────────────────────┘
每一个dit block的内部细节：

![[photo/Thinking Pixel/14b68719ea59ecf2b33fe667749f932b.jpg]]
SD3 这类 MMDiT 用两条独立流（vision branch `x`、text branch `c`）分别处理视觉和文本，再用 joint attention（联合注意力） 统一两模态：先把两模态 token 拼成 `h = [x̃; c̃]`，过统一的多头注意力，再拆回各自流。

该联合注意力其实就是将两个模块拼接之后进行自注意力的操作，进行自注意力后再将视觉流和文本流分开。

### 3.2 创新推理部分

==1、创新操作的整体流程：==

更高效的 ==mixture-of-adapter（混合适配器）== 架构：递归组件 `θ_recursive` ==由 **M 个轻量神经模块** `{θ_adapter^m}` +== **==一个 gating network（门控网络）`θ_gate`（文中没有详细说明这个门控网络到底是个什么，应该是一个类似于MLP的网络==）** 组成，每步只稀疏激活其中一个模块。
┌─────────────────────────────────────────────────┐
│ timestep = 50（纯噪声）                        
│   ┌──────────────────────────────────────┐      │
│   │ block 1 ... block 11（正常，没改动）  
│   ├──────────────────────────────────────┤      │
│   │ block 12：★ 创新在这里 ★        
│   │   原本：开1次会
│   │   现在：
│   │     latent step 1：选专家2（用门控单元来选）→开会（进行Lora操作实现视觉流自注意力）
│   │     latent step 2：选专家4→开会
│   │     latent step n：末步融合 base model
│   ├──────────────────────────────────────┤      │
│   │ block 13 ... block 24（正常）         
│   └──────────────────────────────────────┘      │
│   → 输出去噪预测 → 去一点噪声                 
├─────────────────────────────────────────────────┤
│ timestep = 49（再跑一遍，block 12 又开 T 次会）  
│   ...                                            
└─────────────────────────────────────────────────┘


==2、门控单元的选路公式（式 5、6、7）==
每个 latent step 选一个模块 `m*`：
==推理时理想情况下 公式5：==
![[photo/Thinking Pixel/Pasted image 20260812181148.png|695]]
```
 y = timestep + text embedding
 P是选择m组件的概率
 当前潜在步骤的视觉标记 x^tlatent（其实就是视觉流的token，换了个叫法，因为在模型的内部，但却不是传统意义上的transformer 中的隐藏层，因此这块与latent reasoning中的隐藏层有很大区别）
```
==训练公式6，推理时公式7实现赢家通吃==
其中用 ==Gumbel-Softmax== 让硬选择（hard selection，只选一个）也能反传梯度
==argmax并不能做反向梯度传播，因此需要softmax进行概率的计算，但是直接做概率的计算不贴近argmax，加入噪声ε ~ Gumbel(0,1)能够使得本来要选择的专家的概率与落选专家的概率的差距拉大，从而更贴近argmax（公式5）的结果。==
![[photo/Thinking Pixel/Pasted image 20260812183952.png]]
梯度只流向被选中的那个专家，从而逼迫 M 个模块==涌现出彼此不同的专门化功能（specialization）==

> **competitive bottleneck（竞争性瓶颈）的设计意图**：只有视觉 token 被路由进模块，==完整文本 token 始终只参与 joint attention==。这人为制造了一个"瓶颈"：各神经模块必须在文本 embedding 引导下，竞争性地去挑选、整合最相关的视觉 token，从而在每步强化跨模态对齐。



==3、Lora操作实现联合注意力== Recursive Sparse Joint Attention（递归稀疏联合注意力）

进入 block 12 的 joint attention
│
│  原始视觉流 x̃（冻结参照）  原始文本流 c̃（冻结参照）
│
├─ latent step 1 ──────────────────────────────┐
│   ① 门控看 (ã_x^0, y) → 选专家 m₁              
│   ② 视觉流的自注意力QKV矩阵施加 (B¹·A¹)       LoRA                     
│   ③ ==和 c̃ 拼起来做 joint attention==              
│   ④ 得到 a_x¹                                   
│   ⑤ ã_x¹ = a_x¹ + x̃  （残差，回到原始）        
├─ latent step 2 ──────────────────────────────┤
│   ① 门控看 (ã_x¹, y) → 选专家 m₂         
│   ② 视觉流的自注意力QKV矩阵施加 (B²·A²)       LoRA                    
│   ③ 和 c̃ 拼起来做 joint attention       
│   ④ 得到 a_x²                               
│   ⑤ ã_x² = a_x² + x̃  （残差，回到原始）     
├─ ...（重复到 T-1 步）──────────────────────────┤
├─ latent step T（最后一步）─────────────────────┤
│   ① 门控看 (ã_x^(T-1), y) → 选专家 m_T          
│   ② 视觉流的自注意力QKV矩阵施加 (B^T·A^T)        LoRA                
│   ③ ★ 再加上 Ŵ·x̃（base model 输出）★          
│   ④ ==在加和之后和 c̃ 拼起来做 joint attention==              
│   ⑤ 得到 a_x^T（最终输出，不写残差）     
最后一步可以总结为：
$[a_x^T;a_c^T] = \mathrm{Attn} \left( B^T A^T \left( \alpha_x \mathrm{LN}(\tilde{a}_x^{T-1})+\beta_x \right) + \hat{W}\tilde{x}; \tilde{c} \right)$

└────────────────────────────────────────┘
      ↓
  走出 block 12，进入 block 13
每个block中的具体流程
```
x（视觉流）, c（文本流）
 ↓
modulation（MLP预测α, β, γ, δ, ϵ, ζ）
h = [x, c]
h ← h + γ · Attn(α·LN(h) + β)
h ← h + ζ · MLP(δ·LN(h) + ϵ)
h = [x̃, c̃]
 ↓
ã_x^0 = x̃
 ↓
latent step 1 ... Tlatent:
    门控单元根据ã_x^t选 LoRA expert
    做自注意力
    
    和固定文本流 c̃ 做 joint attention
    a_x^t = ã_x^t + x̃ 
 ↓
最终得到 a_x^T, a_c^T
 ↓
MLP进行归一化处理（具体方法文中没有说）
 ↓
输出到下一个 block
```


#### 用 LoRA 构建轻量模块
LoRA就是$\Delta W = BA$，它直接加到算视觉流的自注意力的QKV上面
```
 Q 投影：Ŵ_Q + B_Q A_Q
 K 投射：Ŵ_K + B_K A_K
 V 投影：Ŵ_V + B_V A_V
```
递归用 ==Low-Rank Adaptation (LoRA)== 实现：对 vision branch 的 Q/K/V 投影矩阵 `W ∈ {W_Q, W_K, W_V}` 加低秩增量 `ΔW = BA`，其中 `A ∈ R^(r×D), B ∈ R^(D×r)`，秩 `r ≪ D`（实验 r=128）。被选中的模块即一套被激活的 `{B^t, A^t}` 低秩参数，原参数 `Ŵ` 冻结。

这里不用过于担心残差会不会增大，因为每一个latent step是通过门控单元依据上一个ã_x来选择Lora专家的，并不是直接对ã_x进行累加，ã_x的作用仅仅是在下一个latent step作为上一步的视觉信息来调控Lora的选择，因此并不会累积残差，并且在到下一步选择Lora的门控单元之前会通过MLP做一遍LayerNorm的归一化处理，因此范数不会过大。


#### 关键工程洞察：为什么不能每步都过 frozen base？

> 作者在初始实验中发现：==如果每一步都把输入喂给冻结的 base model 反复处理，会破坏生成质量==——==因为反复暴露给 base model 的固定表示会引入== ==compounding artifacts（累积伪影）==。

对策（motivation 非常清晰）：**中间各 latent step 全部只用 LoRA adapter 输出做递归，冻结 base model 的输出==只在最后一步整合进去==。** 这样既允许递归逐级精炼适配，又==防止递归结果严重偏离原始分布空间==。

### 3.3 关键参数与数据集（合理性说明）

 - **专家数 / 递归步数**：M、T_latent ∈ {1, 2, 5}（见 Table 4）
 - **文生图**：用 ==MSCOCO 1000 张样本== 做微调，在 ==GenEval==（single/two object、counting、colors、color attr、position）和 ==DPG== 上评测。**用 1000 样本就能涨点，从侧面印证了"轻量递归适配"的低数据需求**，与痛点(2)中"data-hungry"的担忧形成呼应。
 - **硬件**：4× H800 80G。


==在训练时只训练门控和Lora，并且后面实验中尝试了1/2/5个Lora专家且专家个数与latent step个数一致，实验显示设置为2的时候是最好的，但这里面的槽点很大，2个专家就可以了也就是选择的时候只在这两个里面选，那其实Lora的选择设置MoE，也就是门控选择是一个有点低效的东西，并没有给模型更多的选择。==

==此外该篇文章并没有说明是用数据集里面的什么与模型里面的什么去进行的对齐训练，没有loss的公式。==

---

## 4. 实验

### 4.1 实验设置概览

作者在三类任务上验证框架的通用性，这是本文实验设计的一个亮点（不只在文生图上刷分）：

 1、MSCOCO


2、**文生图**（SD3-medium，GenEval / DPG）——验证在复杂文本对齐上的收益；
GenEval：是一个专门评价 text-to-image 模型 **prompt adherence / text following** 的 benchmark。

它不是问“图好不好看”，而是问：
> **prompt 里要求的物体、数量、颜色、位置，有没有被准确画出来？**

DPG：
DPG 也是 text-to-image 对齐 benchmark，和 GenEval 类似，但 prompt 更复杂，通常包含更多对象和属性，像一个“加难版 GenEval”。

3、**视觉导航**（FrozenLake）——验证递归潜推理的==泛化性 / 涌现能力==。
FrozenLake 是一个网格世界导航环境。图里大概有：

- 起点
- 终点
- 若干洞，掉进去就失败
- agent 需要从起点走到终点


对比方法：DiT-XL/2、SD3-medium，以及 ADM、LDM-4、U-ViT、DiffuSSM 等传统生成模型；并设计了"递归 / 调制 / 单层 vs 多层"的系统消融。

### 4.2 类别条件生成（Table 1）
**类别条件生成**（ImageNet，DiT-XL/2）——验证递归机制本身有效；
  ImageNet：
- **类别数**：1000 类，猫、狗、车、飞机等
- **训练集规模**：约 128 万张图（论文只说用了 ImageNet，没有说明是否用完整训练集）
- **论文评测规模**：生成 **50,000 张图**
- **任务形式**：class-conditioned generation（类别条件生成）
    - 不是输入一句话，而是输入一个类别标签，比如 `Golden Retriever`
    - ==模型生成这个类别的图像==

==这里**没有复杂文本 prompt**，只有类别标签。所以它考察的不是“听懂话”==，==而是：==
==**模型的基础生成能力：图像质量、多样性、类内分布是否真实。**==

==这个数据集在对比的时候先把图像送进一个预训练的 Inception 分类网络，取它的中间特征，再在特征空间里比较分布。==

指标：
FID：生成图整体分布和真实图分布像不像；越高越好
先对真实图像和生成图像分别提取 Inception 特征：
```
真实图像 → Inception features → 均值 μ_r，协方差 Σ_r
生成图像 → Inception features → 均值 μ_g，协方差 Σ_g
```
然后计算两个高斯分布之间的 Fréchet distance：
$\mathrm{FID} = \|\mu_r-\mu_g\|_2^2 + \mathrm{Tr} \left( \Sigma_r+\Sigma_g - 2(\Sigma_r\Sigma_g)^{1/2} \right)$
Tr表示矩阵迹（对角线元素之和）
该指标是判断整体分布的相似性的，fid越低，相似性越高。

sFID：空间布局是否自然，不只看物体，还看位置分布
该指标把 Inception 中间的 feature map 按空间位置展开，再在这些空间特征上计算类似 FID 的分布距离。更多衡量的是物体的空间排列、局部构图像不像真的。对空间布局更敏感。

IS：生成图像是否“类别明确 + 多样”
IS 用预训练分类器 \(p(y|x)\) 来评价生成图像。
公式：
$\mathrm{IS} = \exp \left( \mathbb{E}_{x \sim P_g} \left[ D_{\mathrm{KL}} \left( p(y|x) \| p(y) \right) \right] \right)$
其中：
- \(p(y|x)\)：给定一张生成图，分类器认为它属于各个类别的概率；
- \(p(y)\)：所有生成图像上的平均类别分布；
- $D_{\mathrm{KL}}$ 衡量两个分布的差异。偏差越小数值越大。
该指标越高证明生成图像的类别越准确。

Precision：生成样本是否落在真实数据分布内，近似“质量/真实性”
常见做法是基于 k-nearest neighbor mainfold：
对真实图像特征集合 $X_r$，构造它的 k-NN mainfold，记作 $M_k(X_r)$（这是一个区域，否则如果真的是K临近算法的话，那生成图像几乎不可能与集合里面的任一特征相符）。然后看生成图像特征 \(x_g\) 是否落在这个真实数据 manifold 内：
$\mathrm{Precision} = \frac{1}{N_g} \sum_{i=1}^{N_g} \mathbf{1} \left[ x_i^{g} \in M_k(X_r) \right]$
其中 $\mathbf{1}[\cdot]$ 是指示函数：条件成立为 1，否则为 0。

Recall：生成分布是否覆盖真实数据的多样性，近似“多样性”
公式：
$\mathrm{Recall} = \frac{1}{N_r} \sum_{i=1}^{N_r} \mathbf{1} \left[ x_i^{r} \in M_k(X_g) \right]$ 
也就是：拿真实图像特征看它是否落在生成图像的 manifold 里。

| Model       | Size(M)↓ | FID↓         | sFID↓        | IS↑            | Precision↑   | Recall↑      |
| ----------- | -------- | ------------ | ------------ | -------------- | ------------ | ------------ |
| **Ours**    | 675      | ==**2.27**== | 4.69         | ==**275.64**== | 0.82         | ==**0.62**== |
| DiT-XL/2    | 675      | 2.34         | 4.73         | 275.56         | 0.83         | 0.57         |
| ADM         | 608      | 4.59         | 5.25         | 186.87         | 0.82         | 0.52         |
| LDM-4       | 400      | 3.95         | –            | 178.22         | 0.81         | 0.55         |
| U-ViT-L/2   | 287      | 3.40         | 6.63         | 219.94         | 0.83         | 0.52         |
| U-ViT-H/2   | 501      | 2.29         | 5.68         | 263.88         | 0.82         | 0.57         |
| DiffuSSM-XL | 673      | 2.28         | ==**4.49**== | 259.13         | ==**0.86**== | 0.56         |
模型介绍：
U-Net 系扩散模型：ADM（用 U-Net 作为扩散模型的 denoising backbone。）、LDM-4（`LDM-4` 里的 `4` 指的是图像先被压缩到 latent space，空间分辨率大约缩小 4 倍，然后扩散过程在 latent space 中进行。）

Transformer 系扩散模型
DiT-XL/2（基座）、U-ViT-L/2和U-ViT-H/2（把所有输入都当作 token，包括图像 patch、时间步、类别标签等。）

/2的意思是把patch size设为2

State Space Model 系扩散模型
DiffuSSM-XL（用 **State Space Model，SSM** 替代 Transformer 的 attention。不是逐对 token 做 full attention，而是用状态空间机制建模序列依赖。）

本文方法
DiT-XL/2 + recursive sparse LoRA/MoE

**关键解读**：
 - **参数量与 DiT-XL/2 完全相同（675M）**，说明性能提升**不是靠堆参数**，而是靠递归结构本身——FID 2.27 vs 2.34，IS 275.64 vs 275.56，==Recall 0.62 vs 0.57（提升显著，说明生成多样性更好）==。
 - 在 sFID 和 precision 上不及 DiffuSSM-XL，说明递归机制对"空间分布质量（sFID）"和"精确率"并非全面占优。

### 4.3 潜在轨迹与专家路由分析（Figure 3、4）—— 本文最有洞察的实验
![[photo/Thinking Pixel/Pasted image 20260818010406.png]]
 - **Figure 3（latent trajectory）**：用 PCA 把一张图所有 token 在 5 步递归中的轨迹压缩可视化。==**在扩散早期（高噪声，timestep 0）各 token 轨迹高度一致（uniform processing）；到扩散后期（低噪声，timestep 250）轨迹发散成 patch-specific 的不同路径**==。这说明**神经模块的专门化是动态涌现的**——前期统一处理噪声结构，后期按图像区域做差异化精炼。
![[photo/Thinking Pixel/Pasted image 20260818010417.png]]
 - **Figure 4（expert routing frequency）**：对比两种门控输入。(a) 只用"当前视觉 token"→ 模块==无法跨 latent step 多样化==；(b) 加入"timestep + class label"后 → 各步骤模块激活明显分化。这==用数据证明了贡献二"三重条件化选路"的必要性==。

### 4.4 文生图：GenEval（Table 2）—— 主结果与消融
测试集介绍：**GenEval** 是一个专门评价 text-to-image 模型 **prompt adherence / text following** 的 benchmark。

它不是问“图好不好看”，而是问：

> **prompt 里要求的物体、数量、颜色、位置，有没有被准确画出来？**

对该数据集里面每个promote都生成4张图片，对每张生成图像，GenEval 给一个二值结果：

$y_{i,j} = \begin{cases} 1, & \text{第 } i \text{ 条 prompt 的第 } j \text{ 张图满足要求} \\ 0, & \text{否则} \end{cases}$

某个 task 的分数是：

$S_{\text{task}} = \frac{1}{|\mathcal{D}_{\text{task}}|} \sum_{(i,j)\in \mathcal{D}_{\text{task}}} y_{i,j}$


1、Single object
Prompt 形如：
> A photo of a dog.
metadata 要求：
```
{
  "class": "dog",
  "count": 1
}
```
Mask2Former 检测图像里有没有 `dog`。

2、Two objects
Prompt 形如：
> A photo of a dog and a bench.
metadata 要求：
```
{
  "include": [
    {"class": "dog", "count": 1},
    {"class": "bench", "count": 1}
  ]
}
```
判定是逻辑 AND：
$y = \mathbf{1} [ \#dog \ge 1 \land \#bench \ge 1 ]$
它测的是：
> 能否同时生成两个不同指定物体。

3、 Counting
Prompt 形如：
> A photo of three giraffes.
metadata 有两个条件：
```
{
  "include": [
    {"class": "giraffe", "count": 3}
  ],
  "exclude": [
    {"class": "giraffe", "count": 4}
  ]
}
```
这实际上要求：
\text{giraffe} = 3 

Counting 对检测器很敏感，因此 GenEval 官方把普通物体阈值设为 0.3，但 counting 阈值更严格，默认约 0.9，减少重复检测。

它测的是：
> 指定物体的数量是否准确。

4、Colors
Prompt 形如：
> A photo of a red car.
流程是：
1. Mask2Former 先检测出 `car` 的框；
2. 把框内区域裁出来；
3. 用 CLIP ViT-L-14 对裁剪区域做 zero-shot 颜色分类；
4. 颜色候选是：
```
red, orange, yellow, green, blue, purple,
pink, brown, black, white
```
CLIP 分类器会用类似模板：
```
a photo of a red car
a photo of a red-colored car
a photo of a red object
```
最后取相似度最大的颜色。
判定：
$y = \mathbf{1} [ \operatorname{argmax}_{c} \operatorname{CLIP}(c,\text{crop}) = \text{red} ]$
它测的是：
> 单个物体的颜色是否正确。

5、Color attribution
Prompt 形如：
> A photo of a red dog and two blue cats.
注意这里不只是“颜色识别”，而是“颜色和物体的绑定”。
metadata 要求：
```
[
  {"class": "dog", "count": 1, "color": "red"},
  {"class": "cats", "count": 2, "color": "blue"}
]
```
每个物体的框分别裁出来，分别分类颜色，然后所有条件 AND：
$y = \mathbf{1} [ \text{dog is red} \land \text{cats are blue} \land \text{counts correct} ]$

它测的是：
> 能不能把不同属性绑定到正确对象上，而不是把颜色串了。
这是 GenEval 里比较难的组合能力之一。

6、Position
Prompt 形如：
 **A photo of a dog left of a bench.**
Mask2Former 先检测两个物体的 bounding box：
- dog box
- bench box
然后计算**两个框中心点的相对位置。**
官方实现不是简单比较中心点，还带一个容忍带，避免两个物体接近时误判。
设：
- \(c_A\)：物体 A 的中心
- \(c_B\)：物体 B 的中心
- \(d_A,d_B\)：两个框的宽高
- \(p=0.1\)：position threshold
先算中心差：
$\Delta = c_A-c_B$
再扣除一个和物体尺寸有关的死区：
$\tilde{\Delta} = \max \left( |\Delta|-p(d_A+d_B),0 \right) \operatorname{sign}(\Delta)$
然后根据方向判断：
- 横向明显偏左：`left of`
- 横向明显偏右：`right of`
- 纵向明显偏上：`above`
- 纵向明显偏下：`below`
判定：
$y = \mathbf{1} [ \text{expected relation} \in \text{predicted relations} ]$
它测的是：
> 两个物体的相对空间关系是否正确。


| Model                                               | Overall       | Single obj | Two obj       | Counting      | Colors    | Color attr | Position  |
| --------------------------------------------------- | ------------- | ---------- | ------------- | ------------- | --------- | ---------- | --------- |
| SD3-medium                                          | 67.93         | 100.00     | 84.60         | 60.31         | 86.17     | 55.00      | 21.50     |
| SD3-medium + SFT（做与本文相同的SFT微调，只有一个Lora）             | 68.33         | 100.00     | 83.59         | 61.56         | 84.57     | 53.50      | 26.75     |
| Ours (w/o recursion)（单步latent，无递归，但有多个Lora专家）       | 69.88         | 99.38      | 84.85         | 59.06         | 86.97     | 55.00      | ==34.00== |
| Ours (w/o modulation)（<br>去掉递归中的 modulation 部分<br>） | 70.36         | 99.38      | 88.13         | 59.38         | ==88.30== | 56.00      | 31.00     |
| Ours (M=2, T=2) 中间层                                 | 70.66         | 100.00     | 86.35         | 60.31         | 85.04     | ==61.75==  | 30.50     |
| SD3-medium + SFT（多层）（在多个dit block 上面做训练）            | 69.55         | 99.38      | 87.12         | 59.69         | 85.64     | 55.25      | 30.25     |
| **Ours (M=2, T=2) 多层**                              | ==**71.18**== | ==100.00== | ==**89.65**== | ==**64.38**== | 84.31     | **61.00**  | 21.75     |

**关键解读**：
 - ==**Overall：67.93 (SD3) → 71.18 (Ours 多层)，提升 +3.25**==；即便单层也有 70.66。
 - ==**Counting（计数）涨幅最大：60.31 → 64.38（+4.07）**==——这正是"组合关系理解"最吃力的维度，递归推理收益最明显，符合贡献动机。
 - ==**Color attr（颜色属性）：55.00 → 61.00（+6.0）**==，也是组合对齐的体现。
 - 消融证明 ==递归（recursion）与调制（modulation）各自独立有效==：去掉 recursion 降到 69.88，去掉 modulation 降到 70.36，两者叠加到 70.66/71.18。
 - ==**多层 > 单层**==：把递归插到 SD3 的第 4/8/12 层比只插第 12 层更好，说明"递归深度"在结构布局上有累积收益。

### 4.5 文生图：DPG（Table 3）
测试集介绍：DPG 也是 text-to-image 对齐 benchmark，和 GenEval 类似，但 prompt 更复杂，通常包含更多对象和属性，像一个“加难版 GenEval”。

DPG 官方数据有：
- **1065 条 prompt**
- **14392 个 proposition / yes-no 问题**
- 通常每条 prompt 生成 4 张图，拼成 2×2 grid

把一条复杂 prompt 拆成很多个可验证的小命题，再==用 VQA 模型逐条问“这张图里是否满足？”==

1、Entity
Entity 类问题主要包括：
- `entity - whole`：这个物体是否存在
- `entity - state`：物体是否处于某种状态
- `entity - part`：物体某个部位是否存在
例如：
```
Is there a raccoon?
Is the raccoon elderly?
Does the raccoon have a top hat?
```
它测的是基本实体和实体状态。

2、Attribute
Attribute 类包括：
- color
- texture
- size
- shape
- other
例如：
```
Are the petals vibrant purple?
Are the leaves lush?
Are the flowers small?
Are the bench legs curved?
Are the glasses horn-rimmed?
```
它测的是物体属性是否正确。

3、Relation
Relation 分成：
- spatial relation
- non-spatial relation
例如：
```
Are the glasses floating in the space?
Is the piano lid open?
```
它测的是实体之间或实体内部的关系是否正确。

4、Global
Global 是整体性判断，例如：
```
Is this a detailed painting?
```
它关心整张图的风格、类型、全局构图性质。

5、Other
Other 主要包括：
- count
- text
例如：
```
Are there three pickup trucks?
Are the letters spelling out "PEACE"?
```

| Model               | Overall       | Entity        | Attribute     | Relation  | Global        | Other         |
| ------------------- | ------------- | ------------- | ------------- | --------- | ------------- | ------------- |
| SD3-medium          | 85.65         | 90.24         | 87.39         | 92.15     | 85.71         | 80.40         |
| SD3-medium + SFT    | 85.72         | 89.90         | 88.14         | ==92.80== | 85.51         | 80.72         |
| Ours (M=2, T=2)     | 85.31         | 89.97         | 87.63         | 91.61     | **87.23**     | ==**84.40**== |
| **Ours (M=5, T=5)** | ==**85.88**== | ==**90.39**== | ==**88.34**== | 91.53     | ==**88.15**== | 82.80         |

**Entity**物体是否出现
**Attribute**属性是否正确，如颜色、大小、状态
**Relation**物体之间关系是否正确，如左右、上下、在旁边
**Global**全局构图是否满足 prompt**Other**其他细节要求

**关键解读**：Ours (M=5, T=5) Overall 85.88 为最佳，Global 88.15、Attribute 88.34 均领先；但 ==Relation（关系）反而略降（92.15 → 91.53）==，提示递归对"关系型语义"的增益不稳定（这点我在局限性里会展开）。

### 4.6 图表综合解读

 - **Figure 1（架构图）**：展示递归稀疏组件如何嵌入 SD3 的 MMDiT block——视觉 token 在 sparse attention / 多个神经模块间循环，每个 latent step 与文本 branch 做 joint attention 逐步精炼，最终产出"better aligned"的视觉生成。
 - **Figure 2（DiT 生成样例）**：递归方法生成的物体==纹理更丰富、背景细节更细腻==。
 - **Figure 5（SD3 vs Ours，1024×1024）**：定性对比中，SD3 经常漏掉 prompt 细节（如"四只长颈鹿""红狗+两只蓝猫+电视""鸡上面的钥匙"），而 Ours 能正确反映这些细粒度组合，直观佐证 text alignment 的提升。

---

## 5. 局限性与未来方向

### 作者自承的不足

 1. **递归深度未必最优**：作者承认 ==framework may not guarantee optimal latent computation depth during longer recursions==——即没有机制来判定"何时该停止潜在推理"。他们明确建议未来引入 ==halting mechanism（停机机制）==（类似 PonderNet 的"学会停机"）以提升效率。
 2. **跨模态 / 跨架构泛化未验证**：方法只在视觉扩散模型上验证，==对音频生成等其他模态、对更广架构的适用性仍待研究==，且 gating policy 很可能需要针对不同模型配置重新适配。
 3. **安全提示**：作者指出递归框架==可能放大误导性视觉内容（amplify misleading visual content）==，建议部署时配合 fairness audit（公平性审计）作为安全护栏。

### 作为专家，我认为还有这些盲点

 - **增益幅度偏小、缺统计显著性**：ImageNet 上 FID 仅 2.27 vs 2.34（+0.07），GenEval Overall +3.25、部分子任务（Two obj、Colors、Position）甚至不升反降；==全文没有方差/误差棒、没有多次运行==，小幅度提升是否稳定存疑。
 - **Relation 维度不升反降的矛盾未被解释**：DPG 的 Relation 从 92.15 掉到 91.53，GenEval 多层方案的 Position 也从 30.50 掉到 21.75。==递归推理本应最受益于"组合关系"，却在关系类指标上退化==，作者既未讨论也未给出应对，逻辑上有缺口。
 - **"递归"与"MoE 专家专门化"的贡献被混在一起**：消融（Table 2）只能说明 recursion / modulation 各自有效，但==没有分离"多次递归步"和"多个专家"两个维度==的独立贡献——例如固定 M=1、只增 T，或固定 T=1、只增 M 的网格缺失，难以断定到底是"算力深度"还是"专家多样性"在起作用。
 - **专家数太少，专门化结论较弱**：M 最多到 5，"specialization 涌现"主要靠 Figure 3/4 的可视化佐证；缺少定量指标（如专家负载均衡度、路由熵）来严谨度量专门化程度。
 - **FrozenLake 实验说服力有限**：导航部分是"simplified"环境，且作者自承存在==大量失败案例（掉进洞、走出训练集外的对角动作）==，更像概念验证而非有力证据；"emergent ability"的措辞偏强。
 - **未与同期 latent-reasoning 多模态方法直接对比**：Related Work 提到 CoCoVa、MCOUT 等，但实验里==完全没有横向对比==，相对前人方法的真实增量难以量化。
 - **"条件化选路"的必要性论证是自我对比**：Figure 4 只比较"是否加 timestep+label"，未对比其他条件化方式（如只加 timestep、只加 label），三重条件化的最优性论证不够严密。
 - **计算开销的定量缺失**：全文反复强调"lightweight / alleviates computational cost"，却==没给出 FLOPs / 推理时延 / 显存的对比数字==，"省算力"的卖点缺乏硬证据。

### 对它的启发（可延伸的实验思路）

 - **引入 halting mechanism**：参考 PonderNet，让 gating network 同时输出"停机概率"，按任务/噪声水平自适应决定递归步数，直接回应作者承认的"深度未必最优"。
 - **拆解递归 vs 专家的网格消融**：(M × T) 完整网格，定位真正的收益来源；并补方差与多次种子。
 - **用路由熵 / 负载均衡定量度量 specialization**，把 Figure 3/4 的"可视化直觉"升级为可比较的指标。
 - **修复 Relation 退化**：对关系类语义（位置、相对关系）单独加权或引入关系专门的专家，观察是否能把 DPG-Relation 拉回正增长。
 - **补足算力账本**：报告 FLOPs / 推理延迟 / 显存，正面回答"轻量"这一核心 selling point。

---

> **附：精读备注** —— 本文与同文件夹中 DeepLatent / LanteRn / LVR / SLVR 等笔记的关键区别：那些工作做的是 ==VLM（视觉-语言模型）== 的 latent reasoning（推理/问答阶段生成潜在 token）；而本文做的是 ==扩散生成模型== 的 latent reasoning——在 ==denoising 去噪过程== 内、对视觉 token 做==递归迭代精炼==。两者同属"latent reasoning in visual generation"，但技术路线（MoE 适配器递归 vs 自回归 latent token 生成）与目标阶段（生成去噪 vs 推理问答）完全不同。后续提问欢迎针对这点展开。
