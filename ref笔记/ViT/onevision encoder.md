# OneVision-Encoder: Codec-Aligned Sparsity as a Foundational Principle for Multimodal Intelligence

> **论文信息**
> - **标题** OneVision-Encoder: Codec-Aligned Sparsity as a Foundational Principle for Multimodal Intelligence
> - **作者** Feilong Tang、Xiang An、Yunyao Yan、Yin Xie、Bin Qin、Kaicheng Yang、Yifei Shen、Yuanhan Zhang、Chunyuan Li、Shikun Feng、Changrui Chen、Huajie Tan、Ming Hu、Manyuan Zhang、Bo Li、Ziyong Feng、Ziwei Liu、Zongyuan Ge、Jiankang Deng（Glint Lab、AIM for Health Lab、MVP Lab）
> - **发表时间** 2026 年 2 月，arXiv:2602.08683v3（arXiv 版本记录为 2 月 26 日，PDF 首页署期为 2 月 27 日）
> - **基座模型** 共享参数的 OneVision-Encoder ViT-L/14。离线聚类用冻结的 MetaCLIP-H/14 教师。语言适配和问答评测分别接入 Qwen3-1.7B 和 Qwen3-4B-Instruct2507。
> - **任务** 在固定视觉 token 预算下联合学习图像和视频表征，并评估其对视频分类、多模态问答和文档理解的迁移能力。
> - **原文** [arXiv v3](https://arxiv.org/abs/2602.08683v3) · [作者代码](https://github.com/EvolvingLMMs-Lab/OneVision-Encoder)

---

## 1. 问题与背景

### 痛点

- **帧采样同时决定时间覆盖和计算量。** SigLIP2、DINOv3 等帧式骨干在本文的视频评测中，均匀抽帧后编码整张空间网格。预算少时会漏掉跳水的姿态过渡，预算高时又会一遍遍编码几乎没变的背景。要解决的是 ==时间采得密、空间看得有选择==。
- **通用 token 压缩缺少视频预测结构。** PatchDropout 随机删 patch，ToMe 用特征相似度合并 token。这些信号与视频里的参考帧、局部位移、预测失败区域没有直接对应。OneVision 从 codec 侧的数据入手，在 ViT 前就确定可见 patch。
- **不同预训练目标塑造不同表征。** MAE 重建像素，V-JEPA 预测特征，CLIP/SigLIP 系列用图文配对做对比。本文沿用 MLCD 的聚类判别思路，希望多个视觉概念可以共同监督一个样本，并把这种监督从静态物体扩展到视频动作。

### 核心假设

> I 帧提供全局场景和静态物体，P 帧的运动与预测残差标记可能有价值的时序变化。若保留 I 帧全图，并把 P 帧的 token 优先分配给高分区域，ViT 可以在相同 token 预算下观察更多时刻。运动与残差是==语义证据的代理信号==，其有效性需要由下游任务验证。

![[photo/onevision encoder/fig-01-codec-principle.png]]

*Fig. 1 · PDF 第 2 页。* 左侧是压缩视频的预测结构，右侧是用三维位置和双向注意力整合线索的编码器。图中的码流是选块线索的来源。具体送入 ViT 的像素见 §3.2。

### 训练来源

OV-Encoder 的第一阶段在图像上预训练自己的 ViT，第二阶段沿用该权重，加入 OCR 和视频。第一阶段 ViT 的权重初始化文中未提及。冻结的 MetaCLIP 教师给样本生成聚类伪标签，文中将它作为独立特征提取器。两阶段分别报告 13B 和 4B 次样本训练量，数据来源规模见 Table 1。语言版在此基础上另做 caption 对齐，之后与其他编码器进入下游指令微调。

---

## 2. 概览和贡献

### 一句话定位

把视频 ViT 的输入单位从整帧改成带原始时空坐标的稀疏 RGB patch，用运动与预测残差挑选 P 帧 patch，再用统一的聚类判别目标训练图像和视频骨干。

### 核心贡献 (Key Contributions)

> **贡献一｜把预算从帧级下放到 patch 级。** 均匀抽帧在少数时刻保留整张图。Codec Patchification 保留 I 帧作为上下文锚点，并在 P 帧之间分配稀疏 patch。同样的 2,048 个 token，在 224 分辨率时可覆盖来自 64 帧的线索，或供 8 张密集帧使用。

> **贡献二｜把三类输入交给同一个 ViT。** 密集抽帧通常产生规整时空网格。这里用 ==3D RoPE（三维旋转位置编码）== 表示实际帧偏移、分块偏移或单图坐标，让编码器在同一套注意力参数下处理稀疏视频、分段采样视频和静态图像。

> **贡献三｜把图像聚类监督扩展到视频。** MLCD 用多个类别中心监督一个图像表示。本文再用多帧特征建立视频中心库，以同一个骨干学习物体与动作，并用语言问答和冻结骨干分类分别检验迁移效果。

---

## 3. 模型方法

### 3.1 总体训练方法

![[photo/onevision encoder/fig-02-framework.png]]

*Fig. 2 · PDF 第 5 页。* 左侧三种输入各自 patchify，再进入同一个编码器。右侧由池化后的图像或视频表示对离线中心做正负判别。图中的 64 帧到 2,048 token 是 224 分辨率下的示例。

| 顺序 | 学什么 | 参数与衔接 |
| --- | --- | --- |
| 离线构建伪标签 | 用图像和短视频特征建立概念中心库，OCR 图像另外生成词级标签 | 运行冻结的 MetaCLIP 教师，标签供后续预训练 |
| 视觉预训练 Stage 1 | 用图像聚类学习物体、外观和类别 | 更新共享 ViT 与训练头 |
| 视觉预训练 Stage 2 | 继续训练物体表征，引入视频动作和 OCR 监督 | 从 Stage 1 继续训练，共享 ViT 按数据类型计算损失并汇总 |
| 下游语言适配与指令微调 | 把视觉表征接给 LLM，完成图像或视频问答 | 语言适配得到 OV-Encoder-Lang，后续以共同 LLM 比较各视觉骨干。下游各阶段的冻结范围见 §3.4 |

冻结骨干的 attentive probe 是另一条评估路径，只训练下游注意力分类头。论文流程没有强化学习阶段。

![[photo/onevision encoder/table-07-vit-config.png]]

*Table 7 · PDF 第 19 页。* ViT-L/14 使用 24 层、宽度 1,024、16 个注意力头、14 × 14 patch、4 倍 MLP 扩张和 Flash Attention 2。3D RoPE 的 T:H:W 配置为 4:6:6。可见 token 进入双向注意力，I/P 的区别体现在输入选择和坐标上。

### 3.2 推理流程

#### 从视频码流到稀疏 RGB token

1. **建立参考上下文。** 在论文的 HEVC（高效视频编码）训练设置中，用 GOP（图像组）组织片段，每个 GOP 以一张 I 帧开头，后面跟 P 帧。I 帧保留完整的空间网格。
2. **计算 P 帧 patch 分数。** 将可变大小编码单元的运动向量广播到覆盖像素，取位移模长。把亮度预测残差解码到像素域，得到残差能量。对每个 ViT patch 聚合这两种量并融合成显著性分数。融合权重和归一化口径文中未提及。
3. **选择并打包。** 按显著性保留 P 帧的候选位置，取对应的==解码后 RGB patch==，保留原时空索引，再和 I 帧 patch 合并。运动向量和残差参与排序，ViT 接收 RGB 内容和位置。§2.1 用逐 P 帧固定比例描述选择，§4.1 用整片固定预算描述默认训练配置，附录 §8 写跨帧全局 Top-K。文中未交代三种表述如何衔接，以及最低每帧配额。

![[photo/onevision encoder/table-08-codec-selection.png]]

*Table 8 · PDF 第 19 页。* 附录列出的实现顺序是运动提取、残差提取、能量融合、全局 Top-K 和稀疏编码，还提到相机运动补偿，具体补偿方法文中未提及。

```text
P0 = (H / p) × (W / p)                                  # 每帧完整 patch 数
F_GOP = Patchify(I) ⊕ Concat_τ Patchify(DecodedRGB(P_τ))[Ω_τ]
M_clip = Σ_GOP (P0 + Σ_τ |Ω_τ|)

默认视觉预训练：64 帧，224 × 224，p = 14，P0 = 256
完整 I 帧：2 × 256 = 512 tokens
稀疏 P 帧：1,536 tokens
全片保留：2,048 / (64 × 256) = 12.5%，减少 87.5%
```

上述预算对应 §2.2 的 Eq. (2)–(3) 和 §4.1 的训练实例。LMM 评测从原视频全程均匀取 64 个候选时间点，从原始 bitstream 提取信号并保留原 GOP，论文说明测试视频不重新编码。对比预算等于同设置下密集编码 8 帧的预算，见 §4.2.1。较小的 2,048 token 例子对应 224 分辨率的配置。

#### 统一位置与输出

![[photo/onevision encoder/fig-04-3d-rope.png]]

*Fig. 4 · PDF 第 7 页。* 左图描述稀疏 I/P 序列，中图描述分块采样，右图为静态图。灰色或缺省网格在图中表示时间采样或选择结构。附录把视频映射到 64 帧虚拟时间网格，并用 visible indices（可见索引）保留所选位置。§2.5 将 chunk-wise 的时间偏移写成 chunk 索引差，附录以虚拟网格描述采样帧之间的间隔，映射公式文中未提及。

```text
Codec 视频：Δp = (t_i − t_j, x_i − x_j, y_i − y_j)
分块视频：  Δp = (c_i − c_j, x_i − x_j, y_i − y_j)
静态图像：  Δp = (0,         x_i − x_j, y_i − y_j)
```

分块路径从各等长时间段各随机取一帧，再编码该帧的完整网格。单图按行切块，时间坐标固定。ViT 对保留的序列前向一次。Eq. (6) 把输出写成逐 token 特征，经线性投影后可由 SigLIP 式多头注意力池化得到全局表示。分类探针输出类分数，LMM 路径输出文本答案。聚类中心、OCR 标签和指令参考答案都在训练阶段提供。推理时 Codec 路径需要从输入视频取得可见索引，LLM 生成的具体停止参数文中未提及。

### 3.3 视觉预训练：伪标签、训练方法与损失

**监督从哪里来。** LAION 和 COYO 先用并查集去重。冻结的 metaclip-h14-fullcc2.5b 提取图像表征，离线聚类成 200 万个中心，每张图用最近 10 个中心作为正标签。OBELICS 与 Zero250M 经 PaddleOCR 和分词产生文字监督，§3 报告每图 100 个标签。视频用同一教师逐帧提特征，先逐帧 L2 归一化，再沿特征维拼接，最后对整段再归一化。聚成 40 万个视频中心，每段同样取最近 10 个。§2.3 对聚类输入称 16 帧，§3 的数据处理写固定 8 帧，二者对应关系文中未提及。这里的教师抽帧与学生视觉预训练的 64 帧配置是两个环节。

![[photo/onevision encoder/fig-03-cluster-discrimination.png]]

*Fig. 3(a)–(b) · PDF 第 6 页。* 左侧为图文样本间的批内对比，右侧为样本与全局概念中心的判别。图像与视频中心组成概念库，负中心从对应粒度抽样。每条样本可以同时拥有多个正关联。

```text
离线聚类（Eq. 7–8），对 m ∈ {obj, vid} 分别求解：
C_m = argmin_{c_1,…,c_Km} Σ_i min_k ||e_teacher[i] − c_k||²

训练（Eq. 6、9）：
Z_i   = ViT(F_i)                    # 逐 token 表征
e_i   = AttentivePooling(Z_i W)     # 图像或视频级表示
s_ik  = e_i · c_k^m                # 样本和该粒度中心的点积
y_ik  = +1（正中心）或 −1（负中心）
L     = Σ_m E_{(i,k)∼C_m} log(1 + exp(−y_ik × s_ik))
```

这是样本–中心对上的多标签 logistic 损失，监督落在池化后的样本表示。正中心的分数被推高，抽到的负中心分数被压低。论文写各数据类型分别算 loss 再汇总。Eq. (9) 只展开物体和运动两种粒度，OCR 分支的具体损失、跨任务权重、训练中中心如何参数化或更新，文中未提及。

| 设置 | Stage 1 | Stage 2 |
| --- | --- | --- |
| 样本处理量 | 13B，仅图像 | 4B，加入视频和 OCR，视频与图像采样比 1:1 |
| 分辨率 | 图像 224 | 图像 448，视频 224 |
| 优化 | AdamW，学习率 0.001，权重衰减 0.2 | 学习率 0.0001 |
| 中心监督 | 200 万图像中心，10 个正中心，负中心采样比例 0.1 | 引入视频中心与 OCR；逐类型汇总损失 |
| 预训练资源 | 两阶段预训练共用的实验配置为 128 张 A800（16 × 8） | 同左 |

![[photo/onevision encoder/table-09-video-batch.png]]

*Table 9 · PDF 第 20 页。* 视频批次含 50% Codec、37.5% 分段采帧、12.5% 纵向拼帧。表里 Codec 路径的输出形状是 8 张 224 图的张量尺寸，§4.1 描述的是其 64 帧来源和 2,048 token 预算，因此统计实际观察时刻时应追踪 visible indices。

### 3.4 SFT 与语言对齐：训练方法、数据与损失

![[photo/onevision encoder/fig-07-lmm-evaluation.png]]

*Fig. 7 · PDF 第 20 页。* Path A 把基础 OV-Encoder 与 SigLIP2 放到共同的指令语料下。Path B 先生成 OV-Encoder-Lang，再将它与从 Qwen3-VL-4B 提取的 Qwen3-ViT 接到共同下游设置。图中的箭头区分语言适配来源与最终问答比较。

- **语言适配。** 将预训练后的 OV-Encoder 接入 Qwen3-1.7B，沿 LLaVA-OneVision-1.5 做 Stage 1 和 Stage 1.5，适配原生分辨率的多模态输入。随后取出视觉骨干作为 OV-Encoder-Lang。Fig. 7 标出约 100B caption tokens。
- **下游对齐与指令微调。** §4.2 把测试 LMM 的训练概括为先对齐、再做指令微调，默认语言骨干为 Qwen3-4B-Instruct2507。语料约 1.5M 条，包含 740K 条 LLaVA-Next 单图指令和 800K 条 LLaVA-Next-Videos 项目。监督目标为指令对应的文本回答。Path B 图中只标出共同的 LLaVA-Next-Videos 指令阶段，正文又给出两来源总量，文中未逐路径列出实际样本清单。
- **复现所需信息。** 论文保持下游语言模型架构一致。连接器结构、各阶段冻结或更新哪些参数、损失公式及监督 mask、各阶段学习率与训练步数，本文未逐项交代。视觉预训练阶段的 Eq. (9) 对应聚类监督。

---

## 4. 实验

### 4.1 数据集与评估设置

#### 视觉预训练数据

![[photo/onevision encoder/table-01-pretraining-data.png]]

*Table 1 · PDF 第 8 页。* 表列约 694M 图像和 101M 视频来源样本，按行求和约 795M。图像以 LAION、COYO 网络图为主，另有 OBELICS、Zero250M 与 ImageNet-21K。视频主要来自 HowTo100M、Panda-70M，辅以 Kinetics-710、SSV2 动作数据。表内规模与两阶段的 13B、4B 次样本训练量是不同统计口径。各数据源的重复采样次数、预训练验证集规模，以及与下游测试的去重规则文中未提及。

#### LMM 问答（Table 2）

- **文档与图表。** ChartQA 给图表和问题，要求读取数值或计算关系，数字题允许一定误差。DocVQA 从文档页和问题中抽取短答案，InfoVQA 还需在信息图里结合文字和布局找答案，两者通常按 ANLS（归一化编辑相似度）给分。AI2D 给科学图示及选项，以选中正确选项为准。OCRBench 和 OCRBench v2 覆盖文本识别及依赖读字的问答，按各自协议累计或聚合得分。表中 OCRBench 原版是原始分。本文用 LMMs-Eval 默认提示，具体任务配置版本文中未提及。[LMMs-Eval 任务列表](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/main/docs/advanced/current_tasks.md) · [相关指标的评估说明](https://aclanthology.org/2025.findings-acl.474.pdf#page=5)
- **通用图像理解。** MMBench-EN 测英文多项选择的感知与推理，MMStar 测依赖图像证据的综合能力，RealWorldQA 聚焦现实场景的方位、关系和物体判断。输入为图像和题目，按任务规则核对选项或短答案。
- **视频理解。** MVBench 测动作及低阶时序感知，NExT-QA (MC) 测动作、因果和先后关系，Perception Test 的问答任务关注记忆、物理和语义等线索。MLVU-dev、VideoMME 和 LongVideoBench-Val-Video 侧重较长视频的跨时段找证据，TOMATO 专门测视觉时序推理。输入为视频和问题，选项题以命中正确选项计分。音频或字幕设置、部分任务的精确 split 与样本量文中未提及。[Perception Test](https://arxiv.org/abs/2305.13786) · [TOMATO](https://arxiv.org/abs/2410.23266)
- **评测边界。** 下游训练使用 §3.4 的指令语料，测试按 Table 2 列出的公开任务。文中未单独构造未见版式、未见难度、跨 codec 或跨码率测试。测试时 Codec 的额外输入来自视频自带码流，聚类伪标签和 OCR 教师都属于训练监督。

#### Attentive probing（注意力探针，Table 4–6）

冻结视觉骨干，用各下游任务的标签训练相同结构的多头注意力分类器。测试只做一个时间 crop 和一个空间 crop，表中按 Top-1 accuracy（首选类别答对的比例）报告。SSV2 测物体交互时序，Diving48 测 48 类细粒度跳水动作，Kinetics-400 和 HMDB51 测通用动作。CharadesEgo 面向第一、第三视角的日常活动，EPIC-KITCHENS-100 给第一视角厨房片段，分别判动词和名词。Perception Test 原基准含多类任务，此处如何转为分类、CharadesEgo 的多标签如何处理、各探针的训练和测试 split，文中未提及。表的 Avg 是 7 个数据集产生的 8 个分数列的平均值，Epic 的动词和名词各占一列。[Perception Test 任务说明](https://github.com/google-deepmind/perception_test)

### 4.2 对比模型与比较条件

- **基础 OV-Encoder 的 Codec / Frame。** 两路使用同一 ViT-L/14 设计和共享训练路线。Codec 把 token 分散到更多时刻，Frame 向较少帧分配完整的空间网格。这组对比最接近回答换输入策略的收益，但候选帧数、时间位置与空间覆盖同时变化。
- **LMM 对 SigLIP2。** Table 2 使用 siglip2-so400m-patch16-naflex。它代表已有图文对比预训练和逐帧网格路线。作者用同一 Qwen3-4B-Instruct2507 做下游对比，报告指令语料、训练日程、解码和视觉 token 预算一致。原生逐帧分辨率仍有差别，OV 为 504 × 504，SigLIP2 与 Qwen3-ViT 为 512 × 512。
- **LMM 对 Qwen3-ViT。** 用从 Qwen3-VL-4B 提取的视觉骨干作对照，并与经过额外 caption 对齐的 OV-Encoder-Lang 一同跑下游微调（Fig. 7 Path B）。报告的约 100B 与超过 2.1T 文本 token 来自不同上游训练，后者计入 caption 和 instruction-aligned tokens。两侧上游数据构成、优化预算和模型训练阶段不同。
- **冻结骨干对比。** CLIP、SigLIP、MetaCLIP/2 代表语言监督，DINOv3 代表自监督表征，AIMv2 代表多模态自回归预训练。Table 4 的结果由作者在共同探针结构、训练轮数和优化设置下评估。分辨率、patch 尺寸、预训练监督各异。表列 DINOv3 为 ViT-L/14，官方公开 Large checkpoint 为 ViT-L/16，论文未给足信息确定被评估的权重与 token 网格如何构建。[DINOv3 官方模型卡](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
- **预算口径。** Table 4 的 8/16 帧指密集采帧基线，对应 2,048/4,096 个 patch。Codec 候选视频长 64 帧。§4.3 的 Input Configuration 段落还写两种 OV 设置共同使用 512 token，与 Table 4 的列组预算不同。下文按各表明确标出的预算读数。

### 4.3 主实验

#### 语言探针：视频收益最集中，图像收益随任务而变

检验视觉骨干接到同一语言架构后，能否把更密的时序证据转化为正确答案，同时保留文档和图像理解能力。

![[photo/onevision encoder/table-02-multimodal-probe.png]]

*Table 2 · PDF 第 10 页。* 左两列为语言对齐后的 OV-Encoder-Lang 与 Qwen3-ViT，右三列为直接进入共同指令微调的基础 OV 两种输入和 SigLIP2。以下差值以原表为准。

- **视频，同组对 Qwen3-ViT。** 7 项简单平均为 52.11 对 48.03，==提升 4.09 个百分点==。VideoMME +6.9，LongVideoBench +6.6，NExT-QA +6.0。TOMATO 为 21.8 对 22.2，下降 0.4 个百分点，7 项中 6 项更高。
- **视频，同组对 SigLIP2 与 Frame。** 基础 OV-Codec 均分 51.51，相比 SigLIP2 的 48.07 高 3.44 个百分点，相比 OV-Frame 的 49.20 高 2.31 个百分点。VideoMME 比 OV-Frame 高 4.1 个百分点，MLVU-dev 则低 3.1 个百分点，也低于同组 SigLIP2。OV-Frame 的 MLVU-dev 得分 49.4 是表中最高。
- **图像和文档。** OV-Lang 对 Qwen3-ViT 在 RealWorldQA +2.8、InfoVQA +2.6 分，DocVQA −1.9 分，OCRBench 657 对 706（−49 原始分），MMStar 持平。基础 OV-Codec 比 SigLIP2 的 DocVQA 高 3.4 分，AI2D 低 2.9 分。强项偏向特定任务，语言适配后的总体结果包含不同上游训练的影响。

#### 冻结探针：固定 patch 预算下的动作表征

检验动作分类收益能否在冻结骨干、不接 LLM 的情况下出现，并用同骨干 Frame 与外部预训练方法作对照。

![[photo/onevision encoder/table-04-attentive-probe.png]]

*Table 4 · PDF 第 12 页。* 各预算组共八个分数列。以原表的百分点比较，不将其换算成相对增长率。

- **2,048 patch。** OV-Codec 平均 60.2，较 OV-Frame 58.4 高 1.8，较最强外部平均 DINOv3 58.0 高 2.2。Diving48 达到 67.2，较 OV-Frame +9.6、DINOv3 +8.6、SigLIP2 ==+17.1 个百分点==。DINOv3 在 CharadesEgo（13.2 对 12.3）和 Epic-Verb（62.5 对 62.3）仍更高。摘要中对 DINOv3 的 +8.1 与表值相减的 +8.6 不一致。
- **4,096 patch。** OV-Codec 平均 61.5，较 OV-Frame +1.6、DINOv3 +2.4。Diving48 为 69.4，较 OV-Frame +6.2、DINOv3 +8.1、SigLIP2 +12.7 个百分点。DINOv3 的 CharadesEgo 仍更高，Epic-Noun 由 OV-Frame 以 54.5 略高于 Codec 的 54.4。

### 4.4 其他实验

#### 图像预训练与图像/视频混合预训练

Table 3 对同架构的 Stage 1 与 Stage 2 做下游图像任务比较，表注写相同数据规模。Stage 2 一并引入 OCR、视频和视频 patchification，§4.1 的常规训练配置还改变学习率与图像分辨率。表注未给出这组对照各自累计处理的样本量。

![[photo/onevision encoder/table-03-stage-comparison.png]]

*Table 3 · PDF 第 11 页。* Stage 2 对 Stage 1 在 InfoVQA +6.7、DocVQA +4.2 分，OCRBench +50 原始分，RealWorldQA −0.5 分。Stage 2 的混合训练与读字任务的改善一致，表格没有把 OCR、视频、分辨率或选择方法的贡献单独量化。

#### 预算缩放与 patch 效率

在相同 64 帧来源上，以 512、1,024、2,048、4,096 个 patch 对比 OV-Codec 和密集帧式 SigLIP2。基线各看 2、4、8、16 张完整帧，Codec 从较多时间点分配局部 patch。

![[photo/onevision encoder/table-05-patch-budget.png]]

*Table 5 · PDF 第 13 页。* OV-Codec 在四个预算下平均均领先。例如 512 patch 时为 50.1 对 43.4，1,024 patch 时 56.2 略高于 SigLIP2 用 4,096 patch 时的 55.7。512 到 4,096 个 patch 分别对应保留密集 16,384 patch 的 3.1% 到 25.0%。这是==进入 ViT 的 patch 缩减==，尚需计入预处理才能估计端到端推理成本。小预算下如何为较多原生 I 帧留空间或保证 P 帧覆盖，文中未逐档说明。

#### 控制干预：选中内容和时空坐标各有什么用

固定已有模型和 token 总数。两种替换干预保持原位置，将 50% 运动 patch 换成同视频非运动区域或其他视频的运动区域。第三种保留内容集合，打乱内容与位置的配对。

![[photo/onevision encoder/table-06-patch-interventions.png]]

*Table 6 · PDF 第 14 页。* 平均分从 61.5 分别下降 6.1、6.6 和 13.4 个百分点。Diving48 从 69.4 变为 55.4、57.2、46.3。跨视频替换在平均上降得更多，但在 Diving48 的破坏比同视频非运动替换小。结果支持当前模型利用所选内容及其位置对应关系。两种内容替换同时可能改变局部纹理或引入不连续边界，难以单独识别语义一致性的贡献。

#### 空间偏置

作者从训练集随机抽取 20 万段视频，统计所选 token 的空间热度，并讨论混用 chunk-wise 采样对中心偏置的缓解。

![[photo/onevision encoder/fig-08-spatial-bias.png]]

*Fig. 8 · PDF 第 21 页。* 曲面显示一个设置下的中心高、边缘低分布。附录称加入分块策略可使分布更均匀，但图中只有一个设置的曲面，文中未给出等预算前后对照的边缘覆盖率和任务增益。

#### 定性可视化：运动区域与时序 token 分配

![[photo/onevision encoder/fig-05-hevc-visualization.png]]

*Fig. 5 · PDF 第 15 页。* 每行从完整 I 帧开始，后面的 P 帧颜色突出随时间变化的局部区域。行人附近的响应随轨迹移动，说明选块依据会随内容变化。

![[photo/onevision encoder/fig-06-video-pipelines.png]]

*Fig. 6 · PDF 第 16 页。* 跳水示例并排展示原视频、均匀抽帧、时序显著图和稀疏 patch。显著图为最后一列在各时刻保留局部证据提供线索。

![[photo/onevision encoder/fig-11-sports-pipelines.png]]

*Fig. 11 · PDF 第 24 页。* 羽毛球示例把四种表示并列展示，选区主要随球员位置移动。两组图展示了选块形态。动作是否识别正确由任务评测判断。

![[photo/onevision encoder/fig-09-diving-allocation.png]]

*Fig. 9 · PDF 第 22 页。* 同为 2,048 个 token，Codec 用 64 帧候选时间点形成较密的累积阶梯，8 帧基线只在少量时刻增加整帧 token。底部短线是取样时间，三角标为 I 帧锚点。这个例子对应持续发生的高速动作。

![[photo/onevision encoder/fig-10-cooking-allocation.png]]

*Fig. 10 · PDF 第 23 页。* 130 秒烹饪视频使用 4,096 token，对比 64 帧候选的 Codec 与 16 帧均匀帧。倒料等事件可短至约一秒，较密的候选时间点提高被观察的机会。图展示时间预算分配。事件命中率和问答正确率文中未报告。

---

## 5. 局限性与未来方向

### 作者自承的不足

- 附录 §10 承认，单用 codec 选块会偏向画面中心，导致边缘区域覆盖不足，因此训练时引入分块采帧来补充空间背景。
- 附录 §11 的连续运动与瞬时事件以个案展示，作者将这两类运动情形的详细实验与评估协议留给后续工作。

### 作为专家，我认为还有这些盲点

1. **显著性分数与时间覆盖的效应混在一起。** §4.3–4.5 的 Frame 和 Codec 看到的候选时刻不同。可用同一骨干、同一 64 帧候选时间表、同样的 I/P 锚点和每帧配额，比较随机、运动量、残差量和双信号四种排序。再固定选块规则，独立改变候选帧数，测 Diving48 与低运动任务的收益分别源自哪里。
2. **码流信号会跟着编码参数与相机运动变。** §2.1、§4.2.1 和 Table 8 的结果依赖原始 GOP 和残差。可对同一 RGB 视频改变码率、GOP 长度或运动补偿设置，记录选区 IoU、动作准确率及每个时间段是否有可见 patch。再按摇镜头、低运动关键事件和边缘动作分组，检验显著性排序的稳定性。
3. **干预引入的拼接伪影可能解释部分降幅。** Table 6 的跨视频替换会同时改变外观、场景和时序一致性。可从同一场景的另一时段抽取在运动能量和外观上匹配、但动作语义不同的 patch，并加入等量且同语义的换块对照。比较两者的差值，更接近测量模型对语义匹配的依赖。
4. **token 等价与实际成本等价需要分开测量。** Table 5 只固定输入 ViT 的 patch。可在相同硬件和视频批次下，将码流解析、RGB 解码、排序与打包、ViT、LLM 分段计时，报告端到端 p50/p95、峰值显存和吞吐，再画准确率–时延曲线。
5. **数据重叠和上游历史影响泛化解释。** Table 1 预训练含 SSV2、Kinetics-710，Table 4 又评估 SSV2 和 Kinetics-400，两个 Kinetics 与相同来源视频的实际交集需要核对。可用视频 ID 与近重复检索去重，重训探针并复报结果。Table 2 则可让双方使用同样的上游图文对齐数据与步骤，再交叉测试 Frame 与 Codec，约束对编码器设计的归因。

> **精读备注**  
> ViT 目录目前只有这篇笔记。可以与 [[ref笔记/生成+latent/Thinking Pixel|Thinking Pixel]] 对读：两篇都把视觉计算预算用在一部分输入或计算上。OneVision-Encoder 在 ViT 前按码流信号选 RGB patch，并保留它们的时空坐标。Thinking Pixel 在扩散去噪过程中按条件路由少量模块。沿 OneVision 继续追踪时，优先看固定候选时间和位置预算后，codec 排序本身还能带来多少收益。
