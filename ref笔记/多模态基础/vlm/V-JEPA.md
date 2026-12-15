# V-JEPA 技术体系深度研究报告

## 从 JEPA → V-JEPA → V-JEPA 2 → V-JEPA 2-AC → V-JEPA 2.1 的完整技术演进地图

> **报告性质**：面向 Latent Visual Reasoning / Latent Visual World Model / Video Reasoning 研究者的技术分析报告。
> **事实依据**：全部关键技术事实来自原论文（arXiv 全文）、官方 GitHub 仓库（README + 训练配置文件）、Meta AI 官方博客与官方模型卡片。
> **写作日期**：2026-09。文中"论文 §x"指对应论文 arXiv 版章节；所有公式均为原论文公式的转录，未做改写。
> **来源编号**：S1 = arXiv:2404.08471（V-JEPA）；S2 = arXiv:2506.09985（V-JEPA 2 / 2-AC）；S3 = arXiv:2603.14482（V-JEPA 2.1）；S4 = arXiv:2301.08243（I-JEPA, ICCV 2023）；S5 = github.com/facebookresearch/jepa；S6 = github.com/facebookresearch/vjepa2（含 configs/train/vitl16/pretrain-256px-16f.yaml 等配置）；S7/S8 = Meta 官方 V-JEPA / V-JEPA 2 博客；S9 = 官方 HuggingFace 集合。

---

# Part I — What is JEPA?

## 1.1 JEPA 的定义与谱系

JEPA（Joint-Embedding Predictive Architecture，联合嵌入预测架构）是 Yann LeCun 在 *A Path Towards Autonomous Machine Intelligence*（2022）中提出的一类自监督架构原则：**不在感知输入空间（像素/波形）中做预测，而在一个学习得到的抽象表征空间（embedding space）中预测输入的缺失或未来部分**（该文献在 V-JEPA 2 论文中被引为 LeCun, 2022，见 S2 §1、§2.1）。谱系：

```text
Self-Supervised Learning（不依赖人工标签的学习）
        ↓  目标：学习通用表征，而非生成数据
Representation Learning（不变性/掩码/蒸馏等目标家族）
        ↓  LeCun 2022：预测应在抽象表征空间进行
Joint-Embedding Predictive Architecture（架构原则）
        ↓  I-JEPA（S4）：图像版实证，ICCV 2023
I-JEPA
        ↓  V-JEPA（S1）：原理搬到视频，特征预测成为独立目标
V-JEPA
        ↓  V-JEPA 2（S2）：数据/模型/训练时长/分辨率四重缩放
V-JEPA 2
        ↓  V-JEPA 2-AC（S2 §3）：冻结编码器 + 动作条件预测器后训练
V-JEPA 2-AC
        ↓  V-JEPA 2.1（S3）：dense loss + 深层自监督 + 多模态 tokenizer + 缩放
V-JEPA 2.1
```

**官方 vs 非官方的严格区分**：

- **Meta 官方 V-JEPA 家族**：V-JEPA（S1/S5）、V-JEPA 2、V-JEPA 2-AC（同属 S2/S6）、V-JEPA 2.1 及其蒸馏变体 ViT-B/ViT-L（S3/S6）。I-JEPA（S4）是官方谱系的图像前身，但**不是**视频 JEPA。
- **独立研究扩展 / follow-up**：大量第三方工作以 V-JEPA 2 为 backbone 或对比对象（如 S3 中对比的 DINOv3），不属于官方版本序列。
- **仅借用 JEPA 名称的方法**：语音、音频、图等其他模态上存在若干以 JEPA 命名或 JEPA 式的方法，与 Meta 官方 V-JEPA 家族**没有版本演进关系**。具体逐篇列表不在本次一手来源核验范围内：Not verified from primary sources.

## 1.2 为什么 JEPA 不直接预测 pixel？

传统 video prediction 的流程：

```text
Visible frames → Model → Predicted pixels → 与 ground-truth pixels 逐像素比较
```

V-JEPA 论文在实验中直接对撞了这一目标（S1 §4.1：同一 ViT-L/16、同样 90K 迭代、batch 3072、multi-block masking，仅把 loss 从特征 L1 换成 MAE 式归一化像素 MSE）。像素空间预测的结构性问题：

1. **高维性**：预测目标是整帧全部像素，输出维度远超语义所需；模型容量被迫花在"生成每个像素"而非"理解场景"。
2. **对细节的过度关注**：逐像素 loss 对纹理、光照、高频边缘高度敏感，梯度被大量不可预测的细节主导。
3. **多模态未来**：同一历史可通向多种合理未来（手向左或向右），像素级回归会把合法未来平均成模糊的"均值未来"；latent 预测只要求语义级一致，天然容忍多模态。
4. **不可预测细节**：水波、树叶晃动、压缩噪声在像素层不可预测也不重要，却是重建 loss 的主要成分。
5. **计算低效**：为学高层语义而生成全部像素，编码-解码大量比特只为丢弃它们。
6. **表征学习与重建耦合**：像素目标学到的表征依赖解码器如何"消化"细节，与表征质量并不等价。S1 Table 1 的结论："Predicting in feature space provides a consistent improvement over pixel space prediction."

## 1.3 JEPA 的核心机制

```text
Context x（可见/未损坏部分）
      ↓
Context Encoder  E_θ          ← 梯度更新（student）
      ↓
Latent representation  z_x = E_θ(x)
      ↓  ⊕ 可学习 mask token Δ_y（指示要预测哪些位置）
Predictor  P_φ                ← 梯度更新
      ↓
Predicted latent  ŝ = P_φ(z_x, Δ_y)

Target y（完整/未损坏输入）
      ↓
Target Encoder  Ē_θ           ← 不接受梯度（stop-gradient），
      ↓                          参数为 E_θ 的指数滑动平均（EMA）
Target latent  s = Ē_θ(y)

Loss = D(ŝ, s)   （在目标位置上计算 L1 距离）
```

**为什么预测 latent 比预测 pixel 更适合学习 world representation？** 因为 JEPA 把"预测"重新定义为**信息瓶颈下的语义回归**：预测目标（teacher 表征）已把像素细节抽象掉，模型只需回答"那里是什么/会发生什么"，不必回答"每个像素的值是什么"。于是不可预测细节不再污染梯度；多种合理未来在 latent 空间可收敛到语义一致；表征学习与生成分离。这正是"学 world model 的表征"而非"学视频生成器"的路径。

---

# Part II — What is V-JEPA?

## 2.1 一句话定义

V-JEPA 是 Meta FAIR 提出的**纯视频自监督特征预测模型家族**：仅用视频像素训练（S1 README/S7 明确声明：不使用文本、人工标注、负样本、像素重建，也不依赖预训练图像编码器），通过"掩码区域的 latent 表征预测"学习同时覆盖运动与外观的视觉表征，下游以冻结骨干 + 轻量 attentive probe 使用。S1 abstract 的自我定位：*"explores feature prediction as a stand-alone objective for unsupervised learning from video"*。

## 2.2 官方版本时间线

| 版本 | 发布 | 载体 | 一句话定位 |
| --- | --- | --- | --- |
| I-JEPA | 2023-01（arXiv:2301.08243），ICCV 2023 | S4 | 图像 JEPA 实证：从 context block 预测大尺度 target blocks 的表征 |
| V-JEPA | 2024-02-15（arXiv:2404.08471 v1） | S1/S5 | 视频特征预测作为独立 SSL 目标；VideoMix2M；ViT-L/H |
| V-JEPA 2 | 2025-06-11（arXiv:2506.09985 v1） | S2/S6 | 缩放到 22M 视频 / >100 万小时 / ViT-g 1B；运动理解与动作预期 SOTA |
| V-JEPA 2-AC | 2025-06-11（S2 §3，与 V-JEPA 2 同论文） | S2/S6 | 动作条件 latent 世界模型后训练；62 小时 Droid；零样本机器人规划 |
| V-JEPA 2.1 | 2026-03-16（repo 宣布；arXiv:2603.14482） | S3/S6 | dense 表征重设计 + 多模态 tokenizer + 2B 缩放与蒸馏 |

两个易错点：(1) V-JEPA 1 的 arXiv 编号是 2404 但 v1 提交于 2024-02-15（arXiv 提交历史页，与 Meta 博客发布同日）；(2) V-JEPA 2-AC **不是**独立于 V-JEPA 2 的全新模型，而是 V-JEPA 2 的后训练阶段产物。

## 2.3 与 I-JEPA 的关系与区别

共同点：latent 预测 + stop-gradient + EMA target encoder + predictor + 大块掩码。区别（S4 abstract；S1 §3）：

- I-JEPA 作用于**图像**：单一 context block 预测同一图像中若干大尺度 target block 的表征；核心论点是"target block 尺度与 context 空间分布决定语义性"。
- V-JEPA 扩展到**时空**：target block 沿时间轴贯穿整个 clip，形成 multi-block 3D masking；loss 改为 L1 回归（S1 §3.3："we modify it to use an ℓ1 regression, which we found to be more stable"）；目标改为 teacher 全序列前向后取 masked 位置的 contextualized targets（data2Vec 式，S1 §3.3 引 Baevski et al. 2022b）。

---

# Part III — V-JEPA Architecture

## 3.1 完整训练 pipeline

```text
Raw Video (T 帧, H×W)
    ↓  3D 卷积 patch embedding（tubelet = 2×16×16, T×H×W）
Spatio-Temporal Tokens (L = (T/2)·(H/16)·(W/16) 个)
    ↓  按 mask 丢弃目标位置 token
Context Encoder  E_θ（可见 token）
    ↓
Context Embeddings z_N
    ↓  ⊕ learnable mask tokens Δ_y（含 masked 位置的时空位置编码）
Predictor  P_φ
    ↓
Predicted Target Embeddings ŝ_M ……（预测 masked 位置的表征）

与此同时：
完整未掩码视频
    ↓
Target Encoder Ē_θ（EMA，无梯度）
    ↓
Target Embeddings s_L（取 masked 位置作为目标，contextualized targets）

Loss = (1/M)·Σ‖ŝ_k − s_k‖_1   → 反向传播更新 E_θ 与 P_φ → EMA 更新 Ē_θ
```

## 3.2 Video tokenization（逐版本）

| 项 | V-JEPA | V-JEPA 2 | V-JEPA 2-AC | V-JEPA 2.1 |
| --- | --- | --- | --- | --- |
| patch/tubelet | 2×16×16（T×H×W） | 2×16×16（同前，S2 §2.1） | 复用 ViT-g 编码器逐帧特征 | 视频 3D conv 16×16×2；图像 2D conv 16×16（S3 §2.3.4） |
| 空间区域/token | 16×16 像素 | 16×16 | 16×16（feature map 16×16×1408 @256px 输入） | 16×16 |
| 帧数/token | 2 帧 | 2 帧 | 每帧独立编码 | 视频 2 帧；图像 1 帧 |
| token 数（预训练配置） | 224²、16 帧 → 8×14×14 = 1568（S1 附录 C） | 256²、16 帧 → 8×16×16 = 2048（S6 配置 crop 256, 16f） | 16 帧 × 16×16 特征位置 | 视频 16 帧@256² → 2048；图像 256² → 256 |
| 位置编码 | 绝对 3D sin-cos（mask token 同式，S1 附录） | 3D-RoPE：特征维三等分（T/H/W）分别做 1D 旋转；大模型训练更稳（S2 §2.1） | 3D-RoPE（patch）；action/pose token 用时间维 RoPE（S2 §3.1） | 3D-RoPE + 可学习 modality embedding（S3 Fig.4） |
| 帧率 | 4 fps（S6 配置） | 4 fps（S6 配置） | 4 fps（S2 §3.1） | 4 fps（S3 附录 A） |

**关于 V-JEPA 2 的图像输入**：预训练把 ImageNet 图像"temporal duplication"成 16 帧静态视频处理（S2 §2.2："we duplicate an image temporally and treat it as a 16-frame video where all frames are identical"）——这是 V-JEPA 2.1 明确批评并修掉的次优设计（S3 §2.3.4："increased their computational cost and introduced an incorrect representational bias"）。

## 3.3 Masking mechanism（重点）

**V-JEPA 为什么需要 masking？** masking 创造了"从部分推断整体"的自监督任务：给定可见部分，预测被遮蔽部分的表征。这迫使编码器学习时空结构、物体一致性与运动规律，而不是被动地给每帧打哈希。masking 同时是效率工具——约 90% 的 token 不进编码器。

**mask 的是什么？** 是 spatio-temporal tubelet token。具体策略为 **3D multi-block masking**（S1 §3.2、附录 C；S6 配置逐字段对应）：

| 参数 | Short-range mask | Long-range mask |
| --- | --- | --- |
| 采样块数 | 8 个（可重叠） | 2 个（可重叠） |
| 空间尺度 | 每块 0.15（15% 帧面积） | 每块 0.7（70% 帧面积） |
| 时间范围 | 贯穿整个 clip（temporal_scale = 1.0） | 贯穿整个 clip |
| aspect ratio | (0.75, 1.5) 随机 | (0.75, 1.5) 随机 |
| 目标集合 | 两者取并集为 target y，补集为 context x | 同左 |
| 平均掩码率 | ≈ 90%（S1："the result is an average masking ratio of ~90%"） | 同左 |

每次前向同时采样**两种 mask**（multi-mask prediction，S1 §3.3/附录）：x-encoder 与 predictor 对每个 mask 分别前向，而 y-encoder 目标只算一次，摊薄 teacher 成本。

**设计选择的消融证据**（S1 §4.3）：
- 与 random-tube masking（随机遮 90% 的 tube）相比：multi-block 语义质量显著更好，random-tube "leads to features of low-semantic quality"。
- 与 causal multi-block（限制在时间前缀内）相比：贯穿全时长的 block 掩码"limits information leakage due to the spatial and temporal redundancy of videos, and results in a harder prediction task"（引 Tong et al. 2022）。

**版本差异**：V-JEPA 2 明确沿用与 V-JEPA 1 相同的 multi-block 策略（S2 §2.1："employ the same multiblock masking strategy as in Bardes et al. (2024)"）；V-JEPA 2-AC **不用 masking**（它是 frame-causal 下一帧预测）；V-JEPA 2.1 沿用 V-JEPA 2 的 masking 策略（S3 §2.2 末尾："we rely on the same masking strategy as Assran et al. (2025)"；附录 A："the masking strategy follows the one introduced in Bardes et al. (2024)"），但把**监督范围**从 masked token 扩到全部 token（见 Part VIII）。

## 3.4 三个核心组件

**Student / Context Encoder**
- 架构：标准 ViT（视频化后即 spatio-temporal ViT）。V-JEPA 1：ViT-L/16、ViT-H/16@224、ViT-H/16@384（S1/S5 模型库）；V-JEPA 2：ViT-L/16（300M）、ViT-H/16（600M）、ViT-g/16（1B）@256 与 ViT-g/16@384（S6 模型表）；V-JEPA 2.1：ViT-B/80M、ViT-L/300M、ViT-g/1B、ViT-G/2B @384（S6 模型表）。
- 输入：可见 token 子集（约 10%）；输出：每个可见 token 一个 embedding。
- 训练状态：全参数可训练，接受来自 latent loss 的梯度。

**Target / Teacher Encoder（Ē_θ）**
- 架构与学生完全相同（同尺寸 ViT），权重初始化为学生的副本（S1 附录："The y-encoder weights are initialized identically to the x-encoder"）。
- 输入：完整未掩码视频；输出：全部 L 个位置的表征，取 masked 位置作为目标（contextualized targets，data2Vec 式）。
- 是否参与梯度：**否**。目标侧套 stop-gradient。
- 更新方式：EMA（Polyak average）。V-JEPA 1：动量从 0.998 线性升至 1.0，且调度按 112,500 迭代（实际 90K）计算——论文发现"最后 25% 的默认调度过于激进，直接截断更好"（S1 附录 C）。V-JEPA 2/2.1 官方配置固定 EMA = 0.99925（S6 配置 `optimization.ema`；S3 附录 A："the EMA coefficient is set to 0.99925"）。
- **为什么需要 teacher？** 见 Part IV 的 collapse 分析。一句话：teacher 提供一个缓慢移动、随学生共同进化、且不反过来被预测器操控的学习目标，使"预测目标"本身保持稳定且信息丰富。

**Predictor（P_φ）**
- 输入：学生输出的可见 embedding 序列 + 一组 learnable mask token。每个 mask token = 共享可学习向量 + masked 位置的绝对 3D sin-cos 位置编码（V-JEPA 1，S1 附录）或 RoPE 等价机制（V-JEPA 2 系列）。
- 输出：每个 mask token 一个 embedding，即对被遮蔽位置表征的预测。**它从不输出 RGB**。
- Predictor 如何知道 mask 位置：mask token 自带位置编码，拼进序列后由 transformer 的注意力推断"从可见内容到该时空位置应有什么"。
- 规模：V-JEPA 1/2 为"窄 transformer"：12 层、384 维（S1 §3.3；S6 配置 `pred_depth: 12, pred_embed_dim: 384`）；V-JEPA 2.1 加深到 24 层、384 维（S3 附录 A："Our predictor has 24 blocks (versus 12 in V-JEPA 2) and an embedding size of 384"）；V-JEPA 2-AC 的动作条件预测器为另一个模型：约 300M、24 层、16 头、1024 维（S2 §3.1）。

# Part IV — Training Objective

## 4.1 V-JEPA 1 / V-JEPA 2 的目标函数

V-JEPA 1 的原始目标（S1 §3.3, Eq. 1）可写成：

```text
minimize_{θ,φ}  || P_φ(E_θ(x), Δ_y) − sg(Ē_θ(y)) ||_1
```

展开到具体 masked token 后，论文使用（S1 §3.3, Eq. 2）：

```text
Loss = (1/M) · Σ_{k=1..M} || ŝ_k − s_k ||_1
```

符号含义：

- `x`：可见 context token 序列；`y`：完整视频 token 序列。
- `Δ_y`：加到 predictor 输入中的 learnable mask tokens，携带被预测位置的时空位置信息。
- `E_θ`：student/context encoder；`P_φ`：predictor；两者都参与梯度更新。
- `Ē_θ`：target/teacher encoder，参数是 student encoder 的 EMA 副本。
- `sg(·)`：stop-gradient。teacher 输出不回传梯度。
- `ŝ_k = P_φ(E_θ(x), Δ_y)_k`：第 `k` 个 masked 位置的预测表征。
- `s_k = Ē_θ(y)_k`：teacher 对完整视频编码后在同一位置的 contextualized target。
- `M`：masked target token 数；距离为 L1，不是 MSE/L2。

几个容易误解的细节：

1. **target 不是孤立 patch 的表征**。teacher 先看完整未掩码视频，得到全序列 contextualized representation，再取 masked 位置作为 target。这与"重建输入 patch"不同（S1 §3.3）。
2. **loss 只在 masked token 上计算**。V-JEPA 1/2 的 `M` 是 masked target 集合；context token 本身不是该阶段的回归目标（S1 §3.3；S2 §2.1）。
3. **L1 的选择有实验依据**。S1 §3.3 明确说明从 I-JEPA 的 smooth-L1 改为 L1 regression，并且作者发现 L1 比 L2 更稳定。像素 MSE 则是 S1 §4.1 的对照实验，不是 V-JEPA 主目标。
4. **V-JEPA 2 保持同一目标结构**：latent L1、stop-gradient、EMA teacher，仍只对 masked token 计算 loss（S2 §2.1）。主要变化不在 loss 代数形式，而在数据、模型、3D-RoPE 和训练规模。
5. **没有额外的表征正则项**。原论文目标函数本体就是 L1 latent regression；公式之外的超参数（weight decay、EMA、lr schedule）不是 loss 中显式加入的 regularizer。报告中不做未被论文写出的 normalization 推断。

## 4.2 V-JEPA 2-AC：普通 latent 预测 → 动作条件动力学预测

V-JEPA 2-AC 冻结 V-JEPA 2 的 ViT-g encoder，只训练一个新的 action-conditioned predictor（S2 §3.1）。输入不是图像，而是 V-JEPA 2 encoder 输出的逐帧特征图 `z_k`、本体状态 `s_k` 和动作 `a_k`。以 16 帧、4 fps、256² 输入为例，特征图形状为 `16 × 16 × 1408`（时间 × 空间 × 通道）。

动作定义（S2 §3.1）：

```text
s_k ∈ R⁷ = [end-effector position, end-effector orientation, gripper state]
           = [3D position, 3D Euler angles, 1D gripper]

a_k = s_{k+1} − s_k ∈ R⁷
```

训练使用 teacher forcing（S2 §3.1, Eq. 2）：

```text
L_TF = (1/T) · Σ_{k=0..T-1} || ẑ_{k+1} − z_{k+1} ||_1
```

这里 `ẑ_{k+1}` 是 action-conditioned predictor 根据当前特征、状态和动作预测出的下一步特征；`z_{k+1}` 是冻结 V-JEPA 2 encoder 对真实下一帧的特征；`T = 15`（16 帧片段形成 15 个相邻转移）。

为减少 rollout 误差累积，训练还加入 rollout loss（S2 §3.1, Eq. 3）：

```text
L_rollout = (1/T) · Σ || ẑ_{k+T} − z_{k+T} ||_1,   T = 2
```

该式从当前状态连续应用动作两步，只对第二段递归输出回传监督。总目标为二者之和（S2 §3.1, Eq. 4）：

```text
L_AC = L_TF + L_rollout
```

梯度只更新 action-conditioned predictor；encoder、原始 masked-prediction predictor 和 teacher encoder 在此阶段都被冻结（S2 §3.1）。

## 4.3 V-JEPA 2.1：masked loss + context dense loss

V-JEPA 2.1 的总目标是（S3 §2.2, Eq. 1）：

```text
L_dense = L_predict + L_ctx
```

`L_predict` 保留旧目标（S3 §2.2, Eq. 1）：

```text
L_predict = (1/|M|) · Σ_{i∈M} || P_φ(E_θ(x), Δ_y)_i − sg(Ē_θ(y)_i) ||_1
```

新增 context dense loss（S3 §2.2, Eq. 2）：

```text
L_ctx = (1/|C|) · Σ_{i∈C} λ_i · || P_φ(E_θ(x), Δ_y)_i − sg(Ē_θ(y)_i) ||_1
```

其中 `C` 是 context token 集合。权重的核心创新（S3 §2.2, Eq. 3）：

```text
λ_i = λ / sqrt(d_min(i, M))
```

`d_min(i, M)` 是 context token `i` 到最近 masked token 的 block distance。离 mask 越近，权重越高；距离越远，权重按平方根衰减。`λ` 在训练早期 warmup 50–100 epoch 后固定；视频取 `λ = 0.5`，图像取 `λ = 0.7`（S3 §2.2、附录 A）。

为什么需要这一项？V-JEPA 2 的监督只压在 masked token 上，context token 没有直接的位置级约束，逐渐变成类似 register 的全局聚合器：局部/dense 下游表现弱，例如 ADE20K linear probe 只有 22.2 mIoU（S3 §1）。固定全局权重确实能提升 dense 表现，但会伤害全局任务：S3 §2.2 报告固定权重使 SSv2 从 72.8 掉到 62.5、ImageNet-1K 从 82.2 掉到 72.6。距离衰减权重允许靠近 mask 的 context token 承担预测职责，同时限制远距离 token 被重构目标支配。

## 4.4 EMA、stop-gradient 与 representation collapse

collapse 的形式是：

```text
对所有输入：E_θ(video) = c
对所有位置：P_φ(c, Δ_y) = c
Ē_θ(video) ≈ c
⇒ || ŝ_k − s_k ||_1 = 0
```

此时 loss 为零，但表征没有任何信息。若 student、predictor 和 target 都同时向同一个可被直接操纵的目标塌缩，优化器可以靠"把一切都变成同一个向量"作弊。V-JEPA 用四个机制共同阻断这条路。

**1. stop-gradient 把 target 变成约束，而不是共同优化变量。** teacher 输出 `sg(Ē_θ(y))` 不接受梯度，student/predictor 无法通过直接移动 target 来最小化 loss。loss 的优化方向是"我的预测靠近当前 teacher 表征"，而不是"把预测和目标一起改成任意常数"。

**2. EMA 让 teacher 缓慢携带历史约束。** V-JEPA 1 的动量从 0.998 线性升到 1.0，且调度按 112,500 iterations 计算；实际训练 90K，相当于截断最后 25% 的调度，论文发现这样效果更好（S1 附录 C）。V-JEPA 2 和 V-JEPA 2.1 官方配置使用固定 EMA `0.99925`（S6 配置；S3 附录 A）。每步可近似理解为：

```text
ξ ← m · ξ + (1 − m) · θ
```

`m` 接近 1 时，teacher 只被 student 缓慢拉动。student 当前步的塌缩倾向不会立刻改写学习目标；teacher 保留了前面大量步骤学到的变化，提供稳定且不断缓慢演化的 negative-free target。

**3. predictor 造成路径不对称。** student 的输出经过额外 predictor 才匹配 teacher 输出；teacher 直接编码完整视频。即使 student 输出短期退化或 predictor 学到简单映射，非对称计算路径也使"直接把两端抄成同一个向量"不再是最容易解。predictor 承担从少量 context 到完整目标表征的残余方差，encoder 不必为了降低 loss 而把所有信息抹平。

**4. hard masked prediction 提供信息压力。** V-JEPA 1 的 multi-block masking 平均遮蔽约 90% token，且 long-range block 面积达帧面积 70%（S1 §3.2）。要从约 10% context 预测大范围时空目标，常数输出会得到很大 L1 误差；只有保留随时间、空间、动作变化的结构信息，预测才可能接近 teacher 的 contextualized target。

需要强调：这是架构机制的分析，不是论文宣称某个单一组件"保证"不 collapse。实际防塌缩来自 stop-gradient、缓慢 EMA target、predictor 的不对称路径、高难度 masking 和优化配置的组合。

## 4.5 训练伪代码

### V-JEPA 1 / V-JEPA 2：masked latent prediction

```python
# 初始化：teacher = copy(student)；predictor 随机初始化。
for step in range(max_steps):
    video = sample_clip()                  # V-JEPA 1: 16 frames; V-JEPA 2 常用 16f 起步。
    tokens = patchify(video)               # tubelet = 2 x 16 x 16。

    # teacher 只前向一次；多组 mask 摊薄 target encoder 成本。
    with torch.no_grad():
        teacher_tokens = teacher(tokens)   # 完整视频 -> contextualized targets。

    losses = []
    for mask in sample_multiblock_masks():
        # V-JEPA 1 策略：8 个 15% 短程块 + 2 个 70% 长程块，
        # 全部贯穿时间轴，平均掩蔽率约 90%。V-JEPA 2 沿用该策略。
        context = tokens[~mask]
        target = teacher_tokens[mask]

        z_context = student(context)
        z_pred = predictor(z_context, mask_information=mask)
        losses.append(l1_loss(z_pred, target.detach()))

    loss = mean(losses)
    optimizer.zero_grad()
    loss.backward()                        # 梯度只到 student 与 predictor。
    optimizer.step()

    teacher.ema_update(student)            # V-JEPA 1: 0.998 -> 1.0；
                                           # V-JEPA 2: 固定 0.99925。
```

伪代码中的 `sample_multiblock_masks` 体现论文的 multi-mask amortization：同一 clip 可采样多组 mask；teacher 对完整视频只算一次，student/predictor 对每组 context 分别前向（S1 §3.3）。实现可能会采样一个 mask 一次更新或多 mask 多次更新，但关键成本结构不变：target encoder 前向次数少于 predictor 路径。

### V-JEPA 2-AC：action-conditioned dynamics post-training

```python
encoder.eval()
for p in encoder.parameters():
    p.requires_grad = False

ac_predictor = ActionConditionedPredictor(depth=24, dim=1024, heads=16)
optimizer = AdamW(ac_predictor.parameters())

for episode in droid_episodes():           # 约 62 小时未标注机器人视频 + EE 状态。
    frames, states = sample_4s_clip(frames=16, fps=4)
    actions = states[1:] - states[:-1]     # 7 维相邻 end-effector 状态差。
    features = encoder(frames).detach()    # 每帧 16x16x1408 @256 输入。

    pred = features[:, 0]
    tf_loss = 0
    for k in range(15):                    # teacher forcing。
        pred = ac_predictor(pred, state=states[k], action=actions[k])
        tf_loss += l1_loss(pred, features[:, k + 1].detach())
    tf_loss /= 15

    rollout_pred = ac_predictor.roll(
        features[:, 0], states[0], actions, steps=2
    )
    rollout_loss = l1_loss(
        rollout_pred[-1], features[:, 2].detach()
    )

    loss = tf_loss + rollout_loss          # 只更新 ac_predictor。
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

### V-JEPA 2.1：masked loss + distance-weighted context loss

```python
for step in range(max_steps):
    batch = sample_video_or_image()
    tokens = tokenizer(batch)              # 视频/图像分 tokenizer；不再复制图像成视频。
    masks = sample_multiblock_masks(tokens)
    context = tokens[~masks]
    targets = teacher(tokens)

    z_context = student(context)
    pred_masked, pred_context = predictor(z_context, masks)
    # 深层自监督下，predictor 对 ViT-G 的第 [12,24,36,48] 层各出一路预测，
    # 两级 latent loss 都作用于这四层。

    predict_loss = l1_loss(pred_masked, targets[masks].detach())

    d = block_distance_to_nearest_mask(context_positions, masks)
    lam_i = lam / torch.sqrt(d)            # lambda 早期 warmup 后固定。
    ctx_loss = weighted_mean(
        l1_per_token(pred_context, targets[~masks].detach()),
        weight=lam_i,
    )

    loss = predict_loss + ctx_loss
    loss.backward()
    optimizer.step()
    teacher.ema_update(student)            # EMA = 0.99925。
```

## 4.6 核心数学模型

按真实公式整理：

```text
z_context = E_θ(x)                       # student/context encoder
z_target  = Ē_θ(y)                       # EMA teacher/target encoder
ẑ_target  = P_φ(z_context, Δ_y)          # masked-position predictor
L_video   = (1/M)Σ || ẑ_target_i − sg(z_target_i) ||_1
```

`θ`、`φ` 由梯度更新；teacher 参数 `ξ` 由 `θ` 的 EMA 更新，不通过梯度更新。V-JEPA 2-AC 中另有一套动力学模型：

```text
ẑ_{k+1} = G_ψ(z_k, s_k, a_k)
L_AC    = L_teacher_forcing + L_two_step_rollout
```

`G_ψ` 是 action-conditioned predictor，不是 Part III 的 masked-prediction predictor。V-JEPA 2.1 再把目标扩展为：

```text
L_2.1 = L_masked_positions + L_context_positions(distance-weighted)
```

所以版本间的目标演化不是抛弃旧目标，而是逐层叠加约束：先学 masked latent prediction，再加 action condition，再加 context 位置的 dense supervision 和多层监督。

---

# Part V — V-JEPA

## 5.1 论文与发布信息

| 项 | 内容 |
| --- | --- |
| 标题 | *Revisiting Feature Prediction for Learning Visual Representations from Video* |
| 版本与日期 | arXiv:2404.08471 v1，2024-02-15 |
| 作者 | Adrien Bardes, Quentin Garrido, Jupiter Ponce, Michael Chen, Michael Rabbat, Yann LeCun, Mahmoud Assran*, Nicolas Ballas*（最后两位共同指导） |
| 代码 | github.com/facebookresearch/jepa（S5） |
| 会议状态 | 本报告未从一手来源核验其最终会议发表状态：Not verified from primary sources. |

## 5.2 数据：VideoMix2M

V-JEPA 1 的预训练集合是 **VideoMix2M**，约 2M 视频，由 HowTo100M 与 Kinetics 400/600/700 以及 Something-Something v2 合并而成（S1；S5 README）。它的作用是把多个来源互补：HowTo100M 提供大规模无标注互联网视频，Kinetics 提供动作判别性片段，SSv2 提供较强的时间/物体交互结构。

注意两点：

1. 视频来源虽然有 Kinetics 类别信息，但预训练本身不使用类别标签；合并数据集是为了扩大无监督视频分布。
2. VideoMix2M 是第一代规模，不应与 V-JEPA 2 的 VM22M 混淆。前者约 2M 视频，后者约 22M 样本、超过 100 万小时（S2 §2.2）。

## 5.3 训练配置

**输入与 tokenization**

V-JEPA 1 将视频切成 tubelet：每 2 帧为一组，空间上每 16×16 像素一个 token，即 tubelet 尺寸 `2 × 16 × 16`（T × H × W）。224² 分辨率、16 帧输入得到 `8 × 14 × 14 = 1568` 个 token（S1 附录 C）。帧率按官方代码配置为 4 fps（S5/S6 配置）。

**masking**

每次训练采样 3D multi-block masks：

```text
8 个 short-range blocks，每块约覆盖单帧面积 15%
+ 2 个 long-range blocks，每块约覆盖单帧面积 70%
→ 平均 masked ratio ≈ 90%
```

mask block 贯穿整个 clip，aspect ratio 在 `(0.75, 1.5)` 内采样（S1 §3.2、附录 C）。loss 只对 masked target token 计算。与随机 tube masking 相比，multi-block 产生更高语义质量的特征；与 causal masking 相比，贯穿时间的 block 限制视频冗余带来的信息泄漏（S1 §4.3）。

**模型与训练**

| 项 | 配置 |
| --- | --- |
| encoder | ViT-L/16、ViT-H/16@224、ViT-H/16@384（S1/S5） |
| predictor | 12 层、384 维 transformer（S1 §3.3） |
| teacher | 与 student 同构；初始化为 student 副本；EMA 更新 |
| iterations | 90K |
| batch size | 3072；384 分辨率 ViT-H 配置为 2400（S1 附录 C/S5） |
| learning rate | 2e-4 → peak 6.25e-4，12K warmup，之后 cosine decay 到 1e-6 |
| weight decay | 0.04 → 0.4 |
| EMA | momentum 0.998 → 1.0，按 112,500 iterations 调度；实际 90K 训练截断最后 25% |

这些超参数来自论文附录和官方代码配置（S1 附录 C、S5）。官方 README 强调：V-JEPA 不使用文本、人工标注、负样本或 pixel reconstruction（S5/S7）。

## 5.4 第一代到底学了什么

V-JEPA 1 学的是：**从约 10% 的时空 context 出发，把被遮挡/被删除区域的视频表征回归到 EMA teacher 对完整视频的 contextualized representation**。由于 mask block 贯穿时间轴，模型必须同时处理外观、空间布局和时间一致性；由于 target 是 teacher 表征而不是 RGB，模型不负责生成纹理。

论文的消融给出三个关键结论（S1 §4.1–4.3）：

1. **feature target 优于 pixel target**。同一架构、同一训练量下，把 loss 换成 pixel MSE 会让语义表征变差。
2. **multi-block 优于 random-tube**。随机遮 90% 的 tube 产生低语义质量特征。
3. **贯穿时间的 non-causal block 优于 causal masking**。视频时间冗余很强；把 target 限制在因果前缀内更容易泄漏。

因此第一代的贡献不是“造出机器人世界模型”，而是证明：**feature prediction 可以作为视频自监督学习的独立目标**，不依赖 text、标签、负样本或像素重建。

## 5.5 下游使用方式

V-JEPA 1 的标准用法是冻结预训练 encoder，在下游训练轻量 attentive probe（S1/S5/S7）。模型库包括 ViT-L/16、ViT-H/16@224 与 ViT-H/16@384（S5）。这种设置保证了“学习表征”与“下游适配”分离，也让评估结果更能反映预训练特征本身。

## 5.6 明确的局限

V-JEPA 1 不能被描述为 action-conditioned world model，原因如下：

1. **没有动作输入**。预训练只有视频帧；不存在 end-effector state、proprioception、action token 或 `a_k`。
2. **没有显式 transition model**。它学习“完整视频表征中的可预测结构”，但没有训练一个接受当前状态和动作、输出下一状态的 dynamics predictor。
3. **没有 rollout/planning 接口**。V-JEPA 1 论文和官方 README 定位为 self-supervised feature prediction，而非控制或 MPC 系统（S1/S5/S7）。
4. **dense prediction 能力有限**。这一点在 V-JEPA 2.1 中被明确指出，是后作重设计 context loss 的动机之一（S3 §1）。
5. **不是生成模型**。predictor 输出 latent embedding，没有 RGB decoder；论文中的 diffusion decoder 只用于可视化（S1）。

正确表述是：V-JEPA 1 提供了强视频表征和 temporal predictive objective；它为后续 world-modeling 阶段准备了 latent substrate，但第一代本身还没有 action-conditioned dynamics。

---

# Part VI — V-JEPA 2

## 6.1 论文与定位

V-JEPA 2 对应论文 *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning*，arXiv:2506.09985 v1，2025-06-11 发布（S2）。论文作者超过 25 人；核心作者包括 Mahmoud Assran*、Adrien Bardes*、Liren Fan*、Quentin Garrido* 等，官方仓库为 facebookresearch/vjepa2（S6）。

它的定位与第一代不同：不再只是“视频特征预测的可行性验证”，而是把同一目标扩展到更大、更长时间、更广分布的互联网视频，并证明这些 latent 表征能支撑 motion understanding、action anticipation、visual question answering，以及经过 action-conditioned post-training 后的机器人 planning。

## 6.2 数据：VM22M 与采样权重

V-JEPA 2 的 action-free 预训练数据 **VM22M** 约含 22M 样本，总量超过 100 万小时（S2 §2.2）。组成不是简单拼接，而是按数据源加权采样：

| 数据源 | 规模 | 采样权重 | 作用 |
| --- | ---: | ---: | --- |
| Something-Something v2 | 168K | 0.056 | 强时间顺序与物体交互 |
| Kinetics | 733K | 0.188 | 动作判别与真实世界活动 |
| HowTo100M | 1.1M | 0.318 | 大规模互联网教学/日常视频 |
| YT-Temporal-1B curated | 19M / 约 1.6M 小时 | 0.188 | 大规模、多样化长尾视频 |
| ImageNet | 1M 图像 | 0.250 | 图像语义；复制为 16 帧静态视频 |

YT-Temporal-1B 不是原样全量使用，而是经过 cluster-based retrieval curation。论文报告这一 curation 带来 +1.4 的提升（S2 §2.2）。

必须区分训练阶段：

1. **V-JEPA 2 预训练**：action-free，使用上述互联网视频/图像；不使用机器人数据。
2. **V-JEPA 2-AC post-training**：另用约 62 小时 Droid 机器人视频与 end-effector 状态，训练动作条件 predictor（S2 §3.1）。这是能力分阶段引入，不是说 V-JEPA 2 预训练数据本身含机器人交互。

## 6.3 架构

V-JEPA 2 的整体组件与 V-JEPA 1 同构：student encoder、EMA target encoder、predictor、masked latent prediction。关键变化如下：

| 组件 | V-JEPA 2 变化 |
| --- | --- |
| encoder | ViT-L（约 300M）、ViT-H（约 600M）、ViT-g（官方 README 模型表为 1B），另有 ViT-g@384（S6） |
| 位置编码 | 3D-RoPE；特征维分成 T/H/W 三份分别做 1D 旋转（S2 §2.1） |
| predictor | 继续使用 12 层、384 维窄 transformer（S6 配置） |
| teacher | 同构 EMA encoder；固定动量 0.99925（S6 配置） |
| 图像输入 | ImageNet 图像沿时间复制为 16 帧静态视频（S2 §2.2） |

参数量必须单独说明：**Meta 官方博客文本称 V-JEPA 2 约 1.2B parameters；官方 GitHub README 的 ViT-g 模型表为 1B**（S6 vs S8）。原报告以论文/仓库的技术表为准，并在比较表中把 ViT-g 记为约 1B，同时标注该官方来源差异。

## 6.4 训练目标与 schedule

目标函数与第一代同构：

```text
L = (1/|M|) · Σ_{i∈M} || P_φ(E_θ(x), Δ_y)_i − sg(Ē_θ(y)_i) ||_1
```

loss 仍只压在 masked token 上；teacher 仍是 stop-gradient EMA encoder；masking 仍沿用 Bardes et al. 2024 的 multi-block 策略（S2 §2.1）。

训练从第一代的 90K iterations 扩展到 252K iterations。论文使用 warmup-constant-decay 的学习率结构，并加入 cooldown/progressive resolution 阶段：从较低成本的视频配置过渡到更高分辨率与更长序列，如 64 帧@384 的高能力配置（S2；S6 配置）。输入帧率保持 4 fps（S6 配置）。

## 6.5 缩放的量化逻辑

V-JEPA 2 论文把增长拆成四个要素（S2 §2）：

```text
数据：        VideoMix2M 2M  → VM22M 22M
模型：        约 300M        → 约 1B
训练步数：    90K            → 252K
分辨率/时长： 低分辨率短序列 → 更高分辨率与最多 64 帧
```

论文的 scaling 分析将上述组合与平均性能提升联系起来，最终高配置达到 88.2% average。这里应把它理解为官方在其评测集合上的组合效应，而不是某个单一 benchmark 的解释。V-JEPA 2 的贡献在于证明 masked latent prediction 不只在 2M 视频上有效，也能在 22M、>100 万小时规模上继续受益。

## 6.6 能力逐项分析

**motion understanding**

V-JEPA 2 在时间敏感任务上的提升最能说明数据/时长扩展的作用。论文报告 SSv2 attentive probe 77.3、Diving48 90.2（S2）。SSv2 的判别往往依赖先后顺序与物体交互，因此这一类结果支持“模型学到了较强 temporal representation”，但不能进一步等同于“已经拥有完整物理规则”。

**action anticipation**

在 EK100 anticipation 上，V-JEPA 2 报告 R@5 39.7（S2）。这个任务是根据过去/当前视觉上下文预测未来动作类别，说明表征中有可读出的前瞻信息。但它是下游 probe/预测头学到的判别，不等价于模型内部显式枚举未来动作序列。

**visual understanding**

V-JEPA 2 的表征可以与 8B LLM 对齐后做 video QA，官方结果包括 PerceptionTest 84.0、TempCompass 76.9（S2）。这里的能力链路是：

```text
V-JEPA 2 video encoder → 表征对齐模块 → LLM → 文本答案
```

因此 video QA 成绩不能全部归因于 V-JEPA 2；LLM 负责语言理解、任务格式和推理解码。V-JEPA 2 提供的是视觉/时间状态表征。

**physical prediction**

V-JEPA 2 的 masked latent prediction 迫使模型从部分时空上下文预测缺失区域表征，这会学到物体持续存在、相对位置、运动一致性和常见动力学模式的统计规律。但它仍没有动作输入、显式因果变量、精确物理状态或可保证外推的动力学方程。对“物理预测”的稳妥表述是：**其 latent 表征包含足够支持下游物理/运动预测的信息，并可通过 2-AC 转成动作条件预测；V-JEPA 2 本身不是一个显式物理模拟器**。

**planning**

V-JEPA 2 预训练模型本身没有 action interface，不能执行 `state + action → next state`。它对 planning 的贡献是提供高质量的 latent state encoder；真正的 planning 出现在 V-JEPA 2-AC 中：动作条件 predictor + CEM + receding-horizon MPC（S2 §3.2）。把两者混写为“V-JEPA 2 会规划”会掩盖关键阶段边界。

## 6.7 V-JEPA 2 到底是不是 world model？

一个最小 world model 可写成：

```text
z_t        = f(o_t)              # state representation
ẑ_{t+1}   = F(z_t)              # action-free latent transition
或
ẑ_{t+1}   = F(z_t, a_t)         # action-conditioned transition
plan       = optimize_a(G(F(z_t, a_{1:T}), z_goal))
```

V-JEPA 2 的基础预训练给出第一行的强版本：把视频映射到时空 latent state，并通过 masked prediction 学习这个空间中的可预测结构。它的 predictor 从 context 表征预测 target 表征，可以看作 action-free latent temporal prediction。但 planning 需要第二行的 action-conditioned transition 与目标评价函数，这由 V-JEPA 2-AC 补上。

所以更准确的分层是：

```text
V-JEPA 2 encoder
    → observation/state representation

V-JEPA 2 masked predictor
    → action-free latent prediction / representation learning

V-JEPA 2-AC predictor
    → action-conditioned latent dynamics

V-JEPA 2-AC + CEM + robot controller
    → complete planning/robotic system
```

论文官方也列出了边界条件：博客自述当前模型主要在单一时间尺度下学习；论文 §4.3 指出系统对相机位置变化敏感、长时程 rollout 有误差累积与搜索空间爆炸问题，且当前目标只支持图像 goal，不支持文本或奖励（S7/S8、S2 §4.3）。因此 V-JEPA 2 是“通向 world model 的 latent 状态/预测基座”，V-JEPA 2-AC 才具备可规划的 action-conditioned world model 性质。

---

# Part VII — V-JEPA 2-AC

## 7.1 与 V-JEPA 2 的严格边界

V-JEPA 2-AC 不是重新预训练的模型，也不是 V-JEPA 2 的另一个 checkpoint 名称。它是 S2 论文 §3 中的 post-training system：

```text
V-JEPA 2:
Video → frozen encoder → latent video representation
        + masked-prediction predictor → target representation

V-JEPA 2-AC:
frozen V-JEPA 2 encoder features
        + proprioceptive state s_k
        + action a_k
        → action-conditioned predictor G_ψ
        → predicted future latent state
```

关键区别：

| 项 | V-JEPA 2 | V-JEPA 2-AC |
| --- | --- | --- |
| 输入 | 视频/图像 | encoder 特征 + 7 维 state + 7 维 action |
| 训练目标 | masked latent prediction | teacher-forcing + 2-step rollout L1 |
| 可训练部分 | student encoder 和 masked predictor | 只有约 300M action-conditioned predictor |
| 数据 | VM22M，action-free | 约 62 小时 Droid 机器人视频与状态 |
| 能力 | 理解、表征、action-free prediction | latent dynamics、goal-conditioned planning |

## 7.2 机器人数据与动作表示

训练数据来自 Droid 的约 62 小时未标注机器人交互视频（S2 §3.1）。模型只使用原始视频和 end-effector 状态，不使用 reward、task label 或 success label。训练片段为 4 秒，256²@4fps 得到 16 帧；不足 4 秒的片段被丢弃。

每帧经冻结 ViT-g 编码为 `16×16×1408` 特征图。每个时间步另有：

```text
s_k ∈ R⁷：end-effector 3D position + 3D Euler orientation + gripper state
a_k = s_{k+1} − s_k ∈ R⁷：相邻状态差
```

因此 proprioception 不是额外的高维传感序列，而是被压缩为 7 维 end-effector 状态；action 是这 7 维状态的有限差分。`k` 的有效转移范围为 `[15]`。

## 7.3 Action-conditioned predictor

action-conditioned predictor 是新训练的 transformer（S2 §3.1）：

| 属性 | 配置 |
| --- | --- |
| 参数量 | 约 300M |
| 层数 | 24 |
| 注意力头 | 16 |
| embedding 维度 | 1024 |
| 激活 | GELU |
| 注意力形式 | block-causal attention |

它把动作、状态和特征组织成交错序列：

```text
(a_0, s_0, z_0) → 预测 z_1
(a_1, s_1, z_1) → 预测 z_2
...
(a_14, s_14, z_14) → 预测 z_15
```

输入变换分路进行：action、state、feature 各有 learnable affine projection；3D-RoPE 用于 patch/feature，时间维 RoPE 用于 action/pose token（S2 §3.1）。这个设计让同一 transformer 能对齐“低维控制量”和“高维视觉特征”。

训练损失已在 Part IV 给出：

```text
L_AC = L_teacher_forcing + L_two_step_rollout
```

teacher forcing 稳定单步转移；2-step rollout 让预测器短暂体验“用自己的预测作为下一步输入”的误差传播，但只回传一个递归步以控制训练不稳定（S2 §3.1）。

## 7.4 规划：latent energy、CEM 与 receding horizon

给定当前视觉特征 `z_k`、当前状态 `s_k` 和图像 goal 编码 `z_g`，V-JEPA 2-AC 把“一段动作是否接近目标”定义为 latent L1 energy（S2 §3.2, Eq. 5）：

```text
E(â_{1:T}; z_k, s_k, z_g)
    = || P(â_{1:T}; s_k, z_k) − z_g ||_1
```

含义：

- `P(·)` 先从当前 latent state 出发，按候选动作序列 rollout 到未来 latent state。
- `z_g` 是目标图像经冻结 V-JEPA 2 encoder 得到的 goal representation。
- 未来预测离 goal representation 越近，energy 越低。
- 没有显式 reward、没有文本目标、也没有任务专属 value function；优化目标是 latent state 距离。

论文用 CEM（Cross-Entropy Method）在这个动作序列空间中搜索低 energy 动作，并在真实机器人上采用 receding-horizon MPC：规划一小段动作、执行前缀、重新观测、重新编码、重新规划（S2 §3.2）。动作受 L1-ball 约束，半径 `0.075`，对应约 13 cm 的位移限制，用于约束每段候选动作的变化幅度。

规划闭环可概括为：

```text
1. camera/proprioception → o_t, s_t
2. V-JEPA 2 encoder → z_t；goal image → z_g
3. CEM 搜索 â_{1:T}，最小化 ||P(â; s_t, z_t) − z_g||_1
4. 执行 â 的前缀
5. t ← t + 执行步数；回到第 1 步
```

**为什么加入 action 后才具有 world model 性质？** 因为系统第一次满足：

```text
当前状态 z_t + 假想动作 a → 未来状态 ẑ_{t+1}
```

并且可以对同一当前状态反复做 counterfactual rollout：不同的候选动作产生不同未来 latent。这才允许优化器比较动作后果、选择动作、执行后再修正。仅会预测“视频里接下来会出现什么”的 action-free model 无法回答“如果我执行这个抓取动作，状态会怎样”。

## 7.5 规划结果与能量景观

论文报告该系统可在两个未见过的实验室环境中零样本部署到 Franka 机器人（S2 §3.2）。示例任务成功率包括：

| 任务 | 成功率 |
| --- | ---: |
| Reach | 100% |
| Grasp cup | 60% |
| Grasp box | 20% |
| Pick-and-place cup | 80% |
| Pick-and-place box | 50% |

这些数字说明的能力边界很清楚： reach 和较规则 pick-and-place 较强，抓取不同几何/物理属性的物体仍困难。它不是通用机器人基础模型已经解决的证据。

论文还分析了 latent energy landscape：在其设置中观察到 energy surface 较光滑、局部近似凸，且最小值接近真实执行动作。这解释了为什么 CEM 这类局部搜索能工作，但这是在受限机器人状态空间和短时程任务中的经验性质，不是对所有任务的理论保证。

对比实验中，论文比较了 Octo、VLA-BC 等基线，并特别对比 Cosmos——一个 7B latent diffusion 世界模型，训练数据规模达约 20M 小时。V-JEPA 2-AC 用约 62 小时机器人数据训练约 300M action predictor，在论文的 zero-shot Franka 设置中表现更强（S2 §3）。这个对比的重点不是“所有任务上谁最好”，而是说明：**冻结的通用视频表征 + 小型 action-conditioned dynamics，可以比端到端大规模生成式世界模型更具数据效率**。

## 7.6 V-JEPA 2-AC 的局限

1. **状态空间窄**：本体信息只有 7 维 end-effector state，不支持全身机器人、接触力、关节阻抗等复杂控制状态。
2. **目标是图像 latent**：论文 §4.3 明确当前只支持图像目标；没有文本 goal、reward goal 或抽象任务目标。
3. **长时程误差累积**：递归 rollout 会让误差累积；CEM 的搜索空间也随 horizon 增长而爆炸（S2 §4.3）。
4. **相机敏感**：论文指出对相机位置变化敏感，反映 encoder/动力学仍未形成完全视角不变的物理状态。
5. **不是完整机器人系统**：真实执行还依赖感知、标定、控制器、安全约束和硬件。V-JEPA 2-AC 只是其中的 latent dynamics/planning 组件。

---

# Part VIII — V-JEPA 2.1

V-JEPA 2.1 不是“更大一点的 V-JEPA 2”。官方仓库列出的四个核心改进是 Dense Predictive Loss、Deep Self-Supervision、Multi-Modal Tokenizers、model/data scaling（S6）；论文 arXiv:2603.14482 于 2026-03 发布（S3）。作者包括 McLane Mur-Labadia, Matthew Muckley, Amos Bar, Mahmoud Assran, Kanchana Sinha, Michael Rabbat, Yann LeCun, Nicolas Ballas, Adrien Bardes。

## 8.1 动机：全局任务强，dense 表征弱

V-JEPA 2 的 context token 在 masked-target-only 监督下逐渐承担 register-like 的全局聚合功能：它们携带全局语义，但不再精确保留局部位置/边界信息。S3 §1 给出的直接证据是冻结特征 linear probe：ADE20K segmentation 仅 22.2 mIoU，NYU depth 的 RMSE 为 0.682。与此同时，视频分类和时间理解仍然强。这说明问题不在“模型不够大”，而在监督信号的空间分布。

V-JEPA 2.1 的回答是：把 teacher target 的监督范围从 `M` 扩展到 `M ∪ C`，即 masked tokens + context tokens；但 context token 不能用同等权重，否则模型会被迫把容量花在局部重建上，伤害全局语义。

## 8.2 Dense Predictive Loss

总目标：

```text
L_dense = L_predict + L_ctx
```

`L_predict` 保留 masked-token latent prediction；`L_ctx` 对 context token 也做 teacher-target L1 regression，但每个 token 有距离衰减权重：

```text
λ_i = λ / sqrt(d_min(i, M))
```

`d_min(i, M)` 是 context token 到最近 mask block 的 block distance。靠近 mask 的 token 权重高，承担更强的局部预测职责；远离 mask 的 token 权重低，继续保留全局/语义功能。`λ` 在前 50–100 epoch warmup，之后固定；视频取 0.5，图像取 0.7（S3 §2.2、附录 A）。

论文的中间实验说明权重设计很关键（S3 §2.2）：固定全局 dense 权重能把 ADE20K 从 22.2 提到 33.9 mIoU，但 SSv2 从 72.8 掉到 62.5、ImageNet-1K 从 82.2 掉到 72.6。距离衰减的 Dense Predictive Loss 则是为了同时保住 dense 与全局两类表征。

## 8.3 Deep Self-Supervision

只有最后一层被监督时，中间层可以为了最终目标形成中间表示，但它们不直接满足“当前位置接近 teacher 对应层表征”的约束。V-JEPA 2.1 将监督加到 ViT-G 的四个层级：三个中间层和最终层，论文使用 block indices `[12, 24, 36, 48]`（S3 §2.3）。

实现方式：

```text
student 第 12/24/36/48 层特征
        ↓
channel 拼接 + MLP fusion
        ↓
predictor 对四个层级各输出一路预测
        ↓
L_predict 与 L_ctx 分别作用于四层 teacher targets
```

换句话说，deep supervision 不是简单给中间层加分类头，而是在自监督回归中构造多层级 teacher-student alignment。它让浅/中层保留更稳定的局部结构，深层继续承载语义预测；dense 任务因此不再只能从被全局聚合污染的最后一层读取信息。

论文报告该设计恢复了固定 dense loss 造成的全局性能下降，并和 Dense Predictive Loss 一起提高 dense 与全局任务（S3 §2.3）。训练后的 ViT-G 结果包括 SSv2 77.7、ImageNet-1K 85.5、ADE20K 47.9 mIoU、NYU depth RMSE 0.307（S3）。V-JEPA 2 对应的 ADE20K 22.2 与 NYU 0.682 突出显示了这组方法学变化的效果。

## 8.4 Multi-Modal Tokenizer

V-JEPA 2 的图像处理方式是把每张图复制 16 次成静态视频。这样统一了输入接口，但带来两个问题：额外时间 token 计算成本，以及“静态图像被强行赋予 16 帧时间轴”的错误表征偏置（S3 §2.3.4）。

V-JEPA 2.1 改用 modality-specific tokenizer：

| 模态 | tokenizer | 时间结构 |
| --- | --- | --- |
| 视频 | 3D convolution，patch `16×16×2` | 每 2 帧一个 temporal tubelet |
| 图像 | 2D convolution，patch `16×16` | 没有伪时间轴 |

同时引入 modality-learnable tokens/embeddings，让模型区分视频 token 与图像 token（S3 §2.3.4）。这样图像与视频仍共享主 encoder/predictor 训练框架，但不再要求图像假装成视频。论文报告 ADE20K 从 40.8 提升到 41.4 mIoU（S3 §2.3.4），说明这一改动在 dense 表现上有效。

## 8.5 数据与模型 scaling

V-JEPA 2.1 使用 **VisionMix163M**（S3 §2.3.5）。关键数据替换和重加权：

| 数据源 | V-JEPA 2 权重 | V-JEPA 2.1 权重 | 变化 |
| --- | ---: | ---: | --- |
| SSv2 | 0.056 | 0.170 | 提高强时间交互数据 |
| Kinetics | 0.188 | 0.010 | 大幅降低 |
| HowTo100M | 0.318 | 0.100 | 降低 |
| YT-Temporal-1B | 0.188 | 0.720 | 成为主要互联网视频来源 |
| ImageNet | 0.250 | 0 | 不再复制图像；由 LVD-142M 替换图像来源 |

数据 worker 分为视频和图文两类；batch 组合为 128 视频 + 2304 图像（S3 附录 A）。

模型从 V-JEPA 2 的约 1B ViT-g 扩展到约 2B ViT-G。论文的 scaling 实验显示，ViT-L 300M 到 ViT-G 2B 能带来一致提升，例如 SSv2 从 72.6 提到 76.1（S3 §2.3）。随后加入 cooldown 阶段：视频从 16 帧@256² 过渡到 64 帧@384²，图像从 256² 到 512²，最终得到上述 SSv2 77.7、IN1K 85.5、ADE20K 47.9、NYU RMSE 0.307 的配置。

训练主阶段为 135K iterations：learning rate 从 1e-4 warmup 到 5.25e-4（12K warmup）后保持，再加 12K cooldown 从 6e-4 decay 到 1e-6；EMA 为 0.99925；weight decay 0.04；predictor 加深到 24 层、384 维（S3 附录 A）。

## 8.6 蒸馏

V-JEPA 2.1 还把 ViT-G teacher 蒸馏到 ViT-B（约 80M）和 ViT-L（约 300M）（S3/S6）。与预训练的 EMA teacher 不同，蒸馏 teacher 是冻结的 ViT-G；loss 只作用在最后层；student 的 predictor 使用 12 层。训练分两阶段，分别使用 cooldown 前后的 ViT-G teacher（S3 §2.4）。

这提供了两个可用接口：

1. 小模型继承大模型的表征，便于有限显存部署。
2. 官方模型库同时保留 ViT-G 与蒸馏 ViT-B/ViT-L，研究者可按算力选择（S6）。

## 8.7 对机器人与导航的影响

V-JEPA 2.1 的机器人结果不是重新设计机器人头，而是检验更高质量的视觉状态表征能否改善 2-AC。它沿用 S2 的协议：训练约 300M、24 层 action-conditioned predictor，使用 Droid 原始视频和 end-effector 状态，loss 仍是 teacher forcing + 2-step rollout。区别只在 encoder 特征换成 V-JEPA 2.1（S3 §2.5）。

结果：零样本 Franka MPC 的 grasp 成功率相对 V-JEPA 2-AC 提升 +20%。论文解释是更强的深度/dense 理解改善了 latent state 对物体几何和空间关系的编码。这里应把因果链写为：

```text
better dense/depth-sensitive representations
    → better latent state for control
    → better action-conditioned rollout
    → higher grasp success
```

而不是宣称 V-JEPA 2.1 直接重新训练了机器人策略。

导航方面，论文将 V-JEPA 2.1 特征在导航数据集上 finetune，Tartan Drive 的 ATE 为 5.687，并报告推理速度比 NWM（Bar et al. 2025）快约 10×（S3 §2.5）。这说明 latent prediction 表征可以迁移到空间导航/轨迹任务，但仍是 finetuned 下游系统，不是 V-JEPA 2.1 原生规划器。

其他结果包括 Ego4D State-Object-Action 7.71 mAP、EK100 anticipation R@5 40.8（+2.8%）、YouTube-VOS 72.7 J&F、Pascal VOC 85.0 mIoU、PerceptionTest 83.1（S3）。这些数字应理解为方法学改进后的覆盖面证据，而不是把所有 benchmark 都解释成 reasoning 能力。

---

# Part IX — Version Comparison

下表把预训练模型与后训练系统分开；“N/A”表示该字段在该版本的主训练接口中不适用或不成立。

| Feature | V-JEPA | V-JEPA 2 | V-JEPA 2-AC | V-JEPA 2.1 |
| --- | --- | --- | --- | --- |
| Year | 2024-02-15（S1） | 2025-06-11（S2） | 2025-06-11，同论文 §3（S2） | 2026-03（S3/S6） |
| Main Goal | 证明视频 feature prediction 是独立 SSL 目标（S1） | 缩放视频表征，增强运动/时间理解（S2） | 在冻结 V-JEPA 2 上学习 action-conditioned latent dynamics（S2 §3） | 修复 dense 弱点、统一图像/视频 tokenizer 并扩展缩放（S3） |
| Input | 可见 video tokens | 可见 video/image tokens | frozen video features + 7D state + 7D action | 可见 video/image tokens |
| Video | 16 帧@4fps 为主，tubelet 2×16×16（S1/S5） | 16 帧起步，高配置最多 64 帧，4fps（S2/S6） | 16 帧@4fps，4 秒 Droid 片段（S2 §3.1） | 16 帧起步，cooldown 到 64 帧，4fps（S3 附录 A） |
| Image | N/A | ImageNet 图像复制为 16 帧静态视频（S2 §2.2） | N/A | LVD-142M 图像，2D tokenizer（S3 §2.3.4） |
| Action | N/A | 预训练无 action | `a_k = s_{k+1} − s_k ∈ R⁷`（S2 §3.1） | 预训练无 action；2-AC 协议可复用（S3 §2.5） |
| Robot Data | N/A | N/A | 约 62 小时 Droid 视频 + end-effector 状态（S2 §3.1） | 不改变 2-AC 数据；复用 Droid 协议（S3 §2.5） |
| Encoder | ViT-L/H，最高 ViT-H@384（S1/S5） | ViT-L/H/g，主模型 ViT-g 约 1B（S6） | 冻结 ViT-g encoder（S2 §3.1） | ViT-L/g/G；最大 ViT-G 约 2B（S3/S6） |
| Teacher | 同构 EMA encoder，0.998→1.0（S1） | 同构 EMA encoder，0.99925（S6） | 冻结 V-JEPA 2 encoder 提供 target 特征（S2 §3.1） | 同构 EMA encoder，0.99925（S3） |
| Predictor | 12 层/384 维 masked predictor（S1） | 12 层/384 维（S6） | 新增约 300M、24 层/1024 维 action-conditioned predictor（S2 §3.1） | 24 层/384 维 masked predictor（S3） |
| Action-conditioned Predictor | N/A | N/A | 核心组件，block-causal transformer（S2 §3.1） | 预训练 N/A；机器人实验沿用同规模 AC predictor（S3 §2.5） |
| Masking | multi-block：8×15% + 2×70%，贯穿时间（S1） | 沿用 V-JEPA multi-block（S2 §2.1） | N/A；改用相邻帧动作预测 | 沿用 multi-block，但 context 也进入距离加权 loss（S3 §2.2） |
| Mask Ratio | 平均约 90%（S1） | 平均约 90%，沿用策略（S1/S2） | N/A | masked target 仍约 90%；监督扩展到 context（S3） |
| Loss | masked-token latent L1（S1 Eq. 1/2） | masked-token latent L1（S2 §2.1） | `L_TF + L_2-step_rollout`，latent L1（S2 Eq. 2–4） | `L_predict + L_ctx`，两者均为 latent L1（S3 Eq. 1–3） |
| Dense Prediction | No；目标是 masked latent（S1） | No；context 仅作输入，dense 表现弱（S3 §1） | N/A | Yes；`L_ctx` 以 `λ/√distance` 监督 context（S3 §2.2） |
| Deep Supervision | No（S1） | No（S2） | N/A | Yes；ViT-G 第 `[12,24,36,48]` 层（S3 §2.3） |
| Tokenizer | 3D tubelet embedding 2×16×16（S1） | 视频 3D tubelet；图像时间复制（S2 §2.2） | 冻结 encoder 的 16×16×1408 特征图（S2 §3.1） | 视频 3D conv 16×16×2；图像 2D conv 16×16；modality token（S3 §2.3.4） |
| Dataset | VideoMix2M：HowTo100M + K400/600/700 + SSv2（S1） | VM22M：SSv2/Kinetics/HowTo100M/YT1B curated/ImageNet（S2 §2.2） | Droid 约 62 小时 | VisionMix163M：视频重加权 + LVD-142M 图像（S3 §2.3.5） |
| Dataset Scale | 约 2M 视频 | 约 22M 样本，>100 万小时 | 约 62 小时机器人交互 | 约 163M 数据条目（S3） |
| Model Scale | ViT-L 到 ViT-H | 约 300M/600M/1B；博客亦称 1.2B（S6/S8） | frozen ViT-g + 约 300M AC predictor | ViT-B 80M 到 ViT-G 2B，含蒸馏（S3/S6） |
| Representation Learning | 冻结特征 + attentive probe（S1/S7） | 更强时空表征；可对齐 LLM 做 VQA（S2） | 冻结表征作为控制状态（S2 §3） | 更平衡的全局与 dense 表征（S3） |
| Video Understanding | 强于像素目标，支持视频 probe（S1） | SSv2 77.3、Diving48 90.2、PerceptionTest 84.0 等（S2） | N/A 作为理解目标；其特征支持控制 | SSv2 77.7、Ego4D STOA 7.71、EK100 40.8 R@5 等（S3） |
| Future Prediction | masked spatio-temporal latent prediction（S1） | action-free latent temporal prediction 更强（S2） | `G_ψ(z_k,s_k,a_k) → z_{k+1}` 与 2-step rollout（S2 Eq. 2–3） | masked/context latent prediction更强；AC 预测靠后训练协议（S3 §2.5） |
| Action Prediction | N/A | 无 action-conditioned transition；EK100 下游 anticipation 39.7 R@5（S2） | Yes：给定 state/action 预测未来 latent（S2 §3.1） | 预训练 N/A；2.1 特征使 grasp 规划提升，AC 预测仍来自后训练（S3 §2.5） |
| Planning | N/A | N/A 直接规划；提供 state encoder | Yes：latent energy + CEM + receding-horizon MPC（S2 §3.2） | 原生预训练无 planner；导航 finetune 与 2-AC 协议验证可迁移性（S3 §2.5） |
| Robotics | N/A | N/A 预训练无机器人数据 | 零样本 Franka；reach 100%、PnP cup 80%、grasp cup 60% 等（S2 §3） | 相同 AC 协议下 grasp +20%；Tartan Drive ATE 5.687（S3 §2.5） |

**来源矛盾备注**：V-JEPA 2 主模型参数量存在官方来源差异——Meta 博客称约 1.2B，官方 GitHub README 技术表列 ViT-g 为 1B。本表采用论文/仓库的约 1B（S6），并保留该矛盾说明。

---

# Part X — Technical Evolution

## 10.1 修正后的演进路线

用户给出的分析框架基本方向正确，但按论文证据必须做两个修正：

1. **V-JEPA 2 与 V-JEPA 2-AC 不是先后发布的两个主干版本**。2-AC 是 S2 论文中的 post-training 系统，依赖冻结 V-JEPA 2 encoder。
2. **V-JEPA 2.1 不是单纯沿 2-AC 继续放大**。它回到 masked latent pretraining，修改 context supervision、层级监督、tokenizer 和数据分布；机器人能力是验证这些预训练改进的价值。

更准确的地图：

```text
V-JEPA 1
  │  证明 masked feature prediction 可以独立学视频表征
  ↓
V-JEPA 2
  │  数据 2M→22M、模型→1B、90K→252K、cooldown/高分辨率
  │  得到更强 action-free temporal representation
  ├─── V-JEPA 2-AC（同论文 post-training 分支）
  │        冻结 encoder；+ 7D state/action；
  │        训练 300M AC predictor；CEM/MPC 规划
  ↓
V-JEPA 2.1（新的预训练主干）
     dense context loss + deep supervision
     + image/video tokenizer + VisionMix163M + 2B/cooldown
     → 用新特征再接入 2-AC 协议，机器人 grasp +20%
```

## 10.2 为什么每个阶段发生

**V-JEPA → V-JEPA 2：从可行性到规模**

第一代已经证明 feature target 优于 pixel target，multi-block masking 能学语义特征。但 VideoMix2M 只有约 2M 视频、训练 90K、最大约 ViT-H。要支撑更广的动作、场景和长时间动态，必须增加数据分布、模型容量、训练步数和上下文长度。V-JEPA 2 论文正是把这四个变量作为 scaling axes（S2 §2）。

这一步的必要条件不是只有“更多 GPU”。22M 样本的数据 curation、YT1B retrieval、数据源采样权重、3D-RoPE 和 cooldown 分辨率调度共同解决了一个问题：**在保持 latent prediction 稳定的同时，把短序列表征扩展到更长、更复杂的时间动态**。

**V-JEPA 2 → V-JEPA 2-AC：从观察视频到可干预动力学**

互联网视频包含大量“别人做事”的观察，但没有与当前模型可控系统对应的 action label。一个机器人必须回答 counterfactual：

```text
如果我执行 a，未来状态会变成什么？
```

V-JEPA 2 预训练模型无法显式回答，因为 `a` 不在其输入空间。2-AC 的改动因此非常精准：冻结已学好的视觉状态 encoder，只补一个 action-conditioned predictor，用少量 Droid 数据学习控制量到 latent state 变化的映射（S2 §3）。这既保留互联网规模表征，又避免用 62 小时机器人数据重新学视觉。

**V-JEPA 2 → V-JEPA 2.1：从全局时间理解到平衡的全局/dense 表征**

 scaling 后暴露出新的结构性问题：masked-token-only loss 让 context token 变成全局聚合器，ADE20K/NYU 等位置敏感任务弱（S3 §1）。这不是靠 ViT-G 就自动消失；固定 dense 权重又会牺牲全局分类/动作理解。因此 2.1 的核心是重新设计 supervision geometry：

```text
mask token：继续保持 predictive objective
near-context token：距离加权 dense supervision
far-context token：低权重，保留全局语义
四个层级：防止监督只塑造最后一层
```

同时，图像复制成 16 帧的折中被专用 tokenizer 替换，数据权重也从大量 HowTo100M 转向更多 YT1B curated 和强时间数据 SSv2（S3 §2.3.4–2.3.5）。所以 2.1 的演进主题是“表示的质量与分辨率”，不是单纯参数量。

## 10.3 被保留、被替换和被新增的组件

| 组件 | 演进处理 |
| --- | --- |
| L1 latent loss | 保留；四个版本都没有改回像素回归 |
| EMA teacher + stop-gradient | 保留；V-JEPA 2/2.1 固定 0.99925 |
| multi-block masking | 保留；2.1 扩展监督到 context，而非放弃 masking |
| predictor | 从 12 层/384 维加深到 2.1 的 24 层/384 维；2-AC 另建 24 层/1024 维控制 predictor |
| absolute 3D sin-cos | V-JEPA 2 起替换为 3D-RoPE |
| VideoMix2M | 替换为 VM22M，再替换/重组为 VisionMix163M |
| 图像时间复制 | 2.1 替换为 modality-specific tokenizer |
| action interface | V-JEPA 2 预训练没有；2-AC 新增；2.1 只复用协议 |
| planner | V-JEPA 2 预训练没有；2-AC 增加 latent energy + CEM + MPC |

## 10.4 演进主题

整条线可以概括为三次目标扩展：

1. **表征预测化**：不要重建像素，要预测 teacher 的 contextualized latent。
2. **时间与规模扩展**：把表征学习扩展到更多数据、更长视频、更高分辨率。
3. **从观察性预测到干预性预测**：加入 action 和 goal，使 latent space 能被用于 counterfactual rollout 与 MPC。
4. **监督空间再平衡**：masked-only loss 学好全局语义但弱化局部结构；2.1 通过距离加权和多层监督同时保留 dense 与 global。

这条路线不是“每个版本都更通用”的直线，而是不断暴露前代 objective 的盲区后，对最小组件做定向修复。

---

# Part XI — V-JEPA vs Other Video Representation Methods

## 11.1 V-JEPA vs Pixel-level Video Prediction

| Dimension | Pixel Prediction | V-JEPA |
| --- | --- | --- |
| Prediction Space | RGB / pixel tensors，或 RGB diff、flow 等低层信号 | teacher encoder 输出的 contextualized latent vectors |
| Objective | 让生成帧接近 ground-truth pixels，常用 MSE/likelihood/diffusion denoising 目标 | L1 回归 masked/context 位置的 teacher representations |
| High-frequency details | 必须解释纹理、压缩噪声、光照和高频边缘；不可预测细节主导误差 | target encoder 已抽象掉像素细节；模型不负责还原每个像素 |
| Semantic representation | 表征是生成的副产物，质量依赖 decoder 与重建目标的偏置 | encoder 直接围绕可预测语义/时空结构训练；V-JEPA 实验显示 feature target 一致优于 pixel target（S1 §4.1） |
| Computational cost | 要解码大量低层比特；视频生成通常需要重型 decoder/diffusion 步骤 | 约 90% token 不进 student encoder；predictor 只输出低维 latent（S1/S5） |
| Multi-modal future | 同一过去的多个合法未来容易被回归平均成模糊帧；概率生成需要复杂采样 | latent target 可以处于语义一致的区域，不要求唯一像素未来 |
| World representation | 帧序列/像素轨迹；可看，但状态和动态不显式 | latent state + latent transition；更接近可规划的世界状态 |
| Planning suitability | 需要先生成完整未来，再评估像素；长时程昂贵且易漂移 | 可在 latent space rollout，用 `‖predicted latent − goal latent‖₁` 做 CEM/MPC（S2 §3.2） |

核心区别不是“V-JEPA 不预测未来”，而是**未来被定义在表征空间**。V-JEPA 1 的 diffusion decoder 也只用于把已冻结的 latent prediction 投影成可视化像素，不是训练目标（S1）。

## 11.2 方法家族比较

| 方法 | Prediction / Training Space | 核心目标 | 时间建模 | Action | 主要倾向 |
| --- | --- | --- | --- | --- | --- |
| MAE / OmniMAE | masked pixels | encoder-decoder 重建缺失 image/video patches（S1 相关工作与 baseline） | MAE 基本为图像；OmniMAE 统一 image/video 重建 | No | 学习从 mask 重建像素的表征 |
| VideoMAE / VideoMAEv2 | masked video pixels | 视频版 masked autoencoding；S1 将其作为 pixel-reconstruction baseline（S1 §4.5/附录） | tube/frame mask，但不预测 teacher latent | No | 时空重建表征，时间理解弱于特征预测目标 |
| DINO / DINOv2 / DINOv3 | 图像 views/teacher-student latent | 自监督 image representation；S3 指出其 dense features 强，但主要 image-based，不直接学 video temporal dynamics（S3 §1） | 通常逐帧，无原生视频 transition model | No | 强 dense/appearance representation |
| I-JEPA | image latent | 从 context block 预测大尺度 target blocks 的表征（S4） | N/A | No | 图像 JEPA；语义性由 target block 设计控制 |
| V-JEPA | video latent | masked spatio-temporal token 的 teacher representation L1（S1） | multi-block 贯穿时间，学习时空一致性 | No | motion/time-sensitive video representation |
| V-JEPA 2 | 大规模 video/image latent | 同一 masked latent prediction，但 22M 样本、1B 级模型、3D-RoPE、cooldown（S2） | 更长上下文，最多 64 帧，强 temporal/anticipation 表征 | No | 互联网规模 action-free 视频表征 |
| V-JEPA 2-AC | V-JEPA 2 特征空间 | `G_ψ(z,s,a) → next latent`；TF + rollout L1（S2 §3） | block-causal autoregressive latent dynamics | Yes | action-conditioned world model + CEM/MPC |
| Latent video prediction | learned spatiotemporal latent | 预测未来 latent 状态；与 pixel video prediction 相对（S2 related work） | transition model | 通常 No；世界模型变体可加 action | 计算更省、利于规划，但可能牺牲可读的生成质量 |
| Diffusion video prediction / Cosmos | pixels 或 VAE latent，通过去噪采样生成未来 | 生成式 conditional video synthesis；S2 将 Cosmos 7B latent diffusion 用作机器人规划 baseline（S2 §3） | 条件生成时序帧 | Cosmos 实验中有 action-conditioned finetune 版本 | 高保真样本和多样性，但 rollout/搜索成本高 |

这不是方法排名。关键问题是“模型被要求预测什么”：

```text
Reconstruction       → 补全输入的像素/低层信号
Representation pred. → 预测教师/目标网络 latent
Latent prediction    → 在状态空间预测未来/缺失表征
Generative pred.     → 采样完整未来视频
Action-conditioned   → 用控制变量区分可能的未来
```

V-JEPA 家族的位置很清楚：V-JEPA/2/2.1 属于 representation/latent prediction；只有 2-AC 分支显式进入 action-conditioned latent prediction。Cosmos 代表另一个方向：生成式视频世界模型能产出可读帧，但 S2 的 Franka 实验显示，其一次动作规划需要约 4 分钟，而 V-JEPA 2-AC 用更多采样也只需 16 秒（S2 §3）。

## 11.3 与传统视频预测的判别性问题

判断一个模型是否在做 JEPA 式学习，至少检查四点：

1. **target 是 latent 还是 pixel？** JEPA 的监督信号来自 teacher representation。
2. **有没有 pixel decoder 参与主 loss？** V-JEPA 主训练没有；可视化 decoder 是后接且冻结 encoder/predictor。
3. **评价的是表征距离还是像素距离？** V-JEPA 用 L1 latent distance。
4. **未来是否条件于 action？** 若没有 action，只是 action-free temporal prediction；若有 action，才谈 action-conditioned world model。

因此“latent video prediction”不是 V-JEPA 的同义词。V-JEPA 还要求 EMA teacher、stop-gradient、masking 和 contextualized target 的完整组合；而一般 latent world model 可以用 reconstruction pretraining 的 encoder、RL state encoder 或其他 self-supervised encoder。

---

# Part XII — V-JEPA × Latent Visual Reasoning

## 12.1 先给出边界

**V-JEPA 本身不是 Latent Visual Reasoning model。** 它没有语言/符号推理接口，没有显式多步 proof 或 search loop，没有任务条件化的 working memory，也没有被训练去回答“为什么/如果反过来会怎样”。V-JEPA 的 predictor 是学习出来的 latent regression/transition 模块；一次前向传播是 amortized prediction，不是可检查的推理过程。

准确的关系是：V-JEPA 提供了 Latent Visual Reasoning 可能需要的三类底层能力——visual latent state、masked latent inference 和 temporal prediction。是否形成 reasoning，取决于外层系统如何组合、约束、查询和验证这些 latent。

## 12.2 连接点一：Visual latent representation

V-JEPA encoder 可以把视频压缩成 spatio-temporal token/state：

```text
raw video
    → tubelet/frame tokens
    → V-JEPA encoder
    → z_{t:t+H}
```

这些 token 的价值在于：它们不是逐像素哈希，而是在 latent prediction pressure 下保留了时间结构、物体位置、运动一致性和语义外观。V-JEPA 2.1 进一步改善了 dense/local 几何信息，因此比 V-JEPA 2 更接近可用的 visual state encoder（S3 §1、§2.2）。

它们可以作为：

- latent world state `s_t`；
- visual memory / episode trace；
- LLM 或 reasoning head 的 visual token；
- policy/planner 的 observation encoder。

但不能自动等价为“reasoning token”。一个 token 有信息，不等于系统会做组合、搜索、因果推断或结论验证。是否适合 LVR，需要在具体任务上测试 token 对以下信息的线性/非线性可读性：对象身份、空间关系、接触状态、时间顺序、可逆性、目标相关性和不确定性。

## 12.3 连接点二：Masked visual prediction 作为 latent visual inference

V-JEPA 的核心机制是：

```text
visible context tokens
    ↓ encoder
latent context
    ↓ predictor + mask tokens
predicted latent for unseen/uncertain positions
```

这与 LVR 的共性是：**在信息不完整时，把缺失部分填进一个抽象状态空间，而不是先生成像素再抽取语义**。mask token 相当于一个待推断变量的 query；predictor 根据上下文和位置推断其 latent 值。

但这只是广义 inference 的一种形式，不是完整 reasoning。区别在于：

1. mask 的位置和数量由数据增强给定，不是模型主动提出的 question。
2. predictor 不形成显式假设集合，也不做反证/一致性检查。
3. 没有中间结论被保留为可查询的 reasoning trace。
4. 训练目标是接近 teacher，不要求答案具有因果可解释性。

对 LVR 研究者，可借鉴的设计不是照抄 masking，而是把“mask prediction”一般化为 **latent query prediction**：让模型面对显式 question、缺失状态、目标状态或 counterfactual probe 时，生成中间 latent 并接受一致性约束。

## 12.4 连接点三：Temporal prediction → latent reasoning steps

V-JEPA 2/2-AC 已经具备从当前状态推进到未来状态的形式：

```text
V-JEPA 2:
context tokens → future/masked latent

V-JEPA 2-AC:
z_t + s_t + a_t → ẑ_{t+1}
```

这可以抽象成 LVR 的更一般形式：

```text
visual observation
    → latent step 1
    → latent step 2
    → ...
    → latent visual conclusion
```

但要完成这个抽象，至少还缺五类机制：

1. **discrete/abstract temporal hierarchy**：V-JEPA 2 官方博客自述主要在单一时间尺度学习；LVR 往往需要短时运动、事件、因果片段和任务级计划的不同粒度。
2. **goal/question conditioning**：2-AC 只有 image goal；LVR 需要任务、问题、约束或假设条件进入 latent rollout。
3. **intermediate variable memory**：需要决定哪些中间 latent 被保留、更新、重读或剪枝。
4. **search与验证**：一次前向 rollout 不够时，需要 tree search、sampling、consistency check 或 energy ranking。
5. **符号/语言接口**：结论若要可解释，需要将 latent step grounding 到语言、对象、关系、动作或因果图。

因此，V-JEPA 更像 LVR 的 **latent substrate**，不是 LVR 算法本身。

## 12.5 Representation learning vs reasoning

Representation learning 回答：

```text
输入中哪些信息能被压缩成可用的 state？
```

Reasoning 回答：

```text
给定问题、约束、假设或目标，如何组合/变换/检验 state 以得出新结论？
```

V-JEPA 的 objective 学到的是前者：teacher-target regression 迫使 latent 保含预测所需的信息。benchmark 好只能说明某个 reasoning head 能从这些特征中读出答案，不能证明预训练模型内部已经执行了 reasoning。

对关键证据类型可做如下区分：

| 能力 | V-JEPA 家族中的证据 | 能否直接称为 reasoning |
| --- | --- | --- |
| temporal prediction | masked/context latent prediction；2-AC rollout | No。预测是必要材料，不是充分推理 |
| object permanence | S2 附录定性展示 open-gripper 动作下杯子位置保持不变，并提到 object constancy | 只能说 latent 有对应线索；需受控扰动/反事实测试 |
| physical dynamics | 2-AC 定性 rollout 能动画机器人、保持背景，并出现误差累积 | 说明学到局部动力学统计，不是显式物理定律 |
| spatial relationships | V-JEPA 2.1 dense/depth/segmentation 提升显著 | 表征支持空间查询，不等价于空间推理 |
| causal structure | action conditioning 可做有限 counterfactual rollout | 有 intervention 接口，但论文未证明因果结构发现 |
| abstract state | LLM 对齐后 VQA 结果强 | 成绩部分来自 LLM/对齐头，不能归因为 V-JEPA 自身 abstract reasoning |

最强的证据应当满足：

1. 在训练分布外的扰动下测试同一 latent。
2. 改变问题中的因果变量，观察 rollout 是否相应改变。
3. 比较中间 latent 与人类标注的中间状态/事件。
4. 阻断或替换中间 latent，检查结论是否按因果路径变化。
5. 区分 encoder 的信息存在性、probe 的可读性和模型的主动推理过程。

## 12.6 对 LVR 的迁移原则

可直接借用的思想：

1. **latent target，而不是 pixel target**：中间视觉推理状态不应被像素重建支配。
2. **query token**：mask token 可推广为 question、hypothesis、missing entity 或 goal token。
3. **teacher-student consistency**：对中间推理状态施加慢速/多层 target，防止表征漂移和 collapse。
4. **distance-weighted supervision**：离问题核心近的 latent 可承更多约束，远的保留全局语义。
5. **action conditioning**：即使不做机器人，也可以把操作符、逻辑变换、注意力动作或工具调用视为 `a_t`，学习 `z_t + a_t → z_{t+1}`。
6. **latent energy**：用 `D(rollout(z,a), z_goal)` 给候选推理路径打分。

不能直接照搬的部分：

- V-JEPA 的 4 fps/短 clip 不自动覆盖长时程事件。
- masked prediction 的 query 是随机/程序生成的，不是任务驱动的主动提问。
- EMA teacher 提供稳定性，但不提供逻辑正确性。
- AC predictor 的 action 是 7 维连续控制，不是通用认知操作符。
- image goal energy 可用于机器人 MPC，但不能解释为自然语言推理或抽象证明。

---

# Part XIII — Practical Research Implications

## 13.1 如果做 Latent Visual Reasoning，哪些思想最值得借鉴？

| V-JEPA 思想 | 值得继承的原因 | 应做的改造 |
| --- | --- | --- |
| latent-space prediction | 避免高频像素噪声支配学习；中间状态更抽象 | target 应来自任务一致 teacher、因果标注或可验证 rollout，而非只靠 EMA |
| masked/query prediction | 提供从 partial observation 推断 missing state 的机制 | 把随机 mask 换成任务驱动的 query：缺失物体、目标状态、反事实条件、问题 token |
| contextualized target | target 不孤立 patch，而看全视频后取位置表征 | 为 reasoning target 引入多步一致性，使中间状态依赖整题约束 |
| multi-level supervision | 防止所有职责压到最后一层 | 可在事件层、关系层、因果层分别设置 teacher/probe |
| distance-weighted context loss | 平衡局部结构与全局语义 | 权重可由与 query/goal 的相关性决定，而不只是几何距离 |
| teacher EMA + stop-gradient | 稳定目标、抑制 collapse | reasoning 版还需逻辑一致性、反事实一致性和外部验证 |
| action conditioning | 显式变量/操作符能改变 latent 状态 | 将 7 维机械动作泛化为 domain operations、tool calls、attention moves 或 symbolic edits |
| latent energy + search | rollout 可给候选路径打分 | energy 应结合任务约束、不确定性、可解释性和多假设验证 |

## 13.2 哪些组件可以直接使用？

**可直接作为组件使用：**

1. **冻结 V-JEPA 2.1 encoder**：作为视频/图像 latent state encoder。它在 dense、depth、segmentation 和时间理解上都强于 V-JEPA 2（S3）。
2. **distilled ViT-B/ViT-L**：算力受限时做视觉前端或 memory encoder（S3/S6）。
3. **masked/query predictor 骨干**：预测缺失 token 或中间 latent；需换掉随机 mask 生成器。
4. **2-AC predictor 架构**：作为 `state + operation → next state` 的 latent transition 模块；需要重新定义 action 与数据。
5. **CEM/receding-horizon search**：若模型有可微/可采样 transition，可迁移为 latent path search。
6. **距离加权 loss 与多层 loss**：用于训练自定义 latent reasoning substrate。

**需要重新设计，不能直接搬：**

1. **VideoMix/VM22M/VisionMix 采样权重**：这些权重服务视频表征，不一定服务因果推理。
2. **4 fps、短 clip 配置**：不足以覆盖长时程事件和多轮依赖。
3. **image-goal energy**：只能优化“到达视觉目标”，不能优化自然语言问题或抽象约束。
4. **7 维 end-effector action**：机械控制操作，不是认知/逻辑操作。
5. **下游 benchmark 分数**：不能作为 reasoning 是否发生的唯一证据。

## 13.3 哪些模块适合做 latent visual state encoder？

优先级建议：

```text
首选：V-JEPA 2.1 frozen encoder / distilled encoder
    理由：同时保留 global semantics、temporal structure 和 dense geometry。

次选：V-JEPA 2 frozen encoder
    理由：时间/全局表征强，但 dense/depth 状态较弱。

控制域：V-JEPA 2-AC 的 latent z_k
    理由：已经验证可作机器人动力学状态；
    但它来自 V-JEPA 2，局部几何不如 2.1。
```

若做 LVR，建议在 encoder 上加 object/relationship binding head、temporal event boundary head、uncertainty estimator、persistent entity memory 和 question/goal-conditioned token mixer。这样得到的是 reasoning-ready state，而不是裸 V-JEPA token。

## 13.4 哪些模块适合做 latent visual predictor？

| 选择 | 适用场景 |
| --- | --- |
| V-JEPA masked predictor | 从可见 context 推断缺失视觉/中间 latent |
| V-JEPA 2.1 24-layer predictor | 更复杂的多层 latent completion |
| V-JEPA 2-AC predictor | 显式操作/动作条件下的递归 rollout |
| 自定义 query predictor | 推理路径中的 question/hypothesis/goal conditioning |

设计上应保留四件事：

1. predictor 输入显式携带 query 位置/身份；
2. 输出与 stable teacher 或可验证 outcome 对齐；
3. rollout 能迭代，但有 stop/critique/consistency 机制；
4. loss 同时约束终局答案与中间状态。

## 13.5 Action-conditioned predictor 对 reasoning 的启发

2-AC 的核心启发不是机器人，而是**把变化显式条件化**：

```text
z_t + a_t → z_{t+1}
```

在 LVR 中，`a_t` 可以重新解释为视觉操作（zoom、track、compare、count）、关系操作（bind、group、check-contact）、时序操作（anticipate、backtrack、commit）、符号/工具操作（query table、run simulator、call calculator），以及假设操作（intervene、abduct、deduce）。

这样推理就变成在 latent state graph 中选择操作序列。CEM 只是最初的 search 算子；更合适的系统可用 MCTS、beam search、learned policy/value、reflection critic 或程序搜索。关键是保留 2-AC 的能力：**对同一当前状态比较不同操作后的 latent 后果**。

## 13.6 V-JEPA latent state 能否成为 reasoning substrate？

有条件地可以。它已经具备三个必要条件：

1. **高信息密度**：teacher prediction pressure 迫使 latent 保留可预测结构。
2. **时间连续性**：multi-block masking 和 AC rollout 让状态可沿时间传播。
3. **模块可复用**：encoder、predictor、energy、CEM 可分离接入外层系统。

但它还缺少四个充分条件：

1. 任务驱动的 query formation；
2. 中间状态的持久 memory 和可重写性；
3. 多假设生成、验证与回溯；
4. 对因果变量、语言约束和抽象规则的 grounding。

因此，最稳妥的结论是：

> **V-JEPA 可以作为 latent visual reasoning/world model 的状态与预测 substrate；要成为 reasoning system，还必须在其上增加目标条件、中间记忆、操作符、搜索和验证机制。**

---

# Final Sanity Check

- [x] V-JEPA 与 I-JEPA 已区分：I-JEPA 是图像版前身，V-JEPA 是视频特征预测（Part II）。
- [x] V-JEPA 与 V-JEPA 2 已区分：2M→22M/100 万小时、3D-RoPE、更长训练与更高配置（Part V–VI）。
- [x] V-JEPA 2 与 V-JEPA 2-AC 已区分：前者 action-free 预训练，后者冻结 encoder 的 action-conditioned post-training（Part VI–VII）。
- [x] V-JEPA 2.1 已单独分析：Dense Predictive Loss、Deep Self-Supervision、Multi-Modal Tokenizer、scaling/蒸馏（Part VIII）。
- [x] 已解释 JEPA 为什么预测 latent 而不是 pixel：高维性、高频细节、多模态未来、不可预测噪声、计算成本和重建耦合（Part I/IV/XI）。
- [x] 已解释 teacher / student：student/predictor 接受梯度，teacher 是 EMA target 且 stop-gradient（Part III/IV）。
- [x] 已解释 EMA：V-JEPA 1 为 0.998→1.0，V-JEPA 2/2.1 固定 0.99925（Part IV）。
- [x] 已解释 collapse：常数表征导致零 loss；防塌缩由 stop-gradient、EMA、predictor 不对称路径和 hard masking 共同承担（Part IV）。
- [x] 已解释 masking：3D multi-block 8×15% + 2×70%，平均约 90%，贯穿时间轴（Part III/V）。
- [x] 已解释 tubelet：2×16×16；并给出 token 数计算与版本差异（Part III）。
- [x] 已解释 predictor：输入 visible latent + mask tokens，输出 latent 预测，不输出 RGB（Part III/IV）。
- [x] 已给出 loss：V-JEPA/2 的 masked-token latent L1；2-AC 的 TF+rollout；2.1 的 `L_predict + L_ctx`（Part IV）。
- [x] 已解释 V-JEPA 2 的 world model 属性：强 latent state/action-free prediction；不与完整 planner 混同（Part VI）。
- [x] 已解释 action-conditioned prediction：`G_ψ(z,s,a) → future latent`，包含 TF 与 2-step rollout（Part IV/VII）。
- [x] 已解释 planning：latent energy Eq. 5、CEM、receding-horizon MPC 和 image goal（Part VII）。
- [x] 已解释 Dense Predictive Loss：context token 距离加权监督 `λ_i=λ/√d`（Part VIII）。
- [x] 已解释 Deep Self-Supervision：ViT-G `[12,24,36,48]` 四层预测/监督（Part VIII）。
- [x] 已解释 Multi-Modal Tokenizer：视频 3D conv、图像 2D conv，替代图像时间复制（Part VIII）。
- [x] 已区分 representation learning 与 reasoning：表征信息存在性、probe 可读性和主动推理过程不同（Part XII/XIII）。
- [x] 已分析 V-JEPA 与 Latent Visual Reasoning 的关系：latent state、query prediction、temporal rollout 三个连接点与缺失机制（Part XII/XIII）。
- [x] 关键技术事实来自 primary sources：S1–S6 的论文、官方仓库与配置，S7–S9 为官方页面/集合。
- [x] 已避免把非官方 extension 当成官方版本：Part I 明确官方家族、独立扩展和仅借用 JEPA 名称的方法。

## 最终结论

V-JEPA 家族的连续主线是 **masked latent prediction**：V-JEPA 证明视频特征预测能独立学表征；V-JEPA 2 用数据/模型/训练/分辨率扩展时间理解；V-JEPA 2-AC 补上 action-conditioned transition 和 latent planning；V-JEPA 2.1 修正 masked-only objective 的 dense 盲区，并让表征更适合控制与空间推理。它不是像素视频生成器，也不是现成 reasoning model，而是构建 latent visual world model 和 reasoning substrate 的一组已验证组件。
