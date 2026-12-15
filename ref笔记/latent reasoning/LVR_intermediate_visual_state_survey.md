# 面向 VLM 视觉推理的中间视觉状态重建调研报告

核查时间：2026-09-27，Asia/Shanghai。
报告性质：面向研究方向的文献综述（literature review），不是简单的论文摘要合集。
核心问题：**如果让 VLM 通过重建 / 预测 / 生成中间视觉状态（intermediate visual states）来增强视觉推理能力，目前学术界做到了什么程度？**
报告原则：原始论文与官方仓库优先；关键结论均可追溯；无法确认处写 `Not verified`；不同来源冲突时同时列出。

---

# Part I — Research Question

## 为什么"中间视觉状态重建"可能帮助视觉推理

人类解决复杂视觉问题（拼图、推箱子、心理旋转、空间推理）时，往往不是在语言里"想清楚"，而是在脑中**模拟中间视觉状态**——先想象物体旋转 15 度会是什么样，再判断结果；先脑补推箱子一次动作后的画面，再推下一步。这种"心理意象"（mental imagery）是多步空间推理的基础。

当前 VLM 的推理完全外化为语言 token：视觉证据被压缩为静态输入表征，然后所有中间推理都在语言空间中进行。这个设计带来一个关键瓶颈：**一旦视觉证据被语言化，细粒度的几何、空间、动态信息就会丢失**，模型容易产生"听起来合理但视觉上无据"的推理。如果让模型在中间步骤显式地重建 / 预测 / 生成视觉状态（不管是像素级、特征级还是隐空间级），有可能：

1. 迫使模型保留推理相关的视觉信息（信息瓶颈视角）
2. 为模型提供显式的视觉子目标（visual subgoal），方便 credit assignment
3. 让模型学习世界状态转移规律，提升空间和时间推理
4. 提供一种"视觉版 chain-of-thought"，比纯文本 CoT 更贴近任务本质

但这个假设**并不天然成立**。中间视觉状态的生成成本高、可能包含幻觉，甚至可能只是让模型把注意力从推理转移到像素重建上。本报告的任务就是通过文献证据判断这个假设的边界。

## 操作性定义：Intermediate Visual State

本报告将"中间视觉状态"按表征层级分为 5 级：

| Level | 表征形式 | 典型例子 |
| ----- | -------- | -------- |
| L1 像素空间 | 中间 RGB 图像 / 帧 | Astra 的新视角图，DeltaV 的中间状态图 |
| L2 特征空间 | 视觉 encoder 的中间特征 | Electric Sheep 的 per-step 激活 |
| L3 隐空间 | 连续 latent visual token | Mirage 的 mental imagery token，Future-L1 的 latent span |
| L4 时间视觉状态 | 未来 / 中间帧预测 | DeepSight 的 BEV 未来特征，Future-L1 的未来状态 |
| L5 世界状态 | 物体 / 场景状态转移 | ThinkJEPA 的 latent world model，Astra 的 world simulator |

同一篇论文可能覆盖多个层级。本报告明确区分每篇论文的层级归属。

---

# Part II — Search Method

## 搜索范围

**时间范围**：优先 2026-01-01 之后（Tier 1），如不足可扩展到 2025 年重要工作（Tier 2）。
**机构范围**：优先 OpenAI、DeepMind、Meta、MSR、NVIDIA、Apple、Amazon、ByteDance、阿里、腾讯、百度、华为、上海AI Lab、清华、北大、浙大、Stanford、MIT、Berkeley、CMU、Princeton、Oxford、ETH、EPFL 等。
**关键词**：intermediate visual state, visual state prediction, latent visual prediction, world model reasoning, mental imagery, thinking with images / video / imagination, chain-of-frame, latent sketchpad, imagine before you predict, visual subgoal, future state prediction reasoning 等。
**搜索工具**：arXiv API（多组关键词交叉搜索）、arXiv HTML 全文、arXiv PDF 直接下载（pypdf 提取文本）、本地已抽取的 22 篇 LVR 论文全文。

## 筛选标准

**必须满足**：
1. 论文的"中间视觉状态"必须**实际参与推理过程**（推理阶段生成 / 训练阶段通过中间状态监督推理），不只是生成漂亮图像
2. 必须有证据链（benchmark 结果、消融、因果分析）说明中间状态对推理的贡献
3. 优先 2026-01-01 之后发表 / 发布
4. 优先顶尖机构 / 大厂

**排除**：
1. 纯粹的 image / video generation 论文，生成结果没有进入推理
2. 纯粹的 representation learning 论文，不涉及下游 reasoning
3. 只在 abstract 中提到"中间视觉状态"但实际是文本 CoT 的论文

## 搜索覆盖的关键 Pattern

本报告从以下 7 个方向搜索并覆盖所有方向：

| Pattern | 描述 | 覆盖论文 |
| ------- | ---- | -------- |
| A 重建→推理 | 图像 → 重建中间视觉 → 推理 → 答案 | DeltaV |
| B 预测→推理 | 过去视觉状态 → 预测未来 → 推理 | DeepSight, Electric Sheep |
| C 想象→推理 | 输入 → 视觉想象 → 推理 → 答案 | Electric Sheep, Astra, Imagination Helps |
| D 隐状态→推理 | 输入 → latent 状态 → latent 推理 → 答案 | Mirage, Latent Sketchpad, Future-L1 |
| E 视频状态→推理 | 视频 → 时间状态预测 → 视频推理 | Future-L1, DeepSight |
| F 世界模型→VLM | 观察 → 世界模型 → latent 状态 → VLM → 推理 | Can World Models Benefit VLMs, ThinkJEPA, Astra |
| G 生成视觉证据 | 问题 → 生成视觉证据 → 视觉推理 → 答案 | Astra, DeltaV |

---

# Part III — Candidate Pool

通过多轮 arXiv 搜索，本报告建立了一个超过 **50 篇**论文的候选池。以下列出具有代表性的 **36 篇**候选（按相关性和时间排序），并标注是否最终入选。

## 高相关候选（最终入选或深度考虑）

| # | arXiv ID | 标题 | 年份 | 第一作者单位 | 入选理由 |
| - | -------- | ---- | ---: | ----------- | -------- |
| 1 | 2506.17218 | Machine Mental Imagery: Empower Multimodal Reasoning with Latent Visual Tokens | 2025-06 | UMass Amherst / MIT / MIT-IBM | 隐空间 latent visual token 的开创性工作（入选） |
| 2 | 2510.24514 | Latent Sketchpad: Sketching Visual Thoughts to Elicit Multimodal Reasoning in MLLMs | 2025-10 | Microsoft Research / Cambridge | 隐空间中间视觉状态（入选） |
| 3 | 2510.00855 | Can World Models Benefit VLMs for World Dynamics? | 2025-10 | CUHK / UCSB / HKUST / PKU | 世界模型 encoder 提升 VLM（入选） |
| 4 | 2511.21395 | MONET: Reasoning in Latent Visual Space Beyond Images and Language | 2025-11 | PKU / Kling / Amazon AGI | MONET 基准论文，用显式视觉操作训练 latent 推理（未入选本次 10 篇，属于已有 LVR 基准） |
| 5 | 2512.14691 | MMGR: Multi-Modal Generative Reasoning Benchmark and Evaluation | 2025-12 | Not fully verified | 生成式推理基准（候选） |
| 6 | 2601.10061 | CoF-T2I: Video Models as Pure Visual Reasoners for Text-to-Image Generation | 2026-01 | Not verified | Chain-of-Frame 推理（候选） |
| 7 | 2601.02771 | AbductiveMLLM: Boosting Visual Abductive Reasoning Within MLLMs | 2026-01 | Not verified | 视觉溯因推理（候选） |
| 8 | 2601.16007 | PhysicsMind: Sim and Real Mechanics Benchmarking for Physical Reasoning and Prediction | 2026-01 | Not verified | 物理推理基准（候选） |
| 9 | 2602.21157 | HALO: A Unified Vision-Language-Action Model for Embodied Multimodal Chain-of-Thought Reasoning | 2026-02 | Not verified | 具身多模态 CoT（候选） |
| 10 | 2602.22766 | Imagination Helps Visual Reasoning, But Not Yet in Latent Space | 2026-02 | Beijing Jiaotong / Tsinghua | 负面证据：latent token 因果效应有限（入选） |
| 11 | 2603.16870 | Demystifying Video Reasoning | 2026-03 | Not verified | 视频生成推理机理（候选） |
| 12 | 2603.20194 | MME-CoF-Pro: Evaluating Reasoning Coherence in Video Generative Models | 2026-03 | Not verified | CoF 推理一致性基准（候选） |
| 13 | 2603.22281 | ThinkJEPA: Empowering Latent World Models with Large Vision-Language Reasoning Model | 2026-03 | Northeastern / UT Austin / UCSD / UMD | V-JEPA + VLM 结合（入选） |
| 14 | 2603.25629 | LanteRn: Latent Visual Structured Reasoning | 2026-03 | CMU / Lisboa IST | Latent 视觉结构化推理（候选，用户已有本地文本） |
| 15 | 2603.29165 | LatentPilot: Scene-Aware Vision-and-Language Navigation by Dreaming Ahead with Latent Visual Reasoning | 2026-03 | Not verified | VLN 前向 latent 推理（候选） |
| 16 | 2605.08735 | CollabVR: Collaborative Video Reasoning with Vision-Language and Video Generation Models | 2026-05 | Not verified | VLM + VGM 协作推理（候选） |
| 17 | 2605.09693 | Do multimodal models imagine electric sheep? | 2026-05 | Apple | VLM 内生 mental imagery 的实证研究（入选） |
| 18 | 2605.10172 | V-ABS: Action-Observer Driven Beam Search for Dynamic Visual Reasoning | 2026-05 | Not verified | Action-Observer 视觉推理（候选） |
| 19 | 2605.10564 | DeepSight: Long-Horizon World Modeling via Latent States Prediction for End-to-End Autonomous Driving | 2026-05 | Alibaba / Tsinghua | 自动驾驶 latent 未来状态预测（入选） |
| 20 | 2605.15198 | ATLAS: Agentic or Latent Visual Reasoning? One Word is Enough for Both | 2026-05 | CUHK | Agentic 与 latent 统一框架（候选，用户已有本地文本） |
| 21 | 2605.18445 | What's Holding Back Latent Visual Reasoning? | 2026-05 | CMU / Lisboa IST | Latent 视觉推理瓶颈分析（入选） |
| 22 | 2605.23972 | Why We Need World Models for AGI: Where LLMs Fail and How World Models May Outperform | 2026-05 | Not verified | 世界模型必要性立场（背景） |
| 23 | 2605.26014 | STORM: Internalized Modeling for Spatial-Temporal Reasoning in Video-Language Models | 2026-05 | Not verified | 内化的时空推理（候选） |
| 24 | 2606.05769 | Imagine Before You Predict: Interleaved Latent Visual Reasoning for Video Event Prediction | 2026-06 | USTC / Shanghai AI Lab / CityU HK / Nanjing / Fudan / Zhejiang / UESTC | 视频 latent 未来状态推理（入选） |
| 25 | 2606.06476 | Thinking with Imagination: Agentic Visual Spatial Reasoning with World Simulators | 2026-06 | HKU / Shanghai AI Lab / SJTU / Fudan / Beihang | 主动调用世界模拟器想象（入选） |
| 26 | 2606.08719 | Thinking Without Images: Internalizing Visual Manipulation with On-Policy Self-Distillation | 2026-06 | Not verified | 视觉操作内化（候选） |
| 27 | 2607.08434 | DeltaV: Thinking with Visual State Updates in Unified Large Multimodal Models | 2026-07 | HUST / Xiaomi MiLM | 视觉状态更新范式（入选） |
| 28 | 2607.08763 | OpenCoF: Learning to Reason Through Video Generation | 2026-07 | Not verified | 视频生成推理（候选） |
| 29 | 2607.14187 | RxBrain: Embodied Cognition Foundation Model with Joint Language-Visual Reasoning and Imagination | 2026-07 | iFLYTEK（Not fully verified） | 具身认知 + 视觉想象（候选） |
| 30 | 2607.26769 | See2Think: Do Multimodal Models Really Use Intermediate Visual States? | 2026-07 | HKUST / CSU / Shanghai AI Lab 等 | 中间视觉状态使用评测（入选） |
| 31 | 2608.15869 | Beyond Visual CoT: Internalized Visual Thinking for Proactive Video Reasoning | 2026-08 | Not verified | 主动视频推理内化（候选） |
| 32 | 2608.20414 | StateSight: Benchmarking Latent Spatial-State Reconstruction in VLMs | 2026-08 | Thomas Jefferson High School（高中） | 单作者高中论文，未达机构标准（未入选） |
| 33 | 2608.26105 | VBVR-Pro: A Scalable and Verifiable Suite for Native Visual Reasoning | 2026-08 | Not verified | Native 视觉推理基准（候选） |
| 34 | 2608.28958 | CoVA-SFT: A Large-Scale Dataset for Chain of Visual Abstractions | 2026-08 | Not verified | 视觉抽象链数据集（候选） |
| 35 | 2609.11242 | From Evaluation to Enhancement: Benchmarking and Improving Think-with-Video Reasoning for Video Generative Models | 2026-09 | Not verified | 视频生成推理评测 + 增强（候选） |
| 36 | 2609.23184 | CausalWM: Causal Chain-of-Thought Reasoning for Embodied World Model | 2026-09 | Not verified | 因果 CoT 具身世界模型（候选） |

## 筛选过程说明

候选池覆盖所有 7 个 Pattern。筛选时遵循三条原则：
1. **证据优先**：有明确消融 / 因果分析 / benchmark 提升的论文入选
2. **多样性优先**：避免同一 Pattern 的重复论文堆砌，确保 A-G 各方向都有代表
3. **负面证据不可少**：Imagination Helps 和 Holding Back 两篇从反面检验假设

最终入选的 **12 篇**覆盖：
- 4 篇 Latent 视觉状态类（Mirage, Latent Sketchpad, Future-L1, + See2Think 作为评测）
- 3 篇像素 / 特征空间中间视觉类（DeltaV, Astra, Electric Sheep）
- 3 篇世界模型 / 预测类（WorldLM, ThinkJEPA, DeepSight）
- 2 篇负面证据 / 分析类（Imagination Helps, Holding Back LVR）

---

# Part IV — Final 12 Papers 深度分析

每篇论文统一按 15 个维度分析。重点关注：
1. 模型到底重建了什么（不要只写"视觉信息"）
2. 中间视觉状态是否**实际参与**推理
3. 消融实验是否证明了中间状态的因果作用
4. 与 V-JEPA 的关系

## Paper 1 — Mirage (Machine Mental Imagery)

### 1. Basic Information

- **Title**: Machine Mental Imagery: Empower Multimodal Reasoning with Latent Visual Tokens
- **Authors**: Zeyuan Yang, Xueyang Yu, Delin Chen, Maohao Shen, Chuang Gan
- **Institution**: University of Massachusetts Amherst + MIT + MIT-IBM Watson AI Lab
- **Date**: 2025-06-20 (arXiv v1)
- **arXiv**: <https://arxiv.org/abs/2506.17218>
- **Code**: Not verified

### 2. Research Problem

VLM 的解码端只能生成语言 token。当任务需要视觉想象（把拼图块旋转 90 度、推一次箱子）时，模型必须把视觉操作翻译成文字，然后从文字中"再想象"画面——这个过程会丢失几何细节。作者想问：**能不能让 VLM 直接在隐空间中生成"visual token"，作为推理的中间视觉状态，而不显式渲染成图像？**

### 3. Core Idea

Mirage 给 VLM 扩展一个**latent visual token 词表**，让模型在自回归解码时可以交错生成"文字 token"和"latent visual token"。这些 latent token 不通过 decoder 渲染成像素，但作为中间视觉状态，让模型在隐空间中完成"想象-更新-再推理"的循环。

### 4. Input → Intermediate State → Output

```text
输入图像 + 问题
      ↓
Vision Encoder + LLM
      ↓
文本推理若干步
      ↓
[latent visual token 生成] ← Stage 1 grounding 到视觉特征空间
      ↓
[继续 latent visual token / 文本 token]
      ↓
文本答案
```

### 5. What exactly is reconstructed?

**Latent visual tokens**——一组连续向量，不渲染为像素。它们在隐空间中模拟"中间视觉状态"：例如推箱子一步之后的局面、旋转 90 度后的拼图块。

### 6. Why reconstruct it?

**Reasoning improvement**。让推理过程本身包含视觉中间状态。与 Coconut（LLM latent reasoning）不同，Mirage 明确指出 VLM 中视觉子空间和文本子空间足够异质，因此需要显式 grounding 到视觉特征空间。

### 7. Training Objective

两阶段训练：

```text
Stage 1: L_stage1 = L_text + λ_1 · L_latent_grounding
         对齐 latent visual token 到视觉特征空间

Stage 2: L_stage2 = L_text (latent token 自由演化)
         让 latent token 作为中间推理状态
```

### 8. Inference Process

**Inference-time reconstruction**：模型在推理时**主动生成** latent visual token 作为中间状态。

### 9. Does it actually improve reasoning?

在 VSP（Visual Spatial Planning）空间规划任务上，Mirage 显著优于纯文本 baseline。例如 4x4 迷宫成功率约 63%。

### 10. Ablation Study

论文 Table 4：

| Variant | 3x3 | 4x4 | 5x5 | 6x6 | Avg |
| ------- | --- | --- | --- | --- | --- |
| Full model | 0.75 | 0.63 | 0.53 | 0.39 | 0.58 |
| w/o Stage 1 (无 grounding) | 0.69 | 0.58 | 0.46 | 0.36 | 0.52 |
| w/o Stage 2 (无 latent 自由演化) | 0.38 | 0.19 | 0.16 | 0.09 | 0.21 |

**关键结论**：仅靠 Stage 2 的自由 latent token（无 grounding）几乎等同于纯文本 baseline。

### 11. Evidence of Causality

**Medium-to-strong**。有消融实验证明两个训练阶段的作用，但没有做"替换 latent token 为噪声"这种因果干预。

### 12. Relationship to Latent Visual Reasoning

**Direct**。中间 latent visual token 本身就是 reasoning trajectory 的组成部分。

### 13. Relationship to V-JEPA

| Dimension | Mirage | V-JEPA |
| --------- | ------ | ------ |
| Prediction Target | 推理路径上的 latent visual token | 被遮挡视频 patch 表征 |
| Pixel / Feature / Latent | Latent | Feature/Latent |
| Masking | No | Yes |
| Temporal | No | Yes |
| Future Prediction | No（当前任务中间状态） | Yes |
| Action | No | No |
| Reconstruction | No | No |
| Reasoning | Yes | No |
| World Model | No | Yes |

两者都做 **latent visual state prediction**，但 Mirage 预测的是"推理过程的中间视觉状态"（任务驱动），V-JEPA 预测的是"视频的未来 / 遮挡部分"（感知驱动）。

### 14. Relationship to VLM

**Reasoning improvement + Latent reasoning**。直接增强 VLM 在空间规划任务上的推理能力。

### 15. Search Pattern Fit

强覆盖 **Pattern D — Latent state → Reason**，同时触及 **Pattern C — Imagine → Reason**。中间状态在推理时生成并参与答案路径。

---

## Paper 2 — Latent Sketchpad

### 1. Basic Information

- **Title**: Latent Sketchpad: Sketching Visual Thoughts to Elicit Multimodal Reasoning in MLLMs
- **Authors**: Huanyu Zhang, Wenshan Wu, Chengzu Li 等 12 人
- **Institution**: Microsoft Research + University of Cambridge
- **Date**: 2025-10-28 (arXiv v1)
- **arXiv**: <https://arxiv.org/abs/2510.24514>
- **Code**: Not released at time of this report

### 2. Research Problem

MLLM 在需要**视觉规划**的场景（比如在迷宫中规划路径）常常失败。现有做法要么让模型显式生成图像（训练成本高），要么通过外部工具（上下文切换成本）。作者提出：**让 MLLM 在隐空间里"画草图"**。

### 3. Core Idea

Latent Sketchpad 引入一个**内部视觉草稿本**。模型在推理时可以生成"latent sketch tokens"，这些 token 不渲染为像素，但**通过 adapter 回注到视觉 encoder 的特征空间**，作为下一轮推理的输入。

### 4. Input → Intermediate State → Output

```text
输入图像 + 问题
      ↓
Vision Encoder + LLM
      ↓
文本推理
      ↓
[生成 latent sketch tokens]（不渲染为像素）
      ↓
[adapter 投影回视觉特征空间]
      ↓
[LLM 再次处理（结合原输入 + sketch）]
      ↓
最终文本答案
```

### 5. What exactly is reconstructed?

**Latent visual sketch tokens**——不渲染为像素，但作为**下一轮视觉输入**的一部分回注到视觉处理流程。

### 6. Why reconstruct it?

**Reasoning improvement + Visual imagination**。类比人类"画草图帮助思考"，不是为了最终作品，而是为了让思考更清晰。

### 7. Training Objective

```text
L_total = L_text_answer + λ_1 · L_sketch_alignment + λ_2 · L_cosine
```

### 8. Inference Process

**Iterative reasoning**：可以多次生成 latent sketch 并回注，形成迭代推理。

### 9. Does it actually improve reasoning?

在 MazePlanning 数据集上，Gemma3+LS 成功率从 baseline 显著提升。OOD 泛化测试（6x6 迷宫）也显示出更强鲁棒性。

### 10. Ablation Study

| Variant | SR (%) | PR (%) | VSR (%) |
| ------- | ------ | ------ | ------- |
| Gemma3 + LS | 72.20 | 88.10 | 75.60 |
| w/o augmentation | 54.20 | 77.47 | 68.20 |
| w/ cosine L reg | 71.40 | 87.65 | 73.80 |

### 11. Evidence of Causality

**Medium**。有消融，但没有"替换 latent sketch 为噪声"的因果干预。

### 12. Relationship to Latent Visual Reasoning

**Direct**。

### 13. Relationship to V-JEPA

| Dimension | Latent Sketchpad | V-JEPA |
| --------- | ---------------- | ------ |
| Prediction Target | 推理中的 latent sketch | 被遮挡视频 patch |
| Pixel / Feature / Latent | Latent (回注到特征空间) | Feature |
| Masking | No | Yes |
| Temporal | No | Yes |
| Future Prediction | No（推理中间状态） | Yes |
| Action | No | No |
| Reconstruction | No | No |
| Reasoning | Yes | No |
| World Model | No | Yes |

### 14. Relationship to VLM

**Reasoning improvement + Latent reasoning**。

### 15. Search Pattern Fit

强覆盖 **Pattern D — Latent state → Reason**，并通过 iterative sketch 回注部分触及 **Pattern G — Generate intermediate visual evidence**。

---

## Paper 3 — Imagination Helps Visual Reasoning, But Not Yet in Latent Space（负面证据）

### 1. Basic Information

- **Title**: Imagination Helps Visual Reasoning, But Not Yet in Latent Space
- **Authors**: You Li, Chi Chen, Yanghao Li, Fanhu Zeng, Kaiyu Huang, Jinan Xu, Maosong Sun
- **Institution**: Beijing Jiaotong University + Tsinghua University
- **Date**: 2026-02-26 (arXiv v3)
- **arXiv**: <https://arxiv.org/abs/2602.22766>
- **Code**: 开源

### 2. Research Problem

近期 LVR 工作（包括 Mirage）声称在 latent 空间中做"想象"可以提升推理。**这个机制到底是如何起作用的**？作者用因果中介分析（Causal Mediation Analysis）严格检验。

### 3. Core Idea

把 latent reasoning 建模为因果链：**输入（treatment）→ latent tokens（mediator）→ 最终答案（outcome）**。检验 latent tokens 是否真的是"输入影响答案"的**中介**。

### 4. Input → Intermediate State → Output

论文同时分析已有 LVR 系统和提出一个受控对照方法。已有系统是：

```text
input X
  ↓
latent tokens Z（由 Monet / Mirage / LVR 等生成）
  ↓
answer Y
```

作者在 X、Z、Y 三处做扰动，检验 Z 是否是因果中介。CapImagine 对照则是：

```text
input X + question
  ↓
text-space visual imagination（用语言显式描述关键视觉状态）
  ↓
answer
```

### 5. What exactly is reconstructed?

论文本身主要不提出新的视觉重建器，而是**检查已有 latent visual tokens**。这些 token 来自 Monet、Mirage 等 latent reasoning 方法，理论上是中间视觉状态。探测结果显示它们编码的视觉语义有限、彼此相似。CapImagine 不做 latent/pixel reconstruction，而是用受监督的文本想象作为对照。

### 6. Why reconstruct it?

作者的动机是诊断而非证明重建有用。如果 latent tokens 真是中间视觉状态，那么输入扰动应当改变 latent tokens，latent token 扰动也应当改变答案。反过来，如果两条因果路径都很弱，就不能把"latent visual reasoning"简单解释为视觉推理。

### 7. Training Objective

诊断部分复用已有模型，不改变其原始目标。CapImagine 对照基于 Qwen2.5-VL-7B，用重构后的 Monet-SFT-125K 数据做 CoT SFT；其监督信号是文本答案/CoT，而不是 latent alignment loss（论文未给出统一新公式）。

### 8. Inference Process

因果分析在推理时对输入图像和 latent tokens 扰动。CapImagine 则在推理时显式生成文本视觉想象，再生成答案；不存在额外 latent channel 或像素渲染。

### 9. Does it actually improve reasoning?

对已有 latent 方法，论文的答案是"因果证据不足"。CapImagine 显示文本想象可以带来可测收益：在 HR perception benchmark 平均提升约 3.44%，在 TableVQA 上从 Monet 的 64.8 提高到 70.7。这支持"显式视觉想象有益"，但削弱"当前 latent token 已承载该能力"的说法。

### 10. Ablation Study

论文的核心消融不是删除某个模块，而是因果扰动：输入替换、latent token permutation/noise/swap、盲猜和图像对照。方法侧还在与 Monet 相同数据来源上消融 data rewriting、data filtering 和 methodology selection，保证 CapImagine 的比较更公平。

### 11. Evidence of Causality

**Strong negative evidence**。Input→latent 和 latent→answer 的双向扰动共同表明，当前被检验的 latent tokens 不是有效的视觉推理中介。这是本报告中因果方法最严格的负面证据之一。

### 12. Relationship to Latent Visual Reasoning

**Critical / Negative**。LVR 方向的核心负面证据。

### 13. Relationship to V-JEPA

未直接对比。但 causal mediation 的方法可以用来检验 V-JEPA 类模型的"latent 预测是否真的参与推理"。

### 14. Relationship to VLM

**分析性贡献**。告诉社区：当前 LVR 方法可能只是让模型多做了一点计算，而不是真的形成了"视觉推理"。

### 15. Search Pattern Fit

直接检验 **Pattern C / D** 中"imagine/latent state → reason"的因果有效性。结论是条件性负面：文本想象更有效，当前 latent visual state 尚未证明有效。

---

## Paper 4 — What's Holding Back Latent Visual Reasoning?（分析性论文）

### 1. Basic Information

- **Title**: What's Holding Back Latent Visual Reasoning?
- **Authors**: André G. Viveiros, Nuno Gonçalves, André F. T. Martins, Matthias Lindemann
- **Institution**: Carnegie Mellon University + Instituto Superior Técnico, Universidade de Lisboa
- **Date**: 2026-05-18 (arXiv v2)
- **arXiv**: <https://arxiv.org/abs/2605.18445>
- **Code**: LanteRn 项目

### 2. Research Problem

与 Paper 3 类似，质疑当前 LVR 方法。用一个统一分析框架研究多种 LVR 方法，找瓶颈。

### 3. Key Findings

1. **Latent token 塌缩**：多种 LVR 方法训练的 latent tokens 都**塌缩到嵌入空间窄小区域**，彼此相似，阻碍它们承载丰富的中间视觉状态
2. **数据集缺乏有效的中间步骤监督**
3. **训练目标与推理目标错位**

### 4. Input → Intermediate State → Output

论文分析统一化的 LVR 框架：

```text
input image + question
  ↓
intermediate image / oracle latent tokens
  ↓
generated latent tokens
  ↓
answer
```

作者把 oracle latent tokens 与 inference-time generated latent tokens 分开比较，并在推理时替换、屏蔽或扰动 latent tokens。

### 5. What exactly is reconstructed?

不重建像素。训练目标通常要求模型预测从中间图像编码得到的 oracle latent tokens。论文比较 LVR、Monet、ILVR 和 LanteRn 四类方法中的连续 latent blocks。

### 6. Why reconstruct it?

这些 latent tokens 的设计目的是让模型保留中间视觉信息并继续推理。论文检验这个目的是否实现，发现许多数据中中间图像信息可直接从原图恢复，因此 latent tokens 可能被绕过。

### 7. Training Objective

已有方法的通用形式可写为：

```text
L = L_next_token + γ · L_latent_alignment
```

其中 `L_latent_alignment` 让 generated latent blocks 接近 oracle latent blocks。不同方法的 oracle latent 构造和 free-running 方式不同，但都采用答案监督加 latent alignment 的组合。

### 8. Inference Process

标准推理时模型自回归生成 latent tokens 再生成答案。诊断实验额外使用 oracle latents、zero/noise/plausible-content 等替换。结果显示至少一种替换经常能维持原性能，说明标准生成的 latent tokens 可能被绕过。

### 9. Does it actually improve reasoning?

在 BLINK、V* 等评测中，标准 LVR checkpoint 的 latent token 扰动后性能变化有限。受控 diagnostic 数据集中，模型可以学会依赖 oracle latents，但 inference-time generated latents 的效果仍明显落后。因此当前通用数据上的 reasoning 增益证据不足。

### 10. Ablation Study

关键实验包括：oracle latent vs generated latent、latent replacement、pause-token baseline、masked training，以及要求中间状态包含答案必要信息的 Tetris-like diagnostic set。受控数据能诱导因果依赖，但泛化生成质量仍是瓶颈。

### 11. Evidence of Causality

**Medium-to-strong**。因果替换实验直接检验 latent tokens 是否必要，诊断数据集进一步证明"可以训练出依赖"。但论文的主要结论是现有方法和数据存在 latent bypass / representation collapse，而不是否定所有可能的 LVR。

### 12. Relationship to Latent Visual Reasoning

**Direct + Critical**。研究对象就是 LVR latent visual tokens，结论指出表征塌缩和训练数据导致中间状态不可靠。

### 13. Relationship to V-JEPA

| Dimension | Holding Back LVR | V-JEPA |
| --------- | ---------------- | ------ |
| Prediction Target | task-specific latent reasoning blocks | masked / future video representations |
| Pixel / Feature / Latent | Latent | Feature |
| Masking | No | Yes |
| Temporal | No | Yes |
| Future Prediction | No | Yes |
| Action | No | No |
| Reconstruction | No | No |
| Reasoning | Diagnostic / mixed | No language reasoning |
| World Model | No | Yes |

共同点是都在非像素 latent space 做预测；差异是 V-JEPA 用大规模时空预测学习表征，Holding Back 发现任务驱动 latent tokens 容易塌缩且被答案路径绕过。

### 14. Relationship to VLM

**诊断性贡献**。它说明增强 VLM 不能只添加 latent token 通道，还必须保证数据强制状态携带答案必要信息，并且推理时生成的状态仍然可区分、可验证。

### 15. Search Pattern Fit

直接审视 **Pattern D — Latent state → Reason**，并为后续 LVR 提供负面控制：latent state 必须通过替换/坍缩检验，不能只看最终准确率。

---

## Paper 5 — Do multimodal models imagine electric sheep? (Apple)

### 1. Basic Information

- **Title**: Do multimodal models imagine electric sheep?
- **Authors**: Santhosh Kumar Ramakrishnan, Carl Vondrick, Raja Giryes, Philipp Krähenbühl, Vladlen Koltun
- **Institution**: **Apple**（全部作者）
- **Date**: 2026-05-10 (arXiv v1)
- **arXiv**: <https://arxiv.org/abs/2605.09693>
- **Code**: Not released at time of this report

### 2. Research Problem

当 VLM 解决空间推理问题时，它的内部激活是否真的"想象"了中间视觉状态？**mental imagery 是不是 VLM 在训练中自发形成的副产品**？

### 3. Core Idea

巧妙的实验设计：**只监督模型输出动作序列**（解决拼图所需的 open-loop 动作），**不提供任何视觉监督**（没有告诉模型"这个动作之后画面是什么样"）。然后观察模型内部激活在每步动作之后是否**自发地**编码了中间视觉状态。

### 4. Findings

**是的，VLM 形成了 mental imagery**。每步动作后的**激活**编码了关于**中间视觉状态**的丰富信息。这表明一个**不完美的视觉世界模型作为副产品开始形成**。

### 5. What exactly is reconstructed?

**隐空间中的中间视觉状态激活**（activation encoding of intermediate visual states）。这些激活**不是显式的图像**，但通过探测可以解码出关于中间状态的信息。

### 6. Why reconstruct it?

**World modeling + Visual imagination**。mental imagery 是学习选择正确动作的**副产品**——为了解决任务，模型自发地学习了"中间状态预测"能力。**Emergent world modeling**。

### 7. Training Objective

基础：监督学习动作序列（`L_action`）。Sharpening 阶段引入 visual prediction head 和 visual CoT tokens。

### 8. Inference Process

**Inference-time reconstruction**（可选）：可以把每步的 16 个 visual tokens 作为 CoT 的一部分在推理时使用。

### 9. Does it actually improve reasoning?

**是**。把每步 **16 个 visual tokens** 加入 chain-of-thought，平均 solve rate 从 **83% 提升到 89%**。jigsaw 和 3D mental rotation 提升。

### 10. Ablation Study

论文 Appendix D.2 有多种 ablation，对比不同 visual supervision head 和 CoT token 设计。

### 11. Evidence of Causality

**Strong evidence**。不仅观察到 mental imagery 存在，还通过**causal intervention**（用 sharpened mental imagery 作为 CoT 输入）证明它**确实**提升推理。

### 12. Relationship to Latent Visual Reasoning

**Strongly related**。证明 VLM 内部可以自发形成 mental imagery，为 LVR 提供了实证基础。

### 13. Relationship to V-JEPA

| Dimension | Electric Sheep | V-JEPA |
| --------- | -------------- | ------ |
| Prediction Target | 推理中的中间视觉状态激活 | 被遮挡视频 patch 表征 |
| Pixel / Feature / Latent | Latent (activation) | Feature |
| Masking | No | Yes |
| Temporal | No | Yes |
| Future Prediction | Yes（下一步动作后的状态） | Yes |
| Action | Implicit（动作序列） | No |
| Reconstruction | No | No |
| Reasoning | Yes | No |
| World Model | Yes（emergent） | Yes（trained） |

**关键差异**：Electric Sheep 的 world model 是**自发涌现**的，V-JEPA 是**显式训练**的。

### 14. Relationship to VLM

**Reasoning improvement + Inference-time computation + Latent reasoning**。

### 15. Search Pattern Fit

强覆盖 **Pattern C — Imagine → Reason** 和 **Pattern B — Predict → Reason**；其内部状态由动作序列涌现形成，因而也触及 **Pattern F — World model → VLM**。

---

## Paper 6 — Astra (Thinking with Imagination)

### 1. Basic Information

- **Title**: Thinking with Imagination: Agentic Visual Spatial Reasoning with World Simulators
- **Authors**: Chenming Zhu, Jingli Lin, Yilin Long, Peizhou Cao, Tai Wang, Jiangmiao Pang, Xihui Liu
- **Institution**: HKU + Shanghai AI Lab + SJTU + Fudan + Beihang
- **Date**: 2026-06-04 (arXiv v1)
- **arXiv**: <https://arxiv.org/abs/2606.06476>
- **Project page**: <https://zcmax.github.io/projects/Thinking-With-Imagination>

### 2. Research Problem

VLM 在空间推理上严重受限于**给定的图像视角**。当需要从另一个视角思考时，模型无法推断。作者研究"thinking with imagination"：**主动向世界模拟器"想象"出新视角的观察，然后基于想象出的观察继续推理**。

### 3. Core Idea

Astra = **Astra-VL**（Qwen3-VL + RL 策略，决定何时调用模拟器）+ **Astra-WM**（Bagel + 视角一致性调优，输入图像 + 相机动作，输出**想象出的新视角观察**）。通过 **world-simulator-in-the-loop two-phase RL** 训练：第一阶段学会有效调用工具；第二阶段学会"选择性地想象"。

### 4. Input → Intermediate State → Output

```text
输入图像（多视角）+ 问题
      ↓
Astra-VL（Qwen3-VL + RL）
      ↓
决策：需要额外视角吗？
      ↓ 是
[自然语言相机动作请求]
      ↓
Astra-WM（Bagel + 视角一致性调优）
      ↓
[生成新视角观察 — 想象的视觉证据]
      ↓
Astra-VL 继续推理
      ↓
最终答案
```

### 5. What exactly is reconstructed?

**像素级新视角 RGB 图像**。L1 级像素空间的中间视觉状态，通过 world simulator 生成，有明确的相机动作条件。

### 6. Why reconstruct it?

**Visual imagination + World modeling**。off-the-shelf 图像生成器不够，需要**空间一致性**（pose + content）训练后的 world simulator 才能提供可靠的想象证据。

### 7. Training Objective

```text
Astra-WM: L_view_consistency = L_SFT + pose consistency + content consistency
Astra-VL: RL reward = f(任务成功率, 工具使用有效性, 选择性想象)
```

### 8. Inference Process

**Inference-time reconstruction + Iterative reasoning**。可以多次迭代。

### 9. Does it actually improve reasoning?

在 MMSI-Bench 上：
- Simulator-augmented Gemini-3-Flash: 45.1 → 49.5
- Qwen3-VL backbone: 29.8 → **38.8**（完整 Astra）
- MindCube: 36.8 → **42.7**（完整 Astra）

### 10. Ablation Study

关键消融：
1. **View Consistency Tuning**：off-the-shelf Bagel 收益有限；Astra-WM 显著提升 pose/content 一致性
2. **Two-phase RL**：单纯连接工具会降低 Qwen3-VL 性能；RL 训练后大幅提升
3. **Selective imagination**：Astra 学会"只在有用时调用"

### 11. Evidence of Causality

**Strong evidence**。特别是"off-the-shelf 生成器不行，但空间一致性调优后行"这一对比，直接证明了**空间一致性的想象观察才是有用的中间视觉状态**。

### 12. Relationship to Latent Visual Reasoning

**Strongly related**（像素级）。证明**主动获取中间视觉证据**这个 paradigm 有效。

### 13. Relationship to V-JEPA

| Dimension | Astra | V-JEPA |
| --------- | ----- | ------ |
| Prediction Target | 新视角像素图 | 视频遮挡 patch 表征 |
| Pixel / Feature / Latent | Pixel | Feature |
| Masking | No | Yes |
| Temporal | No（多视角） | Yes |
| Future Prediction | No | Yes |
| Action | Yes（camera motion） | No |
| Reconstruction | Yes | No |
| Reasoning | Yes（RL agent） | No |
| World Model | Yes | Yes |

**关键差异**：Astra 在**空间维度**上"想象"，V-JEPA 在**时间维度**上预测。

### 14. Relationship to VLM

**Reasoning improvement + Inference-time computation + World modeling**。

### 15. Search Pattern Fit

强覆盖 **Pattern C — Imagine → Reason** 和 **Pattern G — Generate intermediate visual evidence**；因外部 simulator 显式建模观察变化，也触及 **Pattern F — World model → VLM**。

---

## Paper 7 — Future-L1 (Imagine Before You Predict)

### 1. Basic Information

- **Title**: Imagine Before You Predict: Interleaved Latent Visual Reasoning for Video Event Prediction
- **Authors**: Tianxiang Jiang, Linquan Wu, Sheng Xia, Songze Li, Ziang Yan, Haoyu Yang, Yu Qiao, Yi Wang
- **Institution**: USTC + Shanghai AI Lab + CityU HK + Nanjing + Fudan + Zhejiang + UESTC
- **Date**: 2026-06-04 (arXiv v1)
- **arXiv**: <https://arxiv.org/abs/2606.05769>
- **Code**: <https://github.com/OpenGVLab/Future-L1>

### 2. Research Problem

视频事件预测（VEP）要求模型预测**未观察到的未来状态**。现有视频 MLLM 把中间推理**语言化**，这会**丢失细粒度的运动、几何、交互信息**，导致"听起来合理但视觉上无据"的幻觉。

### 3. Core Idea

**Future-L1** 引入**交错隐空间视觉推理**：在自回归解码时，让模型在**语言 token 和连续 latent visual span** 之间交替。latent span 在隐空间中"想象"未来的视觉状态。

训练两阶段：
1. **SFT**：从 TwiFF 风格轨迹构建 **Future-L1-50K**，通过 visual-gain 筛选，用 MSE 对齐 latent spans 到未来帧嵌入
2. **LA-DAPO**：latent-aware RL 目标，含 **outcome-contrastive** 和 **temporal-diversity** 奖励

### 4. Input → Intermediate State → Output

```text
观察到的视频前缀 + 问题
      ↓
Video MLLM（自回归解码）
      ↓
[文本 ... latent visual span 1 ... 文本 ... latent visual span 2 ...]
  （latent span 在隐空间"想象"未来状态）
      ↓
[继续推理]
      ↓
最终文本答案（预测未来事件）
```

### 5. What exactly is reconstructed?

**Latent visual spans**——L3 级隐空间中间视觉状态，被 **MSE 对齐到未来帧的嵌入**，实际上是**未来视觉状态的 latent 预测**。

### 6. Why reconstruct it?

**Reasoning improvement + Temporal world modeling**。语言化会丢失未来状态的视觉信息，latent span 保留细粒度的视觉语义。

### 7. Training Objective

```text
SFT: L_total = L_text + λ · L_latent_MSE (对齐到未来帧 embed)
最优 λ = 0.1

LA-DAPO: RL reward = w_1 · outcome_contrastive + w_2 · temporal_diversity
```

### 8. Inference Process

**Inference-time latent prediction**。

### 9. Does it actually improve reasoning?

FutureBench：Qwen3-VL-8B 61.0 → **85.4**（+24.4）。超越 SOTA Video-CoE **10.4** 点。
TwiFF-Bench：平均分数 2.44 → **3.04**。

### 10. Ablation Study

| Latent MSE weight λ | 1-Hop | 2-Hop | 3-Hop | Interp. | AVG |
| ------------------- | ----- | ----- | ----- | ------- | --- |
| 0.01 | 68.2 | 69.9 | 73.1 | 67.5 | 69.1 |
| **0.10** | 70.5 | 73.1 | 77.6 | 72.2 | **73.2** |
| 1.00 | 73.4 | 73.1 | 68.7 | 67.1 | 69.5 |

L_max=4 最优（73.2），L_max=64 显著降低（67.4）。

### 11. Evidence of Causality

**Medium-to-strong**。消融 + 超参扫描 + SFT-only vs RL 对比。3-Hop 和 Interp. 任务提升更大。

### 12. Relationship to Latent Visual Reasoning

**Direct**。把 LVR 扩展到视频领域。

### 13. Relationship to V-JEPA

| Dimension | Future-L1 | V-JEPA |
| --------- | --------- | ------ |
| Prediction Target | 未来视觉状态的 latent | 被遮挡视频 patch 表征 |
| Pixel / Feature / Latent | Latent | Feature |
| Masking | No（观察 prefix + 未观察 future） | Yes |
| Temporal | Yes | Yes |
| Future Prediction | Yes | Yes |
| Action | No | No |
| Reconstruction | No | No |
| Reasoning | Yes | No |
| World Model | Implicit | Yes |

**关键差异**：Future-L1 的未来预测是**推理驱动**的，V-JEPA 是**表征驱动**的。

### 14. Relationship to VLM

**Reasoning improvement + Latent reasoning**。

### 15. Search Pattern Fit

强覆盖 **Pattern B — Predict → Reason**、**Pattern D — Latent state → Reason** 和 **Pattern E — Video state prediction → Reason**。

---

## Paper 8 — DeltaV

### 1. Basic Information

- **Title**: DeltaV: Thinking with Visual State Updates in Unified Large Multimodal Models
- **Authors**: Pengjie Wang, Linger Deng, Zujia Zhang, Shaojie Zhang, Zhenbo Luo, Pei Fu, Jian Luan, Xiang Bai, Yuliang Liu
- **Institution**: HUST + MiLM Plus, Xiaomi Inc.
- **Date**: 2026-07-09 (arXiv v1)
- **arXiv**: <https://arxiv.org/abs/2607.08434>
- **Code**: <https://github.com/Pengjie-W/DeltaV>

### 2. Research Problem

ULMMs 支持"思考时生成中间图像"的推理。但**每次都要生成完整图像**，导致 1) visual token 冗余；2) 关键的状态转移信号被稀释。这不是像素生成本身的问题，而是**把每一步都当作"独立全图生成"**的问题。

### 3. Core Idea

**视觉状态更新范式**：条件于历史视觉状态，增量地预测**紧凑的 update tokens**。引入 **Temporal Similarity (TSIM) Router**：当边际重建增益低于阈值时停止分配 token。构建 **StructCoT**：1.05M 样本，44 个任务域。

### 4. Input → Intermediate State → Output

```text
输入图像 Z0 + 问题
      ↓
ULMM（语言 + 视觉生成统一模型）
      ↓
[文本推理 ... Δ1 (visual update tokens)]
      ↓
[Z1 = Z0 + Δ1 → 下一步]
      ↓
[文本推理 ... Δ2]
      ↓
[Z2 = Z1 + Δ2]
      ↓
[文本推理 ...]
      ↓
最终答案
```

### 5. What exactly is reconstructed?

**像素空间的视觉状态增量 Δt**，而不是全图。每个 Δt 是紧凑的 visual update token 序列。

### 6. Why reconstruct it?

**Reasoning improvement**。视觉推理本质是**状态的稀疏转移**，不是独立全图序列。用 delta 让监督信号聚焦到**关键的视觉转移**。

### 7. Training Objective

```text
L_total = L_text + λ_1 · L_visual_generation + λ_2 · L_reasoning
```

TSIM Router 离线校准。

### 8. Inference Process

**Inference-time reconstruction + Iterative reasoning**。

### 9. Does it actually improve reasoning?

- Visual update vs full image：tokens 减少 **55.6%**，推理提升 **3.3%**
- DeltaV-2B 超越更大开源模型 **8.4%** on in-domain
- 超越同规模 Qwen3-VL-2B **5.9%** on external

### 10. Ablation Study

直接对比 full-image vs visual-update 范式，visual-update 更好。

### 11. Evidence of Causality

**Strong evidence**。消融直接对比两种范式，相同训练条件下 visual-update 更好。

### 12. Relationship to Latent Visual Reasoning

**Strongly related**（L1 像素级，但以紧凑 delta 形式）。与 Future-L1 的**纯隐空间**路径形成对比。

### 13. Relationship to V-JEPA

| Dimension | DeltaV | V-JEPA |
| --------- | ------ | ------ |
| Prediction Target | 视觉状态变化 Δt（像素 delta） | 视频遮挡 patch |
| Pixel / Feature / Latent | Pixel (delta) | Feature |
| Masking | No | Yes |
| Temporal | No | Yes |
| Future Prediction | No | Yes |
| Action | No | No |
| Reconstruction | Yes | No |
| Reasoning | Yes | No |
| World Model | No | Yes |

### 14. Relationship to VLM

**Reasoning improvement + Inference-time computation**。

### 15. Search Pattern Fit

强覆盖 **Pattern A — Reconstruct → Reason** 和 **Pattern G — Generate intermediate visual evidence**，并部分触及 **Pattern C — Imagine → Reason**。

---

## Paper 9 — See2Think

### 1. Basic Information

- **Title**: See2Think: Do Multimodal Models Really Use Intermediate Visual States?
- **Authors**: Siyu Yan, Zhuoran Yan, Haiying Xu, Panhao Zhou, Jingyu Chen, Chenhao Ji, Shuo Cao, Yongheng Zhang, Haoze Liu, Siyu Zhang, Xiwen Gu, Yihao Liu, Alex Jinpeng Wang
- **Institution**: 第一作者同时属于 HKUST 与 Shanghai AI Laboratory；合作单位包括 Central South University、HKUST(GZ)、USTC、Fudan University、Wuhan University
- **Date**: 2026-07-29（arXiv v1）
- **arXiv**: <https://arxiv.org/abs/2607.26769>
- **Project page**: <https://sgysy.github.io/seetothink/>
- **Code / Benchmark repository**: <https://github.com/CSU-JPG/See2Think>；模型 checkpoint: Not released

### 2. Research Problem

很多系统开始让 MLLM 在推理中画线、裁剪、标注或生成中间图像，但现有评测大多只看最终答案，无法回答三个问题：模型提出的视觉操作是否任务相关？渲染出来的视觉状态是否忠实执行了该操作？后续推理是否真的依赖返回的视觉证据？See2Think 把"中间视觉状态是否被真正使用"本身作为评测对象。

### 3. Core Idea

论文不提出新模型，而是提出 **See2ThinkBench + Visual Action-of-Thought（VAoT）** 评测框架。模型每一步输出文本 thought 和结构化视觉动作；外部 renderer 执行动作并返回新视觉状态；模型再基于该状态继续推理。框架在四个受控设置下比较行为：纯 CoT、只规划动作但不渲染、闭环渲染、任务相关错误渲染。

### 4. Input → Intermediate State → Output

```text
输入图像 + 问题
      ↓
MLLM 生成 textual thought
      ↓
MLLM 生成结构化 visual action
      ↓
External Renderer 执行 highlight / crop / draw line / annotate
      ↓
返回中间视觉状态 Rt
      ↓
MLLM 结合 I, q, {T_i, A_i, R_i} 继续推理
      ↓
最终答案
```

### 5. What exactly is reconstructed?

不是模型从头生成 RGB 全图，而是**由外部 renderer 根据模型的结构化动作渲染中间视觉状态**。状态通常是对原图的高亮、裁剪、放大、辅助线绘制或关系标注，因此属于 L1 像素级中间视觉证据。

### 6. Why reconstruct it?

作者把"视觉状态的 utility"和"模型对视觉状态的 behavioral dependence"分开。一个模型可能声称使用了草图，但如果把草图替换成任务相关的错误反馈仍不掉点，说明它没有真正使用视觉状态。这个设计使评测更接近因果诊断。

### 7. Training Objective

无模型训练目标。See2Think 是 benchmark / protocol，评测已训练的 proprietary 和 open-source MLLM。

### 8. Inference Process

四个推理设置：

1. **CoT**：模型只基于原图和问题做文本推理。
2. **VAoT-NoRender**：模型生成视觉动作，但动作不执行。
3. **VAoT**：动作被执行，模型收到渲染后的中间状态。
4. **VAoT-WrongRender**：模型收到自然但任务相关的错误视觉反馈，用于检验行为依赖。

### 9. Does it actually improve reasoning?

结论是**条件性提升，不是普遍提升**。在 1,200 个样本上：

- GPT-5.5：CoT 50.2% 最好，VAoT-NoRender 48.0%，VAoT 44.6%。
- Gemini 3.5 Flash：VAoT-NoRender 58.2% 最好，VAoT 56.2%。
- GPT-o3：VAoT 43.8% 略高于 CoT 43.5%。
- Qwen3-VL-32B-Instruct：CoT 38.7% 最好，VAoT 35.7%。

也就是说，不同模型分别偏好 text-first、planner-first 或 closed-loop 模式；中间视觉动作本身不是 universal booster。

### 10. Ablation Study

核心消融就是 wrong-render intervention。错误渲染通常降低准确率，例如 GPT-5.5 从 44.6% 降到 42.3%，GPT-o3 从 43.8% 降到 39.3%，Gemini 3.5 Flash 从 56.2% 降到 53.9%。这说明模型在某些环境中确实依赖返回的视觉反馈，但这种依赖不等于正确渲染带来了净收益。过程分析还显示 action relevance 很高，而 render faithfulness 偏低，说明"会选操作"不等于"能产生可靠视觉证据"。

### 11. Evidence of Causality

作为对领域的诊断，证据较强：caption-solvable filtering、NoRender、WrongRender 构成了对"是否需要图像、是否需要执行动作、是否真的使用渲染结果"的干预链。但作为对"中间视觉状态能否提升推理"的正面证据，结论是谨慎的：任务、模型和环境共同决定收益。

### 12. Relationship to Latent Visual Reasoning

**Indirect**。See2Think 处理的是外部像素级 visual workspace，不是 latent token 推理。但它对 LVR 很重要：任何声称 latent token 是"内部草图 / 内部视觉状态"的方法，都应回答 See2Think 式问题——latent token 是否任务相关、是否可执行为有效视觉证据、后续答案是否依赖它。

### 13. Relationship to V-JEPA

| Dimension | See2Think | V-JEPA |
| --------- | --------- | ------ |
| Prediction Target | 不预测视觉状态，只评测动作渲染状态 | 视频遮挡 / 未来 patch 表征 |
| Pixel / Feature / Latent | Pixel | Feature |
| Masking | No | Yes |
| Temporal | No | Yes |
| Future Prediction | No | Yes |
| Action | 视觉编辑动作 | No |
| Reconstruction | External rendering | No |
| Reasoning | Diagnostic | No |
| World Model | No | Yes |

### 14. Relationship to VLM

**Inference-time evaluation / diagnosis**。它不直接增强 VLM，但给出了一种训练和评估指标：未来的 visual CoT 或 LVR 模型不能只报告最终准确率，还应报告 action relevance、render faithfulness、feedback uptake 和 corrupted-feedback sensitivity。

### 15. Search Pattern Fit

覆盖 **Pattern G — Generate intermediate visual evidence**，但结论偏中立：模型会生成并依赖视觉证据，正确证据未必带来稳定增益，错误证据则会造成明显下降。

---

## Paper 10 — Can World Models Benefit VLMs for World Dynamics?（WorldLM / DyVA）

### 1. Basic Information

- **Title**: Can World Models Benefit VLMs for World Dynamics?
- **Authors**: Kevin Zhang, Kuangzhi Ge, Xiaowei Chi, Renrui Zhang, Shaojun Shi, Zhen Dong, Sirui Han, Shanghang Zhang
- **Institution**: Peking University + HKUST + CUHK + UC Santa Barbara
- **Date**: 2025-10-01（arXiv v1）
- **arXiv**: <https://arxiv.org/abs/2510.00855>
- **Project page**: <https://dyva-worldlm.github.io/>
- **Code / checkpoint / dataset**: Not verified in extracted paper text

### 2. Research Problem

主流 VLM 依赖 SigLIP / CLIP 等静态语义 encoder。这类特征适合识别"图里有什么"，但对跨视角、空间布局、物体运动和未来动态的建模不足。作者问：视频生成世界模型已经学到了时间一致的结构和运动先验，这些先验能否迁移为 VLM 的视觉 encoder？

### 3. Core Idea

提出 **World-Language Model（WorldLM）**，把 Stable Video Diffusion（SVD）重新用作 **Generative Encoder**。关键不是渲染视频，而是让输入图像在 SVD latent 中执行一次 Euler 去噪步，再抽取 U-Net 中间 hidden features 作为"dynamic state tokens"。这些 token 与 SigLIP 语义 token 拼接后送入 LLM。最佳版本叫 **Dynamic Vision Aligner（DyVA）**。

### 4. Input → Intermediate State → Output

```text
输入图像 / 多图
      ↓
SigLIP：静态语义 tokens
      ↓
SVD：VAE latent z0 复制为 T-frame 初始视频 latent
      ↓
一次 Euler denoising step：Z1 = Z0 + Δσ fθ(Z0, σ0, c)
      ↓
抽取 U-Net middle-layer hidden features Dimg
      ↓
Projector 对齐后与 SigLIP tokens / text tokens 拼接
      ↓
LLM 生成答案
```

### 5. What exactly is reconstructed?

不重建 RGB 帧，也不输出可见中间图像。模型获得的是 **SVD 世界模型在一次 latent dynamics update 后的 U-Net hidden representation**。可以理解为对"当前图像可能如何演化"的 latent 预测特征，而不是显式未来帧。

### 6. Why reconstruct it?

主要是 **Representation improvement**，进而支持空间 / 多视角推理。SVD 的视频预训练内化了运动一致性和跨视角外观变化；一次 denoising step 的中间特征可以携带这些 dynamics prior。论文称这使 VLM 从只描述静态内容的 reasoning paradigm 转向会"envision"动态可能性的 paradigm。

### 7. Training Objective

使用单阶段 instruction tuning，训练 projector 和 LLM；SigLIP 与 SVD encoder 冻结。核心目标是文本答案的自回归语言建模损失：

```text
L_total ≈ L_language_answer
输入 token = [P_sem(SigLIP features); P_dyn(SVD dynamics features); text]
```

论文没有把 SVD 特征与未来帧做显式 MSE / contrastive 对齐作为主要训练目标。作者还尝试用 text loss 微调 SVD U-Net / VAE，但效果不稳定甚至降低性能。

### 8. Inference Process

World-model latent 在推理时作为输入表征生成，但不是答案前逐步展开的 visual CoT。默认 latent tensor 设置为 8 个 frame slot；对 K 张输入图，把它们均匀放进 keyframe slot，再执行一次 SVD dynamics step。因此它更像"世界模型增强的视觉输入编码"，而非 iterative visual state transition。

### 9. Does it actually improve reasoning?

有明显选择性提升：

- **MindCube**：DyVA-Qwen2.5-7B 49.8%，超过 LLaVA-OneVision-7B 的 47.4%，高于 GPT-4o 的 38.81%。论文称相对 GPT-4o 有 28.3% lead。
- **VSR**：DyVA-7B 67.1%，高于 Prism-SigLIP / Prism-DinoSigLIP 的 64.97% / 65.46%。
- **TallyQA**：DyVA-Qwen2.5-7B 68.11%，明显高于 Prismatic baseline 的 62.25% / 62.93%。
- **3DSR-Bench-real 多物体子集**：49.6%，高于 baseline 约 40%。

但 VQAv2、TextVQA 等语言 / OCR 依赖任务上，加入 SVD token 可能稀释语义精度。SAT 的 action sequence 和部分 MMSI 任务也不稳定。

### 10. Ablation Study

关键消融包括：

1. **VAE-only vs SVD-only**：VAE-only 几乎全面更差，说明仅压缩 latent 不够，SVD 预测式 dynamics step 是关键。
2. **Semantic encoder 选择**：SigLIP+SVD、CLIP+SVD、DinoSigLIP+SVD 均优于 DINO+SVD，说明世界模型 latent 需要文本对齐语义特征补充。
3. **微调 U-Net / VAE with text loss**：U-Net 可训练收益不一致，U-Net+VAE 同时微调广泛下降。

这些实验支持"SVD latent 带来 dynamics-aware representation，但必须与语义 encoder 配合"。

### 11. Evidence of Causality

**Medium-to-strong**。有 controlled comparison：同一训练框架下替换 VAE-only / SVD-only / 不同 semantic encoder，可以看到 dynamics latent 的贡献。但没有做"把 SVD dynamic token 换成噪声"或"对中间 latent 做因果干预"的强证据，因此无法完全排除部分收益来自额外容量或额外 token。

### 12. Relationship to Latent Visual Reasoning

**Indirect to strongly related**。它没有让模型在答案前生成一串可解释 latent visual thought，但它证明世界模型 latent 可以进入 VLM 表征并改善空间 / 多帧推理。可以把 DyVA 看作"LVR 的静态表征基础"，而不是完整 LVR 架构。

### 13. Relationship to V-JEPA

| Dimension | DyVA / WorldLM | V-JEPA |
| --------- | -------------- | ------ |
| Prediction Target | SVD 一次 dynamics update 后的 hidden state | 被遮挡 / 未来视频 patch 表征 |
| Pixel / Feature / Latent | Latent | Feature |
| Masking | No | Yes |
| Temporal | 通过 replicated frame slots 模拟 | Yes |
| Future Prediction | Partial，不输出显式 future | Yes |
| Action | No | No |
| Reconstruction | No pixel decoding | No |
| Reasoning | Through LLM VQA | No |
| World Model | SVD generative prior | Explicit latent predictor |

两者共享"在非像素空间预测视觉状态"的思想；DyVA 借视频生成模型的 latent prior，V-JEPA 使用 JEPA 式自监督 latent prediction。

### 14. Relationship to VLM

**Vision encoder improvement + Cross-modal alignment**。DyVA 不是把 visual state 变成推理链，而是把世界模型先验注入视觉输入表征。它的主要启示是：dynamics-aware latent 对空间 / 多视角推理有价值，但单独使用会损害语义和语言密集任务。

### 15. Search Pattern Fit

覆盖 **Pattern F — World model → VLM**，并部分触及 **Pattern B — Predict → Reason**。但由于中间状态只在输入编码阶段使用一次，尚未形成 Visual Reasoning State Transition。

---

## Paper 11 — ThinkJEPA

### 1. Basic Information

- **Title**: ThinkJEPA: Empowering Latent World Models with Large Vision-Language Reasoning Models
- **Authors**: Haichao Zhang, Yijiang Li, Shwai He, Tushar Nagarajan, Mingfei Chen, Jianglin Lu, Ang Li, Yun Fu
- **Institution**: Northeastern University + UC San Diego + University of Maryland + UT Austin + University of Washington
- **Date**: arXiv v2 2026-06-16；arXiv 编号对应 2026-03 首发
- **arXiv**: <https://arxiv.org/abs/2603.22281>
- **Project page**: <https://www.zhanghaichao.xyz/ThinkJEPA/>
- **Code**: <https://github.com/Hai-chao-Zhang/ThinkJEPA>

### 2. Research Problem

V-JEPA2 类 latent world model 擅长从短窗口密集帧预测未来 latent，但时间上下文有限，容易做低层局部外推，缺少"这是谁的手、正在操作什么物体、事件意图是什么"这类语义。VLM 擅长长上下文语义，但受算力限制只能稀疏采样，而且语言输出瓶颈会压缩细粒度动态。ThinkJEPA 想让两者互补：VLM 提供语义思考信号，JEPA 保留密集 latent 预测接口。

### 3. Core Idea

构建双时间通路：

1. **Dense JEPA branch**：输入短窗口密集帧，由 V-JEPA backbone 编码，再用 masked-token transformer predictor 预测未来 latent tokens。
2. **VLM thinker branch**：输入均匀采样的长上下文帧，用 Qwen3-VL(Thinking) 提取语义 / 知识引导。
3. **Hierarchical pyramid representation extraction**：从 ViT tokenizer 和多个 LLM 层聚合特征，而不是只用最后一层。
4. **Layer-wise FiLM guidance**：把 VLM 特征注入 JEPA predictor 的多个 block，条件化未来 latent 预测。

### 4. Input → Intermediate State → Output

```text
输入视频（只允许 observation frames 参与预测）
      ↓
dense clip vd → V-JEPA encoder → past latent tokens Fpast
uniform clip vu → VLM thinker → 多层语义 guidance φ(vu)
      ↓
predictor: Fhat_fut = g(Fpast; φ(vu), prompt)
      ↓
future latent tokens / recursive rollout
      ↓
downstream head 输出轨迹或 contact prediction
```

长视频时，预测出的 future latents 可以作为下一步的 past latents：

```text
Fpast_{k+1} ← Fhat_fut_k
```

### 5. What exactly is reconstructed?

模型预测 **V-JEPA latent space 中的未来 patch tokens**，不重建像素、不生成视频帧。对 BAIR Robot Pushing，模型观察初始 5-frame block，自回归预测接下来三个 future latent blocks；对 Physion，从观察前缀预测未来 latent 状态并用于 object-contact prediction。

### 6. Why reconstruct it?

属于 **World modeling + Representation improvement**。未来 latent prediction 迫使模型学习状态转移，而不是只拟合当前帧外观。VLM guidance 的作用不是替代 latent 世界模型，而是给局部外推补充长时程语义，例如实体身份、事件结构和物理常识。

### 7. Training Objective

论文主文没有给出统一的显式总损失公式（Not verified）。可确认的结构是：

```text
JEPA branch: 预测 future V-JEPA latent tokens
downstream head: supervised trajectory / contact prediction
evaluation targets: ADE/FDE + FD/SL1/CD
```

不同 baseline 使用相同 downstream task supervision，以便隔离"VLM guidance 是否改善 latent forecasting"。论文还评估 feature distance、SmoothL1 distance 和 cosine distance，说明未来 latent 本身是核心预测对象，而不只是 trajectory head 的副产品。

### 8. Inference Process

**Inference-time latent prediction + iterative latent rollout**。VLM branch 只访问观察帧，禁止未来帧泄漏。对超过单个 JEPA 窗口的视频，模型反复用预测 latent 作为后续输入，形成真正意义上的 latent visual state transition。但它的输出不是 VQA answer，而是下游轨迹 / 接触预测。

### 9. Does it actually improve reasoning?

结果支持"VLM-guided future latent prediction 改善物理 / 具身预测"：

- **EgoDex**：ThinkJEPA ADE 0.061 / FDE 0.056 / Acc 0.596；V-JEPA Predictor 为 0.071 / 0.066 / 0.471；Qwen3-VL Thinking 为 0.142 / 0.144 / 0.084。
- **EgoExo4D**：ThinkJEPA ADE 0.622 / FDE 0.597 / Acc 0.171，优于 V-JEPA Predictor 和 Qwen3-VL Thinking。
- **BAIR Robot Pushing**：3-step latent rollout 的 FD 从 V-JEPA Predictor 68.711 降到 67.049，CD 从 0.301 降到 0.285。
- **Physion**：contact prediction Acc 从 0.741 提高到 0.754，AUC 从 0.821 提高到 0.828。

这些任务不是通用 VQA，但都属于视觉因果 / 物理 / 具身推理范畴。

### 10. Ablation Study

消融非常直接：

| Variant | EgoDex ADE | FDE | Acc |
| ------- | ---------: | ---: | ---: |
| Encoder-only / AR-only | 0.142-0.143 | 0.144-0.145 | 0.086 |
| 单一 VLM token source + V-JEPA predictor | 0.128 | 0.129-0.130 | 0.098-0.100 |
| No Thinker（V-JEPA only） | 0.071 | 0.066 | 0.471 |
| Full ThinkJEPA | **0.061** | **0.056** | **0.596** |

Layer ablation 中，last-layer 或 mid-layer 单独引导只有 0.128 ADE，all-layer pyramid 才达到 0.061。这说明完整 VLM 多层表征对预测器有用；单独注入语言端最后一层不足。

### 11. Evidence of Causality

**Strong evidence for embodied latent forecasting**。No-Thinker、single-token-source、layer-selection、conditioning mechanism 和 rollout ablation 共同表明，完整 VLM guidance 确实改变了未来 latent prediction 和下游轨迹质量。但它没有做对 latent state 的 noise / swap / overwrite 因果干预，也没有证明该机制能直接迁移到通用 MLLM VQA reasoning。

### 12. Relationship to Latent Visual Reasoning

**Strongly related, but not general-purpose LVR**。中间状态确实是 latent visual state，而且会递归进入下一步预测，形态上非常接近 Visual Reasoning State Transition。不过 reasoning trajectory 服务于物理预测和具身任务，不是语言问题的显式视觉 chain-of-thought。

### 13. Relationship to V-JEPA

ThinkJEPA 是本报告中最接近 V-JEPA 的系统。

| Dimension | ThinkJEPA | V-JEPA |
| --------- | --------- | ------ |
| Prediction Target | future V-JEPA latent tokens | masked / future video representation |
| Pixel / Feature / Latent | Latent | Feature |
| Masking | Predictor 内使用 masked-token transformer | Yes |
| Temporal | Yes，dense sampling | Yes |
| Future Prediction | Yes | Yes |
| Action | BAIR 设定支持 action conditioning | 基础模型无 |
| Reconstruction | No pixel reconstruction | No |
| Reasoning | VLM semantic guidance + downstream prediction | No language reasoning |
| World Model | Yes | Yes |

差异在于：V-JEPA 是通用自监督 latent predictor；ThinkJEPA 把 VLM 语义引导注入 JEPA predictor，使 latent prediction 更受任务和世界知识调制。

### 14. Relationship to VLM

**Reasoning improvement + Latent world modeling**。这里 VLM 不输出最终答案，而是作为 "thinker" 提供多层语义 conditioning；V-JEPA 保持密集预测接口。这正好与常见"VLM 输出文本答案"方向相反。

### 15. Search Pattern Fit

强覆盖 **Pattern B / E / F**：过去视频状态 → future latent state → 下游物理 / 具身预测；并展示了 latent state recursion。

---

## Paper 12 — DeepSight

### 1. Basic Information

- **Title**: DeepSight: Long-Horizon World Modeling via Latent States Prediction for End-to-End Autonomous Driving
- **Authors**: Lingjun Zhang, Changjie Wu, Linzhe Shi, Jiangyang Li, Jiaxin Liu, Lei Yang, Hang Zhang, Mu Xu, Hong Wang
- **Institution**: Tsinghua University + Amap, Alibaba Group + Nanyang Technological University
- **Date**: 2026-05-12（arXiv v1）
- **arXiv**: <https://arxiv.org/abs/2605.10564>
- **Code**: <https://github.com/hotdogcheesewhite/DeepSight>
- **Dataset / annotation**: 论文说明 Bench2Drive 训练评测，约 1.3M 自适应 CoT 标注计划开源；checkpoint availability Not verified

### 2. Research Problem

端到端自动驾驶中的 VLM 推理常常直接沿用通用域的文本 CoT，缺少对周围智能体、空间结构和未来世界状态的建模。已有驾驶世界模型要么预测短期未来帧，要么关注图像纹理，忽略对决策更关键的语义结构；前视角也难以覆盖周围交通参与者。

### 3. Core Idea

DeepSight 以 Qwen2.5-VL-3B 为基础，引入可学习的 **World Queries**，在单次前向中并行预测未来 0.5s-2.0s 的 **BEV latent semantic features**，再条件化自适应 CoT 和轨迹 token 输出。它不渲染未来帧，而是预测 DINOv3 特征空间中的 BEV 世界状态。

### 4. Input → Intermediate State → Output

```text
当前多视角图像 It + 历史帧 It-τ + ego state + target point
      ↓
Vision Encoder / BEV 对齐
      ↓
learnable World Queries Qworld = [q0, q1, q2, q3, q4]
      ↓
并行预测未来 BEV latent features F=[f0,...,f4]
      ↓
Adaptive CoT：简单场景输出 T∅，复杂场景生成结构化文本
      ↓
trajectory tokens Pt → 控制指令
```

### 5. What exactly is reconstructed?

训练时预测 **未来 BEV 语义特征**。监督目标是用 DINOv3 从未来 BEV 渲染图或语义分割图提取的特征 `fi=φ_dino(I_i^bev)`。因此中间状态是特征级 / 隐式世界状态，不是 RGB 帧，也不是 codebook texture token。

### 6. Why reconstruct it?

属于 **World modeling for decision making**。驾驶决策需要预测周围车辆、行人、交通标志和道路结构在接下来数秒的变化。显式生成像素会浪费容量在纹理上；BEV latent 语义特征更接近空间布局和实体动态，同时便于与轨迹解码并行。

### 7. Training Objective

论文给出明确复合损失：

```text
L = λ_traj · L_traj + λ_cot · L_cot + λ_world · L_world

L_traj  = CE(T_traj, T_traj^gt)      # trajectory token cross-entropy
L_cot   = CE(T_cot,  T_cot^gt)       # adaptive CoT token cross-entropy
L_world = MSE(F, F_gt)               # predicted BEV features vs DINOv3 features
```

训练用 Qwen2.5-VL-3B、64×H20 GPU、batch size 128、learning rate 2e-5、2 epochs。

### 8. Inference Process

**Inference-time latent future-state prediction**。模型先并行预测 `p(F|X)`，再在需要时生成 `p(T_cot|X,F)`，最后输出 `p(P_t|X,F,T_cot)`。三者统一在一次生成式理解框架内，不需要外部图像生成器。Adaptive CoT 通过简单场景输出占位 token 控制开销。

### 9. Does it actually improve reasoning?

Bench2Drive closed-loop 结果显示中间世界状态对最终决策有实质贡献：

- DeepSight：DS 86.23，SR 71.36%，Efficiency 201.71。
- DeepSight w/o adaptive CoT：DS 84.52，SR 65.91%。
- AutoVLA：DS 78.84，SR 57.73%。
- 相对 AutoVLA：**+7.39 DS，+13.63% SR**。

多能力均值 70.20%，比对照最高 54.72% 高 15.48 点。开环 nuScenes 上 L2 error 为 0.58。

### 10. Ablation Study

最关键的是世界建模形式消融：

| World modeling | Frames | DS |
| -------------- | -----: | ---: |
| VAE / codebook | 1 | 27.75 |
| DINOv3 latent semantic feature | 1 | 74.79 |
| VAE / codebook | 5 | 14.66 |
| DINOv3 latent semantic feature | 5 | **86.57** |

这说明语义 latent 预测优于显式 VAE 纹理重建；长时程多帧预测进一步提升性能。视角消融中，BEV 相对 front view 提高 8.8 DS。CoT 消融中，无 WM 无 CoT 为 DS 58.16，仅 WM 为 84.52，WM+Adaptive CoT 为 86.23。

### 11. Evidence of Causality

**Strong evidence in driving domain**。消融同时控制世界状态表征、预测长度、视角和 CoT，结果显示 DINOv3 latent future-state prediction 是主要性能来源，adaptive CoT 是次要但一致的增益。虽然仍不是通用 VQA 的因果实验，但对"预测未来世界状态改善决策"给出了较强闭环证据。

### 12. Relationship to Latent Visual Reasoning

**Strongly related, domain-specific**。中间状态是隐式视觉 / 世界状态，且在推理时条件化后续决策；但轨迹和 CoT 是显式输出，视觉状态本身没有作为可解释 latent CoT 暴露。可以视为"面向控制的 latent visual reasoning"。

### 13. Relationship to V-JEPA

| Dimension | DeepSight | V-JEPA |
| --------- | --------- | ------ |
| Prediction Target | future BEV DINOv3 semantic features | future / masked video representation |
| Pixel / Feature / Latent | Feature / implicit latent | Feature |
| Masking | No | Yes |
| Temporal | Yes，0.5-2.0s future states | Yes |
| Future Prediction | Yes | Yes |
| Action | Ego trajectory / control context | No |
| Reconstruction | No pixels | No |
| Reasoning | Driving decision + adaptive CoT | No |
| World Model | Driving BEV world model | General video world model |

与 V-JEPA 一样避免像素重建；差异是 DeepSight 用语义特征监督驾驶世界状态，并把预测结果直接接入决策。

### 14. Relationship to VLM

**Reasoning improvement + World modeling**。VLM 不只做图像理解，而是承担统一生成器：并行产生 future world state、必要的文本解释和 action tokens。世界模型分支让 VLM 的决策有前向物理 / 空间依据。

### 15. Search Pattern Fit

强覆盖 **Pattern B / E / F**：多帧观察 → future BEV latent state → driving reasoning / action。它也说明 action-conditioned visual state prediction 对具身决策很有价值。

---

# Part V — Comparison Matrix

## Table 1 — Core Comparison

| # | Paper | Year | Institution | Image/Video | Intermediate State | Pixel/Feature/Latent | Reconstruction/Prediction | Used at Inference? | Improves Reasoning? | Evidence | LVR Relevance |
| - | ----- | ---: | ----------- | ----------- | ------------------ | -------------------- | ------------------------- | ------------------ | ------------------- | -------- | ------------- |
| 1 | Mirage | 2025-06 | UMass Amherst / MIT / MIT-IBM | Image | latent visual tokens | Latent | Prediction / generation of task-state tokens | Yes | Yes on visual spatial planning | Medium-to-strong ablation | Direct |
| 2 | Latent Sketchpad | 2025-10 | Microsoft Research / Cambridge | Image | latent sketch tokens | Latent / feature | Prediction of visual thoughts and re-injection | Yes, iterative | Yes on maze planning | Medium ablation | Direct |
| 3 | Imagination Helps | 2026-02 | BJTU / Tsinghua | Image | latent visual tokens | Latent | Studied latent imagination | Yes in studied methods | No / limited causal effect | Strong negative causal analysis | Direct negative |
| 4 | Holding Back LVR | 2026-05 | CMU / Lisboa IST | Image | LVR latent tokens | Latent | Prediction of latent reasoning states | Yes in studied methods | Mixed / often limited | Medium-to-strong analysis | Direct critical |
| 5 | Electric Sheep | 2026-05 | Apple | Image / synthetic task states | internal activations and visual CoT tokens | Latent | Emergent prediction of action-conditioned states | Yes, optional | Yes, average solve rate 83%→89% | Strong intervention | Strongly related |
| 6 | Astra | 2026-06 | HKU / Shanghai AI Lab 等 | Image / multi-view | imagined RGB views | Pixel | Generation / prediction of new-view observations | Yes, iterative | Yes: Qwen3-VL MMSI 29.8→38.8 | Strong controlled comparison | Strongly related |
| 7 | Future-L1 | 2026-06 | USTC / Shanghai AI Lab 等 | Video | latent visual spans for future states | Latent | Future-state latent prediction | Yes | Yes: FutureBench 61.0→85.4 | Medium-to-strong ablation | Direct |
| 8 | DeltaV | 2026-07 | HUST / Xiaomi | Image | compact visual state deltas | Pixel | Reconstruction / prediction of state updates | Yes, iterative | Yes: +3.3 over full-image paradigm | Strong controlled ablation | Strongly related |
| 9 | See2Think | 2026-07 | HKUST / CSU / Shanghai AI Lab 等 | Image | externally rendered visual edits | Pixel | External rendering of planned visual actions | Yes | Conditional; no universal gain | Strong diagnostic intervention | Indirect benchmark |
| 10 | WorldLM / DyVA | 2025-10 | PKU / HKUST / CUHK / UCSB | Image / multi-image | SVD dynamics latents | Latent | One-step latent dynamics prediction as encoder | Yes, input encoding | Yes on spatial / multi-view; weaker semantic VQA | Medium-to-strong controlled comparison | Indirect to strongly related |
| 11 | ThinkJEPA | 2026-03 / v2 2026-06 | Northeastern / UT Austin / UCSD / UMD / UW | Video | future V-JEPA latent tokens | Latent | Future latent prediction with VLM guidance | Yes, recursive | Yes on embodied trajectory / physical forecasting | Strong ablation for embodied prediction | Strongly related |
| 12 | DeepSight | 2026-05 | Alibaba Amap / Tsinghua / NTU | Video / driving | future BEV semantic features | Feature / implicit latent | Parallel latent future-state prediction | Yes, single forward | Yes: Bench2Drive +7.39 DS, +13.63% SR | Strong domain ablation | Strongly related, embodied |

## Table 2 — Research Capability Matrix

| Paper | Reconstruct | Predict | Imagine | Latent State | Future State | World Model | VLM | Reasoning | Inference-time |
| ----- | ----------- | ------- | ------- | ------------ | ------------ | ----------- | --- | --------- | -------------- |
| Mirage | — | ✓ | ✓ | ✓ | — | — | ✓ | ✓ | ✓ |
| Latent Sketchpad | — | ✓ | ✓ | ✓ | — | — | ✓ | ✓ | ✓ |
| Imagination Helps | — | ✓ | ✓ | ✓ | — | — | ✓ | ✓ | ✓ |
| Holding Back LVR | — | Partial | Partial | ✓ | — | — | ✓ | ✓ | ✓ |
| Electric Sheep | — | ✓ | ✓ | ✓ | ✓ | Partial | ✓ | ✓ | ✓ |
| Astra | ✓ | ✓ | ✓ | — | — | ✓ | ✓ | ✓ | ✓ |
| Future-L1 | — | ✓ | ✓ | ✓ | ✓ | Partial | ✓ | ✓ | ✓ |
| DeltaV | ✓ | ✓ | ✓ | — | Partial | Partial | ✓ | ✓ | ✓ |
| See2Think | ✓ / external | — | Partial | — | — | — | ✓ | ✓ | ✓ |
| WorldLM / DyVA | — | ✓ | Partial | ✓ | ✓ | ✓ | ✓ | ✓ | Input encoding |
| ThinkJEPA | — | ✓ | — | ✓ | ✓ | ✓ | ✓ / thinker | ✓ / embodied | ✓ / recursive |
| DeepSight | — | ✓ | — | Partial | ✓ | ✓ | ✓ | ✓ / driving | ✓ |

标记说明：`✓` 表示明确具备；`—` 表示不明确具备或不是论文重点；`Partial` 表示只具备一部分、隐式具备或依赖外部组件。这里的 Reasoning 指论文自己的下游任务证据，不自动等同于通用 VQA 能力。

---

# Part VI — Evidence For Intermediate Visual State Reasoning

## 1. 最直接的正面证据

### Astra：像素级想象可以成为推理证据

Astra 不是"先生成一张漂亮图"，而是让 VLM 决定何时调用 world simulator，请求一个空间一致的新视角观察，再用该观察继续推理。Qwen3-VL 在 MMSI-Bench 上从 29.8 提升到 38.8，MindCube 从 36.8 提升到 42.7。更关键的是 off-the-shelf 生成器收益有限，而 view-consistency tuned simulator 明显有效，说明**空间一致、任务相关的中间视觉状态**才是关键。

### DeltaV：中间状态不必是全图，局部 delta 更有效

DeltaV 把视觉推理改写成 `Z_t -> Δ_t -> Z_{t+1}`。相同条件下，visual-update 范式比 full-image 生成少用 55.6% tokens 且提升 3.3%。这支持一个重要观察：像素级 visual CoT 的瓶颈不是"要不要图像"，而是**视觉状态转移应聚焦任务相关的变化**。

### Electric Sheep：mental imagery 可以涌现，也可被因果利用

Apple 的实验显示，即使只监督动作序列，模型内部激活也会编码动作后的中间视觉状态。进一步把这些内部状态 sharpen 后作为 CoT，平均 solve rate 从 83% 提升到 89%。这是少数从"涌现 → 外部化 → 因果利用"完整走通的正面证据。

### Future-L1：未来 latent state 可以直接进入视频事件推理

Future-L1 在语言 token 之间插入连续 latent visual span，并用未来帧 embedding 对齐。FutureBench 上 Qwen3-VL-8B 从 61.0 提升到 85.4。虽然 causal intervention 还不如 Paper 3 严格，但它说明**未来状态不一定必须渲染成像素**，latent span 可以承担视觉子目标。

### ThinkJEPA：latent state recursion 是可用的预测轨迹

ThinkJEPA 在 V-JEPA latent space 中递归预测未来状态，并用 VLM 多层语义 guidance 提高预测质量。EgoDex ADE/FDE 从 V-JEPA-only 的 0.071/0.066 改善到 0.061/0.056。它不是通用 LVR，但最接近 `State_t -> State_t+1 -> ... -> Answer/Action` 的结构。

### DeepSight：未来世界状态能改善具身决策

DeepSight 用未来 BEV semantic features 作为世界状态监督。在 Bench2Drive 上，从无 WM 无 CoT 的 DS 58.16 提高到仅 WM 的 84.52，再到 WM+Adaptive CoT 的 86.23。这个消融说明未来状态预测是主要增益来源。

## 2. 世界模型表征路线的间接证据

WorldLM / DyVA 不构造显式 visual CoT，但把 SVD latent dynamics 作为 VLM 输入表征，在 MindCube、VSR、TallyQA 等空间任务上带来收益。这说明世界模型 latent 本身包含对推理有用的空间 / 动态信息，但如果不继续语言条件化和迭代使用，就只能改进表征，不能称为完整的 intermediate visual reasoning。

## 3. 支持强度分层

| 强度 | 论文 | 支持内容 |
| ---- | ---- | -------- |
| Strong | Astra, DeltaV, Electric Sheep, ThinkJEPA, DeepSight | 中间视觉 / 世界状态在受控比较中带来下游任务收益 |
| Medium-to-strong | Mirage, Future-L1, WorldLM/DyVA | 有 ablation 或 controlled encoder comparison，但缺少更强因果干预 |
| Diagnostic / conditional | See2Think | 证明模型可能依赖中间视觉反馈，但正确反馈并不必然提升准确率 |

---

# Part VII — Evidence Against / Limitations

## 1. Latent tokens 的因果效应被质疑

**Imagination Helps Visual Reasoning, But Not Yet in Latent Space** 提供最重要的负面证据。作者对 latent tokens 做因果中介分析，发现输入扰动几乎不影响 latent tokens，latent token 扰动也几乎不影响答案；探测显示其视觉语义有限。文本空间显式想象反而超过 latent-space baseline。

这不能否定所有 LVR，但直接警示：**token 名字里有 visual，不等于它真的承载中间视觉状态**。

## 2. Latent token collapse 是结构性风险

**What's Holding Back Latent Visual Reasoning?** 发现多种 LVR 方法的 latent tokens 塌缩到嵌入空间窄小区域。塌缩会让不同中间步骤彼此相似，无法表示"旋转后""移动后""遮挡恢复后"等不同状态。V-JEPA 类方法通过大规模视频预测目标缓解表征塌缩，但把 JEPA 表征接入任务驱动 LVR 仍没有现成答案。

## 3. "行为依赖"不等于"效用"

See2Think 的 wrong-render intervention 显示，模型可能在行为上依赖返回的视觉反馈，但正确渲染未必带来净准确率提升。相反，任务相关的错误反馈会导致明显掉点。这个区分对 LVR 尤其重要：如果一个 latent state 被后续层读取，只能说明模型没有忽略它，不能证明它提供了正确视觉证据。

## 4. 中间视觉状态有任务选择性

See2Think 显示没有单一推理设置在所有任务上占优；WorldLM/DyVA 显示 SVD latent 增强空间 / 多视角任务，但可能削弱 VQAv2、TextVQA 等语义 / OCR 任务。中间视觉状态不是免费增益，错误或冗余的视觉 token 会稀释语义精度。

## 5. 表征改善不自动等于推理改善

DyVA 的证据主要落在 encoder improvement；See2Think 明确区分 visual-state utility 和 behavioral dependence；Imagination Helps 则显示 latent trajectory 可能只是额外计算。因此必须区分三条命题：

1. Reconstruction improves representation：较有支持。
2. Reconstruction improves reasoning：有条件支持。
3. Explicit intermediate visual states are useful reasoning trajectories：只在部分像素 / latent / 具身设定中成立。

## 6. 通用性与成本问题

Astra 依赖 world simulator，DeltaV 需要统一语言-视觉生成模型，See2Think 依赖外部 renderer，DeepSight 需要 BEV 标注 / 特征监督，ThinkJEPA 需要 VLM feature caching 和具身数据。当前没有一篇给出轻量、通用、可解释、可直接用于 VQA 的完整 Visual Reasoning State Transition 方案。

## 7. 评测与因果方法仍不足

多数正面论文只做最终 benchmark + ablation，很少做噪声替换、latent swap、corrupted visual feedback、mediation analysis 或 task-relevant counterfactual states。See2Think 和 Imagination Helps 的方法应当成为后续 LVR 的标准检验工具。

---

# Part VIII — Relationship to V-JEPA

## 1. V-JEPA 路线的核心思想

V-JEPA / V-JEPA 2 的关键不是"生成一段逼真视频"，而是：把视频编码到特征空间后，遮住部分时空区域或预测未来片段，再用 predictor 在表征空间中预测缺失/未来的 representation。它刻意避免像素级 decoder，因为重建 RGB 会把容量用于纹理、光照和外观细节；而 latent prediction 更容易保留运动、交互和状态转移结构。V-JEPA 本身主要是自监督视频表征 / world-model learning，不含语言问答接口，也不把 latent state 外化为 answer。

把它和本报告的"Intermediate Visual State Reasoning"分开看：

| 维度 | V-JEPA / V-JEPA 2 | VLM Intermediate Visual State Reasoning |
| ---- | ----------------- | --------------------------------------- |
| 训练目标 | masked / future representation prediction | language supervision + visual-state prediction / reconstruction / verification |
| 输出 | video representation，必要时接任务头 | 答案、动作、文本 CoT，或 latent visual trajectory |
| 中间状态作用 | 学习通用时空表征 | 希望直接成为推理轨迹中的证据或子目标 |
| 语言条件 | 基础模型通常没有 | 问题、计划、action 或 instruction 通常驱动状态更新 |
| 是否生成像素 | 通常不生成 | 可生成像素，也可只更新 latent |
| 是否证明 reasoning | 不直接 | 需要用 VQA / spatial / temporal / embodied benchmark 与消融证明 |

因此，不能简单说"用了 V-JEPA 就等于做了 latent visual reasoning"。更准确的判断是：**V-JEPA 提供了一种避免像素重建的 latent state transition 学习机制；VLM 场景需要额外回答语言如何条件化状态、状态如何参与答案生成、以及状态是否因果有效。**

## 2. 12 篇论文与 V-JEPA 的亲疏关系

| Paper | 与 V-JEPA 的关系 | 共同点 | 关键差异 |
| ----- | ---------------- | ------ | -------- |
| Mirage | Indirect | 用非像素 latent visual token 做心理想象 | 不是视频时空自监督预测，而是任务驱动的 LLM 解码扩展 |
| Latent Sketchpad | Indirect | 在 latent/feature space 生成中间视觉想法 | 面向 image planning，强调 sketch token 回注 MLLM |
| Imagination Helps | Critical contrast | 同样检验 latent state 是否有效 | 用因果中介分析质疑 latent token 的视觉语义和答案影响 |
| Holding Back LVR | Critical contrast | 关注 latent state 表征 | 发现 token collapse，并指出视觉 latent 的因果效应经常不足 |
| Electric Sheep | Related by mental imagery | 内部激活可编码动作后的中间视觉状态 | 研究对象是 VLM 内部涌现表征，不是 JEPA predictor |
| Astra | Distant | 想象中间观察帮助推理 | 使用显式 world simulator 与像素级新视角，而非 V-JEPA latent prediction |
| Future-L1 | Conceptually close | 预测未来 latent visual span | 目标是视频事件推理，且 latent span 与语言 token 交错 |
| DeltaV | Distant | 用 compact state 表示减少冗余 | 像素级 visual state delta，而不是 JEPA feature prediction |
| See2Think | Distant | 评测"模型是否使用中间视觉状态" | 是诊断框架，不提出 JEPA-style 表征预测 |
| WorldLM / DyVA | Related encoder route | 借用视频生成 latent dynamics 建模世界状态 | SVD latent 作为 VLM 输入表征，不构造显式推理链 |
| ThinkJEPA | Most direct descendant | 在 V-JEPA latent space 中做 future latent prediction | 把 VLM 多层语义 guidance 注入 JEPA predictor，并递归 rollout |
| DeepSight | Domain-specific descendant | 避免像素重建，预测未来世界状态 | 用 DINOv3 监督未来 BEV semantic feature，直接服务驾驶决策 |

## 3. 可以从 V-JEPA 借给 VLM LVR 的四个原则

1. **不要先默认像素生成最有效。** DeepSight 和 ThinkJEPA 都支持：若目标是状态/运动/布局，feature-space 或 latent-space prediction 可能更高效。
2. **状态必须随时间和条件变化。** Holding Back 指出的 token collapse 正好与 V-JEPA 预测式目标形成对照；LVR 的中间 state 若彼此几乎相同，就不是 chain-of-thought。
3. **语言不应只是事后解释。** V-JEPA 没有语言条件；VLM LVR 必须让问题、计划或 action 显式决定要预测什么状态，否则 representation learning 和 reasoning 仍会混在一起。
4. **预测与验证要分开。** JEPA 只保证预测目标匹配，不保证语义正确。面向 VQA / embodied reasoning，还需要 evidence verifier 或 counterfactual intervention 检查 state 是否承载了任务相关证据。

---

# Part IX — Research Gap

## Gap 1：representation reasoning 混用

WorldLM/DyVA、V-JEPA 类方法可以改善 encoder 或时空表征，但这不自动说明模型在推理时使用了一条 visual reasoning trajectory。当前很多论文把"预训练目标包含视觉预测"与"推理能力变强"写成同一件事。缺少的实验是：固定语言模块和输入信息，仅改变中间状态是否可见、可替换、可扰动，再比较答案变化。

## Gap 2：future state 缺少语言条件化

ThinkJEPA 和 DeepSight 都预测未来 latent/feature state，但前者主要输出轨迹与物理事件，后者面向驾驶决策。它们尚未形成通用的 `question → what-to-visualize → future latent state → answer` 机制。Future-L1 更接近这一形式，但评测集中在视频事件预测，还不等于通用 VQA。

## Gap 3：textual CoT 与 visual intermediate state 没有真正耦合

大量 MLLM CoT 仍把图像压缩后交给文本推理。Astra、DeltaV、See2Think 已经显示视觉反馈可能有用，但 See2Think 也提醒：行为依赖不等于视觉效用。现在缺少把文本推理步骤、latent visual state 和可验证视觉证据绑定在同一个训练目标下的方法。

## Gap 4：generation 不等于 reasoning trajectory

Astra 和 DeltaV 是较强的正面例子，因为生成结果进入了后续推理。但很多 generate-then-answer 系统仍只是把图像生成当作额外模态输出，生成图可能不被答案路径读取。中间视觉生成需要满足三个条件：任务条件触发、结果进入后续状态、移除/污染它会导致性能变化。

## Gap 5：因果证据仍不足

当前最强证据多来自 ablation，例如 DeltaV 的 visual-update vs full-image、DeepSight 的 WM vs no-WM、Astra 的 simulator-quality 消融。但更强的 causal intervention 仍少：latent swap、噪声替换、task-relevant counterfactual state、corrupted visual feedback、mediation analysis。Imagination Helps 和 See2Think 提供了正确方向，却没有成为所有 LVR 论文的标准评测。

## Gap 6：缺少统一的 state-transition 接口

Mirage、Latent Sketchpad、Future-L1、DeltaV、ThinkJEPA 都各自定义了不同 state：latent visual token、sketch token、latent span、pixel delta、V-JEPA token。它们没有被统一为可比较的 `State_t -> State_{t+1}` 接口，导致很难回答"哪类状态最能保留几何 / 物理 / 语义信息"。

---

# Part X — Proposed Research Direction

## 1. 文献已支持的观察 vs 提出的研究假设

### Literature-supported observation

1. 中间视觉状态可以改善某些空间、多视角、物理和具身任务，代表性证据来自 Astra、DeltaV、Electric Sheep、ThinkJEPA、DeepSight。
2. 非像素 latent prediction 是可行路线，ThinkJEPA 和 DeepSight 直接表明 feature/latent world state 比只追求纹理重建更接近决策需求。
3. Latent visual token 并非天然有效。Imagination Helps 与 Holding Back 显示 token collapse、弱视觉语义和弱因果效应是真实风险。
4. 任务相关性和状态质量比"是否有生成器"更重要。Astra 的 off-the-shelf generator 收益有限，See2Think 的 wrong render 会造成依赖与误导。

### Proposed hypothesis

下面提出的 **Intermediate Visual State Reasoning for VLM** 是研究假设，不应视为已被上述文献证明。

## 2. 统一框架

```text
Visual Input / Past Visual States
      ↓
Visual Encoder
      ↓
Initial Visual State S0
      ↓
Question-aware Controller C(q, S0)
      ↓
决定是否需要视觉推理、预测什么区域/对象/未来、使用哪个表征层级
      ↓
Intermediate State Predictor P(S_t, q, a_t)
      ↓
Predicted State \hat{S}_{t+1}
      ↓
Evidence Verifier V(\hat{S}_{t+1}, S_t, q)
      ↓
验证后的 State S_{t+1}
      ↓
Reasoning Module R(S_{t+1}, q, history)
      ↓
继续预测 / 生成答案 / action
```

更抽象地，研究目标是学习：

```text
S_{t+1} = P(S_t, q, a_t)
e_t      = V(S_{t+1}, q)
answer   = R(q, {S_t, S_{t+1}, ..., S_T}, {a_t, e_t})
```

其中 `a_t` 可以是 action、文本计划、camera transform、object edit 或"继续预测"控制信号；`S_t` 可以是 pixel patch、BEV feature、latent visual span 或 V-JEPA token。关键是同一接口下能比较不同状态表征，而不是固定某一种表示。

## 3. 五个研究假设

### Hypothesis 1：任务相关 visual state reconstruction 可作为 visual chain-of-thought

支持证据：Astra、DeltaV、Latent Sketchpad。反例与限制：Imagination Helps 显示 latent token 的因果效应不一定存在；See2Think 显示行为依赖不等于效用。当前证据强度：conditional medium-to-strong。

可检验实验：同一 MLLM 下比较 direct answer、text CoT、random visual state、question-conditioned visual state；对 visual state 做 wrong-state intervention，并测试答案是否随状态错误而变化。

### Hypothesis 2：future latent visual prediction 可作为 temporal / physical reasoning supervision

支持证据：Future-L1、ThinkJEPA、DeepSight。限制：主要面向视频事件、具身轨迹和驾驶，尚未证明通用 VQA。当前证据强度：medium-to-strong in embodied / temporal domains。

可检验实验：固定 VLM 与数据，仅在中间插入 future latent prediction 与不插入进行对比；再检查预测 latent 的 quality gap 是否与答案 gap 相关。

### Hypothesis 3：reconstructing task-relevant state 比 reconstructing full appearance 更能保留推理信息

支持证据：DeltaV 的 compact visual state delta 优于 full-image paradigm；DeepSight 的 BEV semantic feature 显著优于 VAE/codebook 重建；Astra 要求空间一致的新视角。当前证据强度：medium-to-strong。

可检验实验：控制 token/计算预算，比较 full-image、object-centric edit、motion delta、BEV feature 和 latent state patch。

### Hypothesis 4：latent visual state prediction 可能比像素生成更高效，但需要防塌缩

支持证据：ThinkJEPA、DeepSight、Future-L1。反例与限制：Holding Back 的 token collapse 和 Imagination Helps 的弱因果效应说明 latent token 可能退化为额外计算。当前证据强度：efficiency 有支持，causal utility 仍有条件。

可检验实验：记录 token trajectory diversity、mutual information / probing accuracy、latent swap 后答案变化；比较 latent 与 pixel state 在相同准确率下的延迟、内存和 token 数。

### Hypothesis 5：action-conditioned visual state prediction 对 embodied reasoning 很有价值

支持证据：Electric Sheep、DeepSight、ThinkJEPA。限制：具身数据与动作空间差异大，通用化困难。当前证据强度：strong in specific embodied domains, weaker for general VLM。

可检验实验：在统一 embodied benchmark 上比较 action-conditioned prediction、unconditioned future prediction、text-only action description；测试未见动作组合的 state prediction 与成功率。

## 4. 关键设计问题

1. **Who triggers visualization?** 并非每题都需要 visual state。应训练 controller 学习 `visualize / retrieve / answer directly` 的决策。
2. **What is the state?** 不要提前锁死像素图或 latent token。应把 pixel edit、object state、BEV feature、JEPA latent、latent span 放入同一接口比较。
3. **How to prevent hallucinated states?** 需要 reconstruction consistency、cycle consistency、grounding score 或 verifier 对 state 做任务相关校验。
4. **How to prove utility?** 除最终 benchmark 外，应有 wrong-state、latent-swap、state-removal 和 mediation analysis。
5. **Where does language enter?** 问题应决定要模拟什么，而不是让 latent predictor 盲目外推未来。

## 5. 最可行的短期研究路线

若以 VLM 视觉推理为入口，建议先做窄域受控实验：

```text
任务：spatial transformation / multi-view spatial reasoning / short-horizon physical prediction
Base：一个开源 Qwen2.5-VL 或 Qwen3-VL 尺寸模型
State：latent visual span + optional lightweight pixel decoder for diagnosis
Training：
  L = L_answer
    + λ1 L_future_state
    + λ2 L_state_consistency
    + λ3 L_controller
Evaluation：
  direct answer vs text CoT vs visual state transition
  correct state vs corrupted state vs swapped state
  token efficiency / latency / state diversity / probing accuracy
```

这条路线把已有文献中最强的两类证据组合起来：语言条件化 + 可消融的 state transition。它不会自动成功，但能把"中间视觉状态是否真的是 visual chain-of-thought"从直觉变成可检验命题。

---

# Appendix — Quality Control

- [x] 已建立 36 篇代表性候选论文池，检索过程覆盖超过 50 篇。
- [x] 最终筛选 12 篇高相关论文，超过"约 10 篇"要求。
- [x] 优先覆盖 2026-01-01 之后论文；2025 工作仅用于补齐 LVR 起点、世界模型路线和负面证据。
- [x] 优先纳入大公司或顶尖院校：Apple、Microsoft Research、MIT、MIT-IBM、CMU、HKUST、HKU、PKU、CUHK、UCSB、Northeastern、UT Austin、UCSD、UMD、UW、Shanghai AI Lab、Tsinghua、Alibaba Amap、HUST、Xiaomi、USTC、NTU 等。
- [x] 已逐篇记录 arXiv ID 与日期；无法确认处标为 `Not verified`。
- [x] 已逐篇整理作者与机构；多机构列出主要机构组合。
- [x] 已使用 arXiv 全文提取文本作为 primary-source 依据。
- [x] 已记录可获得的 official code / dataset；checkpoint 未确认处标为 `Not verified`。
- [x] 每篇均确认与 visual / temporal / embodied reasoning 的关系。
- [x] 已区分 reconstruction、prediction、generation 与 imagination。
- [x] 已区分 representation improvement 与 reasoning improvement。
- [x] 已区分 pixel state、feature state、latent state 和 world state。
- [x] 每篇均分析具体 intermediate visual state。
- [x] 每篇均说明 inference-time 是否使用中间状态。
- [x] 每篇均整理关键 ablation。
- [x] 已专门纳入 Imagination Helps 与 Holding Back 的负面证据。
- [x] 已为每篇分析与 V-JEPA 的关系，并在 Part VIII 汇总。
- [x] 已纳入视频 / 未来状态方法：Future-L1、ThinkJEPA、DeepSight、WorldLM/DyVA。
- [x] 已明确哪些论文真正支持研究假设，以及证据强度。
- [x] 已避免把视觉生成能力自动等同于视觉推理能力。

---
