# 面向 Latent Visual Reasoning 的数据集调研报告

核查时间：2026-09-26，Asia/Shanghai。  
核查范围：MONET 原文与官方数据页、最终入选数据集的 arXiv / GitHub / Hugging Face 页面、Hugging Face datasets-server 与可下载文件、以及本地 22 篇 LVR 相关论文文本中的使用频次。  
报告原则：原始论文与官方仓库优先；规模尽量用当前公开 release 实测或官方 metadata；无法确认处写 `Not verified`；不同来源冲突时同时列出。

## A. Executive Summary

本报告最终选择 **10 个**与 Latent Visual Reasoning（LVR）最相关的数据集：**Visual-CoT, Zebra-CoT, ReFocus, CogCoM, V* Bench, HR-Bench 4K/8K, MME-RealWorld-Lite, VisualPuzzles, MathVista, BLINK**。其中前八个都是 MONET 的 SFT 训练源或评测集；MathVista 与 BLINK 虽然不是 MONET 的核心评测，但在本地 LVR 相关语料中分别作为数学视觉推理和 perception-heavy 推理基准反复出现，能补足 MONET 列表的推理类型。

这 10 个数据集不是单纯按规模选择，而是按三条线索筛选：  
1. **MONET 强制关联**：Visual-CoT、Zebra-CoT、ReFocus、CogCoM 直接进入 MONET-SFT；V*、HR-Bench、MME-RealWorld-Lite、VisualPuzzles 是 MONET 评测集。  
2. **LVR 相关性**：数据要么提供裁剪、画框、辅助线、改图等显式视觉中间状态，正好可作为 latent reasoning 的监督信号；要么要求模型在高分辨率、空间、图表、数学或抽象推理中真正利用视觉证据。  
3. **公开可用与社区使用证据**：所有最终数据集都有公开页面；多数在本地 22 篇 LVR 相关论文文本中被多篇论文使用。

特别强调：**MONET-SFT-125K 不是某个原始数据集，而是 MONET 对 ReFocus / CogCoM / Visual-CoT / Zebra-CoT 做三阶段过滤和观察 token 标注后的处理版训练集**。它当前 Hugging Face datasets-server 实测为 **125,072** 条 train 样本，是本报告 MONET 分析的核心。

## 0. 范围界定

这里的 LVR 不只是“输入里有图像的推理”。本报告把 LVR 相关数据集分为两类：

- **直接 LVR 训练型**：含有显式视觉中间状态或可转化为视觉中间状态的轨迹，例如裁剪图、框选区域、辅助线、highlight、3D 物体增删。MONET 把这类信号压缩/对齐到 latent visual tokens。
- **LVR 评测型**：不一定提供视觉操作轨迹，但任务要求模型先定位、观察、比较或构造中间视觉证据，才能完成高分辨率感知、空间推理、图表推理、数学推理或抽象推理。

普通 classification、captioning、无推理 OCR 不作为入选理由。

## B. Final Dataset Table

| # | Dataset | Year | Task / Reasoning Type | Size | Train / Val / Test | Format | LVR Relevance | Access |
| - | ------- | ---: | -------------------- | ---: | ------------------ | ------ | ------------- | ------ |
| 1 | Visual-CoT | 2024 | Visual CoT, grounding, bbox/crop, VQA | 438K QA pairs; 363K VisCoT; 98K detailed reasoning; benchmark 9,937 | benchmark 9,937; SFT split follows source datasets, exact split Not verified | JSON / JSONL / images | 提供关键区域与中间视觉操作，是 MONET 最大 SFT 来源 | Public annotations; source images may require registration |
| 2 | Zebra-CoT | 2026 | Interleaved text-image reasoning; 2D/3D, scientific, logic | 182,384 | 182,384 train | Parquet + images | 提供完整图像-文本交替推理链和中间图像 | Public; CC BY-NC 4.0 |
| 3 | ReFocus | 2025 | Chart/structured image reasoning via visual editing | 17,233 | 14,344 / 813 / 2,076 | Parquet + images | 用画框、highlight 等编辑操作作为显式 CoT | Public; Apache-2.0 |
| 4 | CogCoM | 2024 | Chain-of-Manipulations, grounding, OCR, crop, geometry | 92,343 examples | 80,827 / 4,518 / 6,998 by CoM / CoM-test / CoM-Math | Parquet, JSONL + images | 显式视觉操作链可直接监督 latent reasoning | Public; CC BY-SA 4.0 for new contributions |
| 5 | V* Bench | 2023 | High-resolution visual search, attributes, relative position | 191 questions | 0 / 0 / 191 | Images + JSONL | 小而难，强制 localized evidence，是 MONET 评测核心 | Public; no explicit license metadata |
| 6 | HR-Bench 4K/8K | 2024 | High-resolution single/cross-instance perception | 1,600 | 0 / 0 / 800 + 800 | Parquet + images | 高分辨率细节必须靠局部视觉证据，MONET 评测集 | Public; license metadata says other |
| 7 | MME-RealWorld-Lite | 2024 | Real-world high-resolution recognition/reasoning | 1,919 data rows in Lite TSV | 0 / 0 / 1,919 | TSV, base64 images | 覆盖真实场景细粒度推理，MONET 评测集 | Public; academic/non-redistribution restrictions |
| 8 | VisualPuzzles | 2025 | Abstract visual logic, algorithmic, spatial | 1,168 | Practical evaluation set; HF split label is train | Parquet + images | MONET 的 OOD 评测，考验非知识型视觉推理 | Public; MIT |
| 9 | MathVista | 2023 | Mathematical visual reasoning | 6,141 | 0 / 1,000 testmini / 5,141 test | Parquet + images | 图表、几何、函数与科学图数学推理 | Public; CC BY-SA 4.0 for new contributions; test intended for evaluation |
| 10 | BLINK | 2024 | Perception-heavy multi-choice visual reasoning | 3,807 current release | 1,901 val / 1,906 current test | Parquet + images | 要求 depth, correspondence, localization 等不可语言化的视觉推理 | Public; Apache-2.0 on HF |

## C. Dataset Details

### 1. Visual-CoT

**Purpose**  

Visual-CoT 收集带中间 bounding box 的多模态 QA 数据，并发布用于测试“先定位关键区域、再回答问题”的 Visual CoT Benchmark。它适合研究模型是否能把语言推理与关键视觉区域选择联系起来。

**Scale**  

- Total, official dataset description: **438K QA pairs** annotated with intermediate bounding boxes.  
- Released focused training list: **363K** visual CoT samples.  
- Detailed reasoning subset: **98K** data pairs.  
- Current benchmark files measured by this report: **9,937** entries.  
- Train/Validation: GitHub says the detailed reasoning subset keeps the original source datasets' train/validation split; exact counts `Not verified`.  
- Benchmark: measured 13 `benchmark/*.json` files and matching 13 `benchmark_det/*.jsonl` files; both totals are **9,937**.

**Data Format**  

- Annotation: JSON / JSONL + image references.  
- Benchmark top-level fields verified from files: `dataset`, `split`, `question_id`, `image`, `conversations`.  
- HF card also describes `viscot_363k.json`, `viscot_mixed_2m.json`, and `metadata/`.  

Minimal top-level benchmark shape:

```json
{
  "dataset": "<source dataset>",
  "split": "<source split>",
  "question_id": "<id>",
  "image": "<image path>",
  "conversations": "<multi-turn image/text content>"
}
```

**Reasoning Type**  

Visual Question Answering, grounding, bbox localization, cropping-based multi-step reasoning, OCR/document/chart reasoning depending on source subset.

**Why relevant to LVR**  

它把“文本 CoT”落到“视觉证据选择”上：bbox 和 crop 明确告诉模型应该看哪里。对 LVR 而言，这类轨迹可以转化为 latent visual token 的中间状态，也能评测 latent reasoning 是否真的找到了关键区域。Visual-CoT 在 MONET-SFT-125K 中占 **118.6K** 条，是 MONET 最大的监督来源。

**Official Paper**  

- Title: *Visual CoT: Advancing Multi-Modal Language Models with a Comprehensive Dataset and Benchmark for Chain-of-Thought Reasoning*  
- Authors include Hao Shao, Shengju Qian, Han Xiao, Guanglu Song, Zhuofan Zong, Letian Wang, Yu Liu, Hongsheng Li.  
- arXiv 2024; GitHub notes NeurIPS 2024 Spotlight.  
- <https://arxiv.org/abs/2403.16999>

**Official Dataset / Download**  

- GitHub: <https://github.com/deepcs233/Visual-CoT>  
- Hugging Face: <https://huggingface.co/datasets/deepcs233/Visual-CoT>  
- Benchmark files:  
  - <https://github.com/deepcs233/Visual-CoT/tree/main/viscot_benchmark/benchmark>  
  - <https://github.com/deepcs233/Visual-CoT/tree/main/viscot_benchmark/benchmark_det>  
- Project page: <https://hao-shao.com/projects/viscot.html>

**Access**  

Public annotations; aggregated source images may need registration or source-specific forms, according to official GitHub.

**Evidence**  

官方 README 给出 438K、363K、98K 与 benchmark 说明；本报告逐一下载 26 个 benchmark 文件并实测总数。HF 卡片 YAML 标记 `apache-2.0`，但卡片正文写 `Attribution-NonCommercial 4.0 International`。这是明确冲突，使用前建议按更保守的 NC 条款处理并向作者确认。

---

### 2. Zebra-CoT

**Purpose**  

Zebra-CoT 是一个大规模 interleaved vision-language reasoning 数据集，覆盖科学推理、2D 视觉推理、3D 视觉推理、视觉逻辑与策略游戏。每个样本不只是文本解释，还包含逻辑连贯的中间图像状态。

**Scale**  

- Current HF release: **182,384** examples.  
- Split: **182,384 train** only.  
- Major category counts from official README:  
  - 2D Visual Reasoning: **51,899**;  
  - Visual Logic & Strategic Games: **66,854**;  
  - total: **182,384**.  
  - Other category rows were present in README excerpts but are not repeated here because the report did not re-tabulate every category.

**Data Format**  

- Parquet + images.  
- Verified fields include `Question`, `Text Reasoning Trace`, `Final Answer`, `problem_image_*`, `reasoning_image_*`.  

Minimal schema:

```json
{
  "Question": "...",
  "Text Reasoning Trace": "...",
  "Final Answer": "...",
  "problem_image_*": "<input image(s)>",
  "reasoning_image_*": "<intermediate visual state(s)>"
}
```

**Reasoning Type**  

Visual CoT, geometry, visual search, 3D object manipulation/counting, scientific reasoning, algorithmic/logic and strategic-game reasoning.

**Why relevant to LVR**  

Zebra-CoT 是目前与 LVR 最直接的训练资源之一：`reasoning_image_*` 给出显式中间视觉状态，能训练模型学习“何时生成/修改图像、何时回到文本”。MONET 从中取 visual search、geometry 和 3D counting 子集，共 **5.7K** 条。

**Official Paper**  

- Title: *Zebra-CoT: A Dataset for Interleaved Vision-Language Reasoning*  
- First author: Ang Li; README BibTeX lists ICLR 2026.  
- <https://arxiv.org/abs/2507.16746>

**Official Dataset / Download**  

- Hugging Face: <https://huggingface.co/datasets/multimodal-reasoning-lab/Zebra-CoT>  
- GitHub: <https://github.com/multimodal-reasoning-lab/Bagel-Zebra-CoT>

**Access**  

Public; HF metadata declares **CC BY-NC 4.0**.

**Evidence**  

HF 卡片和官方 README 均写 182,384；HF metadata 的 18 个 configs 均为 train-only。字段由 HF card/datasets-server 验证。

---

### 3. ReFocus

**Purpose**  

ReFocus 提出“visual editing as chain of thought”：模型通过在图像上画框、highlight、标出坐标轴或区域来显式表达注意力和中间证据，从而完成结构化图像理解与图表推理。

**Scale**  

- Current HF release total: **17,233** examples.  
- Train: **14,344**.  
- Validation: **813**.  
- Test: **2,076**.  
- Images are embedded in the HF parquet release; unique image count not separately stated, so report example count only.

**Data Format**  

- Parquet + images.  
- Verified fields include `id`, `question`, `answer`, `image`, `thoughts`, `edited_image`, `focus_areas_bbox`, `source`, `split`, plus coordinate-related fields such as `x_values`, `y_values`, `x_values_bbox`, `y_values_bbox`, `figure_bbox`.

Minimal schema:

```json
{
  "id": "...",
  "question": "...",
  "answer": "...",
  "image": "<original image>",
  "thoughts": "...",
  "edited_image": "<visually edited image>",
  "focus_areas_bbox": [{"x1": 0, "y1": 0, "x2": 0, "y2": 0}]
}
```

**Reasoning Type**  

Chart reasoning, structured image understanding, grounding, spatial/coordinate reasoning, multi-step visual evidence selection.

**Why relevant to LVR**  

ReFocus 的“编辑图像”就是显式 CoT。对 LVR 来说，它提供了一个很干净的信号：中间推理步可以表示成对原图的选择、框定或标注，而不是纯语言。MONET 取 **0.4K** 条，用于 bounding box 与 highlight 类推理。

**Official Paper**  

- Title: *ReFocus: Visual Editing as a Chain of Thought for Structured Image Understanding*  
- First author: Xingyu Fu.  
- ICML 2025.  
- <https://arxiv.org/abs/2501.05452>

**Official Dataset / Download**  

- Hugging Face: <https://huggingface.co/datasets/ReFocus/ReFocus_Data>  
- GitHub: <https://github.com/zeyofu/ReFocus_Code>  
- Project page: <https://zeyofu.github.io/ReFocus/>

**Access**  

Public; HF metadata declares Apache-2.0.

**Evidence**  

HF card YAML 明确列出三个 split 的 exact examples；README 说明 14K collected training data、测试数据以及编辑式 CoT 的用法。

---

### 4. CogCoM

**Purpose**  

CogCoM 提出 Chain-of-Manipulations：模型通过 grounding、OCR、crop/zoom、画辅助线、计算等显式视觉操作回答问题。数据集既用于训练操作链，也用于评测推理路径的正确性。

**Scale**  

- Current HF release total: **92,343** examples.  
- `com`: **80,827** examples; official README explains these correspond to about **84K** reasoning chains.  
- `com_test`: **4,518** examples; about **8K** reasoning chains.  
- `com_math`: **6,998** examples; about **7K** manually annotated geometry/math chains.  
- The `com_test` split is an evaluation-oriented benchmark rather than a conventional val set.

**Data Format**  

- Parquet and JSONL + images.  
- HF card verified fields: `pid`, `image_path`, `decoded_image`, `question`, `answer`, `com_founds`, `final_com`.  
- Original JSONL README also describes `final_com` as a tree representation of reasoning steps.

Minimal schema:

```json
{
  "pid": 0,
  "image_path": "...",
  "decoded_image": "<image>",
  "question": ["..."],
  "answer": "...",
  "com_founds": ["..."],
  "final_com": "<chain/tree of visual manipulations>"
}
```

**Reasoning Type**  

Multi-step visual reasoning, grounding, OCR reasoning, crop/zoom reasoning, chart reasoning, geometry and mathematical reasoning.

**Why relevant to LVR**  

CogCoM 的每一步都是可解释的视觉操作，非常适合作为 latent visual reasoning 的教师轨迹。MONET 取 **0.5K** 条，用于 crop、辅助线和 bbox 操作。

**Official Paper**  

- Title: *CogCoM: A Visual Language Model with Chain-of-Manipulations Reasoning*  
- First author: Ji Qi.  
- arXiv 2024; MONET references list ICLR 2025.  
- <https://arxiv.org/abs/2402.04236>

**Official Dataset / Download**  

- Hugging Face: <https://huggingface.co/datasets/qijimrc/CoMDataset>  
- GitHub: <https://github.com/zai-org/CogCoM>

**Access**  

Public. HF metadata declares CC BY-SA 4.0; README states new contributions are CC BY-SA 4.0 while source images/questions/answers retain original rights.

**Evidence**  

HF card gives all three exact example counts; official README explains the 84K / 8K / 7K chain counts and how they differ from question counts.

---

### 5. V* Bench

**Purpose**  

V* Bench 评测多模态模型在高分辨率图像中的 guided visual search 能力：模型需要先找到小目标或局部证据，再回答属性或相对位置问题。

**Scale**  

- Current Hugging Face release measured from `test_questions.jsonl`: **191** questions.  
- Question categories in the measured test file: `direct_attributes` **115**, `relative_position` **76**.  
- Split: 0 train / 0 validation / **191** test.  
- Images are paired by the `image` field in JSONL.

**Data Format**  

- Images + JSONL annotations.  
- Verified fields: `image`, `text`, `category`, `question_id`, `label`.

Minimal example:

```json
{
  "image": "direct_attributes/sa_4690.jpg",
  "text": "What is the material of the glove?...",
  "category": "direct_attributes",
  "question_id": "0",
  "label": "A"
}
```

**Reasoning Type**  

High-resolution perception, visual search, spatial relation, localized attribute recognition.

**Why relevant to LVR**  

V* 是 LVR 的高频评测集：问题往往无法靠整图粗粒度编码解决，必须形成“先找哪里、再看什么”的中间视觉状态。MONET 报告 Monet-7B 在 V* 上为 **83.25**。

**Official Paper**  

- Title: *V*: Guided Visual Search as a Core Mechanism in Multimodal LLMs*  
- Authors: Penghao Wu and Saining Xie.  
- CVPR 2024, according to MONET references.  
- <https://arxiv.org/abs/2312.14135>

**Official Dataset / Download**  

- Hugging Face: <https://huggingface.co/datasets/craigwu/vstar_bench>  
- GitHub: <https://github.com/penghao-wu/vstar>

**Access**  

Public. HF API does not expose an explicit dataset license field, so license terms should be treated as `Not verified` before redistribution.

**Evidence**  

本报告直接下载 `test_questions.jsonl` 并解析 191 条；类别计数也来自同一文件。

---

### 6. HR-Bench 4K/8K

**Purpose**  

HR-Bench 测试模型在 4K/8K 高分辨率图像上的细粒度感知，包括属性识别、OCR、visual prompting、地图分析、图表分析和空间关系。它强调“高分辨率信息在低分辨率编码中被丢掉”的问题。

**Scale**  

- Current HF release total: **1,600** examples.  
- `hrbench_4k`: **800**.  
- `hrbench_8k`: **800**.  
- Split: evaluation only.  
- Conflict: official GitHub/HF README text says FSP includes 100 samples and FCP includes 100 samples, while the current HF release has 800 per resolution. The report therefore distinguishes **paper narrative / early description** from **current HF release**, and uses 800 + 800 for the current release.

**Data Format**  

- Parquet + images.  
- Verified fields: `index`, `question`, `answer`, `category`, `A`, `B`, `C`, `D`, `cycle_category`, `image`.

Minimal schema:

```json
{
  "index": 0,
  "question": "...",
  "A": "...", "B": "...", "C": "...", "D": "...",
  "answer": "...",
  "category": "...",
  "cycle_category": "...",
  "image": "<image>"
}
```

**Reasoning Type**  

High-resolution perception, fine-grained single-instance perception, cross-instance perception, OCR, map/chart reasoning, spatial relation.

**Why relevant to LVR**  

HR-Bench 是典型的“必须局部化视觉证据”的评测。MONET 用 HRBench-4K/8K 检查 latent visual reasoning 是否真的保留了远处小目标和细节；Monet-7B 分别得到 **71.00 / 68.00**。

**Official Paper**  

- Title: *Divide, Conquer and Combine: A Training-Free Framework for High-Resolution Image Perception in Multimodal Large Language Models*  
- First author: Wenbin Wang.  
- AAAI 2025 according to GitHub BibTeX.  
- <https://arxiv.org/abs/2408.15556>

**Official Dataset / Download**  

- Hugging Face: <https://huggingface.co/datasets/DreamMr/HR-Bench>  
- GitHub: <https://github.com/DreamMr/HR-Bench>

**Access**  

Public. HF metadata declares license `other`. At retrieval, the GitHub `LICENSE` path returned 404 and the HF card links to `LICENSE`, so the exact legal text is `Not verified`. Do not assume redistribution permission.

**Evidence**  

HF YAML gives exact split sizes; official README gives FSP/FCP definitions and the 100-sample narrative. The conflict is reported rather than silently reconciled.

---

### 7. MME-RealWorld-Lite

**Purpose**  

MME-RealWorld 测试真实世界高分辨率场景中的识别、计数、推理和任务理解；Lite 是官方为了加速推理发布的子集，规则是每个任务取 50 条，不足 50 则全取。

**Scale**  

- Full MME-RealWorld English benchmark, official paper/card: **13,366 images** and **29,429 QA pairs** across **43 tasks**.  
- Full CN version: **5,917 QA pairs**.  
- Current Lite TSV measured by this report: file has **1,920 lines = 1 header + 1,919 data rows**.  
- Split: evaluation only.

**Data Format**  

- VLMEvalKit-compatible Lite TSV; image column stores base64.  
- Measured header:  

```text
index  image  question  multi-choice options  answer  category  l2-category
```

**Reasoning Type**  

Real-world VQA, fine-grained perception, counting, spatial/contextual reasoning, OCR/document/scene reasoning depending on task.

**Why relevant to LVR**  

MME-RealWorld-Lite 是 MONET 的真实场景评测集。它检查 latent reasoning 是否能在高分辨率、杂乱真实场景中保留细粒度证据。MONET 的 Lite 表格分数为 **55.50**；正文个别句子写 MME-RealWorld，但结果表明确使用 **MME-RealWorld-Lite**，本报告按 Lite 解释。

**Official Paper**  

- Title: *MME-RealWorld: Could Your Multimodal LLM Challenge High-Resolution Real-World Scenarios that are Difficult for Humans?*  
- First author: Yi-Fan Zhang.  
- ICLR 2025 according to official GitHub.  
- <https://arxiv.org/abs/2408.13257>

**Official Dataset / Download**  

- Full dataset: <https://huggingface.co/datasets/yifanzhang114/MME-RealWorld>  
- Lite dataset: <https://huggingface.co/datasets/yifanzhang114/MME-RealWorld-Lite>  
- Base64 repo for evaluation files: <https://huggingface.co/datasets/yifanzhang114/MME-RealWorld-Base64>  
- Lite TSV used by VLMEvalKit:  
  <https://huggingface.co/datasets/yifanzhang114/MME-RealWorld-Base64/resolve/main/mme_realworld_lite.tsv>  
- GitHub: <https://github.com/MME-Benchmarks/MME-RealWorld>  
- Project page: <https://mme-realworld.github.io/>

**Access**  

Public to access, but official GitHub license text says academic research only, prohibits commercial use, and prohibits distributing, publishing, copying, disseminating, or modifying the dataset in whole or in part without prior approval.

**Evidence**  

本报告完整下载 Lite TSV，大小 **1,990,690,823 bytes**，MD5 为  
`4c17057d7d3b6c4a0d4397c3dae0881c`，与 VLMEvalKit 期望值一致；流式行数为 1,920，因此数据行为 1,919。

---

### 8. VisualPuzzles

**Purpose**  

VisualPuzzles 将多模态推理评测从领域知识中剥离出来，测试抽象视觉逻辑、类比、演绎、归纳和空间推理。它适合检查模型是否真的在图像上进行推理，而不是依赖参数化知识。

**Scale**  

- Current HF release: **1,168** examples.  
- HF split label: `train`, but the dataset is used in practice as an evaluation set.  
- Categories: Algorithmic, Analogical, Deductive, Inductive, Spatial.  
- Difficulty labels: Easy, Medium, Hard.

**Data Format**  

- Parquet + images.  
- Verified fields: `id`, `image`, `question`, `options`, `answer`, `category`, `difficulty`.

Minimal schema:

```json
{
  "id": "...",
  "image": "<image>",
  "question": "...",
  "options": ["..."],
  "answer": "...",
  "category": "Spatial",
  "difficulty": "Hard"
}
```

**Reasoning Type**  

Abstract visual reasoning, logical reasoning, algorithmic reasoning, spatial reasoning.

**Why relevant to LVR**  

VisualPuzzles 是 MONET 的 OOD 评测。MONET 在其上得到 **35.02**，并把它作为“latent reasoning 是否泛化到未见抽象视觉推理”的探针。对 LVR 研究来说，它比知识型 VQA 更能检验视觉中间状态是否真的参与推理。

**Official Paper**  

- Title: *VisualPuzzles: Decoupling Multimodal Reasoning Evaluation from Domain Knowledge*  
- First author: Yueqi Song.  
- arXiv 2025.  
- <https://arxiv.org/abs/2504.10342>

**Official Dataset / Download**  

- Hugging Face: <https://huggingface.co/datasets/neulab/VisualPuzzles>  
- GitHub: <https://github.com/neulab/VisualPuzzles>

**Access**  

Public; MIT.

**Evidence**  

HF YAML 给出 1,168 examples；README 明确列出五个类别和三个难度。MONET 原文把其用作 OOD benchmark。

---

### 9. MathVista

**Purpose**  

MathVista 汇聚数学问答、图表、函数图、几何图、科学图和自然图像中的数学推理任务，用于评测 foundation model 在视觉语境下的细粒度理解和组合数学推理。

**Scale**  

- Total: **6,141** examples.  
- `testmini`: **1,000** examples, used for development/validation or lower-cost evaluation.  
- `test`: **5,141** examples, used for standard evaluation. Official README says public labels for `test` are not released.  
- Derived from 31 datasets according to README: three new datasets and 28 existing source datasets.

**Data Format**  

- Parquet + images.  
- Verified fields: `pid`, `question`, `image`, `decoded_image`, `choices`, `unit`, `precision`, `answer`, `question_type`, `answer_type`, `metadata`, `query`.

Minimal schema:

```json
{
  "pid": "...",
  "question": "...",
  "choices": ["..."],
  "answer": "...",
  "question_type": "multi_choice",
  "answer_type": "integer",
  "metadata": {"skills": ["..."]},
  "query": "<evaluation prompt>"
}
```

**Reasoning Type**  

Mathematical reasoning, chart reasoning, geometry reasoning, function/plot reasoning, scientific figure reasoning, arithmetic and statistical reasoning.

**Why relevant to LVR**  

MathVista 不直接提供视觉中间状态，但它要求模型从图中提取数量、坐标、几何关系或统计证据后再推理，因此是很好的 latent reasoning evaluation。它不能替代 MONET-SFT 这类显式中间状态训练数据，且官方条款将其主要定位为 test set。

**Official Paper**  

- Title: *MathVista: Evaluating Mathematical Reasoning of Foundation Models in Visual Contexts*  
- First author: Pan Lu.  
- arXiv 2023.  
- <https://arxiv.org/abs/2310.02255>

**Official Dataset / Download**  

- Hugging Face: <https://huggingface.co/datasets/AI4Math/MathVista>  
- GitHub: <https://github.com/lupantech/MathVista>  
- Project page: <https://mathvista.github.io/>

**Access**  

Public. HF metadata declares CC BY-SA 4.0. README says new contributions are CC BY-SA 4.0, while source images/questions retain original rights; the dataset is primarily intended for test use, and commercial use as a test set is allowed but training use is prohibited under the README terms.

**Evidence**  

HF YAML gives exact testmini/test sizes；README explains purpose, answer availability, metadata, and license terms。

---

### 10. BLINK

**Purpose**  

BLINK 把 14 个经典视觉感知任务改造成多选题，测试相对深度、视觉对应、多视角推理、物体定位、拼图、空间关系等“人眼几乎一瞬完成但 MLLM 很难”的能力。

**Scale**  

- Official paper/README narrative: **3,807** multiple-choice questions across 14 tasks.  
- Current HF release measured from card configs:  
  - Validation: **1,901**;  
  - Test: **1,906**;  
  - Current release sum: **3,807**.  
- Conflict: official README says test has **1,907**, while current HF per-task configs sum to **1,906**. The report reports both and uses the current HF release sum for downloadable data.  
- Test answers are withheld; official evaluation uses EvalAI.

**Data Format**  

- Parquet + images, one config per subtask.  
- Verified fields include `idx`, `question`, `sub_task`, `image_1`, `image_2`, `image_3`, `image_4`, `choices`, `answer`, `prompt`, `explanation`. Some subtasks may leave absent image columns empty.

Minimal schema:

```json
{
  "idx": "...",
  "question": "...",
  "sub_task": "Relative_Depth",
  "image_1": "<image>",
  "image_2": "<image>",
  "choices": ["..."],
  "answer": "...",
  "prompt": "...",
  "explanation": "..."
}
```

**Reasoning Type**  

Perception-heavy spatial reasoning, correspondence, depth, multi-view reasoning, object localization, jigsaw, visual similarity, forensics.

**Why relevant to LVR**  

BLINK 的任务经常抗拒纯语言中介描述，必须依赖视觉对应关系和空间结构，非常适合检查 latent visual representation 是否保留了普通文本 CoT 难以承载的信息。

**Official Paper**  

- Title: *BLINK: Multimodal Large Language Models Can See But Not Perceive*  
- First author: Xingyu Fu.  
- ECCV 2024.  
- <https://arxiv.org/abs/2404.12390>

**Official Dataset / Download**  

- Hugging Face: <https://huggingface.co/datasets/BLINK-Benchmark/BLINK>  
- GitHub: <https://github.com/zeyofu/BLINK_Benchmark>  
- Project page: <https://zeyofu.github.io/blink/>

**Access**  

Public. HF metadata declares Apache-2.0. Validation is downloadable; test answers are withheld and predictions are submitted to EvalAI.

**Evidence**  

HF card configs provide per-task val/test counts；README gives the 3,807 total, val/test narrative, and EvalAI submission details。

## Candidate Pool and Popularity Evidence

本地语料为 22 个 LVR 相关论文文本，包含 MONET、DeepLatent、LUT、SELR、ATLAS、CoLVR、SLVR、What's Holding Back LVR、Fill the GAP、Mirage/Marige 等。下表统计的是“有多少篇本地论文出现该数据集名或别名”，不是 Google Scholar 引用量。

| Dataset / candidate | Official anchor | Screening evidence | Decision |
| ------------------- | --------------- | ------------------ | -------- |
| Visual-CoT | GitHub / HF above | 14/22 local papers; MONET SFT source | Final |
| V* Bench | GitHub / HF above | 12/22 local papers; MONET eval | Final |
| BLINK | GitHub / HF above | 10/22 local papers | Final |
| HR-Bench | GitHub / HF above | 9/22 local papers; MONET eval | Final |
| Zebra-CoT | GitHub / HF above | 7/22 local papers; MONET SFT source | Final |
| MME-RealWorld / Lite | GitHub / HF above | 7/22 local papers; MONET eval | Final, Lite |
| ReFocus | GitHub / HF above | 6/22 local papers; MONET SFT source | Final |
| CogCoM | GitHub / HF above | 5/22 local papers; MONET SFT source | Final |
| VisualPuzzles | GitHub / HF above | 4/22 local papers; MONET OOD eval | Final |
| MathVista | GitHub / HF above | 3/22 local papers; strong math coverage | Final |
| Thyme-RL / Thyme-SFT | MONET references and HF RL data | 5/22 local papers; MONET uses 3.2K RL subset | Not separate final; MONET-specific RL source |
| Monet-SFT-125K | HF `NOVAglow646/Monet-SFT-125K` | MONET processed training set | Analyzed separately; not an original benchmark |
| MMStar | Used in LUT, SELR, DeepLatent, CoLVR, SLVR, Fill the GAP | 6/22 local papers | Not final; general MLLM screening overlap |
| LLaVA-CoT | Used in local LVR corpus | 5/22 local papers | Not final; model/benchmark package rather than core LVR dataset |
| MMVP | Used in DeepLatent, CoLVR, SLVR | 3/22 local papers | Not final; narrower perception probe |
| VisuLogic | Used in DeepLatent, What's Holding Back, CoLVR | 3/22 local papers | Emerging; not final |
| AI2D | Used in SELR, SLVR, others | 3/22 local papers | Not final; diagram source overlap |
| WeMath | Used in DeepLatent, Fill the GAP | 2/22 local papers | Not final; lower corpus frequency |
| ChartQA | Used in DeepLatent, SLVR | 2/22 local papers | Not final; ReFocus/MONET cover chart editing better |
| OCRBench | Used in DeepLatent | 2/22 local papers | Not final; OCR-heavy |
| HallusionBench | Used in SELR | 2/22 local papers | Not final |
| MMBench | Used in SELR | 2/22 local papers | Not final; general benchmark |
| MMVet | Used in SELR | 2/22 local papers | Not final; general benchmark |
| SAT | Used in Mirage/Marige | 2/22 local papers | Not final; specialized spatial probe |
| CV-Bench | Used in CoLVR | 1/22 local papers | Not final |
| GeoQA / Geo3K | Used in one local paper | 1/22 local papers | Not final; CogCoM/Zebra geometry overlap |
| TreeBench | Used in DeepLatent | 1/22 local papers | Emerging; not final |
| InfoVQA | Used in DeepLatent | 1/22 local papers | Not final |
| RealWorldQA | Used in DeepLatent | 1/22 local papers | Not final |
| ThinkMorph / VisPuzzle | Used in CoLVR | 1/22 local papers | Emerging; not final |
| ScienceQA | No occurrence in current local corpus | 0/22 local papers | Not final |

## MONET Dataset Analysis

### MONET 是什么

MONET 论文名为 *Monet: Reasoning in Latent Visual Space Beyond Images and Language*，arXiv ID 为 `2511.21395`，GitHub 标注 CVPR 2026。官方 GitHub 列出的单位为 **Peking University, Kling Team, Amazon AGI SF Lab**。  

- Paper: <https://arxiv.org/abs/2511.21395>  
- GitHub: <https://github.com/NOVAglow646/Monet>  
- SFT data: <https://huggingface.co/datasets/NOVAglow646/Monet-SFT-125K>

MONET 的核心问题是：能否不把推理全部放在文本 token 中，而是在 latent visual space 中引入少量可学习的视觉 latent embeddings，让模型借助这些中间状态完成视觉推理。

### MONET-SFT-125K

当前 HF datasets-server 实测：

- Dataset: **Monet-SFT-125K**.  
- Rows: **125,072**, train only.  
- HF metadata: MIT, image + text, JSON release with parquet conversion.  
- Fields:  
  - `metadata`: includes `dataset_name`, `sample_id`;  
  - `data`: list of turns; each turn has `role` and `content`; content items have `image`, `text`, `type`.

Minimal schema:

```json
{
  "metadata": {"dataset_name": "CogCoM", "sample_id": 0},
  "data": [
    {
      "role": "user",
      "content": [
        {"type": "image", "image": "CogCoM/images/0_0.jpg"},
        {"type": "text", "text": "..."}
      ]
    },
    {
      "role": "assistant",
      "content": [
        {"type": "text", "text": "... <abs_vis_token></abs_vis_token> ... <observation>...</observation> ..."}
      ]
    }
  ]
}
```

MONET 论文 Table 1 给出的源数据构成：

| Source | MONET processed amount | Visual operations |
| --- | ---: | --- |
| ReFocus | 0.4K | Drawing bounding boxes, highlighting |
| CogCoM | 0.5K | Cropping, drawing auxiliary lines and bounding boxes |
| Visual-CoT | 118.6K | Cropping, drawing bounding boxes |
| Zebra-CoT visual search | 2.7K | Cropping, drawing bounding boxes |
| Zebra-CoT geometry | 0.1K | Auxiliary lines, geometric sketchpads |
| Zebra-CoT count | 2.9K | Creating new images with 3D objects removed/added |
| Total | about 125.2K | Text-image interleaved CoT |

处理流程：

1. 从 ReFocus、CogCoM、Zebra-CoT、Visual-CoT 收集 text-image interleaved CoT。  
2. 保留 Qwen2.5-VL-7B 只用原图和问题时答错、但 Qwen2.5-VL-72B 使用辅助图像时能答对的样本，以保证辅助图像必要性。  
3. 用 DeepSeek-V3.1 和 Gemini 2.5 Pro 标注 observation tokens，形成 `<observation>...</observation>` 监督。  
4. SFT 使用约 125K 数据；RL 使用 Thyme-RL 的 **3.2K** subset，训练 1 epoch。

MONET evaluation:

| Benchmark | MONET role | Monet-7B score |
| --- | --- | ---: |
| V* | In-distribution eval | 83.25 |
| HRBench-4K | In-distribution eval | 71.00 |
| HRBench-8K | In-distribution eval | 68.00 |
| MME-RealWorld-Lite | In-distribution eval | 55.50 |
| VisualPuzzles | OOD eval | 35.02 |

MONET 使用 VLMEvalKit，评测表格使用 MME-RealWorld-Lite。若复现，应以 Lite 分数和 VLMEvalKit 设置为准。

### 哪些 MONET 数据能直接用于 LVR

- **可直接用于 LVR 训练**：`Monet-SFT-125K`，因为它已经把显式辅助图像和 observation token 组织成 image-text interleaved CoT。  
- **可回溯到原始中间视觉状态**：Zebra-CoT、Visual-CoT、ReFocus、CogCoM。  
- **只作为 evaluation**：V* Bench、HR-Bench、MME-RealWorld-Lite、VisualPuzzles。  
- **MONET RL 相关**：Thyme-RL 的 3.2K subset，但这是 MONET 的 RL 训练源，不适合直接称为通用 benchmark。

最终 10 个数据集中，前八个均来自 MONET 的训练或评测；MathVista 和 BLINK 是为了数学推理与 perception-heavy 推理补全而加入。

## Recommended Dataset Usage

### Training-oriented

优先级：

1. **Monet-SFT-125K**：最接近 latent visual reasoning 目标，已过滤难样本并带 observation token。  
2. **Zebra-CoT**：适合显式中间图像生成和 interleaved reasoning 预训练。  
3. **Visual-CoT**：适合 bbox/crop 式视觉证据定位，但要注意 source image license 和 NC/AA 许可冲突。  
4. **CogCoM**：适合 grounding、crop、辅助线、几何操作链。  
5. **ReFocus**：适合图表/结构化图像中的 highlight 和坐标编辑。

### Evaluation-oriented

优先级：

1. **V* Bench**：小而强的高分辨率 visual search 探针。  
2. **HR-Bench 4K/8K**：检验高分辨率细节保留。  
3. **MME-RealWorld-Lite**：真实场景综合评测。  
4. **VisualPuzzles**：OOD 抽象视觉推理。  
5. **BLINK**：perception-heavy 空间/对应推理。  
6. **MathVista**：数学视觉推理外推。

### Mathematical / symbolic reasoning

- **MathVista**：综合数学视觉推理评测。  
- **CogCoM-CoM-Math**：几何与数学视觉操作链训练/评测。  
- **Zebra-CoT geometry**：几何辅助线和 sketchpad。  
- **VisualPuzzles Algorithmic**：抽象算法式视觉推理。

### Spatial reasoning

- **V* Bench relative_position**。  
- **BLINK**：relative depth, correspondence, spatial relation, multi-view reasoning。  
- **HR-Bench**：高分辨率空间关系。  
- **VisualPuzzles Spatial**。  
- **ReFocus**：坐标轴与区域编辑。

### Chart / diagram reasoning

- **ReFocus**：chart/structured image visual editing。  
- **Visual-CoT**：document/chart 子集。  
- **CogCoM**：chart/grounding/crop 操作。  
- **MathVista**：chart、function plot、scientific figure。  
- **MME-RealWorld-Lite**：真实场景中含图表和文本证据的任务。

### General visual reasoning

- **Zebra-CoT**。  
- **VisualPuzzles**。  
- **MME-RealWorld-Lite**。  
- **BLINK**。  
- **Visual-CoT**。

### MONET-related reproduction recipe

若目标是复现或扩展 MONET：

1. 训练监督：`Monet-SFT-125K`。  
2. 消融或重写数据：回原始 `Visual-CoT`、`Zebra-CoT`、`ReFocus`、`CogCoM`。  
3. in-distribution eval：`V*`, `HR-Bench-4K/8K`, `MME-RealWorld-Lite`。  
4. OOD eval：`VisualPuzzles`。  
5. 可选 RL 扩展：查看 `Thyme-RL`，但 MONET 只用了 3.2K subset。

## Verification Notes and Conflicts

| Item | Verified result |
| --- | --- |
| Visual-CoT benchmark | 13 JSON files + 13 JSONL files; measured total 9,937 |
| V* Bench | `test_questions.jsonl` measured 191 questions |
| MME-Lite TSV | Size 1,990,690,823 bytes; MD5 `4c17057d7d3b6c4a0d4397c3dae0881c`; 1,920 lines including header |
| Monet-SFT-125K | HF datasets-server reports 125,072 train rows |
| Zebra-CoT | HF card / README report 182,384 train examples |
| ReFocus | HF YAML: 14,344 / 813 / 2,076 |
| CogCoM | HF YAML: 80,827 / 4,518 / 6,998 |
| HR-Bench | HF current release: 800 4K + 800 8K; README narrative says FSP 100 and FCP 100 |
| BLINK | README says test 1,907; current HF configs sum to test 1,906 |
| Visual-CoT license | HF YAML says Apache-2.0; HF card text says CC BY-NC 4.0 |
| HR-Bench legal text | HF says license `other`; GitHub `LICENSE` returned 404, so exact terms Not verified |

所有 arXiv 论文链接、主要项目页、官方 GitHub README、Hugging Face 页面/API 在核查时间均访问成功；URL 状态可能随后续 release 改变。若用于公开发布或再分发，尤其是 Visual-CoT、MME-RealWorld、HR-Bench、MathVista 和 CogCoM，必须重新检查源数据版权与 license。

## Self-check

- MONET 原论文：已确认。  
- MONET 使用的数据集：已从论文 Table 1、实验节和参考列表确认。  
- 最终数据集数量：10。  
- 候选池：30+，包含最终项和非最终项。  
- 每个最终数据集：给出 purpose、scale、train/val/test、format、schema、paper、official page、download、access、reasoning type、LVR relevance 和 evidence。  
- 关键规模：尽量给出官方 metadata 或实测数。  
- 版本差异：HR-Bench、BLINK、Visual-CoT 等冲突已显式列出。  
- 不编造：无法确认处写 `Not verified`。  
- 普通分类/captioning 未被直接当作 LVR benchmark。  
- 局限性：本报告的 popularity 表基于本地 22 篇论文，不等于全网引用统计；Hugging Face 计数可能随 release 更新变化。
