 # LatentMorph: Morphing Latent Reasoning into Image Generation
 
 > **论文信息**
 > - **标题**: Show, Don't Tell: Morphing Latent Reasoning into Image Generation
 > - **作者**: Harold Haodong Chen\*, Xinxiang Yin\*（共同一作）, Wen-Jie Shu, Hongfei Zhang, Zixin Zhang, Chenfei Liao, Litao Guo, Qifeng Chen†, Ying-Cong Chen†
 > - **机构**: HKUST(GZ) / HKUST / NWPU / Knowin
 > - **arXiv**: 2602.07222v1 [cs.CV]，2026 年 2 月
 > - **基座模型**: Janus-Pro（统一多模态模型 UMM，自回归 T2I 生成分支 + 多模态理解分支）
 > - **与「本次研究方向：latent reasoning（潜在推理，尤其理解→生成的迁移）」相关性**: 高。把已在「理解」侧成熟的 latent reasoning 第一次系统性地嵌入到自回归「生成」过程里，正好补上了 latent reasoning 在生成侧的空白。
 
 ---
 
 ## 1. 问题与背景
 
 ### 痛点：显式（explicit）推理增强 T2I 的三大缺陷
 
 当前 reasoning-augmented 的 T2I 方案几乎都依赖 ==解耦的、显式的 CoT==——把"思考"在固定步数处解码成离散文本（或图像）再喂回。作者据此把现有范式归为两类，并指出共同缺陷：
 
 - **外部循环（external-loop）**：用一个（M）LLM 外挂生成器，做 reason-before（先规划/优化 prompt）或 reason-after（验证-修订）。代表：Idea2Img、T2I-Copilot、TIR。
 - **内部循环（internal-loop）**：在统一多模态模型（UMM，如 Janus 系列）内部，把推理穿插在理解与生成分支之间。代表：reason-before/after 的 ImageGen-CoT、IRG、Uni-CoT；reason-while-generating 的 **TwiG**（在固定步数 1/3、2/3 处插入文本思考）。还有 MILR 这类把 LatentSeek 的 test-time latent search 搬到 T2I。
 
 它们的==共同问题==：
 1. **信息损失（information loss）**：把高维内部状态硬塞进"自然语言"这条窄符号通道，必然丢失无法言传（ineffable）的视觉语义。
 2. **低效（inefficiency）**：反复 decode–encode 循环增加延迟、吃掉上下文预算。
 3. **认知错配（cognitive mismatch）**：人类创作时很少在每一步把中间判断"说出口"，而是靠连续的、隐式的思考动态地引导行为。
 
 ### 核心假设
 
 > 既然 latent reasoning 在 LLM 理解侧（Coconut / SoftCoT / 视觉 latent thought）已被证明可行，那么如果能让 T2I 生成的中间推理==完全发生在连续隐空间==——既不解码成文本、也不解码成中间图像，且能自适应地决定"何时该反思"——就能同时规避上述三个缺陷。
 
 把 latent reasoning 从理解搬到生成的==真正难点==（论文称之为 bi-directional interface mismatch）：
 - **感知鸿沟（perception gap）**：生成分支的 hidden state 无法直接被理解分支读懂。
 - **执行鸿沟（execution gap）**：推理时刻的状态无法直接作用于生成分支（生成有自己的 tokenization 与自回归动力学）。
 
 据此提出研究问题：**如何把 latent reasoning 无缝穿插进图像生成，让模型动态监控自己演化的视觉状态并介入修正？**
 
 ### 训练来源
 
 基座为预训练好的 **Janus-Pro**；本文是==后训练（post-training）==，不引入新预训练数据。两阶段：SFT（20k 条 midjourney-prompts 文本-图对）→ RL（GRPO，T2I-CompBench 训练集 prompt）。规模不大，全在 8×H200 上完成。
 
 ---
 
 ## 2. 概览和贡献
 
 ### 一句话定位
 
 **LatentMorph 是一个把潜在推理动态穿插进自回归 T2I 生成的框架**：用四个轻量模块（condenser / translator / shaper / RL 训练的 invoker）在连续隐空间里完成"监控→触发→推理→注入控制"的闭环，全程不解码成文本或像素，并让模型自己学会"何时该反思"。
 
 ### 核心贡献（Key Contributions）
 
 1. **首个把 latent reasoning 全程在隐空间完成、并嵌入生成流的范式**。前人多在"理解"单空间里做 latent reasoning，或仍依赖显式文本 CoT；LatentMorph 用「读（condenser）—想（UMM 理解分支）—写（translator+shaper 注入 KV cache）」的接口，跨过理解/生成两套空间的鸿沟，且==全程零显式解码==。
 2. **自适应的 reasoning invoker（学习"何时推理"）**。用 RL（GRPO + 调用惩罚）训练一个轻量策略网络，基于多维生成状态信号动态触发推理，替代前人固定的步数注入，使触发频率随任务难度自适应（简单 prompt 平均 1.14 次，复杂 1.60 次）。
 3. **KV-cache 控制注入（shaper）**。把推理产物转成 control tokens 直接写进生成分支的 KV cache，==不占用预测位置、不破坏自回归结构、对 RoPE 位置编码完全兼容==，做到"软调制"而非"硬改 prompt"。
 4. **强且高效的实证**。相对基座 Janus-Pro，GenEval +16%、T2I-CompBench +25.3%；在抽象推理（WISE/IPV-Txt）上超最强显式范式 TwiG 15.6%/11.3%；同时推理时间↓44.3%、token↓51.0%；触发时机与人类判断 71.8% 对齐。
 
 ---
 
 ## 3. 模型方法
 
 设 UMM_g 为自回归生成分支、UMM_u 为多模态理解分支，二者共享一个 backbone（Janus-Pro）。生成对 prompt T 逐 token 产出图像 token 序列 X=(x₁,…,x_|X|)，每步有 hidden state h_i，最终 X 解码为图像 Î=Dec(X)。LatentMorph 在生成流上穿插潜在推理来最大化对齐奖励 R(Î,T)。
 
 ### 3.1 整体流程（动态监控 → 触发 → 隐式推理 → 控制注入）
 
 ```
 用户 prompt T
    → UMM_g 逐 token 生成图像，持续记录 hidden states H
       ┌──────────── 每 w=64 token 检查一次 ────────────┐
       │ short-term condenser C_short 把最近 w 步压成 M(s)│
       │ invoker I_invoker 看 4 维状态 s_i 决定          │
       │      CONTINUE（继续生成）/ REASON（触发推理）   │
       └───────────────────────────────────────────────┘
    → 若 REASON（在步 k）：
       long-term condenser C_long 把整段历史 H_{1:k} 压成 M(l)  ← 不解码成图像/文本
       → UMM_u 在隐空间推理，产出 latent thought z
       → translator T_trans 把 [z; m(l); p] 转成控制信号 c
       → shaper S_shaper 把 c 转成 control tokens E_ctrl
       → 注入 UMM_g 的 KV cache，继续生成后续 token
 ```
 
 关键点：**推理（UMM_u）和注入（KV cache）都在隐空间完成**，回路里没有任何"解码成文本/像素再 re-encode"的瓶颈。
 
 ### 3.2 四个轻量模块：关键设计与 motivation
 
 **① Condenser——读出生成状态（解决 perception gap）**
 - **短期 C_short（给 invoker 监控用）**：每 w 步，用 cross-attention（可学 latent query Q∈R^(n_s×d)）把最近 w 个 hidden state 压成 M^(s)∈R^(n_s×d)，再经轻量 FFN 精炼，池化为单一向量 m(s)。只看局部、近期，供"是否该反思"做判断。
 - **长期 C_long（给推理用）**：触发后，用 ==streaming attention== 把任意长的整段历史 H_{1:k} 增量压成 M^(l)∈R^(n_l×d)（按 chunk size c 处理，逐块更新记忆），再池化为 m(l)。给 UMM_u 一个"全局视觉摘要"，避免巨量 state readout。
 - motivation：让理解分支不必把中间图 decode 出来再看，而是直接读连续状态；long-term/short-term 分工对应"全局概览 vs 局部动态"。
 
 **② Reasoning Invoker——学习何时推理（动态触发）**
 - 实现为轻量策略网络（MLP），输入 4 维状态信号：
   - **语义一致性** c = cos(m(s), p)（与 prompt 的对齐度）
   - **预测不确定性** u = 熵(token logits)（模型置信度）
   - **时序变化** Δc = c − c_{i−w}（偏离程度）
   - **稳定性** v = Var(c)（一致性方差）
 - 输出 a_k∈{CONTINUE, REASON}，从 Bernoulli(p_i) 采样。
 - motivation：固定步数注入会在无关紧要处浪费算力、又在关键转折点错过；学到的策略可按难度自适应触发。
 
 **③ Latent Translator——推理结果转成生成可用信号（解决 execution gap 的一半）**
 - 把 latent thought z、长期记忆 m(l)、prompt 嵌入 p 拼接，经 MLP + residual + 门控 g=tanh(Linear(·))：c = c' ⊙ g。
 - motivation：门控==自适应过滤噪声、只保留显著特征==；纳入 m(l) 保证全局一致、纳入 p 保证不偏离用户原意。
 
 **④ Latent Shaper——把控制信号注入 KV cache（解决 execution gap 的另一半）**
 - 把 c 转成 control tokens E_ctrl∈R^(2B×j×d)（B 批大小、j 个 control token、d 隐维），==直接插入 UMM_g 的 KV cache==，修改后续 token 的 attention 而不占预测位置、不改自回归结构。
 - motivation：前人做法是"替换 prompt 嵌入"（破坏性，会丢掉全局目标）；这里是==加性软调制==，保留原 prompt、用推理线索去引导 attention 动态。附录证明与 RoPE 位置编码严格兼容（control token 挂在干预点 k，不挪动后续 token 的位置下标）。
 
 ### 3.3 两阶段训练与实现细节
 
 **Stage I — SFT（训 C_long / T_trans / S_shaper）**
 - 数据：20k 条 midjourney-prompts 文本-图对，图分辨率 384×384。
 - **随机注入策略**：因没有"何时该推理"的监督，训练时从 k∼U[150,450] 随机采样干预点（避开头尾边界效应）。
 - 在 k 处算 E_ctrl 直接注入 KV cache，**单次前向**就能算 k 之后所有 token 的损失——无需物理拼接序列、保持自回归一致性。
 - 损失：标准图像 token 负对数似然（Eq.14），==只用 CE，不需要过程级监督或额外标注==。
 - AdamW，lr=1e-4，batch=64。
 
 **Stage II — RL（训 I_invoker / C_short，冻结 Stage I 模块）**
 - 算法 **GRPO**，group size G=8；每 w=64 token（注：正文 §4.4 写 32，超参表 A.2 写 64，以超参表为准）检查一次。
 - 奖励：CLIP score + HPS-v2.1（权重各 1.0）；advantage 经组内归一化、裁剪 ±5.0。
 - **调用惩罚（Eq.9）**：最大化 E[R(τ) − λ·max(0, p̄(τ) − p̄_ref)]，其中 p̄(τ) 是轨迹平均调用概率、p̄_ref 由组内高奖励样本自适应得出；λ=0.2。==目的：防止退化为"每步都推理"，鼓励只在必要时触发。==
 - lr=1e-4，entropy coef=0.001。8×H200。
 
 ### 关键公式速览
 
 - 监控记忆：M^(s) = C_short(h_{i−w},…,h_i)，M^(s)∈R^(n_s×d)（Eq.3）
 - 触发决策：π_θ(a_k|s_i) = σ(I_invoker(s_i))，a_k∈{CONTINUE, REASON}（Eq.4/8）
 - 控制信号：c = T_trans([z; m(l); p])，c = MLP(·) ⊙ tanh(Linear(·))（Eq.5/11）
 - KV 注入：E_ctrl = S_shaper(c)，KV_new = Update(KV_old, E_ctrl)（Eq.6/12）
 - RL 目标（带调用惩罚）：max_θ E_{τ∼π_θ}[R(τ) − λ·max(0, p̄(τ) − p̄_ref)]（Eq.9）
 - SFT 损失：L_SFT = −Σ log p_θ(x_t | x_{<t}, T, 1_{t>k}·E_ctrl)（Eq.14，只在 k 之后生效）
 - GRPO 梯度：∇J_θ = (1/G)Σ_j Σ_t [(R(τ_j)−R̄)/σ_R] · ∇log π_θ(a_{t,j}|s_{t,j})（Eq.15）
 
 ---
 
 ## 4. 实验
 
 ### 4.1 基准与设置
 
 - **五个基准**：GenEval（通用）、T2I-CompBench / T2I-CompBench++（组合性）、WISE（世界知识/抽象）、IPV-Txt（反直觉物理，取图文子集，用 IPF 指标 + GPT-4o 判分）。
 - **十个基线**分三类：仅生成（Vanilla/SFT/GRPO）、reason-before/after（Self-CoT、T2I-R1、TIR、T2I-Copilot、MILR）、reason-while-generating（TwiG-ZS/TwiG-RL）。
 - 注意：TwiG-RL 因官方代码/数据未公开，GenEval 列为 "——"（空），T2I-CompBench(++) 直接引原论文数字。
 
 ### 4.2 主结果（Table 1 / Table 3）
 
 **GenEval + T2I-CompBench（Table 1，数值为准确率/得分 ↑）**
 
 | Method | GenEval↑ | T2I-CompBench Overall↑ |
 |---|---|---|
 | Vanilla (Janus-Pro) | 0.80 | 39.21 |
 | GRPO | 0.82 | 41.61 |
 | T2I-R1 | 0.79 | 52.81 |
 | MILR | 0.95 | 53.25 |
 | TwiG-ZS | 0.86 | 46.75 |
 | TwiG-RL | —— | 56.24 |
 | **LatentMorph** | **0.96** | **64.53** |
 
 关键数据：
 - 相对基座 Janus-Pro：==GenEval +0.16（+16%）、T2I-CompBench +25.3%==。
 - T2I-CompBench 的 Non-Spatial 超 TwiG-RL 7.28%；Shape/Texture 维度拉得很开（69.46 / 79.89，而 TwiG-RL 仅 61.28 / 73.19）。
 - T2I-CompBench++（Table 3）：LatentMorph 在 3D-Spatial（47.00 vs 38.87）、Numeracy（62.33 vs 61.93）、Complex（63.60 vs 54.45）全面领先 TwiG-RL。
 
 ### 4.3 消融/对比实验
 
 **RQ2 — 潜在推理对抽象语义的捕获（Figure 5）**：引入关键对照 **LatentMorph w/o latent**（把 z 强行 decode→re-encode 再注入）。在 WISE / IPV-Txt 上呈现 Vanilla < w/o latent < LatentMorph 的层级；w/o latent 因"解码成文本"信息损失而掉点。作者用 differential heatmap 说明 LatentMorph 在"细微纹理/光照"这类==难以言传==的区域激活更强。
 - abstract claim：WISE / IPV-Txt 上超显式范式（如 TwiG）==15.6% / 11.3%==（注意：这两项是图示结果，正文未给精确数字）。
 
 **RQ3 — 效率（Figure 6 Left）**：==推理时间↓44.3%、token↓51.0%==。MILR 需多轮完整生成做 latent search、TwiG 要频繁解码中间图+冗长文本思考；LatentMorph 是单遍流式。即便 w/o latent 变体也比固定步数基线（TwiG-ZS）更省，侧面验证自适应 invoker 的价值。
 
 **RQ4 — 触发时机的认知对齐（Figure 6 Middle/Right）**：调用频率随难度正相关（GenEval 平均 1.14 次，WISE 1.60 次）；user study（10 名评估者、20 个复杂 prompt、每 64 token 盲评"是否需要暂停反思"）给出 ==71.8% 与人类多数票对齐==。
 
 **附录消融（均以 T2I-CompBench Overall↑ 计）**
 - **调用策略（Table 4）**：自适应 64.53 ≫ random p=0.7 的 59.93 ≫ fixed(1/2) 的 58.28–58.85。"何时推理"和"如何推理"一样关键。
 - **检查窗口 w（Table 5）**：w=32 噪声大（61.69）、w=64 最优（64.53）、w=128 滞后（62.53）。
 - **状态信号（Table 6）**：去掉 c 掉到 61.49、去掉 u 掉到 61.93（最关键），Δc/v 影响较小。
 - **控制信号组成（Table 7）**：w/o m(l) → 62.40，w/o p → 62.34，二者都不可少。
 - **注入方式（Table 8）**：w/o S_shaper（直接替换 prompt）→ 61.25，验证"加性软调制"优于"硬改 prompt"。
 
 ### 4.4 图表解读
 
 - **Figure 2（框架图）**：上半为生成主流；中部"动态监控"（short-term condenser → invoker）；下半"潜在推理"（long-term condenser → UMM_u → translator → shaper → 注入 KV cache）。核心信息：==读写都在隐空间，回路无显式解码==。
 - **Figure 3（case study）**：蓝星标注自适应触发点，恰好落在关键语义转折处（如物体出现、计数变化），并能修正 baseline 的物体遗漏/计数错误。
 - **Figure 5（Right，差分热图）**：直观证明"解码成文本"丢掉的正是细微纹理/光照这类非语言化信息，是 w/o latent 掉点的根因。
 
 ---
 
 ## 5. 局限与未来方向
 
 ### 作者自承的不足
 
 1. **固定干预/记忆容量**：control token 数 j、记忆长度 n_s/n_l 都是固定超参；未支持按任务复杂度动态调整的"可变尺寸 latent 块"。
 2. **触发仅基于启发式状态信号**：invoker 依赖 c/u/Δc/v 四个手工信号，而非端到端学到的状态表示。
 3. **安全继承自基座**：作为后训练，LatentMorph 继承 Janus-Pro 的全部护栏与偏见，不引入新预训练数据，高保真生成也有被滥用于 deepfake 的风险（Impact Statement 中坦承）。
 
 ### 作为专家，我认为还有这些盲点
 
 - **RL 奖励用 CLIP+HPS 外部奖励模型**：这意味着"何时推理/如何修正"被对齐到奖励模型偏好，而非真正的生成正确性。==GenEval/T2I-CompBench 本身也处在 reward-hacking 的风险区==——高 CLIP/HPS 不必然等于语义正确，尤其 Numeracy 这类强结构任务。
 - **model-agnostic 缺乏实证**：附录 A.3 用注意力公式论证可适配任意带 KV cache 的自回归生成器（含 external-loop），但==全程只在 Janus-Pro 一个 backbone 上做实验==，没有第二个生成器（如 LlamaGen）或 external-loop 的实测对照。
 - **TwiG-RL 比较不完全公平**：T2I-CompBench(++) 直接引原论文数字、GenEval 列为空，且 TwiG 训练数据为私有；"全面领先"的结论在未复现同条件时需打折。
 - **关键对照 w/o latent 只在 figure 呈现**：验证核心 claim（"解码成文本会丢信息"）的 ==w/o latent 变体没有进正文表格==，无法读到精确数值与方差。
 - **user study 样本偏小**：71.8% 认知对齐基于 10 名评估者、20 个 prompt，而"此时该不该暂停反思"本就是高度主观判断；统计显著性存疑。
 - **WISE/IPV-Txt 用图示而非表格**：核心卖点（超 TwiG 15.6%/11.3%）只以柱状图给出，==读不到绝对值与置信区间==，难独立核验。
 - **"潜在思考"仍是黑箱**：z 到底编码了什么、是否可解释、与人类"想象"是否同构，论文未给探针/可视化（只给了 attention 差分热图），这与 LanteRn 等同类工作反思的"latent 可解释性"痛点一致。
 - **正文 §4.4 与超参表的检查间隔不一致**（32 vs 64）：小矛盾，但影响可复现性。
 
 ### 对它的启发（可延伸的实验思路）
 
 - 给 latent thought z 加一个==轻量 probing head== 投影到可解释概念空间，回答"潜在思考到底在想什么"（直击作者自承的黑箱痛点）。
 - 把 invoker 的手工 4 维状态换成==端到端学到的状态嵌入==，或用 dynamic-K（可变干预次数/记忆长度）替代固定 j/n，按任务难度自适应容量。
 - 在第二个自回归生成器（如 LlamaGen）与 external-loop 设置上实测，真正兑现 model-agnostic 的 claim。
 - 参考 CoLVR 的角度扰动负样本思路，在 SFT 阶段对 z 加对比约束，缓解关系型/计数任务的退化。
 - 把 reward 从 CLIP/HPS 换成更强的语义/计数专用判别器，评估是否存在 reward hacking。
