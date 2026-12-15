# KL 散度（Kullback–Leibler Divergence）

> 整理日期：2026-07-20
> KL 散度，又称**相对熵（Relative Entropy）**，用于衡量**同一随机变量的两个概率分布**之间的差异。它是信息论与机器学习（变分推断、VAE、知识蒸馏、强化学习等）的核心工具。
> 相关笔记：[[交叉熵]]

---

## 一、直觉理解

KL 散度回答这样一个问题：**如果我们用分布 $q$（近似/预测）去编码来自真实分布 $p$ 的数据，会比用 $p$ 自身的最优编码"多付出"多少平均编码长度？**

- 用 $p$ 的最优编码 → 平均长度 = 信息熵 $H(p)$；
- 用 $q$ 的编码去表示 $p$ → 平均长度 = 交叉熵 $H(p,q)$；
- 多出来的"冗余"就是 KL 散度。

所以 KL 散度 = **编码代价的"惩罚"**，刻画 $q$ 偏离 $p$ 的程度。差异越大，KL 越大；完全相同则为 0。

---

## 二、数学定义

### 2.1 离散形式

设 $p(x), q(x)$ 是离散随机变量 $X$ 的两个概率分布，$p$ 对 $q$ 的 KL 散度定义为：

$$
D_{KL}(p \parallel q) = \sum_{x} p(x) \log \frac{p(x)}{q(x)}
$$

等价的两种写法：

$$
D_{KL}(p \parallel q) = \mathbb{E}_{x \sim p}\!\left[\log \frac{p(x)}{q(x)}\right] = \mathbb{E}_{x \sim p}\big[\log p(x) - \log q(x)\big]
$$

### 2.2 连续形式（微分 KL 散度）

$$
D_{KL}(p \parallel q) = \int p(x) \log \frac{p(x)}{q(x)}\, dx
$$

> ⚠️ 要求 $q$ 相对于 $p$ **绝对连续**（即只要 $p(x)>0$ 就必须有 $q(x)>0$）。若存在某点 $p(x)>0$ 而 $q(x)=0$，则 $D_{KL}(p\|q) = +\infty$。

> 对数的底：取 2 时单位是 bit；取 $e$（机器学习默认）时单位是 nat。

---

## 三、数学性质

### 3.1 非负性（Gibbs 不等式）

$$
\boxed{\;D_{KL}(p \parallel q) \geq 0\;}\quad\text{且}\quad D_{KL}(p \parallel q) = 0 \iff p = q
$$

**证明（用 Jensen 不等式）：** 由于 $\log$ 是**凹函数**（concave），由 Jensen 不等式（凹函数：$f(\mathbb{E}[X]) \geq \mathbb{E}[f(X)]$）：

$$
\begin{aligned}
-D_{KL}(p \parallel q) &= \int p(x)\log\frac{q(x)}{p(x)}\, dx = \mathbb{E}_{p}\!\left[\log\frac{q(x)}{p(x)}\right] \\
&\leq \log\mathbb{E}_{p}\!\left[\frac{q(x)}{p(x)}\right] = \log\int p(x)\frac{q(x)}{p(x)}\, dx = \log\int q(x)\, dx = \log 1 = 0
\end{aligned}
$$

故 $-D_{KL} \leq 0$，即 $D_{KL} \geq 0$。等号成立当且仅当 $\frac{q(x)}{p(x)}$ 为常数，结合都归一化可得 $p = q$。

### 3.2 非对称性（这是 KL 最关键的特点）

$$
D_{KL}(p \parallel q) \neq D_{KL}(q \parallel p)
$$

正因为不对称，**$p$ 与 $q$ 的位置不能随意对调**——这也引出了"前向 KL"与"反向 KL"两种截然不同的优化行为（见第五节）。

### 3.3 不是真正的距离度量

KL 散度常被俗称为"距离"，但不满足度量（metric）的三个条件：

| 性质 | 是否满足 |
|------|----------|
| 非负性 $D\geq 0$ | ✅ |
| 对称性 $D(p\|q)=D(q\|p)$ | ❌ |
| 三角不等式 $D(p\|r)\leq D(p\|q)+D(q\|r)$ | ❌ |

> 若想用对称的、真正的度量，可用 [[#八、其他散度（对比）|JS 散度]]。

### 3.4 不变性 / 可加性

- 在**一一可微变换**下，KL 散度具有不变性（这是它相对熵的统计学解释）；
- 对**独立**分布的乘积，KL 可加：$D_{KL}(p_1 p_2 \| q_1 q_2) = D_{KL}(p_1\|q_1) + D_{KL}(p_2\|q_2)$。

---

## 四、与熵、交叉熵、最大似然的关系

### 4.1 三者关系（回顾）

$$
\boxed{\;H(p,q) = H(p) + D_{KL}(p \parallel q)\;}
$$

- 因为训练数据分布 $p$ 固定，$H(p)$ 是常数；
- 所以 **最小化交叉熵 ⟺ 最小化 KL 散度**。

详见 [[交叉熵]] 第五节。

### 4.2 与最大似然估计（MLE）等价

对参数模型 $q_\theta$，最大化对数似然等价于最小化 $D_{KL}(p_{data} \parallel q_\theta)$：

$$
\theta^* = \arg\max_\theta \mathbb{E}_{x\sim p}\big[\log q_\theta(x)\big] = \arg\min_\theta D_{KL}(p \parallel q_\theta)
$$

> **MLE 的本质 = 让模型分布逼近数据分布 = 最小化 KL 散度。** 这是一条贯穿统计学习的信息论主线。

---

## 五、前向 KL vs 反向 KL（重点）

由于 KL 不对称，把真实/目标分布 $p$ 放在前面还是后面，优化行为完全不同。

### 5.1 两种形式

| | 前向 KL（Forward KL） | 反向 KL（Reverse KL） |
|---|---|---|
| 公式 | $D_{KL}(p \parallel q)$ | $D_{KL}(q \parallel p)$ |
| 谁固定 | $p$ 在期望下（真实分布） | $q$ 在期望下（近似分布） |
| 别名 | **mass-covering / mean-seeking / mode-covering** | **mode-seeking / zero-forcing** |
| 行为 | 尽量覆盖 $p$ 的所有高概率区域，$q$ 倾向"摊开" | 倾向锁定 $p$ 的某个峰，忽略其他峰 |

### 5.2 为什么行为不同（零避免 vs 零强制）

**前向 KL $D_{KL}(p\|q)$ —— 零避免（zero-avoiding）：**
- 当 $p(x)>0$ 而 $q(x)\to 0$ 时，$p(x)\log\frac{p(x)}{q(x)}\to +\infty$；
- 为了避免无穷大，$q$ 必须**覆盖 $p$ 所有非零区域**；
- 结果：$q$ 覆盖所有峰，但可能不够尖锐、出现"假峰"。

**反向 KL $D_{KL}(q\|p)$ —— 零强制（zero-forcing）：**
- 当 $q(x)>0$ 而 $p(x)\to 0$ 时，$q(x)\log\frac{q(x)}{p(x)}\to +\infty$；
- 为了避免无穷大，$q$ 必须**避开 $p$ 的低概率区域**；
- 结果：$q$ 只敢呆在 $p$ 概率高的地方，倾向于锁定一个峰。

### 5.3 直觉总结

- **前向 KL：宁可错杀，不可放过** → 覆盖全部模式（mean-seeking）；
- **反向 KL：宁可放过，不可错杀** → 锁定单一模式（mode-seeking）。

### 5.4 应用中的选择

| 场景 | 常用 | 原因 |
|------|------|------|
| **标准 ELBO / 变分推断 / VAE** | 反向 KL $D_{KL}(q\|p)$ | 后验 $p(z\|x)$ 难算，用 $q$ 近似，且 mode-seeking 更可行 |
| **GANs**（隐式） | 前向 KL 的对偶 / JS 散度 | 对称、有限，训练更稳 |
| **传统知识蒸馏** | 前向 KL $D_{KL}(p_{teacher}\|q_{student})$ | 让学生覆盖老师的全部知识 |
| **部分 LLM 蒸馏** | 反向 KL | 学生只需学到关键模式，避免过度模仿老师长尾 |

> 🔑 **VAE 用反向 KL 的根本原因**：真实后验 $p(z\|x)$ 不可解析，无法放在期望下求值；只能用可解析的 $q(z\|x)$ 放在期望下。

---

## 六、与 ELBO 的联系（VAE 的核心）

变分推断中，我们想逼近真实后验 $p(z\|x)$，但它难算。引入近似后验 $q(z\|x)$，有恒等式：

$$
\log p(x) = \underbrace{\mathbb{E}_{q}\big[\log p(x,z) - \log q(z\|x)\big]}_{\text{ELBO}} + \underbrace{D_{KL}\big(q(z\|x) \,\|\, p(z\|x)\big)}_{\geq 0}
$$

即：

$$
\log p(x) = \text{ELBO} + D_{KL}\big(q \,\|\, p(z\|x)\big)
$$

- 因为 $\log p(x)$（证据）对固定的 $x$ 是常数，**最大化 ELBO ⟺ 最小化 $D_{KL}(q\|p(z\|x))$**；
- ELBO 因此得名 "Evidence Lower BOund"（证据下界）；
- VAE 的损失 = **重建项（似然） − KL 正则项**，其中 KL 项 $D_{KL}(q(z\|x)\|p(z))$ 让编码器输出的后验贴近先验（通常为标准正态）。

---

## 七、应用场景汇总

| 领域 | 用法 |
|------|------|
| **最大似然 / 分类** | 最小化 $D_{KL}(p_{data}\|q_\theta)$，等价于交叉熵，详见 [[交叉熵]] |
| **变分推断 / VAE** | 最小化 $D_{KL}(q\|p)$，等价于最大化 ELBO |
| **知识蒸馏** | $\min D_{KL}(p_{teacher}\|q_{student})$（前向），让软标签分布逼近老师；LLM 蒸馏中也有用反向 KL 的研究 |
| **强化学习** | 策略约束项 $D_{KL}(\pi_{old}\|\pi_{new})$，如 TRPO / PPO，限制新策略别偏离旧策略太远 |
| **分布漂移监测** | 监控线上数据分布与训练分布的 KL，检测 data drift |
| **独立成分分析 / 信息瓶颈** | 作为信息论约束 |

---

## 八、其他散度（对比）

### 8.1 JS 散度（Jensen–Shannon）

为了解决 KL 不对称、$q=0$ 时爆炸的问题，定义 JS 散度：

$$
D_{JS}(p \| q) = \tfrac{1}{2}D_{KL}\!\left(p \,\|\, \tfrac{p+q}{2}\right) + \tfrac{1}{2}D_{KL}\!\left(q \,\|\, \tfrac{p+q}{2}\right)
$$

| 性质 | KL 散度 | JS 散度 |
|------|---------|---------|
| 对称性 | ❌ 不对称 | ✅ 对称 |
| 是否度量 | 不是 | ✅ 是（满足三角不等式） |
| 取值范围 | $[0, +\infty)$，可无穷 | $[0, \log 2]$，恒有限 |
| $q=0$ 处理 | 爆炸为 $+\infty$ | 通过混合分布优雅处理 |
| 典型用途 | 变分推断、VAE、MLE | **GAN**（原版 GAN 目标即与 JS 相关）、分布比较、模型监测 |

> JS 是两个 KL 的对称平均，可以理解为"对称版、有界版"的 KL。

### 8.2 为什么 GAN 用 JS 而非 KL？

当生成器分布与真实分布支撑集不重叠时，KL 会爆炸、梯度消失，无法训练；JS 在此情况下取常数，配合对抗训练能提供更有意义的梯度信号（这也是原始 GAN 选择 min-max 目标的动机之一）。

---

## 九、数值计算与代码实现

### 9.1 两个坑

1. **$q(x)=0$ 而 $p(x)>0$**：$\log(p/0)\to\infty$。实践中常加 $\epsilon$ 平滑：$q \leftarrow q + \epsilon$；
2. **数值稳定性**：直接用 $\log\frac{p}{q}$ 不如用 $\log p - \log q$（或在对数域计算），可借助 `log_softmax` 输出。

### 9.2 PyTorch / NumPy 示例

```python
import torch
import torch.nn.functional as F

# 两个离散分布（已归一化）
p = torch.tensor([0.1, 0.4, 0.5])
q = torch.tensor([0.3, 0.3, 0.4])

# 方法1：直接按定义
kl_pq = (p * (p.log() - q.log())).sum()         # D_KL(p || q)
kl_qp = (q * (q.log() - p.log())).sum()         # D_KL(q || p)，注意不相等！

# 方法2：用 F.kl_div（要求 input 是 log 概率，即 log(q)）
# F.kl_div(input, target) 计算 sum( target * (log(target) - input) ) = D_KL(target || q)
kl_pq = F.kl_div(q.log(), p, reduction='sum')   # D_KL(p || q)
```

> ⚠️ PyTorch 的 `F.kl_div(input, target)` 计算的是 $D_{KL}(\text{target} \| \exp(\text{input}))$，**input 必须传 log 概率**，target 传原始概率。参数顺序很容易搞反，务必对照公式验证。

### 9.3 两个高斯分布的 KL（解析解）

VAE 中常用：$q = \mathcal{N}(\mu_1,\sigma_1^2)$，$p = \mathcal{N}(\mu_2,\sigma_2^2)$，则

$$
D_{KL}(q \| p) = \log\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1-\mu_2)^2}{2\sigma_2^2} - \frac{1}{2}
$$

当 $p=\mathcal{N}(0,1)$ 时简化为：

$$
D_{KL}\big(\mathcal{N}(\mu,\sigma^2) \,\|\, \mathcal{N}(0,1)\big) = \tfrac{1}{2}\big(\mu^2 + \sigma^2 - 1 - \log\sigma^2\big)
$$

这正是 VAE 编码器输出 $(\mu, \sigma)$ 后常用的 KL 正则项。

---

## 十、总结

1. **定义**：$D_{KL}(p\|q) = \sum p\log\frac{p}{q}$，度量 $q$ 偏离 $p$ 的"信息冗余"；
2. **性质**：非负（$=0 \iff p=q$，由 Jensen/Gibbs 不等式证明）、**不对称**、非真正度量；
3. **关系**：$H(p,q)=H(p)+D_{KL}(p\|q)$；最小化 KL ⟺ 最小化交叉熵 ⟺ 最大似然；
4. **前向 vs 反向**：前向 KL = mass-covering/mean-seeking（零避免）；反向 KL = mode-seeking（零强制）。**位置不同，优化行为相反**；
5. **VAE** 用反向 KL，**最大化 ELBO ⟺ 最小化 $D_{KL}(q\|p)$**；
6. **KL 的不足**：不对称、可爆炸 → 用 **JS 散度**（对称、有界、真度量）补救，GAN 即基于此；
7. **工程**：注意 $q=0$ 平滑、对数域计算，以及框架 API 的参数顺序。

---

## 参考资料

- [Kullback–Leibler divergence — Wikipedia](https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence)
- [The KL Divergence: From Information to Density Estimation — Gregory Gundersen](https://gregorygundersen.com/blog/2019/01/22/kld/)
- [Proof of nonnegativity of KL divergence using Jensen's inequality](https://math.stackexchange.com/questions/2031062/proof-of-nonnegativity-of-kl-divergence-using-jensens-inequality) — Math Stack Exchange
- [KL Divergence Demystified — Naoki Shibuya (Medium)](https://naokishibuya.medium.com/demystifying-kl-divergence-7ebe4317ee68)
- [深度讲解两种 KL 散度：Forward 与 Reverse](https://qingkeai.online/archives/Forward-KL%2BReverse-KL)
- [关于正反 KL 散度](https://zhuanlan.zhihu.com/p/1996277720846471471) — 知乎
- [LLM 知识蒸馏中 KL 散度的优化理论探究](https://zhuanlan.zhihu.com/p/690748958) — 知乎
- [Delving into KL Divergence and ELBO — Raghib Noor (Medium)](https://medium.com/@noor.raghib.12/understanding-kl-divergence-elbo-and-variational-autoencoders-vaes-8c42bcf3f255)
- [Evidence, KL-Divergence, and ELBO — Massimiliano Patacchiola](https://mpatacchiola.github.io/blog/2021/01/25/intro-variational-inference.html)
- [KL Divergence and Jensen–Shannon Divergence — Yongchao Huang](https://yongchaohuang.github.io/2020-07-08-kl-divergence/)
- [Jensen Shannon Divergence: Intuition and Practical Use — Arize](https://arize.com/blog-course/jensen-shannon-divergence/)
- [相对熵 — 维基百科](https://zh.wikipedia.org/zh-cn/%E7%9B%B8%E5%AF%B9%E7%86%B5)
