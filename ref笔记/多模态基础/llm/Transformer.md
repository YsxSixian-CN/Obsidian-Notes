# Transformer模型详解（图解最完整版）

> 建议大家看一下李宏毅老师讲解的Transformer，非常简单易懂（个人觉得史上最强transformer讲解）：
> https://www.youtube.com/watch?v=ugWDIIOHtPA&list=PLJV_el3uVTsOK_ZK5L0Iv_EQoL1JefRL4&index=60

## 目录

1. [前言](#前言)
2. [Transformer 整体结构](#1-transformer-整体结构)
3. [Transformer 的输入](#2-transformer-的输入)
   - [2.1 单词 Embedding](#21-单词-embedding)
   - [2.2 位置 Embedding](#22-位置-embedding)
4. [Self-Attention（自注意力机制）](#3-self-attention自注意力机制)
   - [3.1 Self-Attention 结构](#31-self-attention-结构)
   - [3.2 Q, K, V 的计算](#32-q-k-v-的计算)
   - [3.3 Self-Attention 的输出](#33-self-attention-的输出)
   - [3.4 Multi-Head Attention](#34-multi-head-attention)
5. [Encoder 结构](#4-encoder-结构)
   - [4.1 Add & Norm](#41-add--norm)
   - [4.2 Feed Forward](#42-feed-forward)
   - [4.3 组成 Encoder](#43-组成-encoder)
6. [Decoder 结构](#5-decoder-结构)
   - [5.1 第一个 Multi-Head Attention](#51-第一个-multi-head-attention)
   - [5.2 第二个 Multi-Head Attention](#52-第二个-multi-head-attention)
   - [5.3 Softmax 预测输出单词](#53-softmax-预测输出单词)
7. [Transformer 总结](#6-transformer-总结)

---

## 前言

Transformer由论文《Attention is All You Need》提出，现在是谷歌云TPU推荐的参考模型。论文相关的Tensorflow的代码可以从GitHub获取，其作为Tensor2Tensor包的一部分。哈佛的NLP团队也实现了一个基于PyTorch的版本，并注释该论文。

在本文中，我们将试图把模型简化一点，并逐一介绍里面的核心概念，希望让普通读者也能轻易理解。

> **论文来源**: Attention is All You Need
> **原始论文链接**: https://arxiv.org/abs/1706.03762

---

## 1. Transformer 整体结构

首先介绍 Transformer 的整体结构，下图是 Transformer 用于中英文翻译的整体结构：

![Transformer 的整体结构](assets/images/01-transformer-architecture.webp)

*图1：Transformer 的整体结构，左图Encoder和右图Decoder*

### Transformer 的核心组成部分

可以看到 **Transformer 由 Encoder 和 Decoder 两个部分组成**，Encoder 和 Decoder 都包含 6 个 block。

### Transformer 的工作流程

Transformer 的工作流程大体如下：

#### **第一步**：获取输入句子的每一个单词的表示向量 X，X由单词的 Embedding（Embedding就是从原始数据提取出来的Feature） 和单词位置的 Embedding 相加得到。

![Transformer 的输入表示](assets/images/02-transformer-input-representation.jpg)

*图2：Transformer 的输入表示*

#### **第二步**：将得到的单词表示向量矩阵 (如上图所示，每一行是一个单词的表示 x) 传入 Encoder 中，经过 6 个 Encoder block 后可以得到句子所有单词的编码信息矩阵 C，如下图。单词向量矩阵用 X_{n×d} 表示，n 是句子中单词个数，d 是表示向量的维度 (论文中 d=512)。每一个 Encoder block 输出的矩阵维度与输入完全一致。

![Transformer Encoder 编码句子信息](assets/images/03-transformer-encoder-encoding.webp)

*图3：Transformer Encoder 编码句子信息*

#### **第三步**：将 Encoder 输出的编码信息矩阵 C 传递到 Decoder 中，Decoder 依次会根据当前翻译过的单词 1~ i 翻译下一个单词 i+1，如下图所示。在使用的过程中，翻译到单词 i+1 的时候需要通过 **Mask (掩盖)** 操作遮盖住 i+1 之后的单词。

![Transofrmer Decoder 预测](assets/images/04-transformer-decoder-prediction.webp)

*图4：Transofrmer Decoder 预测*

上图 Decoder 接收了 Encoder 的编码矩阵 C，然后首先输入一个翻译开始符 "< Begin >"，预测第一个单词 "I"；然后输入翻译开始符 "< Begin >" 和单词 "I"，预测单词 "have"，以此类推。

这是 Transformer 使用时候的大致流程，接下来是里面各个部分的细节。

## 2. Transformer 的输入

Transformer 中单词的输入表示 x 由**单词 Embedding** 和**位置 Embedding** （Positional Encoding）相加得到。

![Transformer 的输入表示](assets/images/05-transformer-input-embedding.webp)

*图5：Transformer 的输入表示*

### 2.1 单词 Embedding

单词的 Embedding 有很多种方式可以获取，例如可以采用：
- **Word2Vec**：通过词上下文预测的神经网络模型
- **Glove**：基于全局词共现统计的词向量
- **FastText**：考虑子词信息的词向量
- 或者在 Transformer 中训练得到

### 2.2 位置 Embedding

Transformer 中除了单词的 Embedding，还需要使用位置 Embedding 表示单词出现在句子中的位置。

#### 为什么需要位置 Embedding？

**因为 Transformer 不采用 RNN 的结构，而是使用全局信息，不能利用单词的顺序信息，而这部分信息对于 NLP 来说非常重要。** 所以 Transformer 中使用位置 Embedding 保存单词在序列中的相对或绝对位置。

#### 位置 Embedding 的表示

位置 Embedding 用 **PE** 表示，**PE** 的维度与单词 Embedding 是一样的。PE 可以通过训练得到，也可以使用某种公式计算得到。在 Transformer 中采用了后者，计算公式如下：

![位置 Embedding 计算公式](assets/images/06-positional-encoding-formula.webp)

*图6：位置 Embedding 计算公式*

#### 公式说明

其中：
- **pos** 表示单词在句子中的位置
- **d** 表示 PE 的维度 (与词 Embedding 一样)
- **2i** 表示偶数的维度
- **2i+1** 表示奇数维度 (即 2i≤d, 2i+1≤d)

#### 使用公式计算 PE 的好处

使用这种公式计算 PE 有以下的好处：

1. **泛化能力**：使 PE 能够适应比训练集里面所有句子更长的句子，假设训练集里面最长的句子是有 20 个单词，突然来了一个长度为 21 的句子，则使用公式计算的方法可以计算出第 21 位的 Embedding。

2. **相对位置计算**：可以让模型容易地计算出相对位置，对于固定长度的间距 k，**PE(pos+k)** 可以用 **PE(pos)** 计算得到。因为：
   - Sin(A+B) = Sin(A)Cos(B) + Cos(A)Sin(B)
   - Cos(A+B) = Cos(A)Cos(B) - Sin(A)Sin(B)

#### 输入向量的最终组成

将单词的词 Embedding 和位置 Embedding 相加，就可以得到单词的表示向量 **x**，**x** 就是 Transformer 的输入。

---

## 3. Self-Attention（自注意力机制）

![Transformer Encoder 和 Decoder](assets/images/07-transformer-encoder-decoder.webp)

*图7：Transformer Encoder 和 Decoder*

上图是论文中 Transformer 的内部结构图，左侧为 Encoder block，右侧为 Decoder block。红色圈中的部分为 **Multi-Head Attention**，是由多个 **Self-Attention** 组成的，可以看到 Encoder block 包含一个 Multi-Head Attention，而 Decoder block 包含两个 Multi-Head Attention (其中有一个用到 Masked)。

Multi-Head Attention 上方还包括一个 **Add & Norm** 层：
- **Add** 表示残差连接 (Residual Connection) 用于防止网络退化
- **Norm** 表示 Layer Normalization，用于对每一层的激活值进行归一化

因为 **Self-Attention** 是 Transformer 的重点，所以我们重点关注 Multi-Head Attention 以及 Self-Attention，首先详细了解一下 Self-Attention 的内部逻辑。

### 3.1 Self-Attention 结构

![Self-Attention 结构](assets/images/08-self-attention-structure.webp)

*图8：Self-Attention 结构*

上图是 Self-Attention 的结构，在计算的时候需要用到矩阵：
- **Q (Query - 查询)**
- **K (Key - 键值)**
- **V (Value - 值)**

在实际中，Self-Attention 接收的是输入(单词的表示向量x组成的矩阵X) 或者上一个 Encoder block 的输出。而**Q, K, V** 正是通过 Self-Attention 的输入进行线性变换得到的。

### 3.2 Q, K, V 的计算

Self-Attention 的输入用矩阵 X 进行表示，则可以使用线性变换矩阵 **W_Q, W_K, W_V** 计算得到 **Q, K, V**。计算如下图所示，**注意 X, Q, K, V 的每一行都表示一个单词。**

![Q, K, V 的计算](assets/images/09-qkv-calculation.webp)

*图9：Q, K, V 的计算*

#### Q, K, V 的计算公式

```
Q = X × W_Q
K = X × W_K
V = X × W_V
```

其中 W_Q, W_K, W_V 是可学习的权重矩阵。

### 3.3 Self-Attention 的输出

得到矩阵 Q, K, V 之后就可以计算出 Self-Attention 的输出了，计算的公式如下：

![Self-Attention 的输出](assets/images/10-self-attention-output.webp)

*图10：Self-Attention 的输出公式*

#### Self-Attention 计算步骤详解

**第一步**：计算矩阵 **Q** 和 **K** 每一行向量的内积

公式中计算矩阵**Q**和**K**每一行向量的内积，为了防止内积过大，因此除以 d_k 的平方根。

**Q**乘以**K**的转置后，得到的矩阵行列数都为 n，n 为句子单词数，这个矩阵可以表示单词之间的 attention 强度。

下图为**Q**乘以 **K^T** ，1234 表示的是句子中的单词。

![Q乘以K的转置的计算](assets/images/11-qkt-matrix.webp)

*图11：Q乘以K的转置的计算*

**第二步**：使用 Softmax 计算 attention 系数

得到 **Q K^T** 之后，使用 Softmax 计算每一个单词对于其他单词的 attention 系数，公式中的 Softmax 是对矩阵的每一行进行 Softmax，即每一行的和都变为 1。

![对矩阵的每一行进行 Softmax](https://pic1.zhimg.com/80/v2-96a3716cf7f112f7beabafb59e84f418_720w.webp)

*图12：对矩阵的每一行进行 Softmax*

**第三步**：计算最终输出

得到 Softmax 矩阵之后可以和 **V** 相乘，得到最终的输出 **Z**。

![Self-Attention 输出](assets/images/13-self-attention-z.webp)

*图13：Self-Attention 输出*

上图中 Softmax 矩阵的第 1 行表示单词 1 与其他所有单词的 attention 系数，最终单词 1 的输出 Z_1 等于所有单词 i 的值根据 attention 系数的比例加在一起得到，如下图所示：

![Zi 的计算方法](assets/images/14-zi-calculation.webp)

*图14：Zi 的计算方法*

### 3.4 Multi-Head Attention

在上一步，我们已经知道怎么通过 Self-Attention 计算得到输出矩阵 Z，而 Multi-Head Attention 是由多个 Self-Attention 组合形成的，下图是论文中 Multi-Head Attention 的结构图。

![Multi-Head Attention](assets/images/15-multi-head-attention.webp)

*图15：Multi-Head Attention*

#### Multi-Head Attention 的工作原理

从上图可以看到 Multi-Head Attention 包含多个 Self-Attention 层，首先将输入**X**分别传递到 h 个不同的 Self-Attention 中，计算得到 h 个输出矩阵**Z**。下图是 h=8 时候的情况，此时会得到 8 个输出矩阵**Z**。

![多个 Self-Attention](https://pic1.zhimg.com/80/v2-6bdaf739fd6b827b2087b4e151c560f4_720w.webp)

*图16：多个 Self-Attention*

得到 8 个输出矩阵 Z_1 到 Z_8 之后，Multi-Head Attention 将它们拼接在一起 **(Concat)**，然后传入一个 **Linear** 层，得到 Multi-Head Attention 最终的输出**Z**。

![Multi-Head Attention 的输出](assets/images/17-multi-head-output.webp)

*图17：Multi-Head Attention 的输出*

可以看到 Multi-Head Attention 输出的矩阵**Z**与其输入的矩阵**X**的维度是一样的。

#### Multi-Head Attention 的优势

Multi-Head Attention 的优势在于：
1. **多角度关注**：不同的头可以关注不同位置的信息
2. **丰富的表示**：能够捕获单词之间多种维度上的相关系数 attention score
3. **并行计算**：多个头可以并行计算，提高效率

---

## 4. Encoder 结构

![Transformer Encoder block](assets/images/18-encoder-block.webp)

*图18：Transformer Encoder block*

上图红色部分是 Transformer 的 Encoder block 结构，可以看到是由 Multi-Head Attention, **Add & Norm, Feed Forward, Add & Norm** 组成的。刚刚已经了解了 Multi-Head Attention 的计算过程，现在了解一下 Add & Norm 和 Feed Forward 部分。

### 4.1 Add & Norm

Add & Norm 层由 Add 和 Norm 两部分组成，其计算公式如下：

![Add & Norm 公式](assets/images/19-add-norm-formula.webp)

*图19：Add & Norm 公式*

其中 **X** 表示 Multi-Head Attention 或者 Feed Forward 的输入，MultiHeadAttention(**X**) 和 FeedForward(**X**) 表示输出 (输出与输入 **X** 维度是一样的，所以可以相加)。

#### Add（残差连接）

**Add** 指 **X** + MultiHeadAttention(**X**)，是一种残差连接，通常用于解决多层网络训练的问题，可以让网络只关注当前差异的部分，在 ResNet 中经常用到：

![残差连接](assets/images/20-residual-connection.webp)

*图20：残差连接*

残差连接的优点：
- **缓解梯度消失**：在深层网络中保持梯度流动
- **加速训练**：使网络更容易优化
- **允许信息流动**：保留原始输入信息

#### Norm（层归一化）

**Norm** 指 Layer Normalization，通常用于 RNN 结构，Layer Normalization 会将每一层神经元的输入都转成均值方差都一样的，这样可以加快收敛。

Layer Normalization 的优点：
- **稳定训练**：归一化激活值分布
- **加速收敛**：使训练过程更稳定
- **减少内部协变量偏移**：降低层级之间的依赖

### 4.2 Feed Forward

Feed Forward 层比较简单，是一个两层的全连接层，第一层的激活函数为 Relu，第二层不使用激活函数，对应的公式如下。

![Feed Forward](assets/images/21-feed-forward.webp)

*图21：Feed Forward*

#### Feed Forward 的结构

```
FFN(x) = max(0, xW_1 + b_1)W_2 + b_2
```

其中：
- 第一层：线性变换 + ReLU激活函数
- 第二层：线性变换（无激活函数）

**X** 是输入，Feed Forward 最终得到的输出矩阵的维度与 **X** 一致。

### 4.3 组成 Encoder

通过上面描述的 Multi-Head Attention, Feed Forward, Add & Norm 就可以造出一个 Encoder block，Encoder block 接收输入矩阵 X_{(n×d)}，并输出一个矩阵 O_{（n×d）}。通过多个 Encoder block 叠加就可以组成 Encoder。

第一个 Encoder block 的输入为句子单词的表示向量矩阵，后续 Encoder block 的输入是前一个 Encoder block 的输出，最后一个 Encoder block 输出的矩阵就是**编码信息矩阵 C**，这一矩阵后续会用到 Decoder 中。

![Encoder 编码句子信息](assets/images/03-transformer-encoder-encoding.webp)

*图22：Encoder 编码句子信息*

#### Encoder 的堆叠

在原始 Transformer 论文中：
- Encoder 由 6 个相同的 Encoder block 堆叠而成
- 每个 Encoder block 的输出维度与输入维度相同
- 这种设计使得可以堆叠任意数量的层

---

## 5. Decoder 结构

![Transformer Decoder block](assets/images/23-decoder-block.webp)

*图23：Transformer Decoder block*

上图红色部分为 Transformer 的 Decoder block 结构，与 Encoder block 相似，但是存在一些区别：

#### Decoder block 与 Encoder block 的区别

1. **包含两个 Multi-Head Attention 层**
2. **第一个 Multi-Head Attention 层采用了 Masked 操作**
3. **第二个 Multi-Head Attention 层的 K, V 矩阵使用 Encoder 的编码信息矩阵 C 进行计算，而 Q 使用上一个 Decoder block 的输出计算**
4. **最后有一个 Softmax 层计算下一个翻译单词的概率**

### 5.1 第一个 Multi-Head Attention

Decoder block 的第一个 Multi-Head Attention 采用了 Masked 操作，因为在翻译的过程中是顺序翻译的，即翻译完第 i 个单词，才可以翻译第 i+1 个单词。通过 Masked 操作可以防止第 i 个单词知道 i+1 个单词之后的信息。

下面以 "我有一只猫" 翻译成 "I have a cat" 为例，了解一下 Masked 操作。

下面的描述中使用了类似 Teacher Forcing 的概念，不熟悉 Teacher Forcing 的童鞋可以参考 Seq2Seq 模型详解。在 Decoder 的时候，是需要根据之前的翻译，求解当前最有可能的翻译，如下图所示。首先根据输入 "< Begin >" 预测出第一个单词为 "I"，然后根据输入 "< Begin > I" 预测下一个单词 "have"。

![Decoder 预测](https://pic1.zhimg.com/80/v2-4616451fe8aa59b2df2ead30fa31dc98_720w.webp)

*图24：Decoder 预测*

Decoder 可以在训练的过程中使用 Teacher Forcing 并且并行化训练，即将正确的单词序列 (< Begin > I have a cat) 和对应输出 (I have a cat < end >) 传递到 Decoder。那么在预测第 i 个输出时，就要将第 i+1 之后的单词掩盖住，**注意 Mask 操作是在 Self-Attention 的 Softmax 之前使用的**，下面用 0 1 2 3 4 5 分别表示 "< Begin > I have a cat < end >"。

#### Masked Self-Attention 的详细步骤

**第一步**：是 Decoder 的输入矩阵和 **Mask** 矩阵，输入矩阵包含 "< Begin > I have a cat" (0, 1, 2, 3, 4) 五个单词的表示向量，**Mask** 是一个 5×5 的矩阵。在 **Mask** 可以发现单词 0 只能使用单词 0 的信息，而单词 1 可以使用单词 0, 1 的信息，即只能使用之前的信息。

![输入矩阵与 Mask 矩阵](https://pic1.zhimg.com/80/v2-b26299d383aee0dd42b163e8bda74fc8_720w.webp)

*图25：输入矩阵与 Mask 矩阵*

**第二步**：接下来的操作和之前的 Self-Attention 一样，通过输入矩阵**X**计算得到**Q, K, V**矩阵。然后计算**Q**和 **K^T** 的乘积 **Q K^T**。

![Q乘以K的转置](assets/images/26-qkt-masked.webp)

*图26：Q乘以K的转置*

**第三步**：在得到 **Q K^T** 之后需要进行 Softmax，计算 attention score，我们在 Softmax 之前需要使用**Mask**矩阵遮挡住每一个单词之后的信息，遮挡操作如下：

![Softmax 之前 Mask](assets/images/27-softmax-mask.webp)

*图27：Softmax 之前 Mask*

得到 **Mask Q K^T** 之后在 **Mask Q K^T** 上进行 Softmax，每一行的和都为 1。但是单词 0 在单词 1, 2, 3, 4 上的 attention score 都为 0。

**第四步**：使用 **Mask Q K^T** 与矩阵 **V** 相乘，得到输出 **Z**，则单词 1 的输出向量 Z_1 是只包含单词 1 信息的。

![Mask 之后的输出](assets/images/28-mask-output.webp)

*图28：Mask 之后的输出*

**第五步**：通过上述步骤就可以得到一个 Mask Self-Attention 的输出矩阵 Z_i，然后和 Encoder 类似，通过 Multi-Head Attention 拼接多个输出 Z_i 然后计算得到第一个 Multi-Head Attention 的输出**Z**，**Z**与输入**X**维度一样。

### 5.2 第二个 Multi-Head Attention

Decoder block 第二个 Multi-Head Attention 变化不大，主要的区别在于其中 Self-Attention 的 **K, V** 矩阵不是使用上一个 Decoder block 的输出计算的，而是使用 **Encoder 的编码信息矩阵 C** 计算的。

#### Cross-Attention 的工作原理

根据 Encoder 的输出 **C** 计算得到 **K, V**，根据上一个 Decoder block 的输出 **Z** 计算 **Q** (如果是第一个 Decoder block 则使用输入矩阵 **X** 进行计算)，后续的计算方法与之前描述的一致。

这样做的好处是在 Decoder 的时候，每一位单词都可以利用到 Encoder 所有单词的信息 (这些信息无需 **Mask**)。

### 5.3 Softmax 预测输出单词

Decoder block 最后的部分是利用 Softmax 预测下一个单词，在之前的网络层我们可以得到一个最终的输出 Z，因为 Mask 的存在，使得单词 0 的输出 Z_0 只包含单词 0 的信息，如下：

![Decoder Softmax 之前的 Z](assets/images/29-decoder-z-before-softmax.webp)

*图29：Decoder Softmax 之前的 Z*

Softmax 根据输出矩阵的每一行预测下一个单词：

![Decoder Softmax 预测](assets/images/30-decoder-softmax-prediction.webp)

*图30：Decoder Softmax 预测*

#### 输出预测的过程

1. **线性变换**：将输出向量映射到词汇表维度
2. **Softmax**：计算每个单词的概率分布
3. **选择输出**：选择概率最高的单词作为输出（训练时）或采样（推理时）

这就是 Decoder block 的定义，与 Encoder 一样，Decoder 是由多个 Decoder block 组合而成。

---

## 6. Transformer 总结

### Transformer 的主要特点

1. **Transformer 与 RNN 不同，可以比较好地并行训练**
   - 不需要像 RNN 那样顺序处理
   - 可以同时处理所有位置的信息
   - 大大提高了训练效率

2. **Transformer 本身是不能利用单词的顺序信息的，因此需要在输入中添加位置 Embedding，否则 Transformer 就是一个词袋模型了**
   - 位置编码提供了序列信息
   - 保持了模型对顺序的敏感性
   - 是模型理解语言结构的关键

3. **Transformer 的重点是 Self-Attention 结构，其中用到的 Q, K, V 矩阵通过输出进行线性变换得到**
   - Self-Attention 是模型的核心创新
   - 提供了灵活的注意力机制
   - 能够捕获长距离依赖关系

4. **Transformer 中 Multi-Head Attention 中有多个 Self-Attention，可以捕获单词之间多种维度上的相关系数 attention score**
   - 多头机制提供了丰富的表示能力
   - 每个头可以学习不同的注意力模式
   - 提高了模型的表达能力

### Transformer 的影响

Transformer 模型的提出对自然语言处理领域产生了深远的影响：

1. **预训练语言模型的基础**
   - BERT：基于 Encoder 的预训练模型
   - GPT 系列：基于 Decoder 的预训练模型
   - T5：基于完整的 Transformer 架构

2. **跨领域应用**
   - 计算机视觉：Vision Transformer (ViT)
   - 多模态：CLIP, DALL-E
   - 语音处理：wav2vec 2.0

3. **推动了大语言模型的发展**
   - GPT-3, GPT-4 等大型语言模型
   - ChatGPT 等对话系统
   - 各种专用的领域模型

### Transformer 的数学公式总结

#### 1. 位置编码（Positional Encoding）

```
PE_{(pos,2i)} = sin(pos/10000^{2i/d})
PE_{(pos,2i+1)} = cos(pos/10000^{2i/d})
```

#### 2. Scaled Dot-Product Attention

```
Attention(Q, K, V) = softmax(QK^T/√d_k)V
```

#### 3. Multi-Head Attention

```
MultiHead(Q, K, V) = Concat(head_1, ..., head_h)W^O
head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)
```

#### 4. Feed-Forward Network

```
FFN(x) = max(0, xW_1 + b_1)W_2 + b_2
```

#### 5. Layer Normalization

```
LayerNorm(x) = α × (x - μ)/√(σ² + ε) + β
```

### 学习资源推荐

#### 推荐视频
- **李宏毅 Transformer 讲解**：https://www.youtube.com/watch?v=ugWDIIOHtPA&list=PLJV_el3uVTsOK_ZK5L0Iv_EQoL1JefRL4&index=60

#### 推荐论文
1. **Attention is All You Need** (原始论文)
   - Vaswani et al., 2017
   - https://arxiv.org/abs/1706.03762

2. **BERT: Pre-training of Deep Bidirectional Transformers**
   - Devlin et al., 2018
   - https://arxiv.org/abs/1810.04805

3. **Improving Language Understanding by Generative Pre-Training**
   - Radford et al., 2018
   - https://www.cs.ubc.ca/~amuham01/LING530/papers/radford2018improving.pdf

#### 推荐代码实现
1. **哈佛大学 NLP 团队的 PyTorch 实现**
   - https://github.com/harvardnlp/annotated-transformer

2. **TensorFlow 官方实现**
   - https://github.com/tensorflow/tensor2tensor

3. **Hugging Face Transformers**
   - https://github.com/huggingface/transformers

---

## 附录：Transformer 的参数配置

### 原始论文中的参数设置

| 参数 | Encoder | Decoder |
|------|----------|---------|
| Layer 数量 | 6 | 6 |
| Attention 头数 | 8 | 8 |
| d_model (维度) | 512 | 512 |
| d_ff (FFN维度) | 2048 | 2048 |
| Dropout 率 | 0.1 | 0.1 |

### 不同规模的 Transformer

| 模型               | d_model | d_ff | Layers | Heads | 参数量  |     |
| ---------------- | ------- | ---- | ------ | ----- | ---- | --- |
| Transformer-base | 512     | 2048 | 6      | 8     | 65M  |     |
| Transformer-big  | 1024    | 4096 | 6      | 16    | 213M |     |
## 总结
![[photo/Transformer/transformer.jpg]]