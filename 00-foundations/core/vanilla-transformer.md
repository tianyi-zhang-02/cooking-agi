# Vanilla Transformer

**中文** · [English](vanilla-transformer.en.md)

> 阅读时间：约 15 分钟 · 最近审阅：2026-10

小囡（孩子）在国外读书，寄来一张明信片。外婆看不懂英文，请你翻一翻。第一句是 `The spring here is lovely`，你刚写下“这里的”，笔就停住了。**spring 是春天，还是温泉？**

![左边是写好的明信片：The spring here is lovely. I soak in it every night. I love you. 右边是译文纸，刚写到“这里的”，下一格是问号，旁边猜着“春天？温泉？”，一个箭头从这里指回卡片上的第二句](../assets/scene-postcard.svg)

再看下一句就晓得了：`I soak in it every night`。天天夜里去泡的，只能是温泉。卡片上的字全写好了，前前后后随便看。你自己的译文，后面还是空的，只能接着已经写下的往下写；每写一个词，眼睛都要回到卡片上找一找。**原文能整张看，译文只能一个词一个词写。**

原始 Transformer 做翻译，也分成这两边：encoder 可以同时读整句原文，decoder 生成下一个词时，却不能偷看尚未写出的译文。它用不同的 attention 和 mask 处理这两种条件。沿着一句话走过 encoder、decoder，再回来看每个 block，结构就不只是几排重复的方框了。**原版 Transformer 用 attention 在位置之间搬信息、用 FFN 在每个位置内部做变换；encoder 和 decoder 的区别，主要在 mask 和 attention 从哪里读。**

<div class="bilingual-note bilingual-intro">
  <span>逐概念双语 · CONCEPT-BY-CONCEPT</span>
  <p>默认先读中文。每张卡片点右上角 <strong>English ↻</strong>，就能在原位置查看
  同一概念的等价英文；不需要回到页首，也不会丢掉阅读位置。</p>
</div>

<section class="concept-card concept-card-major" data-concept-card markdown="1">
<div class="concept-face concept-zh" data-concept-zh markdown="1">

## 先交换位置信息，再逐位置变换 {#_1}

读结构图时，可以先抓住一层里的两类操作：**attention 从其他位置读取信息，FFN 在当前位置变换这些信息。** 原版仍然采用 encoder–decoder 结构，但已经移除了循环计算（recurrence）。

</div>
<div class="concept-face concept-en" data-concept-en markdown="1">

<div class="concept-title-en concept-title-h2" role="heading" aria-level="2">Move information, then transform it</div>

To read the architecture diagram, start with two operations in each layer:
**attention reads information from other positions; the FFN transforms that
information at the current position.** The original architecture remains an
encoder–decoder, but removes recurrence entirely.

</div>
</section>

<section class="concept-card concept-card-major" data-concept-card markdown="1">
<div class="concept-face concept-zh" data-concept-zh markdown="1">

## 一层只有两类计算 {#_2}

1. **Attention mixing**：不同 token 之间交换信息。
2. **Channel mixing / FFN**：每个 token 独立变换自己的通道。

这两类操作分别配有残差连接（residual connection）与归一化（normalization）。堆叠多层，就是反复进行跨位置的信息交换和逐位置的特征变换。先理解这两类计算，再看完整结构图，更容易分清各个模块的职责。

</div>
<div class="concept-face concept-en" data-concept-en markdown="1">

<div class="concept-title-en concept-title-h2" role="heading" aria-level="2">A layer has only two jobs</div>

1. **Attention mixing** exchanges information across token positions.
2. **Channel mixing / FFN** transforms each token's channels independently.

Residual connections and normalization accompany each operation. Stacking layers
repeats cross-position information exchange and position-wise feature transformation.
Understanding these two computations first makes each module's role in the full
diagram easier to follow.

</div>
</section>

<section class="concept-card concept-card-major" data-concept-card markdown="1">
<div class="concept-face concept-zh" data-concept-zh markdown="1">

## 三处 attention 在问不同的问题 {#attention}

| 位置 | Query | Key / Value | mask | 作用 |
| --- | --- | --- | --- | --- |
| encoder self-attention | source | source | padding | 双向理解输入 |
| decoder self-attention | target prefix | target prefix | causal + padding | 只能看已经生成的 token |
| decoder cross-attention | decoder state | encoder states | source padding | 从输入中取当前所需证据 |

scaled dot-product attention：

$$\text{Attention}(Q,K,V)=\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V$$

$M$ 是 mask：允许的位置加 0，禁止的位置加 $-\infty$。

别把 padding 和 padding mask 混成一步。比如两条输入长度为 3 和 5，collator 可以先把它们补到 5；mask 再标记第一条最后两个位置不可作为 key 读取，不负责添加 token，也不必把所有输入都补到模型最大长度。

对有效的 query 行，decoder self-attention 同时要求“key 不是 padding”且“key 不在未来”。按行是 query、列是 key 的约定，禁止的是**严格上三角**，对角线仍能读取：当前输入用来预测下一个 token，不会因此偷看答案。Cross-attention 则可以读取整句 source，无须按译文位置把 source 截成前缀。这里说的是原版结构；packed 样本、局部 attention 等还会增加别的可见性约束。[Transformer §3.2.3](https://arxiv.org/html/1706.03762v7#S3.SS2.SSS3)

</div>
<div class="concept-face concept-en" data-concept-en markdown="1">

<div class="concept-title-en concept-title-h2" role="heading" aria-level="2">The three attention sites ask different questions</div>

| Site | Query | Key / value | Mask | Role |
| --- | --- | --- | --- | --- |
| encoder self-attention | source | source | padding | bidirectional source understanding |
| decoder self-attention | target prefix | target prefix | causal + padding | prevent future access |
| decoder cross-attention | decoder state | encoder states | source padding | retrieve source evidence |

All three use the same scaled dot-product formula:

$$\text{Attention}(Q,K,V)=\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V.$$

The mask $M$ adds 0 at allowed positions and $-\infty$ at forbidden positions.

Padding and a padding mask are different operations. For input lengths 3 and 5, a collator can pad both to 5; the mask then excludes the first input's two placeholder keys. The mask does not add tokens, and the batch need not use the model's maximum length.

For valid decoder self-attention queries, a key must be both non-padding and not in the future. With query rows and key columns, the **strictly upper triangle** is blocked; the diagonal stays visible because the current input predicts the next token. Cross-attention can read the full source sentence, not just a source prefix matching the translation position. These are the original architecture's rules; packing and local attention can impose further restrictions. [Transformer §3.2.3](https://arxiv.org/html/1706.03762v7#S3.SS2.SSS3)

</div>
</section>

> 卡片上两句对着看，弄清 spring 是温泉，这是 encoder self-attention。回看自己已经写下的“这里的”，是 decoder self-attention。眼睛再回到卡片上找下一个词，是 cross-attention。
>
> 人翻错了，可以回头改前面的字；decoder 往下生成时，不会再改已经写出的词。训练时还有一点不同：标准译文早就摆在那里，要靠 mask 把后面遮住，才像是还没写出来。

<div class="encoder-lab" data-encoder-lab="attention" data-lang="zh" id="attention-lab" markdown="1">

**这个 query 到底能读哪些位置？**

把 `I like tea` 翻译成 `ich mag Tee`。Decoder 的输入是 `[BOS]、ich、mag`，对应的目标是 `ich、mag、Tee`。

| Attention 位置与 query | 可以读取的 key |
| --- | --- |
| Encoder 的 `like` | `I`、`like`、`tea` |
| Decoder 自注意力的 `ich` | `[BOS]`、`ich` |
| Cross-attention 的 `ich` | source 中的 `I`、`like`、`tea` |

输入为 `ich` 时，下一个目标是 `mag`：看自己没问题，偷看右边的 `mag` 才会泄漏答案。Cross-attention 读的是已经给出的原文。三种模式都不读 padding key。开启 JavaScript 可以切换矩阵、选择 query 行；格子表示能不能读，不是模型学到的权重。

</div>

<section class="concept-card concept-card-major" data-concept-card markdown="1">
<div class="concept-face concept-zh" data-concept-zh markdown="1">

## 为什么这套做法突然可以做大 {#_3}

- **训练并行**：所有位置的 $Q/K/V$ 可以一次算出；
- **路径更短**：未被 mask 隔开的两个位置，可以在一层 attention 中直接传递信息；
- **结构统一**：self-attention 与 cross-attention 只是张量来源不同。

代价是 self-attention 的分数矩阵大小为 $T\times T$，标准实现的时间和显存随序列长度近似二次增长。

</div>
<div class="concept-face concept-en" data-concept-en markdown="1">

<div class="concept-title-en concept-title-h2" role="heading" aria-level="2">Why the architecture scales</div>

- **Parallel training:** Q, K, and V for every position are computed at once.
- **Short paths:** positions allowed by the mask can communicate through one attention layer.
- **One reusable structure:** self-attention and cross-attention differ mainly in
  where Q, K, and V come from.

The cost is a $T\times T$ self-attention score matrix, so standard attention grows
approximately quadratically in time and memory with sequence length.

</div>
</section>

<section class="concept-card concept-card-major" data-concept-card markdown="1">
<div class="concept-face concept-zh" data-concept-zh markdown="1">

## 缺失的信息：Attention 本身不知道顺序 {#attention_1}

不加位置编码、也不加顺序相关 mask 的 self-attention 是置换等变的：输入换序，输出跟着换序。原版把固定 sinusoidal position encoding 加到缩放后的 token embedding；这里把缩放吸收进 E：

$$z_t = E[x_t] + PE_t$$

这个结论适用于上述无顺序约束的 attention，不是说 causal decoder 也完全不知道前后。Causal mask 已经限制了可见方向，位置编码再提供更明确的位置信号。

</div>
<div class="concept-face concept-en" data-concept-en markdown="1">

<div class="concept-title-en concept-title-h2" role="heading" aria-level="2">The missing information: attention does not know order</div>

Without positional information or an order-dependent mask, self-attention is permutation-equivariant: reordering inputs reorders outputs. The original Transformer adds fixed sinusoidal positions to scaled token embeddings, with the scale absorbed into E here:

$$z_t=E[x_t]+PE_t.$$

This describes attention without order constraints, not a causal decoder with no sense of earlier and later. The causal mask already restricts visibility; positional encoding supplies more explicit position information.

</div>
</section>

## 从 token ID 到下一个 token：完整走一遍 {#token-id-token}

卡片上最后一句是 `I love you`。就拿它做英译中的小例子，把 2017 原版 Transformer 的整条前向路径串起来。下文的 512 维、8 个头、2048 维 FFN 指论文的 **base 配置**，不是所有原版配置。先只看 shape，再看每个模块的职责。

<section class="concept-card" data-concept-card markdown="1">
<div class="concept-face concept-zh" data-concept-zh markdown="1">

### 1. Source 怎样进入 encoder {#1-source-encoder}

英文句子先经过 tokenizer：

```text
[I, love, you] -> [21, 135, 48]
```

token ID 只是词表里的整数索引，本身没有距离或大小意义。embedding 层用这些 ID
从矩阵 $E$ 中查出向量。若 source 长度为 $S=3$，原版
$d_{\text{model}}=512$：

$$X_{\text{emb}}\in\mathbb{R}^{S\times d_{\text{model}}}
=\mathbb{R}^{3\times512}.$$

原论文实际把 embedding 乘以 $\sqrt{d_{\text{model}}}$，再加固定的正弦位置编码：

$$X=\sqrt{d_{\text{model}}}\,X_{\text{emb}}+PE,$$

$$PE(pos,2i)=\sin\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right),\qquad
PE(pos,2i+1)=\cos\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right).$$

不必死记常数；要记住 $PE$ 与 embedding **相加而不是拼接**，所以 shape 仍是
$(S,512)$。每个位置得到一组独特但有规律的相位，模型才能区分 `I love you`
和 token 顺序被调换的句子。相加后还会应用 dropout。

</div>
<div class="concept-face concept-en" data-concept-en markdown="1">

<div class="concept-title-en" role="heading" aria-level="3">1. How the source enters the encoder</div>

Tokenization first maps text to vocabulary indices:

```text
[I, love, you] -> [21, 135, 48]
```

An ID is only an index. Looking it up in the embedding matrix gives

$$X_{\text{emb}}\in\mathbb{R}^{S\times d_{\text{model}}}.$$

For $S=3$ and the original $d_{\text{model}}=512$, its shape is $(3,512)$. The
paper scales embeddings and adds fixed sinusoidal positions:

$$X=\sqrt{d_{\text{model}}}\,X_{\text{emb}}+PE,$$

$$PE(pos,2i)=\sin\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right),\qquad
PE(pos,2i+1)=\cos\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right).$$

$PE$ is **added, not concatenated**, so the shape remains $(S,512)$. It gives
attention the order signal needed to distinguish a sequence from a permutation of
the same tokens. Dropout follows the embedding-plus-position sum.

</div>
</section>

<section class="concept-card" data-concept-card markdown="1">
<div class="concept-face concept-zh" data-concept-zh markdown="1">

### Attention 的维度与边界条件 {#attention_2}

还是那 3 个输入位置。只看编码器 8 个头中的一个，每个位置各有一条 64 维的查询、键和值。每个查询都和 3 个键打分，得到一张 $3\times3$ 的表。拿一行权重去混合 3 条 64 维的值向量，得到的仍是一条 64 维向量。所以这个头最后交出的是 $3\times64$，不是 $3\times3$。

这里两边恰好都是 3 个位置。换成交叉注意力，查询和键可能来自长度不同的两句话，得把两个长度分开记作 $L_q$ 和 $L_{kv}$：

$$Q\in\mathbb R^{L_q\times d_k},\qquad
K\in\mathbb R^{L_{kv}\times d_k},\qquad
V\in\mathbb R^{L_{kv}\times d_v}.$$

于是

$$QK^\top\in\mathbb R^{L_q\times L_{kv}},\qquad
\operatorname{softmax}(QK^\top)V\in\mathbb R^{L_q\times d_v}.$$

这里有两个真正的 shape 约束：Q 与 K 的最后一维都必须是 $d_k$，才能计算点积；
K 与 V 的序列长度都必须是 $L_{kv}$，因为每个 key 都要对应一份被读取的 value。
$d_v$ 不必等于 $d_k$，输出通道数由 $d_v$ 决定。原版每个头取
$d_k=d_v=64$ 是设计选择，不是 attention 的数学要求。

score 除以 $\sqrt{d_k}$，用的是 Q/K 的匹配维度，与 $d_v$ 无关；方差推导和“饱和取决于分数差”的例子见[多头注意力](multi-head-attention.md#sqrtd_k)。

$W_Q,W_K,W_V$ 的单个坐标没有固定的人类语义，但三套投影承担不同角色：Q 表达“我要找
什么”，K 表达“我怎样被匹配”，V 表达“匹配后传递什么内容”。因此

$$QK^\top=\text{addressing / routing},\qquad V=\text{retrieved content}.$$

如果强制 $Q=K$，原始分数矩阵 $QQ^\top$ 就是对称的：交换 $i$ 和 $j$，点积不变。分开学 $W_Q,W_K$，才允许这两个方向的原始分数不同。注意，对称的是原始分数，逐行做完 softmax 后权重未必对称，原因见[多头注意力的常见问题](multi-head-attention.md#_7)。

单独的 $W_V$ 又把两件事分开了：Q、K 决定去哪里找，V 决定找到后读出什么。

</div>
<div class="concept-face concept-en" data-concept-en markdown="1">

<div class="concept-title-en" role="heading" aria-level="3">Attention dimensions and edge cases</div>

Take the same three source tokens and look at one of the encoder's eight heads. Each token gets a 64-dimensional query, key and value. A query scores all three keys, so the score matrix is $3\times3$. Each row then mixes three 64-dimensional values into one vector. The output is $3\times64$, not $3\times3$.

Here both lengths are 3. In cross-attention the queries and keys can come from different sequences, so we need two lengths, $L_q$ and $L_{kv}$:

$$Q\in\mathbb R^{L_q\times d_k},\qquad
K\in\mathbb R^{L_{kv}\times d_k},\qquad
V\in\mathbb R^{L_{kv}\times d_v}.$$

Therefore

$$QK^\top\in\mathbb R^{L_q\times L_{kv}},\qquad
\operatorname{softmax}(QK^\top)V\in\mathbb R^{L_q\times d_v}.$$

There are two actual shape constraints. Q and K need the same final dimension $d_k$
for their dot product. K and V need the same sequence length $L_{kv}$ because every
key indexes one value. The value width $d_v$ need not equal $d_k$; it determines the
output width. Setting both to 64 in the original model was a design choice, not a
mathematical requirement of attention.

The score is divided by $\sqrt{d_k}$, the Q/K matching width, not $d_v$; the variance derivation and the example showing that saturation depends on score differences are in [multi-head attention](multi-head-attention.md#sqrtd_k).

The individual coordinates of $W_Q,W_K,W_V$ have no fixed human meaning, but their
computational roles differ: Q represents what to look for, K how an item can be
matched, and V what content should be transmitted after a match. In short,

$$QK^\top=\text{addressing / routing},\qquad V=\text{retrieved content}.$$

Separate $W_Q,W_K$ let “i queries j” and “j queries i” score differently, and a separate $W_V$ decouples how information is located from what is read; what forcing $Q=K$ does is covered in the [multi-head attention common questions](multi-head-attention.md#_7).

</div>
</section>

<section class="concept-card" data-concept-card markdown="1">
<div class="concept-face concept-zh" data-concept-zh markdown="1">

### 2. 一个 encoder layer 算什么 {#2-encoder-layer}

原版堆叠 6 个相同结构的 encoder layer。每层都是：

```text
X -> multi-head self-attention -> Add & Norm -> FFN -> Add & Norm
```

Self-attention 的 $Q/K/V$ 都来自当前 source states，因此称为 **self**-attention：

$$Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V.$$

原版有 $h=8$ 个头，所以每个头

$$d_k=d_v=\frac{512}{8}=64.$$

对一个头，上一节的注意力公式依次完成四件事：

$$S=QK^\top,\qquad
\widetilde S=\frac{S}{\sqrt{d_k}},\qquad
A=\operatorname{softmax}_{\text{key}}(\widetilde S),\qquad
O=AV.$$

$S_{ij}$ 是 source 位置 $i$ 的 query 与位置 $j$ 的 key 的匹配分数；softmax
沿每一行的 key 维计算。比如某层某个头在更新 `love` 时，可能得到

$$A_{\text{love}}=[0.4,\ 0.1,\ 0.5],$$

于是

$$o_{\text{love}}=0.4v_I+0.1v_{\text{love}}+0.5v_{\text{you}}.$$

这是这一层、这一个头里的读取权重，不要把它直接解释成模型总体上有 40% 的
“语义关注”。8 个头各有自己的投影，最后拼接并经过输出投影：

$$\operatorname{MHA}(X)=
\operatorname{Concat}(\operatorname{head}_1,\ldots,\operatorname{head}_8)W^O.$$

原版是 **post-norm**。每个 sublayer 的输出先做 dropout，再和输入走残差相加，
最后 LayerNorm：

$$H=\operatorname{LN}\big(X+\operatorname{Dropout}(\operatorname{MHA}(X))\big).$$

随后每个 token **独立**通过同一组 FFN 参数：

$$\operatorname{FFN}(h)=\operatorname{ReLU}(hW_1+b_1)W_2+b_2,$$

$$512\rightarrow2048\rightarrow512.$$

Attention 负责 token 之间交换信息；FFN 不跨 token，只加工每个位置已经收集到的
通道信息。第二个 Add & Norm 是

$$Y=\operatorname{LN}\big(H+\operatorname{Dropout}(\operatorname{FFN}(H))\big).$$

重复 6 层后得到 encoder memory：

$$C=\operatorname{Encoder}(X)\in\mathbb{R}^{S\times512}.$$

</div>
<div class="concept-face concept-en" data-concept-en markdown="1">

<div class="concept-title-en" role="heading" aria-level="3">2. What one encoder layer computes</div>

The original model stacks six encoder layers with the same structure:

```text
X -> multi-head self-attention -> Add & Norm -> FFN -> Add & Norm
```

In self-attention, Q, K, and V are all computed from the current source states:

$$Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V.$$

With $h=8$ heads and $d_{\text{model}}=512$, each head has

$$d_k=d_v=512/8=64.$$

For one head, attention performs

$$S=QK^\top,\qquad
\widetilde S=\frac{S}{\sqrt{d_k}},\qquad
A=\operatorname{softmax}_{\text{key}}(\widetilde S),\qquad
O=AV.$$

$S_{ij}$ scores the query at source position $i$ against the key at position $j$; softmax runs along each row's key dimension. For example, one head at one layer might give the `love` query
$A_{\text{love}}=[0.4,0.1,0.5]$, producing

$$o_{\text{love}}=0.4v_I+0.1v_{\text{love}}+0.5v_{\text{you}}.$$

These are local read weights for one head, not a literal statement that the whole
model semantically pays “40% attention.” The eight heads are concatenated and
projected:

$$\operatorname{MHA}(X)=
\operatorname{Concat}(\operatorname{head}_1,\ldots,\operatorname{head}_8)W^O.$$

The original is **post-norm**. Each sublayer output is dropped out, added to the
residual stream, and then normalized:

$$H=\operatorname{LN}\big(X+
\operatorname{Dropout}(\operatorname{MHA}(X))\big).$$

The same FFN is then applied independently at every position:

$$\operatorname{FFN}(h)=\operatorname{ReLU}(hW_1+b_1)W_2+b_2,$$

$$512\rightarrow2048\rightarrow512.$$

Attention exchanges information across tokens; the FFN transforms the channels of
each token without exchanging information across positions. The second residual is

$$Y=\operatorname{LN}\big(H+
\operatorname{Dropout}(\operatorname{FFN}(H))\big).$$

After six layers, the encoder produces memory

$$C=\operatorname{Encoder}(X)\in\mathbb{R}^{S\times512}.$$

</div>
</section>

<section class="concept-card" data-concept-card markdown="1">
<div class="concept-face concept-zh" data-concept-zh markdown="1">

### 3. Target 为什么要右移 {#3-target}

若正确译文是

```text
target labels: [我, 爱, 你, <EOS>]
decoder input: [<BOS>, 我, 爱, 你]
```

二者错开一位，位置 $t$ 才能学习“根据此前 token 预测第 $t$ 个 token”。训练时
整条正确 target 已知，可以一次并行输入；causal mask 负责阻止偷看未来。

Decoder 输入同样经过 embedding、位置编码和 dropout。source embedding、target
embedding 和输出投影在**结构上可以分开**；不过原论文使用联合词表，并共享两套
embedding 与 pre-softmax 投影的权重，同时对 embedding 乘 $\sqrt{d_{\text{model}}}$。
所以“翻译任务必然使用三套不同权重”不是原版 Transformer 的事实。

</div>
<div class="concept-face concept-en" data-concept-en markdown="1">

<div class="concept-title-en" role="heading" aria-level="3">3. Why the target is shifted</div>

For the target sequence

```text
labels:        [我, 爱, 你, <EOS>]
decoder input: [<BOS>, 我, 爱, 你]
```

the one-position shift teaches each position to predict its next token from the
prefix. During training, the full target is available in parallel; the causal mask
prevents future leakage.

Decoder inputs also receive embeddings, positions, and dropout. Source embedding,
target embedding, and output projection **can** be separate. The original paper,
however, used a shared vocabulary and tied both embedding matrices to the
pre-softmax projection, while multiplying embedding values by
$\sqrt{d_{\text{model}}}$. Separate weights are therefore not an invariant of the
original Transformer.

</div>
</section>

<section class="concept-card" data-concept-card markdown="1">
<div class="concept-face concept-zh" data-concept-zh markdown="1">

### 4. 一个 decoder layer 为什么有三段 {#4-decoder-layer}

原版也堆 6 个 decoder layer；每层比 encoder 多一个 cross-attention：

```text
target states
  -> masked self-attention -> Add & Norm
  -> cross-attention       -> Add & Norm
  -> FFN                   -> Add & Norm
```

第一段是 target 上的 self-attention，但 score 会加 causal mask。4 个位置的允许区域
是下三角：

$$
\begin{bmatrix}
s_{11}&-\infty&-\infty&-\infty\\
s_{21}&s_{22}&-\infty&-\infty\\
s_{31}&s_{32}&s_{33}&-\infty\\
s_{41}&s_{42}&s_{43}&s_{44}
\end{bmatrix}.
$$

因为 $e^{-\infty}=0$，softmax 后被遮住的位置权重严格为 0；第 $i$ 个位置只能
读取第 1 到 $i$ 个 target position。把 target 一侧的输入（embedding、位置编码和 dropout 之后）记为 $Y\in\mathbb{R}^{T\times512}$，它不是第 2 步里 encoder 层输出的 $Y$。第一个子层得到

$$H_1=\operatorname{LN}\big(Y+
\operatorname{Dropout}(\operatorname{MaskedMHA}(Y))\big).$$

第二段 cross-attention 才让 decoder 接触英文 source：

$$Q=H_1W_Q,\qquad K=CW_K,\qquad V=CW_V.$$

也就是 **Q 来自 decoder，K/V 来自 encoder memory**。若 target 长度是 $T$、
source 长度是 $S$，attention weight 的 shape 是 $(T,S)$，不必是方阵。比如准备
生成“爱”时，decoder state 可以用 query 去读取 encoder 中与 `love` 相关的 value：

$$H_2=\operatorname{LN}\big(H_1+
\operatorname{Dropout}(\operatorname{CrossAttention}(H_1,C))\big).$$

第三段是和 encoder 相同的逐位置 FFN：

$$H_3=\operatorname{LN}\big(H_2+
\operatorname{Dropout}(\operatorname{FFN}(H_2))\big).$$

6 层之后得到

$$D\in\mathbb{R}^{T\times512}.$$

</div>
<div class="concept-face concept-en" data-concept-en markdown="1">

<div class="concept-title-en" role="heading" aria-level="3">4. Why one decoder layer has three sublayers</div>

The decoder also has six layers, each with three sublayers:

```text
target states
  -> masked self-attention -> Add & Norm
  -> cross-attention       -> Add & Norm
  -> FFN                   -> Add & Norm
```

The first sublayer is target self-attention with a causal mask. For four positions,
the allowed score region is lower triangular:

$$
\begin{bmatrix}
s_{11}&-\infty&-\infty&-\infty\\
s_{21}&s_{22}&-\infty&-\infty\\
s_{31}&s_{32}&s_{33}&-\infty\\
s_{41}&s_{42}&s_{43}&s_{44}
\end{bmatrix}.
$$

Since $e^{-\infty}=0$, masked positions receive zero probability after softmax.
Position $i$ can read only positions $1$ through $i$. Writing $Y\in\mathbb{R}^{T\times512}$ for the target-side input after embedding, positions, and dropout (not the encoder-layer $Y$ from step 2), the first sublayer is

$$H_1=\operatorname{LN}\big(Y+
\operatorname{Dropout}(\operatorname{MaskedMHA}(Y))\big).$$

Cross-attention is where target states first read the source:

$$Q=H_1W_Q,\qquad K=CW_K,\qquad V=CW_V.$$

Thus **Q comes from the decoder, while K and V come from encoder memory**. With
target length $T$ and source length $S$, its attention matrix is $(T,S)$ and need
not be square. A decoder state preparing to generate `爱` can retrieve the source
value aligned with `love`:

$$H_2=\operatorname{LN}\big(H_1+
\operatorname{Dropout}(\operatorname{CrossAttention}(H_1,C))\big).$$

The position-wise FFN completes the layer:

$$H_3=\operatorname{LN}\big(H_2+
\operatorname{Dropout}(\operatorname{FFN}(H_2))\big).$$

After six decoder layers,

$$D\in\mathbb{R}^{T\times512}.$$

</div>
</section>

<section class="concept-card" data-concept-card markdown="1">
<div class="concept-face concept-zh" data-concept-zh markdown="1">

### 5. 从 decoder state 变成词表概率 {#5-decoder-state}

每个位置的 512 维向量投影到目标词表。若词表大小 $V=30{,}000$：

$$Z=DW_{\text{vocab}}+b,\qquad
W_{\text{vocab}}\in\mathbb{R}^{512\times30{,}000},$$

所以 $Z\in\mathbb{R}^{T\times30{,}000}$。每行是该位置对所有 token 的 **logits**，
softmax 才把它变成条件概率：

$$p(y_t\mid y_{<t},x)=\operatorname{softmax}(Z_t).$$

训练时用 cross-entropy，原论文还采用了 $\epsilon_{ls}=0.1$ 的 label smoothing，而不是纯 one-hot 目标；推理时则用 greedy、beam search
或 sampling 选出一个 token，再把它接回 decoder 继续生成。Softmax 本身只给概率，
并不规定必须选 argmax。

整条路径可以压成一行：

$$
\text{source IDs}\rightarrow C\rightarrow
\underbrace{p(y_1\mid x),\ p(y_2\mid y_1,x),\ldots}_{
\text{masked self-attention 读前缀，cross-attention 读 source}}
$$

</div>
<div class="concept-face concept-en" data-concept-en markdown="1">

<div class="concept-title-en" role="heading" aria-level="3">5. From decoder states to vocabulary probabilities</div>

Each 512-dimensional decoder state is projected to the target vocabulary. For
$V=30{,}000$:

$$Z=DW_{\text{vocab}}+b,\qquad
W_{\text{vocab}}\in\mathbb{R}^{512\times30{,}000},$$

so $Z\in\mathbb{R}^{T\times30{,}000}$. Each row contains logits; softmax turns
them into a conditional distribution:

$$p(y_t\mid y_{<t},x)=\operatorname{softmax}(Z_t).$$

Training uses cross-entropy; the original paper also applies label smoothing with $\epsilon_{ls}=0.1$ rather than a purely one-hot target.
Inference uses greedy decoding, beam search, or sampling to select a token, feeds it
back into the decoder, and continues. Softmax provides probabilities; it does not
itself require argmax.

The whole path is

$$
\text{source IDs}\rightarrow C\rightarrow
\underbrace{p(y_1\mid x),\ p(y_2\mid y_1,x),\ldots}_{
\text{masked self-attention reads the prefix; cross-attention reads the source}}.
$$

</div>
</section>

<section class="concept-card concept-card-major" data-concept-card markdown="1">
<div class="concept-face concept-zh" data-concept-zh markdown="1">

## 不要混淆：2017 原版不是现代 Decoder-only {#2017-decoder-only}

| | 2017 vanilla | 现代 decoder-only |
| --- | --- | --- |
| 主体 | encoder + decoder | decoder stack only |
| norm | post-norm LayerNorm | 多为 pre-norm RMSNorm |
| position | sinusoidal | 多为 RoPE |
| attention | MHA | 常见 GQA / MQA；也有 [MLA](../deep-dives/latent-and-sparse-attention.md)，或部分层换成[线性注意力 / 循环状态](../deep-dives/gated-deltanet.md) |
| FFN | ReLU | 常见 SwiGLU |
| 预测条件 | source + target prefix → 下一个 target token | 同一 token stream 的 prefix → 下一个 token |

原版最适合学习三处 attention 的职责；现代版本最适合理解今天语言模型的训练与推理。

<details markdown="1">
<summary><b>进阶</b>：为什么训练能并行，生成仍不能并行</summary>

训练时真实目标序列已知，可以把它整体右移后一次喂给 decoder，causal mask 保证位置 $t$ 看不到未来。生成时第 $t+1$ 个输入正是第 $t$ 个预测，尚未产生，因此只能逐步解码。

</details>

</div>
<div class="concept-face concept-en" data-concept-en markdown="1">

<div class="concept-title-en concept-title-h2" role="heading" aria-level="2">Do not conflate the 2017 architecture with a modern decoder-only LLM</div>

| | 2017 vanilla | Modern decoder-only |
| --- | --- | --- |
| Body | encoder + decoder | decoder stack only |
| Normalization | post-norm LayerNorm | usually pre-norm RMSNorm |
| Position | sinusoidal encoding | usually RoPE |
| Attention | MHA | often GQA / MQA; also [MLA](../deep-dives/latent-and-sparse-attention.md), or [linear attention / recurrent state](../deep-dives/gated-deltanet.md) in some layers |
| FFN | ReLU | often SwiGLU |
| Prediction context | source + target prefix → next target token | prefix of one token stream → next token |

The original architecture is the cleanest place to learn the roles of its three
attention sites. Modern decoder-only models are the right reference for today's LLM
training and inference.

Training remains parallel because the complete target sequence is known and shifted
into the decoder at once; the causal mask blocks future information. Generation is
still sequential because token $t+1$ cannot be used before token $t$ has been
predicted.

</div>
</section>

## 动手验证：运行完整示例 {#_4}

- 快速跑通：[`../code/vanilla_demo.py`](../code/vanilla_demo.py)
- 零件怎样拼起来、RoPE 代码和从零实现的检查：[Transformer 架构](../transformer.md)
- 无 PyTorch attention 前向：[`../code/sequence_numpy.py`](../code/sequence_numpy.py)

## 自检 {#_5}

<div class="taste-check">
  <strong>画完结构图后，再问自己：</strong>
  <ol>
    <li>encoder self-attention、decoder self-attention 和 cross-attention 的 Q/K/V 分别来自哪里？ <span class="qa-given">题设：源序列有 $n$ 个 token，目标序列有 $m$ 个。只看一个头，Q、K 的宽度都是 $d_k$。分别写出三张打分矩阵的形状。</span></li>
    <li>为什么 Q/K 的最后一维必须相同，而 $d_v$ 可以不同？ <span class="qa-given">题设：单头交叉注意力有 $m$ 个查询、$n$ 对键值，键的维度是 $d_k$，值的维度是 $d_v$。写出打分矩阵和最终输出的形状。</span></li>
    <li>为什么除以 $\sqrt{d_k}$？不缩放时 softmax 和梯度会怎样？ <span class="qa-given">题设：$d_k$ 是每个头中 Q、K 的宽度。先按分量独立、零均值、单位方差计算点积的方差。</span></li>
    <li>若强制 $Q=K$，原始 score 矩阵有什么性质，表达能力受到什么限制？ <span class="qa-given">题设：单头自注意力，$n$ 个位置，每个向量宽 $d_k$。看加 mask 和做 softmax 之前的矩阵。</span></li>
    <li>为什么 Transformer 训练可以并行，生成却仍然逐 token？</li>
    <li>如果拿掉位置编码，模型具体失去了什么信息？ <span class="qa-given">题设：对比两种情形：编码器里所有位置互相可见；解码器保留因果 mask。两者都没有其他位置偏置。</span></li>
  </ol>
</div>

## 继续阅读 {#_6}

接下来可以分两条走：[BERT](bert.md) 把 encoder 用于双向预训练和文本理解；[Decoder-only](decoder-only.md) 则将条件生成、对话与代码写成 token stream 上的自回归预测。不必按模型年代全部读完，先选你关心的任务。本文的原版配置与权重共享约定依据 [Attention Is All You Need](https://arxiv.org/abs/1706.03762)。

## 快速学习：2017 Transformer 从输入到下一个 token {#2017-transformer}

<details class="interview" markdown="1">
<summary>Encoder、Decoder 与现代 Decoder-only 的分界</summary>

**快速记忆**：Encoder 由自注意力（self-attention）和 FFN 组成；Decoder 使用带掩码的自注意力（masked self-attention），并增加一段交叉注意力（cross-attention）；每个子层都配有残差连接与归一化。

**参考回答**

> 源文本的 token 经嵌入与位置编码后进入 encoder；decoder 对右移后的目标序列做带掩码的自注意力，再通过交叉注意力读取 encoder 的输出状态，最后经线性词表输出层与 softmax 预测下一个 token。训练时可以并行计算所有目标位置，生成时仍需自回归地逐步预测。

<details markdown="1">
<summary><b>深挖</b>：为什么 target 右移和 causal mask 两个都需要？</summary>

右移决定每个位置的输入是前一个真实 token；causal mask 决定该位置不能在 self-attention 中读取更右侧标签。只右移不 mask，从第一层 self-attention 起，位置 $t$ 就能读到右边一格的输入，而那正是它要预测的 token；只 mask 不右移，则当前位置直接拿到它要预测的 token embedding。

</details>
</details>
