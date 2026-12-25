# SigLIP：图文配对，不一定要用 softmax

**中文** · [English](siglip.en.md)

> 核对：2026-10-11 · 先讲 SigLIP（2023）的目标，再讲 SigLIP 2（2025）的扩展。手算与代码均为本站教学例子，不是预训练实验结果。

猫图和原配文的相似度一直是 0.8。只把猫图和“一辆自行车”的相似度从 0.2 提到 0.6，会怎样？[CLIP](clip.md) 要从三句描述里选一句，自行车那句分走了更多概率，猫图搜描述的损失就上升了。[SigLIP](https://arxiv.org/abs/2303.15343) 逐对判断图文配不配，猫图和原配文这一项的损失没变。

还用猫、自行车、咖啡这三对图文。猫图这一行是 `[0.8, 0.2, 0.1]`，自行车描述这一列是 `[0.2, 0.7, 0.1]`。两个 0.2 指的是同一格。它一变大，第一行和第二列的 softmax 分母都变大了。

为了让两种公式用的分数（logit）都等于余弦相似度，取 CLIP 的温度为 1、SigLIP 的缩放系数为 1、偏置为 0。看下面每一项改动前后的变化，不能拿两列损失的大小判断哪个模型更准。

| 正例（箭头是 CLIP 的查询方向） | CLIP 查询损失 | SigLIP 配对损失 |
| --- | ---: | ---: |
| 猫图 → 猫的描述 | 0.716 → 0.840 | 0.371 → 0.371 |
| 自行车的描述 → 自行车图 | 0.768 → 0.898 | 0.403 → 0.403 |

右边一列怎么算？用 sigmoid 函数 $\sigma(z)=1/(1+e^{-z})$ 把每个分数单独映到 0 和 1 之间，不要求一行加起来等于 1。猫图和原配文是正例，损失为 $-\log\sigma(0.8)\approx0.371$。

那 0.6 算到哪儿去了？猫图配自行车描述是负例，分数越高，损失 $-\log(1-\sigma(z))$ 越大。把 0.2 和 0.6 分别代进去，得到 0.798 和 1.037。

只改这一格，SigLIP 的九项损失里只有这个负例的损失上升。等到更新共享参数时，别的配对也可能受影响。
{: .keypoint }

## 只留两张图片，再加一句描述呢？ {#two-pairs}

<!-- path:step -->

只留自行车和咖啡，另设一组 logits。它们已经过缩放、加过偏置，不是原始余弦。这里把同一组假设分数代入两种公式，不是比较两个训练好的模型。

| | “一辆自行车” | “一杯咖啡” |
| --- | ---: | ---: |
| 自行车图 | 2 | −2 |
| 咖啡图 | −2 | 2 |

<!-- path:result -->

四格分别做 sigmoid。两个正例的分数是 2，映射到约 0.881；两个负例是 −2，映射到约 0.119。

看自行车这行，两个分数是 `[2, −2]`。CLIP 给第一句的概率约为 0.982。再放进一句同样贴切、分数也是 2 的描述，第一句的概率就降到约 0.495。SigLIP 单独算每一对，原来那一对仍是 0.881。这里固定了模型和已有的 logits，训练时增加负例仍会影响参数。

原来 softmax 的分母是 $e^2+e^{-2}$，现在多了一个 $e^2$。而 $\sigma(2)$ 的式子里没有第三句。两种数值回答不同的问题，未经校准都不能当作现实中的正确率。

## 从两个向量到一项损失 {#architecture}

<!-- path:step -->

<figure class="worked-update" lang="zh-CN">
<ol>
<li><small>01 / 两路编码</small><strong>图和文字分别变成向量</strong><span>编码、投影并归一化。候选向量仍可提前计算，查询时再比较。</span></li>
<li><small>02 / 成对打分</small><strong>缩放相似度，再加偏置</strong><span>z = scale × cosine + bias。三张图的例子里有 3 个正例、6 个负例，偏置能调整所有配对的分数。</span></li>
<li><small>03 / 配对监督</small><strong>每一对贡献一项损失</strong><span>正例的 z 越大，损失越小；负例正好相反。各项梯度一起更新共享的编码器参数。</span></li>
</ol>
<figcaption>逐对计算 loss，不等于每对拥有独立参数，也不等于训练数据相互独立。</figcaption>
</figure>

和 CLIP 一样，两个编码器分别给出归一化的图像向量 $u_i$ 和文本向量 $v_j$。令 $z_{ij}=\exp(a)u_i^\top v_j+b$。$a$ 和 $b$ 都能学，取指数让缩放系数保持为正。开头那张表取的是 $a=b=0$。

正例记作 $y_{ij}=+1$，负例记作 $y_{ij}=-1$。因为 $1-\sigma(z)=\sigma(-z)$，两种情况可以合写成一个式子：

$$
-\log\sigma(yz)=\log(1+e^{-yz})=\operatorname{softplus}(-yz).
$$

一批有 $B$ 对图文，每行只有一个正例。把批内所有组合的损失加起来，再对行取平均，就是 [SigLIP 论文 §3.2](https://arxiv.org/abs/2303.15343) 的目标：

$$L=\frac{1}{B}\sum_{i=1}^{B}\sum_{j=1}^{B}\operatorname{softplus}(-y_{ij}z_{ij}).$$

回到三张图的例子，整批损失增加了 $(1.037-0.798)/3\approx0.080$。[官方训练实现](https://github.com/google-research/big_vision/blob/0127fb6b337ee2a27bf4e54dea79cff176527356/big_vision/trainers/proj/image_text/siglip.py#L289)除以 $B$，不是 $B^2$。若用二元交叉熵（BCE）默认的逐元素平均，梯度会缩小到原来的 $1/B$。固定批大小时可以补回这个倍数；不补就不是相同的训练条件。

## 用四格分数核对代码 {#loss-example}

<!-- path:step -->

回到自行车和咖啡的两行两列表，先不加第三句。正例的 $yz=(+1)\times2$，负例的 $yz=(-1)\times(-2)$，都等于 2。四项各是 $\log(1+e^{-2})\approx0.1269$，所以 $L=4\log(1+e^{-2})/2\approx0.2539$。下面只用 Python 标准库，改写了 softplus，避免直接算 `exp(1000)`：

```python
import math


def pair_loss(logit, positive):
    if not math.isfinite(logit) or not isinstance(positive, bool):
        raise ValueError("expected a finite logit and a boolean label")
    margin = -logit if positive else logit
    return max(margin, 0.0) + math.log1p(math.exp(-abs(margin)))


def siglip_loss(logits):
    batch_size = len(logits)
    if batch_size == 0 or any(len(row) != batch_size for row in logits):
        raise ValueError("expected a nonempty square score matrix")
    return math.fsum(
        pair_loss(score, row_index == column_index)
        for row_index, row in enumerate(logits)
        for column_index, score in enumerate(row)
    ) / batch_size


scores = [[2.0, -2.0], [-2.0, 2.0]]
assert math.isclose(siglip_loss(scores), 2 * math.log1p(math.exp(-2)))
```

要复算开头的变化，分别调用 `pair_loss(0.2, False)` 和 `pair_loss(0.6, False)`，把差值除以 3。算猫图和猫描述时，两次都调用 `pair_loss(0.8, True)`。

代码只认对角线。要是同一张图有两句合适的描述，另一句却标成了负例，SigLIP 仍会鼓励模型压低它的分数。要减少这种假负例，可以把已知的正确配对都标成正例，或者采样时避开重复描述。

**同一张周末时刻表，拍了两次。** 这次相册里多出的不是工作日那张，而是从另一个角度拍的周末表。拿「周末列车时刻表」当查询，两张都能用。可如果训练数据只记了第一张，第二张就成了假负例（false negative）。

<!-- widget:timetable-case -->

单看第二张图和查询这一对，假设打分 $z=2$。用 $t=1$ 表示匹配，$t=0$ 表示不匹配。它和前面的正负号标签只差一次换算：$t=(y+1)/2$。这对样本的损失和导数是

$$\ell=\log(1+e^z)-tz,\qquad \frac{\partial\ell}{\partial z}=\sigma(z)-t.$$

错标为负例时，导数约为 $+0.881$，梯度下降会往下压这个分数；改成正例后，导数约为 $-0.119$，方向反了。暂时拿不准，可以先跳过这对，它就不贡献梯度。这里还没除以批大小，也没算其他配对对共享参数的影响。

两张照片都能找回来，助手却可能连「22:40」里的 4 都看不清。要是把整张图压成 32 个向量，怎么检查这些小字有没有丢？

<details markdown="1">
<summary>为什么更新一次共享偏置，连正例的分数也可能下降？</summary>

把标签换写成 $q=(y+1)/2\in\{0,1\}$。一项损失对 logit $z$ 的导数是 $\sigma(z)-q$，计入总损失时还要乘 $1/B$。如果能单独更新这一格，梯度下降会提高正例的分数、降低负例的分数。实际更新的是共享参数，别的配对也在影响它。

假设所有相似度都固定为零，只更新共享偏置 $b$。每行有 1 个正例、$B-1$ 个负例，按行求和再对各行取平均，得到 $\partial L/\partial b=B\sigma(b)-1$。取 $B=4$、$b=0$，总梯度是 $4\times0.5-1=1$。梯度下降会减小 $b$，所以连正例的分数也会下降。

什么时候偏置不再变化？令 $B\sigma(b)-1=0$，得到 $b=-\log(B-1)$（$B>1$）。这是简化条件下由正负例比例决定的平衡点，不是官方初始化值，也不是实际训练的最终偏置。换个负例采样比例，结果也会变。

</details>

## 更容易分块，不等于负例免费 {#distributed}

<!-- path:optional -->

猫图配猫描述的损失可以先算，不用等自行车描述传过来凑齐 softmax 分母。等它到了，再把对应的负例损失加上。这就是逐对计算方便分块的原因。

假设把 128 对图文均分给 4 个数据并行进程（rank），每个进程拿到 32 对。只在本地算，每张图有 31 个负例。要算全 127 个，还需要另外 96 条文字的信息。在哪里算、怎样交换向量和回传梯度，仍要安排。累积 4 次本地梯度补不出跨批次的配对。

把同一批配对分块算，可以省显存而不改目标。删掉负例或改变正负比例，就换了训练目标。扩大候选池也可能带来更多假负例。

## SigLIP 2 多了什么 {#siglip2}

<!-- path:step -->

给整张图配上“一辆自行车”，并不要求模型指出车轮在哪里。[SigLIP 2 论文](https://arxiv.org/html/2502.14786v1)在逐对损失之外扩展了多语言数据，引入图像描述生成等任务。标准版还用自蒸馏和掩码预测改善局部特征。为了适应不同尺寸，论文另做了尽量保留宽高比的 NaFlex 版，没有采用这两个额外训练目标。

<!-- paper-figure:siglip2-recipe -->

| 遇到的问题 | 训练时能怎么改 | 选模型时查什么 |
| --- | --- | --- |
| 能认出整辆车，难定位车轮 | 给局部表示也加上监督 | 下游用汇总向量，还是图块特征 |
| 中英文效果差很多 | 调整训练数据的语言覆盖和训练方式 | 这份权重在目标语言和任务上的评测 |
| 长截图缩成方形，细节丢失 | 尽量保留宽高比、调整视觉 token 预算 | 是否为 NaFlex，配套的预处理器是哪一个 |

用权重配套的预处理器（processor）。固定尺寸版和 NaFlex 的输入处理不能随意互换，也别照搬 CLIP 的缩放、归一化和分词配置。具体型号可查[官方模型发布说明](https://google-research.github.io/big_vision/big_vision/configs/proj/image_text/README_siglip2.html)和 [Transformers 的 SigLIP2 接口](https://huggingface.co/docs/transformers/en/model_doc/siglip2)。

## 检索和 VLM，接的是不同输出 {#downstream}

<!-- path:step -->

搜“一辆自行车”，通常拿整句的向量和整张图的向量比。候选离线编码，查询在线编码，再做近似最近邻检索（ANN）或精确打分。换了编码器，新查询向量通常不能和旧图库向量混用，要计划好重建索引和切换的时机。

问“自行车的前轮在哪边”，生成式视觉语言模型（VLM）通常会取出视觉分支的 token 或图块特征，经过投影器或重采样器交给大语言模型（LLM）。单靠 SigLIP 编码器做不了视觉问答，还需要连接模块、训练数据和生成目标，见[图片怎样进入 LLM](vision-to-language.md)。

机器人也能用这些特征。OpenVLA 把 DINOv2 和 SigLIP 两路特征一起送进 Llama 2，输出的是动作，见[机器人学习：VLA](../13-embodied/robot-learning/vla.md)。

要在 CLIP、SigLIP 和 SigLIP 2 之间做选择，先固定数据切分和检索规则，再分开看中英文、小字、相似物体、重复描述和低清图片的表现。离线编码和在线查询的成本也分开算。
