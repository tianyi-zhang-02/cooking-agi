# 量化：复习题

**中文** · [English](review.en.md)

> 阅读时间：约 3 分钟 · 最近审阅：2026-10

这一页把本系列的要点整理成常见问题和自检题；答案里的数字和结论都能在前四篇找到出处。

## 常见问题

<details class="interview" markdown="1">
<summary>W4A16、W8A8 和 FP8 KV cache 各换来什么？什么时候选哪一个？</summary>

W4A16 只压权重：省显存，decode 每步少读字节，batch 小时几乎按字节数提速，但反量化后仍用 16 位 Tensor Core 算，算力受限时没有收益。W8A8（INT8 或 FP8）连激活一起压：除了字节减半，还能用 8 位 Tensor Core，H100 SXM5 的 dense 峰值从 989.4 翻到 1,978.9 TFLOPS，prefill 和大 batch 也快。FP8 KV 压的是 KV cache：长上下文时它的字节常常比权重还多，教学模型 128K 时一条序列 16 GiB，存成 FP8 后 80 GB 卡上能放的序列从 3 条变成 6 条。先算出瓶颈在权重字节、算力还是 KV，再选。

</details>

<details class="interview" markdown="1">
<summary>一个离群值为什么能毁掉 per-tensor INT4？per-channel、per-group 各解决了多少？激活为什么不能按输入通道设 scale？</summary>

步长由共用 scale 的那组数里的最大值决定。8 个权重的例子里最大值是 1.40 时 $s=0.2$，按全部 8 个数算，MSE 是 0.0042；换成 14.0，$s=2$，其余 7 个数全舍成 0，按全部 8 个数算的 MSE 是 0.2592。如果前后都只看那 7 个未改动的数，则是 0.0048 → 0.29623；分母统一后，两种口径都是约 61.7 倍。分组把伤害关在一组里，不能消除离群值。权重的输出通道、激活的 token 是 GEMM 的外侧维度，scale 可以在整数矩阵乘之后乘回去；激活的输入通道是求和的维度，scale 在点积中途变化，Tensor Core 的整数累加里插不进去。LLM 激活的离群值恰好固定在少数输入通道上，这就是 SmoothQuant 要做等价变换的原因。

</details>

<details class="interview" markdown="1">
<summary>FP8（E4M3）和 INT8 的误差有什么不同？MXFP4 和 NVFP4 又差在哪里？</summary>

INT8 格子等距，在没有截断的范围内，绝对舍入误差的上界固定。E4M3 在每个正规数的 2 的幂区间里有 8 个格子；缩放后落在正规数范围（normal range）、没有溢出或截断时，就近舍入的相对误差上界约 6.25%。次正规数（subnormal）不满足这个界：scale 为 1 时，$0.001$ 舍入到 $2^{-9}$ 的相对误差是 95.3125%，下溢到零则是 100%。对 $[0.02,-0.3,1.7,12]$ 做 per-tensor 量化，0.02 在 INT8 下变成 0，在 E4M3 下误差 0.45%；1.7 则是 INT8 更准。Qualcomm 的结论是看离群值：分布有明显离群值时 FP8 好，规整时 INT8 好。4 位时都要块缩放：MXFP4 每 32 个值共享一个 2 的幂 scale（E8M0），平均 4.25 位；NVFP4 每 16 个值一个 E4M3 scale，再乘张量级 FP32，平均 4.5 位。块 $[0.3,-1.2,2.4,5.0]$：MX 的 scale 只能取 1，5.0 读回 4，MSE 0.31；NVFP4 的 scale 取 0.8125，MSE 约 0.0072。

</details>

<details class="interview" markdown="1">
<summary>为什么 roofline 估算在 batch 1 时给出 W4A16 三倍多的提速，而大 batch 时不再预测提速？交点怎么估？ <span class="qa-given">题设：同一个 8B 模型，BF16 和 W4A16 权重分别占 16 GB、4.87 GB。带宽取 3,352 GB/s，两者都用 BF16 计算，稠密峰值 989.4 TFLOPS，不计 KV 读写。</span></summary>

在正文的硬件峰值、无 KV cache 假设下，BF16 batch 1 的 decode 每读 1 字节只做约 1 次运算，时间下限约等于权重字节除以带宽。教学 8B 模型 BF16 是 16 GB、4.77 ms；W4A16 g128（输出层保留 BF16）是 4.87 GB、1.45 ms，预测提速约 3.29 倍，不到 4 倍是因为没压的输出层和 scale。W4A16 用 BF16 算，batch $B$ 时计算时间下限是 $B\times2N/(989.4\times10^{12})$ 秒；令它等于 1.45 ms，得 $B\approx90$。W4A16 在此先进入算力受限，BF16 要到约 295；两者都受相同算力上限约束后，模型才不再预测提速。FP8 W8A8 也在约 295 交叉；量化层峰值约翻倍，但保留 BF16 输出层使整个模型的吞吐上限只提高到约 1.88 倍。实际结果还受反量化、kernel、激活与 KV 读写影响。Marlin 自报 batch 16–32 以内接近 4 倍，之后下降；Kurtic 等建议同步低延迟场景用 W4A16，高吞吐连续组 batch 用 W8A8。

</details>

<details class="interview" markdown="1">
<summary>GPTQ 怎样补偿量化误差？AWQ 的思路有什么不同？</summary>

GPTQ 逐层最小化 $\|WX-\hat WX\|^2$，Hessian 是 $H=2XX^\top$；量化一个权重后，按 $\delta_F=-\frac{w_q-\mathrm{quant}(w_q)}{[H_F^{-1}]_{qq}}(H_F^{-1})_{:,q}$ 更新还没量化的权重。两个高度相关的输入、$w=[0.62,0.37]$、步长 0.25：RTN 得 $[0.5,0.25]$，输出误差平方和 0.353；GPTQ 先把 $w_1$ 量成 0.5，把 0.12 的误差按 $H_{12}/H_{22}\approx1.01$ 推给 $w_2$，得 $[0.5,0.5]$，误差 0.00176。工程上靠固定顺序共用 $H^{-1}$、128 列一块的懒更新和 Cholesky 分解扩展到 175B。AWQ 不改舍入方向，而是按激活大小找出重要通道，把它们的权重放大 $s$ 倍、输入缩小 $s$ 倍，$s=s_X^{\alpha}$ 网格搜索；需要的校准数据更少，跨领域时更稳（OPT-6.7B 上困惑度升高 0.5–0.6，对 GPTQ 的 2.3–4.9）。

</details>

<details class="interview" markdown="1">
<summary>SmoothQuant 怎样让 W8A8 可行？$\alpha$ 起什么作用？</summary>

SmoothQuant 把某个输入通道的激活除以一个数，同时把对应的权重乘回去。量化前，乘积不变。这样做是为了让激活更容易用 8 位表示，代价是权重更难量化。$\alpha$ 越大，转给权重的负担就越多。

激活的离群通道让 per-tensor 或 per-token 量化下的普通通道只剩两三个格子，而按输入通道给激活设 scale 又进不了 INT8 GEMM。SmoothQuant 做等价变换 $Y=(X\operatorname{diag}(s)^{-1})(\operatorname{diag}(s)W)$，$s_j=\max|X_j|^{\alpha}/\max|W_j|^{1-\alpha}$，把难度从激活挪给权重，$\operatorname{diag}(s)^{-1}$ 离线融进前一层。$\alpha=0.5$ 时两边每个通道的最大值都变成 $\sqrt{\max|X_j|\max|W_j|}$；教学例子里第 1 个通道的可用格子从约 3 个变成约 40 个，输出相对误差从 1.95% 降到 0.15%。$\alpha$ 太小激活难量化，太大权重难量化，OPT-175B 上 0.4–0.6 最好。

</details>

<details class="interview" markdown="1">
<summary>KIVI 为什么把 key 按通道、value 按 token 量化？只有这一种分法吗？</summary>

KIVI 观察到 key 里有少数固定通道幅值特别大，value 没有明显离群模式，而 attention 输出主要来自少数重要 token 的 value。key 按 token 量化时，一行的步长被离群通道撑大。4×4 的 2 bit 例子用每组的实数最小值作偏移量，不是精确保留零的整数 zero-point 方案。按这个约定，普通通道全变成同一个值，分数从 $[1.2,0.9,0.9,1.6]$ 变成 $[0.3,-0.1,-0.8,0.6]$；按通道量化时最大误差只有 0.067。$K$ 本身的相对误差 8.6% 对 0.6%，低估了分数被破坏的程度。KIVI 在 Llama-2-7B 上，2 bit 两者都按 token 时 GSM8K 只剩 0.83，KIVI-2 是 12.74（16 位 13.50）。但这不是通用规定：QuaRot 先旋转 key，再在每个 token、每个 head 内沿通道分组量化。分组要看变换后的分布和 kernel。部署时还要注意引擎的默认值：vLLM 不校准时 KV 的 scale 全是 1.0。

</details>

<details class="interview" markdown="1">
<summary>怎样评估一个量化模型能否投入使用？为什么只看准确率不够？</summary>

准确率几乎不变时，逐题仍可能有很多对错互换。Dutta 等测到，Llama2-70B-chat 的 GPTQ W4A16 在 MMLU 上只少 0.45 个点，翻转率却有 4.26%。需要检查三个方面：固定文本上的平均 KL 和 top-1 一致率，因为接近平局的位置一旦翻转，后文就会分叉；同一批题的配对比较，在 1,000 题、翻转 56 题、净变化 −0.4 的例子里，95% 区间约为 $[-1.87,+1.07]$ 个点；事先定义的数据切片，包括长上下文（4 bit 方法最多掉 59 个点）、非英语（日语自动指标 1.7% 对人工 16.0%）和数学推理。

还要记录校准数据是否与评测数据重叠、各部分的格式与 scale，以及引擎和 kernel。硬件不支持相应格式时，引擎会退回只压权重的方案。

</details>

## 自检

<div class="taste-check">
  <strong>可以用下面的问题检查理解：</strong>
  <ol>
    <li>给一个 70B 模型和一张 80 GB 的卡，BF16、FP8、INT4 g128 三种权重各占多少，剩下多少给 KV，batch 1 每个 token 的下限是多少？ <span class="qa-given">题设：按十进制 GB 算，运行时预留 4 GB。FP8 忽略元数据，INT4 每 128 个权重共享一个 16 位 scale。对放得下的格式，按 3,352 GB/s 估算只读一遍权重的耗时。</span></li>
    <li>为什么权重的输出通道 scale 能在 GEMM 之后乘回去，沿输入维度分组的 scale 却要在 kernel 里反量化，或者靠 Blackwell 的块缩放 MMA？</li>
    <li>MXFP4 用 E2M1 存元素。按 MX 规范 §6.3 的换算，先取不超过块内最大绝对值的最大 2 的幂，再除以 E2M1 能表示的最大 2 的幂 4。块内最大绝对值是 3.5 时，为什么 scale 是 0.5，读回的最大值却只有 3？MXFP8 训练配方为什么改成向上取整？</li>
    <li>128K 上下文、batch 3 时，只压权重和只压 KV，每步读的字节各降多少？为什么短上下文时结论反过来？ <span class="qa-given">题设：一批共读一次权重。权重从 16 GB 压到 8.5 GB；每条序列的 KV 从 16 GiB 压到 8 GiB。两种方案都和全 BF16 比。</span></li>
    <li>一次量化之后，你会记录哪些字段、报告哪几种指标和切片，才能让别人复现并相信“没掉多少”？</li>
  </ol>
</div>

## 参考论文

- [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877)：scale 与 zero-point 的仿射映射
- [A White Paper on Neural Network Quantization](https://arxiv.org/abs/2106.08295)：PTQ 与 QAT 的标准流程
- [LLM.int8()](https://arxiv.org/abs/2208.07339)：大模型激活里的系统性离群特征，混合精度分解
- [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433)：E4M3 与 E5M2
- [FP8 versus INT8 for efficient deep learning inference](https://arxiv.org/abs/2303.17951)：两种格式的误差与硬件代价
- [OCP Microscaling Formats (MX) v1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) 与 [Microscaling Data Formats for Deep Learning](https://arxiv.org/abs/2310.10537)：MXFP8、MXFP6、MXFP4、MXINT8
- [Introducing NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)：16 个值一组、E4M3 scale 的 4 位格式
- [GPTQ](https://arxiv.org/abs/2210.17323)：二阶误差补偿的训练后量化
- [AWQ](https://arxiv.org/abs/2306.00978)：按激活找重要通道并缩放
- [SmoothQuant](https://arxiv.org/abs/2211.10438)：把激活的量化难度挪给权重
- [QuaRot](https://arxiv.org/abs/2404.00456)：旋转后的 4 位权重、激活与 KV
- [MARLIN](https://arxiv.org/abs/2408.11743)：4 位权重乘 FP16 激活的 kernel 与 batch 的关系
- [KIVI](https://arxiv.org/abs/2402.02750)、[KVQuant](https://arxiv.org/abs/2401.18079)：KV cache 的按通道与按 token 量化
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)：细粒度 FP8 训练与累加精度
- [Recipes for Pre-training LLMs with MXFP8](https://arxiv.org/abs/2506.08027)、[Pretraining Large Language Models with NVFP4](https://arxiv.org/abs/2509.25149)：块缩放格式的训练配方
- [Accuracy is Not All You Need](https://arxiv.org/abs/2407.09141)：翻转与 KL 散度
- [“Give Me BF16 or Give Me Death”?](https://arxiv.org/abs/2411.02355)：Llama-3.1 上的大规模量化评测与部署建议
- [Does quantization affect models' performance on long-context tasks?](https://arxiv.org/abs/2505.20276)、[How Does Quantization Affect Multilingual LLMs?](https://arxiv.org/abs/2407.03211)、[Quantization Hurts Reasoning?](https://arxiv.org/abs/2504.04823)：长上下文、多语言与推理切片
