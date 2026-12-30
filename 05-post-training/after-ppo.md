# PPO、GRPO 与 DPO：反馈怎样变成一次更新

**中文** · [English](after-ppo.en.md)

> 阅读时间：约 23 分钟 · 类型：教学 · 最近审阅：2026-10

小囡（小孩）放学回来讲，今朝（今天）老师出了一道 17 × 24，小囡算对了。**算对一道题，值得表扬吗？**

![三张卡片：跟平时比，这类题平时十道对六道，今朝对了，比平常好；跟同组比，四个人两对两错，对的显得好，四个人全对就分不出；只比一对，没有分数，只晓得小囡比同桌好](assets/scene-test-score.svg)

要看跟啥比。这种题小囡平时十道只对六道，今朝对了，比平常好。同组四个小朋友两对两错，算对的那一半就显得好；可要是四个人都对了，这一道就看不出谁更好。老师有时连分数都不给，只讲一句“小囡比同桌算得清爽（清楚）”，这样也晓得（知道）该往哪边学。

<span id="ppo"></span>

## 先看反馈怎样进入训练 {#_1}

<!-- path:step -->

训练模型也是这样。模型算对了一道题，得了 1 分。这个分数算好吗？如果它平时只能拿 0.6 分，这次就超出了预期。可要是同一道题连答四次、次次都对，这 1 分就没法告诉我们哪份回答更好。

这就是理解 PPO 和 GRPO 的一个切口：**拿什么作比较？** 再换一种情况，手里只有「A 比 B 好」这条记录，连分数都没有。DPO 可以直接用这条记录训练。

### 同一道题，四份回答 {#_2}

让同一个模型算四次 $17\times24$，分别得到 A「408」、B「388」、C「$17\times(20+4)=340+68=408$」和 D「428」。

这道题不需要奖励模型。用程序核对最后的数，就能给出四个分数 $[1,0,1,0]$。为了看清每种方法怎么用这些信息，先把整条回答当作一个动作，暂时不加单独的 KL 惩罚项。

| 方法 | 对这些回答做什么？ | 这一次算出了什么？ |
| --- | --- | --- |
| PPO | 假设四份回答都是刚采样的。只看题目时，价值模型（critic）预计平均能拿到 0.6 分。 | 用实际得分减去预期：$R-V=[0.4,-0.6,0.4,-0.6]$。B 得了 0 分，低于预期，所以优势值是负的。 |
| GRPO | 仍用这四份新回答，不问 critic，直接看同组得分。 | 均值和总体标准差都是 0.5。减去均值再除以标准差，得到 $[1,-1,1,-1]$（略去极小的稳定项）。四份若同分，奖励这一项就分不出高低。 |
| 离线 DPO | 从这组回答里留下一条偏好记录：同一道题，A 优于 B。训练时读这条记录，不重新出题采样，也不用那四个分数。 | 比较当前策略和参考模型各自给出的 A 对 B 的概率比。两模型相同时，单对损失为 $-\log(1/2)=\log 2$；目标是让策略**相对更偏向 A**，不保证 A 本身的概率一定上升。 |

再看 A 和 C。两份都答对了，只有 C 写了过程。如果你还希望模型列出步骤，检查器得看过程，或者得有人明确选 C 而不选 A。眼下两份都得 1 分，偏好记录里又只有 A 和 B，换一种算法也补不出这条信息。

> 小囡的类比只管一件事：同一个“对”，好不好要看跟啥比。平时十道对六道，对应 critic 预计的 0.6，答对就是 R − V = 0.4；同组两对两错，对应 GRPO 算出的 [1, −1, 1, −1]；四个人全对，就是四份同分、分不出高低；老师只讲谁比谁好，对应 DPO 的一条偏好记录。类比没讲的有三点：GRPO 的“同组”是同一个模型把同一道题答四次，不是四个不同的小朋友；0.4 的优势值不代表下次答对的概率涨 40 个百分点；小囡写了过程、同桌只写了 408，老师只看最后的数，两人就一样，这就是上面 A 和 C 的例子，想要过程，检查器就得看过程。

表里 A 的优势值是 0.4，意思是它比预期多拿了 0.4 分，并不代表下次答对的概率要涨 40 个百分点。实际做逐 token 的 PPO，还要估计每个前缀的价值，计算回报，常用广义优势估计来分配信号。至于这条样本还能推动多大的更新，可以看 [PPO 的裁剪算例](rlhf/ppo-clipping.md#worked-update)。如果你想知道只有偏好对时怎么算损失，可以跳到 [DPO 的数值例子](#dpo-example)。

### 除了怎么打分，还要选什么？ {#three-decisions}

| 要决定什么 | 可以怎么选 | 不要混淆什么 |
|---|---|---|
| 谁打分？ | 人来选、奖励模型打分、程序验算、环境反馈 | RLVR 说的是结果能验证，不限定用哪种算法更新 |
| 跟谁比？ | 跟 critic 的预期比、跟同组回答比、直接比较一对回答 | 用同一个检查器打分，也可以分别训练 PPO 和 GRPO |
| 回答从哪来？ | 现场生成、复用以前采的回答、读固定的偏好数据 | 即使算法相同，生成和训练的时间也可能不同 |

<section class="method-map" lang="zh-CN" aria-labelledby="method-map-title" id="method-comparison">
  <header class="method-map-header"><span>放在一起看</span><strong id="method-map-title">怎么更新，和谁来打分，是两回事</strong></header>
  <p class="method-map-label"><span>01</span> 模型怎么学？</p>
  <div class="method-map-methods">
    <div class="method-map-card"><strong>PPO</strong><p>生成 → 打分 → 更新</p><dl><dt>比较什么</dt><dd>实际回报与价值估计的差别。</dd><dt>典型做法</dt><dd>训练一个价值模型（Critic），帮助估计优势。</dd></dl></div>
    <div class="method-map-card"><strong>GRPO</strong><p>同一道题，生成一组回答</p><dl><dt>比较什么</dt><dd>每个回答相对组内其他回答的表现。</dd><dt>省掉什么</dt><dd>不再单独训练 Critic，但仍要生成回答和打分。</dd></dl></div>
    <div class="method-map-card"><strong>离线 DPO</strong><p>已有回答对，知道更偏好哪一个</p><dl><dt>比较什么</dt><dd>两个回答相对参考模型的概率变化。</dd><dt>数据怎么来</dt><dd>用固定偏好数据训练，不在每次更新时重新采样回答。</dd></dl></div>
  </div>
  <p class="method-map-label"><span>02</span> 好不好，谁说了算？</p>
  <div class="method-map-feedback">
    <div><strong>PPO / GRPO</strong><p>可以由奖励模型打分，也可以用测试程序等验证结果。后者就是 RLVR 的思路，不限定必须用哪一种更新方法。</p></div>
    <div><strong>离线 DPO</strong><p>使用回答之间的偏好标签。标签可以来自人工或其他评审，但质量仍要检查。</p></div>
  </div>
  <p class="method-map-note">显存不能只按“几个模型”来算，还要看权重是否共享、哪些结果能缓存、哪些部分能卸载。</p>
</section>

回到乘法题。把「答案是不是 408」交给程序检查，就是可验证奖励的一个例子。用这种信号做强化学习叫 RLVR。我们既可以把分数交给 GRPO 做组内比较，也可以像第一行那样，拿它和 critic 的预期比。仅凭 RLVR 这个名字，你猜不出要训练几个模型，更算不出要用多少显存。

## PPO 里，谁在学习，谁在打分？ {#ppo_1}

<!-- path:step -->

假如问题变成「哪种讲法更容易懂」，程序就很难只靠核对一个数来打分了。经典的 PPO-RLHF 会用一个学过人类偏好的模型来评分。把它和前面的 critic 放在一起，容易混淆：一个看完回答才打分，另一个在回答还没写完时就得估计能拿多少分。

| 模型 | 训不训 | 干什么 |
| --- | --- | --- |
| 策略（Policy） | 训练 | 读入问题和已有前缀，给出下一个 token 的概率 |
| Critic | 训练 | 估计从当前状态继续生成的预期回报，作为比较的基线 |
| 奖励模型 | 冻结 | 读完问题和回答，给出分数 |
| 参考模型（Reference） | 冻结 | 提供原来的概率分布，用 KL 惩罚约束策略偏移 |

Critic 也要训练，除了前向和反向计算，还要保存优化器状态。它可以是独立的 value model，也可以和 Actor 共享 backbone、只增加 value head。所以表里列的是四种职责，不一定是四个常驻显存的完整模型。接下来的问题是：不用 Critic，能不能也得到有用的比较标准？

## 不用 Critic，baseline 从哪里来？ {#critic}

<!-- path:step -->

还记得开头的 0.6 吗？如果没有 critic 给出这个预期，我们手里仍有四个分数。用全部四份的平均分作比较，和只拿另外三份作比较，算出来的结果就不同。以 A 为例，前者的平均分是 $1/2$，后者是 $(0+1+0)/3=1/3$。

不过，critic 除了给出降低方差的基线，还能在 TD 和 GAE 中用下一步的价值估计来推算当前的目标，这叫自举（bootstrapping）。如果任务只关心整条回答最后得几分，可以先试试用同题样本做比较。可要是中间调用了好几次工具，直到最后才知道成败，就还得考虑信用分配：到底哪一步起了作用？

| 算法 | 比较信号怎么得到 | 代价与检查点 |
| --- | --- | --- |
| **GRPO** | 同一提示采一组回答；奖励减组均值，再除组标准差 | 每个提示要采多个回答，采样成本上去了 |
| **RLOO** | 留一法：某个样本的基线 = 其余样本奖励的均值 | 同样要多采样；常见形式用整条回答的优势，不另学各前缀的 value |
| **REINFORCE++** | 用包含 KL 惩罚的 return 构造优势，再做 batch 归一化 | 不训练 value；需检查 return、KL 和归一化范围 |

这些方法不再依赖独立训练的 value model，但并没有消除估计误差。省下的训练状态，要和额外采样、信号方差及任务结构一起比较。表中 REINFORCE++ 对应[首版论文 §3](https://arxiv.org/html/2501.03262v1#S3)；batch 归一化不是另一个训练出来的 baseline，也不保证梯度无偏或训练稳定。

截至 2026-10，arXiv 上的最新版是 [v9（2025-11-10）](https://arxiv.org/abs/2501.03262v9)，标题改为 “…with Global Advantage Normalization”。这一版增加了 “REINFORCE++ w/ baseline” 变体：同一 prompt 采多份回答，先减组内平均奖励，再在整个 batch 上归一化，KL 改成单独的损失项（v9 §3.2）。

RLOO 的基线写出来是这样，$k$ 是同一提示下的采样数：

$$\hat A_i = r_i - \frac{1}{k-1}\sum_{j \neq i} r_j$$

[Back to Basics §2.2–2.3](https://arxiv.org/html/2402.14740v1#S2.SS2)把整条生成当作一个动作，但不等于 token 不接收梯度：整条回答的 log-prob 是各 token 条件 log-prob 的和，同一个优势会乘到这些项上。它没有单独估计“哪一步比预期更好”。留一基线的无偏性还依赖同 prompt 下独立采样等条件，不能套到任意相关样本上。

该论文在特定的预训练模型和偏好任务上比较了这些简化，不意味着所有任务都不需要 Critic 或 GAE。

想把留一基线算清楚，可以接着读 [RLOO：用同题的其他回答做比较](rloo.md)。那里用三份回答说明为什么要排除自己的分数，再推导它与减组均值的关系，并区分基线、标准差归一化和 clipping。

### GRPO 怎样算出每份回答的优势？ {#grpo-advantage}

标准 GRPO 不用单独训练 critic。它把同一道题的其他回答也拿来打分，用组内平均分作基线。省下了训练价值模型的开销，但每道题仍要生成、评估多份回答。

先看 A。它得了 1 分，比组内平均分多 0.5 分。组内标准差恰好也是 0.5，所以 A 高出一个标准差。B 则低了一个。开头的 $[1,-1,1,-1]$ 就是这么来的。

把四份回答换成同一道题的 $G$ 份回答，分数记作 $R_1,\ldots,R_G$。常见的做法是先给整份回答算一个优势值：

$$\hat A_i=\frac{R_i-\mu_R}{\sigma_R+\varepsilon}.$$

这里 $\mu_R$ 是组内均值，$\sigma_R$ 是总体标准差（分母为 $G$）。上面的心算忽略了防止除零的小量 $\varepsilon$。有些实现用样本标准差，复算时要注意分母。打分的可以是人、奖励模型、数学验证器、单元测试、代码执行环境或格式检查器。

如果四份回答只有一份答对，均值和标准差都会变。[下一组算例](#group-example)会把 `[0, 1, 0, 0]` 的每一步写出来。

这里的 group 是**同一个策略对同一道题采样出的多份回答**，不是几个模型组成一个团队。比较之后更新的仍是同一个策略；并不是让组里每一份回答都变得更可能。

<!-- widget:step-grpo-baseline -->

常见 GRPO 实现把同一回答的 sequence-level advantage 广播给该回答里的 token，再使用 PPO-style clipped objective：

$$
\rho_{i,t}(\theta)=
\frac{\pi_\theta(o_{i,t}\mid q,o_{i,<t})}
{\pi_{\mathrm{old}}(o_{i,t}\mid q,o_{i,<t})},
$$

$$
\begin{aligned}
c_{i,t}&=\operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon),\\
s_{i,t}&=\min(\rho_{i,t}\hat A_i,\;c_{i,t}\hat A_i),\\
J_{\mathrm{GRPO}}&=\frac{1}{G}\sum_i\frac{1}{|o_i|}\sum_t s_{i,t}.
\end{aligned}
$$

这里 $G$ 是同一 prompt 的回答数，$|o_i|$ 是第 $i$ 条回答的有效 token 数；$J$ 是要最大化的策略目标，代码通常最小化 $-J$。[DeepSeekMath 原论文 §4.1](https://arxiv.org/html/2402.03300v3#S4.SS1)还加入相对于 Reference 的 KL 项；有的配方干脆去掉它，例如 [DAPO](dapo.md)。截至 2026-10，[TRL v1.16.0 的 GRPOTrainer](https://huggingface.co/docs/trl/v1.16.0/en/grpo_trainer) 默认 `beta=0.0`（不加载 Reference）、`loss_type="dapo"`（按全局有效 token 数归一化，不是上式的先按回答平均），用 vLLM 生成时还默认打开重要性采样修正（`vllm_importance_sampling_correction=True`）。GRPO 主要省掉的是 learned value baseline，不是 rollout、reward 或 policy ratio。具体框架的 loss reduction、KL 系数和更新次数都要单独看，不能只读算法名。

| | PPO baseline | GRPO baseline |
| --- | --- | --- |
| 来源 | Critic 学出的 $V_\phi(s_t)$ | 同 prompt 的组内 reward statistics |
| 粒度 | 可随生成前缀/token 改变 | 常见形式对整条 response 给一个相对 advantage |
| 主要成本 | 训练 value function | 每个 prompt 要做多次 rollout |
| 典型风险 | Critic 拟合不准或训练不稳 | 组内缺少奖励差异，采样没有学习信号 |

### 四份回答，只有一份答对 {#group-example}

比如，同一道代码题，模型生成了四份实现，只有第二份通过当前测试集。若通过得 1 分、否则得 0 分，reward 就是 `[0, 1, 0, 0]`。这是教学例子，不是实验结果；通过当前测试，也不等于证明程序在所有输入上都正确。

采用组内总体标准差（分母为组大小 $G$），暂时省略稳定项 $\epsilon$：

$$
\begin{aligned}
\bar r &= \frac{1}{G}\sum_i r_i,\\
s &= \sqrt{\frac{1}{G}\sum_i(r_i-\bar r)^2},\\
\hat A_i &= \frac{r_i-\bar r}{s+\epsilon}.
\end{aligned}
$$

<!-- path:result -->

均值是 $0.25$，标准差约为 $0.433$。通过测试的那份实现得到约 $1.732$ 的 advantage，其余各为 $-0.577$。

这不是逐行认定哪些代码有用，而是**按当前评分标准，这一组里哪个结果比平均更好**。

```python
import math

rewards = [0.0, 1.0, 0.0, 0.0]
mean_reward = sum(rewards) / len(rewards)
variance = sum((reward - mean_reward) ** 2 for reward in rewards) / len(rewards)
deviation = math.sqrt(variance)
advantages = [(reward - mean_reward) / deviation for reward in rewards]
assert math.isclose(advantages[1], math.sqrt(3))
assert math.isclose(sum(advantages), 0, abs_tol=1e-12)
print([round(advantage, 3) for advantage in advantages])
```

如果四份回答的奖励都一样，比如全对或全错，GRPO 减去组内均值后，每份回答的优势值都是 0。光看奖励，策略就不知道该多生成哪一种回答。不过，KL 等其他项仍可能贡献梯度。这种组在一批里有多常见、怎样补采，见 [DAPO 的动态采样](dapo.md#dynamic-sampling)。

### Reward、advantage、loss：三个数各管什么？ {#reward-to-update}

刚才通过测试的回答拿到了 1 分，为什么训练时又出现了 `1.732`？前者记录测试结果，后者描述这份回答在当前组里的相对表现。真正更新参数时，还要看模型给这份回答的概率变了多少。

<figure class="worked-update" lang="zh-CN" id="grpo-signal-path">
  <figcaption>沿用刚才的四份回答 · 只看通过测试的那份。</figcaption>
  <ol>
    <li><small>1 · 奖励（reward）</small><strong>测试通过，得 1 分</strong><span>这是当前测试的评分，还没有和其他回答比较。</span></li>
    <li><small>2 · 优势（advantage）</small><strong>组内比较：≈ 1.732</strong><span>在 [0, 1, 0, 0] 中高于平均。换一组回答，这个数也可能变。</span></li>
    <li><small>3 · 进入更新</small><strong>还要看概率比</strong><span>用当前模型与采样时的旧策略比较，再结合 clipping 等设置计算目标。</span></li>
  </ol>
</figure>

只挑这份回答中的一个 token 来算：给定同样的 prompt 和此前的回答前缀，旧策略给它 `0.20` 的概率，当前模型给 `0.26`，概率比就是 `1.3`。不是拿 reward 去除，也不是拿 Reference 的概率作分母。

假设 clipping 范围是 `[0.8, 1.2]`。这里的 advantage 为正，裁剪目标取 `1.3 × 1.732` 与 `1.2 × 1.732` 中较小的一项，约为 **2.078**。这是要最大化的单 token policy 目标；改成最小化的 loss 时取负号。它不是整个 batch 的 loss，也没包括 KL 等其他项。[DeepSeekMath §4.1.1–4.1.2](https://arxiv.org/html/2402.03300v3#S4.SS1)

<details markdown="1">
<summary>算一下：继续提高概率，这个目标还会变大吗？</summary>

```python
import math

def clipped_policy_term(ratio, advantage, epsilon=0.2):
    clipped_ratio = min(max(ratio, 1 - epsilon), 1 + epsilon)
    return min(ratio * advantage, clipped_ratio * advantage)

advantage = math.sqrt(3)
old_probability, current_probability = 0.20, 0.26
ratio = current_probability / old_probability
objective = clipped_policy_term(ratio, advantage)
loss_term = -objective
assert math.isclose(objective, 1.2 * math.sqrt(3))
assert math.isclose(clipped_policy_term(1.6, advantage), objective)
print(round(objective, 3), round(loss_term, 3))
```

把概率比从 `1.3` 提到 `1.6`，这一个正 advantage 项的值不再增加。但 clipping 不是把整个模型的变化锁死：其他 token、共享参数以及其他损失项仍然会影响更新。负 advantage 也不能照搬“超过上界就不动”的解释，见 [PPO clipping](rlhf/ppo-clipping.md)。

</details>

这里有两个容易认错的角色。**旧策略（old policy）**生成这批回答，留下的 log-prob 用于概率比；**参考模型（Reference）**在启用 KL 约束时提供比较基准。两者可能在某个时刻权重相同，作用却不同。用 log-prob 实现时，概率比是 `exp(current_logp - old_logp)`，不是两个 log-prob 相除。采样设置若改变了生成分布，也要确认这些概率对应哪种分布。

Reference 也不是训练数据或标准答案。给定同一段 prompt 和回答前缀，当前策略可能对两个候选 token 给出 `[0.8, 0.2]`，Reference 给出 `[0.5, 0.5]`。KL 比较的是这两份条件分布，不是拿生成文本和数据集直接算“距离”。完整求和与采样估计有什么不同，见 [KL 的两 token 算例](rlhf/kl-estimators.md#two-tokens)。Reference 在一次优化期间固定；若某个算法在外层迭代刷新它，应单独记录刷新时机，不能默认整场训练永远不变。

再回头看那 1 分：它只说明当前测试通过了。Advantage 给出相对信号，概率比与裁剪决定它如何进入目标；三者都不保证下一次生成一定答对。验证效果，仍要看没有用于训练的新题。

## Loss 是 0，为什么模型还能学？ {#zero-loss-gradient}

<!-- path:optional -->

一组回答有好有坏，训练日志里的 policy loss 却是 0，看起来像没有信号。先别急着改代码：**相互抵消的是几个数，不一定是它们对参数的梯度。**

把问题缩到两个单 token 回答 A、B。采样时各有 50% 的概率，奖励分别是 1、0；为便于手算，使用优势 `[1,-1]`。只用一个参数 $\theta$ 控制概率：$p(A)=\sigma(\theta)$，$p(B)=1-p(A)$。旧概率固定为 0.5。

刚开始 $\theta=0$，两个 ratio 都为 1，尚未进入裁剪的平坦区。要最小化的策略 loss 是：

$$\begin{aligned}
\mathcal L(\theta)&=-\tfrac12\big[2p(A)-2(1-p(A))\big]\\
&=1-2\sigma(\theta),\\
\mathcal L(0)&=0,\qquad \mathcal L'(0)=-0.5.
\end{aligned}$$

Loss 为 0，斜率却不是 0。用学习率 0.2 做一次普通梯度下降，$\theta$ 变成 0.1，A 的概率约为 **0.525**。这只是手工构造的两动作检查，不是一次语言模型训练实验。

这里最容易写错的是分母。`logp - old_logp.detach()` 在刚采样后数值上可以为 0，但分子仍可导；写成 `logp - logp` 则把同一条计算路径减掉，梯度也一起消失。只做一次更新时可以用当前值的 detached 副本；如果复用这批数据多次，必须保留当初的副本，不能每次重算分母。

<details markdown="1">
<summary>用几行 PyTorch 看看这个零 loss</summary>

```python
import torch

theta = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
logits = torch.stack((theta, torch.zeros_like(theta)))
logp = logits.log_softmax(dim=-1)
old_logp = logp.detach().clone()
advantages = torch.tensor([1.0, -1.0], dtype=torch.float64)
loss = -((logp - old_logp).exp() * advantages).mean()
loss.backward()
assert abs(loss.item()) < 1e-12
assert abs(theta.grad.item() + 0.5) < 1e-12
```

这段只看第一次更新，ratio 是 1，裁剪还没起作用。配套的 [PyTorch CPU 脚本](code/policy_gradient_checks.py)用完整的 `min + clamp` 目标核对 loss 和梯度。它还会跑下面那对长短回答：把填充位放上 `NaN`，确认这些位置的梯度是 0。先按回答平均，loss 是 0；按有效 token 平均，loss 是 0.5。不需要模型、采样服务或 GPU。

</details>

### 哪些条件变了，初始 loss 就未必是 0？ {#zero-loss-assumptions}

上面的抵消依赖于**完整组、组内中心化、相同 ratio 和所用的平均方式**，不是 GRPO 每次运行都会成立的性质：

| 情况 | 会发生什么 |
| --- | --- |
| 同一组奖励完全相同 | 所有 advantage 都是 0，这次 policy-gradient 项确实没有信号；与“正负项抵消”不同 |
| 把完整组拆到不同 minibatch / rank | 局部日志不一定均值为 0；不要要求每个小批次都显示 0 |
| 两条回答长度分别为 1、3，优势为 `[1,-1]` | ratio 都为 1 时，先各自平均再平均得到 loss 0；按 4 个有效 token 平均得到 0.5 |
| 当前策略等于 old，但不等于 Reference | 策略项可能是 0，KL 项不一定是 0；每轮刷新 old 并不会同时重置 Reference |
| 换了采样温度、推理后端，或用了异步旧轨迹 | 权重文件相同也不保证保存的 log-prob 与训练端一致，先查 ratio 为什么偏离 1 |

长度算例对应的是两种不同的目标，不能靠改日志把它们“修”成相同值。[Dr. GRPO](https://arxiv.org/html/2503.20783v1#S3)讨论了长度与组内标准差带来的权重变化；[TRL 的 loss types](https://huggingface.co/docs/trl/grpo_trainer#loss-types)也区分多种聚合方式。检查配置中的 `loss_type` 和实际 mask，比猜初始 loss 应该是多少更有用。

日志至少把 policy loss、KL、有效 token 数、组内奖励方差和梯度范数分开看。Loss 接近 0 既不证明模型没学，也不证明已经收敛。接下来若想问“被 clip 的 token 还会动吗”，看[完整梯度算例](rlhf/ppo-clipping.md#clipped-token-gradients)；数据为何叫 old，则看[一组回答的生命周期](rlhf/on-off-policy.md#grpo-data-lifecycle)。

## 换成组内比较以后，要注意什么？ {#critic_1}

<!-- path:step -->

省去一个模型，不等于省去了判断好坏这件事。现在比较标准来自这一组回答，新的问题也就出在这里。

**问题一：组内奖励没有差异时，基线不含信息。**
一组回答全对或全错，例如 $R=[0,0,0,0]$，减去组内均值后 advantage 都是 0；带有 $\varepsilon$ 的实现避免了除零，但创造不出相对信号。这一组对 policy-gradient 项**不产生有效梯度**。这种组有多常见、过滤它们要多花多少采样，见 [DAPO 的动态采样](dapo.md#dynamic-sampling)。

**问题二：归一化引入偏置。**
除以组内标准差会改变不同 prompt 的相对权重；按回答长度平均又会改变不同长度的 token 权重。[Dr. GRPO](https://arxiv.org/abs/2503.20783)分析了这些偏置。是否改善你自己的任务，仍要按相同采样与评估预算比较，不能把去掉归一化当成普遍正确的修复。

**问题三：同样的 ratio 上界，对低概率 token 意味着什么？**
PPO 在部分分支截平 surrogate 的收益，不是把实际概率比硬限制在区间里。相同乘法上界对低概率 token 对应的绝对增量更小；放宽上界可能改变探索，但熵下降有多种原因，不应只凭一条曲线归因。

**问题四：序列级的损失稀释长回答。**
先在每条回答内部平均、再对回答平均时，一个 1000 token 的回答和一个 50 token 的回答总权重相同。前者每个 token 的 loss 权重只有后者的 1/20；实际梯度大小还取决于 advantage 和模型。若重要的推理步骤集中在长回答里，这种加权方式值得检查，但回答长本身不代表推理更好。

**问题五：同一回答的 token 共用一个 advantage。**
终局 reward 由此进入每个 token 的 loss，但答对一道题，不等于中间每一步都对。把一个序列的 reward 传给所有 token，是一种训练估计方式，不是逐步因果归因。[TRL 的 GRPO 文档](https://huggingface.co/docs/trl/grpo_trainer)列出了 reward scaling、KL 和 loss aggregation 的不同选择；同样叫 GRPO，组内标准差、长度归一化和 KL 的处理也可能不同，读代码时要把这些设置记下来。

DAPO 围绕采样、clipping、token 权重和超长回答做了组合调整。柔性长度惩罚没有取消生成长度上限，也不等于去掉组内标准差。详细算例见 [DAPO：采样、长度和 clipping](dapo.md)。

## DPO：直接用偏好对训练 {#rl}

<!-- path:step -->

DPO 换了一个做法：在标准的离线训练阶段，**不需要显式 Reward Model、Critic 或在线 rollout loop**。

比如问“用一句话解释过拟合”。一个回答是“模型连训练样本里的偶然细节也学了进去，遇到新数据反而表现变差”，另一个说“模型还没学会训练数据”。标注者选前者。DPO 直接学习这组**相对偏好**，不必先让一个奖励模型分别给两句话打分。学到这一对，也不代表遇到任何新问题都会选对。

每条数据是 $(x,y_w,y_l)$：prompt、chosen 和 rejected。定义两条回答相对于冻结 Reference 的 log-probability 变化：

$$
\Delta_w=\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)},
$$

$$
\Delta_l=\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}.
$$

DPO 优化：

$$
\mathcal L_{\mathrm{DPO}}
=-\log\sigma\!\left(\beta[\Delta_w-\Delta_l]\right).
$$

不用死记展开式。它只要求：

**相对于 Reference，让 chosen 的提升大于 rejected 的提升。**

这里的 Reference 是**冻结的参考模型，不是一条标准答案**。它会给数据里的两份回答分别算概率，作为比较的起点；并不需要再生成一份回答供我们模仿。哪份更好，仍由偏好标签决定，不由 Reference 决定。

沿用上面的“解释过拟合”：把同一条 prompt 和同一份回答分别交给当前模型、参考模型，就能比较这份回答相对起点变得更可能还是更不可能。DPO 再比较 preferred 和 rejected 的这两个变化。[原论文 §4](https://arxiv.org/html/2305.18290v3#S4)

### 算一对回答的 loss {#dpo-example}

假设当前模型给 preferred / rejected 的序列 log-prob 分别是 $-2,-4$，Reference 都是 $-3$。这些是假设数字，数值越大，表示模型给这份回答的概率越高：

<figure class="worked-update worked-update--pairs" lang="zh-CN" id="dpo-score-changes">
  <figcaption>同一份回答，在参考模型和当前模型下的 log-prob。</figcaption>
  <ol>
    <li><small>更受偏好的回答</small><strong>−3 → −2</strong><span>参考模型 → 当前模型<br>相对变化：+1</span></li>
    <li><small>较差的回答</small><strong>−3 → −4</strong><span>参考模型 → 当前模型<br>相对变化：−1</span></li>
  </ol>
</figure>

<!-- path:result -->

两种变化再相减，分差是 $1-(-1)=2$。取 $\beta=0.2$，送进 sigmoid 的值就是 $0.4$，loss 约为 $0.513$。如果当前模型和 Reference 相同，两边的变化都为零，loss 就是 $\log 2\approx0.693$；这不要求它原本给两份回答的概率相等。

<details markdown="1">
<summary>用 Python 核对这个数</summary>

```python
import math

chosen_logp, rejected_logp = -2.0, -4.0
reference_chosen, reference_rejected = -3.0, -3.0
beta = 0.2
relative_gap = (chosen_logp - reference_chosen) - (rejected_logp - reference_rejected)
preference_logit = beta * relative_gap
loss = math.log1p(math.exp(-preference_logit))
assert math.isclose(preference_logit, 0.4)
assert math.isclose(loss, 0.5130152523999526)
assert loss < math.log(2)
print(round(loss, 4))
```

</details>

这里用了温和的数值，便于手算；生产实现应使用数值稳定的 `logsigmoid` / `softplus`。标准序列 log-prob 是回答 token 的 log-prob 之和，要正确处理 prompt、padding 和 EOS。随意改成 token 均值，就不再是完全相同的目标。[TRL DPO 文档](https://huggingface.co/docs/trl/dpo_trainer)可用来对照实际的数据格式和损失实现。

### 为什么不用单独训练 Reward Model？ {#dpo-derivation}

Bradley–Terry 偏好模型写成

$$
\begin{gathered}
\Delta r=r(x,y_w)-r(x,y_l),\\
P(y_w\succ y_l\mid x)=\sigma(\Delta r).
\end{gathered}
$$

再看固定惩罚系数 $\beta>0$ 的 KL 正则化奖励目标：

$$
\max_\pi\ \mathbb E_{x\sim\mathcal D}
\left[\mathbb E_{y\sim\pi(\cdot\mid x)}r(x,y)
-\beta D_{\mathrm{KL}}\!\left(\pi(\cdot\mid x)\|\pi_{\mathrm{ref}}(\cdot\mid x)\right)\right].
$$

这里的 KL 是目标中的惩罚项，不是预先指定半径的硬约束。若把优化范围看成 Reference 支持集内的所有策略分布，并假定 $0<Z(x)<\infty$、相关期望有定义，最优策略满足：

$$
\begin{gathered}
\pi^*(y\mid x)=\frac{\pi_{\mathrm{ref}}(y\mid x)}{Z(x)}\\
{}\times\exp\!\left(\frac{r(x,y)}{\beta}\right).
\end{gathered}
$$

若改成 $\mathbb E_x D_{\mathrm{KL}}(\pi\|\pi_{\mathrm{ref}})\leq\delta$ 的硬约束问题，$\beta$ 要作为与该约束匹配的拉格朗日乘子处理；任意固定的 $\beta$ 不保证满足预先给定的 $\delta$，更不保证每一步神经网络更新都在这个半径内。[原论文式 3、附录 A.1](https://arxiv.org/html/2305.18290v2#A1.SS1)的闭式推导实际使用的是上面的惩罚目标。

把最优策略反过来写，得到 $r(x,y)=\beta\log[\pi^*(y\mid x)/\pi_{\mathrm{ref}}(y\mid x)]+\beta\log Z(x)$。代回 Bradley–Terry：比较同一 prompt 的两个回答时，$\beta\log Z(x)$ 在 reward difference 中抵消，$\Delta r$ 就只剩 $\beta$ 乘以两份回答的 policy/reference log-ratio 之差。

接着用正在训练的 $\pi_\theta$ 代替 $\pi^*$，再对偏好数据集取负对数似然的平均，就得到上面的 $\mathcal L_{\mathrm{DPO}}$。因此奖励概念没有消失，而是被**隐式吸收进 policy objective**。

这段推导来自 [DPO 原论文 §4](https://arxiv.org/html/2305.18290v2#S4)。它依赖奖励目标、偏好模型和支持条件；并不是证明了“所有人的真实偏好都长这样”，也不保证有限神经网络和有限数据能找到全局最优。

### DPO 和 SFT 到底差在哪 {#dpo-sft}

如果 A 是 chosen、B 是 rejected：

$$
\mathcal L_{\mathrm{SFT}}=-\log\pi_\theta(A\mid x)
$$

只告诉模型“A 值得模仿”；DPO 同时看到 A 和 B，学习的是“A 相对 B 更受偏好”。chosen 不必是唯一完美答案，原始二元偏好也通常只提供 $A>B$ 的顺序，而不直接告诉模型好多少。

$\beta$ 同时参与相对 Reference 的 KL 正则化关系和 preference logit 的尺度。把它机械记成“越大越保守”容易出错：不同推导约定、loss 实现和数据尺度会影响观察到的训练行为，最好先写清公式和代码库定义，再讨论调大调小。

标准离线 DPO 使用**固定的偏好对**。策略会变，数据不会自动跟着变，因此可能漏掉当前 policy 的新失败；分布错配是否变大，要实际测，不是必然单调增加。Online DPO 和迭代式数据刷新会重新收集反馈，所以“DPO 只能离线”不是整个算法家族的边界。

### 相对更好，不等于概率一定上升 {#relative-not-absolute}

用三类输出做一个小检查：

| 输出 | Reference 概率 | 当前概率 |
| --- | --- | --- |
| chosen | 0.4 | 0.3 |
| rejected | 0.3 | 0.1 |
| 其余输出合计 | 0.3 | 0.6 |

<!-- path:result -->

chosen 的概率下降了，但 rejected 降得更多。相对 Reference 的概率比之比为 $(0.3/0.1)/(0.4/0.3)=2.25$。取教学值 $\beta=1$，这对数据的 DPO loss 从 $\log 2\approx0.6931$ 降到 $\log(1+1/2.25)\approx0.3677$。

这不是一次真实梯度更新的轨迹，而是两组合法分布的对照：**偏好损失更低，不保证 chosen 的绝对概率更高**。这正是相对目标和只模仿 chosen 的区别。目标定义见 [DPO 原论文 §4](https://arxiv.org/html/2305.18290v2#S4)。

两个后续修补：

- **IPO** — 使用不同的偏好目标，使相对 log-ratio 拟合有限的目标间隔；不是简单在 DPO 后面加一个通用正则项。[原论文](https://arxiv.org/abs/2310.12036)
- **KTO** — 可以用非成对的 desirable / undesirable 标签；数据形式更灵活，但成本仍取决于实际标注流程，不能保证一定更便宜。

## RLVR：让程序检查答案 {#_3}

<!-- path:step -->

数学题可以核对答案，代码可以跑测试。有可靠检查器时，可以直接把结果变成 reward，不必为这部分反馈另训 Reward Model。[DeepSeek-R1-Zero 的奖励设置](https://arxiv.org/html/2501.12948v1#S2.SS2.SSS2)就是一个例子；这说的是奖励来源，并没有指定必须用 PPO 还是 GRPO。

“程序是确定的”和“程序检查得完整”是两回事：一个永远输出 `[1, 2, 3]` 的“排序函数”，能通过只含 `[3, 1, 2]` 的测试。[可验证奖励](verifiable-rewards.md)从这个例子出发，逐项拆开验证器漏验了什么。现实里的漏洞还可能在答案提取、空测试集、异常返回值和超时处理。**优化器只收到你给的分数，不会自动补全你没写出来的需求。**确定性 verifier 能减少一些主观打分误差，却不能消灭 specification gaming。[Anthropic 的受控研究](https://www.anthropic.com/research/reward-tampering)也提醒我们：奖励和真实目标之间的缝隙可能被利用；这不是所有训练都会发生的必然结果。

所以至少分开训练检查器与独立评估：保留未用于训练的题目和边界用例，检查新的输入类型，必要时加入人工抽查。只换一道题、却保留同一个有漏洞的检查逻辑，并不够独立。

RLVR 适合有可验证结果的部分。复杂任务也可以混合程序检查、人工判断和 learned reward，不必把所有要求硬塞进同一个检查器。

## 一张表收尾 {#_4}

<!-- path:step -->

| | 典型训练数据 | 显式 Reward | Critic | 训练时 rollout | 核心取舍 |
| --- | --- | --- | --- | --- | --- |
| PPO | prompt + 当前/近期 policy 的回答 | RM、规则或环境 | 通常使用 | 需要 | 可在线收集反馈；常见配置需协调采样、打分与 Actor–Critic 更新 |
| GRPO | prompt + 同题一组回答 | RM、verifier 或环境 | 不需要 | 需要，而且每题多次 | 省 Critic；依赖组内差异并增加生成成本 |
| DPO | 固定 chosen/rejected pairs | 不显式调用，reward difference 隐含在 loss 中 | 不需要 | 标准离线训练不需要 | 少了在线采样环节；仍受标签、覆盖和优化设置影响 |

再看扩展方法，就不必只数“少了几个模型”：RLOO 改的是 baseline 的估计，REINFORCE++ 使用 batch statistics，RLVR 改的是奖励来源，DAPO 则调整了采样、clipping、token weighting 和超长回答的处理。这些选择不全在同一层，也不一定互斥。

## 怎么选 {#_5}

<!-- path:step -->

<span id="ppogrpodpo"></span>

| 眼下的条件 | 值得先试什么 | 比较时别忘了什么 |
|---|---|---|
| 已有质量不错的静态偏好对 | 标准 DPO 作为基线 | 标注一致性、数据覆盖、held-out preference accuracy 与任务结果 |
| 能生成新回答，并能稳定打分 | PPO 或 GRPO | 相同生成预算、reward 质量、Critic 成本或组内有效信号 |
| 任务有可靠的自动验证办法 | 把 verifier 接入合适的 RL 方法 | 检查器覆盖、投机解、独立测试与推理成本 |
| 多轮环境中有延迟反馈 | 明确状态、终止和 credit assignment，再选更新方法 | 不要把整段轨迹粗暴当成互不相关的回答 |

不用急着问哪个名字更新。先画出数据怎么来、奖励由谁给、loss 怎么算、谁负责最后验收。算法换了以后，这四件事能说清楚，才算真的知道自己换了什么。

<details class="interview" markdown="1">
<summary>第一步：奖励能不能被自动验证？</summary>

**能验证时，优先考虑 verifier / RLVR。** 数学答案、代码测试、结构约束等可以由程序稳定判断，不必先拟合一个 Reward Model。但仍要审计 verifier 是否只检查最终答案、是否存在测试漏洞，以及它是否真的代表产品目标。

</details>

<details class="interview" markdown="1">
<summary>第二步：训练时能不能持续从当前 policy 采样？</summary>

只有静态 chosen/rejected pairs 时，DPO 系通常最直接，但要接受覆盖不足与 distribution mismatch。能够持续 rollout、获得 reward 或环境反馈时，PPO / GRPO 一类 online method 能发现当前 policy 的新失败；代价是生成计算、系统复杂度和训练方差都更高。

</details>

<details class="interview" markdown="1">
<summary>第三步：真正的资源或优化瓶颈是什么？</summary>

Critic 的显存、计算或训练稳定性是瓶颈时，考虑 GRPO、RLOO 等 critic-free 方法。长回答被稀释、低概率 token 难以恢复或 entropy 持续下降时，再考虑 DAPO 的 token-level loss、Clip-Higher、动态采样和长度处理。不要先挑算法名，再回头勉强适配数据。

</details>

顺序是：**先看 feedback 是否可靠，再看能否形成 online loop，最后看系统瓶颈。**

## 选择算法时检查什么 {#_6}

<details class="interview" markdown="1">
<summary>1. Reward 是 learned 还是 verified？分别监控什么？</summary>

Learned Reward Model 要监控 reward hacking、长度偏好、风格捷径以及与人工判断的相关性是否随 policy 漂移。Verifier 要审计 specification gap：测试是否覆盖真实要求、只验最终答案是否奖励了猜测、模型能否钻格式或执行环境的漏洞。

</details>

<details class="interview" markdown="1">
<summary>2. GRPO 中有多少组全对或全错？ <span class="qa-given">题设：每题采样 4 次，三组奖励分别为 [1,1,1,1]、[1,0,0,1]、[0,0,0,0]。给出组数和占比。</span></summary>

第一组全对，第三组全错，合计 2 组，占 $2/3$。只有第二组里有高低分之分，能看出同一道题的哪条回答更好。

直接记录 zero-variance group rate（为什么这些组没有信号，见上文问题一）。比例过高时，可以调整题目难度、增加组大小、改善 reward 分辨率，或用 dynamic sampling 过滤无信息组；但过滤也会改变训练数据分布，需要同时监控。

</details>

<details class="interview" markdown="1">
<summary>3. Reward 与长度归一化引入了什么偏置？</summary>

同时画 reward、正确率、response length、entropy 和每组 reward variance 的训练曲线。按组标准差归一化会让低方差组获得不同尺度的权重；按 response 长度平均则可能稀释长序列 token。若长度持续增长但正确率不涨，模型可能在优化归一化或 reward 的捷径。

</details>

<details class="interview" markdown="1">
<summary>4. 长回答的 token 梯度是否被短回答压过？</summary>

先确认 loss 是 per-sequence mean 还是全 batch 的 per-token aggregation。若每条 response 总权重相同，1000-token 回答中的单个 token 通常比 50-token 回答中的 token 分到更小权重。需要长推理时，可考虑 token-level loss aggregation，并分别报告按 response 和按 token 的指标。

</details>

<details class="interview" markdown="1">
<summary>5. DPO 偏好数据来自哪个 policy？为什么重要？</summary>

记录数据生成 checkpoint、sampling temperature、解码约束和标注时间。模型变了，旧 pair 可能没包含它现在会犯的新错误；但不能只凭 policy 偏离多远，就判断数据覆盖得好不好。先用 held-out prompt 找出实际缺口，再决定是否重新采样、标注，或转向 iterative / online preference loop。

</details>

## 能否两分钟讲清楚 {#_7}

<details class="interview" markdown="1">
<summary>请写出 PPO、GRPO 与 DPO 最关键的三个式子。</summary>

用 Monte Carlo return 时，PPO 的优势可写成 $\hat A_t=G_t-V_\phi(s_t)$；GAE 则另有 bootstrapping。Clipped surrogate 会截平部分收益，**不保证一次更新后的 ratio 或 KL 被硬性限制**。GRPO 常用 $\hat A_i=(R_i-\mu_R)/(\sigma_R+\varepsilon)$。DPO 使用 $-\log\sigma\!\left(\beta[\Delta_w-\Delta_l]\right)$，其中 $\Delta$ 是当前 policy 相对 Reference 的 log-probability 变化。

</details>

<details class="interview" markdown="1">
<summary>为什么 GRPO 省掉 Critic，却没有省掉 rollout？</summary>

它仍要让当前或近期 policy 对同一 prompt 生成多个回答，并给每个回答计算 reward；否则没有组内相对 baseline。它省掉的是训练 $V_\phi(s)$ 的 Critic。

</details>

<details class="interview" markdown="1">
<summary>DPO 为什么不需要显式 Reward Model？</summary>

固定 $\beta>0$ 的 KL 正则化目标，在上述支持集与可积条件下，其最优策略可以反解出奖励：$r=\beta\log(\pi^*/\pi_{\mathrm{ref}})$ 加一个只依赖 prompt 的项。同一 prompt 的两个回答相减时这一项抵消，reward difference 就写成 chosen/rejected 的 policy/reference log-ratio 之差。Reward 没消失，而是隐含在 DPO loss 中。推导见[上文](#dpo-derivation)。

</details>

<details class="interview" markdown="1">
<summary>两分钟结论：DPO 能完全替代 PPO 吗？</summary>

不能一概而论。先问数据从哪来、反馈多久更新：离线 DPO 不会自己采集新失败；PPO / GRPO 通常在训练中持续生成并打分。Online DPO 也能刷新偏好数据，因此 online / offline 和偏好损失 / 策略梯度是两个不同的选择。成本也要算全：离线 DPO 省掉了训练中的在线生成，但收集和标注偏好对的成本还在；PPO / GRPO 要付生成预算和更多系统协调。在同任务、同预算下比较成本、覆盖和验证结果，不把它们排成优劣榜。

</details>

## 继续阅读 {#_8}

- [RLHF 的过程](rlhf/)：三个阶段、四个模型，value、KL 和 clipping 各管什么
- [评估与复习题](rlhf/evaluation-and-review.md)：「分数涨了」能不能支持你的结论；旧数据还能怎么用，见 [on-policy / off-policy](rlhf/on-off-policy.md)
- [数据与反馈](../01-data-and-feedback/)：偏好标签本身的质量问题
- [Evaluation](../07-evaluation/)：怎么判断对齐之后真的变好了
- [Clipping 与梯度](clipping-variants.md)：用同一个输入比较 Dual-clip、CISPO 与 SAPO；基础读者可以稍后再看

## 参考论文 {#_9}

- [PPO](https://arxiv.org/abs/1707.06347) — 剪切目标与信任域
- [DeepSeekMath](https://arxiv.org/abs/2402.03300) — GRPO
- [DAPO](https://arxiv.org/abs/2503.14476) — 针对 GRPO 四个失效模式的四条改进
- [Understanding R1-Zero-Like Training](https://arxiv.org/abs/2503.20783) — Dr. GRPO，归一化项引入的长度偏置
- [Back to Basics](https://arxiv.org/abs/2402.14740) — RLOO
- [REINFORCE++](https://arxiv.org/abs/2501.03262) — 去 Critic 但保留 PPO 的稳定化技巧
- [DPO](https://arxiv.org/abs/2305.18290) · [IPO](https://arxiv.org/abs/2310.12036) · [KTO](https://arxiv.org/abs/2402.01306)

## 中文导读 {#_10}

- [大模型中的强化学习](https://zhuanlan.zhihu.com/p/693582342) — 知乎 @大家好我是爱因，专栏《机器学习小王子》，作为补充中文资料。本文按反馈、baseline 和更新目标来比较；具体公式和实现仍需回到原论文与固定版本的代码核对。
