# Policy Gradient：奖励怎样变成梯度？

**中文** · [English](policy-gradients.en.md)

> 阅读时间：约 9–12 分钟 · 最近审阅：2026-11

礼拜天去河边钓鱼，有两个老钓位：柳树下、桥洞边。两个位子差不多轮着去，平常一趟大约钓 2 条。上礼拜在柳树下坐了一个下半日（下午），钓到 1 条；这礼拜换到桥洞边，钓到 3 条。**柳树下也钓到了鱼，下回还要不要常去？**

![左边是河边的两个钓位：柳树下钓到 1 条，桥洞边钓到 3 条；右边把两次结果跟平常一趟 2 条比：柳树下的柱子低于虚线，写着少去一点；桥洞边的柱子高过虚线，写着多去一点](../assets/scene-fishing-spots.svg)

拿平常的 2 条作参照，柳树下少了 1 条，桥洞边多了 1 条。要是据此给下周的计划做个小调整，就把去柳树下的机会匀一点给桥洞边。你不必先弄明白鱼为什么爱往桥洞边跑。

Q-learning 先估计动作价值，再据此选动作。策略梯度（policy gradient）可以直接调整选两个钓位的概率。河里的鱼当然不会告诉你怎么求导。**能求导的是你选钓位的概率。** 看看它在整条轨迹的概率里出现在哪儿。

## 不穿过环境，改走轨迹的概率

<!-- path:step -->

先看长度为 $T$ 的有限回合，目标暂时不折扣：$J(\theta)=\mathbb E_{\tau\sim p_\theta}[R(\tau)]$。环境转移和初始分布不依赖 $\theta$：

$$
p_\theta(\tau)=\rho(s_0)\prod_{t=0}^{T-1}\pi_\theta(a_t\mid s_t)P(s_{t+1}\mid s_t,a_t).
$$

在允许交换微分与积分的正则条件下，用 $\nabla p=p\nabla\log p$：

$$
\nabla J
=\mathbb E_\tau[R(\tau)\nabla\log p_\theta(\tau)]
=\mathbb E_\tau\left[\sum_t\nabla\log\pi_\theta(a_t\mid s_t)R(\tau)\right].
$$

环境项不需要求导。策略梯度（policy gradient）改变的是“这类轨迹以后出现的概率”，不是对这一次已经发生的奖励反传。若动作可用重参数化且 Q 可微，后面 SAC 会用另一种梯度路径。

## 为什么可以只看未来、再减 baseline

<!-- path:step -->

动作不会改变已经发生的奖励，所以可以用从当前步起的回报（reward-to-go）$G_t=\sum_{k=t}^{T-1}r_k$ 替换整段回报。再减去一个只依赖状态的基线 $b(s_t)$：

$$
\mathbb E_{a\sim\pi}[\nabla\log\pi(a\mid s)b(s)]
=b(s)\nabla\sum_a\pi(a\mid s)=0.
$$

因此期望梯度不变；方差却可能更小。$V^\pi(s)$ 是常见 baseline，不保证在所有梯度加权意义下方差最小。若 baseline 直接依赖当前采样动作，这个证明就失效，不能随便减。

这里的 $b(s_t)$ 在对当前动作取条件期望时必须固定。即使网络只输入状态，用本次样本的回报拟合后再回头给它打分，也可能通过拟合参数依赖本次动作；detach 只断开计算图，不会消除这种统计依赖。例如下文的两动作 bandit 若只采一次，再令基线恰好等于该次奖励，advantage 恒为 0，但真实梯度并非 0。可先用采样前固定的 Critic 构造评分，再训练 Critic；[GAE 论文 §6.1](https://arxiv.org/pdf/1506.02438)也说明了这个更新顺序的理由。

折扣也要一致：若目标是 $\mathbb E[\sum_t\gamma^t r_t]$，而 $G_t$ 从当前步重新计折扣，直接按有限轨迹推导时外面还要有 $\gamma^t$。文献有时把它吸收到状态访问分布里，别把两种约定混起来。

## 一个只有两种动作的算例

<!-- path:step -->

两个动作的奖励分别为 1、3，初始概率各为 0.5。对 softmax 的两个 logits，期望回报是 2，梯度是：

$$
\frac{\partial J}{\partial z_i}=p_i(r_i-\bar r),\qquad
\nabla_z J=[-0.5,\ 0.5].
$$

<!-- path:result -->

梯度上升会降低第一个 logit、提高第二个。注意奖励 1 也是正的，但低于平均值 2，因此应降低第一个动作的概率，不能只看得分是否大于 0。

> 表面上都是 1 条和 3 条鱼，算法里要分清两种情况。刚才的算例把它们当成两个钓位的固定回报，所以能精确算出梯度：`0.5 × (1 − 2)` 和 `0.5 × (3 − 2)`。真实的一趟只看得到一个钓位的收获，还掺着运气。按策略采样时，常去的地方本来就出现得多，别再给每条样本多乘一次选择概率。
>
> 实际训练要对多条轨迹取平均。「平常」这条基线（baseline）也要估，不能拿这次钓到的数直接当这一次的基线，否则每次差额都是零。

## 最小方差的 baseline，为什么未必是平均回报？ {#variance-optimal-baseline}

<!-- path:optional -->

先只看固定状态 $s$ 的一项梯度，记 score 向量 $z=\nabla_\theta\log\pi_\theta(a\mid s)$，采样回报为 $G$，估计器为 $g_b=z(G-b)$。基线在采样当前动作前固定。由于 $\mathbb E[z\mid s]=0$，改变 $b$ 不改变均值；若想最小化各梯度坐标方差之和，只需最小化二阶矩：

$$
\operatorname{tr}\operatorname{Cov}(g_b\mid s)
=\mathbb E[\|z\|^2(G-b)^2\mid s]
-\|\mathbb E[zG\mid s]\|^2.
$$

第二项与 $b$ 无关。第一项对 $b$ 求导并令其为零，在二阶矩有限且 $\mathbb E[\|z\|^2\mid s]>0$ 时得到：

$$
\mathbb E[\|z\|^2(b-G)\mid s]=0
\quad\Longrightarrow\quad
b^*(s)=\frac{\mathbb E[\|z\|^2G\mid s]}{\mathbb E[\|z\|^2\mid s]}.
$$

回报现在按 **score 的平方长度** 加权，而不是只按动作概率平均。这是 [Peters 与 Schaal（2008），§3.2](https://www.ias.informatik.tu-darmstadt.de/uploads/Publications/Publications/Neural-Netw-2008-21-682_4867%5B0%5D.pdf)所讨论的方差最小化思路；这里明确选择“固定状态、单项梯度、共享标量基线”的准则。它不自动给出含跨时刻协方差的整轨迹最优基线，也不保证对不同参数化或优化器都最优。

**把前面的 bandit 改成不均匀概率。** 令动作 $a=1$ 得 3 分、$a=0$ 得 1 分，$p=\pi(a=1)=\sigma(\theta)=0.8$。对这个标量 logit，$z=a-p$：两个动作的 score 分别是 $-0.8$ 和 $0.2$。平均回报为 2.6，但

$$
b^*=\frac{0.2\times0.8^2\times1+0.8\times0.2^2\times3}
{0.2\times0.8^2+0.8\times0.2^2}=1.4.
$$

| 固定基线 | 采到动作 0 时的 $g_b$ | 采到动作 1 时的 $g_b$ | $\mathbb E[g_b]$ | $\operatorname{Var}(g_b)$ |
| --- | --- | --- | --- | --- |
| 不减基线，$b=0$ | −0.8 | 0.6 | 0.32 | 0.3136 |
| 平均回报，$b=2.6$ | 1.28 | 0.08 | 0.32 | 0.2304 |
| 本例的 $b^*=1.4$ | 0.32 | 0.32 | 0.32 | 0 |

每行均值都等于真实梯度 $p(1-p)(3-1)=0.32$。方差为零依赖这个单步、确定奖励和单参数设定，不是对一般 RL 的承诺。例子也说明，降低 value 的普通 MSE 与最小化 Actor 梯度方差是两个目标。实际估计 $b^*$ 仍有数据和方差成本，不能用当前动作的回报临时造一个“最优”基线，绕过前面说过的统计独立条件。

## 最小 PyTorch 更新

<!-- path:optional -->

下面只写一次 on-policy 更新的 loss，不是完整训练器。`log_prob` 是当前策略对采样动作的对数概率，`advantage` 是固定的评分信号；两者都是长度相同的一维张量。这里沿用前面的不折扣目标，且 batch 中没有 padding。若采用有限轨迹折扣目标，还要加入前面说的 $\gamma^t$ 权重；变长轨迹也要明确按步还是按整条轨迹归约。

```python
def actor_loss(log_prob, advantage):
    if log_prob.ndim != 1 or log_prob.shape != advantage.shape or log_prob.numel() == 0:
        raise ValueError("log_prob and advantage must be matching nonempty vectors")
    return -(log_prob * advantage.detach()).mean()
```

负号把梯度上升变成优化器的梯度下降。detach 表示这一步只改变动作概率，不让 Actor 顺着 advantage 的计算图“改评分”。Critic 用自己的 loss 更新。

## 旧数据为什么不能直接重放

<!-- path:optional -->

旧策略 $\mu$ 产生的样本分布不等于新策略 $\pi$。理论上可以用重要性采样重新加权：

$$
w(\tau)=\prod_t\frac{\pi(a_t\mid s_t)}{\mu(a_t\mid s_t)}.
$$

前提是目标策略可能走到的轨迹在行为分布中有支持。长轨迹的乘积容易导致极大方差；只使用当前动作的 ratio 也不自动修复状态分布偏移。PPO 的短窗口数据重用与 clipping 是务实折中，不是任意旧数据都能精确校正。

## 为什么过去的奖励可以从梯度里拿掉？

<!-- path:optional -->

固定动作发生前的历史 $h_t$，过去奖励 $R_{<t}$ 已经是一个常数。对接下来采样的动作取条件期望：

$$
\mathbb E[\nabla\log\pi(a_t\mid s_t)R_{<t}\mid h_t]
=R_{<t}\sum_a\pi(a\mid s_t)\nabla\log\pi(a\mid s_t)=0.
$$

所以删除过去奖励不改变期望梯度，却去掉了无法由当前动作解释的随机量。这也是信用分配的一个具体例子：最后一步动作不应该因第一步已经拿到的奖励而被表扬。

再看 baseline 的作用。把前面奖励 $[1,3]$ 全加 100，最优动作不变，但直接用 return 时，两个动作采样一次都可能获得很大的正向更新。减去同样平移的期望回报以后，advantage 仍是 $[-1,1]$。我们保留了相对好坏，减少无用尺度对估计的影响；这不等于任意形式的奖励变换都保持最优策略。

## 一次 rollout，多次更新，什么时候开始不对？

<!-- path:optional -->

采样时用 $\pi_{\rm old}$，第一次更新后参数已经变了。继续把同一批样本当作“当前策略刚采到的”，就不再是原来的 on-policy 估计。

| 操作 | 对应的假设 | 常见错误 |
| --- | --- | --- |
| 收集轨迹 | 保存产生动作的策略版本、log-prob 和边界 | 更新后重算 old log-prob，把概率比弄成 1 |
| 构造 return / advantage | 对齐 reward、状态和采样动作 | 误把下一条轨迹的奖励接进来 |
| 更新 Actor | 评分信号固定，loss 的符号与优化器一致 | 让梯度通过 advantage 去修改评分 |
| 再次使用旧数据 | 明确概率比、近似范围和停止条件 | 以为多跑几个 epoch 就只是监督学习 |

最小调试可以先用已知奖励的两动作 bandit：固定种子和数据，检查期望梯度方向是否与手算一致，再加 baseline、Critic 和多步环境。大环境的回报曲线太复杂，不适合拿来辨认一个负号是否写反。

## 从这一步走向哪里

上面这种直接用采样回报给 log-prob 加权的做法就是 REINFORCE。它不需要学环境，机制直接；代价是 return 方差和样本开销。引入 Critic 是为了更好地估计更新方向，接着读 [Actor–Critic 与 GAE](actor-critic-gae.md)。

步长为什么不能只靠一个 learning rate？接着看 [Natural Gradient 与 TRPO](trust-region.md)，从一个硬币策略推到 KL 约束下的更新。

参考：[策略梯度推导](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html) · [PPO 原始论文](https://arxiv.org/abs/1707.06347)。
