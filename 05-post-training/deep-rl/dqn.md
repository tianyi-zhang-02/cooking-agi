# DQN：用神经网络学 Q，为什么容易不稳？

**中文** · [English](dqn.en.md)

> 阅读时间：约 10–12 分钟 · 最近审阅：2026-11

机器人送完一单，得 1 分，到了充电站。网络估计，刚才这个动作连同后续回报一共值 3 分。这次训练该把 3 往上调，还是往下调？

[一步 Q-learning](returns-and-td.md) 查表看下一步值多少。深度 Q 网络（DQN）一次算出整行，比如给“左、右、停”各打一个分，选 Q 值最大的动作。用这些估值构造训练标签，网络一变，标签也可能跟着变。[Fitted Q 的两状态反例](fitted-q.md)解释了为什么回归损失下降，估值反而会跑偏。

## 把一条 transition 变成 loss

<!-- path:step -->

从回放缓冲区（replay buffer）抽出 $(s,a,r,s',d)$：机器人从 $s$ 出发，执行送货动作 $a$，得 $r=1$，到达充电站 $s'$。任务还没结束，$d=0$。只有真实终止才记 $d=1$，不能见到重置就记 1。

在线网络 $Q_\theta$ 在 $s$ 给送货动作估了 3 分。在 $s'$，更新较慢的**目标网络** $Q_{\bar\theta}$ 给 A（收工）和 B（充电）估出 $[2,6]$。和查表时的 $[2,5]$ 相比，B 多了 1 分。取 $\gamma=0.9$，目标就从 5.5 升到 $1+0.9\times6=6.4$，这条记录的平方误差是 $(3-6.4)^2=11.56$。

$$
y=r+\gamma(1-d)\max_{a'}Q_{\bar\theta}(s',a'),\qquad
L(\theta)=\mathbb E[(Q_\theta(s,a)-\mathrm{stopgrad}(y))^2].
$$

式里的 $\mathrm{stopgrad}$ 把 6.4 当常数。反向传播只经过当前预测 3，不对 Bellman 残差里每一处估值都求导。这就是半梯度更新。

随机回放既能重用记录，又能减弱连续样本间的相关性。目标网络减缓标签的变化。两者都不能保证神经网络收敛。

## DQN 与 Double DQN，差在选择和估值

<!-- path:step -->

刚才目标网络选中 B，又用自己给 B 的 6 分构造标签。要是 6 恰好估高了，取最大值反而更容易选中它。Double DQN 改用在线网络选动作，再由目标网络估值：

$$
a^*=\arg\max_a Q_\theta(s',a),\qquad
y_{\rm DDQN}=r+\gamma(1-d)Q_{\bar\theta}(s',a^*).
$$

在同一个到站状态 $s'$，在线网络给出 $[5,4]$，目标网络仍是 $[2,6]$。两行都按 A、B 排列。

<figure class="worked-update worked-update--pairs" lang="zh-CN" aria-label="两种选法让当前预测 3 收到方向相反的 TD 误差">
<ol>
<li><small>DQN · 目标网络选 B</small><strong>1 + 0.9 × 6 = 6.4</strong><span>读目标网络的 B 列。误差 6.4 − 3 = +3.4，往上调。</span></li>
<li><small>Double DQN · 在线网络选 A</small><strong>1 + 0.9 × 2 = 2.8</strong><span>读目标网络的 A 列。误差 2.8 − 3 = −0.2，往下调。</span></li>
</ol>
<figcaption>在线网络的 5 只用来选列。两边要调整的，都是出发时对送货动作的预测 3。</figcaption>
</figure>

<div class="drl-lab" data-drl-lab="double-q"><p>静态对照：DQN target=6.4，Double DQN target=2.8。交互可改变 online 的排序。</p></div>

把滑块从 5 拖到 3，在线网络就会改选 B。这里不知道真实的 $Q^*$，不能凭 2.8 比 6.4 小就说它更准。两个网络的误差仍可能相关，Double DQN 也可能低估。

## 写代码时看 shape 和梯度

<!-- path:optional -->

代码沿用 Double DQN 的选法，把平方误差换成 Smooth L1（这里等价于阈值为 1 的 Huber 损失），限制大 TD 误差对梯度的影响。

```python
import torch

def double_dqn_loss(online, target, states, actions, rewards,
                    next_states, terminated, gamma=0.99):
    if rewards.ndim != 1 or rewards.numel() == 0:
        raise ValueError("rewards must be a nonempty vector")
    if not rewards.is_floating_point():
        raise ValueError("rewards must be floating-point")
    if actions.shape != rewards.shape or terminated.shape != rewards.shape:
        raise ValueError("actions, rewards, and terminated must have shape [batch]")
    if actions.dtype != torch.long or terminated.dtype != torch.bool:
        raise ValueError("actions must be int64 and terminated must be boolean")
    if states.ndim != 2 or states.shape != next_states.shape or states.shape[0] != rewards.numel():
        raise ValueError("states and next_states must have matching [batch, state_dim] shapes")
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must be in [0, 1]")
    prediction = online(states).gather(1, actions[:, None]).squeeze(1)
    with torch.no_grad():
        next_q = torch.zeros_like(rewards)
        continuing = ~terminated
        if gamma > 0 and continuing.any():
            successors = next_states[continuing]
            next_actions = online(successors).argmax(dim=1, keepdim=True)
            next_q[continuing] = target(successors).gather(1, next_actions).squeeze(1)
        expected = rewards + gamma * next_q
    return torch.nn.functional.smooth_l1_loss(prediction, expected)
```

<!-- path:result -->

只放入上面这一条记录，传 `gamma=0.9`（默认是 0.99）。第一次 `gather` 用回放里实际的送货动作，取出 3。`argmax` 在到站后选 A，索引为 0；第二次 `gather` 用这个索引取出 2。于是 `expected` 是 2.8，误差绝对值小于 1，返回的损失是 $\tfrac12(3-2.8)^2=0.02$。

示例用同设备、同浮点精度的普通多层感知机（MLP）。`states` 是 `[batch, state_dim]`，`actions`、`rewards`、`terminated` 都是 `[batch]`，分别用 int64、浮点和布尔类型。若奖励是 `[batch, 1]`，与 `[batch]` 的 Q 广播会得到 `[batch, batch]`，把不同记录两两配对，所以代码直接拒绝这种输入。

若送完这单就真终止，目标只有 1。代码跳过终止行的后继状态，避免算出 NaN 再乘零仍是 NaN。折扣为 0 时也不用查后继。若只是采样被截断，要留下重置前的最后观测。

网络若含 dropout 或 BatchNorm，还得自己设置训练或评估模式。`no_grad` 不等于 `eval()`，筛掉终止行也可能改变 BatchNorm 的统计量。

## 几个名字别混

<!-- path:optional -->

| 改动 | 改了什么 | 没改什么 |
| --- | --- | --- |
| Double DQN | 下一动作的选择与估值解耦 | 仍是 Q-learning |
| Dueling network | 用状态价值与动作优势组合出 Q | 不等于用了两个目标网络 |
| 优先经验回放（Prioritized replay） | 更常抽取某些转移 | 目标公式不变；采样分布变了，要用重要性权重校正偏差 |

训练时常用 $\epsilon$-greedy 随机探索。评估时要记录是否关掉探索，否则得分低时，很难分清是随机动作拖了后腿，还是贪心策略本身就差。

## 为什么 max 会把零均值噪声变成高估？

<!-- path:step -->

两个动作的真实价值都是 0，误差各自独立地以相同概率取 +1 或 −1：

| 两个误差 | 最大值 |
| --- | --- |
| −1，−1 | −1 |
| −1，+1 | +1 |
| +1，−1 | +1 |
| +1，+1 | +1 |

<!-- path:result -->

每个动作的误差均值为 0，取最大值后却有三行留下了 +1，期望是 $(-1+1+1+1)/4=0.5$。若换一组独立、零均值的误差评价被选中的动作，这个例子里的估值期望就回到 0。

Double DQN 的网络并不真正独立，所以这解释的是动机，不是无偏性证明。目标网络太接近在线网络，误差可能高度相关；太久不更新，又可能过时。

## Replay 和 target 的“慢”，分别慢在哪里？

<!-- path:step -->

回放存的是转移 $(s,a,r,s')$ 和终止标记。下次抽到同一条记录，要用现在的网络重算标签，不能直接沿用 2.8。打散旧记录也不能保证覆盖新策略会去的状态。

假设网络输出确定，在两次硬同步之间，目标网络一直给出 $[2,6]$，DQN 的标签就一直是 6.4。Double DQN 却会随在线网络的排序改变：从 $[5,4]$ 换成 $[3,4]$，选的从 A 变成 B，标签就从 2.8 变成了 6.4。

目标网络可以定期复制在线网络的参数（硬同步），也可以软更新 $\bar\theta\leftarrow(1-\tau)\bar\theta+\tau\theta$。说“每 1000 步同步”得标明单位。若指 1000 次环境交互，每次训练 1 次和 10 次，两次同步之间就分别有 1000 和 10000 步梯度更新。

| 增加什么 | 可能的帮助 | 额外风险 |
| --- | --- | --- |
| Replay 容量 | 历史更丰富 | 数据变旧，稀有成功被淹没 |
| 每次交互的更新次数 | 更充分利用数据 | 过拟合有限 replay，放大 Q 误差 |
| 同步间隔 | 目标暂时更稳 | 目标过时，信息传播变慢 |

样本效率比较至少同时记录环境交互量和梯度更新量。只说“训练一小时”，分不清多用了数据还是计算。

## 单步可以 off-policy，多步为什么还要校正？ {#multistep-off-policy}

<!-- path:optional -->

单步 Q-learning 不必知道机器人后来有没有充电。给定 $(s_t,a_t)$，在同一 MDP 中，行为策略的版本不会改变 $r_t,s_{t+1}$ 的条件分布。下一步取 Q 值最大的动作，当前动作不必再乘概率比。若从回放中连读 $n$ 步奖励呢？

$$
y_t^{(n)}=\sum_{k=0}^{n-1}\gamma^k r_{t+k}
+\gamma^n\max_aQ_{\bar\theta}(s_{t+n},a).
$$

上式假设片段内没有真实终止；遇到终点就停止求和，去掉后续项，也不能跨过重置。$n>1$ 时，中间 $n-1$ 个动作来自行为策略 $\mu$，未必是目标策略想选的动作。只在末尾取最大值，改不了已经发生的选择。即使估值完全准确，这个问题也在。

换一个两步就终止的任务，这回知道真实奖励。起点只有一个动作，得 1 分，必定到达第二个状态。“领取”得 6 分，“放弃”得 0 分，选完就结束。取 $\gamma=0.9$。目标策略 $\pi$ 总是领取，旧行为策略 $\mu$ 却只有 1/4 的概率领取。假设目标网络的 Q 值完全准确：

| Target | 在旧 replay 中的取值 | 条件期望 |
| --- | --- | --- |
| 单步，使用准确的后继 Q | 始终 $1+0.9\times6=6.4$ | 6.4 |
| 未校正的两步 return | 概率 1/4 得 6.4，概率 3/4 得 1 | 2.35 |
| 下述重要性校正的两步 return | 概率 1/4 得 22.6，概率 3/4 得 1 | 6.4 |

第一步的 1 分已经拿到，不受第二个动作影响。只给 $r_1$ 乘上概率比 $\rho_1=\pi(a_1\mid s_1)/\mu(a_1\mid s_1)$，得到 $\tilde y=r_0+\gamma\rho_1r_1$。领取时 $\rho_1=4$，所以 $\tilde y=1+0.9\times4\times6=22.6$；放弃时 $\rho_1=0$，所以 $\tilde y=1$。平均回到 $\frac14\times22.6+\frac34\times1=6.4$，代价是样本波动很大。

嫌 22.6 太大，直接把 4 截成 1 呢？领取时又只算 6.4，放弃时仍是 1，均值退回 $\frac14\times6.4+\frac34\times1=2.35$。对更长的轨迹，逐奖励的重要性采样要乘上从起点动作之后到该奖励为止的各个动作概率比，且行为策略必须覆盖目标动作。

[Munos 等（2016），§1–3](https://papers.neurips.cc/paper_files/paper/2016/file/c3992e9a68c5ae12bd18488bc579b30d-Paper.pdf)给出了另一种重用旧数据的办法。Retrace 用 $c_t=\lambda\min(1,\rho_t)$ 控制后续各步的权重，加权的是目标策略下的 TD 残差：

$$
\delta_t^\pi=r_t+\gamma\sum_a\pi(a\mid s_{t+1})Q(s_{t+1},a)-Q(s_t,a_t).
$$

在这个两步例子里，Retrace 给单步目标加上 $\gamma c_1\delta_1^\pi$。领取时残差是 $6-6=0$，放弃时是 $0-0=0$，两种情况都保留了 6.4。截断的是残差的权重，而非原始奖励的权重。论文的算子和表格收敛结论不能保证任意神经网络 DQN 收敛。

做多步回放，要存好连续轨迹和边界，明确目标策略、能否拿到行为概率、用哪种校正或有意保留哪种近似。Double DQN 只改末端的选择与估值，不能校正中间动作的分布。

## 检查这 4 件事，再调参

<!-- path:optional -->

损失下降、回报却没涨，先别急着加大网络。拿到站那条记录检查：改成真实终止后，目标是不是 1？目标分支有没有梯度？第一次 `gather` 取的是出发时的送货动作，还是错拿了到站后的动作？同步周期数的是环境步还是梯度步？

参考：[DQN：经验回放与目标网络（Mnih 等，2015）](https://www.nature.com/articles/nature14236) · [Double DQN（arXiv v3，2015）](https://arxiv.org/abs/1509.06461v3)。下一篇：[连续动作没法枚举最大值，怎么办？](continuous-control.md)
