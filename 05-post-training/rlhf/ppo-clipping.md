# PPO clipping：为什么不能一直往上加？

**中文** · [English](ppo-clipping.en.md)

> 阅读时间：约 9 分钟 · 最近审阅：2026-10

上礼拜烧红烧肉，放了五勺糖，屋里厢（家里）都说好吃。今朝（今天）再烧，你想：甜一点好吃，那就再多放点，六勺、七勺、八勺……**那一句“好吃”，能让你加到几勺？**

![左边是上礼拜那锅红烧肉，放了五勺糖，家里人说好吃；右边是今天想放的勺数：五勺是尝过的，第六勺多两成，还在那句“好吃”管得到的范围里；再往上两勺画成虚线，得再烧一锅尝过才算数](../assets/scene-sugar-spoons.svg)

那句“好吃”是对五勺那锅说的。凭它加到六勺还说得过去；再往上，锅里已经不是大家尝过的味道，这句话就不该再算数。不是说锅里不准超过六勺，而是要再加，得有新的理由，比如再烧一锅让大家尝尝。

PPO 训练也是这样。一道题，模型原来有 40% 的概率答对。训练几步，概率涨到了 60%。如果 PPO 的裁剪参数是 0.2，为什么概率没停在 $40\%\times1.2=48\%$？

PPO 可以拿同一批回答训练好几轮。模型已经变了，手里的样本却还是旧策略采的。一次答对值得鼓励，但凭这一次答对，值得反复鼓励多少次？裁剪（clipping）限制的是**这条样本还能提供多少激励**。拿一道加法题算一遍，就能看到 48% 到底出现在了哪里。

> 红烧肉的类比只管一件事：一次好评，最多支持往同一个方向走多远。五勺到六勺是多两成，对应裁剪参数 0.2。类比没讲的是比值怎么算：PPO 比的是同一个回答现在和采样时的概率。而且这样封顶的只是 advantage 为正的那条分支；advantage 为负时，限制的是概率往下压多少。

## 答对以后，概率怎么改？ {#worked-update}

<!-- path:step -->

把任务缩小到一个 token：问“2 + 3 等于几？”，只允许回答“5”或“6”。答对得 1 分，答错得 0 分。

采样时，模型答对的概率是 40%，critic 预计能拿 0.4 分。这次模型答了“5”，拿到 1 分，比预期多 $1-0.4=0.6$ 分。这个差就是本例的优势值。

训练了几步后，回答“5”的概率变成 60%。相对采样时的 40%，概率比值是 $0.6/0.4=1.5$。如果继续直接用“比值 × advantage”，这一项是 $1.5\times0.6=0.9$，概率越高，值还会越大。

PPO 加了一条裁剪分支。设 $\epsilon=0.2$，正 advantage 对应的这条分支最多使用比值 1.2，然后取两者较小值：

$$
\min(1.5\times0.6,\;1.2\times0.6)=0.72.
$$

<!-- path:result -->

再试试 48%：$0.48/0.4=1.2$，这一项也是 $1.2\times0.6=0.72$。从 48% 到 60%，模型确实更常答对了，但这条样本对目标函数的贡献没变。其他样本的梯度仍然能改变共享参数，所以**实际概率仍然可以是 60%**。

反过来，如果采到的是“6”，它低于预期，advantage 为 $0-0.4=-0.4$。这时训练希望降低它的概率，而不是提高。下面会看到，裁剪方向也跟着反过来。

## 放回语言模型里

<!-- path:step -->

上面只看了一个 token，并暂时省去 KL 奖励项。长回答的处理仍然是逐个生成位置计算：状态 $s_t$ 是问题加已生成前缀，动作 $a_t$ 是当前位置采样出的 token。

$$
\rho_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{old}}(a_t\mid s_t)}.
$$

$$
\begin{aligned}
c_t&=\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon),\\
\ell_t&=\min(\rho_t\hat A_t,c_t\hat A_t).
\end{aligned}
$$

这里 $t$ 是生成位置，不是第几轮训练。分母来自**生成这批回答时的旧策略**；同一批数据更新期间，它保持不变。Reference 是另一份训练参照，不放在这个分母里。

PPO 最大化这些采样项组成的目标，代码通常最小化它的负数。上一节的 0.72 只是一个采样项，并不是整批训练的平均得分。

## 看正负两个方向

<!-- path:step -->

图中用 $A=1$ 和 $A=-1$ 展示方向。可以切换正负，再拖动 $\rho$；纵轴数值因此不直接对应刚才的 $A=0.6$。

<!-- widget:tx-ppo-clip -->

| Advantage | 概率怎么变 | 裁剪后的效果 |
|---|---|---|
| $A_t>0$ | 概率提高 | 比值超过 $1+\epsilon$，停止追加激励 |
| $A_t>0$ | 概率降低 | 保留把概率往上拉的梯度 |
| $A_t<0$ | 概率降低 | 比值低于 $1-\epsilon$，停止追加激励 |
| $A_t<0$ | 概率提高 | 保留把概率往下压的梯度 |

所以它并不是把上下两端一律截平。**沿 advantage 指示的方向改得太多，才停止继续鼓励；往反方向走，仍然要纠正。**

<details markdown="1">
<summary>为什么一个 min 就能得到这两种裁剪方向？</summary>

当 $A_t$ 为负，乘法会反转大小关系。把式子分开写就能看出来：

$$
\begin{aligned}
A_t>0:\quad\\
\ell_t=\min(\rho_t,1+\epsilon)A_t,\\[6pt]
A_t<0:\quad\\
\ell_t=\max(\rho_t,1-\epsilon)A_t.
\end{aligned}
$$

正 advantage 只裁上界，负 advantage 只裁下界。$A_t=0$ 时，这个采样项为零。进入平坦区后，这一项对 ratio 的局部梯度为零；边界处则涉及分段函数的不可导点。

</details>

## 被 clip 的 token，还有梯度吗？ {#clipped-token-gradients}

<!-- path:step -->

回到开头的加法题。回答“5”的概率从 40% 升到 60%，回答“6”的概率就从 60% 降到 40%。分别假设采到的是这两个答案，直接算代码要最小化的 loss $L_t=-\ell_t$：

- 采到“5”：$\rho_t=0.6/0.4=1.5$，优势为 $0.6$。$L_t=-\min(0.9,0.72)=-0.72$。在 60% 附近微调概率，变的是 0.9 那一项，`min` 选中的 0.72 不变，所以梯度是 0。
- 采到“6”：$\rho_t=0.4/0.6=2/3$，优势为 $-0.4$。实际比值已经低于 0.8，`min` 选中按下界 0.8 算的那一项：$L_t=-[0.8\times(-0.4)]=0.32$。这一项的梯度也是 0。

**如果概率往相反方向变呢？** 为了只比较方向，下面换成 4 个独立的采样位置，旧概率统一取 0.5，优势和图中一样取 $\pm1$，仍用 $\epsilon=0.2$。

先看表中优势为 $-1$ 的两行。当前概率为 0.3 时，ratio 是 $0.3/0.5=0.6$，目标取 $\min(-0.6,-0.8)=-0.8$，再往下降也没有额外收益。当前概率为 0.7 时，ratio 是 $0.7/0.5=1.4$，目标取 $\min(-1.4,-1.2)=-1.4$。模型反倒更常选这个动作，惩罚仍会加重。表里的 loss 把这两个目标值再取反。

| 当前概率 | Ratio | Advantage | $L_t$ | 对当前 log-prob 的梯度 |
|---|---|---|---|---|
| 0.7 | 1.4 | +1 | −1.2 | **0**：好方向已经走得够远 |
| 0.3 | 0.6 | +1 | −0.6 | **−0.6**：好 token 的概率反而降了，要拉回来 |
| 0.3 | 0.6 | −1 | +0.8 | **0**：坏方向的概率已经降了不少 |
| 0.7 | 1.4 | −1 | +1.4 | **+1.4**：坏 token 的概率反而升了，要压下去 |

<!-- path:result -->

4 个 ratio 都在区间外，只有 2 项没有梯度。优势非零时，这一项对 ratio 的局部梯度只在两种情况下归零：正优势且 ratio 高于 1.2，或负优势且 ratio 低于 0.8。算过 `clamp` 还不够，`min` 得选中那条平坦的分支。

最后一行的梯度为什么是 $+1.4$，不是 $+1$？表里求导的变量是选中 token 的当前 **log-prob**，记作 $u$。旧 log-prob $u_{\rm old}$ 和优势值在这次更新中都是常量。最后一行选中的是未裁剪分支，所以：

$$
\begin{aligned}
\rho_t&=e^{u-u_{\rm old}}, & \frac{\partial\rho_t}{\partial u}&=\rho_t,\\
L_t&=-\rho_t\hat A_t, & \frac{\partial L_t}{\partial u}&=-\hat A_t\rho_t.
\end{aligned}
$$

代入最后一行就是 $-(-1)\times1.4=+1.4$，第二行同理是 $-(+1)\times0.6=-0.6$。要得到对 logit 或模型参数的梯度，还要沿计算图继续往回算。

<details markdown="1">
<summary>用 PyTorch 跑一下这 4 种情况</summary>

只需要 CPU。这里把选中 token 的 log-prob 当作叶子变量，是为了单独检查 loss 这一层；真实模型中，它来自整份词表 logits 的 log-softmax。

```python
import math
import torch

current_log_probs = torch.tensor(
    [0.7, 0.3, 0.3, 0.7], dtype=torch.float64
).log().requires_grad_()
old_log_probs = torch.full_like(current_log_probs, math.log(0.5))
advantages = torch.tensor([1., 1., -1., -1.], dtype=torch.float64)
ratios = (current_log_probs - old_log_probs).exp()
direct = ratios * advantages
clipped = ratios.clamp(0.8, 1.2) * advantages
losses = -torch.minimum(direct, clipped)
losses.sum().backward()
torch.testing.assert_close(
    current_log_probs.grad,
    torch.tensor([0., -0.6, 0., 1.4], dtype=torch.float64),
)
print(losses.detach().tolist(), current_log_probs.grad.tolist())
```

若把 `sum()` 改成 `mean()`，梯度会再除以 4，但哪些项为零不会变。例子刻意避开 0.8、1.2 两个不可导边界，方便用有限差分复核。

</details>

### 这一项不动，不代表模型不动 {#other-gradient-paths}

再往前想一步：即使某个 token 的 policy loss 真进了平坦区，它的概率也不一定保持不变。

| 还有谁在更新？ | 一个小例子 |
|---|---|
| KL 或 entropy 等其他 loss | 当前二选一概率为 0.7/0.3，Reference 为 0.5/0.5。Policy loss 可以已经平了，但 KL 仍可能把分布往 Reference 拉 |
| 其他 token、其他样本 | 两个不同问题共用同一个参数。第一个样本不再提供梯度，第二个仍然可以改变这个参数，进而改变第一个问题的输出 |

这不是说每个实现都有 KL 和 entropy bonus；有没有、权重多大，要看实际配置。想看具体的梯度，可以展开下面的二选一例子。

<details markdown="1">
<summary>Policy 项的梯度为 0，其他路径还能给出多大的梯度？</summary>

[配套 CPU 脚本](../code/policy_gradient_checks.py)分别检查了这两种情况：

- **其他 loss：**二选一的当前概率为 0.7/0.3，旧策略和 Reference 都为 0.5/0.5，采到第一个动作且 advantage 为 +1。令总 loss 为 policy loss 加 $0.1\,\mathrm{KL}(\pi\|\pi_{\rm ref})$，再减 $0.01H(\pi)$。对第一个动作 logit 求导，policy 项为 0，总梯度约为 0.0196。这里用的是两个动作上**精确求和的 KL**，不是 sampled KL estimator。
- **共享参数：**两个不同问题的选中动作都由同一个 scalar logit $z$ 决定，当前概率均为 $p=\sigma(z)=0.7$，旧概率均为 0.5，advantage 分别为 +1 和 −1。正好是表中第一行和最后一行：对 log-prob 的梯度分别为 0 和 1.4。因为 $d\log p/dz=1-p$，两项平均后对共享 logit 的梯度是 $(0+1.4)(1-0.7)/2=0.21$。一次更新仍然会降低第一个动作的概率。

</details>

所以比较准确的说法是：**进入平坦区的那一项，不再通过这条 policy-loss 分支提供局部梯度。**不要把它说成“这个 token 被冻结了”。如果实现换了 loss 或裁剪方式，也要重新检查计算图，不能只看到一个 `clamp` 就套用结论。

## Clipping 没有替我们解决什么？

<!-- path:step -->

PPO 的 clipping 看的是相对采样时的旧策略，这个动作的概率改了多少。RLHF 里常加的 KL 惩罚看的是当前策略偏离参考模型有多远。换一批样本时，旧策略会更新，参考模型却可以一直不变。

只看 policy loss 看不出策略走了多远。一个样本进入平坦区后，把概率比从 1.3 提到 1.6，正优势下的裁剪目标仍然一样（ε = 0.2），但模型输出的分布已经变了。还要看 KL、裁剪比例和实际回答。

它不知道评分标准是否合理。如果奖励模型偏爱啰嗦的答案，advantage 也可能鼓励模型变啰嗦。这里的“好方向”只是相对当前估计而言，不保证对用户真的更好。

它也没有给整次参数更新设下严格的 KL 上限：其他样本会共享参数，多轮更新还会累积影响。[Spinning Up 的 PPO 说明](https://spinningup.openai.com/en/latest/algorithms/ppo.html)因此还介绍了按 KL 提前停止更新的办法。PPO clipping 和 gradient clipping 也不同，后者直接处理梯度。

GRPO 经常沿用这类裁剪目标，但 advantage 改由同组回答相互比较得到。想继续看这条区别，读 [GRPO、DPO、RLVR](../after-ppo.md)；如果不清楚旧策略和 Reference 的关系，回到 [Reference 与 Critic](reference-and-critic.md)。

如果正在读训练代码，可以看[同样是 clipping，为什么梯度不一样？](../clipping-variants.md)，它用相同输入比较 Dual-clip、CISPO 和 SAPO。第一次接触 PPO 的话，不必急着记这些名字。
