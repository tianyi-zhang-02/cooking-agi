# DQN: why learning Q with a network can be unstable

[中文](dqn.md) · **English**

> Reading time: ~10–12 min · Last reviewed: 2026-11

A robot earns 1 point on a delivery and arrives at the charging station. Its network predicted a return of 3 for that action, including whatever comes next. Should training push the 3 up or down?

In [one-step Q-learning](returns-and-td.en.md) we looked up action values in a table. A deep Q-network (DQN) computes a whole row at once. For “left, right, stop,” it outputs three numbers and we can pick the largest. Use those estimates to build training labels, though, and the labels can move as the network changes. The [two-state fitted Q counterexample](fitted-q.en.md) shows how loss can fall even as values drift.

## Turn a transition into a loss

<!-- path:step -->

Draw $(s,a,r,s',d)$ from replay. From $s$ the robot took action $a$ (make the delivery), earned $r=1$ and reached the station $s'$. The trip continues, so $d=0$. Only true termination sets $d=1$, not every reset.

At $s$, the online network $Q_\theta$ predicts 3 for the delivery. At $s'$, the slower-moving **target network** $Q_{\bar\theta}$ gives $[2,6]$ for A (stop) and B (charge). Compared with the table's $[2,5]$, B is up one point. At $\gamma=0.9$ the target rises from 5.5 to $1+0.9\times6=6.4$. The squared error on this sample is $(3-6.4)^2=11.56$:

$$
y=r+\gamma(1-d)\max_{a'}Q_{\bar\theta}(s',a'),\qquad
L(\theta)=\mathbb E[(Q_\theta(s,a)-\mathrm{stopgrad}(y))^2].
$$

Here $\mathrm{stopgrad}$ holds 6.4 fixed. This semi-gradient update differentiates only the prediction of 3, not every estimate in the Bellman residual.

Random replay lets us reuse each trip and reduces the correlation between successive samples. The target network slows label drift. Neither guarantees convergence with a neural network.

## Double DQN separates selection from evaluation

<!-- path:step -->

The target network picked B and supplied its own estimate of 6 for B. If 6 was too high, that very error made B more likely to win. Double DQN lets the online network choose and the target network evaluate that choice:

$$
a^*=\arg\max_a Q_\theta(s',a),\qquad
y_{\rm DDQN}=r+\gamma(1-d)Q_{\bar\theta}(s',a^*).
$$

At the same station $s'$, let the online estimates be $[5,4]$ and keep the target estimates at $[2,6]$. Both rows list A first, then B.

<figure class="worked-update worked-update--pairs" lang="en" aria-label="Opposite signs of the TD error for the same prediction of 3">
<ol>
<li><small>DQN · Target network picks B</small><strong>1 + 0.9 × 6 = 6.4</strong><span>Read B in the target row. The error is 6.4 − 3 = +3.4. Push the prediction up.</span></li>
<li><small>Double DQN · Online network picks A</small><strong>1 + 0.9 × 2 = 2.8</strong><span>Read A in the target row. The error is 2.8 − 3 = −0.2. Push the prediction down.</span></li>
</ol>
<figcaption>The 5 picks a column but never enters the sum. Both updates act on the same prediction of 3 at departure.</figcaption>
</figure>

<div class="drl-lab" data-drl-lab="double-q"><p>Static comparison: DQN target=6.4; Double DQN target=2.8. The interactive changes the online ranking.</p></div>

Slide the online estimate from 5 to 3 and the choice switches to B. Without the true $Q^*$, a smaller target tells us nothing about accuracy. The networks' errors can still be correlated, and Double DQN can underestimate too.

## Inspect shapes and gradients in code

<!-- path:optional -->

The code keeps Double DQN's selection and evaluation rules but uses Smooth L1 (here, Huber loss with threshold 1) instead of squared error to limit the influence of large TD errors on gradients.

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

For this single transition, pass `gamma=0.9` instead of the default 0.99. The first `gather` reads 3 for the recorded delivery. At the station, `argmax` picks A (index 0) and the second `gather` reads 2. So `expected` is 2.8. The absolute error is below 1, giving a loss of $\tfrac12(3-2.8)^2=0.02$.

Assume a plain multilayer perceptron (MLP) on a single device with matching floating-point precision. The `states` tensor has shape `[batch, state_dim]`. The vectors `actions`, `rewards` and `terminated` all have shape `[batch]` and types int64, float and boolean, respectively. The checks reject `[batch, 1]` rewards: broadcasting against `[batch]` Q values would pair every reward with every prediction in a `[batch, batch]` table.

If the delivery ends the task, the target is just 1. The code skips terminal successors entirely: multiplying a NaN by zero would still give NaN. A zero discount also makes the next state unnecessary. At an external cutoff, keep the last valid observation before reset.

For dropout or BatchNorm, set the training or evaluation mode separately. `no_grad` isn't `eval()`, and excluding terminal rows can change BatchNorm statistics.

## Similar names, different changes

<!-- path:optional -->

| Change | What it changes | What it does not change |
| --- | --- | --- |
| Double DQN | Decouples next-action selection and evaluation | Still Q-learning |
| Dueling network | Combines value and action advantage into Q | Not two target networks |
| Prioritized replay | Samples some transitions more frequently | Not the target formula; the shifted sampling distribution needs importance-weight correction |

Exploration often uses $\epsilon$-greedy. Random training actions collect information; document whether evaluation disables them. Otherwise low scores from exploration and low scores from the policy itself become hard to separate.

## Why does max turn zero-mean noise into overestimation?

<!-- path:step -->

Both actions have true value 0, with independent errors of +1 or −1, each equally likely:

| Two errors | Maximum |
| --- | --- |
| −1, −1 | −1 |
| −1, +1 | +1 |
| +1, −1 | +1 |
| +1, +1 | +1 |

<!-- path:result -->

Each action's error averages to zero. But the maximum is +1 in three rows, so its expectation is $(-1+1+1+1)/4=0.5$. Evaluating the chosen action with a fresh, independent set of zero-mean errors brings the expectation back to 0 in this example.

Double DQN networks are not truly independent, so this explains motivation rather than proving unbiasedness. Frequent synchronization can correlate errors; infrequent synchronization can leave targets stale.

## Replay and target networks are slow in different ways

<!-- path:step -->

The replay buffer stores $(s,a,r,s')$ and the termination flag, not the 2.8 we computed last time. We recompute the label when we sample the delivery again. Shuffling old trips can't ensure coverage of states a new policy will visit.

With deterministic outputs the target row stays at $[2,6]$ between hard synchronizations, so DQN's label stays at 6.4. Double DQN's label can jump from 2.8 to 6.4 without a sync: changing the online row from $[5,4]$ to $[3,4]$ switches the choice from A to B.

We can copy the online parameters periodically or use a soft update $\bar\theta\leftarrow(1-\tau)\bar\theta+\tau\theta$. Specify the units: syncing every 1,000 interactions means 1,000 gradient steps at one update per interaction, but 10,000 at ten.

| Increase | Potential benefit | Additional risk |
| --- | --- | --- |
| Replay capacity | More varied history | Staleness and dilution of rare successes |
| Updates per interaction | More reuse of collected data | Overfitting replay and amplifying Q errors |
| Synchronization interval | Temporarily steadier targets | Stale estimates and slower propagation |

Compare environment interactions and gradient updates, not just an hour of training. Otherwise more data and more computation are indistinguishable.

## Why off-policy multistep returns need extra care {#multistep-off-policy}

<!-- path:optional -->

One-step Q-learning doesn't need to know whether the robot actually charged. Given $(s_t,a_t)$ in the same MDP, the distribution of $r_t,s_{t+1}$ doesn't depend on which behavior policy recorded the trip. The max picks the next action. No probability ratio is needed for the current action. What changes with $n$ consecutive rewards from replay?

$$
y_t^{(n)}=\sum_{k=0}^{n-1}\gamma^k r_{t+k}
+\gamma^n\max_aQ_{\bar\theta}(s_{t+n},a).
$$

This assumes no true termination within the segment. At termination, stop summing and drop the continuation. Never cross a reset. For $n>1$, the behavior policy $\mu$ chose the intervening $n-1$ actions. A max at the end can't turn those choices into the greedy policy's choices, even with a perfect critic.

Switch to a two-step task where we know the payouts. The only action at the start earns 1 and always leads to the second state. There, “collect” pays 6 and “discard” pays 0. Either ends the task. Take $\gamma=0.9$. Target policy $\pi$ always collects, but the old behavior policy $\mu$ collected only a quarter of the time. Suppose the target Q-values are exact:

| Target | Values in old replay | Conditional expectation |
| --- | --- | --- |
| One step, with exact successor Q | Always $1+0.9\times6=6.4$ | 6.4 |
| Uncorrected two-step return | 6.4 with probability 1/4; 1 with probability 3/4 | 2.35 |
| Importance-corrected two-step return below | 22.6 with probability 1/4; 1 with probability 3/4 | 6.4 |

The first point was already earned before the second choice. Apply the probability ratio $\rho_1=\pi(a_1\mid s_1)/\mu(a_1\mid s_1)$ only to $r_1$, giving $\tilde y=r_0+\gamma\rho_1r_1$. Collecting gives $\rho_1=4$ and $\tilde y=1+0.9\times4\times6=22.6$. Discarding gives $\rho_1=0$ and $\tilde y=1$. The mean is back to $\frac14\times22.6+\frac34\times1=6.4$, at the cost of large fluctuations.

Why not clip the 4 to 1? Collecting would give 6.4 and discarding would still give 1, taking us right back to $\frac14\times6.4+\frac34\times1=2.35$. For longer trips, per-decision importance sampling weights each reward by the product of action ratios after the initial action through the action earning that reward. The behavior policy must support the target actions.

[Munos et al. (2016), §1–3](https://papers.neurips.cc/paper_files/paper/2016/file/c3992e9a68c5ae12bd18488bc579b30d-Paper.pdf) give another way to reuse old trips. Retrace uses $c_t=\lambda\min(1,\rho_t)$ to control the weights on later **TD residuals** under the target policy:

$$
\delta_t^\pi=r_t+\gamma\sum_a\pi(a\mid s_{t+1})Q(s_{t+1},a)-Q(s_t,a_t).
$$

Here Retrace adds $\gamma c_1\delta_1^\pi$ to the one-step target. The residual is $6-6=0$ for collecting and $0-0=0$ for discarding. Both records keep the target of 6.4 because the clipped weight applies to a residual, not a reward. The operator and tabular convergence results don't guarantee convergence for arbitrary neural DQN.

Before using n-step replay, specify consecutive-trajectory storage and boundaries, the target policy, whether behavior probabilities are available, and the correction or deliberate approximation being used. Double DQN changes selection and evaluation at the bootstrap endpoint; it does not correct the intermediate behavior distribution.

## Check these before tuning

<!-- path:optional -->

If loss falls but returns don't improve, try the arrival record before enlarging the network. Does marking it terminal give a target of 1? Is the target free of gradients? Does the first `gather` read the delivery action at departure rather than the choice at the station? Are you counting environment steps or gradient steps between copies?

References: [DQN with experience replay and a target network (Mnih et al., 2015)](https://www.nature.com/articles/nature14236) · [Double DQN (arXiv v3, 2015)](https://arxiv.org/abs/1509.06461v3). Next: [What if continuous actions make enumeration impossible?](continuous-control.en.md)
