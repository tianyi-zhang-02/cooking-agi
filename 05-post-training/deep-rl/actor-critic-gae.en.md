# Actor–Critic and GAE: making credit assignment concrete

[中文](actor-critic-gae.md) · **English**

> Reading time: ~10–12 min · Last reviewed: 2026-10

On your commute you take a wrong turn and end up back at the same junction. Somehow you still get to work 10 minutes early. **Does a good trip make that turn a good decision?**

![The app predicted 20 minutes remaining. After a 3-minute loop it predicted 21 more. The estimated arrival slipped by 4 minutes, though the full trip finished 10 minutes early.](../assets/scene-wrong-turn.en.svg)

A string of green lights later on can make up for a bad turn. Zoom in on the junction. Before you turned, the app predicted 20 minutes to go. You spent 3 minutes circling back, and now it says 21 minutes left. That’s `3 + 21 = 24` minutes against a forecast of 20. **You can spot the four-minute setback before you reach work.**

That four-minute gap is one observation. To judge the action in general, ask: **How much better is the expected return if we take this action first and then follow the policy, rather than following the policy from the start?** That difference is the advantage. The actor chooses actions. We’ll start with a stochastic policy and a critic that estimates state values. TD3 and SAC use critics that estimate action values.

## What each network receives

<!-- path:step -->

| Component | Input | Output | Training signal |
| --- | --- | --- | --- |
| Actor $\pi_\theta$ | Current state | Action distribution | A detached advantage |
| Critic $V_\phi$ | Current state | Expected future return | A detached return target |
| Environment | Action | Next state and reward | Not trained by these losses |

The networks can share an encoder, but then their losses interact through shared parameters. A small value MSE does not establish a good policy; the target itself may be wrong.

<div class="drl-paths" aria-label="Separate Actor and Critic update paths">
<section class="drl-path"><h3>Actor: change future choices</h3><ol><li>State → action distribution</li><li>Sampled action → environment feedback</li><li>Fixed advantage × log-probability</li><li>Update through log-probability only</li></ol><small>Detach the scoring signal; do not backpropagate through environmental reward.</small></section>
<section class="drl-path"><h3>Critic: revise expectations</h3><ol><li>State → current value</li><li>Rewards + tail estimate → fixed target</li><li>Compare prediction with target</li><li>Update through the current value</li></ol><small>Detach the target; a shared encoder still couples the two updates.</small></section>
</div>

## From a TD residual to advantage

<!-- path:step -->

The advantage $A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)$ measures how much better this action is than the policy's average choice at that state. If the Critic were exactly $V^\pi$, the expected one-step TD residual conditional on $(s_t,a_t)$ would equal $A^\pi(s_t,a_t)$:

$$
\delta_t=r_t+\gamma V^\pi(s_{t+1})-V^\pi(s_t),\qquad
\mathbb E[\delta_t\mid s_t,a_t]=Q^\pi(s_t,a_t)-V^\pi(s_t).
$$

In practice $V_\phi$ is approximate. Generalized Advantage Estimation (GAE) combines future TD residuals with geometrically decreasing weights:

$$
\hat A_t^{\rm GAE}=\sum_{l\ge0}(\gamma\lambda)^l\delta_{t+l}
=\delta_t+\gamma\lambda\hat A_{t+1}.
$$

At $\lambda=0$, only one step contributes. At $\lambda=1$, a complete terminated trajectory telescopes to $G_t-V(s_t)$. A truncated rollout retains its bootstrap tail and is not full MC. Intermediate values trade value-estimation error against sampling noise; no $\lambda$ is universally best.

> Give a reward of −1 for each minute on the road and set γ = 1. The loop earns −3, and the two value estimates are −20 and −21. The TD error is `−3 + (−21) − (−20) = −4`. Four extra minutes cost four points. That doesn’t prove the turn itself cost four minutes. Traffic can change, and the forecast can be wrong. A learned critic can be wrong too. We’ll work out what that error does to the actor.
>
> GAE also includes later TD errors, discounting each additional step by γλ. A separate example below shows how they add up to 1.9216.

## Why GAE has these weights

<!-- path:step -->

Sum $n$ discounted residuals. Intermediate value terms cancel, leaving:

$$
\hat A_t^{(n)}=\sum_{l=0}^{n-1}\gamma^l\delta_{t+l}
=\sum_{l=0}^{n-1}\gamma^l r_{t+l}+\gamma^n V(s_{t+n})-V(s_t).
$$

This is an $n$-step return minus the starting value estimate. Rather than choose one $n$, GAE mixes lengths. Take $N$ remaining steps within the same episode, without crossing a reset. Retain a tail bootstrap if the segment ends before the task does:

$$
\hat A_t^{\rm GAE}
=(1-\lambda)\sum_{n=1}^{N-1}\lambda^{n-1}\hat A_t^{(n)}
+\lambda^{N-1}\hat A_t^{(N)}.
$$

The final term takes the remaining weight. Do not mechanically multiply it by another $(1-\lambda)$ in a finite trace. These weights sum to 1; collecting coefficients of each residual gives $(\gamma\lambda)^l$.

| Three remaining steps, λ=0.8 | Mixture weight | How far it looks |
| --- | --- | --- |
| 1-step advantage | 0.2 | 1 reward, then the Critic |
| 2-step advantage | 0.16 | 2 rewards, then the Critic |
| 3-step advantage | 0.64 | End of this segment, then termination or bootstrap |

The endpoints become intuitive: $\lambda=0$ selects one step; $\lambda=1$ selects the longest segment. Longer does not automatically mean more accurate: reward noise and Critic error both matter.

## Calculate a trace, then move the slider

<!-- path:step -->

For $\delta=[1,2,-1]$, $\gamma=0.9$, and $\lambda=0.8$:

$$
\hat A_0=1+0.72\times2+0.72^2\times(-1)=1.9216.
$$

<div class="drl-lab" data-drl-lab="gae"><p>Static example: A₀ is 1 at λ=0, 1.9216 at λ=0.8, and 1.99 at λ=1. The slider shows each residual's contribution.</p></div>

The residuals are fixed teaching data. Moving the slider does not retrain a Critic; it changes only the estimator.

## Keep the two masks separate

<!-- path:optional -->

One mask asks **whether the next state has future value**. The other asks **whether later residuals belong to this trajectory**. True termination disables both. External truncation can bootstrap, but the GAE recurrence must not cross a reset into another episode.

| Boundary | Use next-state value? | Add the next residual? | Observation used |
| --- | --- | --- | --- |
| Normal continuation | Yes | Yes | Next state |
| True task termination | No | No | No bootstrap |
| External timeout followed by reset | Yes | No | Final observation before reset |
| Full buffer, unfinished environment | Yes | Stop in this segment | Next state at the buffer tail |

If the task itself is defined to end when time runs out, that is true termination; remaining time should generally be part of a finite-horizon task's state. External truncation here means the task could continue but the collector stopped.

```python
def gae(rewards, values, next_values, terminated, truncated,
        gamma=0.99, trace_decay=0.95):
    lengths = {len(part) for part in
               (rewards, values, next_values, terminated, truncated)}
    if len(lengths) != 1:
        raise ValueError("trajectory arrays must have equal lengths")
    result = [0.0] * len(rewards)
    carry = 0.0
    for step in reversed(range(len(rewards))):
        bootstrap = 0.0 if terminated[step] or gamma == 0 else next_values[step]
        residual = rewards[step] + gamma * bootstrap - values[step]
        continue_trace = not (terminated[step] or truncated[step]) and gamma * trace_decay != 0
        carry = residual + gamma * trace_decay * carry if continue_trace else residual
        result[step] = carry
    return result
```

Try setting the next episode’s reward to `NaN`. Even at a terminal step, `0 * carry` would still be `NaN`. Restart the trace from the current residual instead. A time limit cuts the trace too, but with nonzero discount we still bootstrap from the final observation. Branching skips unused values; it cannot fix invalid values that the calculation needs.

Each next_values entry must use that transition's final observation, not a reset observation. Under Gymnasium 1.x's default next-step autoreset, the reset observation arrives on the step after the episode ends; mask that step out rather than continuing GAE through it. See [MC, TD, and boundaries](returns-and-td.en.md) and [Farama's explanation](https://farama.org/Vector-Autoreset-Mode). A rollout buffer that ends before the task does can also bootstrap its final value while stopping recurrence at the buffer boundary.

## How does Critic error reach the Actor?

<!-- path:optional -->

Write $V_\phi(s)=V^\pi(s)+e(s)$. The expected one-step residual becomes:

$$
\mathbb E[\delta_t\mid s,a]=A^\pi(s,a)+\gamma\mathbb E[e(s')\mid s,a]-e(s).
$$

<!-- path:result -->

If the current state is overestimated by 2 and the successor of a particular action underestimated by 3 on average, with $\gamma=0.9$, that action's advantage estimate has error $0.9(-3)-2=-4.7$. This may change a single sampled update's direction.

The errors do not play the same role in the **expected policy gradient**. Fixed $-e(s)$ is an action-independent baseline, whose expected gradient contribution cancels under the current policy. Successor error can depend on the action and generally does not cancel. Advantage-estimation error is not itself gradient bias. This follows the previous chapter's baseline argument; nonlinear operations such as PPO clipping need separate analysis.

Increasing $\lambda$ reduces dependence on intermediate short-horizon estimates but adds noise from longer observed returns. Truncated segments still retain final bootstrap error.

Even on complete on-policy terminated trajectories, $\lambda=1$ gives $\mathbb E[\hat A_t\mid s,a]=A^\pi(s,a)-e(s)$, not necessarily an unbiased advantage estimate. If the Critic was fixed before sampling, however, $-e(s)$ cancels in the expected policy gradient. A baseline can therefore leave the policy-gradient estimate unbiased even when it biases the advantage estimate. Discounted objectives still require the previous chapter's $\gamma^t$ weighting convention.

## Padding and averaging change the objective too

<!-- path:optional -->

<!-- path:result -->

Suppose trajectory A contributes valid token losses $[1,1,1]$ and B contributes one loss of 9. Token averaging gives 3; averaging each trajectory and then trajectories gives 5. Both are definable, but weight trajectories differently.

| Detail | Why inspect it? |
| --- | --- |
| Padding mask | Padding must not affect means, variances, or denominators |
| Advantage normalization | Changes scale; centering may change individual signs |
| Per-device normalization | Differs from normalization over the valid global batch |
| Rollout-time values | Fix targets before updating; do not silently recompute them with the current Critic |

Centering $[1,2]$ gives $[-0.5,0.5]$. This is a within-batch relative transformation, not the true $Q-V$ of each action. It may help optimization, but it changes the numbers, so do not treat it as a harmless identity transformation.

## Separate the Actor and Critic updates

<!-- path:step -->

The Actor minimizes $-\log\pi_\theta(a_t\mid s_t)\,\mathrm{stopgrad}(\hat A_t)$. The Critic often fits $\mathrm{stopgrad}(\hat A_t+V_{\rm old}(s_t))$. Fix this target before optimization rather than letting it drift with the value being trained.

Use **unnormalized GAE** when adding back the old value. Old values $[10,10]$ and raw advantages $[1,3]$ give value targets $[11,13]$. Standardizing advantages to $[-1,1]$ first gives $[9,11]$, changing the return units. The Actor may use a separately normalized copy; do not change the Critic target with it.

PPO adds a new/old probability ratio and clipping to the Actor objective. GAE is not PPO itself. The existing [four-case PPO clipping interactive](../rlhf/ppo-clipping.en.md) shows that additional mechanism.

Reference: [Original GAE paper](https://arxiv.org/abs/1506.02438). Next, see [how far a policy should update](trust-region.en.md). For the Q-based route, continue with [DQN](dqn.en.md).
