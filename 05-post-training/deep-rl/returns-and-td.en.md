# MC and TD: wait for the outcome or bootstrap?

[中文](returns-and-td.md) · **English**

> Reading time: ~6–9 min · Last reviewed: 2026-10

A delivery earns the robot 1 point and brings it to a new station. In the [Bellman example](mdp-bellman.en.md), arrival was worth 3.6 under optimal play. Here we don't even know the odds of each payout. Can we update the value at departure using just the first transition $(s,a,r,s')$?

<figure class="worked-update" lang="en" aria-label="Observed rewards on three transitions of one delivery trip">
<ol>
<li><small>Start → Station · s₀ → s₁</small><strong>First delivery: 1 point</strong><span>The robot hasn't decided whether to stop or charge.</span></li>
<li><small>Station → Charged · s₁ → s₂</small><strong>Charge: 0 points</strong><span>The final payout is still unknown.</span></li>
<li><small>Charged → End · s₂ → s₃</small><strong>Last delivery: 2 points</strong><span>The trip ends. No more rewards follow.</span></li>
</ol>
<figcaption>Try estimating the value at departure twice: once with the whole trip, then with just the first step.</figcaption>
</figure>

## Monte Carlo uses the observed outcome

<!-- path:step -->

Monte Carlo (MC) waits for the full sequence $[1,0,2]$. With $\gamma=0.9$, the last 2 points arrive two steps after the first reward, so we discount them twice:

$$
G_0=1+0.9\times0+0.9^2\times2=2.62.
$$

<!-- path:result -->

The table currently says $V(s_0)=1$. With a step size of $\eta=0.2$, we close only a fifth of the gap. The new estimate is $1+0.2(2.62-1)=1.324$, not 2.62.

Following $\pi$ from $s_0$ to true termination gives an unbiased sample of $V^\pi(s_0)$. A single trip can still be far off. Dropping the tail at a cutoff or mixing in trips from other policies can introduce bias.

## TD combines one observation with an imperfect estimate

<!-- path:step -->

On arrival, Bellman's split gives $G_0=1+0.9G_1$. We know the 1 but not $G_1$. One-step **temporal difference (TD)** learning substitutes the estimate $V(s_1)=1.5$ for $G_1$, giving a target $y_0$ and a prediction error $\delta_0$:

$$
y_0=1+0.9\times1.5=2.35,\qquad
\delta_0=y_0-V(s_0)=1.35.
$$

Starting again from 1 gives $1+0.2\times1.35=1.27$. Using an estimate to build a target is called **bootstrapping**. It lets us update on arrival but can propagate errors back to earlier states.

Hold the table $V$ fixed and sample the first step repeatedly from $s_0$ under $\pi$. The expected target $y_0$ is one Bellman evaluation backup, $(T_\pi V)(s_0)$, not necessarily the true value $V^\pi(s_0)$.

<!-- path:result -->

The rest of the trip actually paid $G_1=0+0.9\times2=1.8$, or 0.3 more than predicted. Discount the gap one step: $0.9\times0.3=0.27$, exactly $2.62-2.35$.

Wait $n$ steps and estimate only what follows the $n$ observed rewards. This gives the $n$-step return:

$$
G_t^{(n)}=\sum_{k=0}^{n-1}\gamma^k r_{t+k}+\gamma^nV(s_{t+n}).
$$

At true termination, stop summing and drop the tail value. Larger $n$ uses more observed rewards and usually relies less on bootstrapping. How long to wait depends on reward noise and the quality of the estimates.

## An episode boundary is not always termination

<!-- path:step -->

The log stops after 1 point. A different table values the station at 5. Do we use 1 or $1+0.9\times5=5.5$? It depends on why the log stops.

| Situation | Bootstrap? | Which value? |
| --- | --- | --- |
| Success or failure ends the task | No | Terminal value 0 gives a target of 1 |
| An external time limit cuts the trip short | Yes | The last observation before reset gives 5, so the target is 5.5 |
| The environment resets automatically | Depends on why it reset | Never use the next episode's initial observation |

<div class="drl-lab" data-drl-lab="boundary"><p>Static example: reward=1, next value=5, γ=0.9. The target is 1 at true termination and 5.5 at external truncation.</p></div>

If “finish within 20 steps” defines the task itself, reaching the limit may be genuine termination; remaining time should also be represented in the state. Not every time limit has the same semantics.

```python
def td_target(reward, next_value, gamma, terminated):
    if terminated or gamma == 0:
        return reward
    return reward + gamma * next_value

assert td_target(1.0, 5.0, 0.9, True) == 1.0
assert td_target(1.0, 5.0, 0.9, False) == 5.5
assert td_target(1.0, float("nan"), 0.9, True) == 1.0
```

Return the reward directly rather than multiplying an invalid successor estimate by zero: `0 * NaN` is still NaN. A zero discount also needs no successor estimate; callers should skip those unnecessary value evaluations.

## SARSA versus Q-learning: whose next action?

<!-- path:optional -->

Replace the single station value $V(s')$ with two entries: A (stop) and B (charge). Which one should update $Q(s,a)$ for the preceding step?

SARSA reads the entry for the next action $a'$ that the behavior policy actually sampled. Q-learning takes the largest entry in the row, targeting a greedy policy:

$$
y_{\rm SARSA}=r+\gamma Q(s',a'),\qquad
y_{\rm Q}=r+\gamma\max_{a'}Q(s',a').
$$

At true termination both continuation terms vanish. Here arrival pays 1 and the trip continues. Let $Q(s',\cdot)=[2,5]$. This time the robot explores and picks A instead of B.

| Update | Entry at the station | Target for the preceding step |
| --- | --- | --- |
| SARSA | A, the action taken: 2 | $1+0.9\times2=2.8$ |
| Q-learning | B, the highest estimate: 5 | $1+0.9\times5=5.5$ |

Both methods allow exploration. Q-learning can observe the robot stop and still base its target on charging. That's off-policy control. Given $(s,a)$ and a real transition in the same MDP, one-step Q-learning needs coverage of state–action pairs but no importance ratio for the current action. That argument doesn't justify [combining several steps from old trips without correction](dqn.en.md#multistep-off-policy).

## Compare three targets on the same trajectory

<!-- path:step -->

Return to $[1,0,2]$ with true termination after step three. Fix $V(s_1)=1.5,V(s_2)=1$ and $\gamma=0.9$. Does waiting to see the zero for charging bring us closer to the MC return?

| Last observation | Target at departure | How we value the rest |
| --- | --- | --- |
| One-step TD: arrival | $1+0.9\times1.5=2.35$ | Station estimate: 1.5 |
| Two-step TD: full battery | $1+0.9\times0+0.9^2\times1=1.81$ | Charged estimate: 1 |
| Full MC: last delivery | $1+0.9\times0+0.9^2\times2=2.62$ | No value after termination |

<!-- path:result -->

We predicted 1 for the last job and got 2. Back at departure the gap is $0.9^2\times(2-1)=0.81$, wider than the one-step gap of 0.27.

A miss on one trip doesn't measure bias. The bias–variance tradeoff concerns repeated sampling. With an accurate value estimator (critic), waiting longer may just add reward noise.

## Why is TD a semi-gradient update?

<!-- path:optional -->

For linear approximation $V_\theta(s)=\theta^\top x(s)$, the update is:

$$
\theta\leftarrow\theta+\eta\,[r+\gamma V_\theta(s')-V_\theta(s)]x(s).
$$

Hold 2.35 fixed and differentiate the prediction at departure. The error of 1.35 multiplies $x(s)$ because no gradient flows through $V_\theta(s')$. Differentiating the full squared residual on this sample would replace $x(s)$ with $x(s)-\gamma x(s')$. Both can look like mean squared error (MSE) in code, yet give different gradients.

An MC return is independent of the value parameters, like a supervised label. A TD target is fixed only for this gradient calculation. Recomputing it propagates information sooner but can destabilize function approximation. [Fitted Q](fitted-q.en.md) gives a counterexample. [DQN](dqn.en.md) turns the arrival record into a network loss.

## Even tabular convergence has assumptions

<!-- path:optional -->

For a finite-state MDP with bounded rewards and $0\le\gamma<1$, on-policy tabular TD(0) for a fixed policy converges under suitable sampling and learning-rate conditions, including infinitely many visits to each state being estimated. Standard stochastic-approximation conditions require each state’s step sizes to satisfy $\sum_t\eta_t=\infty$ and $\sum_t\eta_t^2<\infty$: keep enough opportunity to correct errors while gradually reducing sampling noise.

Keep using 0.2 and the sum of squared step sizes diverges. A constant step size can help track change but loses that guarantee. Nonlinear approximation, off-policy data and poor coverage also warrant care. Check updates in a tiny table before adding a network.

## Check the implementation assumption

<!-- path:optional -->

<details markdown="1">
<summary>Does replacing done with terminated fix every boundary bug?</summary>

No. Check when the vector environment resets. Suppose collection cuts off at the station, worth 5. The next trip starts in a state worth 1. Using the wrong observation would turn a target of 5.5 into $1+0.9\times1=1.9$.

- **Next-step** is the default for Gymnasium v1.1's built-in synchronous and asynchronous vector environments. On call $k$ to `step`, keep the transition ending at the station. On call $k+1$, that sub-environment resets and returns the next trip's starting observation. Skip or mask that row: a reset isn't a transition.
- **Same-step** resets on call $k$ itself. The returned observation is already the new starting state. Recover the station observation for that sub-environment from `info["final_obs"]`.

See [Farama's explanation of vector autoreset modes (2025)](https://farama.org/Vector-Autoreset-Mode).

GAE also needs separate masks for bootstrapping and recurrence across episode boundaries. The [Actor–Critic chapter](actor-critic-gae.en.md) explains them separately. Inspect the environment API before choosing how to store arrays.

</details>

References: [Gymnasium v1.1.0 on termination and truncation](https://gymnasium.farama.org/v1.1.0/tutorials/gymnasium_basics/handling_time_limits/), [Watkins and Dayan (1992), §2–3: Q-learning sampling and convergence](https://www.gatsby.ucl.ac.uk/~dayan/papers/cjch.pdf). Next, see [how to update a policy directly](policy-gradients.en.md).
