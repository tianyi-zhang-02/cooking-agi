# MDPs and Bellman: breaking the future into one step

[中文](mdp-bellman.md) · **English**

> Reading time: ~9–12 min · Last reviewed: 2026-11

A delivery robot pulls into a charging station. It can stop now for 2 points or spend a step charging for no reward, then earn 4 points on one last delivery. Is the extra step worth it?

Suppose a point earned one step later is worth nine tenths of a point now. We write that discount as $\gamma=0.9$.

<figure class="worked-update worked-update--pairs" lang="en" aria-label="Discounted returns for the two choices on arrival">
<ol>
<li><small>A · Stop now</small><strong>2 + 0.9 × 0 = 2</strong><span>The robot earns 2 points. The terminal state is worth zero.</span></li>
<li><small>B · Charge first</small><strong>0 + 0.9 × 4 = 3.6</strong><span>The delivery is worth 4 once the battery is full. On arrival, that reward is still one step away.</span></li>
</ol>
<figcaption>Knowing the value of a full battery is enough to make the decision. What if we haven't worked out that value yet?</figcaption>
</figure>

## Specify what the environment provides

<!-- path:step -->

The robot hasn't moved while charging. If the state says only “at the station,” how can we tell whether it can make the delivery?

In a **Markov decision process (MDP)**, action $a$ in state $s$ earns reward $r$ and leads to $s'$ with probability $P(s'\mid s,a)$. The discount $\gamma$ sets the weight of future rewards. The Markov property means that given $s,a$, more history tells us nothing new about the joint distribution of reward and next state. Here the state needs to include the battery level.

A single observation may not suffice. A photo may not reveal whether an object is approaching or receding. Several frames, memory, or a belief state (a distribution over hidden states) can help. With a finite horizon, the same location may be worth more with 10 steps left than with 1. We include remaining time in the state; otherwise write $V_t^\pi(s)$.

Assume time-homogeneous dynamics and a stationary policy $\pi(a\mid s)$ that assigns action probabilities based on $s$ alone. Include any time or policy memory that affects decisions in the state.

The **return** $G_t$ sums one trip's discounted rewards from step $t$ onward. Its expectation starting in $s$ under $\pi$ is the **state value** $V^\pi(s)$:

$$
G_t=\sum_{k=0}^{T-t-1}\gamma^k r_{t+k},\qquad
V^\pi(s)=\mathbb E_\pi[G_t\mid s_t=s].
$$

Count the 4 points on the final transition. At true termination $T$, nothing remains: $G_T=V^\pi(s_T)=0$. A collection cutoff isn't termination. For continuing tasks, take $T=\infty$: bounded rewards and $0\le\gamma<1$ ensure absolute convergence. A discount of $\gamma=1$ works for finite horizons but can give a divergent sum in a continuing task.

The **action value** $Q^\pi(s,a)$ fixes the first action and follows $\pi$ thereafter. Suppose the robot flips a fair coin to stop or charge and always delivers once charged. The two actions are worth 2 and 3.6. The coin-flip policy is worth $(2+3.6)/2=2.8$. In general, $V^\pi(s)=\mathbb E_{a\sim\pi}[Q^\pi(s,a)]$.

## Bellman decomposes the same objective

<!-- path:step -->

In $0+0.9\times4$, charging pays 0 and the return starting one step later is 4. For any trip length, $G_t=r_t+\gamma G_{t+1}$.

Given $(s,a,s')$, the reward may still be random. Write its conditional mean as $r(s,a,s')$. The expected return from $s'$ under $\pi$ is $V^\pi(s')$. Average over actions and next states using the law of total expectation:

$$
V^\pi(s)=\mathbb E_{a\sim\pi,\,s'\sim P}
\left[r(s,a,s')+\gamma V^\pi(s')\right].
$$

Policy evaluation asks what we earn on average if we keep flipping the coin. For the optimal value, take the best of the action expectations: 3.6 rather than 2.8 at the station.

$$
V^*(s)=\max_a\mathbb E_{s'\sim P}[r+\gamma V^*(s')].
$$

If the payout is random, the robot must decide before seeing it. Replacing $\max_a\mathbb E[\cdot]$ with $\mathbb E[\max_a\cdot]$ lets it see the outcome first. The final example shows what that information is worth.

## Two value-iteration steps by hand

<!-- path:step -->

What does the robot choose before the 4 appears in its table? Call arrival at the station “start.” Set both “start” and “charged” to zero. Each round of value iteration reads only from the previous table:

| Iteration | Charged | Start, $\gamma=0.9$ | Start, $\gamma=0.4$ |
| --- | --- | --- | --- |
| 0 | 0 | 0 | 0 |
| 1 | 4 | $\max(2,0)=2$ | $\max(2,0)=2$ |
| 2 | 4 | $\max(2,0.9\times4)=3.6$ | $\max(2,0.4\times4)=2$ |

In round one, “start” still reads the old 0. The 4 reaches it in round two. At $\gamma=0.4$ charging is worth just 1.6, so stopping wins. The discount changes the objective, not the update rule. Try $\gamma=0.5$ for a tie.

<div class="drl-lab" data-drl-lab="bellman"><p>Adjust the discount and step through updates when the interactive loads. The table retains the complete static example.</p></div>

## Why the tabular update converges

<!-- path:step -->

Suppose two tables put the value of a full battery at 4 and 3. At $\gamma=0.9$ the next update gives 3.6 and 2.7 at the start.

<!-- path:result -->

The original gap of 1 has shrunk to 0.9.

Let $T$ now denote one full Bellman update rather than the endpoint of a trip. The infinity norm $\|V-W\|_\infty$ measures the largest absolute difference between matching entries. With finite states and actions, bounded rewards, and $0\le\gamma<1$, the optimal Bellman operator is a contraction in this norm:

$$
\|TV-TW\|_\infty\le\gamma\|V-W\|_\infty.
$$

Two facts do the work: the difference of maxima is bounded by the largest pointwise difference, and a probability-weighted average cannot enlarge the maximum error. After each update, the distance between two value tables is at most $\gamma$ times its previous value. Repeated updates converge to a unique fixed point.

At $\gamma=1$, finite-horizon tasks still allow backward induction, but the bound no longer gives a strict contraction. Nor does this prove convergence for [DQN](dqn.en.md): sampling error, function approximation, and network parameter updates change the problem.

## Policy iteration: evaluate, then improve

<!-- path:step -->

Value iteration applies the optimal Bellman backup each round. Policy iteration first evaluates $V^\pi$ exactly, then chooses the action maximizing $Q^\pi(s,a)$ at each state to get $\pi'$. At the station, we would first value the coin flip at 2.8, then replace it with a decision to always charge.

Let $T_{\pi'}$ denote a backup under the new policy. Even if we change only the first decision and follow the old policy thereafter, the maximum cannot fall below the old average:

$$
T_{\pi'}V^\pi(s)=\max_aQ^\pi(s,a)\ge V^\pi(s).
$$

By monotonicity of the Bellman operator, repeated application of $T_{\pi'}$ cannot reduce these values. Under the discounted assumptions above it converges to $V^{\pi'}$, so $V^{\pi'}\ge V^\pi$. This justifies exact policy improvement. Finite evaluation steps and neural approximation introduce errors; the guarantee does not transfer unconditionally.

## What happens when the system has a loop?

<!-- path:step -->

The charging example ends after two steps. Now fix a policy: state A gives reward 1, then stays in A with probability one half or moves to B with probability one half. B gives reward 2, then returns to A. With $\gamma=0.5$:

$$
V_A=1+0.5(0.5V_A+0.5V_B),\qquad V_B=2+0.5V_A.
$$

<!-- path:result -->

Substituting the second equation into the first gives $0.625V_A=1.5$, so $V_A=2.4,V_B=3.2$. This evaluates a fixed policy; there is no maximization over actions.

```text
           50% stay in A
                ↺
        A, reward 1 ──50%──→ B, reward 2
              ↑__________________|
                   100% to A
```

In matrix notation, $V=r+\gamma P_\pi V$, or $(I-\gamma P_\pi)V=r$. Solving this linear system and repeatedly applying the Bellman update address the same policy-evaluation problem. Explicitly storing and solving the matrix can be costly for many states, motivating sample-based updates. With linear features, one can instead solve a small system the size of the feature dimension; see [LSTD](ope-estimators.en.md).

## What does a small residual guarantee?

<!-- path:optional -->

Even without $V^*$ we can measure the largest change after one more update. If this Bellman residual satisfies $\|TV-V\|_\infty\le\varepsilon$, use $TV^*=V^*$, the triangle inequality and contraction:

$$
\|V-V^*\|_\infty\le\|V-TV\|_\infty+\|TV-TV^*\|_\infty
\le\varepsilon+\gamma\|V-V^*\|_\infty.
$$

Rearranging yields $\|V-V^*\|_\infty\le\varepsilon/(1-\gamma)$. A residual of 0.01 gives a bound of 0.1 at $\gamma=0.9$, but 1 at $\gamma=0.99$. Valuing the distant future more requires a tighter residual for the same value-error guarantee.

This needs the true Bellman residual over the entire state space. A small minibatch MSE does not establish that uniform bound: sampling noise and uncovered states matter.

## Visitation is not the stationary distribution {#discounted-occupancy}

<!-- path:optional -->

A stationary policy does not imply identical state distributions at every step. Let $\rho_0$ be the initial distribution and $p_t^\pi$ the state distribution at time $t$. Using row vectors, $p_{t+1}^\pi=p_t^\pi P_\pi$, where $P_\pi(s,s')=\sum_a\pi(a\mid s)P(s'\mid s,a)$.

For a continuing task with $0\le\gamma<1$, the normalized discounted state-visitation distribution is

$$
d_\gamma^\pi(s)=(1-\gamma)\sum_{t=0}^{\infty}\gamma^t p_t^\pi(s),
\qquad \sum_s d_\gamma^\pi(s)=1.
$$

Separate time zero and shift the remaining summation index to obtain its flow equation:

$$
d_\gamma^\pi=(1-\gamma)\rho_0+\gamma d_\gamma^\pi P_\pi.
$$

In contrast, a stationary distribution satisfies $d_{\rm stat}^\pi=d_{\rm stat}^\pi P_\pi$, without the initial-distribution term. Discounted visitation does not require $p_t^\pi$ to converge. Even the existence of a stationary distribution does not guarantee convergence of the marginals from a particular starting state.

Start in L and alternate between L and R, earning 1, 3, 1, 3, and so on. Take $\gamma=0.5$. The stationary distribution is $(1/2,1/2)$, but the marginals alternate forever between $(1,0)$ and $(0,1)$. L gets the even steps starting at 0. Each visit to R comes one step later and gets half as much weight:

$$
d_\gamma^\pi(L)=\frac{1-0.5}{1-0.5^2}=\frac23,
\qquad d_\gamma^\pi(R)=\frac{(1-0.5)0.5}{1-0.5^2}=\frac13.
$$

Writing $r_\pi(s)=\mathbb E_{a\sim\pi,s'\sim P}[r(s,a,s')]$, the discounted objective from the initial distribution becomes

$$
J(\pi)=\mathbb E_{s_0\sim\rho_0}[V^\pi(s_0)]
=\frac{1}{1-\gamma}\mathbb E_{s\sim d_\gamma^\pi}[r_\pi(s)].
$$

Here $J=2(\frac23\times1+\frac13\times3)=10/3$, matching the direct sum $(1+0.5\times3)/(1-0.5^2)$. Substituting stationary visitation would instead give $2\times2=4$, losing the discounted weighting associated with starting in L.

[TRPO §2](https://proceedings.mlr.press/v37/schulman15.pdf) uses unnormalized visitation frequencies; switching to $d_\gamma^\pi$ requires the $1/(1-\gamma)$ factor. The time weights in [policy gradients](policy-gradients.en.md) and the state–action occupancy $d_\gamma^\pi(s)\pi(a\mid s)$ used by [GAIL](gail.en.md#occupancy) need an explicit convention. Uniform replay sampling generally gives yet another state distribution: sharing an environment does not make these distributions interchangeable. Episodic tasks can retain normalization by adding a zero-reward absorbing state; visitation counted only before termination need not have unit mass.

## Change one assumption

<details markdown="1">
<summary>What if charging leads to 4 points with probability one half and zero otherwise?</summary>

At $\gamma=0.9$, charging is worth $0.9(0.5\times4+0.5\times0)=1.8$, so take 2 now. Moving the maximum inside the expectation lets the robot see the payout first, charge only for a 4-point job and stop otherwise. That would earn $(3.6+2)/2=2.8$ on average.

We're comparing expected returns, not the best possible outcomes. Risk sensitivity or constraints require an explicit change of objective.

</details>

Go back to the original station with its guaranteed 4-point job. A delivery that earns 1 and always ends at that station is worth $1+0.9\times3.6=4.24$ with optimal play afterward. At a new station we know only the first reward. [How can we estimate the rest from trip logs?](returns-and-td.en.md)

References: [RL foundations and value definitions](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html), [Ernst et al. (2005), §2: finite and infinite horizons](https://jmlr.org/papers/volume6/ernst05a/ernst05a.pdf).
