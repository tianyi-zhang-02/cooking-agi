# PPO clipping: why not keep increasing the probability?

[中文](ppo-clipping.md) · **English**

> Reading time: ~9 min · Last reviewed: 2026-10

Last week you made braised pork with five spoons of sugar, and everyone at home said it was tasty. Today you're making it again and think: sweet was good, so why not a bit more? Six spoons, seven, eight… **How many spoons can that one “tasty” justify?**

![On the left, last week's pot of braised pork: five spoons of sugar, and the verdict was tasty. On the right, today's spoons: five were tasted, and the sixth is 20% more, still covered by that “tasty”. Two more are drawn dashed: they need a new pot to taste first](../assets/scene-sugar-spoons.en.svg)

That “tasty” was about the pot with five spoons. It can justify six. Beyond that, the pot no longer tastes like the one everyone tried, so the verdict shouldn't count any more. That doesn't mean the pot may never hold more than six spoons. Going further needs a new reason, such as cooking another pot and letting everyone taste it.

PPO training works the same way. The chance of a correct answer rises from 40% to 60%. If PPO uses a clip parameter of 0.2, why didn't the probability stop at $40\%\times1.2=48\%$?

PPO can train on the same batch several times. The policy changes, but the answers in that batch still come from the old policy. How much should we keep rewarding the model for getting one question right? Clipping limits **the incentive from that sample**, as a single addition problem illustrates.

> The braised-pork analogy covers one thing: how far one good verdict can justify moving in the same direction. Five to six spoons is 20% more, matching a clip parameter of 0.2. What it leaves out is the ratio itself: PPO compares the probability of the same answer now and when it was sampled. And this cap applies only to the branch with a positive advantage; with a negative advantage, the clip limits how far the probability is pushed down.

## After a correct answer, how does the probability change? {#worked-update}

<!-- path:step -->

Reduce the task to one token: ask “What is 2 + 3?” and allow only “5” or “6.” A correct answer earns 1; an incorrect answer earns 0.

Suppose the rollout policy answers correctly 40% of the time, and the Critic estimates a return of 0.4. This sample answers “5” and earns 1, exceeding that expectation by $1-0.4=0.6$. That difference is the advantage in this example.

After some updates, the probability of “5” reaches 60%. Relative to the original 40%, the ratio is $0.6/0.4=1.5$. Multiplying ratio by advantage gives $1.5\times0.6=0.9$; making “5” even more likely would keep increasing this term.

PPO adds a clipped branch. With $\epsilon=0.2$ and positive advantage, that branch uses a ratio no greater than 1.2. The objective takes the smaller result:

$$
\min(1.5\times0.6,\;1.2\times0.6)=0.72.
$$

<!-- path:result -->

Now try 48%: $0.48/0.4=1.2$, giving the same $1.2\times0.6=0.72$. Moving from 48% to 60% makes a correct answer more likely but adds nothing to this sample's contribution. Other samples can still move the shared parameters, so **the actual probability can still be 60%**.

If the sample had answered “6,” it would fall below expectation, with advantage $0-0.4=-0.4$. Training would favor lowering its probability instead. The clipping direction reverses too, as we will see below.

## Back to language models

<!-- path:step -->

The example considered one token and omitted a KL reward term. For a longer answer, the calculation is still made at each generated position: state $s_t$ is the prompt plus prefix, and action $a_t$ is the sampled token.

$$
\rho_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{old}}(a_t\mid s_t)}.
$$

$$
\begin{aligned}
c_t&=\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon),\\
\ell_t&=\min(\rho_t\hat A_t,c_t\hat A_t).
\end{aligned}
$$

Here $t$ is the generation position, not the training iteration. The denominator comes from **the policy that generated this batch** and stays fixed while the batch is reused. The Reference is a different training anchor; it does not supply this denominator.

PPO maximizes an objective built from these sampled terms; code usually minimizes its negative. The earlier 0.72 was one sample's contribution, not the whole batch's average score.

## Compare positive and negative advantages

<!-- path:step -->

The figure uses $A=1$ and $A=-1$ to show the two directions. Switch the sign and drag $\rho$; its vertical-axis values therefore differ from the earlier example with $A=0.6$.

<!-- widget:tx-ppo-clip -->

| Advantage | Probability change | Effect of clipping |
|---|---|---|
| $A_t>0$ | Increases | Stop adding incentive beyond ratio $1+\epsilon$ |
| $A_t>0$ | Decreases | Retain the gradient favoring an increase |
| $A_t<0$ | Decreases | Stop adding incentive below ratio $1-\epsilon$ |
| $A_t<0$ | Increases | Retain the gradient favoring a decrease |

This is not a flat cutoff at both ends. **A large move in the direction favored by the advantage stops earning more encouragement; a move against that direction still needs correction.**

<details markdown="1">
<summary>How does one min produce both clipping directions?</summary>

A negative $A_t$ reverses the ordering under multiplication. Written separately:

$$
\begin{aligned}
A_t>0:\quad\\
\ell_t=\min(\rho_t,1+\epsilon)A_t,\\[6pt]
A_t<0:\quad\\
\ell_t=\max(\rho_t,1-\epsilon)A_t.
\end{aligned}
$$

Positive advantage clips only the upper side; negative advantage clips only the lower side. With $A_t=0$, this sampled term is zero. Inside the plateau, its local derivative with respect to the ratio is zero; the boundary itself is a nondifferentiable point of the piecewise function.

</details>

## Does a clipped token still have a gradient? {#clipped-token-gradients}

<!-- path:step -->

Return to the addition problem. As the probability of “5” rises from 40% to 60%, the probability of “6” falls from 60% to 40%. For each possible sample, compute the loss the code minimizes, $L_t=-\ell_t$:

- Sample “5”: $\rho_t=0.6/0.4=1.5$ and the advantage is $0.6$. Then $L_t=-\min(0.9,0.72)=-0.72$. Nudging the probability near 60% changes the 0.9 term but leaves the 0.72 selected by `min` unchanged. The gradient is zero.
- Sample “6”: $\rho_t=0.4/0.6=2/3$ and the advantage is $-0.4$. The actual ratio is already below 0.8. The `min` selects the term computed at the lower bound of 0.8, giving $L_t=-[0.8\times(-0.4)]=0.32$. This gradient is zero too.

**What if the probability moves the other way?** To isolate the direction, switch to four independent sampled positions. Each has an old probability of 0.5. Use advantages of $\pm1$ as in the figure and keep $\epsilon=0.2$.

Start with the two rows where the advantage is $-1$. At a current probability of 0.3 the ratio is $0.3/0.5=0.6$, so the objective takes $\min(-0.6,-0.8)=-0.8$. Pushing the ratio lower buys nothing. At 0.7 the ratio is $0.7/0.5=1.4$, so the objective takes $\min(-1.4,-1.2)=-1.4$. Making this action more likely still hurts. The loss column flips the signs of these objective values.

| Current probability | Ratio | Advantage | $L_t$ | Gradient with respect to current log-probability |
|---|---|---|---|---|
| 0.7 | 1.4 | +1 | −1.2 | **0**: enough movement in the favored direction |
| 0.3 | 0.6 | +1 | −0.6 | **−0.6**: a favored token became less likely; correct it |
| 0.3 | 0.6 | −1 | +0.8 | **0**: the unfavorable token is already much less likely |
| 0.7 | 1.4 | −1 | +1.4 | **+1.4**: an unfavorable token became more likely; correct it |

<!-- path:result -->

All four ratios lie outside the interval, but only two terms have zero gradient. With a nonzero advantage, the local derivative with respect to the ratio vanishes in just two cases: positive advantage with a ratio above 1.2, or negative advantage with a ratio below 0.8. Computing `clamp` isn't enough. The `min` must actually select the flat branch.

Why is the last gradient $+1.4$ rather than $+1$? The table differentiates with respect to the selected token's current **log-probability**, denoted by $u$. The old log-probability $u_{\rm old}$ and the advantage are fixed during this update. The last row uses the unclipped branch, so:

$$
\begin{aligned}
\rho_t&=e^{u-u_{\rm old}}, & \frac{\partial\rho_t}{\partial u}&=\rho_t,\\
L_t&=-\rho_t\hat A_t, & \frac{\partial L_t}{\partial u}&=-\hat A_t\rho_t.
\end{aligned}
$$

Substituting the last row gives $-(-1)\times1.4=+1.4$. The second row gives $-(+1)\times0.6=-0.6$ by the same calculation. Gradients with respect to logits or model parameters require backpropagating further.

<details markdown="1">
<summary>Check all 4 cases in PyTorch</summary>

This runs on CPU. Treating selected log-probabilities as leaf variables isolates the loss calculation; in a real model they come from a log-softmax over the vocabulary.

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

Replacing `sum()` with `mean()` divides the gradients by 4 without changing which are zero. The examples avoid the nondifferentiable boundaries at 0.8 and 1.2 so finite differences can check the derivatives.

</details>

### A flat term does not freeze the model {#other-gradient-paths}

Even when this token's policy-loss term is genuinely flat, its probability can still change.

| What else can update? | Small example |
|---|---|
| Other losses, such as KL or entropy | The current two-action distribution is 0.7/0.3 and the Reference is 0.5/0.5. The policy term can be flat while KL still favors moving toward the Reference |
| Other tokens and samples | Two different prompts share a parameter. The first sample contributes no gradient, but the second changes that parameter and therefore the first prompt's output |

Not every implementation uses a KL penalty or entropy bonus; check the actual configuration. Expand the two-action examples below if you want to follow the numbers.

<details markdown="1">
<summary>How large can the other gradients be when the policy term is flat?</summary>

The [CPU teaching script](../code/policy_gradient_checks.py) tests both mechanisms separately:

- **Other losses:** current probabilities are 0.7/0.3, both old and Reference probabilities are 0.5/0.5, and the first action has advantage +1. Add $0.1\,\mathrm{KL}(\pi\|\pi_{\rm ref})$ to the policy loss and subtract $0.01H(\pi)$. With respect to the first action's logit, the policy gradient is 0 but the total gradient is about 0.0196. This toy uses **exact KL summed over both actions**, not a sampled KL estimator.
- **Shared parameters:** two different prompts use the same scalar logit $z$ for their selected action. Both current probabilities are $p=\sigma(z)=0.7$ and old probabilities are 0.5, with advantages +1 and −1. These are the first and last rows of the table: the log-probability gradients are 0 and 1.4. Since $d\log p/dz=1-p$, the mean loss has gradient $(0+1.4)(1-0.7)/2=0.21$ with respect to the shared logit. An update still lowers the first action's probability.

</details>

The precise claim is that **this term contributes no local gradient through this policy-loss branch once it is on the plateau**. It does not mean the token is frozen. If an implementation changes the objective or clipping rule, follow its computation graph rather than drawing conclusions from the presence of `clamp` alone.

## What clipping does not fix

<!-- path:step -->

PPO clipping compares an action's probability with its probability under the old policy that sampled the batch. The KL penalty often used in RLHF measures drift from a reference model. The old policy changes with each fresh batch; the reference can stay fixed.

Policy loss alone can hide a large change. For positive advantage and a clip margin of 0.2, ratios of 1.3 and 1.6 give the same clipped objective even though the output distribution changed. Check KL, the fraction clipped and actual responses too.

It cannot tell whether the scoring standard is sensible. If a reward model favors verbose answers, the resulting advantages may encourage verbosity. The “good direction” is relative to the current estimate, not a guarantee of better outcomes for users.

It also does not impose a hard KL limit on the entire parameter update. Samples share parameters, and changes accumulate across rounds. [Spinning Up's PPO notes](https://spinningup.openai.com/en/latest/algorithms/ppo.html) therefore describe early stopping based on KL. PPO clipping is also different from gradient clipping, which acts directly on gradients.

GRPO often retains this kind of clipped objective while changing the advantage estimate. Continue with [GRPO, DPO, and RLVR](../after-ppo.en.md), or revisit [Reference and Critic](reference-and-critic.en.md) if the old policy and Reference still seem interchangeable.

If you are reading training code, [What exactly is being clipped?](../clipping-variants.en.md) compares Dual-clip, CISPO, and SAPO on the same inputs. On a first pass through PPO, there is no need to memorize these names yet.
