# Three KL estimators: similar values, different gradients

[中文](kl-estimators.md) · **English**

> Last reviewed: 2026-10 · Prerequisite: [Reference and Critic](reference-and-critic.en.md); derivations use expectations and logarithms

A training log reports negative `kl`, while another implementation uses an always-nonnegative expression. Is one wrong? Before reading the variable name, ask **which distributions are compared, which distribution produced the samples, and whether the value is logged or differentiated.**

For reading training logs, start with sections 1–3. For implementing a loss, continue to sampling and gradients. There is no need to memorize every derivation on a first pass.

## Fix the direction first {#direction}

<!-- path:step -->

At a fixed prompt and prefix, let $q$ be the current next-token distribution and $p$ the reference. We estimate:

$$
D_{\rm KL}(q\|p)=\mathbb E_{x\sim q}\left[\log\frac{q(x)}{p(x)}\right].
$$

Initially assume strictly positive probabilities on the same finite vocabulary, and define $r(x)=p(x)/q(x)$. On this page $x$ is the next token and $r$ is a probability ratio, not the prompt $x$ or reward $r$ of earlier notes. This is **reference divided by current policy**, not PPO's current/old ratio. The names $k_1,k_2,k_3$ are common conventions, not mandatory library names.

| Estimator | Can one sample be negative? | Expectation under $x\sim q$ |
| --- | --- | --- |
| $k_1=-\log r$ | Yes | Exactly KL |
| $k_2=\tfrac12(\log r)^2$ | No | Generally biased; a local approximation for nearby distributions |
| $k_3=r-1-\log r$ | No | Exactly KL under the support assumptions above |

A sample is not the whole distribution. Negative $k_1$ does not contradict nonnegative KL; sampling variation can also make a batch mean negative. Nonnegative $k_3$ does not make it the lowest-variance estimator for every problem.

## Calculate two tokens by hand {#two-tokens}

<!-- path:step -->

Let $q=[0.8,0.2]$ and $p=[0.5,0.5]$. A two-token vocabulary lets us enumerate the entire distribution; it is not a claim about actual model vocabularies.

<div class="worked-table" markdown="1">

| Token | $q$ | $k_1$ | $k_2$ | $k_3$ |
| --- | --- | --- | --- | --- |
| A | 0.8 | 0.4700 | 0.1105 | 0.0950 |
| B | 0.2 | −0.9163 | 0.4198 | 0.5837 |

</div>

<!-- path:result -->

Weighting by sampling probabilities 0.8 and 0.2 gives about 0.1927 for both $k_1$ and $k_3$, but about 0.1723 for $k_2$. Giving the rows equal weight would change the sampling distribution.

<figure class="worked-update" lang="en" id="sample-and-mean">
  <figcaption>Looking at k₁ alone · a negative sample is compatible with nonnegative KL.</figcaption>
  <ol>
    <li><small>Sample A · probability 0.8</small><strong>+ 0.4700</strong><span>The current policy favors A more than the Reference does.</span></li>
    <li><small>Sample B · probability 0.2</small><strong>− 0.9163</strong><span>The current policy assigns less probability to B.</span></li>
    <li><small>Weight by the current policy</small><strong>Mean ≈ 0.1927</strong><span>0.8 × 0.4700 + 0.2 × (−0.9163).</span></li>
  </ol>
</figure>

```python
import math

def kl_sample_terms(log_current, log_reference):
    if not all(math.isfinite(value) and value <= 0
               for value in (log_current, log_reference)):
        raise ValueError("Expected finite log-probabilities no greater than zero")
    log_ratio = log_reference - log_current
    return (-log_ratio, 0.5 * log_ratio ** 2,
            math.expm1(log_ratio) - log_ratio)

current = [0.8, 0.2]
reference = [0.5, 0.5]
terms = [kl_sample_terms(math.log(policy), math.log(anchor))
         for policy, anchor in zip(current, reference)]
means = [math.fsum(probability * row[column]
                   for probability, row in zip(current, terms))
         for column in range(3)]
assert math.isclose(means[0], means[2], abs_tol=1e-12)
print([round(value, 4) for value in means])
```

This is a scalar check, not a trainer. `expm1(z)` is more stable than `exp(z)-1` near zero; it cannot prevent overflow for extreme ratios. Record nonfinite values and inspect support and precision. Silently clipping changes the estimator and its unbiasedness claim.

## Why adding $r-1$ preserves the mean {#control-variate}

<!-- path:step -->

With the same support:

$$
\mathbb E_q[r-1]
=\sum_xq(x)\left(\frac{p(x)}{q(x)}-1\right)
=\sum_xp(x)-\sum_xq(x)=0.
$$

Thus $k_3=k_1+(r-1)$ adds a zero-mean term: a control variate can change sampling variation without changing the expectation. The inequality $\log r\le r-1$ makes $k_3$ nonnegative sample by sample.

$k_2$ has a different justification. For $z=\log r$, $k_3=e^z-1-z=\tfrac12z^2+O(z^3)$. When ratios are near one in relevant regions, $k_2$ keeps this local quadratic term. It is not exact for arbitrary policy shifts.

**Support matters.** If $q$ keeps only A while $p$ assigns half its mass to each of A and B, $\mathbb E_q[r]=0.5$, not 1. Top-k/top-p sampling changes the original softmax distribution. Model log-probabilities are not automatically actual sampling log-probabilities.

<details markdown="1">
<summary>Nonnegative k₃ can still fluctuate more than k₁</summary>

Change the current policy to $q=[0.99,0.01]$, keeping $p=[0.5,0.5]$. On the rare B sample, $p/q=50$, giving $k_3(B)\approx45.0880$. On A, it is only about 0.1881.

| Current policy q | Variance of one k₁ sample | Variance of one k₃ sample |
| --- | ---: | ---: |
| `[0.8, 0.2]` | 0.3075 | 0.0382 |
| `[0.99, 0.01]` | 0.2090 | 19.9583 |

These are exact sums of $\sum_xq(x)(k(x)-\mathbb E_q[k])^2$, not a sampling experiment. Both estimators remain unbiased in the second row, but k₃ occasionally produces a large value. For $n$ independent, identically distributed samples, the variance of the sample mean is the table value divided by $n$. Tokens within a sequence generally cannot be treated as independent samples.

</details>

## Old samples change the expectation {#old-samples}

<!-- path:step -->

Suppose an old policy $\mu$ generates the samples, then an update changes the current policy to $q$. Averaging recomputed $k_3$ estimates $\mathbb E_\mu[k_3(q,p)]$, not automatically $D_{\rm KL}(q\|p)$.

At a fixed prefix, if $\mu$ covers $q$, importance weighting gives:

$$
D_{\rm KL}(q\|p)=\mathbb E_{x\sim\mu}\left[\frac{q(x)}{\mu(x)}k_3(x)\right].
$$

<!-- path:result -->

For the same example, an old policy sampling both tokens equally gives an unweighted expectation of about 0.3394. Weights $q/\mu=[1.6,0.4]$ restore about 0.1927. Correction may increase variance; clipping changes the estimator again.

This corrects only the **action distribution at a given prefix**. If prefixes also come from an old policy, a current-token ratio does not correct the entire trajectory's state distribution.

## An unbiased value need not give an unbiased gradient {#gradients}

<!-- path:step -->

Monitoring KL generally needs no backpropagation. Using it in a loss requires another question: does the sampling distribution depend on parameters, and what is detached?

For $q=q_\theta$ and fixed $p$:

$$
\nabla_\theta\mathbb E_{x\sim q_\theta}[k_3(x,\theta)]
=\mathbb E_q\left[\nabla_\theta k_3+k_3\nabla_\theta\log q_\theta(x)\right].
$$

Holding sampled tokens fixed and differentiating only $k_3$ omits the second term. A small counterexample: take $q=[\sigma(\theta),1-\sigma(\theta)]$, $\theta=\log4$, and $p=[0.5,0.5]$. The true KL derivative is about **0.2218**; differentiating $k_3$ under fixed sampling weights gives an expected gradient of **0.3000**.

This does not make every use of $k_3$ incorrect. An algorithm may deliberately define an old-data surrogate, or retain the required derivatives through importance weights. Inspect the full objective, not just an estimator's unbiasedness label. [DeepSeekMath's GRPO equations](https://arxiv.org/html/2402.03300v3#S4.SS1.SSS1) include this nonnegative KL term; the distinction here is between a statistic and an update rule.

<details markdown="1">
<summary>What happens if each estimator is used directly as a loss?</summary>

Keep the prefix fixed, assume the same finite positive support, and hold the Reference independent of the parameters. Write $s_\theta(x)=\nabla_\theta\log q_\theta(x)$. **Sample from the current policy, but do not differentiate the sampling operation.** The three sample-loss derivatives are:

| Differentiate this term directly | Sample gradient | Expected gradient in the two-token example |
| --- | --- | ---: |
| $k_1$ | $s_\theta$ | 0 |
| $k_2$ | $\log(q/p)s_\theta$ | 0.2218 |
| $k_3$ | $(1-p/q)s_\theta$ | 0.3000 |

Why is the first expectation zero? Because $\mathbb E_q[s_\theta]=\sum_x\nabla_\theta q_\theta(x)=\nabla_\theta1=0$. The full KL gradient is $\mathbb E_q[\log(q/p)s_\theta]$, which matches the k₂ row. **A biased value estimate can give the right expected gradient; an unbiased value estimate can give the wrong one when differentiated directly.**

[Liu et al. (2025), §5 and Appendix C](https://arxiv.org/html/2510.01555v2) examine this distinction. The result depends on on-policy sampling and the gradient paths; it is not a blanket instruction to replace k₃ with k₂. Recheck old rollouts, clipping, prefix distributions, and reward shaping in the complete objective. In particular, differentiating k₁ directly is different from using detached k₁ in a reward.

The following finite-difference check keeps `sampling` fixed across both perturbations. In the full KL, the summation weights change with the parameter. It uses only the Python standard library and the earlier `kl_sample_terms` function.

```python
def binary_policy(parameter):
    positive = 1 / (1 + math.exp(-parameter))
    return [positive, 1 - positive]

def kl_objectives(parameter, sampling):
    policy = binary_policy(parameter)
    rows = [kl_sample_terms(math.log(value), math.log(0.5))
            for value in policy]
    exact = sum(value * math.log(value / 0.5) for value in policy)
    fixed = [sum(weight * row[column] for weight, row in zip(sampling, rows))
             for column in range(3)]
    return [exact, *fixed]

parameter = math.log(4)
sampling = binary_policy(parameter)
step = 1e-5
upper = kl_objectives(parameter + step, sampling)
lower = kl_objectives(parameter - step, sampling)
derivatives = [(high - low) / (2 * step) for high, low in zip(upper, lower)]
assert math.isclose(derivatives[0], derivatives[2], abs_tol=1e-8)
print([round(value, 4) for value in derivatives])
```

The derivatives are `[0.2218, 0.0, 0.2218, 0.3]`: full KL followed by fixed-sample k₁, k₂, and k₃. Rounding may display `-0.0`. A finite batch also has sampling noise; this calculation checks expectations, not an actual model update.

</details>

## Checks before using it in training {#implementation}

<!-- path:optional -->

| Check | Concrete question |
| --- | --- |
| Direction and sampling | Which model is current, reference, or old? Do behavior probabilities include temperature and truncation? |
| Valid positions | Answer tokens only? Include EOS? Exclude padding before computing statistics? |
| Units | Average over tokens or sum each response? How does length change the curve? |
| Purpose | Monitoring, reward shaping, or a differentiable regularizer? Where is detach applied? |
| Numerics | Does equality give zero? Have small shifts, extreme ratios, and missing support been tested? |

The chain rule decomposes full sequence KL into conditional KLs summed over current-policy prefixes. Arbitrary token averages or averages under old prefixes do not have the same definition.

Start by exactly enumerating this two-token example, then inspect sampled estimates over a large vocabulary. That is more informative than guessing what one logged `kl` value says about training.
