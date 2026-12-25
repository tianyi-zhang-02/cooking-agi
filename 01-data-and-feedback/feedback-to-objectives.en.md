# From feedback to objectives: no click is not a dislike

[中文](feedback-to-objectives.md) · **English**

You receive a click log to train a recommender. Marking clicks as 1 and everything else as 0 is convenient, but “everything else” mixes unshown items, unnoticed impressions, disinterest, and bad timing.

**Before picking a loss, decide what the observation actually supports.** All examples here are synthetic, not company data.

## Separate different kinds of absence

<!-- path:step -->

| Observation | What it supports | What it doesn't establish |
| --- | --- | --- |
| No exposure record | No observed encounter | The user rejected the item |
| Shown, not clicked | No click in this position and context | The item is always irrelevant |
| Clicked, then left | The click did not lead to sustained reading | Necessarily poor quality; the answer may already have been found |
| Saved or explicitly endorsed | A more specific positive signal | That it is interchangeable with a click |

Suppose a category of articles had 100 chances to appear, was shown 10 times, and received 6 clicks. Is the rate 6% or 60%?

Let $x$ be user context, $i$ a candidate, $E$ exposure, and $C$ a click. If clicking requires exposure:

$$
P(C=1\mid x,i)=P(E=1\mid x,i)\,P(C=1\mid E=1,x,i).
$$

The left side asks how likely a candidate opportunity is to lead to a click. From all 100 opportunities we estimate $6/100=6\%$. A logged click-through rate (CTR) usually starts with the 10 impressions, giving $6/10=60\%$, the second factor on the right. Multiply by the probability of being shown and the two sides agree: $0.1\times0.6=0.06$.

The display policy determines which items enter the impression log. Even when comparing two logged CTRs, check what was shown and under what conditions.

Existing logs may not let us separate these effects. [Recommendations as Treatments](https://arxiv.org/abs/1602.05352) develops propensity-based approaches to selection bias in learning and evaluation. Adding weights does not guarantee that every source of bias disappears.

## Work through it: more clicks need not mean stronger preference

<!-- path:step -->

Call those articles category B and add a popular category A. Each has 100 opportunities to appear. To keep the calculation simple, assume random exposure within each category, identical positions, and complete feedback. Click counts below are expected counts.

| Category | Exposure probability | Exposures | Click probability given exposure | Clicks |
| --- | --- | --- | --- | --- |
| A: popular topic | 0.9 | 90 | 0.2 | 18 |
| B: niche topic | 0.1 | 10 | 0.6 | 6 |

<!-- path:result -->

A gets three times as many clicks as B, but nine times as many impressions. Per impression, A's click rate of $18/90=20\%$ is actually lower than B's $6/10=60\%$.

Together the categories got 24 clicks. What should we divide by?

- **What fraction of opportunities led to a click?** Each category had 100 opportunities, giving $24/200=0.12$.
- **What was the CTR among displayed items?** The log has 90 impressions for A and 10 for B, giving $24/100=0.24$.

What if A and B split impressions equally? We can no longer use the original 24 clicks. Each category's CTR now gets half the weight, giving a mean click probability of $(0.2+0.6)/2=0.4$ per impression. The users and content haven't changed, just the share of impressions each category gets.

This still measures clicks, not satisfaction. Even with equal opportunities, an appealing headline need not indicate valuable content.

## Why does inverse propensity weighting help, and when does it fail?

<!-- path:step -->

Can we estimate that 0.4 from a log so heavily tilted toward A? If we also know the exposure probabilities and the number of target opportunities, we can let each rare impression stand in for more opportunities like it. That's the idea behind inverse propensity weighting (IPW).

Let $E_j$ indicate whether opportunity $j$ is observed, $Y_j$ its feedback under the specified exposure conditions, and $e_j$ its observation probability:

$$
\hat\mu_{\mathrm{IPW}}=\frac{1}{N}\sum_{j=1}^{N}\frac{E_jY_j}{e_j}.
$$

Start with B. An unshown item has $E_j=0$, and an impression without a click has $Y_j=0$. Only the six clicks contribute to the weighted sum. Each gets weight $1/0.1=10$, for a total of $6/0.1=60$. That's an estimate of how many clicks B would get if shown on all 100 opportunities. The same calculation gives $18/0.9=20$ for A.

<!-- path:result -->

The denominator $N$ counts **target opportunities, not logged impressions**. Each category has 100 opportunities, exactly half the total, giving $(18/0.9+6/0.1)/200=0.4$.

Why does the code sum just two terms when the formula sums over individual opportunities? Within each category, every opportunity has the same $e_j$. We can count the clicks first and compute `clicks / propensity` once per category.

```python
opportunities = 200
clicks_and_propensities = [(18, 0.9), (6, 0.1)]
estimate = sum(clicks / propensity for clicks, propensity in clicks_and_propensities) / opportunities
clipped = sum(clicks / max(propensity, 0.25)
              for clicks, propensity in clicks_and_propensities) / opportunities
assert abs(estimate - 0.4) < 1e-12
assert abs(clipped - 0.22) < 1e-12
```

Why can this work? Under ignorable selection, conditional on recorded context and potential feedback, $\mathbb E[E_jY_j/e_j]=Y_j$. This requires sufficient recorded selection variables, correct propensities, consistent outcomes, and nonzero observation probability across the target population.

- **Never exposed:** with $e_j=0$, division cannot reveal the response. You need additional data.
- **Rare exposure:** one example can receive an enormous weight and drive high variance.
- **Clipping:** flooring propensities at 0.25 cuts the weight of each B click from 10 to 4, changing the estimate to $(20+6\times4)/200=0.22$. Stability trades against bias; report both concerns.
- **Missing selection variables:** a plausible estimated propensity does not guarantee correction of unobserved bias.

Check these conditions before using IPW. If they do not hold, explain what data is missing and how it could bias the estimate, rather than treating a weighted result as necessarily unbiased.

This relates to off-policy evaluation with target-to-logging-policy probability ratios, but the data convention differs; do not copy denominators between them. That line is in [offline RL and OPE](../05-post-training/deep-rl/offline-and-ope.en.md); the doubly robust estimator, which combines such weights with a value model, is in [per-decision weights, doubly robust, and LSTD](../05-post-training/deep-rl/ope-estimators.en.md).

### Unbiased does not mean accurate on every log {#weight-variance}

Take one opportunity whose potential outcome is fixed at $Y=1$: it would receive a click if exposed. Exposure is a coin flip with probability $e$. Its contribution to the weighted total, $Z=EY/e$, has just two possible values:

| Exposure probability | Contribution when unobserved | Contribution when observed | Mean | Variance |
| --- | --- | --- | --- | --- |
| $e=0.5$ | 0 with probability 0.5 | 2 with probability 0.5 | 1 | 1 |
| $e=0.1$ | 0 with probability 0.9 | 10 with probability 0.1 | 1 | 9 |

Both rows are unbiased. The second is much more likely to alternate between seeing nothing and receiving a contribution of 10. **Unbiasedness concerns the average over repeated samples, not the accuracy of every log.** An IPW estimate of a proportion can even exceed 1 in a finite sample; it is not a per-example predicted probability.

<details markdown="1">
<summary>Calculate the mean and variance</summary>

With $Y=1$ fixed, $\mathbb E[Z]=e(1/e)=1$ and $\mathbb E[Z^2]=e(1/e^2)=1/e$. Thus $\operatorname{Var}(Z)=1/e-1$. Enumerating both outcomes gives an exact check, without relying on a random simulation:

```python
from fractions import Fraction

def contribution_moments(propensity, floor=Fraction(0)):
    if not 0 < propensity <= 1 or not 0 <= floor <= 1:
        raise ValueError("propensity must be positive; probabilities cannot exceed one")
    weighted_value = 1 / max(propensity, floor)
    outcomes = [(1 - propensity, 0), (propensity, weighted_value)]
    mean = sum(probability * value for probability, value in outcomes)
    variance = sum(probability * (value - mean) ** 2 for probability, value in outcomes)
    return mean, variance

assert contribution_moments(Fraction(1, 2)) == (1, 1)
assert contribution_moments(Fraction(1, 10)) == (1, 9)
assert contribution_moments(Fraction(1, 10), Fraction(1, 4)) == (
    Fraction(2, 5), Fraction(36, 25)
)
```

The last assertion caps the weight at 4 instead of 10. Variance falls to 1.44, but the mean falls from 1 to 0.4. Averaging $N$ independent, identically distributed opportunities divides the single-opportunity variance by $N$; repeated behavior from the same user may be correlated. This calculation illustrates the cost of weighting, not evidence that a real log satisfies random exposure.

</details>

## Define what each label means {#make-labels-a-checkable-contract}

<!-- path:step -->

Suppose the goal is learning which technical articles people want to finish. Specify at least:

- **Unit:** one user–item encounter, or a week's aggregated behavior?
- **Observation window:** when is feedback complete enough to label? Don't call an unfinished window negative.
- **Negative source:** explicit rejection, exposed-but-unclicked, and random samples carry different evidence.
- **Missingness:** absent exposure or duration must remain distinguishable from zero.
- **Split boundary:** use only information available before prediction; prevent inappropriate user or session leakage.

```mermaid
flowchart TD
    A["Raw events"] --> B["Exposure, time, source checks"]
    B --> C["Keep feedback types separate"]
    C --> D["Training examples"]
    C --> E["Independent evaluation slices"]
    D --> F["Objective and sampling comparisons"]
    E --> F
```

## Multiple signals are not just an OR

<!-- path:step -->

When behaviors differ greatly in frequency, combining them into one positive label can let the common behavior dominate. One option is a shared encoder with separate prediction tasks:

$$
L=\lambda_r L_{\mathrm{retrieval}}+\sum_t\lambda_t L_t.
$$

Here $L_{\mathrm{retrieval}}$ is the shared encoder's main retrieval objective, $L_t$ is the prediction loss for behavior type $t$, and the $\lambda$ terms are weights. This is a design to test, not a conclusion. Sparse tasks may learn poorly, and objectives can conflict. Inspect coverage, loss scales, and gradient effects; weights need validation rather than arbitrary values in an architecture diagram.

A sampled contrastive negative is also a training construction. It asks the model to distinguish positives within a candidate set; it does not establish that every unlabeled candidate is irrelevant. A hard negative is difficult for the current model; it isn't necessarily a verified negative.

## What happens to missing labels in multi-task training?

<!-- path:step -->

Suppose examples can have click, save, and explicit-rejection labels. Some exposures have confirmed absence of a save; other logging paths never collected save events. The latter should not silently become zero.

Let $m_{it}\in\{0,1\}$ indicate whether example $i$ has a usable label for task $t$. One task-normalized design is:

$$
L_t=\frac{\sum_i m_{it}\,\ell(\hat y_{it},y_{it})}{\sum_i m_{it}},\qquad \sum_i m_{it}>0.
$$

Test two otherwise identical examples. The first has an unknown save label, so $m=0$ and it contributes nothing to the save task. The second is a confirmed non-save: its label is 0 **but $m=1$**. It supplies a negative example. The denominator for the save loss is therefore 1, not 2. Likewise, scrolling away isn't always explicit rejection: some interfaces use scrolling simply to continue browsing.

Skip a task when the batch has no labels for it. In distributed training, aggregate numerators and valid counts as intended. Per-task normalization prevents missing labels alone from diluting that task, but does not automatically balance gradients. Task weights, noise, and interference still need inspection.

## A runnable check

<!-- path:optional -->

This checks a data convention, not true preferences.

```python
events = [
    {"item": "alpha", "exposed": True, "clicked": True},
    {"item": "beta", "exposed": True, "clicked": False},
    {"item": "gamma", "exposed": False, "clicked": False},
]

def observed_label(event):
    if not event["exposed"]:
        return None
    return int(event["clicked"])

assert [observed_label(event) for event in events] == [1, 0, None]
```

Zero means exposed-but-unclicked, not disliked. Treating it as a negative requires an explicit approximation and scope.

## Test whether the signal helps

<!-- path:step -->

Hold the model, candidate set, and compute budget fixed when changing labels or sampling; hold the data fixed when comparing architectures. This helps identify where an improvement came from. Evaluate both the overall result and predefined user groups, using independent human labels or behavioral feedback as a reference. If the same teacher generates training labels and judges the result, a higher score may only show closer agreement with that teacher's preferences.

If scores don't move, inspect coverage of the intended population and whether the metric can detect the improvement before buying a larger model. One failed experiment neither disproves the signal nor proves that scale will rescue it.

Another common mistake is declaring a new signal useless because it helps a small population without moving the overall score. The opposite mistake is selecting one winning slice afterward and declaring success. Specify the target population, primary metric, and regression guardrails before testing on independent data. Then distinguish a signal that never reached the intended examples from one that reached them but did not help.

Continue with [dual-encoder objectives](../04-search/dual-encoder.en.md) to see false negatives turn into gradients, or [metric robustness](../07-evaluation/metric-robustness.en.md) to calculate how averages conceal regressions.
