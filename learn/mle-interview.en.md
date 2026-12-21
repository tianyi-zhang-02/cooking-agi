# MLE practice: Feed ranking

[中文](mle-interview.md) · **English**

A feed shows 20 posts out of a million. A new ranking model lifts the click-through rate from 5% to 5.6%. **Would you roll it out to everyone?**

[Try five short experiments](../00-foundations/from-linear-to-neural.en.md#feed-case) with this feed, from the first click to the rollout decision.

## When is a non-click a negative? {#labels}

Start with the prediction: **will a user open a post within 24 hours of seeing it?**

A user saw 20 posts at 11 p.m. By the time you pulled the training data at 8 a.m., they’d opened two. Can you label the other 18 as negatives?

<!-- widget:feed-labels -->

<details markdown="1">
<summary>What goes in one row? Why use a sigmoid?</summary>

Suppose the user opens post 4 at 7 p.m., 20 hours after the impression. A zero in the morning batch would have mislabeled a positive. This is delayed feedback.

Use one row per impression: `(user, post, time shown, features available then, clicked)`. At serving time you know the first four fields. The last is the label. Keep it out of the inputs.

By 8 a.m. the two clicks are positives. The other posts still have 15 hours to get a click. If post 4 is the only one that does, we end up with 3 positives and 17 negatives.

In practice, you can wait for the whole batch to finish its 24-hour window and for any late logs to arrive. A post the user never saw had no chance to earn a click. Don’t count it as a negative.

**Why not run one softmax over the 20 posts?** A user can open several, or none. Give each post its own sigmoid instead. If each probability is 0.1, their sum is 2, the expected number of posts opened. You don’t need to assume the clicks are independent to add those expectations.

Change the question to “Given that the user opened at least one post, **which came first?**” Now there’s one winner. A softmax over the 20 posts makes sense.

</details>

[Compare sigmoid and softmax](../00-foundations/from-linear-to-neural.en.md#sigmoid-versus-softmax-independent-labels-or-a-mutually-exclusive-choice) · [Try the image classification question](self-check.en.md#practice-note-ded078d7adad581b)

## Why did cross-entropy return infinity? {#loss}

Didn’t we just rule out softmax? Only across different posts.

Take two impressions with known labels. Post 2 got a click and post 1 didn’t. Now the model gives **each post** two raw scores (logits). Click and no click are mutually exclusive for a single impression, so we can use softmax across each row.

<div class="compact-table" markdown="1">

| Post ID | No click | Click | Label |
| --- | ---: | ---: | ---: |
| 2 | 1000 | 0 | 1 |
| 1 | 0 | 0 | 0 |

</div>

The first two scores are 1,000 apart on purpose. Which row contributes more to the loss?

Write mean cross-entropy in NumPy using natural logs. Add 500 to both scores in the first row. The result should stay finite and unchanged.

<details markdown="1">
<summary>Work out the loss and gradient, then check the code</summary>

The model gave “no click” a score of 1000 on the post that got a click. Computing $e^{1000}$ overflows. Subtract 1000 from both scores and you get `[0, -1000]`. There’s a second trap: $e^{-1000}$ can round to zero. Take the log of that probability and you still get an infinite loss.

Let $s$ be the scores after subtracting the row maximum, and $y$ the correct class. Rewrite the negative log probability before evaluating it:

$$
\begin{aligned}
L &= -\log\frac{e^{s_y}}{\sum_j e^{s_j}} \\
  &= \log\sum_j e^{s_j} - s_y.
\end{aligned}
$$

Even if the exponential rounds to zero, the correct logit $s_y=-1000$ survives. The first loss is about $\log(1+0)-(-1000)=1000$. The second row gives both classes equal probability, so its loss is $\ln 2$. The mean is about **500.347**.

```python
import numpy as np

def mean_ce(logits, labels):
    scores = np.asarray(logits, dtype=float)
    shifted = scores - scores.max(axis=1, keepdims=True)
    log_norm = np.log(np.exp(shifted).sum(axis=1))
    correct = shifted[np.arange(len(scores)), labels]
    return (log_norm - correct).mean()

batch = [[1000, 0], [0, 0]]
assert np.isclose(mean_ce(batch, [1, 0]), (1000 + np.log(2)) / 2)
```

Adding 500 to both scores raises their maximum by 500 too, so the shifted scores don’t change. Check the sign of the gradient as well. For the first row’s click logit, the derivative of the mean loss is about $(0-1)/2=-0.5$. Gradient descent will raise that score. We divide by two because there are two examples, not because there are two classes.

</details>

[Work through softmax](../00-foundations/hand-write-kit.en.md#softmax-numerics) · [Try a numerical stability question](self-check.en.md#practice-note-082b16ce1acd2a23)

## How do you break a top-k tie? {#top-k}

A new user opens the feed. Now you need just one score per post: the probability that this user will click. Higher scores rank first.

Shrink the feed to two slots. Four candidates arrive as `(ID, score)` pairs: `(4, 0.8)`, `(2, 0.9)`, `(1, 0.8)`, `(3, 0.5)`. Smaller IDs win ties. When post 1 arrives, which post loses its spot?

Write a function that reads the stream once and returns the top k IDs in descending score order. Assume unique integer IDs and finite scores.

Reverse the input: the top two should still be `[2, 1]`. Try an empty stream, k = 0 and k larger than the input.

<details markdown="1">
<summary>Why keep the weakest post at the root?</summary>

Keep at most k entries in a min-heap. Once it’s full, an incoming post only has to beat the weakest one. The tie-breaker is easy to get backwards.

Posts 4 and 1 both score 0.8. We want to evict post 4 first, so store `(score, -ID)`. Now `(0.8, -4)` is smaller than `(0.8, -1)`, and post 1 takes post 4’s place.

<div class="compact-table" markdown="1">

| New ID | Score | IDs in rank order |
| --- | ---: | --- |
| 4 | 0.8 | 4 |
| 2 | 0.9 | 2, 4 |
| 1 | 0.8 | 2, 1 |
| 3 | 0.5 | 2, 1 |

</div>

```python
from heapq import heappush, heapreplace

def top_posts(posts, limit):
    if limit <= 0:
        return []
    best = []
    for post_id, score in posts:
        item = (score, -post_id)
        if len(best) < limit:
            heappush(best, item)
        elif item > best[0]:
            heapreplace(best, item)
    return [-key for _, key in sorted(best, reverse=True)]

posts = [(4, .8), (2, .9), (1, .8), (3, .5)]
assert top_posts(posts, 2) == [2, 1]
```

A heap guarantees the minimum at the root, but doesn’t sort the other entries. Sort the survivors before returning them. For n candidates and 1 ≤ k ≤ n, heap maintenance takes O(n log(k + 1)) time, the final sort takes O(k log k), and extra space is O(k).

</details>

## Can you pick 20 posts in 200 ms? {#feed}

All four posts came with scores. In production you have **200 ms** to return a feed and no time to score a million posts. Sketch the request path. Where does your top-k function fit?

Three sources run in parallel: followed authors take 45 ms, similar interests 80 ms, and fresh posts 60 ms. The rest of the work takes another 110 ms. Will you make the deadline?

Now add a rule: at most two posts per author. Can you still fill the feed if only eight authors remain?

<details markdown="1">
<summary>Follow one request and count both milliseconds and authors</summary>

Parallel retrieval takes as long as the slowest source. Merge the lists, deduplicate, check permissions, score, keep the top k, rerank and return. This request takes **80 + 110 = 190 ms**. To see whether 95% of requests meet the budget, measure p95 across end-to-end traces.

Retrieval gets at most 90 ms. If the interests source takes 120 ms next time, waiting for it pushes the total to 230 ms. Set a deadline and fall back to the other sources or a cache. Even cached results need a fresh check for deletions and blocks.

Suppose the author of the 18th post already has two higher-ranked posts. Skipping that entry leaves a feed of 19 if you kept exactly 20. A longer shortlist gives another author a chance to fill the gap.

But eight authors can supply at most $8\times 2=16$ posts. You need at least ten authors and enough eligible posts from them. If the cap is firm, retrieve from more authors or return fewer posts.

</details>

[Read the full design problem](system-design/feed.en.md) · [Try the author cap question](self-check.en.md#practice-note-d56b2a22fac3ccbf)

## Who gained clicks in the A/B test? {#experiment}

Start with the timestamps. A user clicked at 09:58. The log reached the server at 10:04. Can an offline replay of a 10:00 request use that click?

Back to that 5.6%. The team randomly assigns users to the old or new feed. They agree up front: **new-user click-through rate can fall by at most one percentage point**. Count at most one click per impression.

<!-- widget:feed-ctr -->

<div class="compact-table feed-counts" markdown="1">

| Clicks / impressions | Control | Treatment |
| --- | ---: | ---: |
| All users | 500 / 10,000 | 560 / 10,000 |
| New users only | 80 / 1,000 | 50 / 1,000 |

</div>

<details markdown="1">
<summary>Where did those 60 extra clicks come from?</summary>

The service couldn’t see the click at 10:00. Reconstruct what was available at prediction time. Filtering on event time alone lets future information slip into the replay.

Overall click-through rate (CTR) rose from 5% to 5.6%. That’s 0.6 percentage points, or a relative lift of $0.6/5=12\%$. Among new users it fell from 8% to 5%, a **three-percentage-point drop**. That exceeds the agreed limit. Hold the rollout.

New users accounted for 30 fewer clicks. Returning users went from 420 to 510, up 90. Together that’s 60 more clicks. Compare candidate counts, distinct authors and repetition rates for new users in each arm. The totals alone can’t tell us whether retrieval came up short.

One person can scroll through several screens. Don’t treat all those impressions as independent. To estimate uncertainty, keep each user’s clicks and impressions together. Bootstrap users within each arm, sampling with replacement. In each resample, divide total clicks by total impressions for each arm and build an interval from the differences.

</details>

[Review feature timing and experiments](../14-production-ml-and-recs/data-and-experiments.en.md#time) · [Make another rollout decision](self-check.en.md#practice-note-3e0ed57a16826d90)

## Tell the project story in two minutes {#project}

“So, did you ship it?” Practice with the feed first, then try a project you worked on yourself.

<details markdown="1">
<summary>Listen for the point where the evidence ends</summary>

“I’d keep the old feed for now. We gained 60 clicks per 10,000 impressions overall, but lost 30 per 1,000 among new users. That’s more than we’d agreed to risk. I’d check whether new users were getting fewer full feeds.”

“Say we kept only the 20 highest scores. Capping posts per author could leave empty slots. I’d hold retrieval and scoring fixed, vary only the shortlist size, and compare the fraction of requests that fill all 20 slots along with p95 latency. If retrieval only found eight authors to begin with, a longer shortlist won’t help. I’d look at coverage upstream.”

That’s a proposed investigation, not a finding. If you changed the model and the training data together, try an [ablation](../07-evaluation/ablation-and-slices.en.md): vary the model on fixed data, then vary the data with the model held fixed.

</details>

Close the answer. Assume the interviewer knows only your project’s name. What fell short before, what did you change, and how do you know it helped? If you didn’t run an online experiment, explain what the evidence does support.

Ask a friend to pick a follow-up, or record yourself answering one:

- **Trade-offs:** With half the compute, what would you cut first? How would you spot a bad cut?
- **Disagreement:** Who proposed another approach? What helped you decide between the two?
- **Attribution:** The model and the data both changed. How would you separate their effects?

If a listener can tell what you did, what the team did, and why, try one more variation. **What changes when the feed becomes a search results page and the user supplies a query?** Redefine the labels, sketch the system and pick a metric. Depending on the role, follow up with [retrieval](../04-search/README.en.md), [coding attention](ml-exercises/attention-ladder.en.md) or [inference](inference/README.en.md).
