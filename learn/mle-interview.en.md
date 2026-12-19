# MLE interview prep

[中文](mle-interview.md) · **English**

A community has a million posts. **Which 20 belong in the feed?**

Start with one click. Try each exercise before opening the answer. **Can you defend your choice when an assumption changes?** If so, move on. You can also jump to [coding](#loss), [system design](#feed) or [your project](#project).

## Define a training example {#labels}

A reader saw 20 posts at 11 p.m. and opened two. It’s now 8 a.m. Can you label the other 18 as negatives? The target is **a click within 24 hours of an impression**.

Sketch one training row. Why use a sigmoid for each post rather than a softmax across all 20? How would you change the question to make softmax a good choice?

<details markdown="1">
<summary>What do we do with the other 18?</summary>

One row represents an impression: `(user, post, time shown, features available then, clicked)`. The last field is the label, never an input.

The two clicks are positives, but the other impressions are only nine hours old. There are 15 hours left to click. A simple pipeline waits for the full window to close for the whole batch. A candidate that never appeared on screen had no chance to get a click.

If each post has a click probability of 0.1, the sum is 2: the expected number of posts opened. Several posts can get clicks. Now change the question: **given that the reader opened at least one post, which did they open first?** A softmax over the 20 posts makes sense for that single choice.

</details>

[Compare sigmoid and softmax](../00-foundations/from-linear-to-neural.en.md#sigmoid-versus-softmax-independent-labels-or-a-mutually-exclusive-choice) · [Try the image classification question](self-check.en.md#practice-note-ded078d7adad581b)

## Code cross-entropy {#loss}

We ruled out a softmax across the 20 posts. Now give **each post** two scores: no click and click. These two outcomes are mutually exclusive.

Write the mean cross-entropy in NumPy using natural logs. The two rows of logits are `[[1000, 0], [0, 0]]`, with labels `[1, 0]`. Predict which row contributes more to the loss.

**Test your code.** The loss should be finite. Adding 500 to both scores in the first row shouldn’t change it. Why might taking the log of the correct class probability still fail?

<details markdown="1">
<summary>Check your number and implementation</summary>

The first prediction is confidently wrong, so its loss is about 1000. The second gives both classes equal weight, for a loss of ln 2. The mean is about **500.347**.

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

Subtracting each row’s maximum prevents overflow in the exponential. The correct class probability in the first row can still round to zero, so do the subtraction in log space instead. One more check: the gradient of the mean loss with respect to the first row’s correct logit is about (0 − 1) / 2 = −0.5. Gradient descent will raise that score.

</details>

[Work through softmax](../00-foundations/hand-write-kit.en.md#softmax-numerics) · [Try a numerical stability question](self-check.en.md#practice-note-082b16ce1acd2a23)

## Find the top k in a stream {#top-k}

Scored posts arrive in a stream you can read once. Return the IDs of the top k posts in descending score order, breaking ties by smaller ID first. Assume unique integer IDs and finite scores.

Try four `(ID, score)` pairs: `(4, 0.8), (2, 0.9), (1, 0.8), (3, 0.5)`. With k = 2 you should get `[2, 1]`.

**Test your code.** Reverse the input. Do you get the same answer? Try an empty stream, k = 0 and k larger than the input. Explain how much memory you used and why there’s still a sort at the end.

<details markdown="1">
<summary>Why keep the worst finalist at the root?</summary>

Maintain a min-heap of at most k items. Once it fills, each new post only has to beat the weakest one in the heap. For equal scores we want to evict the larger ID first, so store its negative.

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

A heap only guarantees the minimum at its root. Sort the survivors before returning them. For n candidates and 1 ≤ k ≤ n, heap maintenance takes O(n log(k + 1)) time, the final sort takes O(k log k), and extra space is O(k).

</details>

## Design the feed {#feed}

The previous step assumed every post already had a score. Now you have 200 ms per request and can’t score a million posts in time. Sketch the path from request to response. Where would you use the top-k function? How much time would you budget for each stage?

**Change two things.** One retrieval source times out. Can you still use the other results? Now cap each author at two posts. What if only eight authors are left?

<details markdown="1">
<summary>Trace one request and check the budget</summary>

Fetch posts from followed authors, similar interests and recent uploads in parallel. Merge the lists, deduplicate, check eligibility and score the remaining candidates. Keep more than 20 for reranking so you can replace posts that hit the author cap.

The three sources take 45, 80 and 60 ms on this request. Filtering, scoring, reranking and returning the response take another 110 ms after all three finish. That’s **80 + 110 = 190 ms**. One request says nothing about whether 95% meet the budget. Measure p95 across end-to-end request traces.

Give the slow source a deadline. Fill gaps from the other sources or a cache, rechecking deletions and blocks. Eight authors can supply at most 16 posts. If the cap is firm, find other authors or return fewer posts.

</details>

[Read the full design problem](system-design/feed.en.md) · [Try the author cap question](self-check.en.md#practice-note-d56b2a22fac3ccbf)

## Make a rollout decision {#experiment}

An offline replay of a 10:00 request uses an event that happened at 09:58 but reached the server at 10:04. Explain what went wrong. After fixing the replay, the team runs an A/B test randomized by user:

- Control: 500 clicks on 10,000 impressions. New users account for 80 clicks on 1,000 impressions.
- Treatment: 560 clicks on 10,000 impressions. New users account for 50 clicks on 1,000 impressions.

**Make a call.** The team agreed to tolerate at most a one-percentage-point drop in new-user click-through rate. Do the observed numbers pass? If each person sees many posts, how would you judge the uncertainty?

<details markdown="1">
<summary>Check the timeline and the two rates</summary>

At 10:00 the service couldn’t see that event yet. Reconstruct what was available at prediction time, not just what had happened.

Overall click-through rate (CTR) rose from 5% to 5.6%. But new-user CTR fell from 8% to 5%, a **three-percentage-point drop**. Hold the rollout. Compare candidate counts and repetition rates for new users in the two arms to narrow the search.

The aggregates alone don’t tell us how stable the difference is. Keep clicks and impressions per user. Resample users within each arm, recompute total clicks divided by total impressions and build an interval for the difference. Treating dozens of impressions from one session as independent would miss that dependence.

</details>

[Review feature timing and experiments](../14-production-ml-and-recs/data-and-experiments.en.md#time) · [Make another rollout decision](self-check.en.md#practice-note-3e0ed57a16826d90)

## Walk through your project {#project}

Pick a project you worked on directly. Assume the interviewer knows only its name. In two minutes, explain where the baseline fell short, what you changed and how you know it helped. If you never ran an online test, explain what the evidence does support.

Ask a friend to pick one follow-up, or record yourself answering it. Can the listener tell what you did, what your teammates did and why you made that choice?

- **Trade-offs:** With half the compute, what would you cut first? How would you spot a bad cut?
- **Disagreement:** Who proposed another approach? What helped you decide between the two?
- **Attribution:** The model and the data both changed. How would you separate their effects?

<details markdown="1">
<summary>What would a concrete answer sound like for the feed?</summary>

“Keeping just the top 20 left holes in the feed once we capped posts per author. I’d hold the scoring model fixed and vary only the number of candidates going into reranking. I’d compare the fraction of requests that fill all 20 slots and the p95 latency. If the pool contains only eight authors, keeping more posts won’t help. I’d look at coverage in retrieval.”

That’s a hypothetical design answer. In a real project, separate what you tested from what you’d try next. If the model and data changed together, propose an [ablation](../07-evaluation/ablation-and-slices.en.md): change the model with the data held fixed, then change the data with the model held fixed.

</details>

**One last variation.** Replace the feed with search results. Now you have a query. Close the notes, define the labels, sketch the system and pick a metric. Which choices still hold? Depending on the role, follow up with [retrieval](../04-search/README.en.md), [coding attention](ml-exercises/attention-ladder.en.md) or [inference](inference/README.en.md).
