# SigLIP: image–text matching without a softmax competition

[中文](siglip.md) · **English**

> Checked 2026-10-11. We separate the SigLIP objective (2023) from SigLIP 2 extensions (2025). Arithmetic and code are original teaching examples, not pretraining results.

The cat photo still scores 0.8 against its own caption. Raise only its score against “a bicycle” from 0.2 to 0.6. In [CLIP](clip.en.md), the bicycle caption takes a larger share of the probability, so the loss for retrieving the cat caption goes up. [SigLIP](https://arxiv.org/abs/2303.15343) judges each pair on its own. The loss for the cat and its caption stays put.

In the batch of cat, bicycle and coffee photos, the cat's row is `[0.8, 0.2, 0.1]` and the bicycle caption's column is `[0.2, 0.7, 0.1]`. The 0.2 in each list is the same cell. Raising it increases both softmax denominators.

Set CLIP's temperature to 1 and SigLIP's scale to 1 with zero bias. Both formulas now use cosine similarities as logits. Compare each loss before and after the change. A smaller number in one column doesn't mean a more accurate model.

| Positive pair (arrow shows CLIP query direction) | CLIP query loss | SigLIP pair loss |
| --- | ---: | ---: |
| Cat image → cat caption | 0.716 → 0.840 | 0.371 → 0.371 |
| Bicycle caption → bicycle image | 0.768 → 0.898 | 0.403 → 0.403 |

To get the last column, apply the sigmoid function $\sigma(z)=1/(1+e^{-z})$ to each logit separately. Each score lies between 0 and 1, but a row needn't sum to one. For the cat and its own caption, a positive pair, the loss is $-\log\sigma(0.8)\approx0.371$.

Where did the new 0.6 go? The cat image and the bicycle caption form a negative pair. A higher score increases its loss, $-\log(1-\sigma(z))$. Plug in 0.2 and 0.6 to get 0.798 and 1.037.

Of SigLIP's nine loss terms, only the one for that negative pair changes. Once training updates the shared parameters, other pairs can be affected too.
{: .keypoint }

## Two pictures and an extra caption {#two-pairs}

<!-- path:step -->

Keep the bicycle and coffee and choose new logits, including scaling and bias. These aren't raw cosines. We're applying two formulas to the same invented scores, not comparing two trained models.

| | “A bicycle” | “A cup of coffee” |
| --- | ---: | ---: |
| Bicycle image | 2 | −2 |
| Coffee image | −2 | 2 |

<!-- path:result -->

Apply sigmoid to each cell. The two positives on the diagonal have logit 2 and score about 0.881. The two negatives have logit −2 and score about 0.119.

For the bicycle, logits `[2, −2]` give the first caption a CLIP probability of 0.982. Add another valid caption with logit 2 and that probability falls to 0.495. SigLIP still scores the original pair at 0.881. We're holding the model and existing logits fixed. Adding negatives during training can still change the parameters.

The extra caption adds $e^2$ to the original softmax denominator of $e^2+e^{-2}$. No other caption enters $\sigma(2)$. The scores answer different questions, and neither is automatically calibrated to predict real-world accuracy.

## From two vectors to one loss term {#architecture}

<!-- path:step -->

<figure class="worked-update" lang="en">
<ol>
<li><small>01 / Encode separately</small><strong>Images and text become vectors</strong><span>Encode, project, and normalize. Candidate vectors can still be precomputed.</span></li>
<li><small>02 / Score pairs</small><strong>Scale similarity and add bias</strong><span>z = scale × cosine + bias. In the three-image batch, the bias shifts the scores of all 3 positives and 6 negatives.</span></li>
<li><small>03 / Learn from pairs</small><strong>Each pair contributes one loss term</strong><span>A higher z reduces the loss for a positive and increases it for a negative. All terms update shared encoder parameters.</span></li>
</ol>
<figcaption>Pairwise loss terms do not imply separate parameters or statistically independent training examples.</figcaption>
</figure>

As in CLIP, separate encoders produce normalized image and text vectors $u_i$ and $v_j$. The logit is $z_{ij}=\exp(a)u_i^\top v_j+b$. Both $a$ and $b$ are learned. The exponential keeps the scale positive. The opening example used $a=b=0$.

Label a positive pair $y_{ij}=+1$ and a negative pair $y_{ij}=-1$. Since $1-\sigma(z)=\sigma(-z)$, one logistic loss covers both cases:

$$
-\log\sigma(yz)=\log(1+e^{-yz})=\operatorname{softplus}(-yz).
$$

With $B$ pairs and one positive per row, sum over all image–text combinations and average over rows. This gives the objective in [§3.2 of the SigLIP paper](https://arxiv.org/abs/2303.15343):

$$L=\frac{1}{B}\sum_{i=1}^{B}\sum_{j=1}^{B}\operatorname{softplus}(-y_{ij}z_{ij}).$$

In the three-image example the batch loss rises by $(1.037-0.798)/3\approx0.080$. The [official trainer](https://github.com/google-research/big_vision/blob/0127fb6b337ee2a27bf4e54dea79cff176527356/big_vision/trainers/proj/image_text/siglip.py#L289) divides by $B$, not $B^2$. With the default elementwise mean for binary cross-entropy (BCE), gradients are $1/B$ as large. You can compensate at a fixed batch size, but skipping that adjustment changes the training conditions.

## Check the code against the four cells {#loss-example}

<!-- path:step -->

Use the two photos and their original two captions. For a positive, $yz=(+1)\times2$. For a negative, $yz=(-1)\times(-2)$. Either way we get 2, so all four terms equal $\log(1+e^{-2})\approx0.1269$ and $L=4\log(1+e^{-2})/2\approx0.2539$. This standard-library implementation rewrites softplus to avoid evaluating `exp(1000)`:

```python
import math


def pair_loss(logit, positive):
    if not math.isfinite(logit) or not isinstance(positive, bool):
        raise ValueError("expected a finite logit and a boolean label")
    margin = -logit if positive else logit
    return max(margin, 0.0) + math.log1p(math.exp(-abs(margin)))


def siglip_loss(logits):
    batch_size = len(logits)
    if batch_size == 0 or any(len(row) != batch_size for row in logits):
        raise ValueError("expected a nonempty square score matrix")
    return math.fsum(
        pair_loss(score, row_index == column_index)
        for row_index, row in enumerate(logits)
        for column_index, score in enumerate(row)
    ) / batch_size


scores = [[2.0, -2.0], [-2.0, 2.0]]
assert math.isclose(siglip_loss(scores), 2 * math.log1p(math.exp(-2)))
```

To check the opening example, subtract `pair_loss(0.2, False)` from `pair_loss(0.6, False)` and divide by 3. The call for the cat and its own caption is `pair_loss(0.8, True)` both times.

The code treats only diagonal pairs as positives. If two captions fit but one is labeled negative, the loss still pushes its score down. To reduce false negatives, mark all known matches as positives or exclude duplicate captions when sampling.

**Two photos of the same weekend timetable.** This time the extra photo isn’t the weekday schedule. It’s a second shot of the weekend board from a different angle. Either photo answers the query “weekend train timetable,” but if the training set records only the first match, the other can become a false negative.

<!-- widget:timetable-case -->

Take just the second photo and the query. Suppose their logit is $z=2$. Write $t=1$ for a match and $t=0$ for a mismatch, so $t=(y+1)/2$ in the earlier notation. The loss and its derivative are

$$\ell=\log(1+e^z)-tz,\qquad \frac{\partial\ell}{\partial z}=\sigma(z)-t.$$

The incorrect negative label gives a derivative of about $+0.881$, pushing the score down under gradient descent. Correct the label and the derivative flips to $-0.119$. If the match is uncertain, skipping this pair gives it no gradient contribution. These are individual terms, before division by batch size or updates from other pairs through shared weights.

Retrieving both photos still doesn’t tell us whether the reader can make out the 4 in “22:40.” If we compress the photo into 32 vectors, how could we check whether that detail survived?

<details markdown="1">
<summary>How can a bias update lower even the positive scores?</summary>

Write the label as $q=(y+1)/2\in\{0,1\}$. The derivative of one pair's loss with respect to its logit $z$ is $\sigma(z)-q$. The full objective scales that contribution by $1/B$. If we could update just that logit, gradient descent would raise a positive score and lower a negative one. But training updates shared parameters, and every pair gets a say.

Hold all similarities at zero and update only the shared bias $b$. Each row has one positive and $B-1$ negatives. Summing within rows and averaging across rows gives $\partial L/\partial b=B\sigma(b)-1$. With $B=4$ and $b=0$, the gradient is $4\times0.5-1=1$. Gradient descent reduces $b$, so even the positive pairs' scores fall.

When does the bias stop changing? Setting $B\sigma(b)-1=0$ gives $b=-\log(B-1)$ for $B>1$. This simplified derivation explains class balance; it does not prescribe official initialization or the final trained bias. Changing the sampled negative ratio changes the calculation.

</details>

## Easier chunking does not make negatives free {#distributed}

<!-- path:optional -->

You can finish computing the cat pair's loss before the bicycle caption arrives. There's no softmax denominator to wait for. When the caption does arrive, add the negative pair's loss. That's what makes it easy to process pairs in chunks.

Suppose four data-parallel processes (ranks) split 128 pairs evenly. With 32 pairs on each rank, local comparisons give each image 31 negatives. To get all 127, you still need information about the other 96 captions. You have to decide where to compute scores, how to exchange vectors and how to pass gradients back. Accumulating four local batches of gradients won't create those missing pairs.

Chunking the same set of pairs can save memory without changing the objective. Dropping negatives or changing their ratio changes the objective itself. A larger pool can also contain more false negatives.

## What SigLIP 2 adds {#siglip2}

<!-- path:step -->

Matching a photo to “a bicycle” doesn't require locating the wheels. [SigLIP 2](https://arxiv.org/html/2502.14786v1) retains the pairwise loss, expands multilingual training data and adds tasks such as captioning. The standard variant also uses self-distillation and masked prediction to improve local features. The paper's NaFlex variant accommodates different image sizes while minimizing aspect ratio distortion. It skips those two extra objectives.

<!-- paper-figure:siglip2-recipe -->

| Problem | Training approach | What to check |
| --- | --- | --- |
| Finds bicycles but struggles to locate wheels | Supervise local features as well as the whole image | Does the task use pooled vectors or patch features? |
| Quality varies by language | Adjust language coverage and training mix | How does the checkpoint perform on your language and task? |
| Square resizing loses detail in long screenshots | Preserve aspect ratio and adjust the visual token budget | Is it NaFlex? Which processor goes with it? |

Use the checkpoint's own processor. Fixed-resolution and NaFlex models expect different preprocessing, and you shouldn't carry over CLIP's resize, normalization or tokenizer settings. Check the [official release](https://google-research.github.io/big_vision/big_vision/configs/proj/image_text/README_siglip2.html) and the [Transformers SigLIP2 interface](https://huggingface.co/docs/transformers/en/model_doc/siglip2).

## Retrieval and VLMs use different outputs {#downstream}

<!-- path:step -->

To search for “a bicycle,” compare a vector for the whole query with one for each image. Encode candidates offline and queries online, then use approximate nearest neighbor (ANN) search or exact scoring. After an encoder upgrade, new query vectors generally won't work with the old image vectors. Plan to rebuild the index and switch both sides together.

Which side of the photo is the front wheel on? To answer that, a generative vision-language model (VLM) often passes visual tokens or patch features through a projector or resampler to a large language model (LLM). A SigLIP encoder alone can't answer questions. You still need that connector, training data and a generation objective. See [how images reach a language model](vision-to-language.en.md).

Robots can use these features too. OpenVLA feeds both DINOv2 and SigLIP features into Llama 2 and outputs actions. See [Robot learning: VLA](../13-embodied/robot-learning/vla.en.md).

When comparing CLIP, SigLIP and SigLIP 2, fix the data split and retrieval protocol first. Break out results for Chinese and English, small text, similar objects, duplicate captions and low-resolution images. Measure offline encoding and online query costs separately.
