# How CLIP matches images and text

[中文](clip.md) · **English**

> Reading time: about 9 minutes · Last reviewed: 2026-10

<span id="timetable-match"></span>

Your photo library has a weekend timetable and a route map. Search for “weekend train timetable”: which photo should come first? [ViT](vit.en.md#timetable-patches) explains how to represent an image. CLIP learns an image representation you can compare with a sentence. Even if it ranks the right photo first, it hasn't told you when the last train leaves.

First review [vectors, cosine, and softmax](../00-foundations/core/embeddings-and-similarity.en.md). This note covers the original 2021 CLIP objective, not a universal recipe for multimodal models.

## Encode separately, then compare

We'll work through one training batch with a cat, a bicycle, a cup of coffee and their captions. For a different training objective, the [SigLIP deep dive](siglip.en.md) works through a pairwise sigmoid loss and covers the SigLIP 2 extensions.

[CLIP](https://arxiv.org/abs/2103.00020) processes images and text with separate encoders, projects to a shared dimension, normalizes, and scores pairs. The paper studied both ResNet and ViT vision branches; CLIP is not synonymous with one vision architecture.

```mermaid
flowchart TD
    A["Image batch"] --> B["Image encoder"]
    C["Caption batch"] --> D["Text encoder"]
    B --> E["Project + normalize: N × d"]
    D --> F["Project + normalize: N × d"]
    E --> G["Pair scores: N × N"]
    F --> G
    G --> H["Rows find captions; columns find images"]
    H --> I["Symmetric loss updates both encoders"]
```

Image tokens do not cross-attend to every caption here. The two inputs can be encoded independently, which is useful for retrieval. However, matching relies on the resulting compressed vectors, which may lose some details.

## Start with a score table

Where do CLIP's negatives come from? In a batch of one-to-one pairs, the cat's own caption is positive for the cat image. The bicycle and coffee captions in the same batch serve as negatives. A negative label describes a pairing, not the quality of the caption.

These are **invented teaching scores, not model measurements**. Rows are images; columns are captions. Dataset pairs lie on the diagonal.

| | Cat caption | Bicycle caption | Coffee caption |
| --- | --- | --- | --- |
| Cat image | 0.8 | 0.2 | 0.1 |
| Bicycle image | 0.1 | 0.7 | 0.3 |
| Coffee image | 0.2 | 0.1 | 0.9 |

To retrieve a caption for the cat image, compare row 1. To retrieve an image for the cat caption, compare column 1. **Column probabilities need their own normalization; transposing row probabilities is not equivalent.**

<div class="clip-lab" data-clip-lab data-language="en"><p>The interactive experiment needs JavaScript. You can also use the table: divide scores by temperature, apply softmax along a row or column, then compute −log p for the paired target.</p></div>

## Write the operation as a loss

For normalized image and text vectors $u_i,v_j$, let $s_{ij}=u_i^\top v_j/\tau$. The row objective is:

$$L_{I\to T}=-\frac{1}{N}\sum_{i=1}^{N}\log\frac{\exp(s_{ii})}{\sum_{j=1}^{N}\exp(s_{ij})}.$$

The column objective swaps queries and candidates; $L=(L_{I\to T}+L_{T\to I})/2$. This is the paper's symmetric cross-entropy objective. The [official implementation](https://github.com/openai/CLIP/blob/main/clip/model.py) exponentiates a learned logit scale, corresponding to $1/\tau$ here.

For row 1 at $\tau=1$, the paired probability is about 0.489 and its loss about 0.716. Set the lab above to τ = 1.00 with the cat image selected to see the same 48.9% and 0.716; the script below prints the row-1 probabilities and the batch symmetric loss:

```bash
python 00-foundations/code/multimodal_math.py
python 00-foundations/code/multimodal_math.py --torch
```

The first needs no PyTorch. The second checks the same scores with PyTorch, then updates toy vectors. **It demonstrates loss and gradients, not training a real CLIP model.**

## Three easy mistakes

First clarify “unlabeled”: CLIP does not require a human class ID for each image, but image–text pairing is supervision. Noisy web descriptions are not arbitrary text without a learning target. Natural-language supervision relaxes fixed categories while making pair quality part of the training problem. [CLIP paper](https://arxiv.org/abs/2103.00020)

1. **“Every other pairing is wrong.”** That is the single-positive target assignment, not a real-world guarantee. The duplicate-caption setting uses two cat images, each matching both identical cat captions, while the target accepts only one. Equal scores split probability, so each approaches at most 0.5 and the image-to-text pair loss cannot reach 0. The other valid caption becomes a false negative. This is separate from the wrong-score scenario where a cat image favors a bicycle caption.
2. **“Gradient accumulation enlarges the contrastive pool.”** If each microbatch scores only its own candidates, cross-microbatch pairs never enter the denominator. Accumulation does not add them automatically; cross-device candidate sharing also requires an explicit implementation.
3. **“Lower temperature is always better.”** It makes the highest score more decisive, including when that score is wrong. Temperature cannot repair incorrect pair labels.

## Where zero-shot classification comes from

CLIP learns to score images against paired captions. To classify an image, write each class as a caption. In the table, the cat image scores 0.8, 0.2 and 0.1 against the cat, bicycle and coffee captions. The first caption wins without training a three-way classifier.

Encode candidate descriptions such as “a photo of a cat,” then compare them with the image. Zero-shot here means no weight update for the downstream classification task—not no pretraining or a guarantee that related concepts were unseen. See the [official CLIP example](https://github.com/openai/CLIP#zero-shot-prediction).

Original CLIP scores classes or pairs; **it does not generate an answer token by token**. To ask what the person on the left is doing, continue with [connecting vision to a language model](vision-to-language.en.md).

## What does a score of 0.88 mean?

Back in the photo library, suppose “weekend train timetable” scores the timetable and the route map at `[2, 0]` (logits). Softmax gives the timetable a share of 0.881. Add a weekday timetable that also scores 2: with `[2, 0, 2]`, the weekend photo's share falls to about 0.468. Neither of the original scores changed. The same thing happens in the other direction when you match a bicycle photo against a list of captions.

This invented softmax example shows candidate-list dependence, not an “88% chance of identifying the real object correctly.” Rejection and confidence thresholds require calibration under a fixed protocol, especially when none of the candidates fits.

CLIP's text branch produces text vectors, but cross-modal training does not establish suitability for every text–text task. For sentence retrieval, compare against a dedicated text-embedding baseline on the target data. Being able to compute cosine does not establish that cosine captures the semantics you need.

Once you've found the right timetable, [give the photo to a visual language model](vision-to-language.en.md#timetable-answer) and ask for the last departure.
