# How CLIP matches images and text

[中文](clip.md) · **English**

> Reading time: about 9 minutes · Last reviewed: 2026-10

<span id="timetable-match"></span>

You search your photos for “weekend train timetable.” The timetable comes first, ahead of a route map. Raise the map's score, but not quite enough to overtake the timetable. The ranking hasn't changed. Has the training loss?

[ViT](vit.en.md#timetable-patches) showed how to turn an image into a vector. CLIP learns to compare that vector with a sentence. We'll use [vectors, cosine, and softmax](../00-foundations/core/embeddings-and-similarity.en.md) to work through the original 2021 training objective.

## Encode separately, then compare

<!-- path:step -->

The image encoder can process your library in advance. When you type a query, the text encoder runs just once. Project both outputs to the same dimension and normalize them to unit length. Their dot product now gives cosine similarity. The [CLIP paper](https://arxiv.org/abs/2103.00020) tried both ResNet and ViT as image encoders.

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

You avoid running cross-attention between each photo's tokens and every new query. But the two compressed vectors are all you have for scoring. The image vector might capture enough to find the timetable but lose details like the last departure time.

## Start with a score table

<!-- path:step -->

Take a training batch of three photos, each with a caption: a cat, a bicycle and a cup of coffee. Encode each image and each caption once and you can compute all nine cosine similarities. These numbers are made up for the example.

Read across the first row to find a caption for the cat. Read down the second column to find an image for “a bicycle.” Both searches use the 0.2 where that row and column meet.

| | Cat caption | Bicycle caption | Coffee caption |
| --- | --- | --- | --- |
| Cat image | 0.8 | 0.2 | 0.1 |
| Bicycle image | 0.1 | 0.7 | 0.3 |
| Coffee image | 0.2 | 0.1 | 0.9 |

The three original pairs on the diagonal are **positives**. Training treats the other six as **negatives**. The very same bicycle caption is a positive for the bicycle photo and a negative for the cat photo.

To find a caption for the cat, divide the first row by the temperature $\tau$ and apply softmax. At $\tau=1$ the division leaves the scores unchanged. What share goes to the cat caption?

$$
p=\frac{e^{0.8}}{e^{0.8}+e^{0.2}+e^{0.1}}\approx0.489.
$$

<!-- path:result -->

The cat caption wins with just 48.9%. The loss for this query is $-\log p$, about 0.716.

The smaller the correct caption's share, the larger the loss. To check both numbers, choose “Paired scores are higher” in the lab, select the cat image and set the temperature to 1.00.

<div class="clip-lab" data-clip-lab data-language="en"><p>The interactive experiment needs JavaScript. You can also use the table: divide scores by temperature, apply softmax along a row or column, then compute −log p for the paired target.</p></div>

## One score changes. Which losses move? {#write-the-operation-as-a-loss}

<!-- path:step -->

On paper, raise just one score: the cat image paired with the bicycle caption goes from 0.2 to 0.6. Keep the temperature fixed. The lab's “Cat image favors bicycle” setting swaps two scores instead.

The cat's row now reads `[0.8, 0.6, 0.1]`. The numerator is still $e^{0.8}$, but $e^{0.6}$ replaces $e^{0.2}$ in the denominator. The cat caption still wins, now with 43.2% instead of 48.9%.

Read down the bicycle caption's column. The scores go from `[0.2, 0.7, 0.1]` to `[0.6, 0.7, 0.1]`. The numerator is $e^{0.7}$ for the bicycle image. You need a fresh denominator from this column. Transposing the row probabilities won't work.

| Query → target | Loss before | Loss after |
| --- | ---: | ---: |
| Cat image → cat caption | 0.716 | 0.840 |
| Bicycle caption → bicycle image | 0.768 | 0.898 |

Try the reverse search, starting with the cat caption. Column 1 doesn't contain the edited cell, so its loss is still 0.716.

Three rows and three columns give six searches. None changes its top result. Only the row and column containing the new 0.6 have higher losses.
{: .keypoint }

CLIP's symmetric cross-entropy is the mean of those six query losses. For a batch of $N$ pairs, write $u_i$ and $v_j$ for the normalized image and text vectors. Dividing their cosine similarity by the temperature gives the logit $s_{ij}=u_i^\top v_j/\tau$ that goes into softmax. First average over the $N$ rows:

$$L_{I\to T}=-\frac{1}{N}\sum_{i=1}^{N}\log\frac{\exp(s_{ii})}{\sum_{j=1}^{N}\exp(s_{ij})}.$$

Swap queries and candidates to get the column mean $L_{T\to I}$, then take $L=(L_{I\to T}+L_{T\to I})/2$. In our batch, the loss rises from 0.726 to 0.768. The [official implementation](https://github.com/openai/CLIP/blob/main/clip/model.py) exponentiates the learned `logit_scale` to get $1/\tau$.

What if we only ask whether the cat image matches the cat caption? We can compute a loss from the 0.8 alone. Changing the neighboring score won't affect that term. The [SigLIP note](siglip.en.md) uses this batch to explain pairwise sigmoid loss before turning to SigLIP 2.

To check the original row probabilities and symmetric batch loss, run these commands from the repository root:

```bash
python 00-foundations/code/multimodal_math.py
python 00-foundations/code/multimodal_math.py --torch
```

The first command needs no PyTorch. The second uses PyTorch to check the same scores, then updates toy vectors to demonstrate gradients without training a CLIP model.

## Three easy mistakes

<!-- path:optional -->

[CLIP](https://arxiv.org/abs/2103.00020) doesn't need people to assign every image a class ID from a fixed list. The supervision comes from which pairs land on the diagonal. Web captions can be noisy, and even perfectly good captions can cause trouble.

1. Is every negative a mismatch? Choose “Two identical cat captions.” Two cat photos now have identical captions. Row 1 reads `[0.8, 0.8, 0.1]`. At $\tau=1$ each cat caption gets 40.1%. Even as the coffee caption's share goes to zero, the tied captions can only split the mass equally. Only one counts as correct. The other is a **false negative**, and the row loss can't fall below $\log 2$.
2. Will a lower temperature fix a mistake? In “Cat image favors bicycle,” row 1 reads `[0.2, 0.8, 0.1]`. This time the scores are in the wrong order. Lowering the temperature gives the bicycle caption an even larger share. It can't reverse the ranking or fix the labels in the previous example.
3. Does gradient accumulation add candidates? If you score only within each microbatch and the cat and bicycle are in different ones, the bicycle caption never enters the cat's denominator. Adding gradients later won't put it there. Sharing candidates across devices also requires an explicit exchange.

## Where zero-shot classification comes from

<!-- path:step -->

Return to the original first row. Turn the classes “cat,” “bicycle” and “coffee” into descriptions such as “a photo of a cat.” Run them through the text encoder to get class vectors. With the same scores of 0.8, 0.2 and 0.1 against the cat photo, the first class wins without training a three-way classifier.

In the [official zero-shot example](https://github.com/openai/CLIP#zero-shot-prediction), no labeled examples from the downstream task are used to update the weights. CLIP has already been pretrained and may well have seen related concepts.

What if you ask, “What is the person on the left doing?” The original CLIP can score possible answers. To generate one token by token, you still need to [connect vision to a language model](vision-to-language.en.md).

## What does a score of 0.88 mean?

<!-- path:step -->

Back in your photo library, suppose “weekend train timetable” gives the timetable and route map logits of `[2, 0]`. Softmax gives the timetable a share of 0.881. Raise the map's score to 1 and the timetable still wins, but its share drops to 0.731.

Reset the map's score to 0. Now add a weekday timetable that also scores 2. With `[2, 0, 2]` the weekend photo's share falls to about 0.468, even though neither original score changed. Adding another caption to a list of candidates for a bicycle photo changes the denominator in just the same way.

<!-- widget:timetable-case -->

The weekend photo scores 2 throughout. Its share goes from $\frac{e^2}{e^2+1}$ to $\frac{e^2}{2e^2+1}$ when another photo ties it for first. Before sending one full image to the reader, we could crop both headers and check which one actually says “Weekend.”

That 0.881 is a share of a particular candidate list, not an 88% chance of getting the answer right. Softmax allocates 100% even when none of the candidates fits. To set a confidence threshold for rejecting all matches, keep the candidate selection and evaluation rules fixed during calibration.

What if the query and candidates are all sentences? You can compute cosines between CLIP text vectors, but training compared text with images. To find out whether the cosines capture the similarity you need, compare CLIP with a dedicated text embedding model on your retrieval data.

Once you've found the right timetable, [give the photo to a visual language model](vision-to-language.en.md#timetable-answer) and ask for the last departure.
