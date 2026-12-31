# Diffusion language models: denoising a whole block instead of left to right

[中文](README.md) · **English**

> Reading time: ~8 min · Last reviewed: 2026-10

<span id="word-puzzle" data-language-landmark></span>You and a friend are working on a word puzzle on a diner placemat. You’ve got `as ___ as ___` so far. You pick the adjective, your friend picks the noun, and neither of you gets to peek. **You write “busy.” What did your friend write?**

![On the left, as cold as ice filled in left to right, each step seeing only the left. On the right, the two sure blanks first, as and as, then the rest; at the bottom, two blanks guessed apart give as busy as ice, marked with a cross](../assets/scene-fill-in.en.svg)

“Ice.” You were thinking *as busy as bees*. Your friend had *as cold as ice* in mind. Both of you knew a perfectly good expression. Together you wrote *as busy as ice*. A third person might have gone for *as white as snow*.

<span id="paired-blanks" data-language-landmark></span>How often would you get a mismatch? Suppose the answer key accepts just two phrases: *as cold as ice* and *as busy as bees*. Each of you flips a fair coin, picks the first phrase on heads or the second on tails, and writes only your own word.

You have a $1/2$ chance of writing “busy.” Your friend has a $1/2$ chance of writing “ice.” The coins are independent, so the chance of that particular mismatch is $1/2\times1/2=1/4$. The other mismatch is *as cold as bees*. **Two of the four equally likely combinations miss the answer key.**

Now change one rule. Let your friend read your word before filling in the last blank. Given “busy,” the only choice on the answer key is “bees.” Given “cold,” it’s “ice.”

Call the adjective $A$ and the noun $B$. Take the two visible words, “as” and “as,” as given throughout. The two independent guesses use $P(A)P(B)$. Let the second choice depend on the first and you get the chain rule:

$$
P(A,B)=P(A)\,P(B\mid A).
$$

Before seeing your word, your friend had a $1/2$ chance of picking “ice.” After seeing “busy,” that probability is zero. The 50% error rate belongs to our coin game, not to language models.

Autoregressive (AR) generation usually writes left to right, so each step sees the choices already made. A diffusion language model (dLLM) starts with noisy text and refines it over several rounds. We’ll start with masked diffusion, where a blank is a mask token, `[M]`. In one pass the model can suggest a word for every blank. **Which suggestions should we keep right away?**

## Two ways to write the same sentence

<span id="tea-steps" data-language-landmark></span>Let’s generate `the tea is cold`. To count steps, assume each word is one token and ignore the end marker. Both approaches can use a Transformer.

```text
Autoregressive: one token per step, looking only left
the → the tea → the tea is → the tea is cold

Masked diffusion: predict every blank, reveal some according to the sampler
[M] [M] [M] [M] → the [M] is [M] → the tea is cold
```

The first trace takes four steps. The second takes two rounds in this example. Keeping `the` and `is` first is like filling in both instances of “as.” When predicting `tea` in the next round, the model sees `the` to the left and `is` to the right. But if we sample `tea` and `cold` independently in the same round, neither choice can take the other into account.

**Making two predictions together doesn’t mean we have to accept both.** The sampler could keep `tea` and leave the final blank for another round. That gives the last word one more clue at the cost of another pass. The [MDLM walkthrough](mdlm-walkthrough.en.md) works through the probabilities for two short sentences.

| | Autoregressive | Masked diffusion (whole sequence) | Block diffusion |
| --- | --- | --- | --- |
| What a step does | Predicts the next token from the left | Reads the whole span bidirectionally and predicts every blank | Left to right across blocks; within a block, like whole-sequence diffusion |
| Tokens committed per step | 1 with ordinary decoding | Set by the step budget or adaptive sampling rule | One or more within the active block |
| KV cache | Processed prefix can be reused exactly | Changing context prevents direct reuse of the whole old cache | With block-causal attention, finished blocks can be reused exactly; the active block needs separate treatment |
| Output length | Until EOS or a length limit | Usually fixed in advance | Extends block by block |
| Examples | GPT, LLaMA | LLaDA 8B | BD3-LM, LLaDA2.0, DiffusionGemma |

> On paper you never have to rewrite the two instances of “as.” A model may have to process the whole block again on each pass. The sampling rule decides which blanks to keep, and it needn’t pick the most confident ones first. Four steps versus two rounds doesn’t tell us how much faster the second trace runs.

Imagine doing that extra work for a whole paragraph. Block diffusion splits the text into chunks and finishes one before starting the next. If earlier blocks can’t attend to later ones, adding text won’t change their representations. We can reuse those keys and values exactly. The current block still has blanks whose context can change.

**Block size tells you how much text to work on at once. The noise process tells you how to corrupt it.** Replacing tokens with `[M]` is one option. DiffusionGemma also generates in blocks, but Google describes drawing replacement tokens uniformly from the vocabulary, so the draw might even give you the original token. That’s uniform-state diffusion. Not all the masked-diffusion formulas carry over. See [where noise is added](masked-diffusion.en.md).

Continuous image diffusion commonly starts from Gaussian noise. For a related approach, see [flow matching in the Qwen-Image note](../../03-multimodal-learning/image-generation.en.md). Text models can also diffuse over continuous word vectors. LLaDA, Dream, LLaDA2.0, and DiffusionGemma work with discrete tokens instead.

<span id="tea-loss" data-language-landmark></span>Now run the same example in the other direction. In training we already know the answer: `the tea is cold`. Mask each position independently with probability $t=0.5$. This time we happen to get `the [M] is [M]`. Suppose the model assigns probability 0.4 to `tea` and 0.5 to `cold`. How much loss does it incur?

Only the two blanks count. Their cross-entropies sum to $-\ln 0.4-\ln 0.5\approx1.609$. With a linear masking schedule we also multiply by $1/t=2$, giving a total loss of **3.219** for the sentence, rounding only at the end.

Why double it? With four words and a masking probability of one half, only two words contribute on average. Lower that probability to $1/4$ and on average just one word counts, so its weight goes up to 4. The weight compensates for how many positions are scored, not how hard they are to predict.

The [training objective](masked-diffusion.en.md) shows how averaging over different masks relates to averaging over word orders and gives an upper bound on negative log-likelihood (NLL).

**How well does it work on full answers?** LLaDA’s authors report that their 8B model, trained from scratch, was competitive with similarly sized AR models on many benchmarks. Vendors have also reported quality gaps within their own model families.

**When is it faster?** With few requests in flight, an AR decoder can spend much of each step waiting for weights to arrive from memory. Predicting several positions per read can put idle compute to work. At higher concurrency, AR can batch many requests together too. A useful comparison then is **tokens delivered per second at the same output quality**.

## Timeline

Google demonstrated Gemini Diffusion in May 2025 and released open weights for DiffusionGemma in June 2026. Those models and Inception’s Mercury series differ in how they add noise and decode, and some details aren’t public. Two questions help make sense of the timeline: how did these models learn to fill blanks, and how did people cut down the number of passes?

| Date | Event | In one sentence |
| --- | --- | --- |
| 2019-04 | [Mask-Predict](https://arxiv.org/abs/1904.09324) | For translation, predict all target words in parallel, then repeatedly mask and refill the least confident ones (EMNLP 2019) |
| 2021-07 | [D3PM](https://arxiv.org/abs/2107.03006) | A discrete diffusion framework, including the absorbing state: once a token becomes `[M]` during forward noising, it stays masked for the rest of that process |
| 2021-10 | [ARDM](https://arxiv.org/abs/2110.02037) | Any-order autoregressive models and absorbing diffusion are special cases of one model family (ICLR 2022) |
| 2023-10 | [SEDD](https://arxiv.org/abs/2310.16834) | Score entropy; perplexity 25–75% lower than earlier diffusion LMs, better than GPT-2 (ICML 2024) |
| 2024-06 | [MDLM](https://arxiv.org/abs/2406.07524), [RADD](https://arxiv.org/abs/2406.03736) | The objective simplifies to a weighted average of masked language modeling (MLM) losses; in this setting, predicting the original token need not require an explicit time input |
| 2024-10 | [SMDM scaling law](https://arxiv.org/abs/2410.18514) | About 16 times the AR compute at equal validation loss in this experiment, not a constant across diffusion models |
| 2025-02 | [LLaDA](https://arxiv.org/abs/2502.09992) | 8B trained from scratch on 2.3T tokens; the authors report scaling comparable to same-data AR baselines |
| 2025-03 | [Block Diffusion](https://arxiv.org/abs/2503.09573) | Autoregressive across blocks, diffusion within; finished blocks can be cached exactly (ICLR 2025) |
| 2025-05-20 | [Gemini Diffusion](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/gemini-diffusion/) | Experimental demo behind a waitlist; the model page self-reports an average of 1479 tokens/s, excluding a fixed overhead |
| 2025-05 | [Fast-dLLM](https://arxiv.org/abs/2505.22618) | Approximate KV cache plus confidence-based parallel commits; self-reports up to 27.6 times LLaDA's throughput (generation length 1024) |
| 2025-06 | [Mercury technical report](https://arxiv.org/abs/2506.17298) | Mercury Coder Mini / Small at 1109 / 737 tokens/s on H100; the report says the figures come from independent evaluations by Artificial Analysis |
| 2025-09 | [Fast-dLLM v2](https://arxiv.org/abs/2509.26328) | Converts AR weights to block diffusion with block and sub-block caching; [comparison conditions](ar-and-diffusion.en.md) |
| 2025-10; revised 2026-03 | [Planned Diffusion](https://arxiv.org/abs/2510.18087v2) | One model plans autoregressively, then expands content with diffusion; planning is included in latency |
| 2025-10 | [Performance characterization](https://arxiv.org/abs/2510.04146) | A third party measures LLaDA against LLaMA-3: at large batch sizes, AR throughput is higher |
| 2025-12 | [LLaDA2.0](https://arxiv.org/abs/2512.15745) | 16B and 100B MoE models converted from AR models; SGLang support from 2025-12-19 |
| 2026-02 | [LLaDA2.1](https://arxiv.org/abs/2602.08676); [Mercury 2](https://www.inceptionlabs.ai/blog/introducing-mercury-2) (02-24) | LLaDA2.1 can edit committed tokens; Mercury 2 self-reports 1009 tokens/s on Blackwell |
| 2026-06-10 | [DiffusionGemma](https://blog.google/innovation-and-ai/technology/developers-tools/diffusion-gemma-faster-text-generation/) | Open weights, 26B A4B MoE; self-reports up to 4x faster, with quality below the same-size Gemma 4 |
| 2026-09-08 | [Mercury 2.5](https://www.inceptionlabs.ai/blog/introducing-mercury-2-5) | Self-reports 1107 tokens/s without naming the GPU model |
| 2026-10-13 | [Revisiting the 16× training gap](https://arxiv.org/abs/2610.17590v1) | Preprint: scoring and block architecture affect the multiple; frontier-scale extrapolation is not established |

## What is fairly settled and what is still moving

When a paper reports four tokens per step, look for the score at one token per step. Did both runs use the same model, task, output length, and block size? How many questions did the faster run still get right? The table separates direct comparisons from the experiments we’d still like to see.

| Fairly settled | Still moving | Signals to watch |
| --- | --- | --- |
| With independent masking at a common rate $t$ in continuous time, the $1/t$-weighted objective bounds negative log-likelihood from above and equals the AR loss averaged over all generation orders: RADD (2024-06), ARDM (2021-10) | Whether masked or uniform-state diffusion is better: Sahoo et al. (2026-02) found at 1.7B that uniform-state has worse perplexity but better GSM8K; Google's developer guide says DiffusionGemma uses uniform-state diffusion, while the third-party Asaria et al. (2026-06) call it masked diffusion | Larger-scale, same-data comparisons across families; a technical report for DiffusionGemma |
| To reach a comparable validation loss, masked diffusion used about 16 times the AR training compute in [SMDM](https://arxiv.org/pdf/2410.18514#page=5) ($6\times10^{18}$–$10^{20}$ FLOPs) | Scaling on downstream tasks: LLaDA self-reports parity with same-data AR models up to $10^{23}$ FLOPs; with data repeated over many epochs, diffusion pulls ahead (Prabhudesai et al., 2025-07) | Comparisons above 10B with the same data, the same compute and public checkpoints |
| Choosing a fixed number of tokens per step can hurt accuracy: Kim et al. (2025-10), at generation length 128 and block size 32, saw GSM8K go 73.6 → 61.7 at 4 per step. Separately, Feng et al. prove a linear-step lower bound for a worst-case HMM under their reverse-process and learning-error assumptions—not for every reasoning task ([scope](decoding-and-speed.en.md)) | Choosing how many tokens to keep and when to revise them: Fast-dLLM's confidence threshold, LLaDA2.1's edits, DiffusionGemma's self-reported 15–20 tokens per forward pass | Third-party measurements of "average tokens per step at equal quality" |
| Changing bidirectional context generally changes KV too; block-causal attention isolates a completed prefix for exact reuse: [cache example](ar-and-diffusion.en.md) | What block size is right, and how much error approximate caching adds inside the active block | Stable interfaces and public benchmarks in mainstream engines: SGLang (since 2025-12), vLLM (the DiffusionGemma guide gives a `vllm serve` command) |
| At low concurrency, diffusion can use compute left underused by AR decode; Kim et al. measured a shrinking advantage as concurrency grew | This is not universal: Fast-dLLM v2 reports gains at large batches too; [conditions](ar-and-diffusion.en.md) | Third-party comparisons on the same hardware and engine, across several concurrency levels, at equal quality |
| Quality is lower in the vendors' own same-family comparisons: on the DiffusionGemma model card, AIME 2026 is 69.1% against 88.3% for the same-size Gemma 4; Gemini Diffusion's GPQA Diamond is 40.4% against 56.5% for 2.0 Flash-Lite | Whether converting from AR weights closes the gap: LLaDA2.0-flash self-reports an average of 73.18 against 72.15 for the original Ling-flash-2.0 | The gap between converted models and their originals on reasoning and long-context tasks |

Take the run with generation length 128 and block size 32. Going from one token per step to four cost 11.9 percentage points on GSM8K, from 73.6 to 61.7. That’s a result for one decoding rule on one task. The coin game explains how a mismatch can happen; it can’t predict the size of that drop.

Training costs need the same care. SMDM’s 16-fold figure compares the compute needed to reach a similar validation loss. An October 2026 preprint revisits the scoring method and architecture; see [AR comparisons and recent progress](ar-and-diffusion.en.md). There’s no reason to assume the same multiple under a different evaluation protocol.

## What to watch next

If you’re planning a comparison, here are five ways to make “Is diffusion faster?” a more useful question.

- **At what load does the speedup hold?** As of October 2026, many of the speedups cited here come from batch-size-one runs or vendors’ own tests. An independent comparison could hold hardware, engine, and output quality fixed and raise concurrency until the advantage disappears, if it does.
- **Can conversion training and RL close the quality gap?** [d1](https://arxiv.org/abs/2504.12216) (2025-04) designed diffu-GRPO for masked diffusion, and LLaDA2.1 (2026-02) added large-scale RL. Look for changes in the gap between DiffusionGemma and Gemma 4 on reasoning and long-context tasks.
- **Do requests wait for one another?** SGLang's dLLM scheduler uses first-done-first-out (FDFO) scheduling by default: a request leaves the batch as soon as its current block is resolved, instead of waiting for slower requests in the same batch ([SGLang documentation](https://lmsysorg.mintlify.app/docs/supported-models/diffusion_language_models), as of October 2026). The sources here don’t give a matched comparison of SGLang and vLLM serving DiffusionGemma at high concurrency. We’d want both throughput and tail latency under the same load.
- **What if data is scarce?** Prabhudesai et al. (July 2025) found diffusion more efficient when the same data was reused for many epochs. Does that hold for larger models when high-quality data is the bottleneck?
- **What if diffusion only drafts?** DFlash proposes several tokens at once and lets an AR model verify them. With an exact verification rule, the final samples still follow the AR model’s distribution. Will this approach catch on in deployment before standalone diffusion LMs do?

## How to read this series

If masking is new to you, start with [BERT](../../00-foundations/core/bert.en.md) (masking and the bidirectional encoder), [the language model objective](../../00-foundations/deep-dives/language-model-objective.en.md) (autoregressive likelihood and the mismatch between training and generation). For the speed comparison, read about [decoding strategies](../../00-foundations/core/decoding.en.md), [the KV cache](../../00-foundations/deep-dives/kv-cache-and-inference.en.md) and [the roofline and decode batching](../../12-infra/performance.en.md#decode-batching).

Three related ideas are worth distinguishing. [DFlash](../../00-foundations/deep-dives/dflash.en.md) uses block diffusion as a draft model for an AR model; [MTP](../../00-foundations/deep-dives/multi-token-prediction.en.md) covers training objectives that predict several tokens at once; [test-time compute](../test-time-compute/README.en.md) asks how much extra inference work can improve quality. Samplers like ReMDM, which can mask tokens again and try a different answer, are one way to study that question.

1. [What masked diffusion trains](masked-diffusion.en.md): forward masking, the $1/t$ weighting and how it differs from BERT's MLM; a two-token calculation showing that the objective is the average over all orders; how to read LLaDA's scale and scaling claims
2. [MDLM: from training to generation](mdlm-walkthrough.en.md): calculate a loss and reveal probabilities with two sentences; see why correct marginals can still produce conflicting words
3. [Decoding steps, caching and real speed](decoding-and-speed.en.md): step-by-step filling and remasking, how many tokens per step, why the KV cache breaks and how block diffusion fixes it; a teaching cost model of low and high concurrency on one H100, by hand; vendor numbers and third-party measurements; the relation to DFlash
4. [Autoregressive and diffusion LMs: comparing and combining them](ar-and-diffusion.en.md): conditional advantages, a block-cache walkthrough, AR planning with diffusion generation, and recent results with their limitations
5. [Context reuse and caching](context-reuse.en.md): fixed KV need not give fixed attention outputs; worked examples of the costs and errors behind E2D2, FlashBlock, and MAGE
6. [Review questions](review.en.md): common questions and a self-check
