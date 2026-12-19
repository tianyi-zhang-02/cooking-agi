# Find your starting point

[中文](choose-your-path.md) · **English**

Find material by your current goal: getting started, checking what you know, reading papers, understanding a whole system, or studying one topic. Each route lists a starting point and a suggested exercise.

<nav class="study-route goal-route" aria-label="Choose a route by goal">
<a href="#getting-started"><small>Build an understanding</small><strong>I'm new to ML / LLMs</strong><span>From a prediction problem to a Transformer</span></a>
<a href="#check"><small>Check yourself</small><strong>I want to know what I have understood</strong><span>The questions in the notes, and the code to write</span></a>
<a href="#research"><small>Read research</small><strong>I want to understand papers and experiments</strong><span>Mechanisms, comparisons, reproduction, and limits</span></a>
<a href="#projects"><small>Understand systems</small><strong>I want to see a whole system work</strong><span>Follow one request, then examine the design choices</span></a>
<a href="#topics"><small>Follow an interest</small><strong>I only need one topic</strong><span>Post-training, evaluation, RAG, multimodal models, inference…</span></a>
</nav>

Skip what you already know. These notes mainly cover ML / LLM and MLE / research topics; other roles need knowledge from their own fields as well.

## Getting started: follow one computation {#getting-started}

New to machine learning? Use [two coffee orders](start-small.en.md) to predict the wait for a third. No code needed. Once you can explain which number changed and how to tell if it helped, move on to [linear models and neural networks](../00-foundations/from-linear-to-neural.en.md).

1. [Tokenization](../00-foundations/core/tokenization.en.md): how a sentence becomes model input.
2. [Transformer walkthrough](../00-foundations/transformer-lab.en.md): follow a short input through attention, FFNs, and residual connections.
3. [Training basics](pretraining/README.en.md): how a prediction error becomes a parameter update.

**Try it:** take a short sentence and explain how the input becomes a prediction and how the loss takes part in the parameter update. Then check the computation against the [PyTorch exercises](../00-foundations/pytorch/README.en.md). Model families, MoE, and distributed training can wait.

<span id="applications"></span>

<span id="interviews"></span>

## Check yourself: find the part that needs practice {#check}

Preparing for a machine learning engineer interview? The [MLE interview guide](mle-interview.en.md) follows one feed from prediction through coding, system design and experiments. The last step is a rehearsal with your own project.

Two guides follow the same event assistant. [LLM interviews](llm-interview.en.md) asks why it gave the wrong deadline. [Inference and serving](inference-serving.en.md) asks why a three-token answer took so long.

The [self-check questions](self-check.en.md) collect the questions in the notes, by track. Answer without the notes first, then open the reference answer; where there is none, the note itself is the answer.

1. **Hard to explain the idea?** Take one track's questions and explain each with an example before opening the answer.
2. **Understand it but can't implement it?** Follow the [From formulas to code](README.en.md#track-code) track. Check shapes, masks, gradients, and boundary cases.
3. **Can implement it but not place it in a system?** Try a [system-design problem](system-design/README.en.md), starting from requirements and budgets.

**Practice:** answer a question on your own, then change one condition and answer again.

## Research: work out what actually changed {#research}

This route suits readers who know how a Transformer works and want to read papers or model reports. The focus is what the authors changed and what their experiments support; Research Scientist and Research Engineer requirements still depend on the team.

1. [Architecture components](../00-foundations/deep-dives/README.en.md): identify the component a paper changes, then study any unfamiliar mechanisms.
2. [Model families](../00-foundations/model-families/README.en.md): compare designs using the same questions rather than collecting version names.
3. [Evaluation basics](../07-evaluation/README.en.md): examine baselines, data, metrics, and ablations to decide what the results support.

**Try it:** summarize the problem, method, results, and open questions on one page. Recompute any example you can; if you only checked part of it, say which part. If post-training interests you, continue with the [principles](../05-post-training/README.en.md).

## Systems: get one path working first {#projects}

For a connected systems route, follow the [An ML system in production](README.en.md#track-production) track: recommendation outcomes lead into data and experiments, then serving, capacity, and failures. Read only the part relevant to your current question if you prefer.

To see what actually runs inside the frameworks, follow [Inside the runtime](README.en.md#track-runtime) from a request map into vLLM, SGLang, and NeMo RL.

**Try it:** pick one request and change one condition: remove the document that supports an answer, for example, or interrupt training and resume it, then say what the system does. To design one yourself, try a [system-design problem](system-design/README.en.md).

## Only interested in one topic? Start there {#topics}

The entries below are grouped by topic; each topic has its own, more detailed reading order.

<div class="worked-table" markdown="1">

| Your interest | Start here |
| --- | --- |
| Model fundamentals and architecture | [Core mechanisms](../00-foundations/core/README.en.md) · [Components and model families](../00-foundations/model-families/README.en.md) |
| Data and training | [Data and feedback](../01-data-and-feedback/README.en.md) · [Pretraining and training engineering](pretraining/README.en.md) |
| Reinforcement learning and post-training | [Deep RL](../05-post-training/deep-rl/README.en.md) · [SFT / RLHF / distillation](../05-post-training/README.en.md) |
| Reliable evaluation | [Metrics and experiments](../07-evaluation/README.en.md) · [LLM-as-a-Judge](../07-evaluation/llm-as-a-judge/README.en.md) |
| Connecting images to language models | [Multimodal learning](../03-multimodal-learning/README.en.md) |
| Retrieval and persistent state | [Search and retrieval](../04-search/README.en.md) · [Memory](../02-memory/README.en.md) |
| Tools and agents | [Agents](../10-agents/README.en.md) · [Personal AGI](../09-personal-agi/README.en.md) |
| Inference speed, cost, and reliability | [Inference](inference/README.en.md) · [AI systems](../06-systems/README.en.md) · [Model experience](../08-model-experience/README.en.md) |
| Chips, GPUs, CUDA, and clusters | [AI infrastructure](../12-infra/README.en.md) |
| Perception, robots, and driving | [From pixels to actions](../13-embodied/README.en.md) |
| Directions still in motion | [Frontier](../11-frontier/README.en.md): world models, recursive self-improvement, test-time compute, agent RL, interpretability, and diffusion language models |

</div>

For a particular term, use the search button at the top or press `/`. Try either the Chinese concept or the English term.

## See the full collection, or come back later {#all-notes}

Everything lives in [Foundations](README.en.md), with [Tech history](technology-timeline.en.md) and the [self-check questions](self-check.en.md) beside it. The routes are only different reading orders that point to the same articles.

Use **中文 / EN** at the top to switch languages within the same note. Select **Save this page** under its title to save it, then find it alongside recently opened pages under **My reading**. Records stay in this browser; export a backup under Settings before moving to another device.

The collection is still growing; [coverage and backlog](coverage.en.md) shows what is written and what still needs checking.
