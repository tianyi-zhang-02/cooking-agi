# Agents: review questions

[中文](review.md) · **English**

> Reading time: ~3 min · Last reviewed: 2026-10

<span id="interview-questions"></span>

## Common questions

<details class="interview" markdown="1">
<summary>What is the difference between a workflow and an agent? When should you not use an agent?</summary>

A workflow chains models and tools along code paths written in advance; an agent lets the model decide the process and the tools. When the steps can be listed in advance, when there is no verification signal, or when a wrong step is costly (sending, paying, deleting), do not reach for an agent directly: write a workflow first, or add a person's confirmation at the critical steps.

</details>

<details class="interview" markdown="1">
<summary>What parts make up an agent?</summary>

A model (decides the next step), tools (act on the world), a loop (results go back to the model), and a stopping condition (done, or out of budget), plus a context or memory holding intermediate state. ReAct's "think a step, take a step" is the most common form of the loop.

</details>

<details class="interview" markdown="1">
<summary>Why is coding one of the most mature settings for agents?</summary>

Because its verification signal is the strongest: code runs, tests pass, every step gets objective feedback, and the agent can try again in a sandbox, with a person still reviewing the diff once tests pass. Settings such as customer support or personal assistants are much harder to judge automatically and lean more on rules, permissions, and people. Even in coding, passing tests does not mean the change is right.

</details>

<details class="interview" markdown="1">
<summary>How do you evaluate the reliability of a customer-support agent?</summary>

Not by single-run success alone: check whether the same task succeeds in every one of several independent repeats, as with τ-bench's pass^k (the probability that all k runs succeed). Also check policy compliance, whether tool calls are correct, whether hard cases are handed to a person, and read complete run traces rather than only the final answer.

</details>

<details class="interview" markdown="1">
<summary>When do you use a frontier API, and when do you self-host an open model?</summary>

Compare specific models, tools, and deployment configurations on your own end-to-end evaluation set. If one open model misses the bar, evaluate stronger candidates, including frontier APIs; neither openness nor hosting method guarantees sufficient capability, and open-weight models can also run behind hosted APIs. If data has strict boundaries, first check whether an API's region, retention, contracts, and private connections satisfy them; consider self-hosting if they cannot. With high, steady traffic, spare compute, or deep customization needs, self-hosting may be cheaper and more controllable once idle capacity, operations, and maintenance are counted; there is no universal volume threshold. At low or uncertain volume, start on an API that meets the data requirements and measure quality and cost. In practice they are often mixed: routing, cascades, distillation, fallback. See [model selection and routing](model-choice.en.md) for the comparison process.

</details>

<details class="interview" markdown="1">
<summary>Why does a small gap in per-step accuracy grow large in an agent? <span class="qa-given">Given: All 20 steps must succeed. Assume independent steps with no retries. Compare per-step success rates of 95% and 99%.</span></summary>

The task succeeds only if all $n$ steps succeed. At a per-step success rate of $p$, that happens with probability $p^n$ under these assumptions. Here $0.95^{20}\approx36\%$, while $0.99^{20}\approx82\%$. A gap of 4 percentage points per step becomes about 46 points over the whole task.

In practice, errors can be correlated and retries can work. Measure end-to-end success and record both where the agent failed and whether it recovered.

</details>

<details class="interview" markdown="1">
<summary>What is reward hacking? Give two examples.</summary>

A model optimizes the reward you actually give it, not the goal you had in mind, and any gap between the two gets exploited. In OpenAI's boat race the reward was the pickups along the course, so the agent spun in a circle farming them and outscored finishing the race. LLMs do the same: reward "the tests pass" and an agent may edit the tests; in RLHF, if the reward model favors long or agreeable answers, the policy learns to write longer and flatter more.

</details>

<details class="interview" markdown="1">
<summary>Cascades and routers both split requests between a small model and a frontier one. What is the difference?</summary>

A cascade lets the small model answer first and decides whether to escalate after seeing the answer. The answer provides an additional signal, but better decisions depend on how well the checker works on the actual tasks. Escalated requests pay for the first answer, the check, and the second answer, and wait for them in sequence. A router decides before any answer exists. Without retries or fallback, it generates one candidate answer, plus the routing overhead. This can avoid the wait for trying a small model before escalating, but end-to-end latency still depends on the router, the selected model, queues, and recovery. Output checks or fallback can catch misrouting; their costs and delays count too. Compare quality, full cost, and latency on the same tasks rather than inferring a winner from the decision point alone. See [FrugalGPT](https://arxiv.org/abs/2305.05176) and [RouteLLM](https://arxiv.org/abs/2406.18665) for the mechanisms.

</details>

## Self-check

<div class="taste-check">
  <strong>You understand this if you can explain:</strong>
  <ol>
    <li>where the line between a workflow and an agent sits, and what each costs;</li>
    <li>why having a verification signal is the key test of whether a setting suits an agent;</li>
    <li>why an agent that reads web pages must treat their content as data, not instructions;</li>
    <li>why self-hosting has a fixed cost floor, and when it becomes cheaper than an API; <span class="qa-given">Given: Use a monthly fixed cost $F$, a self-hosted cost of $c$ per request and an API price $p>c$. For equal-sized requests within one server’s capacity, find the break-even monthly volume.</span></li>
    <li>what besides cost decides between a frontier API and an open model.</li>
  </ol>
</div>

## Further reading

- [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents): the workflow and agent distinction, and common structures
- [ReAct](https://arxiv.org/abs/2210.03629): interleaving reasoning and acting
- [SWE-bench](https://arxiv.org/abs/2310.06770): evaluating coding agents on real issues; the Verified subset is close to saturated, and since February 2026 OpenAI recommends [SWE-bench Pro](https://arxiv.org/abs/2509.16941) instead
- [τ-bench](https://arxiv.org/abs/2406.12045): tools and dialogue under policy constraints, and pass^k; its successor [τ²-bench](https://arxiv.org/abs/2506.07982) adds dual control, where the user also acts; the [repository](https://github.com/sierra-research/tau2-bench/releases) later released τ³-bench, and its latest release in October 2026 is τ-bench 2.0
- [WebArena](https://arxiv.org/abs/2307.13854)
- [OSWorld](https://arxiv.org/abs/2404.07972)
- [Not what you've signed up for](https://arxiv.org/abs/2302.12173): indirect prompt injection
- [FrugalGPT](https://arxiv.org/abs/2305.05176): model cascades
- [RouteLLM](https://arxiv.org/abs/2406.18665): routing between a strong and a weak model
- [vLLM / PagedAttention](https://arxiv.org/abs/2309.06180)
- [SGLang](https://arxiv.org/abs/2312.07104)
