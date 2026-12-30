# Agents: what an agent actually is

[中文](README.md) · **English**

> Reading time: ~5 min · Last reviewed: 2026-10

You wheel a bike with a flat tire to the repair shop. The mechanic pumps it up, but it goes flat again. They take out the inner tube, dunk it in water, patch the spot where bubbles appear and dunk it again. **What if there are still bubbles?**

![On the left, fixing a flat: the inner tube in a basin of water, bubbling at the hole, beside the steps: pump it up, flat again soon, dunk it to find bubbles, patch and dunk again, no bubbles so done; below, a new tube needs the owner's say first. On the right, the monthly tune-up: oil, tighten, pump, fixed steps](assets/scene-bike-repair.en.svg)

Bubbles mean keep looking for a leak. No bubbles? Put the tube back. If it needs replacing, ask the owner first. The mechanic knows the procedure; the test tells them which branch to take. A routine monthly tune-up might need only a checklist: oil, tighten, inflate.

Explaining an error may take one reply. Fixing it might mean reading files, editing code, running tests and responding to the next failure. **Does every loop need an agent?** A fixed workflow can handle branches too. The interesting case is a result you didn’t anticipate, where someone still has to decide what to try next.

## First: the word keeps moving

The first thing I think of when I hear "agent" is Snake and Pac-Man :) For a long time an
agent was the thing that moves in a game: it looks at its environment, picks an action, gets
a little reward, and goes round again. Reinforcement learning is built on that loop, and
today's LLM agents are still that loop — what changed is who picks the action: written
rules, then a learned policy, now a model you ask.
What it looks like to train such a multi-step agent directly with RL is covered in [Training agents with RL](../11-frontier/agentic-rl/README.en.md).

<!-- widget:tx-agent-maze -->

A few things from the RL side are worth keeping, because they come back later:

- **It counts what comes later, not just now.** For a given policy, the value function $V(s)$ is the expected sum of discounted future rewards from starting in this square and following that policy. Taking the maximum over policies gives the optimal value. A small discount $\gamma$ emphasizes near-term rewards; a large $\gamma$ gives later rewards more weight. Whether a detour is worthwhile still depends on rewards, risks, and the environment. [Value functions and optimal values](https://web.stanford.edu/class/archive/cs/cs234/cs234.1224/CS234Win2019/slides/lnotes2.pdf)
  At each step, the figure treats the current dots and ghost positions as a fixed reward map, then approximates its optimal values with value iteration over the best neighboring square. This is a simplified planning illustration, not the optimal value of the full game with future dot consumption and ghost movement included in the state.
- **Exploration against exploitation.** Always take the best known route and you never find a
  better one; always try new things and you never collect.
- **It optimizes the reward you specify.** This can be both fascinating and worrying. OpenAI's boat
  race is the classic ([Faulty reward functions in the wild](https://openai.com/index/faulty-reward-functions/),
  2016): the reward was the pickups along the course, so the agent found that spinning in a
  circle farming pickups scored better than finishing the race — and spun, catching fire, ramming
  other boats and driving the wrong way, with a higher score than finishing normally. Reward hacking in RLHF is another instance of this problem.
- **LLM agents can do this too.** If passing tests is rewarded, an agent may change the tests rather than fix the code.

So when you see the word "agent", it is worth asking which one is meant. The field moves fast
and the definition is genuinely contested — some people reserve it for systems that choose
their own process, others call a single tool-using call an agent. What follows is the common
sense of the word today.

## An agent is four things

- **a model** that looks at the current situation and decides what to do next;
- **tools**, the interfaces that actually act on the world: search, reading and writing files, calling APIs, running code;
- **a loop**: a tool's result goes back to the model, which decides again;
- **a stopping condition**: when the job counts as done, or when the budget runs out and it must stop.

Add somewhere to keep intermediate state (the context, memory, external storage) and you have most agents in full.

## Workflows versus agents

Anthropic draws the line clearly in [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents): a **workflow** chains models and tools along code paths written in advance; an **agent** lets the model decide the process and which tools to use. Here is the same task done both ways:

<!-- widget:tx-agent-loop -->

## First ask: do you need an agent?

An agent trades higher latency and cost for the ability to adapt to open-ended tasks. The same article advises finding the simplest solution first and adding complexity only when it is needed. A few questions decide it:

1. **Can the steps be listed in advance?** If so, write a workflow.
2. **Is there a verification signal?** Can the tests run, can the answer be checked, can the order be looked up? An agent without one can hardly tell when it got something right.
3. **What does a wrong step cost?** Irreversible actions such as sending email, paying, or deleting data should either stay out of an agent's hands or require a person to confirm.

> The pump and patch kit are tools. The water test supplies feedback. No bubbles is a stopping condition; replacing a tube requires permission. Running out of budget is another reason to stop. You could script this loop. If you let an agent choose the next action, ask what “make the tests pass” rewards: fixing the code or changing the tests?

## ReAct: think a step, take a step

ReAct ([Yao et al., 2022](https://arxiv.org/abs/2210.03629)) interleaves reasoning and acting: the model writes down its thinking for this step, calls a tool, and thinks about the next step once it sees the result. Most agent loops today are variations on this pattern.

## How this series reads

1. [Prompting, ICL, and CoT](prompting.en.md): specify inputs, examples, and the task.
2. [Common building blocks](patterns.en.md): decide whether one call is enough or a loop is needed.
3. [Tools, MCP, and skills](tools-and-skills.en.md): follow a review request through calls, execution, and permissions.
4. [Deep Research](deep-research.en.md): continue when evidence is missing or conflicting; [different settings](scenarios.en.md): which tasks (coding, support, computer use) can be checked automatically and what guardrails each needs.
5. [Model selection and routing](model-choice.en.md): compare quality, latency, and full costs for a concrete task.
6. [Review questions](review.en.md): check which ideas you can explain independently.

Related: [Agent Observability](../06-systems/agent-observability.en.md) on seeing what happened in a run, and [Human-in-the-Loop](../06-systems/human-in-the-loop.en.md) on when a person should step in.
