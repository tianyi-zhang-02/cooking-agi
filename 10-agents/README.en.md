# Agents: what an agent actually is

[中文](README.md) · **English**

> Reading time: ~5 min · Last reviewed: 2026-10

Your bicycle tire is flat, so you wheel it to the repair stall on the corner. The mechanic pumps it up; a little later it's flat again. They take out the inner tube, dunk it in a basin of water to see where it bubbles, patch it, dunk it again, and only put it back once the bubbling stops. **Did the mechanic know all the steps from the start?**

![On the left, fixing a flat: the inner tube in a basin of water, bubbling at the hole, beside the steps: pump it up, flat again soon, dunk it to find bubbles, patch and dunk again, no bubbles so done; below, a new tube needs the owner's say first. On the right, the monthly tune-up: oil, tighten, pump, fixed steps](assets/scene-bike-repair.en.svg)

No. After each step they looked at the result, then chose the next: still flat after pumping, so take the tube out; bubbles in the water, so that's where the hole is; no bubbles after patching, so done. The basin is how they check; without it, whether the patch held would be a guess. Fitting a whole new tube would need the owner's say first. At the same stall, a regular's monthly tune-up (oil, tighten the bolts, pump the tires) follows fixed steps, with nothing to decide along the way.

Tasks given to a model work the same way. Explaining an error message may take one response. Opening files, changing code, running tests, and reacting to the next failure needs a loop. The result of each action informs the next one. We start there to decide when an agent is useful and when a fixed workflow is simpler.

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

> The repair analogy covers one thing: looking before each next step pays off only when the steps can't be listed in advance. Pumping, removing the tube and patching correspond to tools; choosing the next step from the last result to the loop; bubbles or none in the basin to the verification signal; stopping once there are no bubbles to the stop condition; asking the owner before a new tube to irreversible actions needing a person's confirmation; and the fixed monthly tune-up to a workflow. It leaves out two things. The mechanic wants the bicycle fixed, but an agent optimizes the signal it is given: rewarded for passing tests, it may edit the tests instead of fixing the code, as described above. And the stop condition covers more than being done: when the budget runs out, the agent has to stop.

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
