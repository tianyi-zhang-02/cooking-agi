# RLHF：先把普通 RL 映射到语言模型

**中文** · [English](rl-for-language-models.en.md)

> 阅读时间：约 4 分钟 · 最近审阅：2026-10

头一回给爷娘（父母）烧番茄炒蛋，打蛋、炒蛋、下番茄，最后加盐加糖。端上桌，爷娘尝了一口，只讲了一句：「偏咸了。」**下次再做，你会改哪一步？**

![左边是烧番茄炒蛋的四步：打蛋、炒蛋、下番茄、加盐糖，前三步都没人讲，最后才听到一句偏咸了；右边问偏咸怪哪一步：盐放多了，糖放少了，还是番茄少了，要自己琢磨](../assets/scene-tomato-eggs.svg)

也许盐多了，也许糖或番茄少了。要是旁边有人教你「盐放半勺」，你知道下一步怎么做。现在只听到一句「偏咸」，得回想前面哪一步值得改。还有些决定很难挽回：蛋一开头就炒焦了，番茄放得再准也救不回来。

让模型算 `2 + 3`，等它答完才给分。它先写 `5`，再选结束符 `<EOS>`，检查器这才给 1 分。**这 1 分该记在 `5` 上，还是 `<EOS>` 上？**

监督学习可以直接给出一份目标答案。强化学习（reinforcement learning，RL）则让模型自己选 token，再由奖励模型、测试或环境给反馈。要弄清最后的分数和前面的选择有什么关系，先把生成过程逐步写下来。

<span id="_1"></span>

## 先借用 RL 的几个词 {#rl-vocabulary}

<!-- path:step -->

在 RL 里，agent 处在**状态**（state）$s_t$，按**策略**（policy）$\pi_\theta$ 选一个**动作**（action）$a_t$；环境按转移规律给出下一状态 $s_{t+1}$ 和**奖励**（reward）$r_t$。一次 transition 写成 $(s_t,a_t,r_t,s_{t+1})$，许多步连起来就是一条轨迹（trajectory）：

$$
\tau=(s_0,a_0,r_0,s_1,a_1,r_1,\ldots).
$$

agent 实际看到的是观测（observation），不一定是完整状态；状态、观测、转移和 Bellman 递推的细节见 [MDP 与 Bellman](../deep-rl/mdp-bellman.md)。<span id="policy"></span>Return、value、Q 和 advantage 是为了学习而构造或估计的量，不是环境直接给的反馈，[下一篇](value-and-advantage.md)逐个定义。

## 映射到语言模型 {#_2}

<!-- path:step -->

语言模型生成一句话，正好可以写成一段序列决策：

| RL 概念 | 在语言模型里是什么 |
| --- | --- |
| **Agent**（智能体） | 正在训练的语言模型 |
| **State**（状态）$s_t$ | prompt 加上已经生成的前缀 $(x, y_{<t})$ |
| **Action**（动作）$a_t$ | 下一枚 token $y_t$ |
| **Policy**（策略）$\pi_\theta(a_t\mid s_t)$ | 模型 softmax 给出的 next-token 分布 |
| **Trajectory**（轨迹）$\tau$ | 从回答开始到结束的整段 token 序列 |
| **Reward**（奖励）$r_t$ | Reward Model、verifier 或真实环境给出的标量反馈 |

这里的 Actor 不是包在语言模型外面的另一个决策器：**语言模型本身就是 policy**。在状态 $s_t=(x,y_{<t})$ 下从词表里采样下一枚 token，所用的概率就是

$$a_t=y_t\sim\pi_\theta(\cdot\mid x,y_{<t}).$$

token 被接到前缀后，便形成下一个状态。单纯文本生成时，这个状态转移就是确定性的 token 序列拼接；到了工具调用或交互式 agent，环境还会返回搜索结果、执行结果或新的 observation。

## 用一道小题走一遍 {#worked-episode}

<!-- path:step -->

Prompt 是“2 + 3 =”。模型先生成 `5`，再生成结束符 `<EOS>`；答对得 1 分，这个分数要等回答结束才给。下面的概率都是教学数字：

| 步 $t$ | 状态 $s_t$ | 动作 $a_t$ | $\pi_\theta(a_t\mid s_t)$ | 奖励 $r_t$ |
| --- | --- | --- | --- | --- |
| 0 | `2 + 3 =` | `5` | 0.8 | 0 |
| 1 | `2 + 3 = 5` | `<EOS>` | 0.9 | 1 |

整段回答的概率是逐步概率的乘积，$0.8\times0.9=0.72$；取对数就变成逐步相加，$\log0.8+\log0.9\approx-0.329$。训练代码里的“序列 log-prob”就是这样加出来的：

$$
\pi_\theta(y\mid x)=\prod_t\pi_\theta(y_t\mid x,y_{<t}).
$$

再看奖励。第 0 步选对了 `5`，当场拿到的却是 0；1 分落在最后一步。这 1 分该算到哪一步头上，模型得自己学，这就是[下一篇](value-and-advantage.md)要讲的奖励归因。反过来，若第 0 步采到 `6`，后面怎么结束都只有 0 分：一个靠前的 token 就能决定整段回答的结果。

> 锅里已经有的东西像当前前缀，接下来放什么像动作。这道题只收一个数字，开头选了 `6` 就没法靠结束符补救。纯文本里，一旦选定 token，下一状态就是把它接到前缀后面。几位数字算几步，要看 tokenizer 怎么切。

## 这个映射在哪里会别扭？ {#where-mapping-strains}

<!-- path:optional -->

| 情况 | 会遇到什么 | 常见处理 |
| --- | --- | --- |
| 动作粒度由 tokenizer 决定 | 同样是 `15`，一个 tokenizer 切成 1 个 token，另一个切成 `1`、`5` 两个，回答的“步数”跟着变 | 序列 log-prob 照样是各步相加；按 token 平均的 loss、长度归一化和逐 token 的 advantage 却会随切分改变，要按实际 tokenizer 检查 |
| 奖励大多只在结尾出现 | 中间 token 拿不到直接反馈 | 用 Critic / GAE 分摊，或者干脆把整段回答当成一次动作 |
| 纯文本生成几乎没有外部随机性 | 下一状态就是把 token 接上去 | 接入工具、检索或多轮对话后，环境才会返回模型控制不了的内容 |

另一种写法是把整段回答当成**一次**动作：状态只有 prompt，动作是整段回答 $y$，奖励是一个数，RL 里叫 contextual bandit。它和逐 token 的写法用的是同一个概率，就是上面那个乘积。[RLOO（Back to Basics §2.2–2.3）](https://arxiv.org/html/2402.14740v1#S2.SS2)采用整段视角；需要逐步区分功劳时（Critic、GAE、过程奖励），逐 token 的写法更顺手。

两种写法优化同一个期望奖励，需要把约定对齐：同一个 prompt 分布、同一个生成策略（包括 EOS 与截断规则）、同一个终局奖励 $R(x,y)$，并且逐步写法取 $\gamma=1$、没有额外改变目标的归约或正则项。记 prompt 分布为 $\mathcal D$，此时二者都优化 $\mathbb E_{x\sim\mathcal D,\,y\sim\pi_\theta(\cdot\mid x)}[R(x,y)]$，而 $\nabla_\theta\log\pi_\theta(y\mid x)=\sum_t\nabla_\theta\log\pi_\theta(y_t\mid x,y_{<t})$ 说明整段的 score-function 梯度可以逐 token 相加。Critic、baseline 和 GAE 改变的是梯度估计方式，实际更新还可能受近似与 clipping 影响，不能因此说训练过程完全相同。

有过程奖励或折扣时，也可以把同一个折扣回报汇总成整段奖励来保持目标一致；如果只在一边改了折扣、长度归一化或 KL 项，两边就不再自动等价。工具交互中动作会影响后续外部观测，也不能不加条件地把整个交互压成预先选好的文本动作。
