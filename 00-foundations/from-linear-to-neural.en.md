# From linear models to neural networks

[中文](from-linear-to-neural.md) · **English**

At [the café from the first lesson](../learn/start-small.en.md#next-six), one coffee took 2 minutes, two took 4 and three took **5**. At 2 minutes per cup, our model got the first two orders right and overestimated the third by a minute.

Try lowering the estimate to 1.8 minutes per cup. Three coffees now come out to 5.4 minutes. Closer! But the first two estimates just changed to 1.8 and 3.6. **Can we fix the third estimate without touching the first two?**

## Count the extra cups separately {#coffee-order}

<!-- path:step -->

Going from one cup to two added 2 minutes. Going from two to three added just 1. A straight line can only add the same amount for every extra cup. Even a fixed allowance for setup won’t change that.

Add a column to each receipt: how many cups are there **beyond the first two**? Write 0 for the first two orders and 1 for the third. Start at 2 minutes per cup, then subtract a minute for every cup in that new column.

<div class="compact-table" markdown="1">

| Cups | Before | Minus | After |
| --- | --- | --- | --- |
| 1 | 2 | 0 | 2 |
| 2 | 4 | 0 | 4 |
| 3 | 6 | 1 | 5 |

</div>

<!-- path:turn -->

**What would you quote for four coffees?** Write out the fourth row before you look.

<details markdown="1">
<summary>Check the fourth row. Why doesn’t one cup get an extra minute?</summary>

Four cups start at 8 minutes. Two are extra, so our estimate is **6 minutes**. We don’t have a fourth receipt yet to tell us whether that’s right.

For one cup, subtracting 2 gives −1. But the fewest extra cups you can have is zero. Replace negative numbers with zero and keep positive numbers as they are. In symbols, $\operatorname{ReLU}(z)=\max(0,z)$.

</details>

The operation that clips negative numbers to zero is called **ReLU**. Call the cup count $x$. Halfway through the calculation we have two numbers: all the cups, $h_1$, and the extra cups, $h_2$. Together they form a **hidden layer** with two units. Cup counts can’t be negative, so ReLU leaves the first count alone.

$$
\begin{aligned}
h_1 &= \operatorname{ReLU}(x), \\
h_2 &= \operatorname{ReLU}(x-2), \\
\hat t &= 2h_1-h_2.
\end{aligned}
$$

The **output layer** on the last line turns the two counts into minutes. For three cups the hidden layer gives us $(3,1)$, so the estimate is $2\times3-1=5$. The last line is still a weighted sum. The bend at two cups comes from the second unit: only beyond that point does it start contributing.

**Wait, didn’t we pick all those numbers ourselves?** We did. So far, the machine hasn’t learned anything. Let’s change the last line to $2h_1+w h_2$ and let the model adjust $w$. If we start at zero, which way should $w$ move after we see the third receipt?

<!-- widget:coffee-receipt -->

<details markdown="1">
<summary>Take one gradient step, just as in the first lesson</summary>

For three cups, $h_2=1$. We quoted 6 minutes and the customer waited 5, so we want a smaller $w$. Using just this order and squaring the error gives us

$$
\begin{aligned}
L(w)&=(6+w-5)^2\\
    &=(1+w)^2,\\
L'(w)&=2(1+w).
\end{aligned}
$$

At $w=0$ the gradient is 2. With a learning rate of 0.25, one step gives $w=0-0.25\times2=-0.5$. Our estimate drops from 6 to 5.5 minutes, and the loss from 1 to 0.25. For the first two orders $h_2$ is zero, so it contributes nothing no matter what $w$ is.

We’ve learned a weight, but we still chose where the line bends. Write $h_2$ as $\operatorname{ReLU}(ax+b)$ and let training adjust $a$ and $b$ too. Now the bend can move. Where it ends up depends on the data and how we train.

</details>

We’ve just used the third order to change the model. **Try explaining two things:** Why didn’t changing $w$ affect the first two orders? Why do we need fresh receipts to test our new rule?

Ready to move on? [Next, give the model the words “two iced lattes.”](core/tokenization.en.md) For a closer look at how a network learns where to bend, stay here. We’ll start with a line and work up to four points you can explore in an interactive plot.

## What does each layer do? {#a-linear-models-decision-boundary-is-always-a-hyperplane}

<!-- path:step -->

For the three-coffee order, the hidden layer reported “three cups total, one extra.” Feed those same two numbers into different output layers and you can answer different questions.

- “How many minutes will it take?” calls for a number. That’s **regression**. Our weighted sum gave us 5 minutes.
- “Will it take more than 5 minutes?” calls for a decision. That’s **classification**. A linear head followed by a sigmoid can estimate the probability. This amounts to logistic regression on the features the hidden layer learned.

We’ll work out the regression fit first, then see why classification calls for a different loss. Both the logistic regression and the two-layer network have NumPy implementations below.

## What can a straight line fit? {#linear-regression-the-decision-boundary-can-only-be-a-hyperplane}

<!-- path:step -->

Allow $b$ minutes for setup and $w$ minutes per coffee. The estimate is $wx+b$, where $b$ is the **bias**. If you also know how many of the coffees are lattes, give that count its own weight. Collect the $n$ inputs in a column $\mathbf{x}$ and the matching weights in $\mathbf{w}$. Here $\hat y$ stands for the estimated wait:

$$\hat{y} = \mathbf{w}^\top \mathbf{x} + b = \sum_{i=1}^{n} w_i x_i + b, \qquad \mathbf{x}, \mathbf{w} \in \mathbb{R}^n$$

Write one row per order and stack them into a matrix $X$. Add a column of ones so the bias $b$ can be the last weight. For our three receipts the first column holds cup counts, and $\mathbf y$ holds the actual waits:

$$
X=\begin{bmatrix}1&1\\2&1\\3&1\end{bmatrix},\quad
\mathbf y=\begin{bmatrix}2\\4\\5\end{bmatrix}.
$$

<details markdown="1">
<summary>Which straight line gives the smallest sum of squared errors?</summary>

Take the squared loss $\mathcal{L} = \frac{1}{2}\sum_k (y_k - \hat y_k)^2$. This rescales the mean squared error from the first lesson by a constant, so the best fit is unchanged. Multiply each error by the corresponding features and sum over orders. Writing that sum as a matrix product and setting the gradient to zero gives the least-squares solution when $X$ has full column rank:

$$
\begin{gathered}
\nabla_{\mathbf w}\mathcal L = X^\top(X\mathbf w-\mathbf y),\\
X^\top(X\mathbf w-\mathbf y) = 0,\\
X^\top X\mathbf w = X^\top\mathbf y,\\
\hat{\mathbf w} = (X^\top X)^{-1}X^\top\mathbf y.
\end{gathered}
$$

For these three receipts the equations are $14w+6b=25$ and $6w+3b=11$. Subtract twice the second equation from the first to get $2w=3$. That gives $w=1.5$ and $b=2/3$. Unlike the first lesson, we’re free to choose a nonzero bias.

We’d quote about 2.17, 3.67 and 5.17 minutes. Even the best straight line has to compromise. It can’t pass through all three points.

With linearly dependent features, $X^\top X$ is singular; a pseudoinverse gives the minimum-norm solution. In code, use a QR / SVD least-squares solver rather than explicitly computing the inverse.

</details>

Now suppose the till only needs to warn customers if the wait is likely to exceed 5 minutes. That’s a yes-or-no question, or **binary classification**. Subtract 5 from our estimate, absorbing the constant into the bias. Show the warning for a positive score. The boundary sits at zero:

$$\{\mathbf{x} : \mathbf{w}^\top \mathbf{x} + b = 0\}$$

With cup count alone, the boundary is a point on a number line. Add the number of orders in the queue and it becomes a straight line. With three inputs it’s a plane. The general term is **hyperplane**.

A line predicts the same change for every extra cup. Threshold a linear score and the boundary is flat in those features.
{: .keypoint }

## Is it still linear once you add interaction terms? {#is-it-still-linear-once-you-add-interaction-terms}

<!-- path:step -->

A barista might steam milk for several lattes at once. An extra cup might then take a different amount of time for lattes than for black coffee. Let $x_1$ be the cup count and let $x_2$ be 1 for an all-latte order and 0 for black coffee. Give the model a third input, $x_1x_2$:

$$\hat{y} = w_1 x_1 + w_2 x_2 + w_3 \underbrace{x_1 x_2}_{\text{interaction term}} + b$$

For black coffee an extra cup adds $w_1$ minutes. For lattes it adds $w_1+w_3$. So what exactly do we mean by “linear”?

- **In the parameters:** compute the three columns first and take a weighted sum. This is still linear regression. The same closed form applies if the design matrix has full column rank.
- **In the original inputs:** when $w_3\ne0$, multiplying the inputs together takes us beyond an affine map. If both inputs are continuous, the zero contour is usually a hyperbola, though it can reduce to two intersecting lines.

What happened? You have hand-built a feature map

$$\phi(x_1, x_2) = (x_1,\; x_2,\; x_1 x_2)$$

In these three coordinates the boundary is a plane. Substitute the product back in and the boundary can curve in the original two coordinates. A squared term can give a parabola, and $x_1^2+x_2^2$ can give a circle. Polynomial regression and kernel SVMs share this idea: **choose a feature map, then take a linear combination**.

We came up with both “extra cups” and “cup count times drink type” ourselves. Can a model learn useful combinations? First let’s see how far we get by changing only the output.

## Does turning a score into a probability move the boundary? {#sigmoid-changes-the-form-of-the-output-not-the-expressive-power}

<!-- path:step -->

Compute the same linear score first, then squash it into a probability:

$$z = \mathbf{w}^\top \mathbf{x} + b, \qquad \sigma(z) = \frac{1}{1 + e^{-z}}$$

For the five-minute warning, we can learn a classification score $z$ directly and use sigmoid to estimate the probability of a long wait. **At a threshold of 0.5 the boundary stays put**: $\sigma(z)=0.5\iff z=0$. Any other fixed threshold between 0 and 1 just picks a different level set. We still need fresh orders to check how well calibrated the estimates are.

### So what does the sigmoid actually fix? {#so-what-does-the-sigmoid-actually-fix}

It depends on the loss. Suppose we skip sigmoid and fit 0/1 labels with mean squared error on the raw score. An example with $z=100$ and label 1 is classified correctly, yet its residual is 99. **Already-correct examples can still dominate training.**

Switch to sigmoid + cross-entropy:

$$\mathcal{L} = -\big[\, y \log \sigma(z) + (1-y)\log(1 - \sigma(z)) \,\big]$$

Derive the gradient once. First recall a neat property of the sigmoid:

$$\sigma'(z) = \sigma(z)\big(1 - \sigma(z)\big)$$

Apply the chain rule with $s = \sigma(z)$:

$$\frac{\partial \mathcal{L}}{\partial s} = -\frac{y}{s} + \frac{1-y}{1-s} = \frac{s - y}{s(1-s)}$$

$$\frac{\partial \mathcal{L}}{\partial z} = \frac{\partial \mathcal{L}}{\partial s}\cdot \sigma'(z) = \frac{s-y}{s(1-s)} \cdot s(1-s) = \boxed{\;s - y\;}$$

The denominator is cancelled exactly by $\sigma'$, leaving only **prediction minus target**:

$$\nabla_{\mathbf{w}} \mathcal{L} = (\sigma(z) - y)\,\mathbf{x}, \qquad \frac{\partial \mathcal{L}}{\partial b} = \sigma(z) - y$$

This is one reason sigmoid and cross-entropy are a common binary-classification pair:

- A far-away, correctly classified point has $\sigma(100) \approx 1$, so $s - y \approx 0$ — its **gradient contribution is close to zero**.
- A misclassified point has $\sigma(-10) \approx 0$ while $y=1$, so $s - y \approx -1$ — **the gradient with respect to the logit remains close to $-1$**, rather than vanishing through an extra sigmoid derivative. Gradients of earlier parameters still depend on the input and each layer's Jacobian; this does not guarantee that all upstream gradients stay large.

If the sigmoid is followed by MSE instead, the gradient carries an extra $\sigma'(z)$ factor that approaches 0 in saturated regions, making misclassified points harder to update. For the linear logistic regression used here, cross-entropy is **convex** in the parameters. That does not automatically guarantee a unique or finite optimum: collinear features can produce multiple solutions, and unregularized parameters can grow without bound on completely separable data. The convexity claim does not extend to a multilayer network.

![the sigmoid and its derivative](assets/sigmoid.en.svg)

$\sigma'$ is largest at $z=0$ ($0.25$) and goes to $0$ at both ends — this is a major source of **vanishing gradients**, and one of the main reasons hidden layers later moved to ReLU.

### Python: write it from scratch {#python-write-it-from-scratch}

NumPy only; the gradient is the one line derived above.

```python
import numpy as np

def sigmoid(values):
    values = np.asarray(values, dtype=float)
    return np.exp(-np.logaddexp(0.0, -values))

def fit_logistic(X, y, lr=0.1, steps=2000):
    """X: (N, d)   y: (N,) in {0, 1}"""
    w = np.zeros(X.shape[1])
    b = 0.0
    for _ in range(steps):
        s = sigmoid(X @ w + b)          # (N,)
        err = s - y                     # this is dL/dz: the entire derivation in one line
        w -= lr * (X.T @ err) / len(y)
        b -= lr * err.mean()
    return w, b
```

## Where do the four functions belong? {#four-common-functions-all-of-them-transform-numbers-but-their-roles-are-entirely-different}

<!-- path:optional -->

$$
\boxed{
\begin{aligned}
\text{Sigmoid}&:\text{independent soft gate or binary probability}\\
\text{Softmax}&:\text{allocate a total probability of 1 across several options}\\
\text{ReLU}&:\text{introduce piecewise-linear nonlinearity in hidden layers}\\
\text{Tanh}&:\text{produce bounded state with positive and negative direction}
\end{aligned}}
$$

| Function | How it treats input | Output range | Sums to 1? | Derivative / Jacobian | Typical role |
| --- | --- | --- | --- | --- | --- |
| Sigmoid | elementwise | $(0,1)$ | no | $\sigma(x)(1-\sigma(x))$ | binary classification, multi-label, gates |
| Softmax | jointly normalizes one vector | each entry $(0,1)$ | **yes** | $p_i(\delta_{ij}-p_j)$ | multiclass, attention, vocabulary distribution |
| ReLU | elementwise | $[0,\infty)$ | no | $\mathbf 1[x>0]$ (a conventional subgradient at $x=0$) | hidden-layer nonlinearity |
| Tanh | elementwise | $(-1,1)$ | no | $1-\tanh^2(x)$ | RNN state, LSTM candidate |

A coffee can have both extra milk and less ice. Two sigmoids can give each option its own probability. A cup size is different: if we have to pick small, medium or large, softmax divides 100% among the three. Sigmoid, ReLU and tanh process entries individually. Softmax looks at the whole group of scores.

<details class="interview" markdown="1">
<summary>Sigmoid: when should one logit be read as a probability or a gate?</summary>

$$
\sigma(x)=\frac{1}{1+e^{-x}},\qquad \sigma'(x)=\sigma(x)(1-\sigma(x)).
$$

At $x=0$ the output is $0.5$; large negative inputs approach 0 and large positive inputs approach 1. A binary classifier can interpret $\sigma(z)$ as the positive-class probability. A multi-label classifier applies an independent sigmoid to each label, so “person, car, road” can all be true at once. The LSTM forget / input / output gates use it too, keeping each channel between 0 and 1.

The cost is saturation: the derivative peaks at only $0.25$ and approaches 0 for large $|x|$. Sigmoid therefore fits **output and gating semantics**, not the ordinary hidden layers of a modern deep network.

</details>

<details class="interview" markdown="1">
<summary>Tanh: why does RNN state need bounded values of both signs?</summary>

$$
\tanh(x)=\frac{e^x-e^{-x}}{e^x+e^{-x}},\qquad
\tanh'(x)=1-\tanh^2(x),\qquad
\tanh(x)=2\sigma(2x)-1.
$$

Tanh is zero-centered and squashes values into $(-1,1)$. A plain RNN uses

$$h_t=\tanh(W_xx_t+W_hh_{t-1}+b),$$

while an LSTM uses it to produce signed candidate memory. A sigmoid gate answers “how much passes?”; a tanh candidate answers “what signed content gets written?” Tanh also saturates at large magnitudes, so it does not solve long-range vanishing gradients. What really matters in the LSTM is the additive path through the cell state.

</details>

<details class="interview" markdown="1">
<summary>ReLU: how can a simple max stop a deep network from being equivalent to a linear layer?</summary>

$$
\operatorname{ReLU}(x)=\max(0,x),\qquad
\operatorname{ReLU}'(x)=\begin{cases}0,&x<0\\1,&x>0.\end{cases}
$$

Without an activation, $W_2(W_1x)=(W_2W_1)x$, so many layers are still one linear map. ReLU opens different linear paths in different input regions, turning the network into a piecewise-linear function. Its derivative on the positive side is 1, which avoids the positive-side saturation of sigmoid / tanh, and it is cheap to compute.

If a unit stays in the negative region for a long time, both its output and its gradient are 0, and it may become a dying ReLU. Leaky ReLU keeps a small slope on the negative side; modern Transformer FFNs more often use GELU, SiLU, and SwiGLU.

</details>

<details class="interview" markdown="1">
<summary>Softmax: why is it not an elementwise activation?</summary>

$$
p_i=\operatorname{softmax}(z)_i=\frac{e^{z_i}}{\sum_j e^{z_j}},
\qquad \sum_i p_i=1.
$$

Softmax turns a whole group of logits into one categorical distribution. $[2,1,0]$ becomes approximately $[0.665,0.245,0.090]$. It is used for mutually exclusive multiclass classification, for each row of attention weights, and for a language model's next-token distribution.

It is invariant to a common shift, so a stable implementation subtracts the maximum first:

$$
\operatorname{softmax}(z)=\operatorname{softmax}(z-\max_j z_j).
$$

This step prevents $e^{z_i}$ from overflowing without changing the result. Softmax itself is not “pick the maximum”: it keeps several nonzero weights, and only approaches one-hot, and saturates, when the logit gaps are large.

</details>

### Sigmoid versus Softmax: independent labels or a mutually exclusive choice {#sigmoid-versus-softmax-independent-labels-or-a-mutually-exclusive-choice}

The same question we asked about coffee orders comes up in feed ranking: **can several choices be right, or just one?**

At 11 pm a reader saw 20 posts. They opened post 2 first, post 7 the next morning and post 4 at 7 pm that evening. They didn’t open any of the others within 24 hours.

<!-- widget:feed-case -->

**Did the reader open each post?** Posts 2, 7 and 4 get a 1. The other 17 get a 0. At 8 am, post 4 was still pending. Predict a probability with a sigmoid for each post and score each prediction with binary cross-entropy (BCE). The clicks themselves need not be independent.

If the model predicts 0.1 for every post, those probabilities add up to 2. That’s the expected number of posts opened. Seeing three clicks on this particular screen is perfectly possible.

**Which post did they open first?** Given that the reader opened at least one, only post 2 is correct. A single softmax over the 20 posts divides up that one first click. To cover sessions with no clicks, add a “none” outcome or first predict whether a click happens at all.

Can we still use softmax to predict a click on each post? Yes, if we apply it to **two outcomes for one post**. Let $a$ and $b$ be the scores for no click and click. Divide the numerator and denominator by $e^b$:

$$
P(\text{click})=\frac{e^b}{e^a+e^b}
=\frac{1}{1+e^{-(b-a)}}=\sigma(b-a).
$$

Only the gap matters. Changing `[5, 0]` to `[505, 500]` should give the same probability. But in float32, both $e^{505}$ and $e^{500}$ overflow, leaving us with infinity divided by infinity. [Try the calculation for post 2](hand-write-kit.en.md#softmax-numerics).

| Question | Output layer | Why |
| --- | --- | --- |
| “Which objects are in the image?” | an independent Sigmoid per class + BCE | person, car, and road can appear together; the probabilities need not sum to 1 |
| “What is the image's single main class?” | Softmax + categorical CE | classes compete and the probabilities sum to 1 |
| “Is it the positive class?” | a one-logit Sigmoid, or a Softmax over two logits | in binary classification, a two-class Softmax is equivalent to a Sigmoid of the logit difference |

### Putting the four back into the model {#putting-the-four-back-into-the-model}

```text
LSTM gates                 → Sigmoid: how much passes in each channel
LSTM candidate / RNN state → Tanh: write a signed value
Transformer attention      → row-wise Softmax: allocate attention across keys
LM head                    → vocabulary Softmax: distribution over the next token
Vanilla Transformer FFN    → ReLU; modern models mostly use GELU / SiLU / SwiGLU
```

Sigmoid compresses each input independently, Softmax normalizes a set of scores into probabilities, ReLU sets negative values to zero, and Tanh compresses signed states into $(-1,1)$.
{: .keypoint }

## How does a hidden layer learn features? {#what-a-neural-network-really-adds-learning-phi}

<!-- path:step -->

In the classifier above we chose the input features ourselves. Now let the network transform those inputs before we fit a classifier:

$$\mathbf{h} = \phi(W_1 \mathbf{x} + \mathbf{b}_1), \qquad \hat{y} = \sigma(\mathbf{w}_2^\top \mathbf{h} + b_2)$$

In the café example, $W_1$ had two rows, each containing 1. The biases were 0 and −2, and the activation was ReLU. For a wait in minutes we stopped at a weighted sum. To predict a yes-or-no outcome we add a sigmoid.

More generally, $W_1\in\mathbb R^{m\times n}$ maps $n$ inputs to $m$ units, whose outputs make up $\mathbf h\in\mathbb R^m$. Here $\phi$ is the elementwise activation. The entire hidden layer produces the learned features, and the final step is logistic regression on those features.

**$\phi$ cannot be left out.** Remove it and:

$$W_2(W_1\mathbf{x}) = (W_2 W_1)\mathbf{x} = W'\mathbf{x}$$

With biases, the combined bias is $W_2\mathbf b_1+\mathbf b_2$. The stack still reduces to one affine map. Put a sigmoid at the end and we’re back to logistic regression.

### Backpropagation is the chain rule {#backpropagation-is-the-chain-rule}

Reuse the result above, $\delta_2 \equiv \partial\mathcal{L}/\partial z_2 = \hat y - y$, and push it back one layer:

$$\frac{\partial \mathcal{L}}{\partial \mathbf{w}_2} = \delta_2\, \mathbf{h}, \qquad \frac{\partial \mathcal{L}}{\partial b_2} = \delta_2$$

$$\boldsymbol{\delta}_1 = \underbrace{(\delta_2\, \mathbf{w}_2)}_{\text{error sent back}} \odot \underbrace{\phi'(\mathbf{z}_1)}_{\text{gate of the activation}}, \qquad \frac{\partial \mathcal{L}}{\partial W_1} = \boldsymbol{\delta}_1 \mathbf{x}^\top$$

$\odot$ multiplies matching entries. The ReLU derivative is 1 for positive inputs and 0 for negative inputs. At zero it’s undefined; the code uses 0. For a single coffee, the second unit saw $1-2=-1$, so that receipt contributes zero gradient to the unit’s incoming weight and bias.

Now try the same calculation on a classification problem. Color opposite corners of a square alike and adjacent corners differently. No straight line can separate the colors: each diagonal would have to lie entirely on its own side, but both diagonals share a midpoint.

This is the familiar XOR problem with the labels flipped. Our code calls matching signs 1, the reverse of exclusive OR (XOR). Swapping the labels doesn’t make the points any easier to separate.

**One step by hand.** Take a small network that already separates XOR: 2 hidden units, $W_1$ with rows $(1,1)$ and $(-1,-1)$, $\mathbf b_1=\mathbf 0$, $\mathbf w_2=(1,1)$, $b_2=-1$. Then $z_2=|x_1+x_2|-1$. In [`why_nonlinear.py`](code/why_nonlinear.py) the four blob centres sit at $(\pm1.5,\pm1.5)$ and the same-sign diagonal is the positive class: $(1.5,1.5)$ and $(-1.5,-1.5)$ get $z_2=2$, while $(1.5,-1.5)$ and $(-1.5,1.5)$ get $-1$, so all four centres are classified correctly. Take the centre of the top-right blob, $\mathbf x=(1.5,1.5)$ with $y=1$, and walk it through:

| Step | Computation | Result |
| --- | --- | --- |
| Forward: hidden layer | $\mathbf z_1=W_1\mathbf x+\mathbf b_1$, $\mathbf h=\operatorname{ReLU}(\mathbf z_1)$ | $\mathbf z_1=(3,-3)$, $\mathbf h=(3,0)$ |
| Forward: output | $z_2=\mathbf w_2^\top\mathbf h+b_2$, $\hat y=\sigma(z_2)$ | $z_2=2$, $\hat y=0.881$, loss $-\ln 0.881=0.127$ |
| Backward: output layer | $\delta_2=\hat y-y$, $\partial\mathcal L/\partial\mathbf w_2=\delta_2\mathbf h$ | $\delta_2=-0.119$, $\partial\mathcal L/\partial\mathbf w_2=(-0.358,0)$, $\partial\mathcal L/\partial b_2=-0.119$ |
| Backward: through the ReLU gate | $\boldsymbol\delta_1=(\delta_2\mathbf w_2)\odot\mathbb 1[\mathbf z_1>0]$ | $(-0.119,-0.119)\odot(1,0)=(-0.119,0)$ |
| Backward: first layer | $\partial\mathcal L/\partial W_1=\boldsymbol\delta_1\mathbf x^\top$ | row 1 $(-0.179,-0.179)$, row 2 $(0,0)$; $\partial\mathcal L/\partial\mathbf b_1=(-0.119,0)$ |

Unit 2 has $z=-3$, so its gate is closed: its incoming weights (row 2 of $W_1$ and the second entry of $\mathbf b_1$) get zero gradient, and its outgoing weight $w_{2,2}$ also gets zero because $h_2=0$. This point cannot change unit 2 at all; only unit 1 learns from it. That is the "cut off completely" case from the line above. Feed this one point to the `step` function below (N = 1) and it computes the same gradients as the table.

```python
def init(n_in, n_hidden, seed=0):
    rng = np.random.default_rng(seed)
    return {"W1": rng.normal(0, np.sqrt(2 / n_in), (n_hidden, n_in)),  # He initialization
            "b1": np.zeros(n_hidden),
            "w2": rng.normal(0, np.sqrt(2 / n_hidden), n_hidden),
            "b2": 0.0}

def step(p, X, y, lr=0.05):
    N = len(y)
    z1 = X @ p["W1"].T + p["b1"]        # (N, m)   forward
    h = np.maximum(z1, 0)              # ReLU
    z2 = h @ p["w2"] + p["b2"]         # (N,)
    yhat = sigmoid(z2)

    d2 = (yhat - y) / N                            # (N,)     backward: still that one line
    gw2, gb2 = h.T @ d2, d2.sum()
    d1 = np.outer(d2, p["w2"]) * (z1 > 0)          # (N, m)   through the ReLU gate
    gW1, gb1 = d1.T @ X, d1.sum(0)

    for k, g in (("W1", gW1), ("b1", gb1), ("w2", gw2), ("b2", gb2)):
        p[k] = p[k] - lr * g
    loss = np.mean(np.maximum(z2, 0) - y * z2 + np.log1p(np.exp(-np.abs(z2))))
    return loss, ((z2 > 0) == y).mean()
```

`loss` evaluates ordinary BCE directly from logits using the stable form $\ell(z,y)=\max(z,0)-yz+\log(1+e^{-|z|})$, without adding epsilon to probabilities. It matches the hand derivation above: $\partial\ell/\partial z=\sigma(z)-y$, which gives `d2 = (yhat - y) / N` after averaging over the batch. In PyTorch, use the standard [BCEWithLogitsLoss](https://docs.pytorch.org/docs/2.14/generated/torch.nn.BCEWithLogitsLoss.html). Both the returned loss and accuracy refer to the forward pass before this parameter update.

The full runnable versions are in [`code/why_nonlinear.py`](code/why_nonlinear.py) (PyTorch) and [`code/make_figures.py`](code/make_figures.py) (generates every figure on this page).

## Testing expressive power with XOR {#testing-expressive-power-with-xor}

<!-- path:step -->

We’ve worked with four centers. Now scatter points around each center with Gaussian noise, keeping the labels of opposite corners the same. A single perceptron can’t even separate the four centers.

Three models, same data and same training configuration:

| Model | Params | Accuracy |
| --- | --- | --- |
| A `Linear(2,1)` | 3 | 50.0% |
| B `Linear(2,8) → Linear(8,1)`, **no activation** | 33 | 50.0% |
| C `Linear(2,8) → ReLU → Linear(8,1)` | 33 | 100% |

![three decision boundaries](assets/decision-boundaries.en.svg)

**B and C have the same architecture and the same 33 parameters, except for one ReLU.** B's two weight matrices multiply out to $(1,8)\times(8,2) = (1,2)$, just a single row, identical in form to A. Its decision boundary therefore has the same representational limit as the 3-parameter logistic regression.

The table reports training accuracy for this run. Why 50% when a line can cut off one corner? It depends on what you optimize.

- For the four equally weighted, perfectly symmetric centers, set the logistic regression weights and bias to zero. Every probability is 0.5 and the gradients cancel. Cross-entropy is convex here, so this is a minimum: $\ln 2\approx0.693$. Break ties the same way every time and half the labels are right.
- If we count correct guesses instead, cutting off one corner gets three out of four right, or 75%. No line gets all four. A finite sample with random noise needn’t be perfectly symmetric, so those percentages aren’t guaranteed for every run.

### What the hidden layer does geometrically {#what-the-hidden-layer-does-geometrically}

Pass a square grid in the input space through the hidden layer to see how its coordinates change:

![input space warped into hidden space](assets/hidden-space.en.svg)

(The figure uses the version with 2 hidden units, because only two dimensions can be drawn.) ReLU folds the plane along a crease, and the two classes land on opposite sides of one straight line — **the output layer is still just logistic regression**, only now it lives in this new coordinate system.

<!-- widget:xor -->

## One table: from linear models to the Transformer {#from-linear-models-all-the-way-to-the-transformer}

<!-- path:step -->

| | Feature map $\phi$ | Final step | Boundary shape |
| --- | --- | --- | --- |
| Linear regression | none | $\mathbf{w}^\top\mathbf{x}$ | hyperplane |
| Logistic regression | none | $\sigma(\mathbf{w}^\top\mathbf{x})$ | hyperplane |
| polynomial / kernel | you choose it | linear classifier | a curved surface in input space |
| MLP | learned | linear classifier | same as above, but $\phi$ is learned |
| CNN | learned; convolutions share weights, which makes them translation-equivariant | linear classifier | same as above |
| Transformer | learned, $N$ layers of attention + FFN | linear classifier | same as above |

## The Transformer's last layer is a linear classifier too {#connecting-to-the-transformer}

<!-- path:step -->

$$\mathbf{h} = \text{TransformerBlocks}\big(\text{Embed}(\mathbf{x})\big), \qquad \text{logits} = W_{\text{head}}\, \mathbf{h}$$

$$p(\text{token}_i) = \text{softmax}(\text{logits})_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

For an order suggestion, “lattes” and “coffees” each get a score, as does every other entry in the vocabulary. With two classes, softmax reduces to sigmoid applied to the difference between the scores. With a full vocabulary and cross-entropy, the derivative for each score is still the predicted probability minus its target:

$$\frac{\partial \mathcal{L}}{\partial z_i} = p_i - y_i$$

<details markdown="1">
<summary>Why do we subtract 1 only for the correct word?</summary>

Call the word on the receipt $c$. There’s just one correct answer here, so $y_c=1$ and every other target is zero. Substitute softmax into the cross-entropy for this one prediction:

$$
\begin{aligned}
\mathcal L&=-\ln p_c\\
          &=-z_c+\ln\sum_j e^{z_j}.
\end{aligned}
$$

Changing any score $z_i$ affects the second term. By the chain rule, its derivative is $e^{z_i}/\sum_j e^{z_j}=p_i$. The first term, $-z_c$, changes only when we adjust the correct word’s score. Then its derivative is $-1$. Add the two contributions and we get $p_c-1$ for the correct word and $p_i$ for each alternative.

</details>

<!-- path:result -->

If the receipt says “lattes” and the model gave that word a probability of 0.50, the gradient for its score is $0.50-1=-0.50$.

We’ll use that number in [one training step](deep-dives/training-step.en.md). The final `lm_head` scores each vocabulary item using the features the earlier layers built from the context.

## Are they all function approximators in the end? {#are-they-all-function-approximators-in-the-end}

<!-- path:optional -->

In the broad sense, yes. Every supervised model searches a parameterized function family for a function $f_\theta$ that approximates the unknown true mapping $f^*$, or the true conditional distribution $p^*$:

$$
\theta^*=\arg\min_\theta \frac{1}{N}\sum_{i=1}^{N}\ell\big(f_\theta(x_i),y_i\big).
$$

What is most easily confused here: **“the whole model is an approximator” does not mean “the whole model is a linear approximator.”**

| Name | Form | Where exactly is it linear? |
| --- | --- | --- |
| Linear approximator | $\hat f(x)=\mathbf{w}^\top\mathbf{x}+b$ | affine in the input, linear in the weights and bias |
| Linear approximator over a fixed basis | $\hat f(x)=\sum_j w_j\phi_j(x)$ | linear in $w_j$; may be nonlinear in the raw input |
| Neural function approximator | $f_\theta(x)=W_L\phi(\cdots\phi(W_1x))$ | the last layer is often a linear readout, but the whole map is usually nonlinear |
| Language model | $p_\theta(x_t\mid x_{<t})$ | approximates a next-token conditional distribution, not a function with one fixed answer |

So polynomial regression is an instructive case: after adding $x^2$, it is no longer linear in $x$, but it is still **linear in parameters**. A neural network goes one step further and learns the basis / feature map $\phi$ from data as well.

<details class="interview" markdown="1">
<summary>What does the universal approximation theorem actually guarantee?</summary>

With a suitable nonlinear activation and a wide enough network, on a compact set $K$, for any continuous target function $f^*$ and any $\varepsilon>0$, there **exists** a set of parameters such that

$$
\sup_{x\in K}\left|f_\theta(x)-f^*(x)\right|<\varepsilon.
$$

This shows that the network's function family has enough **expressivity**, but it does not guarantee that:

- gradient descent will find those parameters;
- finite training data is enough to pin down the right function;
- the required network is small enough and cheap enough to train;
- the model still extrapolates correctly out of distribution;
- a low training loss implies good generalization.

“Universal approximator” is therefore an **existence result**, not a quality certificate saying “this model will learn well.”

</details>

The same holds for a Transformer: the final <code>lm_head</code> is linear, but

$$
x_{<t}\longmapsto \mathbf{h}_t\longmapsto
\operatorname{softmax}(W_{\text{head}}\mathbf{h}_t)
$$

this complete map contains attention, Softmax, MLP activations, and many composed layers, so the whole is a highly nonlinear conditional-distribution approximator. What really decides whether it is useful is not only “can it approximate”, but also **inductive bias, data, objective, optimization, and evaluation**.

## Representing, learning, and generalizing are different

<!-- path:optional -->

Our café model had one bend at two cups. If we add more of those units, how closely can we trace a curve?

Approximate $f(x)=x^2$ with line segments. The endpoint interpolant on $[a,b]$ is $s(x)=(a+b)x-ab$, giving

$$s(x)-x^2=(x-a)(b-x)\leq (b-a)^2/4.$$

With $M$ equal segments on $[0,1]$, the maximum error is $1/(4M^2)$: 0.015625 for four segments and 0.0025 for ten. A piecewise-linear function can also be written as an initial line plus slope changes:

$$s(x)=b_0+a_0x+\sum_j c_j\operatorname{ReLU}(x-t_j).$$

Here $t_j$ are breakpoints and $c_j$ slope increments. This constructs a ReLU representation, **not a proof that training will find it**.

```python
def square_interpolant(value, segments):
    if type(segments) is not int or segments < 1 or not 0 <= value <= 1:
        raise ValueError("Expected x in [0, 1] and a positive segment count")
    index = min(int(value * segments), segments - 1)
    left, right = index / segments, (index + 1) / segments
    return (left + right) * value - left * right

for segments in (4, 10):
    errors = [
        square_interpolant((index + 0.5) / segments, segments)
        - ((index + 0.5) / segments) ** 2
        for index in range(segments)
    ]
    assert abs(max(errors) - 1 / (4 * segments ** 2)) < 1e-12
```

Now consider data sufficiency: with observations only at $x=0,1$, both $x^2$ and $x^2+10x(1-x)$ fit perfectly but disagree in between. Zero training error cannot distinguish them. More data, prior knowledge, or constraints are needed, not just a larger network.

Empirical risk minimization selects parameters using samples; it does not establish the true relationship. With noisy labels, the population squared-loss optimum is $\mathbb E[Y\mid X=x]$ under suitable conditions, not perfect prediction of every random fluctuation.

## When should a simpler method come first?

<!-- path:optional -->

| Setting | Baseline worth comparing | Main checks |
| --- | --- | --- |
| Few features, near-linear relationships, limited data | Regularized linear / logistic regression | Scaling, calibration, interpretation |
| Structured tables with nonlinear interactions | Trees and boosting | Categories, missing values, temporal transfer |
| Useful similarity and manageable sample count | Kernel methods | Regularization, kernel, computation |
| Text, images, transferable representations | Neural networks / pretrained representations | Data, transfer, compute |

These are comparisons to try, not fixed rules by data type. Use the same splits, comparable tuning budgets, and preprocessing fitted only on training data. Shuffling a time series does not establish future generalization; repeated observations of one person may require grouped splits. The conclusion should be “better under these data and constraints,” not “a more expressive family must win.”

## Self-check {#self-check}

<div class="taste-check">
  <strong>Without looking at the tables above, try to answer:</strong>
  <ol>
    <li>Why do many linear layers with no activation in between still amount to a single linear layer? <span class="qa-given">Given: Use $n$ rows of $d$ features. The weight matrices are $d\times h$ and $h\times k$, both layers have biases, and inputs multiply weights on the right. Give the equivalent weights and bias.</span></li>
    <li>Does sigmoid + cross-entropy really improve expressive power, or optimization behavior?</li>
    <li>How would you use the XOR figures to demonstrate the statement “the hidden layer learns a new coordinate system”?</li>
    <li>Why does multi-label classification use Sigmoid, while mutually exclusive multiclass classification uses Softmax?</li>
    <li>Why do LSTM gates use Sigmoid, while the candidate memory uses Tanh?</li>
    <li>Why is <code>lm_head</code> a linear readout, while the whole Transformer is not a linear approximator?</li>
    <li>What does the universal approximation theorem guarantee, and what does it not guarantee?</li>
  </ol>
</div>

## Where to read next {#where-to-read-next}

- [The Transformer architecture](transformer.en.md) — what that $\phi$ concretely looks like
- [Post-Training](../05-post-training/README.en.md) — how you keep changing it after training is done
- [Representation and memory](../02-memory/README.en.md) — what should be kept in $\mathbf{h}$

## Quick learning: from linear readout to learned feature map {#quick-learning-from-linear-readout-to-learned-feature-map}

<details class="interview" markdown="1">
<summary>The main idea and a reference answer</summary>

**Quick memory**: a linear model draws a hyperplane in a given feature space. A neural network uses nonlinear layers to learn new coordinates $\phi_\theta(x)$, and a linear head reads the result out.

**Reference answer**

> Stacked linear layers without activations can still be merged into one matrix. With nonlinearities such as ReLU, the network can learn a piecewise nonlinear feature map that makes a complex boundary in the original space linearly separable in hidden space. A linear final layer does not make the whole model linear.

If asked about universal approximation, go back to [the section above](#are-they-all-function-approximators-in-the-end): it is an existence result, not a promise that training will find or generalize the function.

</details>

## Reference papers {#reference-papers}

- [Learning representations by back-propagating errors](https://www.nature.com/articles/323533a0) — Rumelhart, Hinton & Williams, 1986
- [Multilayer feedforward networks are universal approximators](https://www.sciencedirect.com/science/article/abs/pii/0893608089900208) — Hornik et al., 1989
- [Delving Deep into Rectifiers](https://arxiv.org/abs/1502.01852) — He initialization and ReLU
