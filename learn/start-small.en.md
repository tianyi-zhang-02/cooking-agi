# Your first ML model

[中文](start-small.md) · **English**

A café just filled two orders. One coffee took 2 minutes. Two coffees took 4 minutes. You order three and there’s no line. **How long do you think you’ll wait?**

Write down your guess and leave it there. All you need for this exercise is basic arithmetic. At the end we’ll turn over the third receipt and see whose guess was closer, yours or the model’s.

## What do you know when the order comes in? {#starting-point}

The café wants to show an estimated wait as soon as you order. A receipt lists the number of cups, the order time and the pickup time. **Which one is missing when you have to make the estimate?**

<details markdown="1">
<summary>Turn a receipt into a question and an answer</summary>

You know how many cups were ordered and when. Only after pickup can you subtract the order time from the pickup time to find the actual wait.

For now, use only the cup count to make a guess. The first receipt asks, “How long for one coffee?” The answer is 2 minutes. In machine learning (ML), each receipt is a **sample**, the cup count is the **input**, and the actual wait in minutes is the **target**.

Old receipts come with answers, so we can practice on them. For a new order we have to guess first. Giving the model the pickup time would make old orders easy, but we wouldn’t have that information when we needed it.

</details>

**Your turn:** For a food delivery estimate, you have the distance from the restaurant and the time the courier actually arrived. Which could you use at checkout? Once you can explain why, move on.

## Give the machine a rule {#first-two}

You may already be thinking “two minutes per cup.” Suppose the machine doesn’t know that number yet. Give it this rule:

**Estimated wait = estimated minutes per cup × number of cups.**

Start at 1 minute per cup. What will the machine predict for the first two orders? What about the third?

<details markdown="1">
<summary>Why are there two ones in the first calculation?</summary>

For the first order, 1 minute per cup × 1 cup = 1 minute. We chose the first 1. The customer chose the second. For the next order, only the cup count changes, so the estimate is 2 minutes. The third order gets a 3-minute estimate.

That rule is a tiny **model**. The number we can adjust, minutes per cup, is a **parameter**. Here we call it a **weight**. The estimated wait that comes out is the **prediction**.

If the estimates are consistently low, we can allow more time per cup. We can’t change the customer’s order from two coffees to three.

</details>

**Try again:** At 1.5 minutes per cup, how long would two coffees take? Before comparing estimates, name the number you changed and the two actual waits that stayed the same.

## Which guess was closer? {#prediction}

At 1 minute per cup, we underestimated the first wait by 1 minute and the second by 2. How could we give those two predictions a single score? One way is to multiply each error by itself, then average the results.

Try the same calculation at **1.5 minutes per cup. Do you expect a bigger or a smaller score?**

<details markdown="1">
<summary>Work through both receipts</summary>

Our inputs are `[1,2]` and our targets are `[2,4]`. Start with `weight = 1`. The waits are in minutes. For the last column, subtract the actual wait from the prediction and square the difference.

<div class="compact-table" markdown="1">

| Cups | Actual | Guess | Error² |
| --- | --- | --- | --- |
| 1 | 2 | 1 | 1 |
| 2 | 4 | 2 | 4 |

</div>

The average is `(1+4)/2 = 2.5`. At 1.5 minutes per cup, we predict 1.5 and 3 minutes. We’re short by 0.5 and 1 minute. The new score is `(0.25+1)/2 = 0.625`, a quarter of the original.

A score that measures how far off our predictions are is called a **loss**. We chose **mean squared error (MSE)**. Lower is better. Its units are minutes squared, so 0.625 doesn’t mean customers waited an extra 0.625 minutes on average.

Why square the errors? If one estimate runs a minute high and another a minute low, the signed errors average to zero even though both guesses are wrong. Squaring prevents cancellation and gives big misses more weight. We could also average the absolute errors. For a different question, like whether someone will cancel, we might use cross-entropy instead.

</details>

**Before you check:** At 2.5 minutes per cup both estimates run high. Does the loss change compared with guessing too low at 1.5? [Try the question and come back](self-check.en.md#practice-note-54e36c13d925cb95).

## Which way should the weight move? {#next-four}

With two receipts, it’s easy to see that 2 minutes per cup fits both. With thousands of orders and varying wait times, the answer might be much less obvious.

Go back to 1 minute per cup. **Nudge it up to 1.01.** Did both predictions get closer to the actual waits? You can tell which way to go without doing the decimal arithmetic.

<details markdown="1">
<summary>From a small nudge to a gradient</summary>

Our estimates go from 1 and 2 to 1.01 and 2.02. Both are still too low, but a little closer. Square the new errors and average them. The loss drops from 2.5 to **2.45025**.

Imagine a graph with minutes per cup on the horizontal axis and loss on the vertical axis. Near 1, the curve slopes down to the right. With one parameter, the **gradient** is the slope at the current point. A negative slope means a small increase in the weight will bring the loss down.

Curious where that slope comes from? Call the weight `w`. The squared errors are `(w − 2)²` and `(2w − 4)²`. Differentiating each gives twice the signed error times the cup count. Why multiply by the count? Adding 0.01 minute per cup changes the estimate for two cups by 0.02 minute.

- First order: 2 × (1 − 2) × 1 = −2.
- Second order: 2 × (2 − 4) × 2 = −8.
- Average them for a gradient of **−5**. Our small nudge gives a close estimate: (2.45025 − 2.5) ÷ 0.01 = −4.975.

</details>

**Reverse the problem:** Start at 2.5 minutes per cup. Both estimates are high. Which way should you move now? If you can explain it using the receipts, the calculus can wait.

## How far should it move? {#update}

At 1 minute per cup, the gradient is −5. Let the machine make one change. Compare **adding half a minute per cup with adding five minutes per cup**. Which would give customers a better estimate?

<details markdown="1">
<summary>How can a step in the right direction make things worse?</summary>

The **learning rate** controls the size of the step. The rule is “new weight = old weight − learning rate × gradient.” Subtracting a negative number means adding.

- Learning rate 0.1: `1 − 0.1 × (−5) = 1.5`. That’s the weight we tried earlier. The loss falls to 0.625.
- Learning rate 1: starting from the same place gives `weight=6`. We predict 6 and 12 minutes, overshooting by 4 and 8. The loss jumps to (16 + 64) ÷ 2 = **40**.

That’s one step of **gradient descent**. To keep training, use the new weight to make fresh predictions, find the errors and recompute the gradient. Don’t keep using −5. At 1.5, the gradient is already −2.5. With the learning rate still at 0.1, the next weight is 1.75.

</details>

**Check your intuition:** [Change the learning rate](../README.md#first-calculation) and watch the curve. Once you can explain why both steps go right but only one goes downhill, turn over the third receipt.

## How close was the third prediction? {#next-six}

Treat the first two orders as our **training set**. At 1.5 minutes per cup, three cups should take 4.5 minutes. At 2 minutes per cup, the estimate is 6 minutes and the loss on the first two receipts is zero.

**Pick the estimate you trust more.** Keep your original guess handy.

<details markdown="1">
<summary>Turn over the third receipt</summary>

Three coffees took **5 minutes**. The barista can make two at once, so three don’t necessarily take three times as long as one.

At 1.5 minutes per cup we were half a minute short. At 2 we were a full minute over. The model that got both practice orders exactly right missed by more this time. How far was your guess from 5 minutes?

Performance on new orders is called **generalization**. One new receipt isn’t enough to pick a winner. Set aside more orders for validation and compare errors on small and large orders separately. If you use those results to choose a weight, save an untouched set of orders for a final test.

Maybe a latte takes longer than a drip coffee. To use that difference, record the drink type when the order comes in. Information like this that helps make a prediction is a **feature**. The actual wait is still the answer we want to predict.

</details>

**Close the answers and try this:** You’re estimating food delivery times. What information would you record, what result would tell you how close you were, and which orders would you test on? If you can explain all three, you’re ready to move on.

### Where to pick up next time {#keep-going}

Open the first section below to try the code, or start the next note to [find out why the third cup added just one minute](../00-foundations/from-linear-to-neural.en.md).

You can also [follow one receipt through five short exercises](../00-foundations/from-linear-to-neural.en.md#coffee-receipt). Start by adjusting a wait time, then see how a model completes “two iced” with “lattes.” Use the link at the bottom right of the receipt to keep going, or scroll down for the math.

<div markdown="1">

<details markdown="1">
<summary>Check the first two orders in Python</summary>

Run these two blocks in order. No extra libraries needed. Find the cup counts (`inputs`), actual waits (`targets`), minutes per cup (`weight`) and predictions in the code. The first block prints 2.5.

```python
def predict(values, weight):
    return [weight * value for value in values]


def mean_squared_error(predictions, targets):
    if len(predictions) != len(targets) or not targets:
        raise ValueError("Need equally sized, nonempty inputs")
    errors = [(prediction - target) ** 2
              for prediction, target in zip(predictions, targets)]
    return sum(errors) / len(errors)


inputs = [1.0, 2.0]
targets = [2.0, 4.0]
print(mean_squared_error(predict(inputs, 1.0), targets))
```

The second uses the same data and functions, updates the weight once from 1 and prints `1.5 0.625`.

```python
weight = 1.0
gradient = sum(2 * (weight * value - target) * value
               for value, target in zip(inputs, targets)) / len(inputs)
weight -= 0.1 * gradient
print(weight, mean_squared_error(predict(inputs, weight), targets))
```

If functions, lists and dictionaries are new to you, count how many orders there were for each cup count. Try an empty list too. If you know loops, repeat the gradient calculation, update and print ten times. Recompute the gradient each time. What number do you expect the weight to approach?

</details>

<details class="practice-times" markdown="1">
<summary>Want more practice? Split these exercises across a few sessions</summary>

These estimates count hands-on time. Skip anything you already know.

**Predictions and loss (90 minutes)**

<div class="compact-table" markdown="1">

| Time | Exercise |
| --- | --- |
| 15 minutes | Identify inputs and targets on a receipt. |
| 25 minutes | Write a function using a dictionary to count orders by cup count. Try empty input too. |
| 40 minutes | Work through [predictions and loss](#prediction) by hand, then check with code. |
| 10 minutes | Write down one question to return to next time. |

</div>

**Updating a weight (3 more hours)**

<div class="compact-table" markdown="1">

| Time | Exercise |
| --- | --- |
| 60 minutes | Connect [this update](#update) to [linear models](../00-foundations/from-linear-to-neural.en.md). Compare learning rates. |
| 45 minutes | Explore [tensors and shapes](../00-foundations/pytorch/README.en.md). Which dimension counts orders? Which counts features per order? |
| 45 minutes | Split orders into training and validation sets. Change one receipt and compare the losses. |
| 30 minutes | Rewrite the first function you struggled with, without looking. |

</div>

**Larger models and systems (5 more hours)**

<div class="compact-table" markdown="1">

| Time | Exercise |
| --- | --- |
| 90 minutes | Multiply two matrices by hand or follow a small neural network (MLP) forward. Label the input and output shapes of each layer. |
| 60 minutes | Follow a sentence through [tokenization](../00-foundations/core/tokenization.en.md) and [attention](../00-foundations/transformer-lab.en.md). |
| 60 minutes | Trace two function calls, reproduce a bug and explain your fix. |
| 45 minutes | Follow one prediction through [an ML system](../14-production-ml-and-recs/ml-system/README.en.md). Separate data, training, serving and evaluation. |
| 45 minutes | Explain the café example to a friend and note what was hard to explain. |

</div>

</details>

<!-- widget:starter-notes -->

</div>

Or [choose a learning track](README.en.md#tracks) that interests you.
