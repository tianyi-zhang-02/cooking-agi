# Evaluation

[中文](evaluation.md) · **English**

**Start with three questions you’ll face on your first evaluation.**

1. [What counts as success?](../07-evaluation/README.en.md) An assistant says it booked the hotel, but the reservation has the wrong date. What can you check in the reply, and what do you need the booking record for?
2. [How does a wrong answer earn a higher score?](../07-evaluation/text-metrics.en.md#same-departure) Score three answers about the same bus departure by hand. BLEU, ROUGE and word error rate each count something different.
3. [The new model got four more questions right. Would you switch?](../07-evaluation/benchmark-protocols.en.md) Test both models on the same questions. Which mistakes did the new model fix, and which answers did it get wrong for the first time?

Once you have results, follow the question they raise. If the average improved but some users are worse off, [compare groups](../07-evaluation/metric-robustness.en.md#population-mix). If you want a model to grade the answers, [check its judgments against human ratings](../07-evaluation/llm-as-a-judge/calibration.en.md) first.

<!-- widget:topic-index -->
