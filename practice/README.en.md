# Engineering practice

<span id="industry-practice"></span><span id="beyond-the-architecture-diagram"></span><span id="want-to-try-a-design-yourself"></span>

[中文](README.md) · **English**

<p class="area-lead" data-area-home>These pages start from concrete projects: how data, models, services, and evaluation fit together into one system, and why it is designed that way. Read the explanations first; build when you have time.</p>

## What are you trying to do? {#what-are-you-trying-to-do}

<div class="area-start">
<section><p class="area-start-label">Your first project</p><h3><a href="web-lab/README.en.md">Build something small</a></h3><p>Follow a note edit into a published page, then connect a browser, an API and a database. Some Python is enough; no GPU.</p><p class="area-start-links"><a href="web-lab/README.en.md">Start the project</a></p></section>
<section><p class="area-start-label">See the whole system</p><h3><a href="ml-system/README.en.md">An ML system end to end</a></h3><p>Content updates, training and live requests run on three timelines. Follow each one and what it hands to the next.</p><p class="area-start-links"><a href="ml-system/README.en.md">From data to users</a><a href="../14-production-ml-and-recs/README.en.md">Production ML</a><a href="../15-ai-infrastructure-and-distributed-systems/README.en.md">AI Infra</a></p></section>
<section><p class="area-start-label">Design one yourself</p><h3><a href="../learn/system-design/README.en.md">System design</a></h3><p>Write the requirements and budgets, sketch a design, then change one condition and see what has to move.</p><p class="area-start-links"><a href="../learn/system-design/feed.en.md">Feed</a><a href="../learn/system-design/rag.en.md">RAG assistant</a><a href="../learn/system-design/memory.en.md">Memory</a></p></section>
</div>

For a connected sequence across these areas, see the [systems learning routes](learning-routes.en.md) or the [project route](../learn/choose-your-path.en.md#projects).

<span id="start-with-recommendation-systems"></span><span id="recommendation-follow-one-feed-refresh"></span><span id="rag-from-finding-documents-to-answering-correctly"></span><span id="post-training-check-what-the-model-is-learning"></span>

## Follow a project {#follow-a-project}

Each project is a track of stops in reading order. The top of every page says which stop it is, what to read first, and what comes next. The recommender series draws on public code; the others start from small teaching implementations.

<!-- widget:track-map-projects -->

<span id="system-design"></span>

## The system around the model {#the-system-around-the-model}

What surrounds a trained model once people use it: data and requests, capacity and failures, the runtime underneath, and designs you can defend. Propose a design yourself first, then compare it with how the projects handle it.

<!-- widget:track-map-systems -->

## Start from a symptom {#pick-a-question}

Something went wrong and you want to know where to look.

<ul class="symptoms">
<li><span class="symptom">Offline gains do not improve online results</span><span class="symptom-start"><a href="../14-production-ml-and-recs/README.en.md">Production ML &amp; recommendation</a><small>Candidate funnels, feature availability, negative sampling, experiment slices</small></span></li>
<li><span class="symptom">More traffic makes serving and training unreliable</span><span class="symptom-start"><a href="../15-ai-infrastructure-and-distributed-systems/README.en.md">AI Infra &amp; distributed systems</a><small>Request stack, KV budgets, queues, scaling, training normalization and recovery</small></span></li>
<li><span class="symptom">You know models but not the product around them</span><span class="symptom-start"><a href="ml-system/README.en.md">An ML system end to end</a><small>Three timelines, data and service contracts, acceptance, and ownership</small></span></li>
<li><span class="symptom">GPUs, distributed training and RL frameworks: how do they connect?</span><span class="symptom-start"><a href="../06-systems/mlsys-llmsys-map.en.md#learning-route">ML / LLM runtime</a><small>CPU/GPU execution, Megatron, clusters, and async RL; no GPU rental needed to start</small></span></li>
<li><span class="symptom">Concepts versus open-source code, slow runs and training failures</span><span class="symptom-start"><a href="runtime-reading/README.en.md">Source walkthroughs</a><small>Prefill/decode, vLLM/SGLang scheduling, NeMo RL updates, and training stability</small></span></li>
<li><span class="symptom">You have written code but never connected a page, a server and automated checks</span><span class="symptom-start"><a href="web-lab/README.en.md">Build something small</a><small>Static hosting, CI/CD, requests, persistence, and useful errors</small></span></li>
<li><span class="symptom">You have requirements but no starting design</span><span class="symptom-start"><a href="../learn/system-design/README.en.md">System design</a><small>Goals and constraints, then components, cost, and failure handling</small></span></li>
<li><span class="symptom">Useful content was not recommended</span><span class="symptom-start"><a href="recommender-systems/README.en.md">Inside recommender systems</a><small>Missing retrieval, filtering, or a low rank</small></span></li>
<li><span class="symptom">Documents were retrieved, but the answer is wrong</span><span class="symptom-start"><a href="rag/README.en.md">A RAG knowledge assistant</a><small>Whether evidence was current, reached the model, and was used correctly</small></span></li>
<li><span class="symptom">Loss fell, but task performance did not improve</span><span class="symptom-start"><a href="post-training/README.en.md">Post-training experiments</a><small>A mismatched training objective or gaps in evaluation</small></span></li>
</ul>

Recommendation, RAG, and post-training all involve data, cost, and evaluation, but the checks differ. No click doesn't necessarily mean dislike in recommendation; missing evidence prevents a knowledge assistant from confidently supporting an answer. Keep those differences in mind as you read.

## Run the small examples {#run-the-small-examples}

Once a model is trained, other people need to use it reliably. [A request through the service](../06-systems/llm-serving.en.md) connects inference mechanics to system design: queueing, long-prompt chunks, cancellation, and the choice between replicas and model partitioning.

From the repository root, without a GPU or API key:

```bash
python3 practice/rag/code/evidence_pipeline.py
python3 practice/post-training/code/experiment_checks.py
python3 practice/post-training/code/training_contracts.py
```

These programs check the rules and calculations in the small examples; they are not reports of full-model training or deployment. For underlying ideas, return to [Foundations](../learn/README.en.md). For individual functions, ML questions, or algorithms, use [Interview preparation](../interview/README.en.md).

## Join us! {#join-us}

Share where you got stuck, what you tried, and how you found the cause. An experiment that didn't work as expected can still help someone else. See the [contribution guide](../CONTRIBUTING.md) for how to join in.

This section uses public code, papers, and synthetic data. Public-project behavior, original teaching designs, and actual measurements are distinguished; internal company projects and private datasets stay out.
