# Writing clear notes that are easy to revisit

[中文](EDITORIAL.md) · **English** · [Back to home](README.md)

> Reading time: ~5 minutes · Last reviewed: 2026-10

## Core principle

Start with the reader's question, then introduce the concepts needed to answer it. Pick a concrete part of this chain:

```text
user goals
→ data, memory, search, and tools
→ LLM / multimodal policy
→ training, serving, and runtime
→ evaluation, feedback, and continual improvement
```

Older methods belong when they explain later designs. We don't need a paper-by-year chronology, but we shouldn't skip foundations just to appear current.

## What belongs in the main path

- current LLM and multimodal behavior and systems mechanisms;
- agent memory, search, retrieval, tools, and state;
- SFT, preference learning, RL, distillation, and model updating;
- evaluation, LLM judges, human feedback, and online outcomes;
- training infrastructure, inference, GPUs, data, and observability;
- personal AI, longitudinal interaction, control, privacy, and model experience;
- modern hands-on projects that verify these concepts.

## What does not receive standalone coverage

- catalog-style introductions to traditional classifiers, CNNs, RNNs, or SVMs;
- paper histories ordered only by year and disconnected from current decisions;
- deprecated framework API tutorials;
- performance claims without versions, hardware, and workloads;
- lists of terms without system relationships or verification methods;
- background added for completeness that changes neither understanding nor practice.

Exception: historical mechanisms remain when they are still active. Stable softmax, embedding retrieval, SIMD versus SIMT, quadratic attention intermediates, and exposure bias all directly affect modern systems.

## Answer one question at a time

An overview can be short; a lesson should not stop at an outline. Do not remove reasoning or assumptions to meet a five-minute reading target, or add repetitive definitions just to make a page longer.

Build each lesson around a question the reader should be able to work through afterward:

- Start with a concrete situation and name the prerequisites.
- Carry one small example through the mechanism. Explain the symbols, calculate a result, and change an assumption.
- Give readers something they can check: a calculation, runnable code, or an interactive experiment. A diagram is not a substitute for an explanation.
- Compare at least one reasonable alternative: what does each save, sacrifice, and fail to handle?
- Separate established results, teaching assumptions, and untested designs, with links to the relevant original sources.

Order the material by how understanding develops, not by labels for beginners and experts. Someone looking for intuition can read the example and diagram; someone exploring the mechanism can follow the derivation; someone building it can find code and experimental conditions. A few in-page links can locate these parts. Do not add rows of proficiency badges or hide essential reasoning inside collapsed panels.

Place examples where a reader is likely to get stuck, rather than inventing a story for every paragraph. For candidate softmax, ask what happens when a fourth equally scored candidate joins three others. Seeing the probability fall from $1/3$ to $1/4$ makes dependence on the comparison pool tangible before the formula. Change one important condition at a time and keep the numbers checkable. A constructed example explains a mechanism; it does not establish model performance.

Review with three questions: without the derivation, can readers explain the problem being solved? If they continue, can they see why the result holds and where it fails? If they want to build it, can they find an implementation and checks? Stopping early should still be useful, without making the rest of the article shallow.

Emphasis has three levels. Section headings state a finding or a question. Each section has at most one key point, the sentence a reader should keep after closing the page: give it its own paragraph and put `{: .keypoint }` on the next line. Bold marks a term worth remembering where it first appears. Do not add prefixes such as “One-line memory aid:”, coloured text or callout boxes for emphasis. Reading only the headings and key points should tell someone what the note covers.

Split long topics by question, not word count. Guides explain the reading order; lessons develop the subject. Reuse examples and terminology across adjacent notes instead of introducing the whole system again. Section landing pages do not need to follow a technical-lesson template.

Section introductions should explain what is here and where to start. Name interface actions directly, such as “Schedule” or “Notes and backups,” rather than using slogans. Keep usage instructions, contribution procedures, and release plans in their own places; do not repeat pacing reassurances at every entry point. Remove redundant guidance, not technical assumptions or reasoning. Chinese sentences and headings need not follow the length or phrasing of their English counterparts.

## Keep practice close to the explanation

Where practice helps, place it beside the relevant explanation: calculate a small example, change a line of code, or test whether a conclusion survives a different assumption. Not every note needs exercises, and pages do not get an automatic deck of cards, mastery scores, or check-in controls.

Short routes use **focused learning hours**, not calendar-day countdowns. A 2 / 6 / 12-hour budget guides the scope; readers can spread it across sessions or choose only one item. It is not a promise of interview readiness. A starter route adds prerequisite explanations; a review route lets readers skip familiar material. Choose by current knowledge, not years of employment or a proficiency ranking. Give each session a concrete exercise and a place to resume, without daily streaks, catch-up debt, or falling-behind warnings.

Explain the assumptions and reasoning in a worked answer. For open questions, offer decision criteria rather than a single supposedly correct answer. Point out a specific misconception instead of saying “watch the details.”

Prefer small synthetic examples. Real measurements require public sources and experimental conditions. Review correctness, bilingual equivalence, and useful links.

Write Chinese as a clear spoken explanation, not a word-for-word translation. Keep familiar names such as Transformer, SFT, and LLM. The glossary adds English at every occurrence of a recognized Chinese term in prose and tables, so readers can start anywhere. Do not duplicate an English explanation already present at that occurrence. Preserve heading, control, and diagram layouts; do not insert annotations into code, formulas, or links. Prefer concrete inputs, outputs, and actions to abstract jargon or unnecessary language switching.

An introduction does not need every conclusion at once, and a whole abstract rarely needs bold type. Establish the question, then explain it in manageable steps. Keep useful examples and necessary assumptions when shortening prose. Avoid repeated verdicts such as “the real key,” but do not mechanically remove contrasts that clarify a technical distinction. Forced slang is no substitute for a clear explanation.

Read the English independently. Do not carry over Chinese word order, metaphors, or long chains of clauses. Use “memory estimate” when estimating memory, rather than calling every calculation a “ledger”; describe specific input requirements rather than calling them all “contracts.” Sentence boundaries can differ between languages; examples, assumptions, and conclusions should agree.

## Putting code in a note

Code blocks stay ordinary Markdown and read normally on GitHub. On the site, blocks of 8 lines or more get line numbers, and a long line wraps to continue after its own indentation; copying still gives the exact code.

- When one thing has several implementations (by hand, with a library, through a fused kernel), write each as an adjacent `<details class="code-drop" markdown="1">`, with the name in `<b>` inside `<summary>` followed by one sentence. The site shows them as one set of tabs.
- For versions built step by step (for example MHA → causal → GQA → MLA), add `code-step` to each details. The site compares each step's first block with the step before and highlights the changed lines; renaming the function or rewording a trailing comment is not a change. Each step should say how it is checked against the one before.
- Lines that are off the main path, such as input checks, can be folded; when the text lists "the places it goes wrong", numbers can be pinned to the matching lines. Put `<!-- code fold="5-15: what these lines do" mark="16:4 26:2,3" -->` on the line before the code block (GitHub hides it); line numbers count within the block. A wrong line number or a misplaced comment fails the build.

Code in a note should come from a script in the repository that runs, with a test that keeps the two in sync, as `learn/ml-exercises/attention-ladder.en.md` does with `00-foundations/code/attention_ladder.py`.

## Marking a long note's main path

A long note can mark its main path in the Markdown. The markers are HTML comments: GitHub hides them, and the site acts on them.

- Put `<!-- path:step -->` on the line under the `##` heading of each section on the main path. The site numbers those sections (Step 1 / 6), draws the path at the top of the note, and shows a slim progress bar while the reader is in the text. Mark at least two. If you reword a heading, give it its old `{#id}` so existing links still land.
- Mark a section the reader can skip for now with `<!-- path:optional -->`. The site folds it into a card with its reading time; the ones after the main path come after "Main path done". Fold only what is truly optional, such as comparisons, implementation details and common questions, never a key explanation.
- Put `<!-- path:result -->` on the line before a paragraph that states a worked result, and `<!-- path:turn -->` before a question for the reader; a `<details>` right after the question goes behind a button labelled with its own `<summary>`. A result box holds a number or conclusion the reader can check. It does not replace the key point, and it is not for emphasising an ordinary sentence.
- Consecutive numbered subheadings in a section (`### 1.`, `### 2.`) are drawn as a vertical stepper.

Mark both languages in the same places. A misplaced marker fails the build. A note with quick and lab views (only the KV cache note so far) keeps its full text hidden at first, so it carries no markers; nor do the home page's 6-step practice routes, which are already numbered steps.

## Bilingual reading contract

Preferred reading language and familiar terminology are separate choices. Some readers use only Chinese, some learned the subject in English but enjoy Chinese explanations, and others read only English. Do not infer a preference from nationality, education, or browser language.

- **Chinese must stand on its own.** Explain what a concept does in Chinese before supplying its English name. Keep standard names such as Transformer and SFT, but explain essential acronyms at first use. Readers should not need to look up English just to continue.
- **Bilingual readers choose freely.** Switch directly between the Chinese and English versions of the same article. Show English alongside every occurrence of key terms in Chinese prose, without requiring a hover or a return to the first mention. Keep the explanations natural; a list of terms is not an explanation.
- **English is not an appendix.** Preserve the derivations, examples, code, diagrams, interaction instructions, review questions, and caveats. Navigation, controls, and accessibility labels must also work in English. No essential material should require a trip to the Chinese page.
- **Compare concepts in place.** Both faces of a bilingual card must be complete, with equivalent formulas, tensor shapes, examples, and assumptions. Open on the page's language and allow switching without losing the reading position.
- **Follow only the reader's own choice.** A plain address shows English; it follows the reader's own saved language choice, so a reader who chose 中文 gets the Chinese edition. A link that names a language (`X.zh.html`, or one with `?lang=en`) opens as written. Do not choose the page language from the reader's identity or browser settings.

Review each note three ways: can someone understand the Chinese without relying on English? Can an English-trained reader recognize the concepts? Can someone complete the examples and exercises using only the English page? `site/paritycheck.py` checks structural parity, not translation quality; it cannot replace this review.

When a concept changes, both sides are updated together. If an accurate counterpart
is not ready, do not publish a permanently drifting pair.

## Diagram standard

Localize titles, legends, explanations, and accessible descriptions, not just the caption below an English image. Share formulas, code, and familiar model names where appropriate, but write full sentences naturally in each language. Prefer responsive HTML for text-heavy comparisons rather than shrinking a desktop image on phones. Do not impose English uppercase, letter spacing, or italics on Chinese; do not force English into Chinese line breaks. Figure generators must preserve both language versions when rerun.

A diagram should show something concrete: how a vector changes, where a request goes, or how two settings differ. Reuse the example in the text where possible and label arrows with what they carry. Boxes containing abstract nouns do not explain a mechanism. Use shapes and colors for meaningful roles, with a short legend when needed; do not force every topic into the same flowchart.

The default view should be informative without interaction. Controls support comparisons and exploration, not access to essential explanations. Label illustrative numbers and cite measured results. Check narrow screens, both languages, and the rendered output of every Mermaid block. Captions should explain what the figure does and does not show, rather than offer a slogan.

## Everyday scenes and illustrations

A hard concept can borrow a scene readers already know, such as a running log, a grocery run or ordering at a coffee shop, with an illustration. The scene has to be natural:

- The scene already asks the same question. Normalization asks what a number should be compared with; "is 1 km on day 1 a lot or a little?" asks exactly that. If an analogy needs a paragraph of explaining, leave it out.
- Carry the note's numbers into the scene unchanged, so the formulas, widgets and tests stay as they are. The scene renames things; it does not change the arithmetic.
- Use one scene per note and keep it going, rather than a new story in every section.
- Say where the analogy stops in a `>` quote, for example: the features in one row of a model are usually not the same kind of quantity, so they do not compare as directly as two days of running.
- Draw only the scene itself: a notebook, a price tag, a counter, a cup. No characters with personalities and no mascots. Lines may look slightly hand-drawn; colours are the site's blue, green and amber. Text in the drawing follows the page language, in `assets/scene-NAME.svg` and `assets/scene-NAME.en.svg`. Keep it readable on narrow screens: rest the props on the edges of the main object so that it fills the width.

The first notes of Core 75 already share a coffee shop; neighbouring notes can keep using it.

The Chinese edition may take its scene from Shanghai life, such as a breakfast stall at the end of a lane selling the "four guardians" (flatbread, fried dough sticks, rice rolls and soy milk). A few Shanghainese words are fine; gloss each in Mandarin the first time. The English edition uses a familiar equivalent, such as a bagel and coffee cart. Every sentence must still make sense to a reader who has never been to Shanghai.

## Freshness

| Content | Review cadence |
| --- | --- |
| mathematics, memory, statistics, and systems foundations | annually |
| search, evaluation, and post-training methods | every 6 months |
| APIs, serving engines, distributed stacks, low precision, and hardware support | quarterly |
| explicit versions or product defaults | re-verify before publication |

Fast-moving pages carry `Last reviewed: YYYY-MM`. A current fact that cannot be verified should not be written as a permanent conclusion.

Name the version and verification date; changing the year on an old report is not an update. Explain new releases when they change architecture, interfaces, or evaluation. An announcement supports only what it discloses. State missing architecture and training details directly rather than inferring them from a family name.

Reference notes identify gaps; each topic still needs primary-source, example, and scope checks. Track reading, drafting, integration, tests, and release acceptance separately. Site-wide revisions follow `CONTENT_RELEASE_CHECKLIST.md`. With explicit agreement, an interim PR can collect finished work for review without claiming the whole site is complete. Opening a PR, passing review, and publishing are separate steps.

## Using reference notes

First identify the question an article answers and the assumptions it makes. Its emphasis on one method does not make alternatives irrelevant, and mentioning a concept does not explain it. Use the contents list to spot gaps, not as a syllabus we must reproduce.

Check uncertain claims against original papers, documentation, or implementations. Separate what the authors tested from what they inferred, and ask whether the result survives a change in data, budget, or version. Explain conflicting conditions rather than accepting a claim because it reads well or was published recently. Primary sources can contain mistakes too; work through the calculations independently. Understand an older method in its original setting before describing what has changed since.

Build our explanation and examples from that understanding, rather than paraphrasing the reference paragraph by paragraph. Start with a concrete problem, then develop the reasoning, alternatives, and implementation as needed. Add missing prerequisites, counterexamples, and limitations without padding the article. Cite sources beside the claims they support; check permissions and give attribution when reusing figures, code, or quotations.

## Source order

1. official documentation and specifications;
2. original papers;
3. reproducible code, experiments, and benchmarks;
4. high-quality secondary explanations.

Facts, measured results, and inference must remain distinct. Benchmarks include model, data, hardware, version, configuration, and workload.

For a specific method, read the relevant paper sections, experimental setup, and limitations—not only the abstract or reference notes. When background helps, explain the practices and bottlenecks at the time and what the authors actually compared. A paper's baselines do not describe the entire industry; later results are not evidence that was available then.

Place paper links beside the explanations they support, preferably with year, version, and relevant sections. Add official code or model cards when available. Mark only material actually read as checked. State missing public details rather than guessing, and keep these links within lessons instead of adding a separate Papers section.

## Modern does not mean chasing novelty

Modern-first does not mean following every new term. Ask:

- Has it changed mainstream system design?
- Is the evidence credible?
- Does it solve a real bottleneck?
- Does it connect clearly to existing modules?
- Is it likely to help a decision six months from now?

If the only argument is that a topic is currently popular, it belongs in an experiment log before the main learning path.
