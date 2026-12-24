"""The figure registry (round 8): every interactive figure in the notes has one of five kinds.

  stepper   builds a mechanism up step by step (previous / next / start over)
  explorer  a parameter to move and a readout of what changes (sliders, toggles, presets)
  compare   two ways side by side, switched or stepped together
  chart     the shape of data, read by hovering or tapping
  code      steps tied to lines of code, with a check question

The build tags each figure's root with data-figure-kind, and the tests check that every figure in
the notes has a kind and starts still. A family is typed by its name prefix; the few that differ
from their family are listed by name.
"""
import re

KINDS = ("stepper", "explorer", "compare", "chart", "code")

# whole families, by the widget name's prefix or the lab's data attribute
PREFIX = (
    ("sketch-", "compare"),
    ("step-", "stepper"),        # the ~76 worked step-throughs
    ("tx-", "stepper"),          # the Transformer figures
)
LABS = {                         # data-<name>-lab roots
    "drl": "explorer",           # deep RL: sliders over returns, policies, budgets
    "judge": "explorer",         # LLM judges: rubrics, scores, thresholds
    "encoder": "compare",        # BERT, GPT and T5 side by side
    "clip": "explorer",
}
# figures that are not what their family is
NAMED = {
    "xor": "explorer",
    "home": "explorer",
    "tx-ppo-clip": "explorer",
    "tx-moe-balance": "explorer",
    "tx-model-router": "compare",
    "tx-agent-cost": "chart",
    "step-roofline": "chart",
    "step-coco-ap": "chart",
    "step-win-rate": "chart",
    "step-bce-vs-mse": "compare",
    "step-l1-l2": "compare",
    "step-open-closed-loop": "compare",
    "step-adamw-l2": "compare",
    "kv-cache": "code",
}
# widgets that are page furniture, not figures
NOT_FIGURES = {"study-atlas", "topic-index", "track-map", "track-map-build", "area-index", "question-bank", "my-reading",
               "reference-coverage", "appendix-coverage", "topic-coverage", "roadmap"}


def kind(name: str) -> str | None:
    """The kind of a figure by its widget name, or None for page furniture."""
    if name in NOT_FIGURES:
        return None
    if name in NAMED:
        return NAMED[name]
    for prefix, value in PREFIX:
        if name.startswith(prefix):
            return value
    return "stepper"


WIDGET = re.compile(r'data-widget="([a-z0-9-]+)"(?! data-figure-kind)')
# a lab attribute may carry a value (data-judge-lab="pairwise"): match all of it, so the kind goes after
# the closing quote and not inside the attribute
LAB = re.compile(r'data-(drl|judge|encoder|clip)-lab(?:="[^"]*")?(?![="\w-])(?! data-figure-kind)')
VIEWS = re.compile(r'data-learning-views="([a-z0-9-]+)"(?! data-figure-kind)')     # the lab with steps, code and a check
HOME = re.compile(r'data-home-hook(?![="\w-])(?! data-figure-kind)')     # the card beside the home title


def tag(body: str) -> str:
    """Add data-figure-kind next to every figure's root marker in a rendered page body."""
    def widget(m):
        value = kind(m.group(1))
        return m.group(0) + (f' data-figure-kind="{value}"' if value else "")

    body = WIDGET.sub(widget, body)
    body = LAB.sub(lambda m: m.group(0) + f' data-figure-kind="{LABS[m.group(1)]}"', body)
    body = VIEWS.sub(lambda m: m.group(0) + f' data-figure-kind="{kind(m.group(1)) or "code"}"', body)
    return HOME.sub(lambda m: m.group(0) + ' data-figure-kind="explorer"', body)
