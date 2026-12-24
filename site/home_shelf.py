"""The home page's blocks, top to bottom (build.home_html puts them together):

- the first screen: what the site is, the search box (static/search-desk.js puts it in .shelf-intro), the way
  into the first study plan, and beside it one step of the first calculation to try (the hook);
- the study plans: the first plan with its route and first sections, and the worked guides beside it;
- every topic in one list box, under its category;
- saved notes, the latest changes and the footer.

Words come from site/home.toml and site/plans.toml; every number is counted by the build.
"""
from html import escape

import study_plans

ARROW = ('<svg class="home-arrow" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
         'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6"/></svg>')


def _esc(value) -> str:
    return escape(str(value), quote=True)


def _head(key, title, link, label):
    """A section's heading with its one link on the right."""
    return (f'<div class="home-section-head"><h2 id="{key}">{escape(title)}</h2>'
            f'<a href="{link}">{escape(label)} <span aria-hidden="true">→</span></a></div>')


# --------------------------------------------------------------------------- #
# the first screen
# --------------------------------------------------------------------------- #
def hero(lang, cover, notes, plan, href, hook):
    """Title, one line on how the notes are written, the search box, Start <plan> and Browse all notes. A returning
    reader also gets the resume link (library.js fills it in); everyone else never sees it."""
    zh = lang == "zh"
    text = lambda key: cover[f"{key}_{lang}"]
    title = " ".join(f"<span>{escape(line)}</span>" for line in text("title"))
    start = text("start").replace("{plan}", plan[lang])
    return f"""
<section class="home-hero" aria-labelledby="home-title">
<div class="hero-copy">
<p class="hero-kicker">{escape(text("kicker").replace("{notes}", str(notes)))}</p>
<h1 id="home-title">{title}</h1>
<p class="hero-lede">{escape(text("lead"))}</p>
<div class="shelf-intro">
<nav class="shelf-actions" aria-label="{"阅读入口" if zh else "Reading options"}">
<a class="home-button" href="{href(study_plans.page_of(plan))}">{escape(start)} {ARROW}</a>
<a class="hero-browse" href="{href("topics/README.md")}">{escape(text("browse"))}</a>
<a id="shelf-resume" href="{href("my-reading.md")}"><span id="home-continue-title">{"我的阅读" if zh else "My reading"}</span><small class="resume-title" hidden></small></a>
</nav></div></div>
{hook}
</section>"""


def _number(value) -> str:
    text = f"{round(value, 6):g}"
    return text.replace("-", "−")


def hook(lang, example, numbers, href):
    """One step of the first calculation, to try before reading anything: pick a learning rate, see where the
    step lands on the loss curve. Both rates are drawn and written out here; the two radio buttons only choose
    which one shows (home-shelf.css), so the card works without JavaScript. The rate whose step goes uphill is
    picked first."""
    zh = lang == "zh"
    text = lambda key: example[f"{key}_{lang}"]
    steps = numbers["steps"]
    if len(steps) != 2:
        raise ValueError("site/home.toml [example]: the home card compares exactly two learning rates")
    inputs, targets, weight, before = example["inputs"], example["targets"], example["weight"], numbers["loss"]
    loss = lambda w: sum((w * x - y) ** 2 for x, y in zip(inputs, targets)) / len(inputs)
    lowest = sum(x * y for x, y in zip(inputs, targets)) / sum(x * x for x in inputs)

    # the drawing: weight to the right, loss up; the curve, where you start, and each step as a jump
    top = max(step["loss"] for step in steps) * 1.05
    right = max(step["weight"] for step in steps) + 0.5
    X = lambda w: 46 + w * 360 / right
    Y = lambda value: 190 - value * 160 / top
    curve = " ".join(f"{X(w / 20):.1f},{Y(loss(w / 20)):.1f}" for w in range(0, int(right * 20) + 1) if loss(w / 20) <= top)
    sx, sy = X(weight), Y(before)
    picked = next((index for index, step in enumerate(steps) if step["loss"] > before), len(steps) - 1)
    jumps, picks, answers = [], [], []
    for index, step in enumerate(steps):
        ex, ey = X(step["weight"]), Y(step["loss"])
        cx, cy = (sx + ex) / 2, min(sy, ey) - max(30, 0.3 * abs(ex - sx))
        # the jump stops short of the dot it lands on, so the arrowhead stays visible beside it
        dx, dy = ex - cx, ey - cy
        gap = 7 / max(1e-9, (dx * dx + dy * dy) ** 0.5)
        tx, ty = ex - dx * gap, ey - dy * gap
        label = (f'<text x="{ex + 10:.1f}" y="{ey + 4:.1f}" class="hook-value">{_number(step["loss"])}</text>' if ex > 300 else
                 f'<text x="{ex + 9:.1f}" y="{ey - 9:.1f}" class="hook-value">{_number(step["loss"])}</text>')
        mark = f'data-step="{index}"' + (" data-picked" if index == picked else "")
        jumps.append(f'<g {mark}><path class="hook-jump" d="M{sx:.1f} {sy:.1f} Q {cx:.1f} {cy:.1f} {tx:.1f} {ty:.1f}" '
                     f'marker-end="url(#home-hook-head)"/><circle class="hook-end" cx="{ex:.1f}" cy="{ey:.1f}" r="5"/>{label}</g>')
        checked = " checked" if index == picked else ""
        picks.append(f'<label><input type="radio" name="home-hook-rate" value="{_number(step["rate"])}" data-pick="{index}"{checked}>'
                     f'<span>{_number(step["rate"])}</span></label>')
        words = text("better" if step["loss"] < before else "worse")
        answer = (words.replace("{weight}", _number(step["weight"])).replace("{before}", _number(before))
                  .replace("{after}", _number(step["loss"])))
        answers.append(f'<p class="hook-answer" {mark}>{escape(answer)}</p>')
    joined = " 和 " if zh else " and "
    question = (text("question").replace("{inputs}", joined.join(_number(x) for x in inputs))
                .replace("{targets}", joined.join(_number(y) for y in targets)).replace("{weight}", _number(weight)))
    x_name, y_name = text("axis")
    figure = f"""<svg class="hook-plot" viewBox="0 0 440 220" aria-hidden="true">
<defs><marker id="home-hook-head" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path d="M0 0L10 5L0 10z"/></marker></defs>
<path class="hook-axis" d="M46 190H420M46 190V24"/>
<text x="420" y="210" text-anchor="end">{escape(x_name)}</text><text x="40" y="22" text-anchor="end">{escape(y_name)}</text>
<path class="hook-axis" d="M{X(lowest):.1f} 190v4"/><text x="{X(lowest):.1f}" y="210" text-anchor="middle">{_number(lowest)}</text>
<polyline class="hook-curve" points="{curve}"/>
{"".join(jumps)}
<circle class="hook-start" cx="{sx:.1f}" cy="{sy:.1f}" r="5"/>
<text x="{sx + 4:.1f}" y="210" text-anchor="middle" class="hook-start-label">{escape(text("start").replace("{loss}", _number(before)))}</text>
</svg>"""
    return f"""
<figure class="home-hook" id="first-calculation" data-home-hook aria-labelledby="home-hook-title">
<div class="hook-top"><h2 id="home-hook-title">{escape(text("label"))}</h2>
<fieldset class="hook-rates"><legend>{escape(text("rate"))}</legend><span class="hook-seg">{"".join(picks)}</span></fieldset></div>
<p class="hook-question">{escape(question)}</p>
{figure}
<div class="hook-answers" aria-live="polite">{"".join(answers)}</div>
<a class="hook-more" href="{href(example["update"])}">{escape(text("read"))} <span aria-hidden="true">→</span></a>
</figure>"""


# --------------------------------------------------------------------------- #
# the study plans
# --------------------------------------------------------------------------- #
SHOWN_SECTIONS = 4      # the plan card names its first sections; the rest are on the plan's page


def plan_card(lang, plan, rows, href):
    """The first plan: what it is, how long it takes, its route, the first sections and one button. The card is a
    data-study-plan root like the plan's own page, so library.js marks the route and the sections, counts what this
    browser has read and turns the button into Continue; the plan's notes ride along hidden for it to read."""
    zh = lang == "zh"
    words = study_plans.WORDS[lang]
    listed = [rows[source] for source in study_plans.notes(plan)]
    first, total = listed[0], len(listed)
    minutes = sum(row["minutes"] for row in listed)
    kicker = " · ".join(("学习计划" if zh else "Study plan", study_plans.note_count(total, zh), study_plans.span(minutes, zh)))
    page = study_plans.page_of(plan)
    shown = []
    for number, section in enumerate(plan["section"][:SHOWN_SECTIONS], 1):
        shown.append(f'<li><a href="{href(page)}#{_esc(section["id"])}" data-plan-index="{_esc(section["id"])}">'
                     f'<span class="plan-n">{number}</span><span class="home-plan-section">{escape(section[lang])}</span>'
                     f'<span class="home-plan-count">{len(section["notes"])}</span></a></li>')
    hidden = "".join(
        f'<ol data-plan-section="{_esc(section["id"])}">'
        + "".join(f'<li><a href="{_esc(rows[source]["href"])}" data-plan-row data-progress-id="{_esc(rows[source]["id"])}" '
                  f'data-plan-label="{_esc(rows[source]["short"])}">{escape(rows[source]["title"])}</a></li>' for source in section["notes"])
        + "</ol>" for section in plan["section"])
    sections = len(plan["section"])
    return (f'<div class="home-plan" data-study-plan="{_esc(plan["id"])}">'
            f'<span id="_1"></span><span id="home-start-title"></span><span id="start-here"></span>'
            f'<p class="home-plan-kicker">{escape(kicker)}<span data-plan-progress hidden> · {study_plans.tally(total, zh)}</span></p>'
            f'<h3><a href="{href(page)}">{escape(plan[lang])}</a></h3>'
            f'<p class="home-plan-line">{escape(study_plans.summary(plan, zh))}</p>'
            f'{study_plans.route_html(plan, zh)}'
            f'<ol class="home-plan-sections">{"".join(shown)}</ol>'
            f'<div class="home-plan-go"><a class="home-button" href="{_esc(first["href"])}" data-plan-go data-start="{_esc(words["start"])}" '
            f'data-continue="{_esc(words["continue"])}" data-again="{_esc(words["again"])}">'
            f'<span data-plan-go-label>{escape(words["start"] + first["short"])}</span> {ARROW}</a>'
            f'<a class="home-plan-all" href="{href(page)}">{f"全部 {sections} 节" if zh else f"All {sections} sections"}</a></div>'
            f'<div class="home-plan-rows" hidden>{hidden}</div></div>')


# small drawings of what each worked guide has you do (decoration: the name and the line say it)
THUMBS = {
    "prepare-mle": ('<rect x="8" y="8" width="60" height="7" rx="2" class="on"/><rect x="8" y="20" width="49" height="7" rx="2"/>'
                    '<rect x="8" y="32" width="38" height="7" rx="2"/><rect x="8" y="44" width="27" height="7" rx="2"/>'
                    '<path d="M64 13l3 3 6-7" class="tick"/>'),
    "prepare-llm": "".join(f'<rect x="{15 + c * 10}" y="{5 + r * 10}" width="8" height="8" rx="1.5" class="{"on" if c == r else "past" if c < r else "off"}"/>'
                           for r in range(5) for c in range(5)),
    "prepare-serving": ('<rect x="6" y="20" width="68" height="20" rx="3" class="off"/><rect x="6" y="20" width="30" height="20" rx="3" class="on"/>'
                        '<rect x="36" y="20" width="22" height="20"/>'),
}


def practice_cards(lang, guides, href):
    """The worked guides: name, what you do, how many steps, and a small drawing. guides are (route, steps)."""
    zh = lang == "zh"
    cards = []
    for route, steps in guides:
        thumb = THUMBS.get(route["id"])
        art = (f'<svg class="practice-art" viewBox="0 0 80 60" aria-hidden="true">{thumb}</svg>' if thumb else "")
        meta = f"练习 · {steps} 步" if zh else f"Practice · {steps} steps"
        cards.append(f'<li><span id="{_esc(route["id"])}"></span><a href="{href(route["guide"])}"><span class="practice-text">'
                     f'<span class="practice-name">{escape(route[lang])}</span><span class="practice-line">{escape(route["line_" + lang])}</span>'
                     f'<span class="practice-meta">{meta}</span></span>{art}</a></li>')
    return f'<ul class="home-practice">{"".join(cards)}</ul>'


def plans(lang, card, practice, href):
    zh = lang == "zh"
    return f"""
<section class="home-plans" aria-labelledby="home-plans-title">
{_head("home-plans-title", "学习计划" if zh else "Study plans", href(study_plans.CATALOG), "全部计划" if zh else "All plans")}
<div class="home-shelf">{card}{practice}</div></section>"""


# --------------------------------------------------------------------------- #
# every topic
# --------------------------------------------------------------------------- #
def _glyph(paths):
    return (f'<span class="row-glyph" aria-hidden="true"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">{paths}</svg></span>')


def topics(lang, tree, groups, href, glyphs):
    """Every topic, always visible, in one list box: a header row per category (linked to it on the Notes page),
    then each topic with its drawing, its one-line summary and how many notes it holds."""
    zh = lang == "zh"
    by_id = {topic["id"]: topic for topic in tree}
    listed = [key for group in groups for key in group["topics"]]
    if len(set(listed)) != len(listed) or set(listed) != set(by_id):
        raise ValueError("The home shelves must list every topic exactly once.")
    count = lambda n: f"{n} 篇" if zh else f"{n} note" + ("" if n == 1 else "s")
    blocks = []
    for group in groups:
        rows = []
        for key in group["topics"]:
            topic = by_id[key]
            name = "Transformer 架构" if zh and key == "transformer" else topic[lang]
            rows.append(f'<li><a href="{href("topics/" + key + ".md")}">{_glyph(glyphs[key])}<span class="row-name">{escape(name)}</span>'
                        f'<span class="row-line">{escape(topic["summary_" + lang])}</span><span class="row-meta">{count(topic["count"])}</span></a></li>')
        size = sum(by_id[key]["count"] for key in group["topics"])
        many = len(group["topics"])
        meta = f"{many} 个专题 · {size} 篇" if zh else f"{many} topics · {size} notes"
        blocks.append(f'<h3 class="home-group" id="{_esc(group["id"])}"><a href="{href("topics/README.md")}#shelf-{_esc(group["id"])}">'
                      f'<span>{escape(group[lang])}</span><span class="home-group-meta">{meta}</span></a></h3>'
                      f'<ul class="home-list">{"".join(rows)}</ul>')
    total = sum(topic["count"] for topic in tree)
    return f"""
<section class="home-topics shelf-catalog" aria-labelledby="home-topics-title"><span id="_2"></span><span id="whats-inside"></span>
{_head("home-topics-title", "全部专题" if zh else "All topics", href("topics/README.md"), f"全部 {total} 篇" if zh else f"All {total} notes")}
<div class="home-box">{"".join(blocks)}</div></section>"""
