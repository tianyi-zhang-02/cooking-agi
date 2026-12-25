"""The home page's blocks (build.home_html puts them together). The page has two first screens, chosen before it
is painted by whether this browser has any reading records (the `reader-back` class on <html>, set in
template.html):

- a first visit: what the site is, the search box (static/search-desk.js puts it in .shelf-intro), Start <plan>,
  and beside it one step of the first calculation to try (the hook); then the three ways to read on a band: the
  first plan large, the worked guides and all notes small;
- a returning reader: the note to continue (library.js), the search box and the progress card, then recently
  opened and saved notes, and after the topics a light strip of the other ways in.

Both then get every topic in light columns under its group's colour, the latest changes and the footer. Words come
from site/home.toml and site/plans.toml; every number is counted by the build or, for what this browser has read,
by library.js.
"""
from html import escape
import json

import study_plans

ARROW = ('<svg class="home-arrow" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
         'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6"/></svg>')
WAFFLE_ROWS = 7     # one square per note, seven rows, filled column by column


def _esc(value) -> str:
    return escape(str(value), quote=True)


def _head(key, title, link, label):
    """A section's heading with its one link on the right."""
    return (f'<div class="home-section-head"><h2 id="{key}">{escape(title)}</h2>'
            f'<a href="{link}">{escape(label)} <span aria-hidden="true">→</span></a></div>')


def _glyph(paths, size=18):
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" '
            f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{paths}</svg>')


# --------------------------------------------------------------------------- #
# a first visit: the first screen
# --------------------------------------------------------------------------- #
def hero(lang, cover, notes, plan, href, hook):
    """Title, one line on how the notes are written, the search box, Start <plan> and Browse all notes, and the card
    beside them. Only a first visit sees it; a returning reader's first screen is back()."""
    zh = lang == "zh"
    text = lambda key: cover[f"{key}_{lang}"]
    title = " ".join(f"<span>{escape(line)}</span>" for line in text("title"))
    start = text("start").replace("{plan}", plan[lang])
    return f"""
<section class="home-hero home-first" aria-labelledby="home-title">
<div class="hero-copy">
<p class="hero-kicker">{escape(text("kicker").replace("{notes}", str(notes)))}</p>
<h1 id="home-title">{title}</h1>
<p class="hero-lede">{escape(text("lead"))}</p>
<div class="shelf-intro">
<nav class="shelf-actions" aria-label="{"阅读入口" if zh else "Reading options"}">
<a class="home-button" href="{href(study_plans.page_of(plan))}">{escape(start)} {ARROW}</a>
<a class="hero-browse" href="{href("topics/README.md")}">{escape(text("browse"))}</a>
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
    picked first. Each answer is a verdict (green when the loss falls, red when it rises) and why, its numbers in
    bold; the jump on the curve takes the same colour."""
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
        good = step["loss"] < before
        kind = "good" if good else "bad"
        ex, ey = X(step["weight"]), Y(step["loss"])
        cx, cy = (sx + ex) / 2, min(sy, ey) - max(30, 0.3 * abs(ex - sx))
        # the jump stops short of the dot it lands on, so the arrowhead stays visible beside it
        dx, dy = ex - cx, ey - cy
        gap = 7 / max(1e-9, (dx * dx + dy * dy) ** 0.5)
        tx, ty = ex - dx * gap, ey - dy * gap
        label = (f'<text x="{ex + 10:.1f}" y="{ey + 4:.1f}" class="hook-value">{_number(step["loss"])}</text>' if ex > 300 else
                 f'<text x="{ex + 9:.1f}" y="{ey - 9:.1f}" class="hook-value">{_number(step["loss"])}</text>')
        mark = f'data-step="{index}"' + (" data-picked" if index == picked else "")
        jumps.append(f'<g class="is-{kind}" {mark}><path class="hook-jump" d="M{sx:.1f} {sy:.1f} Q {cx:.1f} {cy:.1f} {tx:.1f} {ty:.1f}" '
                     f'marker-end="url(#home-hook-{kind})"/><circle class="hook-end" cx="{ex:.1f}" cy="{ey:.1f}" r="5"/>{label}</g>')
        checked = " checked" if index == picked else ""
        picks.append(f'<label><input type="radio" name="home-hook-rate" value="{_number(step["rate"])}" data-pick="{index}"{checked}>'
                     f'<span>{_number(step["rate"])}</span></label>')
        why = escape(text("better" if good else "worse"))
        for key, value in (("{weight}", step["weight"]), ("{before}", before), ("{after}", step["loss"])):
            why = why.replace(key, f"<b>{_number(value)}</b>")
        answers.append(f'<p class="hook-answer is-{kind}" {mark}><span class="hook-verdict">{escape(text("yes" if good else "no"))}'
                       f'<span class="hook-colon">: </span></span><span class="hook-why">{why}</span></p>')
    joined = " 和 " if zh else " and "
    question = (text("question").replace("{inputs}", joined.join(_number(x) for x in inputs))
                .replace("{targets}", joined.join(_number(y) for y in targets)).replace("{weight}", _number(weight)))
    x_name, y_name = text("axis")
    figure = f"""<svg class="hook-plot" viewBox="0 0 440 220" aria-hidden="true">
<defs>{"".join(f'<marker id="home-hook-{kind}" class="is-{kind}" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9" orient="auto"><path d="M0 0L10 5L0 10z"/></marker>' for kind in ("good", "bad"))}</defs>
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
# a first visit: the three ways to read
# --------------------------------------------------------------------------- #
def _practice_kicker(words, guides):
    """"Practice · 3 exercises · 6 steps each"; the last part only while every guide has the same number of steps."""
    steps = {count for _, count in guides}
    kicker = words.replace("{n}", str(len(guides)))
    return kicker.replace("{steps}", str(steps.pop())) if len(steps) == 1 else kicker.rsplit(" · ", 1)[0]


SHOWN_SECTIONS = 4      # the plan's card names its first sections; the rest are on the plan's page
FIRST_UP = 3            # and its first notes, each with the question it answers


def ways(lang, words, plan, rows, questions, guides, groups, counts, href):
    """On a band under the first screen: the first plan as the large card (its route, first sections, first three
    notes with the question each answers, and the one button of this screen), then the worked guides and all notes
    as small cards. rows: the plan's notes (build.plan_row); questions: note -> its question; guides: (route, steps);
    groups: home.toml [[shelf]]; counts: topic -> notes. Old anchors land here: #start-here, #_1, #home-start-title
    on the plan, #prepare-* on the guides."""
    zh = lang == "zh"
    text = lambda key: words[f"{key}_{lang}"]
    plan_words = study_plans.WORDS[lang]
    listed = [rows[source] for source in study_plans.notes(plan)]
    page = study_plans.page_of(plan)
    kicker = " · ".join(("学习计划" if zh else "Study plan", study_plans.note_count(len(listed), zh),
                         study_plans.span(sum(row["minutes"] for row in listed), zh)))
    stops = "<i></i>" * len(plan["section"])
    sections = "".join(f'<li><a href="{href(page)}#{_esc(section["id"])}"><b>{number}</b><span class="way-section">{escape(section[lang])}</span>'
                       f'<span class="way-count">{len(section["notes"])}</span></a></li>'
                       for number, section in enumerate(plan["section"][:SHOWN_SECTIONS], 1))
    more = text("more").replace("{n}", str(len(plan["section"]) - SHOWN_SECTIONS))
    first_up = "".join(f'<li><a href="{_esc(row["href"])}"><span class="first-name">{escape(row["short"])}</span>'
                       f'<span class="first-question">{escape(questions.get(source, ""))}</span>'
                       f'<span class="first-minutes">{row["minutes"]} {"分钟" if zh else "min"}</span></a></li>'
                       for source, row in ((source, rows[source]) for source in study_plans.notes(plan)[:FIRST_UP]))
    practice_kicker = _practice_kicker(text("practice_kicker"), guides)
    guide_rows = []
    for route, count in guides:
        thumb = THUMBS.get(route["id"])
        art = f'<svg class="practice-art" viewBox="0 0 80 60" aria-hidden="true">{thumb}</svg>' if thumb else ""
        guide_rows.append(f'<li><span id="{_esc(route["id"])}"></span><a href="{href(route["guide"])}"><span class="guide-art">{art}</span>'
                          f'<span class="guide-name">{escape(route[lang])}</span><span class="guide-steps">{count} {"步" if zh else "steps"}</span></a></li>')
    total = sum(counts.values())
    squares = "".join(f'<i class="g-{group["id"]}"></i>' * sum(counts[key] for key in group["topics"]) for group in groups)
    legend = "".join(f'<li data-group="{_esc(group["id"])}"><i></i>{escape(group[lang])}<span>{sum(counts[key] for key in group["topics"])}</span></li>'
                     for group in groups)
    notes_kicker = text("notes_kicker").replace("{notes}", str(total)).replace("{topics}", str(len(counts)))
    first = listed[0]
    return f"""
<section class="home-ways home-first" aria-labelledby="home-ways-title">
<div class="home-section-head"><h2 id="home-ways-title">{escape(text("title"))}</h2></div>
<div class="ways-grid">
<article class="way way-plan"><span id="_1"></span><span id="home-start-title"></span><span id="start-here"></span>
<p class="way-kicker">{escape(kicker)}</p><h3><a href="{href(page)}">{escape(plan[lang])}</a></h3>
<p class="way-line">{escape(study_plans.summary(plan, zh))}</p>
<div class="way-route" aria-hidden="true"><span></span>{stops}</div>
<ol class="way-sections">{sections}</ol><p class="way-more">{escape(more)}</p>
<p class="way-first-title">{escape(text("first"))}</p><ol class="way-first">{first_up}</ol>
<a class="home-button way-start" href="{_esc(first["href"])}">{escape(plan_words["start"] + first["short"])} {ARROW}</a></article>
<article class="way way-practice"><p class="way-kicker">{escape(practice_kicker)}</p><h3>{escape(text("practice"))}</h3>
<p class="way-line">{escape(text("practice_line"))}</p><ul class="way-guides">{"".join(guide_rows)}</ul>
<a class="way-go" href="{href(study_plans.CATALOG)}">{escape(text("practice_go"))} {ARROW}</a></article>
<article class="way way-notes"><p class="way-kicker">{escape(notes_kicker)}</p><h3>{escape(text("notes"))}</h3>
<p class="way-line">{escape(text("notes_line"))}</p>
<div class="way-squares" aria-hidden="true" style="--columns:{-(-total // WAFFLE_ROWS)}">{squares}</div><ul class="home-legend">{legend}</ul>
<a class="way-go" href="{href("topics/README.md")}">{escape(text("notes_go"))} {ARROW}</a></article>
</div></section>"""


# --------------------------------------------------------------------------- #
# both: every topic
# --------------------------------------------------------------------------- #
def topics(lang, words, tree, groups, href, glyphs):
    """Every topic in light columns, one per group under its colour: the topic's icon, short name and how many notes
    it holds (a returning reader sees how many of them are read, from library.js). Each opens the All notes list on
    that topic; each group's foot opens it on the group. #whats-inside and #_2 land here."""
    zh = lang == "zh"
    text = lambda key: words[f"{key}_{lang}"]
    by_id = {topic["id"]: topic for topic in tree}
    listed = [key for group in groups for key in group["topics"]]
    if len(set(listed)) != len(listed) or set(listed) != set(by_id):
        raise ValueError("The home shelves must list every topic exactly once.")
    notes = href("topics/README.md")
    columns = []
    for group in groups:
        rows = []
        for key in group["topics"]:
            topic = by_id[key]
            rows.append(f'<li><a href="{notes}#topic-{_esc(key)}"><span class="topic-tile">{_glyph(glyphs[key])}</span>'
                        f'<span class="topic-name">{escape(topic["short_" + lang])}</span><span class="topic-count">{topic["count"]}</span>'
                        f'<span class="topic-read"><span class="home-bar" data-notes-bar="topic-{_esc(key)}"></span>'
                        f'<span><span data-notes-read="topic-{_esc(key)}">0</span>/{topic["count"]}</span></span></a></li>')
        size = sum(by_id[key]["count"] for key in group["topics"])
        many = len(group["topics"])
        meta = f"{many} 个专题 · {size} 篇" if zh else f"{many} topics · {size} notes"
        columns.append(f'<div class="topic-column" data-group="{_esc(group["id"])}"><h3 class="home-group" id="{_esc(group["id"])}">'
                       f'<span>{escape(group[lang])}</span><span class="home-group-meta">{meta}</span></h3><ul>{"".join(rows)}</ul>'
                       f'<a class="topic-open" href="{notes}#shelf-{_esc(group["id"])}">{escape(text("open"))} {ARROW}</a></div>')
    total = sum(topic["count"] for topic in tree)
    return f"""
<section class="home-topics shelf-catalog" aria-labelledby="home-topics-title"><span id="_2"></span><span id="whats-inside"></span>
{_head("home-topics-title", text("topics"), notes, text("all").replace("{notes}", str(total)))}
<div class="topic-columns">{"".join(columns)}</div></section>"""


# --------------------------------------------------------------------------- #
# a returning reader
# --------------------------------------------------------------------------- #
def back(lang, words, plan, rows, groups, counts, href):
    """A returning reader's first screen: the note to continue (library.js fills in which, how far, and the topic),
    the search box, and the progress card: how many notes are read, one square per note, the groups as its legend,
    and the first plan with its next note (a data-study-plan root, so library.js turns its link into Continue). The
    card's topic-to-group map tells library.js which square is which."""
    zh = lang == "zh"
    text = lambda key: words[f"{key}_{lang}"]
    plan_words = study_plans.WORDS[lang]
    reading = href("my-reading.md")
    listed = [rows[source] for source in study_plans.notes(plan)]
    hidden = "".join(
        f'<ol data-plan-section="{_esc(section["id"])}">'
        + "".join(f'<li><a href="{_esc(rows[source]["href"])}" data-plan-row data-progress-id="{_esc(rows[source]["id"])}" '
                  f'data-plan-label="{_esc(rows[source]["short"])}">{escape(rows[source]["title"])}</a></li>' for source in section["notes"])
        + "</ol>" for section in plan["section"])
    total = sum(counts.values())
    legend = "".join(f'<li data-group="{_esc(group["id"])}"><i></i>{escape(group[lang])}<span><span data-notes-read="group-{_esc(group["id"])}">0</span>'
                     f'/{sum(counts[key] for key in group["topics"])}</span></li>' for group in groups)
    topic_groups = json.dumps({key: group["id"] for group in groups for key in group["topics"]}, separators=(",", ":"))
    first = listed[0]
    return f"""
<section class="home-back home-returning" data-home-back aria-labelledby="home-back-title">
<div class="back-continue" data-resume data-section="{_esc(text("section"))}" data-opened="{_esc(text("opened"))}">
<h1 class="back-label" id="home-back-title">{escape(text("label"))}</h1>
<p class="back-topic"><span class="back-tile" data-resume-glyph></span><span data-resume-topic></span></p>
<h2 class="back-title" id="home-back-note"><a data-resume-title href="{reading}"></a></h2>
<div class="back-progress"><span class="home-bar back-bar" data-resume-bar></span><span class="back-at" data-resume-at></span></div>
<div class="back-actions"><a class="home-button" id="shelf-resume" href="{reading}"><span>{escape(text("go"))}</span> {ARROW}</a>
<a class="back-top" data-resume-top href="{reading}">{escape(text("top"))}</a></div>
</div>
<div class="shelf-intro back-search"><span class="shelf-actions" hidden></span></div>
<aside class="back-card" data-home-progress data-topic-groups="{_esc(topic_groups)}" aria-labelledby="home-progress-title">
<h2 id="home-progress-title">{escape(text("progress"))}</h2>
<p class="back-big"><strong data-notes-read="total">0</strong> {escape(text("read").replace("{notes}", str(total)))}</p>
<p class="back-sub" data-notes-sub hidden></p>
<div class="back-squares" data-notes-waffle style="--columns:{-(-total // WAFFLE_ROWS)}"></div>
<ul class="home-legend">{legend}</ul>
<div class="back-plan" data-study-plan="{_esc(plan["id"])}">
<p class="back-plan-name"><a href="{href(study_plans.page_of(plan))}">{escape(plan[lang])}</a><span data-plan-progress hidden>{study_plans.tally(len(listed), zh)}</span></p>
<span class="home-bar back-plan-bar" data-plan-bar></span>
<a class="back-plan-next" href="{_esc(first["href"])}" data-plan-go data-start="{_esc(plan_words["start"])}" data-continue="{_esc(plan_words["continue"])}" data-again="{_esc(plan_words["again"])}"><span data-plan-go-label>{escape(plan_words["start"] + first["short"])}</span> {ARROW}</a>
<div hidden>{hidden}</div></div>
</aside></section>
<section class="home-reading home-returning" aria-labelledby="home-reading-title">
{_head("home-reading-title", text("reading"), reading, "我的阅读" if zh else "My reading")}
<div class="reading-grid">
<div class="reading-box"><h3>{escape(text("recent"))}</h3><div data-lib-list="home-recent"></div></div>
<div class="reading-box"><h3>{escape(text("saved"))}</h3><div data-lib-list="home-saved"></div><p class="reading-empty" data-lib-empty="home-saved">{escape(text("saved_empty"))}</p></div>
</div></section>"""


STRIP_ICONS = {
    "plan": '<circle cx="5" cy="12" r="2.2"/><circle cx="12" cy="12" r="2.2"/><circle cx="19" cy="12" r="2.2"/><path d="M7.2 12h2.6M14.2 12h2.6"/>',
    "practice": '<path d="M8 6l-5 6 5 6M16 6l5 6-5 6"/>',
    "notes": '<rect x="4" y="4" width="7" height="7" rx="1.5"/><rect x="13" y="4" width="7" height="7" rx="1.5"/><rect x="4" y="13" width="7" height="7" rx="1.5"/><rect x="13" y="13" width="7" height="7" rx="1.5"/>',
}


def strip(lang, words, plan, rows, guides, counts, href):
    """After the topics, for a returning reader: the three ways to read as one light row."""
    zh = lang == "zh"
    text = lambda key: words[f"{key}_{lang}"]
    listed = [rows[source] for source in study_plans.notes(plan)]
    plan_meta = " · ".join((study_plans.note_count(len(listed), zh), study_plans.span(sum(row["minutes"] for row in listed), zh)))
    practice_meta = _practice_kicker(text("practice_kicker"), guides).split(" · ", 1)[1]
    notes_meta = text("notes_kicker").replace("{notes}", str(sum(counts.values()))).replace("{topics}", str(len(counts))).split(" · ", 1)[1]
    items = ((href(study_plans.page_of(plan)), plan[lang], plan_meta, "plan"), (href(study_plans.CATALOG), text("practice"), practice_meta, "practice"),
             (href("topics/README.md"), text("notes"), notes_meta, "notes"))
    tiles = "".join(f'<li><a href="{link}"><span class="strip-tile">{_glyph(STRIP_ICONS[kind])}</span><span class="strip-text"><b>{escape(name)}</b>'
                    f'<span>{escape(meta)}</span></span>{ARROW}</a></li>' for link, name, meta, kind in items)
    return f'<section class="home-strip home-returning" aria-labelledby="home-strip-title"><h2 id="home-strip-title">{escape(text("strip"))}</h2><ul>{tiles}</ul></section>'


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


