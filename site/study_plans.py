"""Study plans (site/plans.toml): notes to read in a set order, a section at a time.

The catalog at learn/plans/ lists every plan beside the 6-step guides (site/home.toml [[routes]]); each plan
has its own page, learn/plans/<id>.md, drawn by the study-plan widget. plans.toml holds note paths and words
only. Titles, minutes, topics and every count come from the notes, and problems() stops the build when a path
has no page in either language, belongs to no topic or repeats, or when the number in a plan's name no longer
matches its length.

library.js marks the rows the way the topic pages mark theirs (read, half read), counts what this browser has
read and points the button at the first note not yet read. None of that shows until one of the plan's notes
has been opened here; without JavaScript every row, link and count is still on the page.
"""
from __future__ import annotations

import html
import re
import tomllib
from pathlib import Path

import interview

HERE = Path(__file__).resolve().parent
FOLDER = "learn/plans"
CATALOG = f"{FOLDER}/README.md"
LABEL_EVERY = 5          # the route line names every fifth stop and the last one

WORDS = {
    "zh": {"plans": "学习计划", "intro": "每个计划是一串排好顺序的笔记，照着读就行。读到哪儿，只记在这个浏览器里。",
           "in_order": "按顺序读", "interview": "面试复习", "practice": "动手练习", "for": "适合谁", "after": "读完以后",
           "start": "开始：", "continue": "继续：", "again": "再读一遍：", "kept": "只保存在这个浏览器里",
           "sections": "各节", "progress": "进度和各节"},
    "en": {"plans": "Study plans",
           "intro": "Each plan is a list of notes in reading order. How far you got is kept in this browser only.",
           "in_order": "Read in order", "interview": "Interview review", "practice": "Worked practice", "for": "Who it is for", "after": "After this plan",
           "start": "Start: ", "continue": "Continue: ", "again": "Read again: ", "kept": "Kept in this browser only",
           "sections": "Sections", "progress": "Progress and sections"},
}


def load(path: Path = HERE / "plans.toml") -> list:
    return tomllib.loads(path.read_text(encoding="utf-8")).get("plan", [])


PLANS = load()


def page_of(plan) -> str:
    """A plan's own page, as a source path."""
    return f"{FOLDER}/{plan['id']}.md"


def plan_at(source: str, plans=None):
    """The plan whose page is this source path, or None."""
    return next((plan for plan in (PLANS if plans is None else plans) if page_of(plan) == source), None)


# the catalog, the plan pages and the interview list: they list other notes, so search finds them by title and headings only
SOURCES = {CATALOG, interview.SOURCE} | {page_of(plan) for plan in PLANS}


def notes(plan) -> list:
    """A plan's notes in reading order."""
    return [note for section in plan.get("section", []) for note in section.get("notes", [])]


def named_count(name: str):
    """The number written in a plan's name ("Core 75" -> 75), or None."""
    numbers = re.findall(r"\d+", name)
    return int(numbers[-1]) if numbers else None


def problems(plans, has_pages, topic_of) -> list:
    """Why the plans cannot be built, as readable lines (empty when they can). has_pages(note) says whether
    a note has a published page in both languages; topic_of(note) is its topic id, or None."""
    found, ids = [], set()
    for plan in plans:
        name = plan.get("id", "")
        if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name) or name in ids:
            found.append(f"plan id {name!r} is missing, malformed or used twice")
        ids.add(name)
        for key in ("zh", "en", "summary_zh", "summary_en", "for_zh", "for_en", "after_zh", "after_en"):
            if not str(plan.get(key, "")).strip():
                found.append(f"{name}: {key} is empty")
        if not plan.get("section"):
            found.append(f"{name}: no sections")
        section_ids = set()
        for section in plan.get("section", []):
            key = section.get("id", "")
            if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", key) or key in section_ids:
                found.append(f"{name}: section id {key!r} is missing, malformed or used twice")
            section_ids.add(key)
            for field in ("zh", "en", "line_zh", "line_en"):
                if not str(section.get(field, "")).strip():
                    found.append(f"{name}/{key}: {field} is empty")
            if not section.get("notes"):
                found.append(f"{name}/{key}: no notes")
        listed = notes(plan)
        seen = set()
        for note in listed:
            if note in seen:
                found.append(f"{name}: {note} is listed twice")
            seen.add(note)
            if not has_pages(note):
                found.append(f"{name}: {note} has no page in both languages")
            elif topic_of(note) is None:
                found.append(f"{name}: {note} belongs to no topic")
        for language in ("zh", "en"):
            said = named_count(plan.get(language, ""))
            if said is not None and said != len(listed):
                found.append(f"{name}: its {language} name says {said} but it lists {len(listed)} notes")
    return found


# --------------------------------------------------------------------------- #
# words and numbers
# --------------------------------------------------------------------------- #
def esc(value) -> str:
    return html.escape(str(value), quote=True)


def span(minutes: int, zh: bool) -> str:
    """Reading time as the topic pages give it: minutes under an hour, otherwise hours to the nearest half."""
    if minutes < 60:
        return f"约 {minutes} 分钟" if zh else f"about {minutes} min"
    hours = f"{round(minutes / 60 * 2) / 2:g}"
    return f"约 {hours} 小时" if zh else f"about {hours} h"


def note_count(count: int, zh: bool) -> str:
    return f"{count} 篇" if zh else f"{count} note" + ("" if count == 1 else "s")


def plan_meta(plan, rows, zh: bool) -> str:
    """"75 notes · 15 sections · about 12.5 h", counted from the rows."""
    sections = len(plan["section"])
    minutes = sum(row["minutes"] for row in rows)
    return " · ".join((note_count(len(rows), zh), f"{sections} 节" if zh else f"{sections} sections", span(minutes, zh)))


def summary(plan, zh: bool) -> str:
    return plan["summary_zh" if zh else "summary_en"].replace("{notes}", str(len(notes(plan))))


def tally(total: int, zh: bool, key: str = "", big: bool = False) -> str:
    """"x of N read" with x filled in by library.js; key names the section it counts ("" is the whole plan)."""
    done = f'<{"strong" if big else "span"} data-plan-done="{esc(key)}">0</{"strong" if big else "span"}>'
    return f"读完 {done} / {total} 篇" if zh else f"{done} of {total} read"


# --------------------------------------------------------------------------- #
# the plan page
# --------------------------------------------------------------------------- #
def route_html(plan, zh: bool) -> str:
    """One stop per section on a line, named at every fifth stop and the last. Decoration: the sections
    themselves follow, so screen readers skip it."""
    sections = plan["section"]
    last = len(sections) - 1
    stops, labels = [], []
    for index, section in enumerate(sections):
        at = f"{index / last:.4f}" if last else "0"
        stops.append(f'<span class="plan-stop" data-plan-stop="{esc(section["id"])}" style="--at:{at}"></span>')
        if index % LABEL_EVERY == 0 or index == last:
            edge = " is-first" if index == 0 else " is-last" if index == last else ""
            labels.append(f'<span class="plan-route-label{edge}" style="--at:{at}">{esc(section["zh" if zh else "en"])}</span>')
    return (f'<div class="plan-route" data-plan-route aria-hidden="true"><span class="plan-route-line"><i></i></span>'
            f'{"".join(stops)}{"".join(labels)}</div>')


def row_html(number: int, row: dict, zh: bool) -> str:
    unit = " 分钟" if zh else " min"
    return (f'<li><a class="plan-row" href="{esc(row["href"])}" data-plan-row data-progress-id="{esc(row["id"])}" '
            f'data-plan-label="{esc(row["short"])}"><span class="lib-mark" aria-hidden="true"></span>'
            f'<span class="plan-no">{number}</span><span class="plan-title">{esc(row["title"])}</span>'
            f'<span class="plan-facts"><span class="plan-topic">{esc(row["topic"])}</span>'
            f'<span class="plan-min">{row["minutes"]}{unit}</span></span></a></li>')


def plan_html(page_lang: str, plan, note, link) -> str:
    """A plan's page: its head (where it sits, what it promises, how long it is, who it is for, one button),
    a rail with this browser's progress and the sections, then the sections with their notes.
    note(source) gives a row's {href, title, short, minutes, topic, id} in the page's language;
    link(source) gives the address of a site page from this one."""
    zh = page_lang == "zh"
    words = WORDS["zh" if zh else "en"]
    lang = "zh" if zh else "en"
    rows = {source: note(source) for source in notes(plan)}
    total = len(rows)
    first = rows[notes(plan)[0]]
    head = (f'<header class="plan-head">'
            f'<nav class="plan-crumbs" aria-label="{esc(words["plans"])}"><a href="{esc(link(CATALOG))}">{esc(words["plans"])}</a>'
            f'<span aria-hidden="true">›</span></nav>'
            f'<h1>{esc(plan[lang])}</h1>'
            f'<p class="plan-promise">{esc(summary(plan, zh))}</p>'
            f'<p class="plan-meta">{esc(plan_meta(plan, list(rows.values()), zh))}</p>'
            f'{route_html(plan, zh)}'
            f'<dl class="plan-fit"><div><dt>{esc(words["for"])}</dt><dd>{esc(plan["for_" + lang])}</dd></div>'
            f'<div><dt>{esc(words["after"])}</dt><dd>{esc(plan["after_" + lang])}</dd></div></dl>'
            f'<a class="plan-go" href="{esc(first["href"])}" data-plan-go data-start="{esc(words["start"])}" '
            f'data-continue="{esc(words["continue"])}" data-again="{esc(words["again"])}">'
            f'<span data-plan-go-label>{esc(words["start"] + first["short"])}</span><span aria-hidden="true">→</span></a>'
            f'</header>')
    index = []
    for number, section in enumerate(plan["section"], 1):
        count = len(section["notes"])
        index.append(f'<li><a class="plan-index-link" href="#{esc(section["id"])}" data-plan-index="{esc(section["id"])}"><span class="plan-n">{number}</span>'
                     f'<span class="plan-index-name">{esc(section[lang])}</span><span class="plan-index-count">'
                     f'<span data-plan-progress hidden><span data-plan-done="{esc(section["id"])}">0</span>/</span>{count}</span></a></li>')
    rail = (f'<aside class="plan-rail" aria-label="{esc(words["progress"])}">'
            f'<div class="plan-tally" data-plan-progress hidden><p class="plan-count">{tally(total, zh, big=True)}</p>'
            f'<span class="plan-bar" data-plan-bar><i></i></span><p class="plan-kept">{esc(words["kept"])}</p></div>'
            f'<nav class="plan-index" aria-label="{esc(words["sections"])}"><ol>{"".join(index)}</ol></nav></aside>')
    sections, number = [], 0
    for position, section in enumerate(plan["section"], 1):
        items = []
        for source in section["notes"]:
            number += 1
            items.append(row_html(number, rows[source], zh))
        here = [rows[source] for source in section["notes"]]
        minutes = sum(row["minutes"] for row in here)
        meta = f'{note_count(len(here), zh)} · {minutes}{" 分钟" if zh else " min"}'
        key = esc(section["id"])
        sections.append(f'<section class="plan-section" id="{key}" data-plan-section="{key}" aria-labelledby="{key}-title">'
                        f'<div class="plan-section-head"><h2 id="{key}-title"><span class="plan-n">{position}</span> {esc(section[lang])}</h2>'
                        f'<p class="plan-section-meta">{meta}<span data-plan-progress hidden> · {tally(len(here), zh, section["id"])}</span></p>'
                        f'<p class="plan-line">{esc(section["line_" + lang])}</p></div>'
                        f'<ol class="plan-rows">{"".join(items)}</ol></section>')
    return (f'<div class="study-plan" data-study-plan="{esc(plan["id"])}">{head}{rail}'
            f'<div class="plan-sections">{"".join(sections)}</div></div>')


# --------------------------------------------------------------------------- #
# the catalog
# --------------------------------------------------------------------------- #
def steps(path: Path) -> int:
    """A guide's steps: its h2 sections, as the guide page counts them."""
    text = re.sub(r"^(`{3,}|~{3,}).*?^\1", "", path.read_text(encoding="utf-8"), flags=re.S | re.M)
    return len(re.findall(r"^## ", text, flags=re.M))


def catalog_html(page_lang: str, plans, guides, note, link) -> str:
    """learn/plans/: the plans, the interview list (site/interview.py), then the worked guides. guides are (name, line, steps, source) in the page's
    language; note and link as for plan_html."""
    zh = page_lang == "zh"
    words = WORDS["zh" if zh else "en"]
    lang = "zh" if zh else "en"
    rows = []
    for plan in plans:
        listed = [note(source) for source in notes(plan)]
        ids = " ".join(row["id"] for row in listed)
        rows.append(f'<li><a class="plan-card" href="{esc(link(page_of(plan)))}" data-plan-notes="{esc(ids)}">'
                    f'<span class="plan-card-name">{esc(plan[lang])}</span>'
                    f'<span class="plan-card-meta">{esc(plan_meta(plan, listed, zh))}'
                    f'<span data-plan-progress hidden> · {tally(len(listed), zh)}</span></span>'
                    f'<span class="plan-card-line">{esc(summary(plan, zh))}</span></a></li>')
    practice = []
    for name, line, count, source in guides:
        practice.append(f'<li><a class="plan-card" href="{esc(link(source))}"><span class="plan-card-name">{esc(name)}</span>'
                        f'<span class="plan-card-meta">{f"{count} 步" if zh else f"{count} steps"}</span>'
                        f'<span class="plan-card-line">{esc(line)}</span></a></li>')
    return (f'<div class="plan-catalog"><header class="plan-head"><h1>{esc(words["plans"])}</h1>'
            f'<p class="plan-promise">{esc(words["intro"])}</p></header>'
            f'<section class="plan-group" aria-labelledby="plans-in-order"><h2 id="plans-in-order">{esc(words["in_order"])}</h2>'
            f'<ul class="plan-cards">{"".join(rows)}</ul></section>'
            f'<section class="plan-group" aria-labelledby="plans-interview"><h2 id="plans-interview">{esc(words["interview"])}</h2>'
            f'<ul class="plan-cards">{interview.card_html(page_lang, link(interview.SOURCE))}</ul></section>'
            f'<section class="plan-group" aria-labelledby="plans-practice"><h2 id="plans-practice">{esc(words["practice"])}</h2>'
            f'<ul class="plan-cards">{"".join(practice)}</ul></section></div>')


# --------------------------------------------------------------------------- #
# a note read inside a plan
# --------------------------------------------------------------------------- #
# The plan's own links (its page, the home card, the All notes block) open a note with ?plan=<id>. The note's
# page carries, beside its topic line and its topic's turns, a line and turns for each plan it is in; they show
# only when the address names that plan (the first script in template.html sets <html data-plan> and marks them,
# plan-context.css swaps them in). Without the query, or without JavaScript, the note reads as before.
PLAN_QUERY = "plan"


def carry(href: str, plan) -> str:
    """A link that keeps the reader inside the plan: href with ?plan=<id>, before any #fragment."""
    path, mark, fragment = href.partition("#")
    joiner = "&" if "?" in path else "?"
    return f"{path}{joiner}{PLAN_QUERY}={plan['id']}{mark}{fragment}"


def place(plan, source: str):
    """Where a note sits in a plan: (section number from 1, section, number from 1, previous, next) with
    sources for previous and next (None at the ends), or None when the note is not in the plan."""
    order = notes(plan)
    if source not in order:
        return None
    at = order.index(source)
    number, section = next((n, s) for n, s in enumerate(plan["section"], 1) if source in s["notes"])
    return (number, section, at + 1, order[at - 1] if at else None, order[at + 1] if at + 1 < len(order) else None)


def context_words(plan, number: int, total: int, zh: bool) -> dict:
    name = plan["zh" if zh else "en"]
    if zh:
        return {"label": f"学习计划：{name}", "count": f"第 {number} / {total} 篇", "prev": "上一篇", "next": "下一篇",
                "prev_in": f"{name}里的上一篇：", "next_in": f"{name}里的下一篇：", "all": f"全部 {total} 篇",
                "turn": f"在{name}里继续", "turn_prev": "← 上一篇 · 第 {n} 篇", "turn_next": "→ 下一篇 · 第 {n} 篇"}
    return {"label": f"Study plan: {name}", "count": f"{number} of {total}", "prev": "Previous", "next": "Next",
            "prev_in": f"Previous in {name}: ", "next_in": f"Next in {name}: ", "all": f"all {total} notes",
            "turn": f"Continue in {name}", "turn_prev": f"← Previous in {name} · {{n}}", "turn_next": f"→ Next in {name} · {{n}}"}


def context_html(page_lang: str, plan, where, plan_href: str, step) -> str:
    """The line above a note's title while it is read inside the plan: the plan, a tick per section up to
    this one, the section, the note's number, and the previous and next notes. where is place(); plan_href
    the plan page's address at this note's section; step(source) gives (href with the plan kept, title)."""
    zh = page_lang == "zh"
    lang = "zh" if zh else "en"
    section_number, section, number, previous, following = where
    words = context_words(plan, number, len(notes(plan)), zh)
    ticks = "".join(f'<i{" class=on" if n <= section_number else ""}></i>' for n in range(1, len(plan["section"]) + 1))
    steps = []
    for kind, source in (("prev", previous), ("next", following)):
        if not source:
            continue
        href, title = step(source)
        arrow = f'<span aria-hidden="true">{"←" if kind == "prev" else "→"}</span>'
        word = f'<span class="plan-context-word">{esc(words[kind])}</span>'
        steps.append(f'<a href="{esc(href)}" data-plan-step="{kind}" title="{esc(title)}" aria-label="{esc(words[kind + "_in"] + title)}">'
                     f'{arrow + word if kind == "prev" else word + arrow}</a>')
    return (f'<nav class="plan-context" data-plan-context="{esc(plan["id"])}" aria-label="{esc(words["label"])}">'
            f'<a class="plan-context-name" href="{esc(plan_href)}"><b>{esc(plan[lang])}</b>'
            f'<span class="plan-context-ticks" aria-hidden="true">{ticks}</span>'
            f'<span class="plan-context-section">{esc(section[lang])}</span>'
            f'<span class="plan-context-count">{esc(words["count"])}</span></a>'
            f'<span class="plan-context-steps">{"".join(steps)}</span></nav>')


def turn_html(page_lang: str, plan, where, plan_href: str, step) -> str:
    """The note's last turn while it is read inside the plan: the plan's previous and next notes instead of
    the topic's. Arguments as for context_html."""
    zh = page_lang == "zh"
    lang = "zh" if zh else "en"
    section_number, section, number, previous, following = where
    words = context_words(plan, number, len(notes(plan)), zh)
    items = []
    for kind, source, n in (("prev", previous, number - 1), ("next", following, number + 1)):
        if not source:
            items.append('<span class="page-turn-empty"></span>')
            continue
        href, title = step(source)
        items.append(f'<a class="page-turn-{kind}" href="{esc(href)}"><small>{esc(words["turn_" + kind].format(n=n))}</small>'
                     f'<strong>{esc(title)}</strong></a>')
    context = (f'<div class="page-turn-context"><a href="{esc(plan_href)}">{esc(plan[lang])} · {esc(section[lang])}'
               f'<span> · {esc(words["all"])}</span></a></div>')
    return (f'<nav class="page-turn plan-turn" data-plan-context="{esc(plan["id"])}" aria-label="{esc(words["turn"])}">'
            f'{context}{"".join(items)}</nav>')
