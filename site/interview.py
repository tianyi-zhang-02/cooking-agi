"""Interview 50 (site/interview.toml): a list of common interview questions, each with an answer short enough to
say out loud, one follow-up and a link to the section of the note that derives it.

The page learn/plans/interview-50.md is drawn by the interview-plan widget with the study plans' head, rail and
rows (plans.css); interview.css adds the parts a question needs. Each question is a <details>, so without
JavaScript the page still opens every answer and follows every link. interview.js keeps which questions this
browser has marked as known, filters the list and picks one at random.
"""
from __future__ import annotations

import html
import re
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = "learn/plans/interview-50.md"
CATALOG = "learn/plans/README.md"
ID = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
TEXT = ("", "say_", "more_", "ask_", "reply_")

WORDS = {
    "zh": {"plans": "学习计划", "title": "八股必看 50 题",
           "promise": "大模型面试常见的基础题。每题先给一段能说出口的短答，再连到笔记里的推导。",
           "how": "怎么用", "how_line": "先自己讲一遍，再展开对答案。讲不顺的，点进笔记看推导。",
           "start": "开始：第 1 题", "continue": "继续：第 {n} 题", "again": "从头再过一遍", "random": "随机抽一题",
           "all": "全部", "left": "还没会的", "known": "会了", "kept": "只保存在这个浏览器里", "progress": "进度和各节",
           "sections": "各节", "filter": "筛选题目", "ask": "常被追问", "note": "看推导：", "again_one": "再看一遍",
           "got": "会了", "empty": "这里还没有题目。"},
    "en": {"plans": "Study plans", "title": "Interview 50",
           "promise": "Common fundamentals from LLM interviews. Each has a short answer you can say out loud, then a "
                      "link to the derivation in the notes.",
           "how": "How to use it", "how_line": "answer out loud first, then open the short answer. If you got stuck, "
                                               "follow the link to the note.",
           "start": "Start: question 1", "continue": "Continue: question {n}", "again": "Go through them again",
           "random": "Pick one at random", "all": "All", "left": "Not yet", "known": "Got it",
           "kept": "Kept in this browser only", "progress": "Progress and sections", "sections": "Sections",
           "filter": "Filter the questions", "ask": "Often asked next", "note": "See the derivation: ",
           "again_one": "Review again", "got": "Got it", "empty": "No questions here yet."},
}


def load(path: Path = HERE / "interview.toml") -> list:
    return tomllib.loads(path.read_text(encoding="utf-8")).get("section", [])


SECTIONS = load()


def questions(sections=None) -> list:
    return [q for section in (SECTIONS if sections is None else sections) for q in section.get("q", [])]


def problems(sections, has_page) -> list:
    """Why the page cannot be built, as readable lines (empty when it can). has_page(note, lang) says whether a
    note has a page in that language. Section anchors are checked once the notes are built (missing_sections)."""
    found, seen = [], set()
    for section in sections:
        name = section.get("id", "")
        if not ID.fullmatch(name) or name in seen:
            found.append(f"section id {name!r} is missing, malformed or used twice")
        seen.add(name)
        found += [f"{name}: {key} is empty" for key in ("zh", "en", "line_zh", "line_en") if not str(section.get(key, "")).strip()]
        if not section.get("q"):
            found.append(f"{name}: no questions")
    for q in questions(sections):
        name = q.get("id", "")
        if not ID.fullmatch(name) or name in seen:
            found.append(f"question id {name!r} is missing, malformed or used twice")
        seen.add(name)
        found += [f"{name}: {part}{lang} is empty" for lang in ("zh", "en") for part in TEXT
                  if not str(q.get(part + lang, "")).strip()]
        found += [f"{name}: {q.get('note')} has no {lang} page" for lang in ("zh", "en") if not has_page(q.get("note", ""), lang)]
        found += [f"{name}: also_{lang} must be a list of questions" for lang in ("zh", "en")
                  if not all(isinstance(line, str) and line.strip() for line in q.get("also_" + lang, []))]
        if "at" in q and len(q["at"]) != 2:
            found.append(f"{name}: at needs the Chinese and the English anchor")
    total = len(questions(sections))
    for lang in ("zh", "en"):
        said = int(re.findall(r"\d+", WORDS[lang]["title"])[-1])
        if said != total:
            found.append(f"the {lang} title says {said} but there are {total} questions")
    return found


def missing_sections(sections, headings) -> list:
    """Questions that point at a section their note does not have. headings(note, lang) is the set of section
    anchors on the note's built page."""
    return [f"{q['id']}: {q['note']} has no section #{anchor} in {lang}"
            for q in questions(sections) for lang, anchor in zip(("zh", "en"), q.get("at", ()))
            if anchor not in headings(q["note"], lang)]


def esc(value) -> str:
    return html.escape(str(value), quote=True)


def text(value: str) -> str:
    """Plain text with `code`."""
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", esc(value))


def meta(zh: bool, sections=None) -> str:
    sections = SECTIONS if sections is None else sections
    total = len(questions(sections))
    return f"{total} 题 · {len(sections)} 节" if zh else f"{total} questions · {len(sections)} sections"


def tally(total: int, zh: bool, key: str = "", big: bool = False) -> str:
    tag = "strong" if big else "span"
    done = f'<{tag} data-iq-done="{esc(key)}">0</{tag}>'
    return f"会了 {done} / {total} 题" if zh else f"Got {done} of {total}"


def question_html(number: int, q: dict, lang: str, link) -> str:
    """link(q) gives (address of the note's section, the note's short title)."""
    words = WORDS[lang]
    href, title = link(q)
    return (f'<li><details class="iq" id="{esc(q["id"])}" data-iq="{esc(q["id"])}">'
            f'<summary class="plan-row"><span class="lib-mark" aria-hidden="true"></span><span class="plan-no">{number}</span>'
            f'<span class="plan-title">{text(q[lang])}</span><span class="iq-more" aria-hidden="true"></span></summary>'
            f'<div class="iq-answer"><p class="iq-say">{text(q["say_" + lang])}</p><p>{text(q["more_" + lang])}</p>'
            f'<div class="iq-follow"><p class="iq-follow-label">{esc(words["ask"])}</p>'
            f'<p class="iq-ask">{text(q["ask_" + lang])}</p><p>{text(q["reply_" + lang])}</p></div>'
            f'<div class="iq-foot"><a href="{esc(href)}">{esc(words["note"] + title)} <span aria-hidden="true">→</span></a>'
            f'<span class="iq-marks" data-iq-tools hidden><button type="button" data-iq-again>{esc(words["again_one"])}</button>'
            f'<button type="button" data-iq-got>{esc(words["got"])}</button></span></div></div></details></li>')


def page_html(page_lang: str, link, catalog: str, sections=None) -> str:
    zh = page_lang == "zh"
    lang = "zh" if zh else "en"
    words = WORDS[lang]
    sections = SECTIONS if sections is None else sections
    total = len(questions(sections))
    first = questions(sections)[0]
    head = (f'<header class="plan-head"><nav class="plan-crumbs" aria-label="{esc(words["plans"])}">'
            f'<a href="{esc(catalog)}">{esc(words["plans"])}</a><span aria-hidden="true">›</span></nav>'
            f'<h1>{esc(words["title"])}</h1><p class="plan-promise">{esc(words["promise"])}</p>'
            f'<p class="plan-meta">{esc(meta(zh, sections))}</p>'
            f'<dl class="plan-fit"><div><dt>{esc(words["how"])}</dt><dd>{esc(words["how_line"])}</dd></div></dl>'
            f'<div class="iq-actions"><a class="plan-go" href="#{esc(first["id"])}" data-iq-go data-continue="{esc(words["continue"])}" '
            f'data-again="{esc(words["again"])}"><span data-iq-go-label>{esc(words["start"])}</span><span aria-hidden="true">→</span></a>'
            f'<button type="button" class="iq-random" data-iq-tools data-iq-random hidden>{esc(words["random"])}</button></div></header>')
    index, body, number = [], [], 0
    for position, section in enumerate(sections, 1):
        key, count = esc(section["id"]), len(section["q"])
        index.append(f'<li><a class="plan-index-link" href="#{key}" data-iq-index="{key}"><span class="plan-n">{position}</span>'
                     f'<span class="plan-index-name">{esc(section[lang])}</span><span class="plan-index-count">'
                     f'<span data-iq-progress hidden><span data-iq-done="{key}">0</span>/</span>{count}</span></a></li>')
        rows = []
        for q in section["q"]:
            number += 1
            rows.append(question_html(number, q, lang, link))
        unit = f"{count} 题" if zh else f"{count} questions"
        body.append(f'<section class="plan-section" id="{key}" data-iq-section="{key}" aria-labelledby="{key}-title">'
                    f'<div class="plan-section-head"><h2 id="{key}-title"><span class="plan-n">{position}</span> {esc(section[lang])}</h2>'
                    f'<p class="plan-section-meta">{unit}</p><p class="plan-line">{esc(section["line_" + lang])}</p></div>'
                    f'<ol class="plan-rows" start="{number - count + 1}">{"".join(rows)}</ol></section>')
    rail = (f'<aside class="plan-rail" aria-label="{esc(words["progress"])}"><div class="plan-tally" data-iq-progress hidden>'
            f'<p class="plan-count">{tally(total, zh, big=True)}</p><span class="plan-bar" data-iq-bar><i></i></span>'
            f'<p class="plan-kept">{esc(words["kept"])}</p></div>'
            f'<nav class="plan-index" aria-label="{esc(words["sections"])}"><ol>{"".join(index)}</ol></nav></aside>')
    chips = "".join(f'<button type="button" data-iq-filter="{name}" aria-pressed="{"true" if name == "all" else "false"}">'
                    f'{esc(words[name])} <span data-iq-count="{name}">{0 if name == "known" else total}</span></button>'
                    for name in ("all", "left", "known"))
    tools = (f'<div class="iq-filter" role="group" aria-label="{esc(words["filter"])}" data-iq-tools hidden>{chips}</div>'
             f'<p class="iq-empty" data-iq-empty hidden>{esc(words["empty"])}</p>')
    return (f'<div class="study-plan interview-plan" data-interview-plan>{head}{rail}'
            f'<div class="plan-sections">{tools}{"".join(body)}</div></div>')


def card_html(page_lang: str, href: str) -> str:
    """The list's card in the study-plan catalog."""
    zh = page_lang == "zh"
    words = WORDS["zh" if zh else "en"]
    ids = " ".join(q["id"] for q in questions())
    return (f'<li><a class="plan-card" href="{esc(href)}" data-iq-card="{esc(ids)}"><span class="plan-card-name">{esc(words["title"])}</span>'
            f'<span class="plan-card-meta">{esc(meta(zh))}<span data-iq-progress hidden> · {tally(len(questions()), zh)}</span></span>'
            f'<span class="plan-card-line">{esc(words["promise"])}</span></a></li>')
