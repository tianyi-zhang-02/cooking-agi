"""The All notes list at topics/ (topics/README.md, <!-- widget:topic-catalog -->; build.topic_catalog_html gathers
what it needs). Top to bottom:

- the title, the three topic groups as cards that filter the list (each with what this browser has read), the
  topics as chips, and beside them a progress card: one square per note and the first study plan;
- a tool row: a filter box, the reading status (all, not started, reading, read) and the deep-dive switch;
- every note, one card per topic, in reading order: title, the question the note answers, reading time.

The page is drawn for someone who has read nothing yet; library.js (the All notes list) fills in this browser's
reading records, keeps the filters and writes the group or topic into the address (#shelf-<group>, #topic-<id>).
Deep dives stay folded under their core note until the switch is on (CSS only, so it works without scripts).
"""
from html import escape

import study_plans

TEXT = {
    "en": {"title": "All notes", "lede": "Every note in reading order. Pick a group or a topic, or show only what you haven't read.",
           "all": "All notes", "groups": "Topic groups", "topics": "Topics", "all_topics": "All topics",
           "meta": "{topics} topics · {notes} notes", "read": "read", "progress": "Your progress",
           "of": "of {total} read", "first": "Finish a note and its square fills in. Saved in this browser, no sign-in.",
           "squares": "One square per note, coloured by group; a filled square is a note you have read.",
           "filter": "Filter by title or question", "status": "Reading status", "any": "All", "unread": "Not started",
           "half": "Reading", "done": "Read", "deep": "Show deep dives", "shown": "{shown} of {total} notes",
           "deep_tag": "Deep dive", "deep_one": "+1 deep dive", "deep_many": "+{n} deep dives", "minutes": "{n} min",
           "topic_notes": "{n} notes", "topic_read": "{done} of {n} read", "open": "Open topic",
           "none": "No notes match these filters.", "clear": "Clear filters"},
    "zh": {"title": "全部笔记", "lede": "所有笔记按阅读顺序排列。可以按大类、专题筛选，也可以只看还没读的。",
           "all": "全部笔记", "groups": "专题大类", "topics": "专题", "all_topics": "全部专题",
           "meta": "{topics} 个专题 · {notes} 篇", "read": "已读", "progress": "阅读进度",
           "of": "/ {total} 篇已读", "first": "读完一篇，对应的小格就会填满。进度存在这个浏览器里，不用登录。",
           "squares": "每格一篇笔记，按大类着色；实心的是读完的笔记。",
           "filter": "按标题或问题筛选", "status": "阅读状态", "any": "全部", "unread": "未读", "half": "在读",
           "done": "已读", "deep": "显示深入阅读", "shown": "显示 {shown} / {total} 篇", "deep_tag": "深入阅读",
           "deep_one": "+1 篇深入阅读", "deep_many": "+{n} 篇深入阅读", "minutes": "{n} 分钟", "topic_notes": "{n} 篇",
           "topic_read": "已读 {done} / {n}", "open": "打开专题", "none": "没有符合这些条件的笔记。", "clear": "清除筛选"},
}
WAFFLE_ROWS = 7    # the progress card's squares fill seven rows, column by column
SEARCH = ('<svg class="nl-icon" width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" '
          'stroke-linecap="round" aria-hidden="true"><circle cx="11" cy="11" r="6.5"/><path d="m16 16 4 4"/></svg>')


def _esc(value) -> str:
    return escape(str(value), quote=True)


def _glyph(path: str, size: int) -> str:
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" '
            f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{path}</svg>')


def _count(text: str, key: str) -> str:
    """A number library.js keeps up to date, inside its words ("{done} of 25 read"). Keys are "total",
    "group-<id>" and "topic-<id>" (a group and a topic may share an id: systems)."""
    return escape(text).replace(escape("{done}"), f'<span data-notes-read="{_esc(key)}">0</span>')


def head(lang, shelves, topics, rows) -> str:
    """The title, the group cards and the topic chips."""
    t = TEXT[lang]
    cards = [(
        "all", t["all"], len(topics), len(rows))] + [
        (shelf["id"], shelf["name"], len(shelf["topics"]), sum(1 for row in rows if row["group"] == shelf["id"])) for shelf in shelves]
    buttons = "".join(
        f'<button type="button" class="nl-group" id="shelf-{_esc(key)}" data-group="{_esc(key)}" data-notes-group="{_esc(key)}" '
        f'aria-pressed="{"true" if key == "all" else "false"}"><span class="nl-group-name">{escape(name)}</span>'
        f'<span class="nl-group-meta">{escape(t["meta"].format(topics=count, notes=notes))}</span>'
        f'<span class="nl-bar" data-notes-bar="group-{_esc(key)}"></span>'
        f'<span class="nl-group-read">{_count((t["read"] + " {done}") if lang == "zh" else "{done} " + t["read"], "group-" + key)}</span></button>'
        for key, name, count, notes in cards)
    chips = [f'<button type="button" class="nl-chip" data-notes-topic="all" aria-pressed="true">{escape(t["all_topics"])}</button>']
    for shelf in shelves:
        for key in shelf["topics"]:
            topic = topics[key]
            chips.append(f'<button type="button" class="nl-chip" data-group="{_esc(shelf["id"])}" data-notes-topic="{_esc(key)}" '
                         f'aria-pressed="false">{_glyph(topic["glyph"], 16)}{escape(topic["short"])}<span>{topic["count"]}</span></button>')
    return (f'<header class="nl-head"><h1 id="all-notes">{escape(t["title"])}</h1><p class="nl-lede">{escape(t["lede"])}</p>'
            f'<div class="nl-groups" role="group" aria-label="{_esc(t["groups"])}">{buttons}</div>'
            f'<div class="nl-chips" role="group" aria-label="{_esc(t["topics"])}">{"".join(chips)}</div></header>')


def plan_block(lang, plan, rows, href) -> str:
    """The first study plan at the foot of the progress card: a data-study-plan root like the plan's page and the
    home's plan card, so library.js counts it and turns its link into Continue; its notes ride along hidden."""
    zh = lang == "zh"
    words = study_plans.WORDS[lang]
    listed = [rows[source] for source in study_plans.notes(plan)]
    first = listed[0]
    meta = " · ".join((study_plans.note_count(len(listed), zh), study_plans.span(sum(row["minutes"] for row in listed), zh)))
    hidden = "".join(
        f'<ol data-plan-section="{_esc(section["id"])}">'
        + "".join(f'<li><a href="{_esc(rows[source]["href"])}" data-plan-row data-progress-id="{_esc(rows[source]["id"])}" '
                  f'data-plan-label="{_esc(rows[source]["short"])}">{escape(rows[source]["title"])}</a></li>' for source in section["notes"])
        + "</ol>" for section in plan["section"])
    return (f'<div class="nl-plan" data-study-plan="{_esc(plan["id"])}">'
            f'<p class="nl-plan-name"><a class="nl-plan-link" href="{href(study_plans.page_of(plan))}">{escape(plan[lang])}</a>'
            f'<span class="nl-plan-meta">{escape(meta)}</span><span class="nl-plan-done" data-plan-progress hidden>'
            f'{study_plans.tally(len(listed), zh)}</span></p><span class="nl-bar" data-plan-bar></span>'
            f'<a class="nl-plan-go" href="{_esc(first["href"])}" data-plan-go data-start="{_esc(words["start"])}" '
            f'data-continue="{_esc(words["continue"])}" data-again="{_esc(words["again"])}"><span data-plan-go-label>'
            f'{escape(words["start"] + first["short"])}</span> <span aria-hidden="true">→</span></a>'
            f'<div hidden>{hidden}</div></div>')


def progress(lang, shelves, rows, plan) -> str:
    """How much of the site this browser has read: a count, one square per note (library.js draws them), the
    groups as the legend, and the first study plan."""
    t = TEXT[lang]
    legend = "".join(
        f'<li data-group="{_esc(shelf["id"])}"><i aria-hidden="true"></i>{escape(shelf["name"])}'
        f'<span><span data-notes-read="group-{_esc(shelf["id"])}">0</span>/{sum(1 for row in rows if row["group"] == shelf["id"])}</span></li>'
        for shelf in shelves)
    columns = -(-len(rows) // WAFFLE_ROWS)
    return (f'<section class="nl-progress" aria-labelledby="nl-progress-title"><div class="nl-progress-head">'
            f'<h2 id="nl-progress-title">{escape(t["progress"])}</h2>'
            f'<p class="nl-big"><strong data-notes-read="total">0</strong> {escape(t["of"].format(total=len(rows)))}</p>'
            f'<p class="nl-sub" data-notes-sub>{escape(t["first"])}</p></div>'
            f'<div class="nl-waffle" data-notes-waffle role="img" aria-label="{_esc(t["squares"])}" '
            f'style="--rows:{WAFFLE_ROWS};--columns:{columns}"></div><ul class="nl-legend">{legend}</ul>{plan}</section>')


def tools(lang, rows) -> str:
    """The filter box, the reading status with its counts, the deep-dive switch and how many notes show."""
    t = TEXT[lang]
    core = sum(1 for row in rows if not row["parent"])
    first = {"all": core, "unread": core, "half": 0, "done": 0}
    status = "".join(
        f'<button type="button" data-notes-status="{key}" aria-pressed="{"true" if key == "all" else "false"}">'
        f'{escape(t[name])}<span data-notes-count="{key}">{first[key]}</span></button>'
        for key, name in (("all", "any"), ("unread", "unread"), ("half", "half"), ("done", "done")))
    return (f'<div class="nl-tools"><label class="nl-filter">{SEARCH}<input type="search" data-notes-query '
            f'placeholder="{_esc(t["filter"])}" aria-label="{_esc(t["filter"])}" autocomplete="off"></label>'
            f'<div class="nl-seg" role="group" aria-label="{_esc(t["status"])}">{status}</div>'
            f'<label class="nl-switch"><input type="checkbox" data-notes-deep><span class="nl-track" aria-hidden="true"></span>'
            f'{escape(t["deep"])}</label><p class="nl-count" data-notes-shown aria-live="polite">'
            f'{escape(t["shown"].format(shown=core, total=len(rows)))}</p></div>')


def row_html(lang, row) -> str:
    t = TEXT[lang]
    deep = row["deep"] and not row["parent"]
    more = (f'<span class="nl-deep">{escape(t["deep_one"] if row["deep"] == 1 else t["deep_many"].format(n=row["deep"]))}</span>'
            if deep else "")
    tag = f'<span class="nl-tag">{escape(t["deep_tag"])}</span>' if row["parent"] else ""
    parent = f' data-deep-of="{_esc(row["parent"])}"' if row["parent"] else ""
    return (f'<li class="nl-row" data-note-row data-progress-id="{_esc(row["id"])}" data-topic="{_esc(row["topic"])}" '
            f'data-group="{_esc(row["group"])}"{parent}><a class="nl-link" href="{_esc(row["href"])}"><span class="nl-state"><i></i>'
            f'<span class="nl-said"></span></span><span class="nl-text"><span class="nl-title">{tag}'
            f'<span class="nl-name">{escape(row["title"])}</span>{more}</span><span class="nl-q">{escape(row["question"])}</span></span>'
            f'<span class="nl-min">{escape(t["minutes"].format(n=row["minutes"]))}</span>'
            f'<span class="nl-go" aria-hidden="true">→</span></a></li>')


def sections(lang, shelves, topics, rows) -> str:
    """One card per topic, the topics in group order, each topic's notes in reading order."""
    t = TEXT[lang]
    out = []
    for shelf in shelves:
        for key in shelf["topics"]:
            topic = topics[key]
            mine = [row for row in rows if row["topic"] == key]
            read = _count(t["topic_read"].replace("{n}", str(len(mine))), "topic-" + key)
            out.append(
                f'<section class="nl-topic" id="topic-{_esc(key)}" data-group="{_esc(shelf["id"])}" data-notes-section="{_esc(key)}" '
                f'aria-labelledby="nl-topic-{_esc(key)}"><header class="nl-topic-head"><span class="nl-tile">{_glyph(topic["glyph"], 20)}</span>'
                f'<h2 id="nl-topic-{_esc(key)}">{escape(topic["name"])}</h2><span class="nl-topic-meta">{escape(t["topic_notes"].format(n=len(mine)))}</span>'
                f'<span class="nl-topic-read"><span class="nl-bar" data-notes-bar="topic-{_esc(key)}"></span><span>{read}</span></span>'
                f'<a class="nl-open" href="{_esc(topic["href"])}">{escape(t["open"])} <span aria-hidden="true">→</span></a></header>'
                f'<ol>{"".join(row_html(lang, row) for row in mine)}</ol></section>')
    return f'<div class="nl-sections">{"".join(out)}</div>'


def page(lang, shelves, topics, rows, plan) -> str:
    """The whole list. shelves: [{id, name, topics}] in home.toml order; topics: id -> {name, short, count, glyph, href};
    rows: every note in reading order -> {id, topic, group, parent (its core note's id, or ""), deep, href, title,
    question, minutes}; plan: plan_block's HTML."""
    if sum(topic["count"] for topic in topics.values()) != len(rows):
        raise ValueError("notes_list: the topic counts and the listed notes disagree")
    t = TEXT[lang]
    return (f'<div class="notes-list" data-notes-list><div class="nl-top">{head(lang, shelves, topics, rows)}'
            f'{progress(lang, shelves, rows, plan)}</div>{tools(lang, rows)}{sections(lang, shelves, topics, rows)}'
            f'<p class="nl-none" data-notes-none hidden>{escape(t["none"])} '
            f'<button type="button" data-notes-clear>{escape(t["clear"])}</button></p></div>')
