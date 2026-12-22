from html import escape


def _row(href, name, line, meta, anchors=(), meta_hidden=False):
    """One row of a home list: name, one line about it, and a short note on the right."""
    ids = "".join(f'<span id="{escape(anchor)}"></span>' for anchor in anchors)
    hidden = ' aria-hidden="true"' if meta_hidden else ""
    return (f'<li>{ids}<a href="{href}"><span class="row-name">{escape(name)}</span>'
            f'<span class="row-line">{escape(line)}</span><span class="row-meta"{hidden}>{escape(meta)}</span></a></li>')


def title(lang):
    return f'<h1 id="home-title">{"你想从哪儿开始？" if lang == "zh" else "Where would you like to start?"}</h1>'


def intro(lang, href):
    """The search box (static/search-desk.js puts it here) and, on narrow screens, the three reading entries."""
    zh = lang == "zh"
    return f"""
<div class="shelf-intro">
<nav class="shelf-actions" aria-label="{"阅读入口" if zh else "Reading options"}">
<a href="{href("topics/README.md")}">{"笔记目录" if zh else "Notes"}</a>
<a href="{href("learn/self-check.md")}">{"自测题" if zh else "Self-check"}</a>
<a id="shelf-resume" href="{href("my-reading.md")}"><span id="home-continue-title">{"我的阅读" if zh else "My reading"}</span><small class="resume-title" hidden></small></a>
</nav></div>"""


def study_paths(lang, routes, href):
    """The study paths as one list: name, what you do there, an arrow. Old anchors stay on their rows."""
    zh = lang == "zh"
    rows = []
    for route in routes:
        key = route["id"]
        anchors = ("_1", "home-start-title", key) if key == "start-here" else (key,)
        rows.append(_row(href(route["guide"]), route[lang], route["line_" + lang], "→", anchors, meta_hidden=True))
    return f"""
<section class="home-paths" aria-labelledby="home-paths-title">
<h2 id="home-paths-title">{"学习路线" if zh else "Study paths"}</h2>
<ul class="home-list">{"".join(rows)}</ul></section>"""


def topics(lang, tree, groups, href):
    """Every topic, always visible: name, its one-line summary and how many notes it holds."""
    zh = lang == "zh"
    by_id = {topic["id"]: topic for topic in tree}
    listed = [key for group in groups for key in group["topics"]]
    if len(set(listed)) != len(listed) or set(listed) != set(by_id):
        raise ValueError("The home shelves must list every topic exactly once.")
    shelves = []
    for group in groups:
        rows = []
        for key in group["topics"]:
            topic = by_id[key]
            name = "Transformer 架构" if zh and key == "transformer" else topic[lang]
            count = topic["count"]
            meta = f"{count} 篇" if zh else f"{count} note" + ("" if count == 1 else "s")
            rows.append(_row(href("topics/" + key + ".md"), name, topic["summary_" + lang], meta))
        shelves.append(f'<h3 class="home-group" id="{escape(group["id"])}">{escape(group[lang])}</h3>'
                       f'<ul class="home-list">{"".join(rows)}</ul>')
    return f"""
<section class="home-topics shelf-catalog" aria-labelledby="home-topics-title"><span id="_2"></span><span id="whats-inside"></span>
<h2 id="home-topics-title">{"全部专题" if zh else "All topics"}</h2>
{"".join(shelves)}</section>"""
