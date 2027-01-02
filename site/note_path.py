"""A visible path through a note, from markers its author writes in the markdown (EDITORIAL.md).

    <!-- path:step -->      under an h2: a step on the note's main path, numbered, with its minutes
    <!-- path:optional -->  under an h2: an optional section, folded below the main path
    <!-- path:result -->    before a paragraph: the result of a worked step, in a box
    <!-- path:turn -->      before a paragraph: a question for the reader, in a box; a <details>
                            right after it becomes its answer, behind a button that keeps the
                            details' own summary ("Show the answer" when it has none)

The markers are HTML comments, so the note reads the same on GitHub. A note with no markers is left
as it is. Which sections are optional and which lines are results is the author's call: nothing
here guesses it from the text. The only thing read from the text is a run of numbered h3 headings
("### 1. …", "### 2. …") inside a marked section, which becomes a stepper.

shape() rewrites the rendered body; road_html() and bar_html() draw the path in the note's head;
build.toc_html marks the rail from the same record. static/note-path.js follows the reader along it.
"""
import html
import re

MARKER = re.compile(r"<!--\s*path:([a-z-]+)\s*-->")
KINDS = ("step", "optional", "result", "turn")
TEXT = {
    "en": dict(step="Step {i} / {n}", of="Step {i} of {n}", min="{m} min", main="{m} min on the main path",
               optional="Optional · {m} min", more="+{n} optional", label="Optional", done="Main path done",
               fork_b="Main path done.", fork="The rest is optional. Open what you need.",
               result="Result", turn="Your turn", show="Show the answer", road="This note’s path",
               stop="Step {i}: {title}", rest="Optional sections", contents="On this page", top="Back to the top"),
    "zh": dict(step="第 {i} / {n} 步", of="第 {i} / {n} 步", min="{m} 分钟", main="主线约 {m} 分钟",
               optional="选读 · {m} 分钟", more="+{n} 节选读", label="选读", done="主线读完了",
               fork_b="主线读完了。", fork="下面是选读，按需要打开。",
               result="结果", turn="你来试试", show="看答案", road="这篇的路线",
               stop="第 {i} 步：{title}", rest="选读小节", contents="本页目录", top="回到开头"),
}

# blocks whose insides are not the note's own sections: an h2 or h3 inside one of them is left alone
BLOCK = re.compile(r"<(/?)(div|details|figure|section|aside|blockquote|table|ol|ul)\b[^>]*>")
# a heading with the empty anchors just above it (old links: <a id> from the build, <span id> written in the source)
H2_HEAD = re.compile(r'((?:(?:<a id="[^"]*"></a>|<p><span id="[^"]*"></span></p>)\s*)*)(<h2 id="([^"]+)"[^>]*>(.*?)</h2>)'
                     r'(\s*<p class="sec-line"><span>[^<]*</span>(.*?)</p>)?(\s*<!--\s*path:(step|optional)\s*-->)?', re.S)
NUMBERED = re.compile(r'<h3 id="([^"]+)"([^>]*)>\s*(\d+)[.、．]\s*(.*?)</h3>', re.S)


class PathError(ValueError):
    pass


def unfenced(markdown: str) -> str:
    return re.sub(r"^ {0,3}(`{3,}|~{3,})[^\n]*\n.*?^ {0,3}\1[ \t]*$", "", markdown, flags=re.S | re.M)


def markers(markdown: str) -> list:
    """The note's markers in order: the Chinese and English notes must carry the same sequence."""
    return MARKER.findall(unfenced(markdown))


def section_sources(markdown: str, ids=()) -> dict:
    """Each h2 section's markdown, by its heading id: the {#id} written on the heading, or, when the
    note's h2 lines and `ids` (the rendered h2 ids, in order) line up one to one, the id it renders with."""
    text = re.sub(r"^ {0,3}(`{3,}|~{3,})[^\n]*\n.*?^ {0,3}\1[ \t]*$",
                  lambda m: re.sub(r"(?m)^##", "\0", m.group(0)), markdown, flags=re.S | re.M)
    parts = [part.replace("\0", "##") for part in re.split(r"(?m)^(?=## )", text)[1:]]
    out = dict(zip(ids, parts)) if len(ids) == len(parts) else {}
    for part in parts:
        hit = re.match(r"## .*?\{#([^}\s]+)\}", part)
        if hit:
            out[hit.group(1)] = part
    return out


def top_level(fragment: str, pattern: re.Pattern) -> list:
    """Matches of `pattern` that sit at the top of `fragment`, not inside a block (BLOCK)."""
    depth, hits, pos = 0, [], 0
    tags = list(BLOCK.finditer(fragment))
    for match in pattern.finditer(fragment):
        while pos < len(tags) and tags[pos].start() < match.start():
            depth += -1 if tags[pos].group(1) else 1
            pos += 1
        if depth == 0:
            hits.append(match)
    return hits


def balanced(fragment: str) -> bool:
    depth = 0
    for tag in BLOCK.finditer(fragment):
        depth += -1 if tag.group(1) else 1
        if depth < 0:
            return False
    return depth == 0


def boxes(body: str, t: dict) -> str:
    """Result and Your turn boxes. Each marker must stand right before the paragraph it marks."""
    def result(m):
        return (f'<div class="path-result"><span class="path-label">{t["result"]}</span>'
                f'<p{m.group(1)}>{m.group(2)}</p></div>')
    body = re.sub(r"<!--\s*path:result\s*-->\s*<p\b([^>]*)>(.*?)</p>", result, body, flags=re.S)

    def turn(m):
        question = m.group(1).strip()
        whole = re.fullmatch(r"<strong>(.*)</strong>", question, re.S)
        if whole and "<strong>" not in whole.group(1):
            question = whole.group(1)
        answer = ""
        if m.group(2):
            content = m.group(4)
            if "<details" in content:
                raise PathError("a path:turn answer cannot hold another <details>")
            label = m.group("label").strip() or t["show"]     # the author's own summary, when there is one
            answer = (f'<details class="path-reveal"><summary>{label}<span class="path-chev" aria-hidden="true"></span>'
                      f'</summary><div class="path-answer">{content}</div></details>')
        return (f'<div class="path-turn"><span class="path-label">{t["turn"]}</span>'
                f'<p class="path-question">{question}</p>{answer}</div>')
    body = re.sub(r"<!--\s*path:turn\s*-->\s*<p>(.*?)</p>(\s*<details>\s*<summary>(?P<label>.*?)</summary>(.*?)</details>)?",
                  turn, body, flags=re.S)
    left = re.search(r"<!--\s*path:(result|turn)\s*-->", body)
    if left:
        raise PathError(f"path:{left.group(1)} must stand right before a paragraph")
    return body


def stepper(content: str) -> str:
    """A run of numbered h3 headings (1., 2., 3. …, at least two) becomes a vertical stepper: each step
    holds its heading and what follows it, up to the next h3 or the end of the section."""
    cuts = [m.start() for m in top_level(content, re.compile(r"<h3\b"))]
    if len(cuts) < 2:
        return content
    pieces = [content[:cuts[0]]] + [content[a:b] for a, b in zip(cuts, cuts[1:] + [len(content)])]
    out, run = [pieces[0]], []

    def flush():
        if len(run) >= 2:
            items = []
            for number, piece, m in run:
                rest = piece[m.end():]
                items.append(f'<li class="path-s"><span class="path-s-node" aria-hidden="true">{number}</span>'
                             f'<div class="path-s-body path-body"><h3 id="{m.group(1)}"{m.group(2)}>'
                             f'<span class="path-s-number">{number}. </span>{m.group(4)}</h3>{rest}</div></li>')
            out.append(f'<ol class="path-steps">{"".join(items)}</ol>')
        else:
            out.extend(piece for _, piece, _ in run)
        run.clear()

    for piece in pieces[1:]:
        m = NUMBERED.match(piece)
        number = int(m.group(3)) if m else None
        if m and balanced(piece) and number == (run[-1][0] + 1 if run else 1):
            run.append((number, piece, m))
            continue
        flush()
        if m and balanced(piece) and number == 1:
            run.append((number, piece, m))
        else:
            out.append(piece)
    flush()
    return "".join(out)


def shape(body: str, lang: str, markdown: str, minutes, plain, lines=None, ids=()) -> tuple:
    """The body with its path drawn in, and the path's record (None for a note without markers).
    `minutes` counts a piece of markdown the way the note head does (build.reading_minutes); `plain`
    reads a heading as one line of text, inline maths included (build.search_prose: √d_k); `lines`
    gives a section's one-line summary as HTML (site/glance), shown on its folded card; `ids` are the
    note's rendered h2 ids in order, which tie each section to its markdown when its heading has no {#id}."""
    lines = lines or {}
    found = MARKER.findall(body)
    if not found:
        return body, None
    unknown = sorted(set(found) - set(KINDS))
    if unknown:
        raise PathError(f"unknown path marker(s): {', '.join(unknown)}")
    t = TEXT[lang]
    body = boxes(body, t)
    heads = top_level(body, H2_HEAD)
    stray = [m for m in re.finditer(r"<!--\s*path:(step|optional)\s*-->", body)
             if not any(h.start(7) <= m.start() < h.end(7) for h in heads if h.group(7))]
    if stray:
        raise PathError("path:step and path:optional must stand right under an h2 heading")
    if not heads:
        return body, None
    sources = section_sources(markdown, ids)
    sections = []
    for k, head in enumerate(heads):
        end = heads[k + 1].start() if k + 1 < len(heads) else len(body)
        kind = head.group(8)
        if kind and head.group(3) not in sources:
            raise PathError(f"cannot find the markdown of the marked section “{plain(head.group(4))}”: give its heading an explicit {{#id}}")
        if kind and not balanced(body[head.end():end]):
            raise PathError(f"the marked section #{head.group(3)} does not close its own blocks")
        sections.append(dict(kind=kind, id=head.group(3), anchors=head.group(1), h2=head.group(2),
                             title=head.group(4), line=head.group(6), secline=head.group(5) or "",
                             rest=body[head.end():end], start=head.start()))
    steps = [s for s in sections if s["kind"] == "step"]
    optional = [s for s in sections if s["kind"] == "optional"]
    if len(steps) < 2:
        raise PathError("a path needs at least two path:step sections")
    for s in steps + optional:
        s["minutes"] = minutes(sources[s["id"]])
    main = minutes("\n".join(sources[s["id"]] for s in steps))
    last_step = sections.index(steps[-1])
    fork_at = next((i for i, s in enumerate(sections) if s["kind"] == "optional" and i > last_step), None)

    out = [body[:heads[0].start()]]
    n = len(steps)
    for i, s in enumerate(sections):
        if i == fork_at:
            out.append(f'<div class="path-fork" id="path-optional"><p><b>{t["fork_b"]}</b> {t["fork"]}</p></div>')
        if s["kind"] == "step":
            number = steps.index(s) + 1
            out.append(f'{s["anchors"]}<div class="path-badge" data-path-step="{number}" '
                       f'data-path-title="{html.escape(plain(s["title"]), quote=True)}">'
                       f'<span class="path-badge-step">{t["step"].format(i=number, n=n)}</span>'
                       f'<span class="path-badge-min">{t["min"].format(m=s["minutes"])}</span></div>'
                       f'{s["h2"]}{s["secline"]}{stepper(s["rest"])}')
        elif s["kind"] == "optional":
            text = s["line"] or lines.get(s["id"], "")
            line = f'<span class="path-opt-line">{text}</span>' if text else ""
            anchors = re.sub(r'<p>(<span id="[^"]*"></span>)</p>\s*', r"\1", s["anchors"])     # no paragraph in a summary
            out.append(f'<details class="path-opt" data-path-opt="{s["id"]}"><summary>{anchors}'
                       f'<span class="path-opt-tag">{t["optional"].format(m=s["minutes"])}</span>{s["h2"]}{line}'
                       f'<span class="path-opt-chev" aria-hidden="true"></span></summary>'
                       f'<div class="path-opt-body path-body">{stepper(s["rest"])}</div></details>')
        else:
            out.append(body[s["start"]:sections[i + 1]["start"] if i + 1 < len(sections) else len(body)])
    record = dict(steps=[dict(id=s["id"], title=plain(s["title"]), minutes=s["minutes"]) for s in steps],
                  optional=[s["id"] for s in optional], main_minutes=main, fork=fork_at is not None,
                  rest=[s["id"] for s in sections[fork_at:] if s["kind"] == "optional"] if fork_at is not None else [])
    return "".join(out), record


def road_html(path: dict, lang: str) -> str:
    """The note's path in its head: where the reader is, the main steps as numbered stops, the optional rest."""
    if not path:
        return ""
    t = TEXT[lang]
    steps, n = path["steps"], len(path["steps"])
    stops = "".join(
        f'<li data-path-stop="{i}"><a href="#{html.escape(s["id"], quote=True)}" '
        f'aria-label="{html.escape(t["stop"].format(i=i, title=s["title"]), quote=True)}" '
        f'title="{html.escape(s["title"], quote=True)}"><i aria-hidden="true">{i}</i></a></li>'
        for i, s in enumerate(steps, 1))
    rest = ""
    if path["fork"]:
        count = len(path["rest"])
        rest = (f'<li class="path-stop-rest"><a href="#path-optional" aria-label="{t["rest"]}">'
                f'<i aria-hidden="true"></i><span>{t["more"].format(n=count)}</span></a></li>')
    return (f'<nav class="path-road" aria-label="{t["road"]}" data-path-road data-path-of="{html.escape(t["of"], quote=True)}" '
            f'data-path-done="{html.escape(t["done"], quote=True)}">'
            f'<p class="path-road-text"><b data-path-label>{t["of"].format(i=1, n=n)}</b>'
            f'<span class="path-road-title" data-path-name>{html.escape(steps[0]["title"])}</span>'
            f'<span class="path-road-min">{t["main"].format(m=path["main_minutes"])}</span></p>'
            f'<ol class="path-road-stops">{stops}{rest}</ol></nav>')


def bar_html(path: dict, name: str, lang: str) -> str:
    """The slim bar that keeps the path in view once the head has scrolled away (note-path.js). On a screen without
    the rail, the whole bar is a button that opens the rail's contents under it."""
    if not path:
        return ""
    t = TEXT[lang]
    stops = "".join(f'<li data-path-stop="{i}"><i></i></li>' for i in range(1, len(path["steps"]) + 1))
    rest = '<li class="path-stop-rest"><i></i></li>' if path["fork"] else ""
    return (f'<div class="path-bar" data-path-bar><div class="path-bar-in">'
            f'<b class="path-bar-name" aria-hidden="true">{html.escape(name)}</b><ol class="path-bar-stops" aria-hidden="true">{stops}{rest}</ol>'
            f'<span class="path-bar-step" data-path-label aria-hidden="true"></span><span class="path-bar-title" data-path-name aria-hidden="true"></span>'
            f'<button type="button" class="path-bar-open" data-path-open aria-expanded="false" aria-controls="path-contents" aria-label="{t["contents"]}">'
            f'<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m6 9 6 6 6-6"/></svg></button></div>'
            f'<nav class="path-contents" id="path-contents" aria-label="{t["contents"]}" data-path-contents hidden>'
            f'<a class="path-contents-top" href="#content">{t["top"]}</a></nav><div class="path-cover" data-path-cover hidden></div></div>')


def toc_marks(path: dict, lang: str) -> dict:
    """For the rail: each marked section's class (the Optional label goes before the first section of
    the optional rest, path["rest"])."""
    if not path:
        return {}
    marks = {s["id"]: f' class="toc-step" data-path-stop="{i}"' for i, s in enumerate(path["steps"], 1)}
    for sid in path["optional"]:
        marks[sid] = ' class="toc-opt"'
    return marks
