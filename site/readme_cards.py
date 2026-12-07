"""README cards: an overview of what is inside (with the roadmap's now and next), and the people behind
the notes.

GitHub shows images, not scripts or site CSS, so the build writes standalone SVGs (light and dark,
both languages) into the deployed site and the README embeds them from there. The site rebuilds on
every push to main and once a day, so the cards follow the notes, site/milestones.toml and GitHub
without anyone editing the README.

Both cards are drawn like the site's home page: light grey tiles on GitHub's own page colour, sentence-case
sans type, grey labels, and one blue kept for links on the site (the cards have none, so they carry no blue).

People data comes from the GitHub API when it is reachable (CI has a token); avatars are embedded
as data URIs because an SVG shown as an image cannot load anything else. Offline, initials stand in.
"""
import base64
import html
import json
import os
import re
import tomllib
import urllib.error
import urllib.parse
import urllib.request


FONT = ("-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', 'PingFang SC', "
        "'Hiragino Sans GB', 'Microsoft YaHei', sans-serif")
WIDTH, GAP, INSET, RADIUS = 640, 10, 24, 18
DRAFT_MARK = "草稿，待审核"
# the site's tiles on GitHub's page: grey on white in the light theme, GitHub's own raised grey in the dark one
LIGHT = {"ink": "#1d1d1f", "muted": "#6e6e73", "rule": "#dcdce1", "tile": "#f5f5f7", "chip": "#ffffff", "ring": "#d2d2d7"}
DARK = {"ink": "#f5f5f7", "muted": "#a1a1a6", "rule": "#2d333b", "tile": "#161b22", "chip": "#0d1117", "ring": "#3a424d"}
PALETTES = {"light": LIGHT, "dark": DARK}
esc = lambda value: html.escape(str(value), quote=True)


def _pick(zh, chinese, english):
    return chinese if zh else english


def _width(text, size):
    """Rough rendered width, generous for Latin text because Windows and Linux fonts run wider
    than the Mac's; CJK glyphs are square."""
    return sum(size if ord(char) > 0x2E80 else size * 0.6 for char in text)


TOKEN = r"[A-Za-z0-9&().,:;/'’+\-·µ%]+|\s+|."


def wrap(text, max_width, size):
    """Greedy line wrap using the same rough glyph widths as the coverage chart."""
    tokens = re.findall(TOKEN, text)
    lines, line = [], ""
    for token in tokens:
        candidate = line + token
        if line and _width(candidate.rstrip(), size) > max_width and token not in CLOSING:
            lines.append(line.rstrip())
            line = token.lstrip()
        else:
            line = candidate
    if line.strip():
        lines.append(line.rstrip())
    return lines


CLOSING = set("，。、；：！？）》」,.;:!?)")


def _text(out, x, y, value, fill, size=13, weight=400, anchor="start", spacing=None, opacity=None):
    extra = (f' letter-spacing="{spacing}"' if spacing else "") + (f' opacity="{opacity}"' if opacity else "")
    out.append(f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" font-size="{size}" font-weight="{weight}" '
               f'text-anchor="{anchor}"{extra}>{esc(value)}</text>')


def _panel(width, height, title, desc, body):
    """The shared frame: nothing but the tiles the body draws, on a transparent ground."""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height:.0f}" width="{width}" '
            f'height="{height:.0f}" role="img" aria-labelledby="t d" font-family="{esc(FONT)}">'
            f'<title id="t">{esc(title)}</title><desc id="d">{esc(desc)}</desc>' + "".join(body) + "</svg>\n")


def _tile(out, x, y, width, height, colors):
    out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{height:.1f}" rx="{RADIUS}" fill="{colors["tile"]}"/>')


def _rule(out, x, y, width, colors):
    out.append(f'<line x1="{x:.1f}" x2="{x + width:.1f}" y1="{y:.1f}" y2="{y:.1f}" stroke="{colors["rule"]}"/>')


# ---------------------------------------------------------------- what's inside

def topic_rows(tree, sections):
    """{"topics": [(zh, en, notes)], "drafts": n}: the site's topics in home-page order, and how many
    notes still carry the draft mark."""
    drafts = 0
    for section in sections:
        for pair in section["pages"]:
            page = pair.get("zh") or pair.get("en")
            if page.kind not in {"index", "home"}:
                drafts += DRAFT_MARK in page.src.read_text(encoding="utf-8")[:600]
    return {"topics": [(topic["zh"], topic["en"], topic["count"]) for topic in tree], "drafts": drafts}


def overview_svg(data, milestones, lang, palette, built, signals):
    """One card for the README's "What's inside": three tiles for what the notes are checked and
    illustrated with (signals: {"reviewed", "figures", "paper"}; quality, not volume), one tile listing
    the topics, and one for the roadmap's now and next. Drafts are counted only while there are some."""
    zh, colors = lang == "zh", PALETTES[palette]
    out = []
    # what the notes are checked and illustrated with
    stats = [(str(signals["reviewed"]), _pick(zh, "篇中英文逐篇复核", "notes re-read in both languages")),
             (str(signals["figures"]), _pick(zh, "张交互与分步图解", "interactive figures")),
             (str(signals["paper"]), _pick(zh, "张论文原图", "figures from papers"))]
    stat_w = (WIDTH - GAP * (len(stats) - 1)) / len(stats)
    for i, (value, label) in enumerate(stats):
        x = i * (stat_w + GAP)
        _tile(out, x, 0, stat_w, 104, colors)
        _text(out, x + INSET, 50, value, colors["ink"], 32, 600, spacing="-.02em")
        for j, line in enumerate(wrap(label, stat_w - 2 * INSET, 13)[:2]):
            _text(out, x + INSET, 72 + j * 16, line, colors["muted"], 13)
    # the topics, in two columns: a name and how many notes
    top = 104 + GAP
    topics = data["topics"]
    half = (len(topics) + 1) // 2
    col_w = (WIDTH - 2 * INSET - 32) / 2
    rows, bottoms = [], []
    for column, group in enumerate((topics[:half], topics[half:])):
        x, y = INSET + column * (col_w + 32), top + 62
        for k, (name_zh, name_en, notes) in enumerate(group):
            if k:
                _rule(rows, x, y - 19, col_w, colors)
            lines = wrap(_pick(zh, name_zh, name_en), col_w - 44, 14)
            for j, line in enumerate(lines):
                _text(rows, x, y + j * 19, line, colors["ink"], 14, 600)
            _text(rows, x + col_w, y, _pick(zh, f"{notes} 篇", str(notes)), colors["muted"], 13, anchor="end")
            y += 19 * len(lines) + 19
        bottoms.append(y - 19)
    topics_h = max(bottoms) - top + INSET - 6
    _tile(out, 0, top, WIDTH, topics_h, colors)
    _text(out, INSET, top + 32, _pick(zh, "主题", "Topics"), colors["muted"], 13)
    out.extend(rows)
    # the roadmap's now and next, one item per line (labels in site/milestones.toml are kept short)
    y0 = top + topics_h + GAP
    road, y = [], y0 + 36
    for key, label_zh, label_en in (("now", "现在", "Now"), ("next", "接下来", "Next")):
        items = [_pick(zh, item["zh"], item["en"]) for item in milestones.get(key, [])]
        if not items:
            continue
        _text(road, INSET, y, _pick(zh, label_zh, label_en), colors["muted"], 13)
        for item in items:
            for line in wrap(item, WIDTH - 2 * INSET - 84, 14):
                _text(road, INSET + 84, y, line, colors["ink"], 14, 600 if key == "now" else 400)
                y += 22
        y += 10
    road_h = y - 10 - 22 - y0 + INSET + 4
    _tile(out, 0, y0, WIDTH, road_h, colors)
    out.extend(road)
    y = y0 + road_h + 26
    note = _pick(zh, f"{built} 构建 · 随网站每次部署更新", f"Built {built} · updated on every deploy")
    if data["drafts"]:
        note += _pick(zh, f"（{data['drafts']} 篇草稿待审核）", f" ({data['drafts']} in review)")
    _text(out, 2, y, note, colors["muted"], 12)
    notes_total = sum(n for *_, n in topics)
    title = _pick(zh, "内容一览", "What's inside")
    desc = _pick(zh, f"{len(topics)} 个主题和各自的篇数，共 {notes_total} 篇；以及现在和接下来在做的事。",
                 f"{len(topics)} topics with note counts, {notes_total} notes in all, and what is being worked on now and next.")
    return _panel(WIDTH, y + 8, title, desc, out)


def load_milestones(path):
    return tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


# ---------------------------------------------------------------- people

def _get(url, token=None, accept="application/vnd.github+json"):
    req = urllib.request.Request(url, headers={"Accept": accept, "User-Agent": "cooking-agi-site-build"})
    if token and url.startswith("https://api.github.com/"):
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=10) as r:
        return r.read()


def avatar_uri(login, cache):
    if not login:
        return None
    if login not in cache:
        try:
            data = _get(f"https://github.com/{urllib.parse.quote(login)}.png?size=96", accept="image/*")
            cache[login] = "data:image/png;base64," + base64.b64encode(data).decode("ascii")
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            cache[login] = None
    return cache[login]


def review_counts(repo, logins):
    """PRs each person has reviewed in the repo (GitHub search), or {} when the API is unreachable."""
    token, out = os.environ.get("GITHUB_TOKEN"), {}
    for login in logins:
        q = urllib.parse.quote(f"repo:{repo} is:pr reviewed-by:{login}")
        try:
            out[login] = json.loads(_get(f"https://api.github.com/search/issues?q={q}&per_page=1", token))["total_count"]
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError):
            return {}
    return out


def next_stops(outcomes):
    """[{"name", "logo": SVG text or None, "native": full colour?}] for each company in
    community/outcomes.json with a consented record, most frequent first. The card shows marks only,
    no counts; a company without a local mark is shown by name."""
    import company_icons
    from pathlib import Path
    counts, names = {}, outcomes.get("companies", {})
    for record in outcomes.get("records", []):
        if record.get("consent"):
            counts[record["company"]] = counts.get(record["company"], 0) + 1
    out = []
    for key, _ in sorted(counts.items(), key=lambda kv: -kv[1]):
        entry = company_icons.resolve(key, names.get(key, key)) or {}
        logo = None
        if entry.get("asset"):
            logo = (Path(company_icons.ROOT) / "site/static/company-icons" / entry["asset"]).read_text(encoding="utf-8")
        out.append({"name": entry.get("name") or names.get(key, key), "logo": logo, "native": bool(entry.get("native"))})
    return out


# AI collaborators have no avatar; their marks are drawn on a shaded disc (site/static/crew-icons/SOURCES.md)
AI_MARKS = {"Claude Code": "site/static/crew-icons/claude.svg", "Codex": "site/static/company-icons/openai.svg"}


def people_data(people, collaboration, repo, outcomes=None, today=None):
    """{"crew", "reviewers", "next"}. The crew is everyone with a commit or co-author credit, numbered
    CG 001, CG 002 ... by first participation and shown by GitHub username (AI collaborators by name)."""
    from datetime import date, datetime, timedelta, timezone
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    today = today or datetime.now(timezone.utc).date()
    monday = (today - timedelta(days=today.weekday())).isoformat()  # this week, UTC Monday to Sunday
    cache, crew = {}, []
    members = [p for p in people if p["kind"] == "ai" or p.get("commits")]
    for number, p in enumerate(sorted(members, key=lambda p: (p.get("first") or "", p["name"])), 1):
        login = p.get("login") if p["kind"] == "human" else None
        member = {"name": p["name"], "login": login, "kind": p["kind"], "commits": p.get("commits"),
                  "first": p.get("first") or "", "last": p.get("last") or "", "cg": f"CG {number:03d}",
                  "handle": f"@{login}" if login else p["name"], "this_week": (p.get("last") or "") >= monday}
        if p["kind"] == "human":
            member["avatar"] = avatar_uri(login, cache)
        elif p["name"] in AI_MARKS and (root / AI_MARKS[p["name"]]).exists():
            member["mark"] = (root / AI_MARKS[p["name"]]).read_text(encoding="utf-8")
        crew.append(member)
    areas = {}
    for area in collaboration.get("area", []):
        for login in area.get("reviewers", []):
            areas.setdefault(login, []).append((area["zh"], area["en"]))
    counts = review_counts(repo, list(areas))
    reviewers = [{"login": login, "handle": f"@{login}", "kind": "human", "areas": names, "reviews": counts.get(login),
                  "avatar": avatar_uri(login, cache)} for login, names in areas.items()]
    return {"crew": crew, "reviewers": reviewers, "next": next_stops(outcomes or {})}


# ---------------------------------------------------------------- the people card
# People are drawn as plain round avatars in their own colours; AI collaborators as their mark on a disc.

def _disc(out, cx, cy, r, member, key, colors):
    """A round avatar, or an AI mark (or an initial) on a disc."""
    if member.get("avatar"):
        out.append(f'<clipPath id="{key}"><circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}"/></clipPath>'
                   f'<image href="{member["avatar"]}" x="{cx - r:.1f}" y="{cy - r:.1f}" width="{2 * r}" height="{2 * r}" '
                   f'preserveAspectRatio="xMidYMid slice" clip-path="url(#{key})"/>')
    else:
        out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{colors["chip"]}"/>')
        if member.get("mark"):
            mark = re.sub(r'\sfill="[^"]*"', "", member["mark"]).replace("<svg ", f'<svg fill="{colors["ink"]}" ', 1)
            uri = "data:image/svg+xml;base64," + base64.b64encode(mark.encode("utf-8")).decode("ascii")
            out.append(f'<image href="{uri}" x="{cx - r * .56:.1f}" y="{cy - r * .56:.1f}" width="{r * 1.12:.1f}" height="{r * 1.12:.1f}"/>')
        else:
            _text(out, cx, cy + r * .35, (member.get("login") or member["name"])[:1].upper(), colors["ink"], round(r * .9), 600, "middle")
    out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r - .5}" fill="none" stroke="{colors["ring"]}"/>')


def people_svg(data, milestones, lang, palette, built):
    """Everyone with a commit or co-author credit in one tile (wrapping), then a tile with the reviewers,
    where readers went next (marks only, never counts), and what still needs people (site/milestones.toml "open")."""
    zh, colors = lang == "zh", PALETTES[palette]
    out, inner = [], WIDTH - 2 * INSET
    crew = data["crew"]
    per_row = min(max(1, len(crew)), 5)
    step = inner / per_row
    rows = -(-len(crew) // per_row)
    crew_h = 30 + rows * 112 + 4
    _tile(out, 0, 0, WIDTH, crew_h, colors)
    y = 30
    for row in range(0, len(crew), per_row):
        for k, member in enumerate(crew[row:row + per_row]):
            cx = INSET + step * (k + .5)
            out.append(f'<g><title>{esc(member["handle"])}</title>')
            _disc(out, cx, y + 26, 26, member, f"c{row + k}", colors)
            out.append("</g>")
            _text(out, cx, y + 76, member["handle"], colors["ink"], 14, 600, "middle")
            commits = member["commits"]
            meta = (_pick(zh, f"{commits} 次提交", f"{commits} commit" + ("s" if commits != 1 else "")) if commits else "")
            if member["kind"] == "ai":
                meta = _pick(zh, "AI 协作者", "AI collaborator") + (f" · {commits}" if commits else "")
            _text(out, cx, y + 95, meta, colors["muted"], 12.5, anchor="middle")
        y += 112
    top = crew_h + GAP
    body, y = [], top + 38
    label_w = 136

    def line_label(text):
        _text(body, INSET, y, text, colors["muted"], 13)

    if data["reviewers"]:
        line_label(_pick(zh, "审稿人", "Reviewers"))
        x = INSET + label_w
        for i, member in enumerate(data["reviewers"]):
            _disc(body, x + 10, y - 5, 10, member, f"r{i}", colors)
            meta = _pick(zh, f' · {len(member["areas"])} 个领域', f' · {len(member["areas"])} areas')
            if member.get("reviews"):
                meta += _pick(zh, f' · 审过 {member["reviews"]} 个 PR', f' · {member["reviews"]} PRs reviewed')
            _text(body, x + 28, y, member["handle"], colors["ink"], 14, 600)
            _text(body, x + 28 + _width(member["handle"], 14) + 2, y, meta, colors["muted"], 13)
            x += 28 + _width(member["handle"] + meta, 14) + 22
        y += 32
    if data.get("next"):
        line_label(_pick(zh, "读者的下一站", "Readers went on to"))
        x = INSET + label_w
        for company in data["next"]:
            body.append(f'<g><title>{esc(company["name"])}</title>')
            if company["logo"]:
                mark = re.sub(r'\sfill="[^"]*"', "", company["logo"]).replace("<svg ", f'<svg fill="{colors["ink"]}" ', 1)
                uri = "data:image/svg+xml;base64," + base64.b64encode(mark.encode("utf-8")).decode("ascii")
                body.append(f'<image href="{uri}" x="{x:.1f}" y="{y - 15}" width="19" height="19"/>')
                x += 19 + 16
            else:
                _text(body, x, y, company["name"], colors["ink"], 14, 600)
                x += _width(company["name"], 14) + 16
            body.append("</g>")
        _text(body, x + 2, y, _pick(zh, "读者自愿分享", "self-reported"), colors["muted"], 12.5)
        y += 32
    wanted = [_pick(zh, item["zh"], item["en"]) for item in milestones.get("open", [])]
    if wanted:
        line_label(_pick(zh, "欢迎参与", "Help wanted"))
        for line in wrap(" · ".join(wanted), inner - label_w, 14):
            _text(body, INSET + label_w, y, line, colors["ink"], 14)
            y += 20
        y += 12
    if body:
        facts_h = y - 32 - top + INSET + 6 if not wanted else y - 32 - top + INSET
        _tile(out, 0, top, WIDTH, facts_h, colors)
        out.extend(body)
        y = top + facts_h + 26
    else:
        y = crew_h + 26
    _text(out, 2, y, _pick(zh, f"{built} 更新 · 提交数不是质量排名，也不决定审核权限",
                           f"Updated {built} · commit counts are not a ranking of quality or review rights"), colors["muted"], 12)
    humans = sum(m["kind"] == "human" for m in crew)
    title = _pick(zh, "贡献者与审稿人", "Contributors and reviewers")
    desc = _pick(zh, f"{humans} 位贡献者、{len(crew) - humans} 个 AI 协作者、{len(data['reviewers'])} 位审稿人。",
                 f"{humans} contributors, {len(crew) - humans} AI collaborators and {len(data['reviewers'])} reviewers.")
    return _panel(WIDTH, y + 8, title, desc, out)
