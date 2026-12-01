import html
import json
from pathlib import Path
import re
from urllib.parse import urlsplit


DATA = Path(__file__).parent / "static/technology-tree-data.json"
MARKER = '<div data-ai-chronicle></div>'


def validate(data):
    def require(condition, message):
        if not condition:
            raise ValueError(f"Technology chronicle: {message}")

    def identifier(value):
        return isinstance(value, str) and re.fullmatch(r"[a-z0-9-]+", value)

    def translated(value):
        return isinstance(value, dict) and set(value) == {"zh", "en"} and all(
            isinstance(text, str) and text.strip() for text in value.values())

    require(data.get("version") == 3, "unsupported data version")
    require(re.fullmatch(r"\d{4}-\d{2}-\d{2}", data.get("reviewed", "")), "missing review date")
    require(isinstance(data.get("nodes"), list) and data["nodes"], "missing works")
    require(isinstance(data.get("eras"), list) and data["eras"], "missing eras")
    require(isinstance(data.get("layers"), list) and data["layers"], "missing layers")
    require(isinstance(data.get("topics"), list) and data["topics"], "missing topics")
    layers, topics = set(), set()
    for layer in data["layers"]:
        require(identifier(layer.get("id")) and layer["id"] not in layers, "invalid layer")
        require(translated(layer.get("title")) and ("short" not in layer or translated(layer["short"])), "missing layer translation")
        layers.add(layer["id"])
    for topic in data["topics"]:
        require(identifier(topic.get("id")) and topic["id"] not in topics, "invalid topic")
        require(topic.get("layer") in layers, "unknown layer")
        require(all(translated(topic.get(field)) for field in ("title", "subtitle", "description", "next")), "missing topic translation")
        topics.add(topic["id"])
    nodes = {}
    for node in data["nodes"]:
        name = node.get("id")
        require(identifier(name) and name not in nodes, "duplicate or invalid work ID")
        require(isinstance(node.get("year"), int) and 1800 <= node["year"] <= int(data["reviewed"][:4]), f"invalid year: {name}")
        require(node.get("topic") in topics, f"unknown topic: {name}")
        require(node.get("kind") in {"research", "system", "product", "open"}, f"invalid kind: {name}")
        require(node.get("status") in {"historical", "adopted", "evolving"}, f"invalid status: {name}")
        require(all(translated(node.get(field)) for field in ("title", "body", "limit")), f"missing translation: {name}")
        require("detail" not in node or translated(node["detail"]), f"missing detail translation: {name}")
        require("hook" not in node or translated(node["hook"]), f"missing hook translation: {name}")
        require("detail" not in node or len(node["detail"]["zh"].split("\n\n")) == len(node["detail"]["en"].split("\n\n")),
                f"detail paragraphs differ between languages: {name}")
        require(isinstance(node.get("sources"), list) and node["sources"], f"missing sources: {name}")
        for source in node["sources"]:
            require(isinstance(source, list) and len(source) == 2 and all(isinstance(part, str) and part.strip() for part in source), f"invalid source: {name}")
            url = urlsplit(source[1])
            require(url.scheme == "https" and url.hostname and not url.username and not url.password, f"unsafe source: {name}")
        nodes[name] = node
    previous_end = 0
    era_ids, branch_ids, used = set(), set(), []
    for era in data["eras"]:
        name = era.get("id")
        require(identifier(name) and name not in era_ids, "duplicate or invalid era ID")
        era_ids.add(name)
        require(isinstance(era.get("start"), int) and isinstance(era.get("end"), int) and previous_end < era["start"] <= era["end"], f"overlapping or unordered era: {name}")
        previous_end = era["end"]
        require(all(translated(era.get(field)) for field in ("title", "summary")), f"missing era translation: {name}")
        require(isinstance(era.get("branches"), list) and era["branches"], f"missing branches: {name}")
        era_works = []
        for branch in era["branches"]:
            branch_id = f'{name}-{branch.get("id")}'
            require(identifier(branch.get("id")) and branch_id not in branch_ids, f"invalid branch: {name}")
            branch_ids.add(branch_id)
            require(all(translated(branch.get(field)) for field in ("title", "summary")), f"missing branch translation: {branch_id}")
            require(isinstance(branch.get("works"), list) and branch["works"], f"empty branch: {branch_id}")
            years = []
            for work in branch["works"]:
                require(work in nodes, f"unknown work: {work}")
                year = nodes[work]["year"]
                require(era["start"] <= year <= era["end"], f"work outside era: {work}")
                years.append(year)
            require(years == sorted(years), f"unordered branch: {branch_id}")
            era_works.extend(branch["works"])
        require(isinstance(era.get("featured"), list) and 1 <= len(era["featured"]) <= 3, f"use 1–3 featured works: {name}")
        require(len(set(era["featured"])) == len(era["featured"]) and set(era["featured"]).issubset(era_works), f"invalid featured works: {name}")
        used.extend(era_works)
    require(len(used) == len(set(used)) and set(used) == set(nodes), "each work needs one canonical branch")
    require(set(node["topic"] for node in nodes.values()) == topics, "each topic needs at least one work")
    for topic in data["topics"]:
        tracks = topic.get("tracks", [])
        require(isinstance(tracks, list) and all(isinstance(track, dict) and identifier(track.get("id")) and translated(track.get("title")) for track in tracks)
                and len({track["id"] for track in tracks}) == len(tracks), f"invalid tracks: {topic['id']}")
        known = {track["id"] for track in tracks}
        for node in nodes.values():
            if node["topic"] == topic["id"]:
                require(node.get("track") in known if known else "track" not in node, f"unknown track: {node['id']}")
        if "root" in topic:
            root = topic["root"]
            require(isinstance(root, dict) and nodes.get(root.get("from"), {}).get("topic") == topic["id"], f"aerial root must start on its own field: {topic['id']}")
            require(translated(root.get("label")) and translated(root.get("note")), f"missing aerial root translation: {topic['id']}")
    connections = set()
    for connection in data.get("connections", []):
        endpoints = (connection.get("from"), connection.get("to"))
        require(all(endpoint in nodes for endpoint in endpoints) and endpoints[0] != endpoints[1], "invalid connection endpoints")
        require(endpoints not in connections, "duplicate connection")
        require(connection.get("type") in {"uses", "adapts", "complements"}, "invalid connection type")
        require(translated(connection.get("description")), "missing connection translation")
        require(connection.get("source") in [source[1] for source in nodes[endpoints[0]]["sources"]], "connection needs evidence from its source work")
        connections.add(endpoints)
    return nodes


LEGACY_BRANCHES = {"transformer": "language", "alexnet": "vision", "qlearning": "rl", "sac": "robotics", "zero": "systems"}
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")
WORDS = {"zh": "零一二三四五六七八九十", "en": ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")}
# The period plates are laid out on a nominal 204px strip: one 7px square per milestone,
# squares at least 9px apart. Positions are written as fractions, so the strip can stretch.
STRIP, SQUARE, GAP = 204, 7, 9


def split_title(title):
    for separator in (" · ", "：", ": "):
        if separator in title:
            name, rest = title.split(separator, 1)
            return name, rest
    return title, ""


def spread(years, start, end):
    """Place squares by year along one plate row, nudging neighbours apart so none overlap."""
    room = STRIP - SQUARE
    xs = [(year - start) / (end - start) * room if end > start else room / 2 for year in years]
    gap = min(GAP, room / (len(xs) - 1)) if len(xs) > 1 else GAP
    for k in range(1, len(xs)):
        xs[k] = max(xs[k], xs[k - 1] + gap)
    for k in reversed(range(len(xs))):
        xs[k] = min(xs[k], room if k == len(xs) - 1 else xs[k + 1] - gap)
    return [min(1, max(0, x / room)) for x in xs]


def render(data, language):
    """A tree for atmosphere, a vertical timeline for the information.

    chronicle.js draws the tree on a background canvas; this markup carries no
    tree. Below the opening space: an index of the periods, a sticky field
    filter, then the periods from top to bottom. Each period has a header with
    a plate (one square per milestone, by layer and year) and its milestones on
    a spine, each with a one-line receipt: its first source and what used it.
    The full text of each milestone, with every source and sourced link, lives
    in a library that chronicle.js opens in a side panel; without JavaScript
    everything simply stacks in order.
    """
    nodes = validate(data)
    escape = html.escape
    chinese = language == "zh"
    say = lambda zh, en: zh if chinese else en
    text = lambda value: escape(value[language])
    topics = {topic["id"]: topic for topic in data["topics"]}
    layer_of = lambda node: topics[node["topic"]]["layer"]
    kinds = {"research": say("研究", "Research"), "system": say("系统", "System"),
             "product": say("产品", "Product"), "open": say("开放问题", "Open question")}
    connections = data.get("connections", [])
    canonical = [name for era in data["eras"] for branch in era["branches"] for name in branch["works"]]
    position = {name: index for index, name in enumerate(canonical)}
    era_of = {name: era["id"] for era in data["eras"] for branch in era["branches"] for name in branch["works"]}
    in_order = lambda items: sorted(items, key=lambda node: (node["year"], position[node["id"]]))
    short = lambda node: escape(split_title(node["title"][language])[0])
    hook = lambda node: node.get("hook", {}).get(language) or split_title(node["title"][language])[1]
    span = lambda era: f'{era["start"]} – {era["end"]}' if era["end"] > era["start"] else str(era["start"])
    plural = lambda count, one, many: f"{count} {one if count == 1 else many}"
    word = lambda count: WORDS[language][count] if count < len(WORDS[language]) else (f"{count} " if chinese else str(count))
    outgoing, incoming = {}, {}
    for connection in connections:
        outgoing.setdefault(connection["from"], []).append(connection)
        incoming.setdefault(connection["to"], []).append(connection)

    first, last = data["eras"][0]["start"], data["eras"][-1]["end"]
    stage = (f'<div class="ch-stage" data-tree-stage data-first="{first}" data-last="{last}"><p class="ch-year" data-year aria-hidden="true"></p>'
             f'<p class="ch-hint">{say(f"{first} 年到今天，往下读。", f"From {first} to today. Scroll to read.")}</p></div>')
    # every period at a glance, right under the tree
    periods_title = say(f"{word(len(data['eras']))}个年代", f"{word(len(data['eras'])).capitalize()} periods")
    index = ''.join(f'<li><a href="#era-{era["id"]}"><span class="ch-index-years">{span(era)}</span>'
                    f'<span class="ch-index-name">{text(era["title"])}</span></a></li>' for era in data["eras"])
    index = (f'<nav class="ch-index" aria-labelledby="ch-index-title"><p class="ch-index-title" id="ch-index-title">{periods_title}</p>'
             f'<ol>{index}</ol></nav>')
    ongoing = int(data["reviewed"][:4])
    year, month = data["reviewed"][:4], int(data["reviewed"][5:7])
    reviewed = say(f"{year} 年 {month} 月", f"{MONTHS[month - 1]} {year}")

    count = lambda topic: sum(node["topic"] == topic for node in data["nodes"])
    chips = ''.join(f'<button type="button" class="ch-field" id="field-{topic["id"]}" data-layer="{topic["layer"]}" data-field="{topic["id"]}" '
                    f'aria-pressed="false" aria-controls="chronicle-content" disabled><i aria-hidden="true"></i>{text(topic["title"])}<small>{count(topic["id"])}</small></button>'
                    for layer in data["layers"] for topic in data["topics"] if topic["layer"] == layer["id"])
    # the timeline / star map switch (chronicle-starmap.js shows it; without JavaScript there is only the timeline)
    switch = (f'<div class="ch-views" data-views role="group" aria-label="{say("视图", "View")}" hidden>'
              f'<button type="button" data-view="timeline" aria-pressed="true" disabled>{say("时间线", "Timeline")}</button>'
              f'<button type="button" data-view="map" aria-pressed="false" disabled>{say("星图", "Star map")}</button></div>')
    bar = (f'<div class="ch-bar"><div class="ch-fields" role="group" aria-label="{say("按领域看", "Filter by field")}">'
           f'<button type="button" class="ch-field ch-field-all" data-filter-reset aria-pressed="true" disabled>{say("全部", "All")}</button>{chips}</div>{switch}</div>')
    starmap = (f'<div class="ch-starmap" data-starmap hidden><canvas role="img" aria-label="'
               f'{say("全部节点组成的星图：领域是旋臂，越靠外越新，连线是有来源的关联", "All milestones as a star map: fields are the arms, newer works sit further out, lines are sourced connections")}"></canvas>'
               f'<p class="ch-starmap-hint">{say("拖动旋转 · 停在一颗星上看它的关联 · 点一下打开", "Drag to turn · hover a star to see its connections · click to open it")}</p></div>')

    def unique(items):
        seen = {}
        for node in items:
            seen.setdefault(node["id"], node)
        return in_order(seen.values())

    def related(name):
        """What a timeline row names after its source: what used it, else what it built on, else what it complements."""
        later = unique(nodes[c["from"]] for c in incoming.get(name, []) if c["type"] != "complements")
        if later:
            return say("被用于", "Used by"), later
        earlier = unique(nodes[c["to"]] for c in outgoing.get(name, []) if c["type"] != "complements")
        if earlier:
            return say("用到", "Built on"), earlier
        beside = unique([nodes[c["to"]] for c in outgoing.get(name, [])] + [nodes[c["from"]] for c in incoming.get(name, [])])
        return say("互补", "Complements"), beside

    def receipt(node):
        # a summary of the panel's receipt, so it is hidden from assistive technology: the link opens the full one
        label = node["sources"][0][0]
        extra = len(node["sources"]) - 1
        line = (f'<span class="ch-receipt-part ch-receipt-source"><span class="ch-receipt-key">{say("来源", "Source")}</span>'
                f'<span class="ch-receipt-text">{escape(label)}</span>{f"<span class=\"ch-receipt-more\">+{extra}</span>" if extra else ""}</span>')
        kind, others = related(node["id"])
        if others:
            names = " · ".join(f'{short(other)} {other["year"]}' for other in others[:2])
            rest = f'<span class="ch-receipt-more">+{len(others) - 2}</span>' if len(others) > 2 else ''
            line += (f'<span class="ch-receipt-part ch-receipt-rel"><span class="ch-receipt-key">{kind}</span>'
                     f'<span class="ch-receipt-text">{names}</span>{rest}</span>')
        return f'<span class="ch-receipt" aria-hidden="true">{line}</span>'

    def item(node, key):
        name = node["id"]
        layer = layer_of(node)
        title = split_title(node["title"][language])[0]
        line = hook(node)
        line = f'<span class="ch-item-hook">{escape(line)}</span>' if line else ''
        # chronicle-artifacts.js draws a small 3D object for each milestone in this canvas; hidden without JavaScript
        art = (f'<canvas class="ch-art" data-art="{name}" data-topic="{node["topic"]}" data-track="{node.get("track", "")}" '
               f'width="128" height="128" aria-hidden="true" hidden></canvas>')
        return (f'<li data-work-topic="{node["topic"]}" data-layer="{layer}"{" data-key" if key else ""}><a class="ch-item" href="#event-{name}" data-node="{name}" data-topic="{node["topic"]}" data-layer="{layer}">'
                f'<span class="ch-item-top"><time>{node["year"]}</time><span class="ch-item-name">{escape(title)}</span></span>{line}{receipt(node)}</a>{art}</li>')

    def plate(era, works, keys):
        """One row per layer, one square per milestone placed by year; ringed squares are the ones shown first."""
        rows, counts = [], []
        for layer in data["layers"]:
            own = [node for node in works if layer_of(node) == layer["id"]]
            dots = ''.join(f'<a class="ch-plate-dot" href="#event-{node["id"]}" data-node="{node["id"]}" data-topic="{node["topic"]}" '
                           f'data-label="{node["year"]} · {short(node)}" style="--x:{x:.4f}" tabindex="-1"{" data-key" if node["id"] in keys else ""}></a>'
                           for node, x in zip(own, spread([node["year"] for node in own], era["start"], era["end"])))
            rows.append(f'<span class="ch-plate-label" data-layer="{layer["id"]}"><i></i>{text(layer.get("short", layer["title"]))}</span>'
                        f'<span class="ch-plate-strip" data-layer="{layer["id"]}" aria-hidden="true">{dots}</span>'
                        f'<span class="ch-plate-count">{len(own)}</span>')
            counts.append(f'{layer["title"][language]} {len(own)}')
        described = say(f'{span(era)} 共 {len(works)} 个节点：{"，".join(counts)}', f'{span(era)}, {plural(len(works), "milestone", "milestones")}: {", ".join(counts)}')
        ringed = say(f"带圈的是先显示的 {len(keys)} 个。", "Ringed: the one shown first." if len(keys) == 1 else f"Ringed: the {len(keys)} shown first.")
        caption = say(f"{len(works)} 个节点，一格一个，按年份排。{ringed}", f"{plural(len(works), 'milestone', 'milestones')}, one square each, placed by year. {ringed}")
        hint = say("指着一格看名字，点一下打开。", "Hover for a name; click to open.")
        return (f'<figure class="ch-plate" data-plate><div class="ch-plate-grid" role="img" aria-label="{escape(described)}">{"".join(rows)}'
                f'<span class="ch-plate-axis" aria-hidden="true"><span>{era["start"]}</span><span>{era["end"]}</span></span></div>'
                f'<p class="ch-plate-readout" data-plate-readout data-hint="{escape(hint)}" aria-hidden="true" hidden></p>'
                f'<figcaption>{caption}</figcaption></figure>')

    periods = []
    for number, era in enumerate(data["eras"], 1):
        works = in_order(nodes[name] for branch in era["branches"] for name in branch["works"])
        # Three milestones show before the period is opened: the featured ones first, then the earliest others.
        keys = [name for name in era["featured"]]
        keys += [node["id"] for node in works if node["id"] not in keys][:max(0, 3 - len(keys))]
        twigs = ''.join(f'<span id="twig-{era["id"]}-{branch["id"]}"></span>' for branch in era["branches"])
        more = (f'<button type="button" class="ch-more" data-more hidden data-more-label="{escape(say(f"展开这个年代的全部 {len(works)} 个", f"Show all {len(works)} in this period"), quote=True)}" '
                f'data-less-label="{escape(say("收起", "Show fewer"), quote=True)}"></button>') if len(works) > len(keys) else ''
        live = f'<span class="ch-era-live"> · {say("还在发生", "still unfolding")}</span>' if era["end"] >= ongoing else ''
        kicker = say(f"第 {number} 个年代 · 共 {len(data['eras'])} 个", f"Period {number} of {len(data['eras'])}")
        if number < len(data["eras"]):
            following = data["eras"][number]
            tail = (f'<a class="ch-next" href="#era-{following["id"]}" data-next><span class="ch-next-text"><span class="ch-next-label">{say("下一个年代", "Next period")}</span>'
                    f'<span class="ch-next-name">{span(following)} · {text(following["title"])}</span></span><span class="ch-next-arrow" aria-hidden="true">↓</span></a>')
        else:
            checked = say(f"这里的节点最近一次对照来源核对是在 {reviewed}。", f"Milestones here were last checked against their sources in {reviewed}.")
            if era["end"] >= ongoing:
                checked = say("这个年代还在发生。", "This period is still unfolding. ") + checked
            tail = (f'<div class="ch-end"><p class="ch-next-label">{say("时间线暂时到这里", "End of the timeline, for now")}</p>'
                    f'<p class="ch-end-note">{checked}</p></div>')
        periods.append(f'<section class="ch-era" id="era-{era["id"]}" data-era="{era["id"]}" aria-labelledby="era-{era["id"]}-title">'
                       f'<header class="ch-era-head">{twigs}<p class="ch-era-kicker">{kicker}{live}</p><p class="ch-era-years">{span(era)}</p>'
                       f'<h2 id="era-{era["id"]}-title">{text(era["title"])}</h2><p class="ch-era-summary">{text(era["summary"])}</p>{plate(era, works, keys)}</header>'
                       f'<div class="ch-era-body"><ol class="ch-spine">{"".join(item(node, node["id"] in keys) for node in works)}</ol>{more}{tail}</div></section>')
    empty = f'<p class="ch-empty" data-filter-empty hidden>{say("这个领域还没有节点。", "No milestones in this field yet.")}</p>'

    track_names = {(topic["id"], track["id"]): track["title"][language] for topic in data["topics"] for track in topic.get("tracks", [])}

    def link(connection, other):
        """One sourced link: the other milestone, why they are linked, and the record that shows it."""
        evidence = connection["source"]
        label = next(label for label, url in nodes[connection["from"]]["sources"] if url == evidence)
        cite = escape(say(f"来源：{label}", f"Source: {label}"))
        return (f'<li><span class="ch-receipt-head"><a href="#event-{other["id"]}" data-node-link="{other["id"]}"><time>{other["year"]}</time> {short(other)}</a>'
                f'<a class="ch-receipt-cite" href="{escape(evidence, quote=True)}" aria-label="{cite}">{say("来源", "source")} <span aria-hidden="true">↗</span></a></span>'
                f'<p>{text(connection["description"])}</p></li>')

    def article(node):
        name = node["id"]
        topic = topics[node["topic"]]
        out, into = outgoing.get(name, []), incoming.get(name, [])
        groups = [(say("用到", "Built on"), [(c, nodes[c["to"]]) for c in out if c["type"] == "uses"]),
                  (say("借用了", "Adapted from"), [(c, nodes[c["to"]]) for c in out if c["type"] == "adapts"]),
                  (say("被用于", "Used by"), [(c, nodes[c["from"]]) for c in into if c["type"] == "uses"]),
                  (say("被借用于", "Adapted by"), [(c, nodes[c["from"]]) for c in into if c["type"] == "adapts"]),
                  (say("互补", "Complements"), [(c, nodes[c["to"]]) for c in out if c["type"] == "complements"]
                   + [(c, nodes[c["from"]]) for c in into if c["type"] == "complements"])]
        sources = ''.join(f'<li><a href="{escape(url, quote=True)}"><span>{escape(label)}</span><span aria-hidden="true">↗</span></a></li>' for label, url in node["sources"])
        rows = (f'<div class="ch-receipt-group"><span class="ch-receipt-label">{say("来源", "Source" if len(node["sources"]) == 1 else "Sources")}</span>'
                f'<ol class="chronicle-sources">{sources}</ol></div>')
        for label, pairs in groups:
            if pairs:
                pairs = sorted(pairs, key=lambda pair: (pair[1]["year"], position[pair[1]["id"]]))
                rows += (f'<div class="ch-receipt-group"><span class="ch-receipt-label">{label}</span>'
                         f'<ul class="ch-receipt-list">{"".join(link(*pair) for pair in pairs)}</ul></div>')
        links = len(out) + len(into)
        tally = say(f'{len(node["sources"])} 个来源' + (f" · {links} 条关联" if links else ""),
                    plural(len(node["sources"]), "source", "sources") + (f' · {plural(links, "link", "links")}' if links else ""))
        note = (f'<p class="ch-receipt-note">{say("每条关联都附有自己的来源：能说明这层关系的论文或记录。", "Each link carries its own source: the paper or record that shows the connection.")}</p>'
                if links else '')
        receipt = (f'<section class="ch-receipt-full" aria-labelledby="event-{name}-receipt"><div class="ch-receipt-top">'
                   f'<h4 id="event-{name}-receipt">{say("来源和关联", "Sources and links")}</h4><span class="ch-receipt-count">{tally}</span></div>{rows}</section>{note}')
        detail = ''.join(f'<p class="chronicle-explanation">{escape(paragraph)}</p>'
                         for paragraph in node["detail"][language].split("\n\n")) if "detail" in node else ''
        detail = (f'<details class="chronicle-more"><summary>{say("细节", "Details")}</summary>'
                  f'<div class="chronicle-more-body">{detail}</div></details>') if detail else ''
        status = f'<span class="ch-unsettled">{say("仍在探索", "Still evolving")}</span>' if node["status"] == "evolving" else ''
        alias = f'<span id="branch-{LEGACY_BRANCHES[name]}"></span>' if name in LEGACY_BRANCHES else ''
        title, phrase = split_title(node["title"][language])
        phrase = f'<span class="ch-sub">{escape(phrase)}</span>' if phrase else ''
        track = track_names.get((node["topic"], node.get("track")))
        track = f' · {escape(track)}' if track else ''
        return (f'<article class="chronicle-work" id="event-{name}" data-work-topic="{node["topic"]}" data-layer="{topic["layer"]}" data-era="{era_of[name]}" aria-labelledby="event-{name}-title">{alias}'
                f'<p class="ch-work-meta"><time>{node["year"]}</time><span class="ch-topic"><i aria-hidden="true"></i>{text(topic["title"])}{track}</span>'
                f'<span>{kinds[node["kind"]]}</span>{status}</p>'
                f'<h3 id="event-{name}-title" data-work-title><span class="ch-name">{escape(title)}</span>{phrase}</h3>'
                f'<p class="chronicle-lead">{text(node["body"])}</p>'
                f'<p class="ch-open-label">{say("留下的问题", "Left open")}</p><p class="chronicle-limit">{text(node["limit"])}</p>'
                f'{detail}{receipt}</article>')

    library = (f'<div class="ch-library" data-library aria-label="{say("全部节点", "All milestones")}">'
               f'{"".join(article(nodes[name]) for name in canonical)}</div>')
    return ('<section class="technology-chronicle" id="tree-map" data-chronicle>'
            '<span id="branch-overview"></span><span id="selection"></span><span id="connections"></span><span id="turning-points"></span>'
            f'{stage}{index}{bar}{starmap}'
            f'<div class="ch-periods" id="chronicle-content">{"".join(periods)}{empty}</div>{library}</section>')


def expand(body, language):
    marker = re.search(r'<div data-ai-chronicle(?:="data-ai-chronicle")?></div>', body)
    if marker is None:
        return body
    data = json.loads(DATA.read_text(encoding="utf-8"))
    body = body.replace('class="technology-tree"', 'class="technology-tree tree-chronicle-ready"', 1)
    body = body.replace('class="tree-scene" id="tree-map"', 'class="tree-scene"', 1)
    return re.sub(r'<div data-ai-chronicle(?:="data-ai-chronicle")?></div>', lambda match: render(data, language), body, count=1)
