from html import escape


def bookplate():
    spines = [(8, 43, 15, 61), (24, 28, 12, 76), (37, 38, 16, 66), (54, 17, 13, 87),
              (80, 32, 14, 72), (95, 19, 12, 85), (108, 10, 19, 94), (128, 36, 12, 68),
              (153, 25, 15, 79), (169, 33, 11, 71), (181, 42, 19, 62)]
    volumes = []
    for number, (left, top, width, height) in enumerate(spines):
        fill = ("var(--shelf-paper)", "var(--book-cloth)", "var(--shelf-wash)")[number % 3]
        volumes.append(f'<g><rect x="{left}" y="{top}" width="{width}" height="{height}" rx="1.5" fill="{fill}"/>'
                       f'<path d="M{left+2} {top+7}h{width-4}m0 3h-{width-4}M{left+3} 96h{width-6}"/></g>')
    return ('<svg class="bookplate" viewBox="0 0 212 113" aria-hidden="true" focusable="false" fill="none">'
            + ''.join(volumes) + '<path d="M2 106h206"/></svg>')

def opening(lang, tree, groups, href, site_title):
    zh = lang == "zh"
    def label(chinese, english):
        return chinese if zh else english

    by_id = {topic["id"]: topic for topic in tree}
    listed = [key for group in groups for key in group["topics"]]
    if len(set(listed)) != len(listed) or set(listed) != set(by_id):
        raise ValueError("The home shelves must list every topic exactly once.")
    shelves = []
    for number, group in enumerate(groups, 1):
        rows = []
        for key in group["topics"]:
            name = "Transformer 架构" if zh and key == "transformer" else by_id[key][lang]
            rows.append(f'<li><a href="{href("topics/" + key + ".md")}">{escape(name)}<span aria-hidden="true">›</span></a></li>')
        shelves.append(f'<details class="shelf-group" id="{escape(group["id"])}" open><summary class="shelf-mark">'
                       f'<h3><small aria-hidden="true">{number:02d}</small>{escape(group[lang])}</h3></summary>'
                       f'<p class="group-caption">{escape(group["caption_" + lang])}</p><ul>{"".join(rows)}</ul></details>')
    return f"""
<header class="shelf-intro"><div class="shelf-kicker">{label("机器学习与大语言模型", "Machine learning and LLMs")}</div>
<h1 id="home-title">{escape(site_title)}</h1>
<p>{label("选个专题读笔记，或先做几道题，看看哪里还需要复习。", "Pick a topic or try a few questions to see what to review.")}</p>
<nav class="shelf-actions" aria-label="{label("阅读入口", "Reading options")}">
<a class="shelf-primary" href="{href("topics/README.md")}">{label("笔记目录", "Browse notes")} <b aria-hidden="true">→</b></a>
<a href="{href("learn/self-check.md")}">{label("做题复习", "Practice")} <b aria-hidden="true">→</b></a>
<a id="shelf-resume" href="{href("my-reading.md")}"><span id="home-continue-title">{label("我的阅读", "My reading")}</span><small class="resume-title" hidden></small> <b aria-hidden="true">→</b></a>
</nav>{bookplate()}</header>
<section class="home-topics shelf-catalog" aria-labelledby="home-topics-title"><span id="_2"></span><span id="whats-inside"></span>
<div class="shelf-heading"><h2 id="home-topics-title">{label("按专题读","Browse by topic")}</h2><small>{len(tree)} {label("个专题","topics")}</small></div>
<div class="shelf-groups">{"".join(shelves)}</div></section>"""


def cache_example(zh, href):
    return f"""
<section class="shelf-example"><div><div class="shelf-kicker">{"推理 · KV cache" if zh else "Inference · KV cache"}</div>
<h2>{"生成下一个 token，哪些计算不用重做？" if zh else "What can we reuse when predicting the next token?"}</h2>
<p>{"旧位置的键和值（K、V）可以直接复用。新位置的查询（Q）仍要和每个可见的键算一次分数。" if zh else "We can reuse the keys and values from earlier tokens. The new query still needs a score for every visible key."}</p>
<a href="{href}">{"看 KV cache 的分步图解" if zh else "Walk through a decoding step"} →</a></div>
<figure><div><small>Prefill</small><i></i><i></i><i></i></div><div><small>Decode</small><i class="reuse"></i><i class="reuse"></i><i class="reuse"></i><i class="fresh"></i></div>
<figcaption>{"空心格是复用的 KV，实心格是这一步新算的 KV。" if zh else "Outlined blocks show cached KV pairs. Solid blocks show newly computed pairs."}</figcaption></figure></section>"""
