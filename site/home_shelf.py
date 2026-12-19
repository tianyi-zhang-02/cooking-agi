from html import escape


def study_paths(lang, routes, href, start):
    zh = lang == "zh"
    tabs = []
    panels = []
    for route in routes:
        key, name = escape(route["id"]), escape(route[lang])
        tabs.append(f'<a href="#{key}">{name}</a>')
        title, description, action = map(escape, route["intro_" + lang])
        panels.append(f'<section class="home-route" aria-labelledby="{key}"><h2 id="{key}">{name}</h2>'
                      f'<a class="route-guide" href="{href(route["guide"])}"><strong>{title}</strong>'
                      f'<span>{description}</span><b>{action} <span aria-hidden="true">→</span></b></a></section>')
    tabs.append(f'<a href="#start-here">{"从零学起" if zh else "Start here"}</a>')
    return f"""
<div class="home-paths">
<h1 id="home-title">{"你想先复习什么？" if zh else "What are you preparing for?"}</h1>
<nav class="route-choices" aria-label="{"学习方向" if zh else "Study paths"}">{"".join(tabs)}</nav>
{"".join(panels)}
<section class="home-start" aria-labelledby="home-start-title"><span id="_1"></span><span id="start-here"></span>
<h2 id="home-start-title">{"入门路线" if zh else "Start here"}</h2>
<p>{"第一次学机器学习？先用两个样本算一次预测，再看模型怎么改参数。" if zh else "New to machine learning? Make two predictions by hand, then update one weight."}
<a href="{href("learn/start-small.md")}#prediction">{"跟着算一遍" if zh else "Try the example"} →</a></p>
<ol>{"".join(start)}</ol></section></div>"""


def opening(lang, tree, groups, href):
    zh = lang == "zh"

    def label(chinese, english):
        return chinese if zh else english

    by_id = {topic["id"]: topic for topic in tree}
    listed = [key for group in groups for key in group["topics"]]
    if len(set(listed)) != len(listed) or set(listed) != set(by_id):
        raise ValueError("The home shelves must list every topic exactly once.")
    shelves = []
    for group in groups:
        rows = []
        for key in group["topics"]:
            name = "Transformer 架构" if zh and key == "transformer" else by_id[key][lang]
            rows.append(f'<li><a href="{href("topics/" + key + ".md")}">{escape(name)}</a></li>')
        shelves.append(f'<details class="shelf-group" id="{escape(group["id"])}"><summary class="shelf-mark">'
                       f'<h3>{escape(group[lang])}</h3></summary><ul>{"".join(rows)}</ul></details>')
    return f"""
<div class="shelf-intro">
<nav class="shelf-actions" aria-label="{label("阅读入口", "Reading options")}">
<a href="{href("topics/README.md")}">{label("笔记目录", "Notes")}</a>
<a href="{href("learn/self-check.md")}">{label("自测题", "Self-check")}</a>
<a id="shelf-resume" href="{href("my-reading.md")}"><span id="home-continue-title">{label("我的阅读", "My reading")}</span><small class="resume-title" hidden></small></a>
</nav></div>
<section class="home-topics shelf-catalog" aria-labelledby="home-topics-title"><span id="_2"></span><span id="whats-inside"></span>
<h2 id="home-topics-title">{label("全部专题", "All topics")}</h2>
<div class="shelf-groups">{"".join(shelves)}</div></section>"""


def cache_example(zh, href):
    return f"""
<details class="home-demo"><summary>{"KV cache 省掉了哪些计算？" if zh else "What work does the KV cache save?"}</summary>
<div class="shelf-example"><div>
<p>{"旧位置的键和值（K、V）可以直接复用。新位置的查询（Q）仍要和每个可见的键算一次分数。" if zh else "We can reuse the keys and values from earlier tokens. The new query still needs a score for every visible key."}</p>
<a href="{href}">{"看 KV cache 的分步图解" if zh else "Walk through a decoding step"} →</a></div>
<figure><div><small>Prefill</small><i></i><i></i><i></i></div><div><small>Decode</small><i class="reuse"></i><i class="reuse"></i><i class="reuse"></i><i class="fresh"></i></div>
<figcaption>{"空心格是复用的 KV，实心格是这一步新算的 KV。" if zh else "Outlined blocks show cached KV pairs. Solid blocks show newly computed pairs."}</figcaption></figure></div></details>"""
