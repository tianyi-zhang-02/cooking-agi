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
    glyphs = ('<path d="M3 19C9 19 13 18 18 14S26 5 33 4"/><path opacity=".4" d="M3 5v16h31"/>',
              '<path d="M2 16h6V6h6v13h5V9h6v7h9"/>',
              '<path d="M3 11h9m0 0 8-7h12m-20 7 8 7h12"/><circle cx="12" cy="11" r="2"/>')
    shelves = []
    for group in groups:
        rows = []
        for key in group["topics"]:
            name = "Transformer 架构" if zh and key == "transformer" else by_id[key][lang]
            rows.append(f'<li><a href="{href("topics/" + key + ".md")}">{escape(name)}<span aria-hidden="true">›</span></a></li>')
        glyph = glyphs[len(shelves) % len(glyphs)]
        shelves.append(f'<section class="shelf-group" id="{escape(group["id"])}"><div class="shelf-mark">'
                       f'<svg viewBox="0 0 36 24" aria-hidden="true">{glyph}</svg><h3>{escape(group[lang])}</h3></div>'
                       f'<p class="group-caption">{escape(group["caption_" + lang])}</p><ul>{"".join(rows)}</ul></section>')
    return f"""
<header class="shelf-intro"><div class="shelf-kicker">{label("中英双语笔记", "Bilingual field notes")} <i></i> ML / LLM</div>
<h1 id="home-title">{escape(site_title)}</h1>
<p>{label("学模型，也看它怎么跑起来。各专题从核心笔记读起，推导和实现留在深读里。", "Study the models and the systems that run them. Each topic starts with the essentials, with the math and code a level deeper.")}</p>
<nav class="shelf-actions" aria-label="{label("阅读入口", "Reading options")}">
<a class="shelf-primary" href="{href("topics/README.md")}">{label("笔记目录", "Browse notes")} <b aria-hidden="true">→</b></a>
<a href="{href("learn/self-check.md")}">{label("做自测", "Self-check")} <b aria-hidden="true">→</b></a>
<a id="shelf-resume" href="{href("my-reading.md")}"><span id="home-continue-title">{label("我的阅读", "My reading")}</span><small class="resume-title" hidden></small> <b aria-hidden="true">→</b></a>
</nav>{bookplate()}</header>
<section class="home-topics shelf-catalog" aria-labelledby="home-topics-title"><span id="_2"></span><span id="whats-inside"></span>
<div class="shelf-heading"><h2 id="home-topics-title">{label("按专题读","Browse by topic")}</h2><small>{len(tree)} {label("个专题","topics")}</small></div>
<div class="shelf-groups">{"".join(shelves)}</div></section>
<section class="shelf-example"><div><div class="shelf-kicker">{label("笔记选读","INSIDE A NOTE")}　 /　 KV CACHE</div>
<h2>{label("生成下一个词，哪些计算不用重做？","What can we reuse when predicting the next token?")}</h2>
<a href="{href("00-foundations/deep-dives/kv-cache-and-inference.md")}">{label("看 KV 缓存的分步图解","Follow a decoding step")} →</a></div>
<figure><div><small>Prefill</small><i></i><i></i><i></i></div><div><small>Decode</small><i class="reuse"></i><i class="reuse"></i><i class="reuse"></i><i class="fresh"></i></div>
<figcaption>{label("轮廓：已有的 KV　实色：本步计算","Outline: cached KV · Solid: computed this step")}</figcaption></figure></section>"""
