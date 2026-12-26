"""Design 04 (learn/system-design/choose-the-fix.md): retrieval, fine-tuning or RL.

Two widgets, both languages from the data below:
  <!-- widget:choice-case -->  three failures from the event assistant's log; the reader picks one and the fix they
                               would try first, and sees whether it fits, why, and what it costs (static/choice-case.js
                               only switches which part shows)
  <!-- widget:fix-map -->      where each fix lands (a wide and a narrow drawing) and the comparison (a table, cards
                               on a phone)
Retrieval, fine-tuning and RL keep one colour each across the page (static/choice-case.css)."""
from __future__ import annotations

from html import escape

FIXES = ("rag", "tune", "rl")
FIX_NAMES = {"rag": {"zh": "检索（RAG）", "en": "Retrieval (RAG)"},
             "tune": {"zh": "微调", "en": "Fine-tune"},
             "rl": {"zh": "强化学习（RL）", "en": "RL"}}
VERDICTS = {"fit": {"zh": "最合适", "en": "Best fit"},
            "partly": {"zh": "只解决一部分", "en": "Partly"},
            "miss": {"zh": "不是这个", "en": "Not this one"}}
WORDS = {
    "head": {"zh": "报名助手 · 怎么修", "en": "Event Q&A · Which fix"},
    "tickets": {"zh": "日志里的三次出错", "en": "Three failures in the log"},
    "fixes": {"zh": "先试哪种修法", "en": "Fix to try first"},
    "hint": {"zh": "选一种你会先试的修法。", "en": "Pick the fix you would try first."},
    "change": {"zh": "下次规则变了", "en": "After the next change"},
    "request": {"zh": "每次请求", "en": "Each request"},
    "check": {"zh": "怎么检查", "en": "Check"},
    "foot": {"zh": "看三种修法各改在哪里", "en": "Where each fix lands"},
}

# Each case: its label in the log, the question under it, and for each fix: verdict, text, the three costs and,
# for the seat move, groups of 8 attempts (the attempts that succeed in each group; drawn, not sampled).
CASES = (
    {"id": "a",
     "ticket": {"zh": "说周五，通知写的是周四", "en": "Said Friday, the notice says Thursday"},
     "title": {"zh": "截止时间这周改了两次。哪种修法到下次再改时还管用？",
               "en": "The deadline moved twice this week. Which fix still holds after the next move?"},
     "rag": ("fit",
             {"zh": "日期写在通知里，不在模型里。按提问的时间筛通知，让第 2 版进到提示词里，回答也引用它。截止时间再改，只要改一条通知，下一次回答就对了。",
              "en": "The date lives in a notice, not in the model. Filter the notices by the time of the question, so version 2 reaches the prompt and the answer cites it. When the deadline moves again, one edited notice fixes the next answer."},
             ({"zh": "改 1 条通知", "en": "Edit 1 notice"}, {"zh": "提示词多 1,200 个 token", "en": "+1,200 prompt tokens"},
              {"zh": "引用的版本", "en": "Cited version"})),
     "tune": ("miss",
              {"zh": "把「周四」训进参数，只管用到下一条通知。截止时间这周改了两次，就得一周训两次，而且模型说不出自己依据的是哪条通知。",
               "en": "Training Thursday into the weights holds until the next notice. The deadline moved twice this week, so you would train twice a week, and the model still couldn't say which notice it used."},
              ({"zh": "重新训练", "en": "Train again"}, {"zh": "不多花", "en": "Nothing extra"},
               {"zh": "所有日期题重测", "en": "Every date question again"})),
     "rl": ("miss",
            {"zh": "要奖励「周四」，打分程序得先知道是周四，而这个信息就在通知里。与其拿通知去给模型打分，不如直接把通知给模型看。",
             "en": "A reward for Thursday needs a checker that already knows it's Thursday, and that knowledge is the notice. Give the notice to the model instead of grading the model against it."},
            ({"zh": "改打分程序，再训练", "en": "Update the checker, train again"}, {"zh": "不多花", "en": "Nothing extra"},
             {"zh": "打分程序的答案", "en": "The checker's answers"}))},
    {"id": "b",
     "ticket": {"zh": "截止时间埋在回复里", "en": "Deadline buried in the reply"},
     "title": {"zh": "答案是对的，排法不对。用什么教会它这种排法？",
               "en": "The answers are right; the layout isn't. What teaches the layout?"},
     "rag": ("miss",
             {"zh": "对的通知已经在提示词里了，错的是回复的排法。多检索几段，排法也不会变。",
              "en": "The right notice is already in the prompt. The answer is laid out wrong, and more retrieved text won't change the layout."},
             ({"zh": "什么都没变", "en": "Nothing changes"}, {"zh": "提示词多 1,200 个 token", "en": "+1,200 prompt tokens"},
              {"zh": "回复照样埋着", "en": "Same buried replies"})),
     "tune": ("fit",
              {"zh": "如果在提示词里加一句不够，就微调。这种排法可以直接示范：300 条先写日期、再写通知的回复。旧的测试集要留着，免得微调把别的回答弄坏。",
               "en": "Fine-tune, if one line in the prompt isn't enough. You can show the layout directly: 300 replies with the date first and the notice after. Keep the old test set, so the fine-tune doesn't break other answers."},
              ({"zh": "写示范，再训练", "en": "Write examples, train again"}, {"zh": "不多花", "en": "Nothing extra"},
               {"zh": "留出的回复和旧测试集", "en": "Held-out replies, old test set"})),
     "rl": ("miss",
            {"zh": "这种排法能直接示范，写示范更省事也更直接。「日期放在最前面」这种奖励还容易被钻空子：随便哪个日期放在最前面都能得分。",
             "en": "You can show the layout, so examples are cheaper and more direct. A reward for \u201cdate first\u201d is also easy to game: any date at the top scores."},
            ({"zh": "改打分程序，再训练", "en": "Fix the checker, train again"}, {"zh": "不多花", "en": "Nothing extra"},
             {"zh": "人读一部分回复", "en": "Replies a person reads"}))},
    {"id": "c",
     "ticket": {"zh": "换场次：20 次成功 2 次", "en": "Moving a seat: 2 of 20 tries"},
     "title": {"zh": "订座结果事后一查就知道对不对，但没有哪一条回复是唯一的标准答案。用哪种修法？",
               "en": "The bookings are easy to check afterwards, but no single reply is the right one. Which fix?"},
     "rag": ("miss",
             {"zh": "规则助手是知道的，它做不好的是按顺序走完四步。多检索几段文字，不会让它先查座位再退票。",
              "en": "The assistant knows the rules. It fails at doing four steps in order, and more retrieved text won't make it check seats before cancelling."},
             ({"zh": "什么都没变", "en": "Nothing changes"}, {"zh": "提示词多 1,200 个 token", "en": "+1,200 prompt tokens"},
              {"zh": "还是 20 次成功 2 次", "en": "Still 2 in 20"})),
     "tune": ("partly",
              {"zh": "是个好的第一步。写几条走完四步的示范，成功率可能升到 0.3 左右。但工具出错的情况示范里没有，也没有唯一的回复可以照抄。把它当作 RL 之前的热身。",
               "en": "A good first step. Written examples of the four steps can lift the success rate, say to 0.3. But tools fail in ways the examples don't show, and there's no single right reply to copy. Use it as the warm-up for RL."},
              ({"zh": "写示范，再训练", "en": "Write examples, train again"}, {"zh": "不多花", "en": "Nothing extra"},
               {"zh": "事后查订座", "en": "Bookings afterwards"}),
              {"p": "0.3", "groups": ((1, 4), (6,), (0, 3, 7), (2,), (5,), (), (1, 6), (3,), (0, 5), (4, 7), (2,), (6,)),
               "result": {"zh": "12 组里 11 组有成功 · 1 − 0.7⁸ ≈ 94%", "en": "11 of 12 hold a success · 1 − 0.7⁸ ≈ 94%"},
               "label": {"zh": "如果热身后成功率是 0.3，每组 8 次", "en": "Groups of 8 attempts if a warm-up lifts p to 0.3"}}),
     "rl": ("fit",
            {"zh": "用 RL，但先热身。打分程序查一下订座结果，就能给每次尝试打分。可成功率只有 20 次 2 次时，很多组 8 次尝试里一次成功都没有，这些组什么也学不到。所以先用几条写好的换场示范微调一下。",
             "en": "RL, after a warm-up. A checker can score every attempt by looking at the bookings. At 2 in 20, many groups of 8 attempts hold no success, and those groups teach nothing, so fine-tune on a few written seat moves first."},
            ({"zh": "改打分程序", "en": "Fix the checker"}, {"zh": "不多花", "en": "Nothing extra"},
             {"zh": "事后查订座", "en": "Bookings afterwards"}),
            {"p": "0.1", "groups": ((3,), (), (6,), (1, 5), (), (0,), (), (4,), (2,), (), (7,), ()),
             "result": {"zh": "12 组里 7 组有成功 · 1 − 0.9⁸ ≈ 57%", "en": "7 of 12 hold a success · 1 − 0.9⁸ ≈ 57%"},
             "label": {"zh": "成功率 0.1 时，每组 8 次", "en": "Groups of 8 attempts at p = 0.1"}})},
)


def _groups(drawing, lang):
    rows = "".join('<span class="{}">{}</span>'.format("choice-group" + ("" if hits else " is-empty"),
                                                       "".join('<i class="is-hit"></i>' if attempt in hits else "<i></i>"
                                                               for attempt in range(8)))
                   for hits in drawing["groups"])
    return (f'<div class="choice-groups-label"><span>{escape(drawing["label"][lang])}</span>'
            f'<b>{escape(drawing["result"][lang])}</b></div><div class="choice-groups" aria-hidden="true">{rows}</div>')


def case_html(lang: str) -> str:
    """The "Which fix" case. Everything is in the page; the script shows one case and, once the reader picks a fix,
    its verdict. Without the script the case stays folded and the text around it says the same."""
    tickets, titles, verdicts = [], [], []
    for case in CASES:
        first = case is CASES[0]
        tickets.append(f'<button type="button" data-case-pick="{case["id"]}" aria-pressed="{str(first).lower()}">'
                       f'<b>{case["id"].upper()}</b><span>{escape(case["ticket"][lang])}</span></button>')
        titles.append(f'<p class="feed-case-title" data-for="{case["id"]}"{"" if first else " hidden"}>'
                      f'{escape(case["title"][lang])}</p>')
        for fix in FIXES:
            verdict, text, costs, *drawing = case[fix]
            cells = "".join(f'<span><small>{escape(WORDS[key][lang])}</small>{escape(cost[lang])}</span>'
                            for key, cost in zip(("change", "request", "check"), costs))
            verdicts.append(f'<div class="choice-verdict" data-for="{case["id"]}-{fix}" data-verdict="{verdict}" data-fix="{fix}" hidden>'
                            f'<p><b>{escape(VERDICTS[verdict][lang])} · {escape(FIX_NAMES[fix][lang])}</b>{escape(text[lang])}</p>'
                            f'{_groups(drawing[0], lang) if drawing else ""}<div class="choice-costs">{cells}</div></div>')
    options = "".join(f'<button type="button" data-fix-pick="{fix}" data-fix="{fix}" aria-pressed="false">{escape(FIX_NAMES[fix][lang])}</button>'
                      for fix in FIXES)
    return (f'<div class="feed-case choice-case" data-choice-case>'
            '<span id="choice-case" data-language-landmark></span>'
            f'<div class="feed-case-head">{escape(WORDS["head"][lang])}<span>A / B / C</span></div>'
            '<div class="choice-work" hidden>'
            f'<div class="choice-tickets" role="group" aria-label="{escape(WORDS["tickets"][lang])}">{"".join(tickets)}</div>'
            f'{"".join(titles)}'
            f'<div class="feed-case-options" role="group" aria-label="{escape(WORDS["fixes"][lang])}">{options}</div>'
            f'<div class="choice-answer" aria-live="polite"><p class="choice-hint">{escape(WORDS["hint"][lang])}</p>{"".join(verdicts)}</div>'
            '</div>'
            f'<div class="feed-case-foot"><a href="#where-each-fix-lands">{escape(WORDS["foot"][lang])} →</a></div></div>')


MAP = {
    "question": {"zh": "提问", "en": "Question"}, "prompt": {"zh": "提示词", "en": "Prompt"},
    "model": {"zh": "模型", "en": "Model"}, "weights": {"zh": "参数", "en": "weights"},
    "reply": {"zh": "回复", "en": "Reply"}, "rag": {"zh": "检索", "en": "Retrieval"},
    "tune": {"zh": "微调", "en": "Fine-tune"}, "rl": {"zh": "RL", "en": "RL"},
    "once": {"zh": "只管这一次请求", "en": "this request only"}, "later": {"zh": "以后每次请求", "en": "every later request"},
    "score": {"zh": "打分", "en": "score"},
    "label": {"zh": "提问经过提示词进入模型，再变成回复。检索改的是这一次的提示词；微调和 RL 改的是模型参数。",
              "en": "A question goes through the prompt into the model and out as a reply. Retrieval changes this request's prompt; fine-tuning and RL change the model's weights."},
    "caption": {"zh": "检索只改这一次请求的提示词。微调和 RL 改的是参数：一个从写好的回复里学，一个从对自己尝试的打分里学。",
                "en": "Retrieval changes the prompt of one request. Fine-tuning and RL change the weights, from written replies or from scored attempts."},
}
ROWS = (
    ("learns", {"zh": "从哪里学", "en": "Learns from"},
     {"rag": {"zh": "文档，带版本和权限", "en": "Documents, with versions and permissions"},
      "tune": {"zh": "别人写好的回复", "en": "Replies someone wrote"},
      "rl": {"zh": "对自己尝试的打分", "en": "Scores on its own attempts"}}),
    ("change", {"zh": "下次规则变了", "en": "After the next change"},
     {"rag": {"zh": "改文档，下一次请求就用上", "en": "Edit the document; the next request sees it"},
      "tune": {"zh": "重新收集示范，再训练", "en": "Collect new examples, train again"},
      "rl": {"zh": "改打分程序，再训练", "en": "Fix the checker, train again"}}),
    ("cost", {"zh": "每次请求的成本", "en": "Cost per request"},
     {"rag": {"zh": "多出的提示词 token，一次检索", "en": "Extra prompt tokens, a search call"},
      "tune": {"zh": "不多花", "en": "Nothing extra"}, "rl": {"zh": "不多花", "en": "Nothing extra"}}),
    ("failure", {"zh": "常见的失败", "en": "Typical failure"},
     {"rag": {"zh": "进到提示词里的是错的或旧的段落", "en": "The wrong or an old passage reaches the prompt"},
      "tune": {"zh": "自信地说出旧事实；忘掉别的本事", "en": "Says old facts confidently; forgets other skills"},
      "rl": {"zh": "学会讨好打分程序", "en": "Learns to please the checker"}}),
    ("check", {"zh": "怎么检查", "en": "How to check it"},
     {"rag": {"zh": "检索到的版本，引用的段落", "en": "Retrieved version, cited passage"},
      "tune": {"zh": "留出的回复，加上旧测试集", "en": "Held-out replies, plus the old test set"},
      "rl": {"zh": "打分程序，加上人读的一部分回复", "en": "The checker, plus replies a person reads"}}),
)
TABLE_NAMES = {"rag": {"zh": "检索（RAG）", "en": "Retrieval (RAG)"},
               "tune": {"zh": "微调（SFT、LoRA）", "en": "Fine-tuning (SFT, LoRA)"},
               "rl": {"zh": "强化学习（RL）", "en": "RL"}}


def _box(x, y, w, h, text, kind="plain", sub=None):
    style = {"plain": 'class="map-box"', "model": 'class="map-model"', "rag": 'class="map-fix" data-fix="rag"',
             "tune": 'class="map-fix" data-fix="tune"', "rl": 'class="map-fix" data-fix="rl"'}[kind]
    cx = x + w / 2
    if sub:
        label = (f'<text x="{cx:g}" y="{y + h / 2 - 3:g}" text-anchor="middle" class="map-strong">{escape(text)}</text>'
                 f'<text x="{cx:g}" y="{y + h / 2 + 15:g}" text-anchor="middle" class="map-small">{escape(sub)}</text>')
    else:
        bold = ' class="map-strong"' if kind in ("rag", "tune", "rl") else ""
        label = f'<text x="{cx:g}" y="{y + h / 2 + 5:g}" text-anchor="middle"{bold}>{escape(text)}</text>'
    return f'<g {style}><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8"/>{label}</g>'


def _arrow(path, kind="plain"):
    return f'<path class="map-arrow" data-fix="{kind}" d="{path}" marker-end="url(#map-head-{kind})"/>'


def _heads(prefix):
    return "<defs>" + "".join(
        f'<marker id="map-head-{kind}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
        f'<path d="M0 0L10 5L0 10z" class="map-head" data-fix="{kind}"/></marker>' for kind in ("plain", "rag", "tune", "rl")
    ).replace('id="map-head-', f'id="{prefix}-head-').replace('url(#map-head-', f'url(#{prefix}-head-') + "</defs>"


def _svg(lang, wide):
    t = {key: value[lang] for key, value in MAP.items()}
    if wide:
        parts = [_box(10, 88, 104, 48, t["question"]), _box(150, 88, 120, 48, t["prompt"]),
                 _box(306, 78, 150, 68, t["model"], "model", t["weights"]), _box(492, 88, 120, 48, t["reply"]),
                 _arrow("M114 112h30"), _arrow("M270 112h30"), _arrow("M456 112h30"),
                 _box(150, 14, 120, 40, t["rag"], "rag"), _arrow("M210 54v28", "rag"),
                 f'<text x="220" y="74" class="map-note" data-fix="rag">{escape(t["once"])}</text>',
                 _box(290, 170, 88, 40, t["tune"], "tune"), _arrow("M334 170v-20", "tune"),
                 _box(386, 170, 88, 40, t["rl"], "rl"), _arrow("M430 170v-20", "rl"),
                 '<path class="map-score" d="M552 136v54h-78"/>',
                 f'<text x="560" y="168" class="map-note" data-fix="rl">{escape(t["score"])}</text>',
                 f'<text x="382" y="226" text-anchor="middle" class="map-note">{escape(t["later"])}</text>']
        box, prefix = "0 0 622 232", "map-w"
    else:
        parts = [_box(20, 8, 150, 44, t["question"]), _arrow("M95 52v28"), _box(20, 84, 150, 44, t["prompt"]),
                 _box(206, 84, 118, 44, t["rag"], "rag"), _arrow("M206 106h-32", "rag"),
                 f'<text x="265" y="146" text-anchor="middle" class="map-note" data-fix="rag">{escape(t["once"])}</text>',
                 _arrow("M95 128v40"), _box(20, 172, 150, 64, t["model"], "model", t["weights"]),
                 _box(206, 166, 118, 36, t["tune"], "tune"), _arrow("M206 184h-32", "tune"),
                 _box(206, 212, 118, 36, t["rl"], "rl"), _arrow("M206 230h-32", "rl"),
                 f'<text x="265" y="268" text-anchor="middle" class="map-note">{escape(t["later"])}</text>',
                 _arrow("M95 236v48"), _box(20, 288, 150, 44, t["reply"]),
                 '<path class="map-score" d="M170 310h95v-28"/>',
                 f'<text x="272" y="300" class="map-note" data-fix="rl">{escape(t["score"])}</text>']
        box, prefix = "0 0 340 340", "map-n"
    body = "".join(parts).replace("url(#map-head-", f"url(#{prefix}-head-")
    return (f'<svg class="{"map-wide" if wide else "map-narrow"}" viewBox="{box}" role="img" aria-label="{escape(t["label"])}">'
            f'{_heads(prefix)}{body}</svg>')


def map_html(lang: str) -> str:
    """Where each fix lands, then the comparison: a table on a wide page, one card per fix on a phone."""
    head = "".join(f'<th scope="col" data-fix="{fix}">{escape(TABLE_NAMES[fix][lang])}</th>' for fix in FIXES)
    body = "".join(f'<tr><td>{escape(name[lang])}</td>'
                   + "".join(f'<td>{escape(cells[fix][lang])}</td>' for fix in FIXES) + "</tr>"
                   for _, name, cells in ROWS)
    cards = "".join(f'<section class="fix-card" data-fix="{fix}"><p class="fix-card-name">{escape(TABLE_NAMES[fix][lang])}</p><dl>'
                    + "".join(f'<dt>{escape(name[lang])}</dt><dd>{escape(cells[fix][lang])}</dd>' for _, name, cells in ROWS)
                    + "</dl></section>" for fix in FIXES)
    # a bare <table>: build.wrap_tables puts it in the page's own scroll box, as it does for Markdown tables
    return (f'<div class="fix-map-block"><figure class="fix-map">{_svg(lang, True)}{_svg(lang, False)}'
            f'<figcaption>{escape(MAP["caption"][lang])}</figcaption></figure>'
            f'<div class="fix-compare compact-table"><table><thead><tr><th></th>{head}</tr></thead>'
            f'<tbody>{body}</tbody></table><div class="fix-cards">{cards}</div></div></div>')
