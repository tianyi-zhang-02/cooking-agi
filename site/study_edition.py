import functools
import html
import json
from pathlib import Path
import tomllib
from typing import NamedTuple


ATTENTION_NOTE = "00-foundations/core/multi-head-attention.md"


class Check(NamedTuple):
    question: str
    prompt: str
    answer: str
    alternative: str
    distractor: str
    explanation: str
    takeaway: str
    anchor: str


@functools.cache
def checks():
    result = {ATTENTION_NOTE: {lang: mask_check(lang == "zh") for lang in ("zh", "en")}}
    for path in sorted(Path(__file__).with_name("quick_checks").glob("*.toml")):
        for note, locales in tomllib.loads(path.read_text(encoding="utf-8")).items():
            if note in result or set(locales) != {"zh", "en"}:
                raise ValueError(f"{path}: expected one bilingual check for {note}")
            result[note] = {}
            for lang, fields in locales.items():
                if not isinstance(fields, list) or len(fields) != len(Check._fields) or not all(
                        isinstance(field, str) and field.strip() for field in fields):
                    raise ValueError(f"{path}: incomplete check for {note} ({lang})")
                check = Check(*fields)
                if len({choice.casefold().strip() for choice in check[2:5]}) != 3:
                    raise ValueError(f"{note}: duplicate choices ({lang})")
                result[note][lang] = check
    return result


def mask_check(zh):
    anchor = "3-softmax" if zh else "3-apply-softmax-to-every-row"
    if zh:
        question = "把分数改成 0，就能遮住下一个词吗？"
        context = "还是「小猫 / 爱 / 睡觉」。头 A 在「爱」这一行的分数是 [ln 3, 0, ln 4]。把最后一项换成 0，做完 softmax，「睡觉」占多少权重？"
        explanation = "三个分数取指数后是 3、1、1，「睡觉」占五份里的一份。"
        takeaway = "分数为 0，权重却不为 0，因为 e⁰ = 1。用 −∞ 遮住这个位置，才能让它从 softmax 的分母里消失。"
    else:
        question = "Does a score of zero hide the next token?"
        context = "In “Cats / love / naps,” head A assigns scores of [ln 3, 0, ln 4] at “love.” Replace only the last score with 0. What weight does “naps” get after softmax?"
        explanation = "Exponentiating the scores gives 3, 1, 1. “Naps” gets one share out of five."
        takeaway = "A score of zero still adds 1 to the softmax denominator. Masking with −∞ adds nothing, so the other tokens split all the weight."
    return Check(question, context, "20%", "0%", "50%", explanation, takeaway, anchor)


def mask_figure(zh, source, check):
    if zh:
        headers = ("处理方式", "分数", "占比", "「睡觉」的权重")
        labels = ("加 −∞", "改成 0", "加 0")
        reasons = (
            "换成 −∞ 才是 0%。这次填的是 0，取指数后得到 3、1、1，所以「睡觉」仍占 1/5，也就是 20%。",
            "对，20%。" + check.explanation,
            "给 ln 4 加 0，分数没变，才是 50%。这次要把它改成 0。取指数后，四份变一份，所以是 1 / (3 + 1 + 1) = 20%。",
        )
    else:
        headers = ("Change", "Score", "Share", "Weight of “naps”")
        labels = ("Add −∞", "Set to 0", "Add 0")
        reasons = (
            "You’d get 0% with −∞. A score of zero becomes 1 after exponentiation, so “naps” still gets one share out of five: 20%.",
            "Right, 20%. " + check.explanation,
            "Adding 0 leaves ln 4 unchanged, so you’d get 50%. Replacing it with 0 turns four shares into one: 1 / (3 + 1 + 1) = 20%.",
        )
    buttons, rows = [], []
    for label, score, mass, reason in zip(labels, ("−∞", "0", "ln 4"), (0, 1, 4), reasons):
        total = 3 + 1 + mass
        share = f"{mass / total:.0%}"
        buttons.append(f'<button type="button" aria-pressed="false" data-reason="{reason}">{share}</button>')
        highlight = ' class="mask-answer"' if score == "0" else ""
        rows.append(f'<tr{highlight}><th scope="row">{label}</th><td>{score}</td>'
                    f'<td>{mass} / {total}</td><td>{share}</td></tr>')
    headings = "".join(f'<th scope="col">{label}</th>' for label in headers)
    return (f'<div class="mask-check" id="mask-question"><p>{check.prompt}</p>'
            f'<div class="mask-choices" hidden role="group" aria-label="{check.question}">{"".join(buttons)}</div>'
            f'<p class="mask-reason" role="status"></p><div class="mask-result compact-table">'
            f'<table><thead><tr>{headings}</tr></thead><tbody>{"".join(rows)}</tbody></table>'
            f'<p class="mask-takeaway"><b>{"记住这点" if zh else "Takeaway"}</b>{check.takeaway}</p></div>'
            f'<div class="mask-actions"><button type="button" hidden>{"再试一次" if zh else "Try again"}</button>'
            f'<a href="{source}">{"回看原文推导" if zh else "See the derivation"} →</a></div></div>')


def worked_trace(note, zh):
    if note == "00-foundations/deep-dives/kv-cache-and-inference.md":
        labels = ("已缓存", "刚采样") if zh else ("Cached", "Sampled")
        rows = [(labels[0], "ABC"), (labels[1], "D")]
    elif note == "06-systems/runtime-reading/prefill-decode.md":
        rows = [("Prefill", "ABCD→E"), ("Decode 1", "E→F"), ("Decode 2", "F→G")]
    elif note == "00-foundations/deep-dives/attention-kernels.md":
        labels = ("第一块", "合并后") if zh else ("Block 1", "Merged")
        rows = [(labels[0], "50 ÷ 3 ≈ 16.67"), (labels[1], "50 ÷ 6 ≈ 8.33")]
    elif note == "05-post-training/rlhf/ppo-clipping.md":
        labels = ("原分支", "裁剪后") if zh else ("Raw", "Clipped")
        rows = [(labels[0], "1.5 × (−0.6) = −0.90"), (labels[1], "1.2 × (−0.6) = −0.72")]
    else:
        return ""
    lines = []
    for label, value in rows:
        if value[0].isalpha():
            value = "".join(f"<span>{token}</span>" if token != "→" else token for token in value)
        lines.append(f"<dt>{label}</dt><dd>{value}</dd>")
    return f'<dl class="worked-trace">{"".join(lines)}</dl>'


def solution(note, check, zh):
    return (f'<p><span class="quick-key"><strong>{html.escape(check.answer)}</strong> · </span>{html.escape(check.explanation)}</p>'
            f'{worked_trace(note, zh)}'
            f'<p class="mask-takeaway"><b>{"记住这点" if zh else "Takeaway"}</b>{html.escape(check.takeaway)}</p>')


def exercise(note, lang, source):
    check = checks()[note][lang]
    zh = lang == "zh"
    if note == ATTENTION_NOTE:
        return mask_figure(zh, source, check)
    options = html.escape(json.dumps(check[2:5], ensure_ascii=False))
    return (f'<div class="quick-exercise" data-options="{options}"><p>{html.escape(check.prompt)}</p>'
            f'<div class="quick-solution">{solution(note, check, zh)}</div>'
            f'<a href="{source}">{"回看原文" if zh else "Read the explanation"} →</a></div>')


def illustration(notes):
    if notes:
        left = "M86 39 Q57 20 20 26 L33 73 Q63 68 98 87 Z"
        right = "M86 39 Q111 14 149 11 L161 55 Q127 60 98 87 Z"
        pages = ""
        for depth in (8, 5, 2, 0):
            pages += f'<g transform="translate(0 {depth})"><path d="{left}"/><path d="{right}"/></g>'
        art = f'<g fill="var(--page)" stroke="var(--edge)" stroke-width="1.05">{pages}</g>'
        art += '<path d="M114 23 Q121 19 128 17 L131 30 L126 29 L122 34 Z" fill="var(--tint-ink)"/>'
        for offset in (0, 6, 12):
            art += f'<path d="M34 {37+offset} Q56 {34+offset} 75 {46+offset}" fill="none" stroke="var(--rule-art)" stroke-width="1.3"/>'
    else:
        art = '<g stroke="var(--edge)" stroke-width="1.15" stroke-linejoin="round"><path d="M26 44 L128 14 L157 64 L55 94 Z" fill="var(--tint-ink)"/><path d="M22 39 L129 13 L151 63 L44 89 Z" fill="var(--page)"/><path d="M31 22 L142 22 L141 78 L30 78 Z" fill="var(--page)" transform="rotate(-7 85 50)"/></g>'
        art += '<g transform="rotate(-7 85 50)" fill="none"><path d="M43 41 h8 m-8 8 h8 m-8 8 h8" stroke="var(--rule-art)" stroke-width="2"/><path d="M60 41 h47 m-47 8 h33 m-33 8 h40" stroke="var(--edge)" stroke-width="1.3"/><path d="M117 28 v16 l5-4 5 4 V28" fill="var(--tint-ink)"/></g>'
    return f'<svg class="edition-art" viewBox="0 0 178 105" focusable="false" aria-hidden="true">{art}</svg>'
