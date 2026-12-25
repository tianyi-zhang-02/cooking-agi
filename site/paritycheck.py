#!/usr/bin/env python3
"""中英对照检查：每篇笔记的 .md 与 .en.md 在结构上是否一致。

    python3 site/paritycheck.py            # 报告
    python3 site/paritycheck.py --strict   # 有缺口就返回非零（给 CI 用）

它不比较措辞，只比较**结构**：有没有英文版、标题数、代码块、公式块、表格行、
折叠块、交互 widget、主线标记、图片。中文笔记里概念卡的英文背面不算结构（那是翻译）。结构对得上，不代表翻译得好；结构对不上，几乎一定
是某一边少了内容。规范见 EDITORIAL.md 的“双语阅读原则”。
"""
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

COUNTERS = {
    "h2": r"(?m)^## ", "h3": r"(?m)^### ", "code": r"(?m)^```", "math": r"(?s)(?<!\\)\$\$.*?(?<!\\)\$\$",
    "table rows": r"(?m)^\|", "details": r"<details", "widgets": r"<!--\s*widget:", "path markers": r"<!--\s*path:", "images": r"!\[|<img ",
}


def own_language(text: str) -> str:
    """A Chinese note may carry an English back-face on its concept cards (flipped in place on the
    site). That face is a translation, not structure: drop it, and the flip copy of each recipe item,
    so the note is compared with its English page one-to-one. English pages carry no Chinese faces."""
    for marker in (r'<div class="concept-face concept-en"[^>]*>', r'<div class="recipe-face" data-concept-en>'):
        while True:
            m = re.search(marker, text)
            if not m:
                break
            depth, end = 0, None
            for t in re.finditer(r"<div\b[^>]*>|</div>", text[m.start():]):
                depth += 1 if t.group(0).startswith("<div") else -1
                if depth == 0:
                    end = m.start() + t.end()
                    break
            if end is None:
                break
            text = text[:m.start()] + text[end:]
    return text


def shape(text: str) -> dict:
    text = own_language(text)
    fenced = re.sub(r"```.*?```", "```\n```", text, flags=re.S)     # headings inside code are not headings
    out = {k: len(re.findall(rx, fenced if k in ("h2", "h3", "table rows", "math") else text)) for k, rx in COUNTERS.items()}
    out["code"] //= 2
    return out


def source_issues(text: str) -> list[str]:
    prose = re.sub(r"```.*?```|~~~.*?~~~", "", own_language(text), flags=re.S)
    issues = []
    if re.search(r"(?m)^\s*\$\s*$", prose):
        issues.append("多行公式需要 $$，不能用单独一行的 $")
    if len(re.findall(r"(?<!\\)\$\$", prose)) % 2:
        issues.append("$$ 公式分隔符没有成对闭合")
    return issues


def published_sources(nav, root):
    claimed = {source for section in nav["section"] for source in section.get("include", [])}
    seen = set()
    for section in nav["section"]:
        directory = root / section["dir"]
        files = [path for path in directory.glob("*.md")
                 if not path.name.endswith(".en.md")
                 and path.relative_to(root).as_posix() not in claimed]
        files += [root / source for source in section.get("include", []) if (root / source).exists()]
        if section["dir"] == ".":
            files = [path for path in files if path.name in section.get("order", [])]
        for source in sorted(files):
            if source not in seen:
                seen.add(source)
                yield source


def main() -> int:
    nav = tomllib.loads((ROOT / "site" / "nav.toml").read_text(encoding="utf-8"))
    sources = list(published_sources(nav, ROOT))
    missing, drift, invalid = [], [], []
    for source in sources:
        if source == ROOT / "README.md":
            zh, en = ROOT / "README.zh.md", ROOT / "README.md"
        else:
            zh, en = source, source.with_name(source.stem + ".en.md")
        rel = zh.relative_to(ROOT).as_posix()
        if not en.exists():
            missing.append(rel)
            continue
        chinese = zh.read_text(encoding="utf-8")
        english = en.read_text(encoding="utf-8")
        for path, text in ((zh, chinese), (en, english)):
            for issue in source_issues(text):
                invalid.append((path.relative_to(ROOT).as_posix(), issue))
        a, b = shape(chinese), shape(english)
        diff = {k: (a[k], b[k]) for k in a if a[k] != b[k]}
        if diff:
            drift.append((rel, diff))

    print(f"检查了 {len(sources)} 篇笔记\n")
    print(f"缺英文版：{len(missing)} 篇")
    for rel in missing:
        print(f"  - {rel}")
    print(f"\n结构不一致：{len(drift)} 篇   （中文 → 英文）")
    for rel, diff in sorted(drift, key=lambda x: -sum(abs(a - b) for a, b in x[1].values())):
        print(f"  - {rel}: " + ", ".join(f"{k} {a}→{b}" for k, (a, b) in diff.items()))
    print(f"\n公式分隔符问题：{len(invalid)} 处")
    for rel, issue in invalid:
        print(f"  - {rel}: {issue}")
    if not missing and not drift and not invalid:
        print("\n✓ 中英两版结构一致")
    return 1 if ("--strict" in sys.argv and (missing or drift or invalid)) else 0


if __name__ == "__main__":
    sys.exit(main())
