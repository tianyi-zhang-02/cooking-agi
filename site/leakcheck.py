#!/usr/bin/env python3
"""公开仓库的泄漏扫描。构建前跑，命中即让 CI 失败。

2026-10 起本站只有这一个仓库（原来的私有仓库已归档），这里就是唯一一道闸门：
网页上的编辑、本地提交、别的机器上的改动，都要过它。

这里只放**类别级**的模式：雇主与平台的内部叫法、形如超参的东西、形如内部代码路径的东西。
不放具体要挡的数值：一张写着真实百分比或集群规模的正则表，本身就会泄露它要保护的信息。
所以它认不出某个具体数值，只认得出"这看起来像是不该出现在这儿的配置"；
具体数值要靠写作时就不写进来。
"""

import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RULES = [
    ("local personal path", r"(?<![\w/.-])(?:file://)?(?:/Users/|/home/|[A-Z]:\\Users\\)[^\s)\]>]+"),
    # 雇主与平台内部叫法
    ("employer / internal term", r"linkedin|领英|字节跳动|bytedance"),
    # 形如集群规模与超参。12-infra/ 讲的是公开的硬件与集群配置（厂商规格书里的“8 GPUs”“NVL72”），
    # 00-foundations/scaling/ 用“几张卡跑几天”把算力预算换成 FLOPs，教学假设里的 GPU 数量就是正文本身，
    # 所以只对这两个目录放行这一条；雇主名称、内部配置键等其他规则照常生效。
    ("cluster size / hyperparam", r"^(?!12-infra/|00-foundations/scaling/)", r"\b\d+\s*(张卡|块卡|GPUs?|devices)\b|world_size\s*=\s*\d+"),
    ("internal config key", r"per_device\w*\s*[:=]\s*\d+|in_batch_negatives"),
    # 形如内部代码路径
    ("internal code path", r"\b\w+\.py:\d+"),
]
EXEMPT = [r"sub-1B", r"pytorch\.org", r"^\s*<!--"]

PUBLIC_REFERENCE_URLS = {
    "https://huggingface.co/ByteDance/Ouro-1.4B/blob/7ea635ba1575ae9ab4ae1d83d83e16a6e47fe696/modeling_ouro.py":
        "Public model implementation, pinned for the looped-model code audit; surrounding text remains scanned.",
    "https://github.com/ByteDance-Seed/Depth-Anything-3":
        "Public research repository cited by the perception notes for Depth Anything 3; surrounding text remains scanned.",
}


def redact_public_reference_urls(line):
    for url in PUBLIC_REFERENCE_URLS:
        line = re.sub(re.escape(url) + r'(?=[\s)<>]|$)', '[public source]', line)
    return line


def note_directories(root):
    numbered = sorted(path.name for path in root.iterdir()
                      if path.is_dir() and re.match(r"^\d{2}-", path.name))
    return numbered + ["papers", "interview", "practice", "learn", "community", "discussions", "skills"]


SCAN = note_directories(ROOT)


def owner_profile_issues(owner, outcomes, crew):
    owner = owner.casefold()
    issues = []
    for record in outcomes.get("records", []):
        if str(record.get("github", "")).casefold() == owner:
            issues.append(("community/outcomes.json", "owner career record"))
    for person in crew.get("crew", []):
        if str(person.get("login", "")).casefold() == owner:
            fields = set(person) - {"login"}
            if fields:
                issues.append(("crew.toml", "owner profile fields: " + ", ".join(sorted(fields))))
    return issues


def personal_record_hits(root):
    nav = tomllib.loads((root / "site/nav.toml").read_text(encoding="utf-8"))
    owner = nav["site"]["repo"].split("/", 1)[0]
    outcomes = json.loads((root / "community/outcomes.json").read_text(encoding="utf-8"))
    crew = tomllib.loads((root / "crew.toml").read_text(encoding="utf-8"))
    return [(filename, 1, "personal publication boundary", label,
             "Keep contribution attribution separate from personal profiles and career records.")
            for filename, label in owner_profile_issues(owner, outcomes, crew)]


def main():
    exempt = [re.compile(p, re.IGNORECASE) for p in EXEMPT]
    rules = []
    for r in RULES:
        label, scope, rx = (r[0], None, r[1]) if len(r) == 2 else r
        rules.append((label, re.compile(scope) if scope else None,
                      re.compile(rx, re.IGNORECASE)))

    # the note folders, the pages that sit at the root, and the one file
    # contributors are invited to edit themselves
    targets = [f for d in SCAN for f in (ROOT / d).rglob("*.md")]
    targets += sorted(ROOT.glob("*.md"))
    if (ROOT / "crew.toml").exists():
        targets.append(ROOT / "crew.toml")
    if (ROOT / "site/collaboration.toml").exists():
        targets.append(ROOT / "site/collaboration.toml")
    # the study plans' names and lines are published on the plan pages
    if (ROOT / "site/plans.toml").exists():
        targets.append(ROOT / "site/plans.toml")

    hits = personal_record_hits(ROOT)
    for f in targets:
        rel = f.relative_to(ROOT).as_posix()
        for i, line in enumerate(f.read_text(encoding="utf-8",
                                             errors="replace").splitlines(), 1):
            if any(e.search(line) for e in exempt):
                continue
            for label, scope, rx in rules:
                if scope and not scope.search(rel):
                    continue
                m = rx.search(redact_public_reference_urls(line))
                if m:
                    hits.append((rel, i, label, m.group(0), line.strip()[:88]))

    if hits:
        print(f"\n✗ 泄漏检查未通过：{len(hits)} 处\n", file=sys.stderr)
        for rel, i, label, matched, line in hits:
            print(f"  {rel}:{i}  [{label}]  «{matched}»", file=sys.stderr)
            print(f"      {line}\n", file=sys.stderr)
        print("这是公开仓库。要么改写这一行，要么——如果确属误报——"
              "在 site/leakcheck.py 的 EXEMPT 里加一条并说明理由。", file=sys.stderr)
        return 1
    print("✓ 泄漏检查通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
