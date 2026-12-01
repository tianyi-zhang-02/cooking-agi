"""Build the static site from the markdown notes.

Design goals, in order:

  1. The notes stay pure markdown. No front matter, no shortcodes, nothing that
     makes a file render worse on GitHub than it does here. Everything the site
     needs lives in site/nav.toml and site/glossary.tsv.
  2. Adding a note is dropping a .md into a section folder. Nothing to register.
  3. Zero runtime dependencies for the reader; two build-time ones (markdown,
     pygments) that CI installs.

Usage:
    python site/build.py            # -> _site/
    python site/build.py --serve    # build, then serve on :8000
"""

from __future__ import annotations

import argparse
import base64
import difflib
import functools
import hashlib
import math
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

import markdown
import agent_api
import collaboration
import curriculum
import figures
import track_art
import learning_views
import prep_progress
import readme_cards
import topic_coverage
import technology_chronicle
from markdown.extensions.toc import TocExtension, slugify

ROOT = Path(__file__).resolve().parent.parent
SITE = Path(__file__).resolve().parent
OUT = ROOT / "_site"

# tags whose text must never be touched by the glossary annotator
# headings stay clean: an inline gloss there is noise, and it would
# disagree with the (unannotated) text used in the table of contents
PROTECTED = {"code", "pre", "a", "script", "style", "abbr",
             "h1", "h2", "h3", "h4", "h5", "h6", "button", "label",
             "summary", "option", "svg"}

# Structured components whose text is laid out by CSS. An inline gloss chip
# inside one splits a word in half and breaks the grid, so they are skipped
# wholesale -- the annotation belongs in running prose, not in a summary card.
NOGLOSS_CLASSES = {"lesson-recipe", "taste-check", "widget", "mermaid", "topic-coverage",
                   "study-atlas", "study-route", "track-map", "track-context", "worked-update", "engine-map", "technology-tree", "tree-eras", "rl-budget", "qb-index", "qb-tools", "prep-progress", "prep-note", "study-workspace",
                   "home-block", "term", "curriculum-card", "curriculum-hero",
                   "lab-matrix", "bilingual-intro",
                   "drl-flow", "drl-paths", "drl-lab", "interview-roles", "method-map",
                   "paper-fig", "paper-fig-link"}

GLOSS_BLOCKS = {"p", "li", "td", "th", "dd"}
GLOSSARY_COMPOUND_EXCLUSIONS = {"方差": ("平方差", "立方差")}

# elements that never carry an end tag, so they must not push onto the stack
VOID = {"br", "img", "hr", "input", "meta", "link", "source", "col", "wbr"}


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
def load_nav():
    with open(SITE / "nav.toml", "rb") as f:
        return tomllib.load(f)


def load_roadmap():
    """site/roadmap.toml: the tracks, stages and modules shown on the home page."""
    f = SITE / "roadmap.toml"
    return tomllib.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def load_glossary(filename="glossary.tsv"):
    """中文 -> (English, gloss). Longest terms first so 多头注意力 wins over 注意力."""
    terms = []
    for line in (SITE / filename).read_text(encoding="utf-8").splitlines():
        line = line.rstrip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) >= 2:
            terms.append((parts[0].strip(), parts[1].strip(),
                          parts[2].strip() if len(parts) > 2 else ""))
    return sorted(terms, key=lambda t: -len(t[0]))


def glossary_for_page(page, terms):
    filename = {
        "deep-rl": "glossary.deep-rl.tsv",
        "ml-systems": "glossary.systems.tsv",
        "runtime": "glossary.systems.tsv",
    }.get(page.section.get("group"))
    if filename is None:
        return terms
    scoped = load_glossary(filename)
    names = {term[0] for term in scoped}
    return sorted(scoped + [term for term in terms if term[0] not in names],
                  key=lambda term: -len(term[0]))


# --------------------------------------------------------------------------- #
# git / github metadata
# --------------------------------------------------------------------------- #
def git(*args, default=""):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return default


def last_updated(rel_path: str) -> str:
    """ISO date of the last commit that touched this file (empty if uncommitted)."""
    return git("log", "-1", "--format=%cI", "--", rel_path)


@functools.lru_cache(maxsize=1)
def crew_countries():
    """Where each login says they are, from crew.toml. One place, or two split evenly."""
    path = ROOT / "crew.toml"
    if not path.exists():
        return {}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        print(f"  note: crew.toml is not valid TOML ({e}); ignoring it")
        return {}
    out = {}
    for person in data.get("crew", []):
        login = person.get("login")
        said = person.get("countries") or person.get("country") or []
        if isinstance(said, str):
            said = [said]
        codes = [c for c in (str(x).strip().upper() for x in said) if c]
        if login and codes:
            out[str(login).strip().lower()] = tuple(dict.fromkeys(codes))
    return out


def contributor_name(name: str, email: str) -> str:
    name = name.strip()
    if email.strip().casefold() == "noreply@anthropic.com" or name.casefold() == "claude code":
        return "Claude Code"
    if name.casefold() in {"codex", "openai codex"}:
        return "Codex"
    return name


def crew_ai_collaborators():
    path = ROOT / "crew.toml"
    if not path.exists():
        return {}
    credits = {}
    for entry in tomllib.loads(path.read_text(encoding="utf-8")).get("ai", []):
        name = contributor_name(entry.get("name", ""), "")
        if not name or name in credits or not entry.get("zh") or not entry.get("en"):
            raise ValueError("AI credits need unique names and bilingual descriptions")
        credits[name] = {language: entry[language] for language in ("zh", "en")}
    return credits


def contributors(repo: str):
    """Everyone who has committed or is credited as a co-author, most recent first.

    Tries the GitHub API for avatars (CI has a token and it is the accurate
    source), falls back to `git log` so a local build still works offline.
    """
    recency, earliest, counts = {}, {}, {}
    ai_credits = crew_ai_collaborators()
    ai_names = {"Claude Code", "Codex"} | set(ai_credits)
    ai_models = {}
    log = git(
        "log",
        "--format=%aN%x09%aE%x09%cI%x09%(trailers:key=Co-authored-by,valueonly,separator=%x1f)",
    )  # %aN/%aE: names as .mailmap maps them, so one person who committed under two names counts once
    trailers = [line.split("\t", 3)[3] for line in log.splitlines() if line.count("\t") >= 3]
    credited = sorted({c.strip() for trailer in trailers for c in trailer.split("\x1f") if c.strip()})
    mapped = git("check-mailmap", *credited).splitlines() if credited else []
    mailmap = (dict(zip(credited, mapped)) if len(mapped) == len(credited)
               and all(re.fullmatch(r"[^\t]+<[^>]+>", line) for line in mapped) else {})
    for line in log.splitlines():
        parts = line.split("\t", 3)
        if len(parts) < 3:
            continue
        name, email, when = parts[:3]
        identities = [(name, email)]
        credits = parts[3] if len(parts) == 4 else ""
        for credit in credits.split("\x1f"):
            credit = mailmap.get(credit.strip(), credit)  # co-author trailers through .mailmap too
            match = re.match(r"\s*(.*?)\s*<([^>]+)>\s*$", credit)
            if match:
                identities.append(match.groups())
        seen = set()
        for name, email in identities:
            key = contributor_name(name, email)
            if key in ai_names:
                ai_models.setdefault(key, set()).add(name.strip())
            if key in seen:
                continue
            seen.add(key)
            counts[key] = counts.get(key, 0) + 1
            if key not in recency or when > recency[key][0]:
                recency[key] = (when, email.strip())
            if key not in earliest or when < earliest[key]:
                earliest[key] = when

    logins = {}
    for name, (_, email) in recency.items():  # 12345+login@users.noreply.github.com
        m = re.match(r"^(?:\d+\+)?([A-Za-z0-9-]+)@users\.noreply\.github\.com$", email)
        if m:
            logins[name] = m.group(1)

    api = {}
    try:
        req = urllib.request.Request(
            f"https://api.github.com/repos/{repo}/contributors?per_page=100",
            headers={"Accept": "application/vnd.github+json",
                     "User-Agent": "cooking-agi-site-build"})
        token = os.environ.get("GITHUB_TOKEN")
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(req, timeout=10) as r:
            for c in json.load(r):
                api[c["login"].lower()] = {"login": c["login"], "avatar": c["avatar_url"],
                                           "commits": c["contributions"]}
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError, OSError) as e:
        print(f"  note: GitHub API unavailable ({type(e).__name__}); using git log only")

    out = []
    for name, (when, _) in sorted(recency.items(), key=lambda kv: kv[1][0], reverse=True):
        login = logins.get(name)
        info = api.get((login or name).lower(), {})
        login = info.get("login") or login
        out.append({
            "name": name,
            "login": login,
            "url": f"https://github.com/{login}" if login else None,
            "avatar": info.get("avatar") or (f"https://github.com/{login}.png?size=80"
                                             if login else None),
            "commits": (counts.get(name, 0) if name in ai_names
                        else info.get("commits", counts.get(name, 0))),
            "last": datetime.fromisoformat(when).astimezone(timezone.utc).date().isoformat(),
            "first": datetime.fromisoformat(earliest.get(name, when)).astimezone(
                timezone.utc).date().isoformat(),
            "countries": crew_countries().get((login or name).lower(), ()),
            "initial": name[:1].upper(),
            "kind": "ai" if name in ai_names else "human",
            "models": sorted(ai_models.get(name, set())),
            "description": ai_credits.get(name, {}),
        })
    for name, description in ai_credits.items():
        if name not in recency:
            out.append({
                "name": name, "login": None, "url": None, "avatar": None,
                "commits": None, "first": "", "last": "", "countries": (),
                "initial": name[:1].upper(), "kind": "ai", "models": [],
                "description": description,
            })
    # a catalogue number, the way a star gets one: by the order it was first seen,
    # so a number stays with the same person as the list grows
    for n, person in enumerate(sorted(out, key=lambda p: (p["first"] or "9999", p["name"])), start=1):
        person["crew_id"] = f"CG {n:03d}"
    return out


# --------------------------------------------------------------------------- #
# glossary annotation
# --------------------------------------------------------------------------- #
class Annotator(HTMLParser):
    """Add English to every glossary occurrence in readable Chinese prose.

    Skips anything inside code, links or headings, so we never corrupt an
    identifier or a URL. Operates on rendered HTML, which is the only place we
    can reliably tell prose from markup. Existing English is retained at that
    occurrence; the page glossary lists each term only once.
    """

    def __init__(self, terms, contexts=()):
        super().__init__(convert_charrefs=True)
        self.terms = sorted(terms, key=lambda term: -len(term[0]))
        self.seen = set()
        self.depth = 0
        self.stack = []          # one entry per open element: does it protect?
        self.out = []
        self.used = []
        self.contexts = iter(contexts)

    @staticmethod
    def _protects(tag, attrs):
        if tag in PROTECTED:
            return True
        classes = set()
        for k, v in attrs:
            if k == "class" and v:
                classes.update(v.split())
        return bool(classes & NOGLOSS_CLASSES)

    def handle_starttag(self, tag, attrs):
        if tag not in VOID:
            hit = self._protects(tag, attrs)
            self.stack.append(hit)
            self.depth += hit
        self.out.append(self.get_starttag_text())

    def handle_startendtag(self, tag, attrs):
        self.out.append(self.get_starttag_text())

    def handle_endtag(self, tag):
        if tag not in VOID and self.stack:
            self.depth -= self.stack.pop()
            self.depth = max(0, self.depth)
        self.out.append(f"</{tag}>")

    def handle_comment(self, data):
        self.out.append(f"<!--{data}-->")

    def handle_decl(self, decl):
        self.out.append(f"<!{decl}>")

    def handle_data(self, data):
        prose, math_stash = protect_math(data)
        text = html.escape(prose, quote=False)
        context, offset = next(self.contexts, (text, 0))
        if self.depth == 0 and self.terms:
            # Collect non-overlapping matches against the ORIGINAL text, then
            # splice once. Replacing term by term would let a later term match
            # inside an earlier term's injected data-tip -- a gloss such as
            # "映到同一向量空间靠内积召回" contains 向量, which would then split
            # the attribute open and leak markup into the page.
            hits, taken = [], []
            for zh, en, gloss in self.terms:
                for occurrence in re.finditer(re.escape(zh), text):
                    start, stop = occurrence.span()
                    if any(text[max(0, stop - len(compound)):stop] == compound
                           for compound in GLOSSARY_COMPOUND_EXCLUSIONS.get(zh, ())):
                        continue
                    if any(start < end and stop > begin for begin, end in taken):
                        continue
                    aliases = [alias.strip().casefold() for alias in en.split(",") if alias.strip()]
                    following = context[offset + stop:]
                    existing = re.match(r"\s*[（(]([^()（）\n]{1,160})[)）]", following)
                    extended = re.match(r"[\u3400-\u9fff]{1,6}\s*[（(]([^()（）\n]{1,160})[)）]", following)
                    if (not existing and extended and zh not in following[:extended.start(1)]
                            and any(alias in extended.group(1).casefold() for alias in aliases)):
                        existing = extended
                    explained = bool(existing and re.search(r"[A-Za-z]", existing.group(1)))
                    consumed = existing.end() if explained else 0
                    leading = re.search(r"([A-Za-z][A-Za-z0-9 /_-]{0,160})\s*[（(][^()（）\n]*$", context[:offset + start])
                    if (leading and any(alias in leading.group(1).casefold() for alias in aliases)
                            and re.match(r"[^()（）\n]*[)）]", following)):
                        explained = True
                    end = stop + consumed
                    taken.append((start, end))
                    hits.append((start, zh, en, gloss, explained))

            out, prev = [], 0
            for i, zh, en, gloss, explained in sorted(hits):
                if zh not in self.seen:
                    self.seen.add(zh)
                    self.used.append({"zh": zh, "en": en, "gloss": gloss})
                tip = html.escape(f"{en}" + (f" — {gloss}" if gloss else ""), quote=True)
                out.append(text[prev:i])
                if explained:
                    out.append(zh)
                else:
                    out.append(f'<span class="term" tabindex="0" data-tip="{tip}">{zh}'
                               f'<span class="term-en">（{html.escape(en)}）</span></span>')
                prev = i + len(zh)
            out.append(text[prev:])
            text = "".join(out)
        self.out.append(restore_math(text, math_stash))

    def result(self):
        return "".join(self.out)


class GlossaryContext(HTMLParser):
    """Keep adjacent inline text together when detecting existing translations."""

    boundaries = GLOSS_BLOCKS | {
        "div", "section", "article", "figure", "figcaption", "blockquote",
        "ul", "ol", "dl", "table", "tr", "pre", "script", "style", "svg",
        "h1", "h2", "h3", "h4", "h5", "h6", "br", "hr",
    }

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.segments = [[]]

    def handle_starttag(self, tag, attrs):
        if tag in self.boundaries:
            self.segments.append([])

    def handle_endtag(self, tag):
        if tag in self.boundaries:
            self.segments.append([])

    def handle_data(self, data):
        prose, _ = protect_math(data)
        self.segments[-1].append(html.escape(prose, quote=False))

    def result(self):
        for segment in self.segments:
            context = "".join(segment)
            offset = 0
            for text in segment:
                yield context, offset
                offset += len(text)


def annotate(html_text, terms):
    context = GlossaryContext()
    context.feed(html_text)
    context.close()
    a = Annotator(terms, context.result())
    a.feed(html_text)
    a.close()
    return a.result(), a.used


# --------------------------------------------------------------------------- #
# link rewriting
# --------------------------------------------------------------------------- #
def rewrite_links(html_text: str, page, repo: str, known: set) -> str:
    """Point markdown-relative links at the built pages.

    Anything with no page on the site -- CONTRIBUTING.md, a .py file, a bare
    directory of figures -- resolves to the source on GitHub rather than 404ing.
    `known` is the set of every page this build produces, so a link can never
    silently point at a file that was not generated.
    """
    suffix = ".en.html" if page.lang == "en" else ".html"
    here = page.out_rel.parent  # directory of this page, repo-relative

    def gh(path, kind):
        target = os.path.normpath(str(here / path)).replace(os.sep, "/").strip("/")
        return f"https://github.com/{repo}/{kind}/main/{target}"

    def fix(m):
        attr, url = m.group(1), m.group(2)
        if re.match(r"^(https?:|mailto:|data:|#|/)", url):
            return m.group(0)
        path, _, frag = url.partition("#")
        frag = f"#{frag}" if frag else ""
        raw = path

        source_path = os.path.normpath(str(here / path)).replace(os.sep, "/")
        if attr == "src" and source_path.startswith("site/static/") and (ROOT / source_path).is_file():
            asset_path = os.path.relpath(source_path[len("site/"):], str(here)).replace(os.sep, "/")
            return f'{attr}="{asset_path}{frag}"'

        if source_path in {"README.md", "README.en.md", "README.zh.md"}:
            readme = "README.zh.md" if source_path == "README.zh.md" else "README.md"
            if frag[1:] in HOME_LEGACY_IDS:   # sections GitHub shows, the site home does not
                return f'{attr}="https://github.com/{repo}/blob/main/{readme}{frag}"'
            home = "index.zh.html" if source_path == "README.zh.md" else "index.html"
            path = os.path.relpath(home, str(here)).replace(os.sep, "/")
        elif path.endswith(".en.md"):
            path = path[:-6] + ".en.html"
        elif path.endswith(".md"):
            path = path[:-3] + suffix
        elif path.endswith("/") or (path and "." not in Path(path).name):
            path = path.rstrip("/") + "/index" + suffix
        elif "assets/" in path:
            asset_url, _, query = path.partition("?")
            asset = (ROOT / here / asset_url).resolve()
            if attr == "src" and asset.suffix == ".svg" and asset.is_relative_to(ROOT) and asset.is_file():
                params = [(key, value) for key, value in urllib.parse.parse_qsl(html.unescape(query)) if key != "v"]
                params.append(("v", hashlib.sha256(asset.read_bytes()).hexdigest()[:12]))
                versioned = asset_url + "?" + urllib.parse.urlencode(params) + frag
                return f'{attr}="{html.escape(versioned, quote=True)}"'
            return f'{attr}="{path}{frag}"'          # copied verbatim into _site
        else:
            return f'{attr}="{gh(raw, "blob")}{frag}"'
        for readme_suffix in (".en.html", ".html"):
            if path.endswith("README" + readme_suffix):
                path = path[: -len("README" + readme_suffix)] + "index" + readme_suffix
                break

        resolved = os.path.normpath(str(here / path)).replace(os.sep, "/")
        if resolved not in known and path.endswith(".en.html"):
            zh_path = path[:-8] + ".html"   # no English version yet: the Chinese page beats a GitHub blob
            if os.path.normpath(str(here / zh_path)).replace(os.sep, "/") in known:
                return f'{attr}="{zh_path}{frag}"'
        if resolved not in known:
            return f'{attr}="{gh(raw, "tree" if raw.endswith("/") else "blob")}{frag}"'
        query = "?lang=en" if resolved == "index.html" else ""
        return f'{attr}="{path}{query}{frag}"'

    return re.sub(r'\b(href|src)="([^"]+)"', fix, html_text)


# --------------------------------------------------------------------------- #
# widgets
# --------------------------------------------------------------------------- #
WIDGETS = {
    "xor": """
<figure class="widget" data-widget="xor">
  <figcaption class="widget-head">
    <span class="widget-title" data-zh="自己训一遍：把激活函数关掉试试"
          data-en="Train it yourself: try switching the activation off"></span>
  </figcaption>
  <div class="widget-body">
    <canvas class="xor-canvas" width="620" height="310"></canvas>
    <div class="widget-controls">
      <label class="switch"><input type="checkbox" class="xor-act" checked>
        <span data-zh="启用 ReLU 激活" data-en="ReLU activation"></span></label>
      <label class="slider"><span data-zh="隐藏单元" data-en="hidden units"></span>
        <input type="range" class="xor-hidden" min="1" max="16" value="8">
        <output class="xor-hidden-out">8</output></label>
      <button type="button" class="lab-btn xor-reset" data-zh="重新开始" data-en="Restart"></button>
      <div class="xor-stats">
        <span class="stat"><b class="xor-step">0</b><i data-zh="步" data-en="steps"></i></span>
        <span class="stat"><b class="xor-loss">—</b><i>loss</i></span>
        <span class="stat"><b class="xor-acc">—</b><i data-zh="准确率" data-en="accuracy"></i></span>
      </div>
    </div>
  </div>
</figure>
""",
}


# Transformer lab (static/tx-lab.js). The figures build themselves in the browser,
# so the markup here is only the shell plus a no-JS fallback line.
TX_LAB = [
    ("tx-arch", "结构图：选一个模型家族，看哪里变了", "Architecture map: pick a family and watch what moves"),
    ("tx-attention", "Self-attention 一步一步算（6 个 token 的玩具例子）", "Self-attention step by step (a six-token toy)"),
    ("tx-kv-cache", "解码 10 个 token：每一步到底算了什么", "Decoding 10 tokens: what each step computes"),
    ("tx-kv-heads", "每个 token 要缓存多少个 K/V head", "How many K/V heads each token has to cache"),
    ("tx-windows", "谁能看到谁：attention pattern", "Who can see whom: attention patterns"),
    ("tx-rope", "RoPE：位置就是旋转", "RoPE: position as rotation"),
    ("tx-moe", "MoE：一次一个 token 经过 FFN", "MoE: one token at a time through the FFN"),
    ("tx-flash", "FlashAttention：attention 矩阵放在哪里", "FlashAttention: where the attention matrix lives"),
    ("tx-rlhf", "RLHF 一步一步：三个阶段，四个模型", "RLHF step by step: three stages, four models"),
    ("tx-ppo-clip", "PPO clipping：拖动 ρ，看它什么时候停止鼓励", "PPO clipping: drag ρ and watch when the encouragement stops"),
    ("tx-moe-router", "MoE router：一个 token 怎样选 expert", "MoE router: how one token picks its experts"),
    ("tx-moe-balance", "负载均衡：不做、辅助 loss、只调 bias", "Load balancing: none, auxiliary loss, bias only"),
    ("tx-loop-unroll", "循环：同一个 block 重复用 L 次", "Looping: one block reused L times"),
    ("tx-loop-reach", "多跳：每过一遍多走一跳", "Multi-hop: one more link per pass"),
    ("tx-loop-exit", "自适应深度：每个 token 自己决定转几圈", "Adaptive depth: each token decides when to stop"),
    ("tx-agent-loop", "Agent 循环：修一个失败的测试", "The agent loop: fixing a failing test"),
    ("tx-agent-cost", "用 API 还是自己 serve：粗略的月成本模型", "Frontier API or self-hosted: a rough monthly cost model"),
    ("tx-agent-maze", "同一个迷宫，三种 agent", "One maze, three kinds of agent"),
    ("tx-model-router", "这条请求交给谁：小模型、frontier、级联、路由", "Who gets the request: small, frontier, cascade, router"),
    ("tx-py-sort", "sorted() 加上 key：lambda 到底按什么排", "sorted() with a key: what the lambda actually sorts by"),
    ("tx-prob-events", "把概率画成面积：互斥、独立，还是都不是", "Probability as area: disjoint, independent, or neither"),
    ("tx-prob-dist", "把分布画出来：柱子、曲线和跳跃", "Drawing a distribution: bars, curves, and jumps"),
]
for _name, _zh, _en in TX_LAB:
    WIDGETS[_name] = f"""
<figure class="widget tx-lab" id="{_name}" data-widget="{_name}">
  <figcaption class="widget-head">
    <span class="widget-title" data-zh="{_zh}" data-en="{_en}"></span>
  </figcaption>
  <div class="widget-body"><p class="tx-fallback" data-zh="这张交互图需要启用 JavaScript。" data-en="This interactive figure needs JavaScript."></p></div>
</figure>
"""

# Chapter figures (static/figure-lab.js, drawn with the stepper in static/algo-lab.js): one per idea
# where a picture helps.
# kind "step" = a stepper, "still" = a single diagram without controls.
FIGURE_LAB = [
    ("step-contrastive", "一次对比训练：分数 → 概率 → 损失 → 梯度", "One contrastive step: scores → probabilities → loss → gradients", "step"),
    ("step-embedding-swap", "维度一样，坐标不一定对得上", "Same dimension, different coordinates", "step"),
    ("step-rrf", "RRF：只看名次，把两路结果合起来", "RRF: fuse two lists by rank alone", "step"),
    ("step-retrieval-metrics", "同一份结果，四个指标各问什么", "One result list, four questions", "step"),
    ("step-pq", "PQ：查表再相加，得到近似距离", "PQ: look up and add to get an approximate distance", "step"),
    ("step-vit-patches", "ViT：切块、展平、投影", "ViT: patch, flatten, project", "step"),
    ("step-qwen-merge", "14 像素切块，再 2×2 合并", "14-pixel patches, then a 2×2 merge", "step"),
    ("step-qformer-masks", "Q-Former 的三种可见性", "Q-Former's three visibility masks", "still"),
    ("step-flow-matching", "Flow matching：在数轴上走一步", "Flow matching on a number line", "step"),
    ("step-eval-funnel", "逐层嵌套的漏斗：100 → 55", "A nested funnel: 100 → 55", "step"),
    ("step-bleu", "BLEU-2：截断计数和长度惩罚", "BLEU-2: clipped counts and the brevity penalty", "step"),
    ("step-judge-renorm", "先归一到 1–5 分，再算均分", "Renormalize to the 1–5 labels, then average", "step"),
    ("step-win-rate", "胜率的分母怎么定", "Choosing the win-rate denominator", "step"),
    ("step-weighted-slices", "平均分涨了，一组却退步了", "The average rises while one group regresses", "step"),
    ("step-context-staircase", "每次重发全部历史，输入越来越长", "Resending the whole history on every call", "step"),
    ("step-skill-loading", "按需加载，还是一次全读", "On demand, or everything up front", "step"),
    ("step-agent-patterns", "五种 workflow 和一种 agent", "Five workflows and an agent", "still"),
    ("step-audio-frames", "25 ms 窗口、10 ms 步长：2 秒是 198 帧", "25 ms windows, 10 ms hops: 198 frames in 2 seconds", "step"),
    ("step-vl2-layout", "VL2 的序列长度：1415，不是 1372", "VL2 sequence length: 1415, not 1372", "step"),
    ("step-mrope", "M-RoPE：时间、高度、宽度三个序号", "M-RoPE: time, height and width positions", "step"),
    ("step-ppl-windows", "滑动窗口：前文可以重读，目标只计一次", "Sliding windows: reread the context, score each target once", "step"),
    ("step-ivf", "IVF：最近的簇里不一定有最近的点", "IVF: the nearest cluster may not hold the nearest point", "step"),
    ("step-best-of-n", "Best-of-2：谁会被选中", "Best-of-2: who gets picked", "step"),
    ("step-bt-scale", "平移不变，缩放会变", "A shift changes nothing; a scale does", "step"),
    ("step-token-mean", "按回答平均，还是按 token 平均", "Average by response or by token", "step"),
    ("step-grpo-baseline", "基线从哪来：PPO 用 Critic，GRPO 用组内平均", "Where the baseline comes from: PPO vs GRPO", "step"),
    ("step-kl-penalty", "两种回答的 KL 惩罚", "The KL penalty on two answers", "step"),
    ("step-behavior-ratio", "比率的分母用哪个分布", "Which distribution goes in the denominator", "step"),
    ("step-chunked-prefill", "分块 prefill：每轮的位置怎么分", "Chunked prefill: sharing each round’s positions", "step"),
    ("step-continuous-batching", "等整批结束，还是每轮补位", "Wait for the batch, or refill each round", "step"),
    ("step-l1-l2", "L1 为什么能停在 0", "Why L1 can stop at exactly zero", "step"),
    ("step-bce-vs-mse", "饱和的 sigmoid，梯度消失了吗", "A saturated sigmoid: does the gradient vanish?", "step"),
    ("step-adamw-l2", "AdamW 与 Adam + L2 的第一步", "AdamW vs Adam + L2: the first step", "step"),
    ("step-packing-masks", "Packing：能看谁，哪项算分", "Packing: what can be seen, what is scored", "step"),
    ("step-tp-backward", "反向传播：输入梯度也要相加", "Backward: the input gradient needs a sum too", "step"),
    ("step-bpe-merges", "手算两轮 BPE", "Two rounds of BPE by hand", "step"),
    ("step-sqrt-dk", "为什么除以 √d_k：分数差变小，softmax 才不会过早变尖", "Why divide by √d_k: a smaller gap keeps softmax from turning sharp", "step"),
    ("step-swiglu", "跟着两个中间维度算一次 SwiGLU", "SwiGLU through two hidden dimensions", "step"),
    ("step-prefill-decode", "Prompt 5 个 token，生成 3 个：有没有 KV cache 差在哪", "A 5-token prompt and 3 new tokens: what the KV cache saves", "step"),
    ("step-top-p-order", "温度先作用，top-p 留下几个候选", "Temperature first: how many candidates top-p keeps", "step"),
    ("step-kv-budget", "KV cache 的显存账：一张 24 GiB 的卡能装几条", "The KV cache bill: how many sequences fit on a 24 GiB card", "step"),
    ("step-depth-merge", "分批做深度 softmax，怎样合并", "Merging a depth softmax computed in batches", "step"),
    ("step-expert-budget", "切细与共享，预算怎么算", "Finer and shared experts on one budget", "step"),
    ("step-verifier-ceiling", "测试放过错解：一轮就到顶", "Tests that let wrong answers through: the ceiling in one round", "step"),
    ("step-time-horizon", "拟合 50% 时间跨度，以及超出范围的读数", "Fitting a 50% time horizon, and readings past the task range", "step"),
    ("step-evaluator-rank", "相关系数 0.98，第一名还是选错了", "A correlation of 0.98, and still the wrong winner", "step"),
    ("step-mcts-visits", "六次模拟：访问次数变成策略标签", "Six simulations: visit counts become a policy target", "step"),
    ("step-lambda-return", "从后往前算 λ-return", "Computing a λ-return backwards", "step"),
    ("step-roofline", "同一张 roofline：三个操作，再加 decode batch", "One roofline: three operations, then decode batching", "step"),
    ("step-latency-hiding", "几个 warp 才藏得住 300 个周期的等待", "How many warps hide a 300-cycle wait?", "step"),
    ("step-tiling-reads", "数 global 读取：不分块 128 次，分块 64 次", "Counting global reads: 128 untiled, 64 tiled", "step"),
    ("step-cache-walk", "同一个矩阵：按行走 256 次缺失，按列走 4,096 次", "One matrix: 256 misses by row, 4,096 by column", "step"),
    ("step-reliance-groups", "按组相加：团队什么时候超过 AI", "Adding up the groups: when the team beats the AI", "step"),
    ("step-judge-sampling", "抽样评判：多大的退化看得见", "Sampled judging: how large a regression shows up", "step"),
    ("step-subagent-timeline", "并行子 agent 省下多少时间", "What parallel subagents save in wall-clock time", "step"),
    ("step-lift-splat", "一个像素摊进三格：特征沿视线拖尾", "One pixel into three cells: features smear along the ray", "step"),
    ("step-trajectory-cost", "权重挑轨迹，硬约束先淘汰", "Weights pick a trajectory; hard constraints remove one first", "step"),
    ("step-open-closed-loop", "开环 L2 一样，闭环结局相反", "Same open-loop L2, opposite closed-loop outcomes", "step"),
    ("step-flow-euler-steps", "Euler 步数太少，动作退回均值", "Too few Euler steps fall back to the mean", "step"),
    ("step-vla-latency", "一块 50 × 7 的动作，时间花在哪", "Where the time goes in one 50 × 7 action chunk", "step"),
    ("step-good-dies", "好 die 比面积掉得更快", "Good dies fall faster than die area grows", "step"),
    ("step-fusion-traffic", "relu(x @ w + b)：字节和 CPU 时间花在哪", "relu(x @ w + b): where the bytes and the CPU time go", "step"),
    ("step-decode-floor", "70B 的 decode 下限 = 权重字节 ÷ 总带宽", "70B decode floor = weight bytes ÷ total bandwidth", "step"),
    ("step-gang-scheduling", "同样 24 张卡，三种放法", "The same 24 GPUs, three placements", "step"),
    ("step-pixel-ray", "一个像素是一条射线：地面或第二台相机定出深度", "A pixel is a ray: the ground or a second camera fixes the depth", "step"),
    ("step-kalman-1d", "一维 Kalman：预测变宽，修正变窄", "1D Kalman: prediction widens, correction narrows", "step"),
    ("step-coco-ap", "5 个预测怎样算出 AP@[.5:.95]", "From 5 predictions to AP@[.5:.95]", "step"),
    ("step-depth-scale", "相对深度要一个已知距离，仿射深度要两个", "Relative depth needs one known distance, affine needs two", "step"),
    ("step-alpha-blend", "从前往后叠四个 Gaussian：顺序改颜色，不改透射率", "Blending four Gaussians front to back: order changes the colour, not the transmittance", "step"),
]
for _name, _zh, _en, _kind in FIGURE_LAB:
    WIDGETS[_name] = f"""
<figure class="widget tx-lab algo-lab" id="{_name}" data-widget="{_name}">
  <figcaption class="widget-head">
    <span class="widget-title" data-zh="{_zh}" data-en="{_en}"></span>
  </figcaption>
  <div class="widget-body"><p class="tx-fallback" data-zh="这张图需要启用 JavaScript。" data-en="This figure needs JavaScript."></p></div>
</figure>
"""



# Filled by discover(): "00-foundations/transformer.md" -> {"zh": Page, "en": Page | None}
BY_SRC = {}
NAV = {}


def estimate_minutes(src: Path) -> int:
    """Reading time straight from the markdown, so a widget can show it before the note is rendered."""
    text = re.sub(r"```.*?```", " ", src.read_text(encoding="utf-8"), flags=re.S)
    text = re.sub(r"<[^>]+>|[#>*_`|$-]", " ", text)
    cjk = len(re.findall(r"[\u3400-\u9fff]", text))
    latin = len(re.findall(r"\b[\w'-]+\b", re.sub(r"[\u3400-\u9fff]", " ", text)))
    return max(1, math.ceil(cjk / 420 + latin / 220))


def note_link(page, note: str):
    """(href, title, minutes, has_own_language) for a note path, written as a source-relative
    .md link so rewrite_links resolves it exactly like a hand-written one."""
    pair = BY_SRC.get(note)
    if not pair:
        return None
    target = pair.get(page.lang) or pair["zh"]
    href = os.path.relpath(ROOT / note, page.src.parent).replace(os.sep, "/")
    return href, target.title, estimate_minutes(target.src), pair.get(page.lang) is not None


def both(d, zh: bool, key=""):
    """(text, "") for a bilingual entry in the page's own language. The second slot used to carry the
    other language as a small caption; pages now keep to one language, so it is always empty."""
    a, b = d.get(f"{key}zh" if key else "zh", ""), d.get(f"{key}en" if key else "en", "")
    return html.escape((a or b) if zh else (b or a)), ""


def block_head(page, anchor, title, desc) -> str:
    """One numbered home-page block: every block opens the same way, numbered in page order."""
    page.block_count = getattr(page, "block_count", 0) + 1
    num = f"{page.block_count:02d}"
    return (f'<header class="block-head" id="{anchor}"><span class="block-num">{num}</span>'
            f'<h2 class="block-title">{title}</h2><p class="block-desc">{desc}</p></header>')


def roadmap_html(page) -> str:
    """Career route -> tech stack -> knowledge breakdown.

    A route is a stack of layers (role-specific on top, shared foundations at the bottom); a layer
    lists the concrete tools and breaks down into knowledge topics; a topic links to a note or is
    honestly marked as planned. Everything is plain <details> + links, so it works without
    JavaScript; app.js only adds the route switcher, expand-all and the read-it checkmarks."""
    zh = page.lang == "zh"
    data = load_roadmap()
    tracks, layers = data.get("track", []), {l["id"]: l for l in data.get("layer", [])}
    if not tracks:
        return ""
    users = {}                     # layer id -> names of the routes that use it
    for track in tracks:
        for ref in track.get("layers", []):
            users.setdefault(ref["id"], []).append(track["zh" if zh else "en"])
    weight_label = {"core": "必备", "plus": "加分"} if zh else {"core": "Core", "plus": "Plus"}
    done_label = "标记为已读" if zh else "Mark as read"

    live = {(v.get("note"), v.get("anchor", "")) for v in data.get("viz", [])}

    def topic_html(topic):
        main, alt = both(topic, zh)
        if (topic.get("note"), topic.get("anchor", "")) in live and topic.get("anchor"):
            main += ' <i class="rm-live">live</i>'
        alt_html = f'<span class="rm-mod-alt">{alt}</span>' if alt else ""
        link = note_link(page, topic["note"]) if "note" in topic else None
        if "note" in topic and not link:
            print(f"  roadmap: no such note {topic['note']!r} -- shown as planned")
        if not link:
            return (f'<li class="rm-mod is-planned"><span class="rm-dot" aria-hidden="true"></span>'
                    f'<span class="rm-planned"><span class="rm-mod-title">{main}</span>{alt_html}'
                    f'<span class="rm-mod-meta">{"待补" if zh else "planned"}</span></span></li>'), None
        href, title, minutes, native = link
        anchor = topic.get("anchor", "")
        key = html.escape(topic["note"][:-3] + (f"#{anchor}" if anchor else ""), quote=True)
        href = html.escape(href + (f"#{anchor}" if anchor else ""), quote=True)
        meta = (f"{minutes} 分钟" if zh else f"{minutes} min") + ("" if native else " · 中文")
        return (f'<li class="rm-mod" data-key="{key}">'
                f'<button type="button" class="rm-check" aria-pressed="false" aria-label="{done_label}"></button>'
                f'<a href="{href}" title="{html.escape(title, quote=True)}"><span class="rm-mod-title">{main}</span>{alt_html}'
                f'<span class="rm-mod-meta">{meta}</span></a></li>'), key

    tabs, panels = [], []
    for ti, track in enumerate(tracks):
        name = html.escape(track["zh" if zh else "en"])
        kind = track.get("kind", "covered")
        side = kind in {"side", "draft"}          # dashed tab: not (yet) a fully written route
        tabs.append(f'<button type="button" class="rm-tab{" is-side" if side else ""}" role="tab" data-track="{track["id"]}" '
                    f'aria-selected="{"true" if ti == 0 else "false"}">{name}</button>')
        slabs, keys = [], set()
        for li, ref in enumerate(track.get("layers", [])):
            layer = layers.get(ref["id"])
            if not layer:
                continue
            main, alt = both(layer, zh)
            tools = layer.get("tools" if zh else "tools_en") or layer.get("tools", [])
            rendered = [topic_html(t) for t in layer.get("topics", [])]
            have = [k for _, k in rendered if k]
            keys.update(have)
            shared = [u for u in users.get(ref["id"], []) if u != track["zh" if zh else "en"]]
            shared_html = (f'<p class="sl-shared">{"这一层也出现在" if zh else "This layer is shared with"}：'
                           f'{html.escape(" · ".join(shared))}</p>' if shared else
                           f'<p class="sl-shared">{"这一层是这条路线专属的。" if zh else "This layer is specific to this route."}</p>')
            weight = ref.get("weight", "core")
            n_q = len(collect_bank(page).get(ref["id"], []))
            bank_link = note_link(page, QUESTION_BANK) if n_q else None
            if bank_link:
                label = f"这一层的 {n_q} 道题 →" if zh else f"{n_q} questions for this layer →"
                shared_html += f'<p class="sl-questions"><a href="{html.escape(bank_link[0], quote=True)}#q-{ref["id"]}">{label}</a></p>'
            slabs.append(
                f'<details class="stack-layer is-{weight}"{" open" if li == 0 else ""}><summary>'
                f'<span class="sl-weight">{weight_label.get(weight, weight)}</span>'
                f'<span class="sl-name"><strong>{main}</strong>{f"<em>{alt}</em>" if alt else ""}</span>'
                f'<span class="sl-tools">{"".join(f"<i>{html.escape(t)}</i>" for t in tools)}</span>'
                f'<span class="sl-count" title="{"已有笔记 / 知识点" if zh else "notes written / topics"}">{len(have)} / {len(rendered)}</span>'
                f'</summary><div class="sl-body">{shared_html}'
                f'<ul class="rm-modules">{"".join(h for h, _ in rendered)}</ul></div></details>')
        # main = the author's own line; covered = written by the author, no badge; draft = an outline the
        # author intends to fill in; side = a route contributed by someone else (credited with `by`).
        badges = {"main": ("我的主线", "My main line"), "draft": ("骨架 · 笔记待补", "Outline · notes to come"),
                  "side": ("社区贡献", "Community route")}
        badge = ""
        if kind in badges:
            a_, b_ = badges[kind] if zh else badges[kind][::-1]
            by = f' · {html.escape(track["by"])}' if kind == "side" and track.get("by") else ""
            badge = f'<span class="rm-kind{"" if kind == "main" else " is-side"}">{a_}{by}</span>'
        caveat = ""
        if kind == "draft":
            caveat = ('<p class="rm-caveat">这条路线我打算聊，但现在只有提纲：stack 的分层是我准备写的大纲，'
                      '大部分知识点还没有笔记，如实标为待补。</p>' if zh else
                      '<p class="rm-caveat">I plan to write about this route, but for now it is an outline: the layers are the '
                      'structure I intend to fill in, and most topics have no note yet. They are marked as planned.</p>')
        elif kind == "side":
            caveat = ('<p class="rm-caveat">这条路线由社区贡献，不是站点作者本人的方向。</p>' if zh else
                      '<p class="rm-caveat">This route was contributed by the community; it is not the site author’s own direction.</p>')
        panels.append(
            f'<div class="rm-track" role="tabpanel" data-track="{track["id"]}" id="track-{track["id"]}">'
            f'<div class="rm-track-head"><strong class="rm-track-name">{name}</strong>'
            f'{badge}'
            f'<p class="rm-blurb">{both(track, zh, "blurb_")[0]}</p>{caveat}'
            f'<div class="rm-progress"><span class="rm-bar"><i></i></span>'
            f'<span class="rm-count">0 / {len(keys)}</span>'
            f'<button type="button" class="rm-expand" data-open="{"全部展开" if zh else "Expand all"}" '
            f'data-close="{"全部收起" if zh else "Collapse all"}"></button></div></div>'
            f'<div class="stack-axis" aria-hidden="true"><span>{"↑ 岗位专属" if zh else "↑ role-specific"}</span></div>'
            f'<div class="stack">{"".join(slabs)}</div>'
            f'<div class="stack-axis" aria-hidden="true"><span>{"↓ 通用基础" if zh else "↓ shared foundations"}</span></div></div>')

    head = block_head(page, "routes", "职业路线与 tech stack" if zh else "Career routes and their tech stack",
                      "先选一条职业路线，看它需要的 tech stack 一层一层是什么；点开任意一层，就是这一层的知识点，每个知识点跳到对应的笔记。"
                      if zh else
                      "Pick a career route and see its tech stack layer by layer. Open any layer for its knowledge breakdown; every topic jumps to the note that covers it.")
    source = f'https://github.com/{NAV.get("site", {}).get("repo", "")}/blob/main/site/roadmap.toml'
    note = ("圆点可以标记已读，进度只存在你自己的浏览器里。“待补”的知识点还没有笔记，不假装有。岗位要求变得很快，这张图有时效性。"
            if zh else
            "Tick a dot to mark a topic as read: progress is stored only in your browser. “Planned” topics have no note yet and do not pretend to. Role requirements change quickly, so this map is time-sensitive.")
    extend = (f'这里只有我自己在做或打算聊的方向。Data Scientist、Data Engineer、AI Infra 等路线不是我的 focus——'
              f'欢迎你来补：在 <a href="{source}">site/roadmap.toml</a> 里加一个 <code>[[track]]</code> 就行，文件开头写了怎么加。'
              if zh else
              f'Only directions I work on, or plan to write about, are here. Data Scientist, Data Engineer, AI Infra and others are not my focus. '
              f'You are welcome to add them: one <code>[[track]]</code> in <a href="{source}">site/roadmap.toml</a>, with instructions at the top of the file.')
    return (f'<section class="roadmap home-block" data-widget="roadmap" aria-labelledby="routes">{head}'
            f'<div class="rm-tabs" role="tablist">{"".join(tabs)}</div>'
            f'{"".join(panels)}<p class="rm-note">{note}</p><p class="rm-note rm-extend">{extend}</p></section>')


QUESTION_BANK = "learn/self-check.md"


def top_level_details(body: str):
    """(summary, inner markdown) for each outermost <details> in a section; nested ones stay inside."""
    out, depth, start = [], 0, None
    for m in re.finditer(r"<details[^>]*>|</details>", body):
        if m.group(0).startswith("<details"):
            if depth == 0:
                start = m.end()
            depth += 1
        else:
            depth -= 1
            if depth == 0 and start is not None:
                block = body[start:m.start()]
                s = re.search(r"<summary>(.*?)</summary>", block, flags=re.S)
                if s:
                    out.append((re.sub(r"\s+", " ", strip_tags(s.group(1))).strip(), block[s.end():].strip()))
                start = None
    return out


def note_questions(src_path: Path):
    """(question, anchor, answer markdown) triples a note already contains: the Q&A of its common-questions
    section (answer included), and the items of its self-check box (no answer: go back and read).
    The note stays the single source; nothing is copied by hand."""
    text = src_path.read_text(encoding="utf-8")
    out = []
    parts = re.split(r"(?m)^(#{2,3} .*)$", text)
    for i in range(1, len(parts), 2):
        if agent_api.QA_HEADING.search(parts[i]):
            for q, answer in top_level_details(parts[i + 1]):
                if q and not re.match(r"(深挖|进阶|deep dive|deeper)", q, re.I):
                    out.append((q, "interview", answer))
    box = re.search(r'<div class="taste-check[^"]*">(.*?)</div>', text, flags=re.S)
    if box:
        for li in re.findall(r"<li>(.*?)</li>", box.group(1), flags=re.S):
            out.append((re.sub(r"\s+", " ", strip_tags(li)).strip(), "self-check", ""))
    return out


def rebase_links(md: str, note: str, page) -> str:
    """An answer lifted out of its note keeps working links: relative URLs are re-pointed from the
    note's folder to the page's folder, and bare #anchors go back to the note."""
    note_dir, here = (ROOT / note).parent, page.src.parent

    def fix(url):
        if re.match(r"^(https?:|mailto:|data:|/)", url):
            return url
        if url.startswith("#"):
            return os.path.relpath(ROOT / note, here).replace(os.sep, "/") + url
        p, _, frag = url.partition("#")
        return os.path.relpath(note_dir / p, here).replace(os.sep, "/") + (f"#{frag}" if frag else "")

    md = re.sub(r"\]\(([^)\s]+)\)", lambda m: "](" + fix(m.group(1)) + ")", md)
    return re.sub(r'\b(href|src)="([^"]+)"', lambda m: f'{m.group(1)}="{fix(m.group(2))}"', md)


def collect_bank(page):
    """{layer id: [(question, note path, anchor, note title, answer md)]}. A note feeds the first block that links it."""
    cache = getattr(collect_bank, "cache", {})
    if page.lang in cache:
        return cache[page.lang]
    data = load_roadmap()
    order = [l for a in data.get("area", []) for l in data.get("layer", []) if l.get("area") == a["id"]]
    bank, seen = {}, set()
    for layer in order:
        rows = []
        notes = [t["note"] for t in layer.get("topics", []) if "note" in t] + ([layer["home"]] if layer.get("home") else [])
        for note in dict.fromkeys(notes):
            pair = BY_SRC.get(note)
            if not pair or note in seen or note == QUESTION_BANK:
                continue
            seen.add(note)
            target = pair.get(page.lang) or pair["zh"]
            rows += [(q, note, anchor, target.title, answer) for q, anchor, answer in note_questions(target.src)]
        bank[layer["id"]] = rows
    cache[page.lang] = bank
    collect_bank.cache = cache
    return bank


def bank_buckets(lang: str) -> list:
    """The self-check questions in the Foundations tracks' order: [{id, zh, en, rows}], one bucket
    per zone (the eleven tracks, Go deeper, Still moving). A note goes to its group's zone. The
    questions are the ones the notes themselves hold (agent_api.questions: Q&A folds and self-check
    items, not quick-learning summaries), so the page, the API and the notes agree. Each row:
    question, answer markdown ("" when the note keeps the answer), the note's source path, the
    section anchor and the note's page in this language."""
    cache = bank_buckets.__dict__.setdefault("cache", {})
    if lang in cache:
        return cache[lang]
    groups = {g["id"]: g for g in NAV.get("group", [])}
    buckets = {z["id"]: {"id": z["id"], "zh": z["zh"], "en": z["en"], "rows": []} for z in NAV.get("zone", [])}
    for sec in NAV.get("_sections", []):
        key = groups.get(sec["group"], {}).get("zone")
        if key not in buckets:
            continue
        for pair in sec["pages"]:
            target = pair.get(lang)
            if not target:
                continue
            source = target.src.relative_to(ROOT).as_posix().replace(".en.md", ".md")
            if source == QUESTION_BANK:
                continue
            buckets[key]["rows"] += [
                {"q": q, "answer": answer, "note": source, "anchor": anchor, "page": target}
                for kind, _, anchor, q, answer in agent_api.questions(target.src.read_text(encoding="utf-8"))
                if kind != "concept"]
    cache[lang] = list(buckets.values())
    return cache[lang]


def bank_counts(lang: str) -> tuple:
    """(questions, questions with a reference answer) across the whole bank."""
    rows = [r for b in bank_buckets(lang) for r in b["rows"]]
    return len(rows), sum(1 for r in rows if r["answer"])


def bank_meta(lang: str) -> str:
    """The line under the self-check page's title: how many questions, how many with an answer."""
    total, answered = bank_counts(lang)
    return (f"{total} 道题 · {answered} 道有参考答案" if lang == "zh"
            else f"{total} questions · {answered} with a reference answer")


def question_bank_md(page) -> str:
    """Self-check questions: every question the notes hold, track by track. A question with an
    answer opens in place, with the note it comes from; one whose answer is the note itself links
    back to it. Emitted as *markdown*, so headings land in the page outline, math renders, and links
    go through the same rewriting as hand-written ones."""
    zh = page.lang == "zh"
    buckets = bank_buckets(page.lang)
    home = BY_SRC.get("learn/README.md", {}).get(page.lang)
    to = lambda target: os.path.relpath(target.src, page.src.parent).replace(os.sep, "/")
    esc = html.escape

    def where(source):
        zone, index = curriculum.track_of(NAV, source)
        if zone is None:
            return ""
        count = len(zone["stops"])
        return (f'{esc(zone["zh"])}，第 {index + 1} 站，共 {count} 站' if zh
                else f'{esc(zone["en"])}, stop {index + 1} of {count}')

    def label(row):
        """A stop's short name, else the note's title up to its colon: sidebar labels such as
        "Review" repeat across notes."""
        title = row["page"].title
        head = re.split(r"[：:]", title, maxsplit=1)[0].strip()
        return curriculum.stop_label(NAV, row["note"], page.lang) or (head if 1 < len(head) < len(title) else title)

    # the counts sit in the line under the title (bank_meta); the controls are the labs' buttons:
    # the one forward action filled, the filters a set of toggles, open / close all as text
    shows = [("all", "全部", "All"), ("answered", "有答案的", "With an answer"), ("ask", "再问自己", "Ask yourself")]
    tools = (f'<div class="qb-tools" data-qbank-tools hidden>'
             f'<button type="button" class="lab-btn is-primary qb-random" data-qb="random">{"随机抽一题" if zh else "Random question"}</button>'
             f'<div class="lab-seg qb-show" role="group" aria-label="{"显示" if zh else "Show"}">'
             + "".join(f'<button type="button" class="lab-btn" data-qb-show="{key}" aria-pressed="{"true" if key == "all" else "false"}">'
                       f'{zh_label if zh else en_label}</button>' for key, zh_label, en_label in shows)
             + f'</div><button type="button" class="qb-all" data-qb="open">{"全部展开" if zh else "Open all"}</button>'
             f'<button type="button" class="qb-all" data-qb="close">{"全部收起" if zh else "Close all"}</button></div>')
    stopped = {z["id"] for z in NAV.get("zone", []) if z.get("stops")}
    index = []
    for b in buckets:
        name = esc(b["zh" if zh else "en"])
        n = len(b["rows"])
        if n:
            index.append(f'<li><a href="#q-{esc(b["id"])}"><span>{name}</span><small>{n}</small></a></li>')
        elif home and b["id"] in stopped:   # no questions yet: send the reader to the track itself
            index.append(f'<li><a class="qb-empty" href="{esc(to(home), quote=True)}#track-{esc(b["id"])}"><span>{name}</span>'
                         f'<small>{"还没有题 · 先读这条线" if zh else "No questions yet · read the track"}'
                         f'<span aria-hidden="true"> →</span></small></a></li>')
        else:
            index.append(f'<li><span class="qb-empty"><span>{name}</span><small>{"还没有题" if zh else "none yet"}</small></span></li>')
    out = [tools, "",
           f'<nav class="qb-index" aria-labelledby="qb-index-title"><p class="qb-index-title" id="qb-index-title">'
           f'{"按学习线" if zh else "By track"}</p><ol>{"".join(index)}</ol></nav>', ""]
    for b in buckets:
        rows = b["rows"]
        if not rows:
            continue
        answered = [r for r in rows if r["answer"]]
        asks = [r for r in rows if not r["answer"]]
        meta = f'{len(rows)} 道题 · {len(answered)} 道有答案' if zh else f'{len(rows)} questions · {len(answered)} with an answer'
        if home and any(z["id"] == b["id"] and z.get("stops") for z in NAV.get("zone", [])):
            meta += f' · <a href="{esc(to(home), quote=True)}#track-{esc(b["id"])}">{"这条线" if zh else "the track"}</a>'
        out += [f'\n## {b["zh" if zh else "en"]} {{#q-{b["id"]}}}\n', f'<p class="q-meta">{meta}</p>\n']
        if answered:
            out.append('<div class="qa-list" markdown="1">\n')
        for r in answered:
            link = to(r["page"]) + (f'#{r["anchor"]}' if r["anchor"] else "")
            title = esc(r["page"].title)
            position = where(r["note"])
            source = (f'<p class="qa-source"><span>{"出处" if zh else "From"} <a href="{esc(link, quote=True)}">{title}</a>'
                      f'{(" · " + position) if position else ""}</span>'
                      f'<a class="qa-open" href="{esc(link, quote=True)}">{"打开笔记" if zh else "Open the note"}</a></p>')
            out.append(f'<details class="qa" markdown="1">\n<summary><span class="qa-q">{esc(r["q"])}</span>'
                       f'<span class="qa-from">{esc(label(r))}</span></summary>\n\n'
                       f'<div class="qa-answer" markdown="1">\n<p class="qa-answer-label">{"参考答案" if zh else "Reference answer"}</p>\n\n'
                       f'{rebase_links(r["answer"], r["note"], page)}\n\n{source}\n\n</div>\n\n</details>\n')
        if answered:
            out.append('</div>\n')
        if asks:
            out.append(f'<div class="qa-ask">\n<p class="q-sub">{"再问自己 · 答案在笔记里" if zh else "Ask yourself · the answer is in the note"}</p>\n<ul>')
            for r in asks:
                link = to(r["page"]) + (f'#{r["anchor"]}' if r["anchor"] else "")
                out.append(f'<li><a href="{esc(link, quote=True)}"><span class="qa-q">{esc(r["q"])}</span>'
                           f'<span class="qa-from">{esc(label(r))} <span aria-hidden="true">↗</span></span></a></li>')
            out.append('</ul>\n</div>\n')
    return "\n".join(out) + "\n"


def layer_stats(page, layer, viz):
    """(notes written, topics, live figures) for one knowledge block."""
    topics = layer.get("topics", [])
    have = sum(1 for t in topics if "note" in t and note_link(page, t["note"]))
    figures = sum(1 for v in viz if v.get("layer") == layer["id"])
    return have, len(topics), figures


def blocks_html(page) -> str:
    """Every knowledge block, grouped by area and independent of any route."""
    zh = page.lang == "zh"
    data = load_roadmap()
    layers, viz = data.get("layer", []), data.get("viz", [])
    if not layers:
        return ""
    used = {}
    for track in data.get("track", []):
        for ref in track.get("layers", []):
            used.setdefault(ref["id"], []).append(track["zh" if zh else "en"].split(" · ")[0])
    rows = []
    for area in data.get("area", []):
        cards = []
        for layer in (l for l in layers if l.get("area") == area["id"]):
            main, alt = both(layer, zh)
            have, total, figures = layer_stats(page, layer, viz)
            link = note_link(page, layer["home"]) if layer.get("home") else None
            meta = [(f"{have} / {total} 个知识点已有笔记" if zh else f"{have} / {total} topics written")]
            if figures:
                meta.append(f"{figures} 个交互图" if zh else f"{figures} live figures")
            n_q = len(collect_bank(page).get(layer["id"], []))
            if n_q:
                meta.append(f"{n_q} 道题" if zh else f"{n_q} questions")
            routes = " · ".join(html.escape(r) for r in used.get(layer["id"], []))
            inner = (f'<strong>{main}</strong>{f"<em>{alt}</em>" if alt else ""}'
                     f'<span class="kb-meta">{" · ".join(meta)}</span>'
                     + (f'<span class="kb-routes">{"路线" if zh else "Routes"}：{routes}</span>' if routes else ""))
            if link and have:
                cards.append(f'<a class="kb-card" href="{html.escape(link[0], quote=True)}">{inner}</a>')
            else:
                cards.append(f'<div class="kb-card is-planned">{inner}</div>')
        a_main, a_alt = both(area, zh)
        rows.append(f'<div class="kb-area"><div class="kb-area-name"><strong>{a_main}</strong>'
                    f'{f"<em>{a_alt}</em>" if a_alt else ""}</div><div class="kb-grid">{"".join(cards)}</div></div>')
    head = block_head(page, "blocks", "知识板块" if zh else "Knowledge blocks",
                      "也可以按主题来读：大模型基础、fine-tuning、post-training、评估……每个板块都会标明已写好的笔记和交互图；虚线表示内容还没补上。"
                      if zh else
                      "By subject instead of by role: LLM foundations, fine-tuning and post-training, evaluation and so on. For each block: how many topics, how many are written, and whether there is something to play with. Dashed blocks have no notes yet.")
    return f'<section class="home-block" data-widget="blocks">{head}{"".join(rows)}</section>'


def gallery_html(page) -> str:
    """Everything on the site you can drag, click or train, in one place."""
    zh = page.lang == "zh"
    data = load_roadmap()
    names = {l["id"]: l for l in data.get("layer", [])}
    cards = []
    for v in data.get("viz", []):
        link = note_link(page, v["note"])
        if not link:
            continue
        href = link[0] + (f'#{v["anchor"]}' if v.get("anchor") else "")
        main, alt = both(v, zh)
        block = both(names[v["layer"]], zh)[0] if v.get("layer") in names else ""
        cards.append(f'<a class="viz-card" href="{html.escape(href, quote=True)}"><span class="viz-kicker"><i>live</i>{block}</span>'
                     f'<strong>{main}</strong>{f"<em>{alt}</em>" if alt else ""}'
                     f'<span class="viz-desc">{both(v, zh, "desc_")[0]}</span></a>')
    if not cards:
        return ""
    head = block_head(page, "figures", "交互图解" if zh else "Live figures",
                      "可以拖动参数、点击步骤，或者试着训练一个小模型。结果在浏览器里实时计算，简化的演示例子也会标明。" if zh else
                      "Everything you can drag, click or train live. Numbers are computed in your browser, and toy examples are labelled as such.")
    return f'<section class="home-block" data-widget="gallery">{head}<div class="viz-grid">{"".join(cards)}</div></section>'


def threads_html(page) -> str:
    """Meta pieces: notes that belong to no single block because their job is to connect several."""
    zh = page.lang == "zh"
    data = load_roadmap()
    names = {l["id"]: l for l in data.get("layer", [])}
    cards = []
    for th in data.get("thread", []):
        main, alt = both(th, zh)
        chips = "".join(f'<i>{both(names[c], zh)[0]}</i>' for c in th.get("connects", []) if c in names)
        link = note_link(page, th["note"]) if "note" in th else None
        body = (f'<strong>{main}</strong>{f"<em>{alt}</em>" if alt else ""}'
                + (f'<span class="thread-desc">{both(th, zh, "desc_")[0]}</span>' if th.get("desc_zh") else "")
                + f'<span class="thread-chips">{chips}</span>')
        if link:
            meta = f"{link[2]} 分钟" if zh else f"{link[2]} min"
            cards.append(f'<a class="thread-card" href="{html.escape(link[0], quote=True)}">{body}<span class="thread-meta">{meta}</span></a>')
        else:
            cards.append(f'<div class="thread-card is-planned">{body}<span class="thread-meta">{"待补" if zh else "planned"}</span></div>')
    if not cards:
        return ""
    head = block_head(page, "threads", "串联：把几条线穿起来" if zh else "Threads: tying the lines together",
                      "想把前面学到的内容连起来，可以读这一组文章。每篇下方都标了它涉及的板块。" if zh else
                      "These pieces belong to no single block: their job is to explain how the blocks connect. Each one lists the blocks it ties together.")
    return f'<section class="home-block" data-widget="threads">{head}<div class="thread-grid">{"".join(cards)}</div></section>'


def category_home(cat):
    return BY_SRC.get(cat.get("home", ""))


def categories_html(page) -> str:
    """Category cards with descriptions, note counts, and entry points."""
    zh = page.lang == "zh"
    groups = NAV.get("group", [])
    cards = []
    for i, cat in enumerate(NAV.get("category", []), 1):
        mine = [g for g in groups if g.get("category") == cat["id"]]
        ids = {g["id"] for g in mine}
        count = sum(len(sec["pages"]) for sec in NAV.get("_sections", []) if sec["group"] in ids)
        link = note_link(page, cat.get("home", ""))
        if not link:
            continue
        main, alt = both(cat, zh)
        names = " · ".join(html.escape(g["zh" if zh else "en"]) for g in mine)
        unit = f"{count} 篇" if zh else f"{count} notes"
        cards.append(f'<a class="cat-card" href="{html.escape(link[0], quote=True)}">'
                     f'<span class="cat-num">{chr(64 + i)}</span><strong>{main}{f"<em>{alt}</em>" if alt else ""}</strong>'
                     f'<span class="cat-blurb">{both(cat, zh, "blurb_")[0]}</span>'
                     f'<span class="cat-meta">{unit} · {names}</span></a>')
    if not cards:
        return ""
    head = block_head(page, "library", "按主题浏览" if zh else "Browse by topic",
                      "可以按兴趣选一个入口，侧边栏和顶栏使用相同的分类。" if zh else
                      "Choose a topic to explore. The sidebar and top navigation use the same categories.")
    return f'<section class="home-block" data-widget="categories">{head}<div class="cat-cards">{"".join(cards)}</div></section>'


def about_head_html(page) -> str:
    zh = page.lang == "zh"
    return ('<section class="home-block about-block">' +
            block_head(page, "about", "关于这份笔记" if zh else "About these notes",
                       "这些笔记为什么写、怎么读，以及哪些内容适合放在这里。" if zh else
                       "What I am trying to understand, how the notes are written, and what is and is not public.") +
            '</section>')


HOME = SITE / "home.toml"
# Old links to home sections that now live only on GitHub (contributors, run locally, why, changelog)
# land on the home footer, which links there; links inside the site go straight to the README.
HOME_LEGACY_IDS = ("_3", "_4", "_5", "_6", "contributors", "contributors-reviewers", "changelog", "interview-coach")


@functools.cache
def home_data() -> dict:
    return tomllib.loads(HOME.read_text(encoding="utf-8"))


def inline_links(text: str) -> str:
    """Plain text with [label](href) links, as written in home.toml."""
    out, last = [], 0
    for m in re.finditer(r"\[([^\]]+)\]\(([^)\s]+)\)", text):
        out += [html.escape(text[last:m.start()]), f'<a href="{html.escape(m[2], quote=True)}">{html.escape(m[1])}</a>']
        last = m.end()
    return "".join(out) + html.escape(text[last:])


def study_route_steps(lang: str) -> list:
    """The home page's six-step route: the first stop of each of the first six Foundations tracks,
    so the home page and the track map name the same things. Links are relative to the repository root."""
    tracks = [zone for zone in NAV.get("zone", []) if zone.get("stops")][:6]
    if len(tracks) < 6:
        raise ValueError("site/nav.toml: the home page needs six tracks with stops")
    steps = []
    for number, zone in enumerate(tracks, 1):
        note = zone["stops"][0]["note"]
        href = note[:-3] + ".en.md" if lang == "en" else note
        name = html.escape(zone["zh" if lang == "zh" else "en"])
        summary = html.escape(zone["summary_zh" if lang == "zh" else "summary_en"])
        steps.append((href, f'<small>{number:02} / {name}</small><strong>{name}</strong><span>{summary}</span>'))
    return steps


def readme_index(page) -> list:
    """The README's topic list ("内容一览" / "What's inside"): [(group, [(label, href)])]."""
    text = page.src.read_text(encoding="utf-8")
    start = text.index("## 内容一览" if page.lang == "zh" else "## What's inside")
    end = text.find("\n## ", start + 3)
    groups = []
    for line in text[start:end].splitlines():
        m = re.match(r"- \*\*(.+?)\*\*[:：]?\s*(.+)$", line)
        if m:
            groups.append((m[1].rstrip(":："), re.findall(r"\[([^\]]+)\]\(([^)\s]+)\)", m[2])))
    if not groups:
        raise ValueError(f"{page.src}: no topic list for the home index")
    return groups


def number(value: float) -> str:
    """A number as the lessons write it: no trailing zeros, and a true minus sign."""
    text = f"{round(value, 6):g}"
    return text.replace("-", "−")


def example_numbers(example: dict) -> dict:
    """The first calculation of Starting out, worked through: prediction = weight × input, mean squared
    error, one gradient step per learning rate. static/home-example.js computes the same steps."""
    inputs, targets, weight = example["inputs"], example["targets"], example["weight"]

    def at(w):
        predictions = [w * x for x in inputs]
        errors = [(p - y) ** 2 for p, y in zip(predictions, targets)]
        return predictions, errors, sum(errors) / len(errors)

    predictions, errors, loss = at(weight)
    terms = [2 * (p - y) * x for p, y, x in zip(predictions, targets, inputs)]
    gradient = sum(terms) / len(terms)
    steps = []
    for rate in example["rates"]:
        new_weight = weight - rate * gradient
        new_predictions, _, new_loss = at(new_weight)
        steps.append({"rate": rate, "weight": new_weight, "predictions": new_predictions, "loss": new_loss})
    return {"predictions": predictions, "errors": errors, "loss": loss, "terms": terms,
            "gradient": gradient, "steps": steps}


def example_html(lang: str) -> str:
    """The first calculation, worked out in full. Without JavaScript this is the whole example;
    static/home-example.js turns it into three steps and draws the loss curve beside it."""
    example = home_data()["example"]
    esc = lambda value: html.escape(str(value), quote=True)
    text = lambda key: example[f"{key}_{lang}"]
    n = example_numbers(example)
    weight = number(example["weight"])
    columns = text("columns")
    last = ' data-part="loss"'     # the squared errors arrive with the loss step
    head = "".join(f'<th scope="col"{last if i == len(columns) - 1 else ""}>{esc(name)}</th>' for i, name in enumerate(columns))
    rows = "".join(f'<tr><td>{number(x)}</td><td>{number(y)}</td><td>{number(p)}</td><td data-part="loss">{number(e)}</td></tr>'
                   for x, y, p, e in zip(example["inputs"], example["targets"], n["predictions"], n["errors"]))
    mean = lambda values: f'({" + ".join(number(v) for v in values)}) / {len(values)}'.replace("+ −", "− ")
    results = []
    for step in n["steps"]:
        better = step["loss"] < n["loss"]
        results.append(
            f'<p class="hx-line hx-result" data-part="update" data-rate="{esc(number(step["rate"]))}">'
            f'<span class="hx-label">{esc(text("rate"))} {number(step["rate"])}</span>'
            f'{weight} − {number(step["rate"])} × ({number(n["gradient"])}) = <b>{number(step["weight"])}</b>'
            f'<span class="hx-then">loss {number(n["loss"])} → <b>{number(step["loss"])}</b></span>'
            f'<span class="hx-verdict" data-good="{str(better).lower()}">{esc(text("better" if better else "worse"))}</span></p>')
    labels = "".join(f"<li>{esc(name)}</li>" for name in text("steps"))
    data = {"inputs": example["inputs"], "targets": example["targets"], "weight": example["weight"],
            "rates": example["rates"], "next": text("next"), "rate": text("rate"), "axis": text("axis"),
            "curve": text("curve"), "slope": text("slope")}
    zh = lang == "zh"
    step = n["steps"][0]                      # the lesson's learning rate
    adam = example["weight"] - step["rate"] * (1 if n["gradient"] > 0 else -1)   # Adam's first step: lr × sign(g)
    adam_loss = sum((adam * x - y) ** 2 for x, y in zip(example["inputs"], example["targets"])) / len(example["inputs"])
    plate = lambda cells: '<dl class="plate">' + "".join(f'<div><dt>{esc(k)}</dt><dd>{esc(v)}</dd></div>' for k, v in cells) + '</dl>'
    card = lambda label, body, cells, extra="": (f'<article class="ex-card{extra}"><p class="ex-name">{"例 01" if zh else "Example 01"}</p>'
                                                 f'<p class="ex-label">{esc(label)}</p>{body}{plate(cells)}</article>')
    floats = lambda values: ", ".join(f"{number(v)}." if float(v).is_integer() else number(v) for v in values)
    code = "\n".join([
        f"x = torch.tensor([{floats(example['inputs'])}])",
        f"y = torch.tensor([{floats(example['targets'])}])",
        f"w = torch.tensor({number(example['weight'])}., requires_grad=True)",
        f"loss = ((w * x - y) ** 2).mean()   # {number(n['loss'])}",
        f"loss.backward()                    # w.grad = {number(n['gradient']).replace('−', '-')}",
        f"w.data -= {number(step['rate'])} * w.grad             # w = {number(step['weight'])}"])
    rate_word = "学习率" if zh else "Rate"
    second = card(text("optimizer_label"),
                  f'<p class="ex-lead">{esc(text("optimizer_lead"))}</p>'
                  f'<p class="ex-mono">SGD&#8195;w {weight} → {number(step["weight"])}&#8195;loss {number(step["loss"])}<br>'
                  f'Adam&#8194;w {weight} → {number(adam)}&#8195;loss {number(adam_loss)}</p>'
                  f'<p class="ex-note">{esc(text("optimizer_note"))}</p>'
                  f'<a class="ex-read" href="{esc(example["optimizer"])}">{esc(text("optimizer_read"))}</a>',
                  [("梯度" if zh else "Grad", number(n["gradient"])), (rate_word, number(step["rate"])),
                   ("SGD", number(step["weight"])), ("Adam", number(adam))])
    third = card(text("loop_label"),
                 f'<pre class="ex-code"><code>{html.escape(code)}</code></pre>'
                 f'<a class="ex-read" href="{esc(example["loop"])}">{esc(text("loop_read"))}</a>',
                 [("loss", number(n["loss"])), ("w.grad", number(n["gradient"])), ("w", number(step["weight"]))])
    first = [("w", f'{weight} → {number(step["weight"])}'), ("loss", f'{number(n["loss"])} → {number(step["loss"])}'),
             ("梯度" if zh else "Grad", number(n["gradient"])), (rate_word, number(step["rate"]))]
    return (
        f'<section class="home-band band-paper home-example" aria-labelledby="first-calculation"><div class="band-inner">'
        f'<h2 id="first-calculation">{esc(example[lang])}</h2>'
        f'<p class="band-lead">{esc(text("text"))}</p><div class="ex-cards">'
        f'<article class="ex-card is-live"><p class="ex-name">{"例 01" if zh else "Example 01"}</p><p class="ex-label">{esc(text("label"))}</p>'
        f'<figure class="hx" data-home-example="{esc(json.dumps(data, ensure_ascii=False))}">'
        f'<div class="hx-work"><ol class="hx-steps">{labels}</ol>'
        f'<p class="hx-line" data-part="predict"><span class="hx-label">{esc(text("rule"))}</span>weight = <b>{weight}</b></p>'
        f'<div class="hx-table compact-table"><table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>'
        f'<p class="hx-line" data-part="loss"><span class="hx-label">{esc(text("loss"))}</span>'
        f'{mean(n["errors"])} = <b>{number(n["loss"])}</b></p>'
        f'<p class="hx-line" data-part="update"><span class="hx-label">{esc(text("gradient"))}</span>'
        f'{mean(n["terms"])} = <b>{number(n["gradient"])}</b></p>'
        f'<p class="hx-line hx-rule" data-part="update">{esc(text("step_rule"))}</p>'
        + "".join(results) +
        f'</div><div class="hx-plot" hidden></div>'
        f'<figcaption>{inline_links(text("caption"))} <a class="hx-read" href="{esc(example["lesson"])}">{esc(text("read"))}</a></figcaption>'
        f'</figure>{plate(first)}</article>{second}{third}</div></div></section>')


@functools.cache
def history_span() -> tuple:
    """First year, last year and number of moments in the Tech history data."""
    data = json.loads((SITE / "static" / "technology-tree-data.json").read_text(encoding="utf-8"))
    eras = data["eras"]
    return min(era["start"] for era in eras), max(era["end"] for era in eras), len(data["nodes"])


def update_date(value, lang: str) -> str:
    return f"{value.month}月{value.day}日" if lang == "zh" else value.strftime("%b ") + str(value.day)


def home_html(page) -> str:
    """Below the cover, in bands: 例 01 on paper (the first calculation and the same model in two
    stops), every note in its area on the red band, the tracks as cards on the night, then what
    changed lately and the footer. Old anchors (#start-here, #whats-inside, #interview-coach, ...) still land."""
    lang = "zh" if page.lang == "zh" else "en"
    zh = lang == "zh"
    esc = lambda value: html.escape(value, quote=True)
    data = home_data()
    tracks, stops = track_counts()
    count = lambda text: (text.replace("{notes}", str(foundation_count())).replace("{tracks}", str(tracks))
                          .replace("{stops}", str(stops)).replace("{areas}", count_word(len(map_areas()), zh)))
    updates = []
    for item in data["updates"]["item"]:
        target = BY_SRC.get(item["href"], {}).get(page.lang)
        if not target:
            raise ValueError(f"site/home.toml: update {item['href']} is not a page in {page.lang}")
        note = item.get("note_" + lang)
        updates.append(f'<li><time datetime="{item["date"].isoformat()}">{update_date(item["date"], lang)}</time>'
                       f'<a href="{esc(item["href"])}">{esc(target.title)}</a>'
                       + (f'<span>{esc(note)}</span>' if note else "") + '</li>')
    readme = "README.zh.md" if lang == "zh" else "README.md"
    foot_links = "".join(f'<a href="{esc(readme + "#" + link["readme"] if "readme" in link else link["href"])}">{esc(link[lang])}</a>'
                         for link in data["foot"]["links"])
    legacy = "".join(f'<span id="{name}"></span>' for name in HOME_LEGACY_IDS + ("how-the-notes-are-written",))
    parts = [
        '<span id="_2"></span><span id="home-study-route"></span>',
        example_html(lang),
        f'<section class="home-band band-red home-areas" aria-labelledby="whats-inside"><div class="band-inner">'
        f'<h2 id="whats-inside">{esc(count(data["areas"][lang]))}</h2>'
        f'<p class="band-lead">{esc(data["areas"]["text_" + lang])}</p>{area_index_html(page, "whats-inside")}</div></section>',
        f'<section class="home-band band-night home-tracks" aria-labelledby="home-tracks-title"><div class="band-inner">'
        f'<div class="band-head"><h2 id="home-tracks-title">{esc(count(data["tracks"][lang]))}</h2>'
        f'<p>{esc(data["tracks"]["aside_" + lang])}</p></div>{track_cards_html(page)}</div></section>',
        f'<section class="home-block home-updates" aria-labelledby="recently-updated">'
        f'<h2 id="recently-updated">{esc(data["updates"][lang])}</h2><ol class="home-updates-list">{"".join(updates)}</ol></section>',
        f'<section class="home-block home-foot">{legacy}<nav aria-label="{"站点信息" if lang == "zh" else "About the site"}">'
        f'{foot_links}</nav><p>{inline_links(data["foot"]["note_" + lang])}{star_link(NAV["site"]["repo"], lang == "zh")}</p></section>',
    ]
    return "\n\n" + "".join(parts) + "\n\n"


def my_reading_html(page) -> str:
    """The My reading page: static/reader-hub.js draws where you were, your tracks, saved notes and
    settings into this container. Without JavaScript the page says what it needs."""
    zh = page.lang == "zh"
    note = ("这一页需要 JavaScript：阅读记录只保存在这个浏览器里，由页面脚本读取。"
            if zh else "This page needs JavaScript: your reading records live only in this browser, and a script on the page reads them.")
    return (f'\n\n<div class="reader-page" data-reader-page data-tracks="{reader_tracks(page)}">'
            f'<noscript><p>{note}</p></noscript></div>\n\n')


DYNAMIC_WIDGETS = {"question-bank": question_bank_md,
                   "study-atlas": lambda page: curriculum.study_atlas(page, NAV, NAV.get('_sections', []), BY_SRC),
                   "track-map": lambda page: curriculum.track_map(page, NAV, BY_SRC),
                   "area-index": lambda page: f'<div class="area-band">{area_index_html(page, "area-index-title")}</div>',
                   "reference-coverage": lambda page: curriculum.reference_coverage(page, BY_SRC, SITE / 'reference-coverage.toml'),
                   "appendix-coverage": lambda page: curriculum.appendix_coverage(page, BY_SRC, SITE / 'appendix-coverage.toml'),
                   "roadmap": roadmap_html, "blocks": blocks_html, "gallery": gallery_html,
                   "threads": threads_html, "categories": categories_html,
                   "about-head": about_head_html, "home": home_html, "my-reading": my_reading_html,
                   "topic-coverage": lambda page: topic_coverage.figure(coverage_rows(), page.lang,
                                                                        page.rel("learn/coverage.html" if page.lang == "zh" else "learn/coverage.en.html"))}


def coverage_rows():
    """Notes per topic and the current review pass (site/expression-review.toml)."""
    _, reviewed = topic_coverage.load_reviewed(SITE / "expression-review.toml", BY_SRC)
    return topic_coverage.rows(NAV, NAV.get("_sections", []), ROOT, reviewed)


def localize_shell(shell: str, page) -> str:
    """Widget shells carry their labels as data-zh / data-en pairs for app.js to fill in. Fill them
    at build time in the page's language instead, so the page reads right without JavaScript, and
    an English page ships no Chinese at all (its data-zh attributes are dropped)."""
    def fill(m):
        zh, en, rest = m.group(1), m.group(2), m.group(3)
        if page.lang == "en":
            return f'data-en="{en}"{rest}>{en}</'
        return f'data-zh="{zh}" data-en="{en}"{rest}>{zh}</'
    return re.sub(r'data-zh="([^"]*)"\s+data-en="([^"]*)"([^>]*)>\s*</', fill, shell)


def load_paper_figures():
    """site/paper_figures.toml: figures from papers, each with its credit and licence."""
    f = SITE / "paper_figures.toml"
    entries = tomllib.loads(f.read_text(encoding="utf-8")).get("figure", []) if f.exists() else []
    return {entry["id"]: entry for entry in entries}


PAPER_FIGURES = load_paper_figures()


def paper_figure_html(name: str, page=None) -> str:
    """A paper's own figure: embedded with its credit and licence when the licence allows
    copying (an `image` is registered), otherwise a card that opens the figure in the paper."""
    fig = PAPER_FIGURES.get(name)
    if fig is None:
        raise SystemExit(f"unknown paper figure {name!r}: register it in site/paper_figures.toml")
    zh = page is None or page.lang == "zh"
    esc = lambda value: html.escape(str(value), quote=True)
    caption = esc(fig["zh"] if zh else fig["en"])
    source = f'{esc(fig["credit"])} · {esc(fig["paper"])} · Figure {fig["figure"]}'
    label = "原文图" if zh else "From the paper"
    if "image" in fig:
        # relative to the note's source, like any markdown image; rewrite_links maps site/static/ to the built asset
        src = f'site/static/paper-figures/{fig["image"]}'
        src = page.rel(src) if page is not None else src
        changes = {"resized": ("缩小尺寸并转为 WebP", "resized and converted to WebP"),
                   "converted": ("转为 WebP", "converted to WebP")}[fig["changes"]]
        tall = " is-tall" if fig["height"] > 0.8 * fig["width"] else ""
        credit = (f'图源：<a href="{esc(fig["url"])}">{source}</a> · <a href="{esc(fig["license_url"])}">{esc(fig["license"])}</a> · {changes[0]}'
                  if zh else
                  f'Source: <a href="{esc(fig["url"])}">{source}</a> · <a href="{esc(fig["license_url"])}">{esc(fig["license"])}</a> · {changes[1]}')
        return (f'<figure class="paper-fig{tall}" id="pf-{esc(name)}">'
                f'<a class="pf-image" href="{esc(src)}"><img src="{esc(src)}" width="{fig["width"]}" height="{fig["height"]}" '
                f'alt="{caption}" loading="lazy" decoding="async"></a>'
                f'<figcaption><span class="pf-label">{label}</span>{caption}<span class="pf-credit">{credit}</span></figcaption></figure>')
    go = "在原论文里看" if zh else "Open in the paper"
    return (f'<aside class="paper-fig-link" id="pf-{esc(name)}"><a href="{esc(fig["url"])}">'
            f'<span class="pf-label">{label}</span><span class="pf-title">{source}</span>'
            f'<span class="pf-desc">{caption}</span><span class="pf-go">{go} ↗</span></a></aside>')


def expand_widgets(md_text: str, page=None) -> str:
    def expand(m):
        name = m.group(1)
        if page is not None and name in DYNAMIC_WIDGETS:
            return DYNAMIC_WIDGETS[name](page)
        shell = WIDGETS.get(name, "")
        return localize_shell(shell, page) if page is not None else shell
    md_text = re.sub(r"<!--\s*paper-figure:([a-z0-9_.-]+)\s*-->", lambda m: paper_figure_html(m.group(1), page), md_text)
    return re.sub(r"<!--\s*widget:([a-z0-9_-]+)\s*-->", expand, md_text)


# --------------------------------------------------------------------------- #
# page model
# --------------------------------------------------------------------------- #
def split_heading_id(heading: str):
    match = re.search(r"\s+\{#([^{}\s]+)\}\s*$", heading)
    if match:
        return heading[:match.start()].strip(), match.group(1)
    return heading.strip(), None


def read_title(src: Path) -> str:
    """First h1 of a file. Needed for every page before any sidebar is built."""
    text = src.read_text(encoding="utf-8")
    heading = re.search(r"^#\s+(.+)$", text, re.M)
    if heading:
        return split_heading_id(heading.group(1))[0]
    heading = re.search(r"<h1\b[^>]*>(.*?)</h1>", text, re.S | re.I)
    return html.unescape(strip_tags(heading.group(1))) if heading else src.stem


class Page:
    def __init__(self, src: Path, section, lang):
        self.src = src
        self.section = section
        self.lang = lang
        rel = src.relative_to(ROOT)
        home = rel.as_posix() in {"README.md", "README.zh.md"}
        name = rel.name[:-6] if lang == "en" else rel.name[:-3]  # strip .en.md / .md
        stem = "index" if name == "README" else name
        self.out_rel = rel.parent / (stem + (".en.html" if lang == "en" else ".html"))
        if home:
            self.out_rel = Path("index.html" if lang == "en" else "index.zh.html")
        self.url = str(self.out_rel).replace(os.sep, "/")
        self.depth = len(self.out_rel.parts) - 1
        self.title = read_title(src)
        self.toc = []
        self.body = ""
        self.text = ""
        self.updated = last_updated(str(rel))
        if home:
            self.kind = "home"
        elif rel.as_posix() in {"my-reading.md", "my-reading.en.md"}:
            self.kind = "reader"
        elif rel.parent.as_posix() == "community" and rel.stem.replace(".en", "") in {"roadmap", "updates"}:
            self.kind = "project"
        elif any(part in {"code", "projects", "modules"} for part in rel.parts):
            self.kind = "workshop"
        elif rel.name in {"README.md", "README.en.md"}:
            self.kind = "index"
        elif any(key in rel.stem for key in ("interview", "hand-write", "EDITORIAL")):
            self.kind = "guide"
        else:
            self.kind = "article"
        self.position = 1
        self.section_count = 1
        self.read_minutes = 1
        self.reviewed = ""
        self.previous = None
        self.next = None

    def rel(self, target: str) -> str:
        return ("../" * self.depth) + target if self.depth else target


def discover(nav):
    pages, sections = [], []
    # A section may `include` notes that live in another folder. Their URLs stay where the
    # file is (no redirects, no broken links); only the sidebar grouping and prev/next move.
    claimed = {x for sec in nav["section"] for x in sec.get("include", [])}
    for sec in nav["section"]:
        d = ROOT if sec["dir"] == "." else ROOT / sec["dir"]
        include = [ROOT / x for x in sec.get("include", []) if (ROOT / x).exists()]
        if not d.exists() and not include:
            continue
        order = sec.get("order", [])
        files = ([p for p in d.glob("*.md") if not p.name.endswith(".en.md")]
                 if d.exists() else [])
        files = [p for p in files if p.relative_to(ROOT).as_posix() not in claimed] + include
        if sec["dir"] == ".":
            files = [p for p in files if p.name in order]
        rank = {n: i for i, n in enumerate(order)}
        files.sort(key=lambda p: (rank.get(p.name, len(order)), p.name))
        entry = {"zh": sec["zh"], "en": sec["en"], "dir": sec["dir"],
                 "group": sec.get("group", "reference"),
                 "home": sec.get("home", ""), "sequence": sec.get("sequence", 0),
                 "intro_zh": sec.get("intro_zh", ""), "intro_en": sec.get("intro_en", ""),
                 "pages": []}
        for f in files:
            home = f == ROOT / "README.md"
            zh = Page(ROOT / "README.zh.md" if home else f, entry, "zh")
            en_src = f if home else f.with_name(f.stem + ".en.md")
            en = Page(en_src, entry, "en") if en_src.exists() else None
            zh.sibling, entry_pages = en, entry["pages"]
            if en:
                en.sibling = zh
            entry_pages.append({"zh": zh, "en": en})
            BY_SRC[f.relative_to(ROOT).as_posix()] = {"zh": zh, "en": en}
            pages.append(zh)
            if en:
                pages.append(en)
        if entry["pages"]:
            count = len(entry["pages"])
            for position, pair in enumerate(entry["pages"], 1):
                for item in pair.values():
                    if item:
                        item.position = position
                        item.section_count = count
            for language in ("zh", "en"):
                ordered = [pair[language] for pair in entry["pages"] if pair[language]]
                for index, item in enumerate(ordered):
                    item.previous = ordered[index - 1] if index else None
                    item.next = ordered[index + 1] if index + 1 < len(ordered) else None
            sections.append(entry)
    group_order = {group['id']: position for position, group in enumerate(nav.get('group', []))}
    sections.sort(key=lambda section: (group_order.get(section['group'], len(group_order)), section['sequence']))
    curriculum.validate_catalog(nav, sections, BY_SRC)
    NAV.update(nav)
    NAV["_sections"] = sections
    return pages, sections


def write_redirects(nav, known):
    """Generate small redirect pages for published URLs moved into topic folders.

    A target may name a section (`index.html#contributors`); the old page's own
    anchors mean nothing there, so only a target without one keeps the reader's hash."""
    redirects = nav.get("redirects", {})
    for old_url, target_url in redirects.items():
        target_page, _, fragment = target_url.partition("#")
        if target_page not in known:
            raise ValueError(f"redirect target is not a generated page: {target_url}")
        old_path = Path(old_url)
        relative_target = os.path.relpath(target_page, old_path.parent).replace(os.sep, "/")
        if old_url.endswith(".en.html") and target_page == "index.html":
            relative_target += "?lang=en"
        if fragment:
            relative_target += f"#{fragment}"
        escaped_target = html.escape(relative_target, quote=True)
        script_target = json.dumps(relative_target) + ("" if fragment else " + location.hash")
        page = f"""<!doctype html>
<meta charset="utf-8">
<meta http-equiv="refresh" content="0; url={escaped_target}">
<link rel="canonical" href="{escaped_target}">
<title>Moved</title>
<script>location.replace({script_target})</script>
<p>This page moved to <a href="{escaped_target}">{escaped_target}</a>.</p>
"""
        dest = OUT / old_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(page, encoding="utf-8")
    return len(redirects)


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #
def protect_mermaid(text):
    """```mermaid fences must reach the browser as <pre class="mermaid">, not as
    syntax-highlighted code. GitHub renders these natively, so the source stays
    a plain fence."""
    return re.sub(r"^```mermaid\n(.*?)^```\s*$",
                  lambda m: '<pre class="mermaid">\n' + html.escape(m.group(1)) + "</pre>",
                  text, flags=re.S | re.M)


def protect_math(text):
    r"""Keep TeX delimiters opaque while Python-Markdown parses prose.

    Python-Markdown otherwise treats underscores inside ``$...$`` as emphasis
    and consumes TeX escapes such as ``\!``. Code is stashed first so dollar
    signs in examples are never mistaken for math.
    """
    code_stash = []
    math_stash = []

    def stash_code(match):
        token = f"CODESTASH{len(code_stash):06d}END"
        code_stash.append((token, match.group(0)))
        return token

    fenced = re.compile(
        r"^ {0,3}(?P<fence>`{3,}|~{3,})[^\n]*\n.*?^ {0,3}(?P=fence)[ \t]*(?:\n|$)",
        flags=re.S | re.M,
    )
    inline_code = re.compile(r"(`+).*?\1", flags=re.S)
    protected = fenced.sub(stash_code, text)
    protected = inline_code.sub(stash_code, protected)

    def stash_math(match):
        token = f"MATHSTASH{len(math_stash):06d}END"
        math_stash.append((token, match.group(0)))
        return token

    protected = re.sub(r"(?<!\\)\\\[(.+?)(?<!\\)\\\]", stash_math, protected,
                       flags=re.S)
    protected = re.sub(r"(?<!\\)\\\(([^\n]+?)(?<!\\)\\\)", stash_math, protected)
    protected = re.sub(r"(?<!\\)\$\$(.+?)(?<!\\)\$\$", stash_math, protected,
                       flags=re.S)
    protected = re.sub(
        r"(?<!\\)(?<!\$)\$(?!\$|\s)([^\n]*?\S)(?<!\\)\$(?!\$)",
        stash_math,
        protected,
    )

    for token, code in code_stash:
        protected = protected.replace(token, code)
    return protected, math_stash


def restore_math(text, math_stash):
    for token, tex in math_stash:
        text = text.replace(token, html.escape(tex, quote=False))
    return text


def restore_math_toc(body, toc, math_stash):
    """Restore math in heading labels and replace placeholder-based anchors."""
    used_ids = set()
    id_replacements = []

    def without_delimiters(tex):
        for opening, closing in (("$$", "$$"), ("$", "$"), (r"\[", r"\]"),
                                 (r"\(", r"\)")):
            if tex.startswith(opening) and tex.endswith(closing):
                return tex[len(opening):-len(closing)]
        return tex

    slug_replacements = [
        (slugify(token, "-"), slugify(without_delimiters(tex), "-"))
        for token, tex in math_stash
    ]

    def visit(tokens):
        for item in tokens:
            item["name"] = restore_math(item["name"], math_stash)
            old_id = item["id"]
            new_id = old_id
            for token_slug, math_slug in slug_replacements:
                new_id = new_id.replace(token_slug, math_slug)
            base = new_id
            suffix = 1
            while new_id in used_ids:
                new_id = f"{base}_{suffix}"
                suffix += 1
            used_ids.add(new_id)
            item["id"] = new_id
            if new_id != old_id:
                id_replacements.append((old_id, new_id))
            visit(item.get("children", []))

    visit(toc)
    for old_id, new_id in id_replacements:
        body = body.replace(f'id="{old_id}"', f'id="{new_id}"')
    return body, toc


def wrap_tables(h):
    """Tables scroll inside their own box; the page body never scrolls sideways."""
    return re.sub(r"<table>", '<div class="table-wrap"><table>', h).replace(
        "</table>", "</table></div>")


# --------------------------------------------------------------------------- #
# code: numbered lines, folded guards, trap marks, and implementations side by side
# --------------------------------------------------------------------------- #
# A note stays plain markdown. Three things change how its code reads on the site:
#   - <!-- code fold="5-15: what the lines do" mark="16:4 26:2,3" --> on the line before a ```python
#     fence folds those lines behind a toggle and pins numbered marks to lines (GitHub hides it);
#   - adjacent <details class="code-drop"> blocks become one set of tabs, one tab per implementation;
#   - <details class="code-drop code-step"> blocks are steps: each one's code is compared with the
#     step before, and the lines that changed are highlighted.
CODE_OPTIONS = re.compile(r'^<!--[ \t]*code[ \t]+(.*?)[ \t]*-->[ \t]*\n((?:`{3,}|~{3,})[ \t]*python[ \t]*\n)', re.M)
CODE_OPTION_LINE = "# code-options:"
CODE_BLOCK = re.compile(r'<div class="hl"><pre><span></span><code>(.*?)</code></pre></div>', re.S)
CODE_LINES_MIN = 8      # shorter snippets stay as they are
CODE_DROP = re.compile(r'<details class="code-drop( code-step)?">(.*?)</details>', re.S)


def stash_code_options(raw: str):
    """Take the <!-- code ... --> comments out of the markdown. Each one's options ride into its
    block as a first comment line, which code_html reads and removes after highlighting."""
    options = []

    def take(m):
        attrs = dict(re.findall(r'(\w+)="([^"]*)"', m[1]))
        unknown = set(attrs) - {"fold", "mark"}
        if unknown or not attrs:
            raise ValueError(f"<!-- code {m[1]} -->: use fold=\"a-b: label\" and/or mark=\"line:n,n ...\"")
        options.append(attrs)
        return f"{m[2]}{CODE_OPTION_LINE}{len(options) - 1}\n"

    raw = CODE_OPTIONS.sub(take, raw)
    stray = re.search(r"^<!--[ \t]*code[ \t].*?-->", raw, re.M)      # quoted inline (in a sentence or `code`) is fine
    if stray:
        raise ValueError(f"{stray[0]}: put it on the line right before a ```python fence")
    return raw, options


def code_lines(inner: str) -> list:
    """Highlighted code cut into lines. A span that runs over a line break (a docstring) is closed
    at the end of the line and opened again on the next, so every line is balanced on its own."""
    lines, current, stack = [], [], []
    for part in re.split(r"(<[^>]+>)", inner):
        if not part:
            continue
        if part.startswith("</"):
            stack.pop()
            current.append(part)
        elif part.startswith("<"):
            stack.append(part)
            current.append(part)
        else:
            for i, piece in enumerate(part.split("\n")):
                if i:
                    lines.append("".join(current) + "</span>" * len(stack))
                    current = list(stack)
                if piece:
                    current.append(piece)
    tail = "".join(current)
    if re.sub(r"<[^>]+>", "", tail):
        lines.append(tail + "</span>" * len(stack))
    return lines


def code_text(line: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", line))


def parse_code_options(attrs: dict, count: int, where: str):
    """fold="5-15: label | 30-34: label" and mark="16:4 26:2,3" as line sets, checked against the block."""
    folds, marks = [], {}
    for part in filter(None, (p.strip() for p in attrs.get("fold", "").split("|"))):
        m = re.fullmatch(r"(\d+)-(\d+):\s*(.+)", part)
        if not m or not 1 <= int(m[1]) <= int(m[2]) <= count:
            raise ValueError(f"{where}: fold {part!r} must be first-last: label within lines 1-{count}")
        folds.append((int(m[1]), int(m[2]), m[3]))
    for part in attrs.get("mark", "").split():
        m = re.fullmatch(r"(\d+):([\w,!]+)", part)
        if not m or not 1 <= int(m[1]) <= count:
            raise ValueError(f"{where}: mark {part!r} must be line:label within lines 1-{count}")
        marks[int(m[1])] = m[2].replace(",", " ")
    return folds, marks


def code_html(inner: str, options: list, where: str, changed=None, force=False) -> str | None:
    """One code block as numbered lines, or None to leave it alone (short or plain snippets).
    Each line keeps its own text and indentation (copying stays exact); the number, the marks and
    the fold toggles are drawn by CSS and code-blocks.js. A wrapped line continues under its indent."""
    m = re.match(re.escape(f'<span class="c1">{CODE_OPTION_LINE}') + r"(\d+)</span>\n", inner)
    attrs = {}
    if m:
        attrs, inner = options[int(m[1])], inner[m.end():]
    if CODE_OPTION_LINE in inner:
        raise ValueError(f"{where}: a <!-- code --> comment must sit on the line right before a ```python fence")
    lines = code_lines(inner)
    if "".join(code_text(line) + "\n" for line in lines) != code_text(inner).rstrip("\n") + "\n":
        raise ValueError(f"{where}: splitting a code block into lines changed its text")
    if not (attrs or force or (len(lines) >= CODE_LINES_MIN and "<span class=" in inner)):
        return None
    folds, marks = parse_code_options(attrs, len(lines), where)
    out = []
    for n, line in enumerate(lines, 1):
        text = code_text(line)
        indent = len(text) - len(text.lstrip(" "))
        extra = []
        if changed and n in changed:
            extra.append(' data-new=""')
        if n in marks:
            extra.append(f' data-mark="{html.escape(marks[n], quote=True)}"')
        for k, (first, last, label) in enumerate(folds):
            if first <= n <= last:
                extra.append(f' data-fold="{k}"')
                if n == first:
                    extra.append(f' data-fold-label="{html.escape(label, quote=True)}" data-fold-lines="{first}–{last}"')
        out.append(f'<span class="cl" data-n="{n}" style="--in:{indent}"{"".join(extra)}>{line}\n</span>')
    kind = " code-diff" if changed is not None else ""     # compared with the step before
    return f'<div class="hl code-lines{kind}"><pre><span></span><code>{"".join(out)}</code></pre></div>'


def changed_code_lines(before: str, after: str) -> set:
    """Line numbers of `after` that are new or different from `before`. Renaming the function on
    the def line, or rewording a trailing comment, is not a change: each step has its own name and notes."""
    norm = lambda text: [re.sub(r"\s+#[^'\"]*$", "", re.sub(r"^def \w+", "def _", line)).rstrip() for line in text.splitlines()]
    out = set()
    for tag, _, _, j1, j2 in difflib.SequenceMatcher(a=norm(before), b=norm(after), autojunk=False).get_opcodes():
        if tag in ("replace", "insert"):
            out.update(range(j1 + 1, j2 + 1))
    return out


def code_blocks(body: str, options: list, where: str) -> str:
    """Number long code blocks, and turn each run of adjacent code-drop details into one set of
    implementations (code-blocks.js makes them tabs; without it they stay as details)."""
    def first_code(details):
        block = CODE_BLOCK.search(details)
        return code_text(block[1]) if block else ""

    def enhance(chunk, changed=None, force=False):
        def one(m):
            new = code_html(m[1], options, where, changed=changed, force=force)
            return m.group(0) if new is None else new
        # a step compares only its first block with the step before; any later blocks are ordinary
        return CODE_BLOCK.sub(one, chunk, count=1 if force else 0)

    out, last = [], 0
    drops = list(CODE_DROP.finditer(body))
    i = 0
    while i < len(drops):
        run = [drops[i]]
        while i + len(run) < len(drops) and not body[run[-1].end():drops[i + len(run)].start()].strip():
            run.append(drops[i + len(run)])
        i += len(run)
        if len(run) < 2:
            continue
        steps = all(d[1] for d in run)
        if any(d[1] for d in run) and not steps:
            raise ValueError(f"{where}: a set of code-drop details is either all steps (code-step) or none")
        parts, previous = [], None
        for d in run:
            inner = d[2]
            if steps:
                code = first_code(inner)
                inner = enhance(inner, changed=changed_code_lines(previous, code) if previous is not None else None, force=True)
                previous = code
            parts.append(f'<details class="code-drop{" code-step" if steps else ""}">{inner}</details>')
        kind = " code-steps" if steps else ""
        out += [body[last:run[0].start()], f'<div class="code-variants{kind}">', "\n".join(parts), "</div>"]
        last = run[-1].end()
    out.append(body[last:])
    return enhance("".join(out))


CJK = "\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef"
CJK_BREAKS = re.compile(rf"(?<=[{CJK}])[ \t]*\n[ \t]*(?=[{CJK}\u201c\u2018])"
                        rf"|(?<=[{CJK}\u201d\u2019])[ \t]*\n[ \t]*(?=[{CJK}])")
RAW_BLOCKS = re.compile(r"<(pre|code|script|style|textarea)\b.*?</\1>", re.S | re.I)


def join_cjk_breaks(body):
    """Hard-wrapped Chinese paragraphs keep their source line breaks, and Chrome draws each one
    as a space ("是否 退化"). Join breaks that fall between two Chinese characters; a break next
    to Latin text stays a space, and code, preformatted blocks and scripts are left alone."""
    out, last = [], 0
    for block in RAW_BLOCKS.finditer(body):
        out.append(CJK_BREAKS.sub("", body[last:block.start()]))
        out.append(block.group(0))
        last = block.end()
    out.append(CJK_BREAKS.sub("", body[last:]))
    return "".join(out)


def render_markdown(text):
    text, math_stash = protect_math(text)
    md = markdown.Markdown(extensions=[
        "fenced_code", "tables", "footnotes", "attr_list", "sane_lists", "md_in_html",
        TocExtension(anchorlink=False, permalink=False, toc_depth="2-3"),
        "codehilite",
    ], extension_configs={"codehilite": {"guess_lang": False, "css_class": "hl"}})
    body = join_cjk_breaks(md.convert(text))
    toc = getattr(md, "toc_tokens", [])
    body = restore_math(body, math_stash)
    body, toc = restore_math_toc(body, toc, math_stash)
    return body, toc


def strip_tags(h):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", h)).strip()


SEARCH_HEADING = re.compile(r'<h([23])\b[^>]*\bid="([^"]+)"[^>]*>(.*?)</h\1>', re.S)
SEARCH_SKIPPED = re.compile(r'<(pre|svg|script|style)\b[^>]*>.*?</\1>', re.S)


TEX_SYMBOLS = {
    "times": "×", "cdot": "·", "approx": "≈", "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "ne": "≠", "neq": "≠",
    "to": "→", "rightarrow": "→", "leftarrow": "←", "in": "∈", "notin": "∉", "infty": "∞", "sim": "~", "propto": "∝",
    "pm": "±", "odot": "⊙", "otimes": "⊗", "nabla": "∇", "partial": "∂", "mid": "|", "ell": "ℓ", "sum": "Σ", "prod": "Π",
    "ldots": "…", "dots": "…", "cdots": "…", "top": "ᵀ", "circ": "∘", "forall": "∀", "exists": "∃", "cup": "∪", "cap": "∩",
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε", "zeta": "ζ", "eta": "η",
    "theta": "θ", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ",
    "tau": "τ", "phi": "φ", "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω",
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Pi": "Π", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
}
TEX_ACCENTS = {"hat": "\u0302", "widehat": "\u0302", "bar": "\u0304", "overline": "\u0304", "tilde": "\u0303", "vec": "\u20d7", "dot": "\u0307"}
TEX_GROUP = r"\{([^{}]*)\}"
TEX_FONT = r"\\(?:text\w*|math\w+|operatorname\*?|boldsymbol|rm|bf|it)\b"


def plain_tex(tex):
    r"""An inline formula as readable text for search excerpts: $\sqrt{d_k}$ -> √d_k, $\hat r$ -> r̂.
    Not a TeX renderer: just enough that a snippet never shows raw commands."""
    bare = lambda x: x if re.fullmatch(r"[\w.ᵀ√^]+", x) else f"({x})"
    tex = re.sub(r"\\[,;:! ]|\\q?quad\b|~", " ", tex)
    tex = re.sub(r"\\(?:left|right|[Bb]igg?[lr]?)\b\s*\\?", "", tex)
    for _ in range(4):                                   # innermost groups first, a few levels deep
        tex = re.sub(r"\\t?d?frac\s*" + TEX_GROUP + r"\s*" + TEX_GROUP, lambda m: f"{bare(m[1])}/{bare(m[2])}", tex)
        tex = re.sub(r"\\sqrt\s*" + TEX_GROUP, lambda m: "√" + bare(m[1]), tex)
        tex = re.sub(r"\\(" + "|".join(TEX_ACCENTS) + r")(?![A-Za-z])\s*(?:" + TEX_GROUP + r"|([A-Za-z]))",
                     lambda m: (m[2] if m[2] is not None else m[3]) + TEX_ACCENTS[m[1]], tex)
        tex = re.sub(TEX_FONT + r"\s*" + TEX_GROUP, r"\1", tex)
        tex = re.sub(r"([_^])" + TEX_GROUP, r"\1\2", tex)
    tex = re.sub(r"\\([A-Za-z]+)", lambda m: TEX_SYMBOLS.get(m[1], m[0]), tex)   # symbols first: \in\mathcal S
    tex = re.sub(TEX_FONT + r"\s*", "", tex)
    tex = re.sub(r"\\sqrt\s*", "√", tex)
    tex = re.sub(r"\\([A-Za-z]+)", lambda m: "" if m[1] == "displaystyle" else m[1], tex)
    tex = re.sub(r"\^\s*ᵀ", "ᵀ", tex)
    tex = tex.replace("{", "").replace("}", "").replace("\\", "")
    return re.sub(r"\s+", " ", tex).strip()


SEARCH_MATH = re.compile(r"\$\$.+?\$\$|\\\[.+?\\\]|\\\((.+?)\\\)|(?<![\\$])\$(?!\$)(.+?)(?<!\\)\$", re.S)
SEARCH_CODE = re.compile(r"(<code\b[^>]*>.*?</code>)", re.S)


def search_prose(chunk):
    """Rendered HTML as plain text for the index. Formulas follow the page's KaTeX delimiters:
    display math is left out of excerpts, inline math becomes readable text; code keeps its $."""
    parts = SEARCH_CODE.split(chunk)
    for i in range(0, len(parts), 2):
        parts[i] = SEARCH_MATH.sub(lambda m: plain_tex(html.unescape(m[1] or m[2])) if (m[1] or m[2]) else " ", parts[i])
    return html.unescape(strip_tags("".join(parts)))


def search_sections(prose, title_only=False):
    """The note cut at its h2/h3 headings for search: [anchor, heading, prose, code] each.
    Results can then open the section that matched. Figures' labels stay out, code is kept
    apart so excerpts read as prose, and long reference pages (the chronicle, the coverage
    table) are found by their headings only: their body matches everything."""
    cuts = list(SEARCH_HEADING.finditer(prose))
    starts = [("", "", 0)] + [(m.group(2), m.group(3), m.end()) for m in cuts]
    ends = [m.start() for m in cuts] + [len(prose)]
    sections = []
    for (anchor, heading, start), end in zip(starts, ends):
        chunk = prose[start:end]
        text = "" if title_only else search_prose(SEARCH_SKIPPED.sub(" ", chunk))
        code = "" if title_only else html.unescape(strip_tags(" ".join(
            re.findall(r"<pre\b[^>]*>(.*?)</pre>", chunk, flags=re.S))))
        heading = search_prose(heading)
        if text or code or heading:
            sections.append([html.unescape(anchor), heading, text, code])
    return sections


# each language's index version, set once the indexes are written and stamped into every page
SEARCH_VERSIONS = {"zh": "", "en": ""}


def search_index(pages, language):
    """One language's index, and a version that changes only when the index does."""
    entries = [{"u": page.url, "t": page.title, "l": page.lang,
                "s": " · ".join(bit for bit in map_place(page)[::2] if bit),
                "a": getattr(getattr(page, "sibling", None), "title", ""),
                "h": page.search_sections}
               for page in pages if page.lang == language]
    text = json.dumps(entries, ensure_ascii=False, separators=(",", ":"))
    return text, hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def build_page(page: Page, terms, repo: str, known: set):
    raw = page.src.read_text(encoding="utf-8")
    # A NUL byte means some editing pass left a placeholder behind and ate the
    # text around it. Silent in a diff, invisible on screen, and it destroys
    # links. Fail the build rather than publish it.
    if "\x00" in raw:
        bad = [i for i, l in enumerate(raw.splitlines(), 1) if "\x00" in l]
        raise SystemExit(f"{page.src}: NUL byte on line(s) {bad} -- corrupted source")
    raw = expand_widgets(raw, page)
    raw = protect_mermaid(raw)

    m = re.search(r"^#\s+(.+)$", raw, re.M)
    page.title, heading_id = split_heading_id(m.group(1)) if m else (read_title(page.src), None)
    anchor = f'<span id="{html.escape(heading_id, quote=True)}"></span>' if heading_id else ""
    raw = re.sub(r"^#\s+.+$", lambda match: anchor, raw, count=1, flags=re.M)
    if page.kind == "home":
        raw = re.sub(r"<!-- repository-only -->.*?<!-- /repository-only -->",
                     "", raw, flags=re.S)
        # Useful on GitHub, but redundant (and oddly circular) on the site itself.
        raw = re.sub(
            r"^###\s+[^\n]*(?:阅读请到|Read online|Read it at)[^\n]*\n(?:\n)?",
            "",
            raw,
            count=1,
            flags=re.M,
        )
        # Chinese headings get numbered ids (_1 … _6) that old links still use: a section added to the
        # Chinese home needs an English id of its own ({#id}) so those numbers don't shift.
    meta = re.search(r"^>\s*(?:阅读时间|Reading time)[:：]?\s*(.+)$", raw, re.M)
    if meta:
        parts = [p.strip() for p in meta.group(1).split("·")]
        for part in parts:
            hit = re.search(r"(?:最近审阅|Last reviewed)[:：]?\s*([0-9]{4}-[0-9]{2})", part)
            if hit:
                page.reviewed = hit.group(1)
        raw = raw[:meta.start()] + raw[meta.end():]
    # the lang switcher line right under the title is redundant on the site
    raw = re.sub(r"^\*\*?(中文|English)\*\*?\s*[·|].*$", "", raw, count=1, flags=re.M)
    raw = re.sub(r"^\[中文\]\([^)]*\)\s*[·|].*$", "", raw, count=1, flags=re.M)

    raw, code_options = stash_code_options(raw)
    body, toc = render_markdown(raw)
    body = code_blocks(body, code_options, str(page.src))
    body = technology_chronicle.expand(body, page.lang)
    body = figures.tag(body)   # every figure carries its kind (figures.py)
    used = []
    if page.lang == "zh":
        body, used = annotate(body, glossary_for_page(page, terms))
    body = rewrite_links(body, page, repo, known)
    # a stable target for a note's Q&A section, whatever the heading slug turned out to be; the id
    # predates the rename to 常见问题 / Common questions and stays so shared links keep landing
    # (notes only: the home page has no question section)
    if page.url not in {"index.html", "index.zh.html"}:
        body = re.sub(r'(<h[23] id="[^"]*">)(?=[^<]*(?:常见问题|[Cc]ommon questions))', r'<a id="interview"></a>\1', body, count=1)
    body = body.replace('<div class="taste-check', '<div id="self-check" class="taste-check', 1)
    page.body = wrap_tables(body)
    page.toc = [{"id": t["id"], "name": strip_tags(t["name"]), "level": t["level"],
                 "children": [{"id": c["id"], "name": strip_tags(c["name"])}
                              for c in t.get("children", [])]}
                for t in toc]
    # the generated home blocks (routes, category cards) are navigation, not reading
    prose_only = re.sub(r'<section class="[^"]*home-block.*?</section>', " ", body, flags=re.S)
    page.text = strip_tags(prose_only)[:1500]
    page.search_sections = search_sections(prose_only, title_only=any(
        marker in body for marker in ('data-technology-tree', 'class="reference-coverage"')))
    plain = strip_tags(prose_only)
    cjk = len(re.findall(r"[\u3400-\u9fff]", plain))
    latin = len(re.findall(r"\b[\w'-]+\b", re.sub(r"[\u3400-\u9fff]", " ", plain)))
    page.read_minutes = max(1, math.ceil(cjk / 420 + latin / 220))
    page.glossary = used
    return page


# --------------------------------------------------------------------------- #
# html assembly
# --------------------------------------------------------------------------- #
def nav_label(page) -> str:
    """The short name a note goes by in the sidebar: nav.toml [label] if listed, else its
    title up to the first colon ("Tokenization：从文本到 ID" -> "Tokenization")."""
    key = str(page.src.relative_to(ROOT)).replace(os.sep, "/")
    key = key[:-6] + ".md" if key.endswith(".en.md") else key
    if key == "README.zh.md":
        key = "README.md"
    pair = NAV.get("label", {}).get(key)
    if pair:
        return pair[0] if page.lang == "zh" else pair[1]
    head = re.split(r"[：:]", page.title, maxsplit=1)[0].strip()
    return head if 1 < len(head) < len(page.title) else page.title


def note_source(target) -> str:
    """A page's note key as the drawer and the reader's records use it (the Chinese source path)."""
    note = target.src.relative_to(ROOT).as_posix().replace(".en.md", ".md")
    return "README.md" if note == "README.zh.md" else note


def drawer_link(page, target, text, number=""):
    """One note in the drawer. Every link carries the note's key and progress ID, which is how
    saved notes and reading positions find their titles (sidebar.js, note-reading.js)."""
    note = note_source(target)
    active = target.url == page.url
    cls = ' class="active" aria-current="page"' if active else ""
    num = f'<span class="stop-n">{number}</span>' if number else ""
    return (f'<li><a{cls} data-note="{html.escape(note, quote=True)}" data-progress-id="{prep_progress.identifier(note)}" '
            f'href="{page.rel(target.url)}" title="{html.escape(target.title, quote=True)}">'
            f'{num}<span class="drawer-name">{html.escape(text)}</span></a></li>'), active


START_LINKS = ("learn/README.md", "learn/start-small.md", "learn/choose-your-path.md", "learn/self-check.md", "00-foundations/study-guide.md")


def start_label(note: str, zh: bool) -> str:
    if note == "learn/README.md":
        count = track_counts()[0]
        return f"{count} 条学习线" if zh else f"{count} tracks"
    if note == "learn/start-small.md":
        way = next((w for w in home_data().get("cover", {}).get("way", []) if w.get("href") == note), {})
        return way.get("title_zh" if zh else "title_en") or ("从一个小模型开始" if zh else "From one small model")
    return ""


def stop_notes() -> set:
    return {stop["note"] for zone in NAV.get("zone", []) for stop in zone.get("stops", [])}


def zone_notes(page, zone_id, sections, groups):
    """The notes of a track that are not its stops, under the old small groups they came from:
    [(group id, heading, [Page])]. A stop of any track is listed on that track only. zone_id None
    collects the groups that sit on no track (besides Start), so no note drops out of the drawer."""
    on_tracks = stop_notes()
    out = []
    for group in groups:
        if group.get("zone") != zone_id or not group.get("category") or group.get("id") == "study":
            continue
        secs = [sec for sec in sections if sec.get("group") == group["id"]]
        for sec in secs:
            targets = [pair[page.lang] or pair["zh"] for pair in sec["pages"]
                       if note_source(pair["zh"]) not in on_tracks]
            if not targets:
                continue
            name = re.sub(r"^\d+\s*·\s*", "", sec["zh" if page.lang == "zh" else "en"])   # sections carry topic names
            out.append((group["id"], name, targets))
    return out


def sidebar_html(page, sections, groups):
    """The drawer follows the tracks, the same map as the Foundations page and the line above
    each title: "Start", then each track's stops in order, then its other notes folded under
    "More notes". Areas without stops (Go deeper, Still moving) list their groups."""
    zh = page.lang == "zh"
    lang = "zh" if zh else "en"
    learn = BY_SRC.get("learn/README.md", {}).get(page.lang)
    out = []

    rows = []
    for note in START_LINKS:
        target = BY_SRC.get(note, {}).get(page.lang)
        if target:
            rows.append(drawer_link(page, target, start_label(note, zh) or nav_label(target))[0])
    out.append(f'<li class="drawer-start"><span class="drawer-head">{"开始" if zh else "Start"}</span>'
               f'<ul class="drawer-list">{"".join(rows)}</ul></li>')

    here = note_source(page)
    # the areas in order, each with its tracks (or, for a shelf, its groups); then any group that
    # sits on no track, so no note drops out
    zones = list(NAV.get("zone", [])) + [{"id": None, "zh": "其他", "en": "Other"}]
    areas = NAV.get("area", [])
    area_ids = [a["id"] for a in areas]
    zones.sort(key=lambda z: area_ids.index(z["area"]) if z.get("area") in area_ids else len(area_ids))
    seen_area = None
    for zone in zones:
        stops = zone.get("stops", [])
        more = zone_notes(page, zone["id"], sections, groups)
        if not stops and not more:
            continue
        area = next((a for a in areas if a["id"] == zone.get("area")), None)
        if area and area["id"] != seen_area:
            seen_area = area["id"]
            number = area_ids.index(area["id"]) + 1
            out.append(f'<li class="drawer-area" data-area="{html.escape(area["id"], quote=True)}">'
                       f'<span class="drawer-area-n">{number:02d}</span><span class="drawer-area-name">{html.escape(area[lang])}</span></li>')
        name = html.escape(zone[lang])
        if stops and learn:
            name = f'<a href="{page.rel(learn.url)}#track-{html.escape(zone["id"], quote=True)}">{name}</a>'
        current = next((i for i, stop in enumerate(stops) if stop["note"] == here), None)
        count = ""
        if stops:
            count = (f"{current + 1} / {len(stops)}" if current is not None
                     else (f"{len(stops)} 站" if zh else f"{len(stops)} stops"))
        shelf = bool(area and area.get("shelf"))
        parts = [] if shelf else [f'<div class="drawer-track-head"><span class="drawer-track-name">{name}</span>'
                                  f'{f"<span class=drawer-count>{count}</span>" if count else ""}</div>']
        if stops:
            items = []
            for index, stop in enumerate(stops):
                target = BY_SRC.get(stop["note"], {}).get(page.lang) or BY_SRC.get(stop["note"], {}).get("zh")
                if target:
                    items.append(drawer_link(page, target, stop[lang], f"{index + 1:02d}")[0])
            parts.append(f'<ol class="drawer-stops">{"".join(items)}</ol>')
            if more:
                body, active = [], False
                for _, heading, targets in more:
                    links = [drawer_link(page, target, nav_label(target)) for target in targets]
                    active = active or any(a for _, a in links)
                    body.append(f'<li><span class="drawer-sub">{html.escape(heading)}</span>'
                                f'<ul class="drawer-list">{"".join(h for h, _ in links)}</ul></li>')
                total = sum(len(targets) for _, _, targets in more)
                parts.append(f'<details class="drawer-more" data-grp="more-{zone["id"]}"{" open" if active else ""}>'
                             f'<summary>{"更多笔记" if zh else "More notes"}<span class="drawer-count">{total}</span></summary>'
                             f'<ul class="drawer-groups">{"".join(body)}</ul></details>')
        else:
            by_group = {}
            for group_id, heading, targets in more:
                by_group.setdefault(group_id, []).append((heading, targets))
            for group_id, chunks in by_group.items():
                group = next(g for g in groups if g["id"] == group_id)
                links = [[drawer_link(page, target, nav_label(target)) for target in targets] for _, targets in chunks]
                active = any(a for row in links for _, a in row)
                if len(chunks) == 1:
                    body = f'<ul class="drawer-list">{"".join(h for h, _ in links[0])}</ul>'
                else:
                    body = '<ul class="drawer-groups">' + "".join(
                        f'<li><span class="drawer-sub">{html.escape(heading)}</span>'
                        f'<ul class="drawer-list">{"".join(h for h, _ in row)}</ul></li>'
                        for (heading, _), row in zip(chunks, links)) + '</ul>'
                total = sum(len(row) for row in links)
                parts.append(f'<details class="drawer-more" data-grp="{html.escape(group_id, quote=True)}"{" open" if active else ""}>'
                             f'<summary>{html.escape(group[lang])}<span class="drawer-count">{total}</span></summary>{body}</details>')
        out.append(f'<li class="drawer-track{" is-current" if current is not None else ""}" data-track="{html.escape(zone["id"] or "other", quote=True)}">'
                   + "".join(parts) + '</li>')

    return (
        f'<div class="side-context">{"全部笔记" if zh else "All notes"}</div>'
        f'<div class="side-scroll"><div id="side-directory">'
        f'<div class="side-directory-actions" hidden>'
        f'<button type="button" data-side-current>{"定位本篇" if zh else "Find this note"}</button>'
        f'<button type="button" data-side-collapse>{"收起其他" if zh else "Collapse others"}</button></div>'
        f'<ul class="nav drawer">{"".join(out)}</ul></div>'
        '</div>')


def map_place(page):
    """Where a page sits on the one map, as the line above its title and its search result say it:
    (area name, area link or "", place). A stop gives its track and position; another note in a
    track's area gives the track and "More notes"; Go deeper and Still moving give their group;
    everything else (the tracks page, self-check, My reading) is "Start"."""
    zh = page.lang == "zh"
    lang = "zh" if zh else "en"
    learn = BY_SRC.get("learn/README.md", {}).get(page.lang)
    source = note_source(page)
    zone, index = curriculum.track_of(NAV, source)
    if zone is not None:
        count = len(zone["stops"])
        href = f'{learn.url}#track-{zone["id"]}' if learn else ""
        return zone[lang], href, (f"第 {index + 1} 站，共 {count} 站" if zh else f"Stop {index + 1} of {count}")
    group = {g["id"]: g for g in NAV.get("group", [])}.get(page.section.get("group"), {})
    zones = {z["id"]: z for z in NAV.get("zone", [])}
    area = zones.get(group.get("zone"))
    if area and area.get("stops"):
        href = f'{learn.url}#track-{area["id"]}' if learn else ""
        return area[lang], href, ("更多笔记" if zh else "More notes")
    if area:
        return area[lang], "", group[lang]
    if group.get("category") or group.get("id") == "start":
        return ("开始" if zh else "Start"), "", ""
    return group.get(lang, ""), "", ""


def page_category(page):
    """Which top-level direction a page belongs to ("home" for the roadmap page)."""
    if page.url in {"index.html", "index.zh.html"}:
        return "home"
    groups = {g["id"]: g for g in NAV.get("group", [])}
    return groups.get(page.section.get("group"), {}).get("category")


def tabs_html(page):
    """Level 1, in the top bar on every page: the big directions. With a single area (Foundations)
    there is nothing to choose between, so the bar shows no tabs."""
    zh = page.lang == "zh"
    current = page_category(page)
    items = []
    for cat in NAV.get("category", []):
        pair = category_home(cat)
        target = pair and (pair.get(page.lang) or pair["zh"])
        if target:
            items.append((cat, page.rel(target.url)))
    if len(items) < 2:
        return ""
    active = ' class="active" aria-current="true"'
    links = "".join(f'<a href="{href}"{active if cat["id"] == current else ""}>'
                    f'<span>{both(cat, zh)[0]}</span></a>' for cat, href in items)
    site = NAV.get("site", {})
    if site.get("author_url"):
        author = html.escape(site["author_zh" if zh else "author_en"])
        links = (f'<a class="tab-author" href="{site["author_url"]}"><span>{author}</span></a>'
                 f'<i class="tab-sep" aria-hidden="true"></i>') + links
    label_nav = "大方向" if zh else "Directions"
    return f'<nav class="topbar-tabs" aria-label="{label_nav}">{links}</nav>'


# --------------------------------------------------------------------------- #
# interface icons: Lucide 0.469.0 (ISC, site/static/LUCIDE-LICENSE.txt), one 24-unit grid and stroke
# --------------------------------------------------------------------------- #
LUCIDE = {
    "chevron-right": '<path d="m9 18 6-6-6-6"/>',
    "search": '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
}


def icon(name: str, size: int, cls: str = "") -> str:
    klass = f' class="{cls}"' if cls else ""
    return (f'<svg{klass} width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{LUCIDE[name]}</svg>')


def source_href(page, href: str) -> str:
    """A home.toml link (a source path, maybe with #anchor) as an address from this page, in its language."""
    path, _, anchor = href.partition("#")
    target = BY_SRC.get(path, {}).get(page.lang)
    if not target:
        raise ValueError(f"site/home.toml: {href} is not a page in {page.lang}")
    return page.rel(target.url) + (f"#{anchor}" if anchor else "")


def track_counts() -> tuple:
    """How many Foundations tracks have stops, and how many stops they hold."""
    tracks = [zone for zone in NAV.get("zone", []) if zone.get("stops")]
    return len(tracks), sum(len(zone["stops"]) for zone in tracks)


def reader_tracks(page) -> str:
    """The Foundations tracks as data for the reader's own progress (home page and My reading):
    each track's name and place on the map, and each stop's progress ID, label and address.
    Escaped for an HTML attribute; static/reader-hub.js reads it."""
    lang = "zh" if page.lang == "zh" else "en"
    learn = BY_SRC.get("learn/README.md", {}).get(page.lang)
    tracks = []
    for zone in NAV.get("zone", []):
        stops = []
        for stop in zone.get("stops", []):
            target = BY_SRC.get(stop["note"], {}).get(page.lang)
            if target:
                stops.append({"id": prep_progress.identifier(stop["note"]), "title": stop[lang], "href": page.rel(target.url)})
        if stops:
            tracks.append({"id": zone["id"], "name": zone[lang], "stops": stops,
                           "href": page.rel(learn.url) + "#track-" + zone["id"] if learn else ""})
    return html.escape(json.dumps(tracks, ensure_ascii=False, separators=(",", ":")), quote=True)


# --------------------------------------------------------------------------- #
# the one map, drawn: the stop strip (every stop as a thin bar, height = reading minutes), the
# area index (six areas, track and shelf names in large type) and the track cards. The home page
# and the Foundations page share them; static/reader-hub.js only toggles classes on them.
# --------------------------------------------------------------------------- #
CN_COUNT = "零一二三四五六七八九十"


def count_word(n: int, zh: bool) -> str:
    return CN_COUNT[n] if zh and 0 <= n <= 10 else str(n)


@functools.cache
def source_minutes(source: str) -> int:
    return estimate_minutes(ROOT / source)


def source_link(page, source: str, anchor: str = "") -> str:
    """A link written as a source path from this page's own file, as widget output is: the build
    turns it into the published address in the page's language (rewrite_links)."""
    pair = BY_SRC.get(source, {})
    target = pair.get(page.lang) or pair.get("zh")
    if not target:
        raise ValueError(f"No page for {source}")
    path = os.path.relpath(target.src, page.src.parent).replace(os.sep, "/")
    return html.escape(path + (f"#{anchor}" if anchor else ""), quote=True)


def map_areas() -> list:
    """[(area, [zone with stops], [shelf group])] in nav order. A shelf area has no tracks; its
    groups are the shelves."""
    zones = NAV.get("zone", [])
    out = []
    for area in NAV.get("area", []):
        tracks = [z for z in zones if z.get("area") == area["id"] and z.get("stops")]
        shelf_zones = {z["id"] for z in zones if z.get("area") == area["id"] and not z.get("stops")}
        shelves = [g for g in NAV.get("group", []) if g.get("zone") in shelf_zones and g.get("category")]
        out.append((area, tracks, shelves))
    return out


def group_notes(group_id: str) -> int:
    return sum(len(sec["pages"]) for sec in NAV.get("_sections", []) if sec.get("group") == group_id)


def foundation_count() -> int:
    """Every note in the Foundations area (all groups with a category), the number the home names."""
    groups = {g["id"] for g in NAV.get("group", []) if g.get("category")}
    return sum(len(sec["pages"]) for sec in NAV.get("_sections", []) if sec.get("group") in groups)


def strip_bars(page, zone, track_number: int) -> str:
    """One track's stops as bars. Each bar carries what the readout says about it."""
    lang = "zh" if page.lang == "zh" else "en"
    bars = []
    total = len(zone["stops"])
    for index, stop in enumerate(zone["stops"]):
        target = BY_SRC.get(stop["note"], {}).get(page.lang)
        if not target:
            continue
        minutes = source_minutes(stop["note"])
        height = max(6, min(72, round(4 + minutes * 2.4)))
        reach = min(18, round(minutes * .9))   # the tick's distance from the drawing: a longer stop reaches further
        bars.append(
            f'<span class="strip-bar" style="--h: {height}px; --d: {reach}px" data-progress-id="{prep_progress.identifier(stop["note"])}" '
            f'data-href="{html.escape(page.rel(target.url), quote=True)}" data-pos="{index + 1:02d} / {total:02d}" '
            f'data-track="{html.escape(zone[lang], quote=True)}" data-stop="{html.escape(stop[lang], quote=True)}" '
            f'data-min="{minutes}"></span>')
    return "".join(bars)


def stop_strip_html(page) -> str:
    """The cover's strip: every stop, grouped by track in map order, with the track number under
    each group. The first stop starts as "here"; reader-hub.js moves it for a returning reader."""
    groups = []
    number = 0
    for area, tracks, _ in map_areas():
        for zone in tracks:
            number += 1
            # the track drawn as what it teaches (track_art.py), in its area's hue, behind slats;
            # the stops sit over it as ticks above and below, and the red line marks "here"
            groups.append(f'<span class="strip-track" style="--n: {len(zone["stops"])}; --hue: var(--hue-{html.escape(area["id"], quote=True)})">'
                          f'<span class="strip-art">{track_art.svg(zone["id"], len(zone["stops"]))}</span>'
                          f'<span class="strip-group">{strip_bars(page, zone, number)}</span>'
                          f'<span class="strip-n">{number:02d}</span></span>')
    markup = "".join(groups)
    return markup.replace('class="strip-bar"', 'class="strip-bar is-here"', 1)


def area_index_html(page, heading_id="areas") -> str:
    """The six areas as a large-type index on the red band: a mono line with the counts, then
    each track (or shelf) name as a link. Counts come from the navigation."""
    zh = page.lang == "zh"
    lang = "zh" if zh else "en"
    rows = []
    for number, (area, tracks, shelves) in enumerate(map_areas(), 1):
        if tracks:
            stops = sum(len(z["stops"]) for z in tracks)
            meta = (f"{number:02d} · {area[lang]} · {len(tracks)} 条线 · {stops} 站" if zh
                    else f"{number:02d} · {area[lang]} · {len(tracks)} tracks · {stops} stops")
            names = "".join(f'<a class="area-link" href="{source_link(page, "learn/README.md", "track-" + z["id"])}">'
                            f'{html.escape(z[lang])}</a>' for z in tracks)
        else:
            notes = sum(group_notes(g["id"]) for g in shelves)
            meta = (f"{number:02d} · {area[lang]} · 书架 · {notes} 篇，不排站" if zh
                    else f"{number:02d} · {area[lang]} · shelf · {notes} notes, read in any order")
            links = []
            for g in shelves:
                label = html.escape(g[lang])
                links.append(f'<a class="area-link" href="{source_link(page, g["home"])}">{label}</a>' if g.get("home") in BY_SRC else f'<span>{label}</span>')
            names = "".join(links)
        rows.append(f'<li class="area-row" id="area-{html.escape(area["id"], quote=True)}"><p class="area-meta">{html.escape(meta)}</p>'
                    f'<p class="area-names">{names}</p></li>')
    label = f"{count_word(len(map_areas()), True)}个区" if zh else "The areas"
    labelled = f'aria-labelledby="{heading_id}"' if heading_id != "area-index-title" else f'aria-label="{label}"'
    return f'<ol class="area-index" {labelled}>{"".join(rows)}</ol>'


def track_cards_html(page) -> str:
    """One card per track: its number and area, its name, its stops as a small strip, the first five
    stops, and a plate (stops · minutes · opened, the last filled by reader-hub.js)."""
    zh = page.lang == "zh"
    lang = "zh" if zh else "en"
    cards = []
    number = 0
    for area, tracks, _ in map_areas():
        for zone in tracks:
            number += 1
            items = []
            for index, stop in enumerate(zone["stops"][:5]):
                target = BY_SRC.get(stop["note"], {}).get(page.lang)
                if target:
                    items.append(f'<li data-progress-id="{prep_progress.identifier(stop["note"])}"><span class="stop-n">{index + 1:02d}</span>'
                                 f'<a class="track-card-stop" href="{source_link(page, stop["note"])}">{html.escape(stop[lang])}</a></li>')
            more = '<li class="track-card-more" aria-hidden="true">…</li>' if len(zone["stops"]) > 5 else ""
            minutes = sum(source_minutes(stop["note"]) for stop in zone["stops"])
            plate = (f'<dl class="plate"><div><dt>{"站" if zh else "Stops"}</dt><dd>{len(zone["stops"])}</dd></div>'
                     f'<div><dt>{"分钟" if zh else "Minutes"}</dt><dd>{"约 " if zh else "~"}{minutes}</dd></div>'
                     f'<div><dt>{"读过" if zh else "Opened"}</dt><dd data-card-opened>0</dd></div></dl>')
            cards.append(f'<article class="track-card" data-card-track="{html.escape(zone["id"], quote=True)}" style="--hue: var(--hue-{html.escape(area["id"], quote=True)})">'
                         f'<p class="track-card-n">{number:02d} · {html.escape(area[lang])}</p>'
                         f'<h3><a class="track-card-title" href="{source_link(page, "learn/README.md", "track-" + zone["id"])}">{html.escape(zone[lang])}</a></h3>'
                         f'<span class="track-card-art">{track_art.svg(zone["id"], len(zone["stops"]))}</span>'
                         f'<span class="strip-group track-card-strip" aria-hidden="true">{strip_bars(page, zone, number)}</span>'
                         f'<ol class="track-card-stops">{"".join(items)}{more}</ol>{plate}</article>')
    return f'<div class="track-cards" role="list">{"".join(cards)}</div>'


def hero_html(page) -> str:
    """The home page opens on the night: the title, then the stop strip, every stop as a thin bar
    with a red line on "here" and a readout above it (the first stop for a first visit; reader-hub.js
    moves it to where a returning reader stopped), then one red button to start and one to pick a track."""
    if page.url not in {"index.html", "index.zh.html"}:
        return ""
    zh = page.lang == "zh"
    lang = "zh" if zh else "en"
    esc = lambda value: html.escape(value, quote=True)
    label = "封面" if zh else "Cover"
    cover = home_data()["cover"]
    title = "<br>".join(html.escape(line) for line in cover["title_" + lang])
    tracks, stops = track_counts()
    first = next(z for _, ts, _ in map_areas() for z in ts)
    first_target = BY_SRC[first["stops"][0]["note"]][page.lang]
    minutes = source_minutes(first["stops"][0]["note"])
    where = (f'{first[lang]} · {first["stops"][0][lang]} · ' + (f"约 {minutes} 分钟" if zh else f"{minutes} min"))
    sibling = getattr(page, "sibling", None)
    other = ""
    if sibling:
        target = sibling.url + ("?lang=en" if sibling.url == "index.html" else "")
        code, switch = ("en", "en") if zh else ("zh-Hans", "zh")
        other = (f' · <a href="{esc(page.rel(target))}" lang="{code}" hreflang="{code}" data-language-switch="{switch}">'
                 f'{"English" if zh else "中文"}</a>')
    fill = lambda text: (text.replace("{tracks}", str(tracks)).replace("{stops}", str(stops))
                         .replace("{notes}", str(foundation_count())))
    strip_note = (f"{tracks} 条学习线 · {stops} 站 · 每段画的是这条线讲的东西，上下的短横是它的站，站越长离得越远" if zh
                  else f"{tracks} tracks · {stops} stops · each part drawn as what its track teaches; the ticks are its stops, further out for a longer stop")
    # the cover is a grid of hairline cells: the title, the lead with the two ways in, and the
    # strip across the full width (round 8)
    return (f'<section class="hero" aria-label="{label}"><div class="hero-inner hero-grid">'
            f'<div class="hero-cell hero-cell-title"><p class="hero-eyebrow">{html.escape(cover["eyebrow_" + lang])}</p>'
            f'<h1 class="hero-title">{title}</h1></div>'
            f'<div class="hero-cell hero-cell-lead"><p class="hero-intro">{esc(fill(cover["lead_" + lang]))}</p>'
            f'<div class="hero-actions"><a class="hero-primary" href="{esc(source_href(page, "learn/start-small.md"))}">'
            f'{esc(cover["start_" + lang])}</a>'
            f'<a class="hero-secondary" href="{esc(source_href(page, "learn/README.md#tracks"))}">{esc(cover["tracks_" + lang])}</a></div>'
            f'<p class="hero-fine">{esc(cover["fine_" + lang])}<span class="hero-language">{esc(cover["reading_" + lang])}{other}</span></p></div>'
            f'<div class="hero-cell hero-cell-strip"><span id="_1"></span><span id="start-here"></span>'
            f'<div class="strip" data-reader-return data-tracks="{reader_tracks(page)}">'
            f'<div class="strip-readout" aria-live="polite"><p class="strip-pos" data-strip-pos>01 / {len(first["stops"]):02d}</p>'
            f'<p class="strip-where" data-strip-where>{esc(where)}</p>'
            f'<a class="strip-go" data-strip-go href="{esc(page.rel(first_target.url))}"><i aria-hidden="true"></i>'
            f'<span data-strip-label>{"从这里开始" if zh else "Start here"}</span></a></div>'
            f'<div class="strip-bars" aria-hidden="true">{stop_strip_html(page)}</div>'
            f'<p class="strip-note">{esc(strip_note)}</p></div></div>'
            f'</div></section>')


def toc_label(name):
    """A section's short name for the contents: the part before the colon, when there is one."""
    head = re.split(r"[：:]", name, maxsplit=1)[0].strip()
    return head if len(head) >= 2 and head != name.strip() else name.strip()


def toc_html(page):
    """The page's contents: one line per section, by its short name (the full title on hover)."""
    if not page.toc:
        return ""
    li = []
    for t in page.toc:
        short = toc_label(t["name"])
        title = f' title="{html.escape(t["name"], quote=True)}"' if short != t["name"].strip() else ""
        li.append(f'<li><a href="#{t["id"]}"{title}>{html.escape(short)}</a></li>')
    return f'<ul>{"".join(li)}</ul>'


def glossary_html(page):
    """A collapsed, mobile-friendly copy of the inline glossary annotations."""
    terms = getattr(page, "glossary", [])
    if page.lang != "zh" or not terms:
        return ""
    rows = []
    for term in terms:
        zh = html.escape(term["zh"])
        en = html.escape(term["en"])
        gloss = html.escape(term["gloss"])
        rows.append(f'<div class="gloss-row"><dt>{zh} <span>{en}</span></dt>'
                    f'<dd>{gloss}</dd></div>')
    return (f'<section class="page-glossary" aria-label="本页术语"><details>'
            f'<summary>本页术语 <span>{len(rows)}</span></summary>'
            f'<dl>{"".join(rows)}</dl></details></section>')


def chapter_home(page):
    source = page.section.get('home')
    if source and source in BY_SRC:
        return BY_SRC[source].get(page.lang) or BY_SRC[source].get('zh')
    for pair in page.section.get("pages", []):
        target = pair.get(page.lang) or pair.get("zh")
        if target and target.src.name in {"README.md", "README.en.md"}:
            return target
    return None


def is_reading_page(page):
    """Every page except the cover and the technology chronicle reads as a note (reading.css)."""
    return page.kind != "home" and 'data-technology-tree' not in getattr(page, "body", "")


def note_place(page):
    """The track a page sits on (with the page's index if it is a stop), or the shelf zone and its
    group; (None, None, None) for the Start pages and the archive."""
    source = note_source(page)
    zone, index = curriculum.track_of(NAV, source)
    group = {g["id"]: g for g in NAV.get("group", [])}.get(page.section.get("group"), {})
    if zone is None:
        zone = {z["id"]: z for z in NAV.get("zone", [])}.get(group.get("zone"))
    return zone, index, group


def stop_link(page, note, text=None):
    pair = BY_SRC.get(note, {})
    target = pair.get(page.lang) or pair.get("zh")
    label = text or curriculum.stop_label(NAV, note, page.lang) or target.title
    return f'<a href="{html.escape(page.rel(target.url), quote=True)}">{html.escape(label)}</a>'


def page_header_html(page):
    """Above the title, where the note sits on the one map: a cinnabar dot, the track and the stop
    ("模型怎么学 · 第 2 站，共 8 站"). Under it, one plate of labelled readouts: reading time, review
    date and, for a stop, what to read first and the next stop."""
    zh = page.lang == "zh"
    bank = note_source(page) == QUESTION_BANK
    cells = []
    if page.kind != "reader":
        cells.append((("题目" if zh else "Questions") if bank else ("时长" if zh else "Reading"),
                      html.escape(bank_meta(page.lang) if bank else (f"约 {page.read_minutes} 分钟" if zh else f"{page.read_minutes} min"))))
    if page.reviewed:
        cells.append(("核对" if zh else "Reviewed", html.escape(page.reviewed)))
    zone, index, _ = note_place(page)
    if zone is not None and index is not None and page.kind not in {"home", "index"}:
        stops = zone["stops"]
        needs = ([stops[index - 1]["note"]] if index else []) + list(stops[index].get("needs", []))
        if needs:
            cells.append(("先读" if zh else "Read first", " ".join(stop_link(page, n) for n in dict.fromkeys(needs))))
        if index + 1 < len(stops):
            cells.append(("下一站" if zh else "Next stop", stop_link(page, stops[index + 1]["note"]) + ' <span aria-hidden="true">→</span>'))
    tools = ""
    if page.kind not in {"home", "index", "reader"}:
        note = html.escape(note_source(page), quote=True)
        tools = (f'<div class="note-tools" data-reading-note="{note}" data-progress-id="{prep_progress.identifier(note)}" hidden>'
                 f'<button type="button" data-side-save aria-pressed="false">{"收藏本页" if zh else "Save this page"}</button>'
                 '<a class="note-resume" data-note-resume hidden></a>'
                 f'<span class="note-tool-status" role="status" aria-live="polite"></span></div>')
    area, href, place = map_place(page)
    area_html = html.escape(area)
    if href:
        area_html = f'<a href="{html.escape(page.rel(href), quote=True)}">{area_html}</a>'
    place_html = html.escape(place)   # "第 2 站，共 8 站" in the reading face, not a mono readout
    kicker = ('<i class="kicker-dot" aria-hidden="true"></i>' + area_html
              + (f' <span aria-hidden="true">·</span> <span class="kicker-place">{place_html}</span>' if place else ""))
    plate = "".join(f'<div><dt>{label}</dt><dd>{value}</dd></div>' for label, value in cells)
    return f"""
<header class="article-head">
  {f'<div class="article-kicker">{kicker}</div>' if area else ''}
  <h1>{html.escape(page.title)}</h1>
  {f'<dl class="article-plate">{plate}</dl>' if plate else ''}
  {tools}
</header>{shelf_index_html(page)}"""


def shelf_index_html(page):
    """On the first note of a shelf (its group's home, in 延伸 or 前沿): the shelf's other notes as a
    grid of hairline cells, by topic, each with its one-line description (share_description)."""
    if page.kind == "home" or not is_reading_page(page):
        return ""
    shelf_zones = {z["id"] for z in NAV.get("zone", [])
                   if any(a.get("shelf") and a["id"] == z.get("area") for a in NAV.get("area", []))}
    source = note_source(page)
    group = next((g for g in NAV.get("group", []) if g.get("home") == source and g.get("zone") in shelf_zones), None)
    if not group:
        return ""
    zh = page.lang == "zh"
    sections = [sec for sec in NAV.get("_sections", []) if sec.get("group") == group["id"]]
    blocks, total = [], 0
    for sec in sections:
        cells = []
        for pair in sec["pages"]:
            target = pair.get(page.lang) or pair["zh"]
            if target.url == page.url:
                continue
            line = share_description(target)
            cells.append(f'<li><a class="cell-link" href="{html.escape(page.rel(target.url), quote=True)}">'
                         f'<strong>{html.escape(nav_label(target))}</strong>'
                         f'{f"<span>{html.escape(line)}</span>" if line else ""}</a></li>')
        if not cells:
            continue
        total += len(cells)
        head = (f'<p class="cells-head">{html.escape(re.sub(r"^[0-9]+ *· *", "", sec["zh" if zh else "en"]))}</p>'
                if len(sections) > 1 else "")
        blocks.append(head + f'<ul class="cells">{"".join(cells)}</ul>')
    if not blocks:
        return ""
    title = f"这一格的 {total} 篇" if zh else f"The {total} notes on this shelf"
    return (f'<section class="shelf-index" aria-label="{html.escape(title, quote=True)}">'
            f'<h2 class="shelf-index-title">{html.escape(title)}</h2>{"".join(blocks)}</section>')


def reading_bar_html(page):
    """The reading bar at the bottom of a note (round 7): the track's name, its stops as segments
    (the ones opened in this browser bright, a red line on this one) and the previous and next stop.
    Its name opens the whole track. A note on a shelf shows the shelf and a way back to it."""
    if page.kind == "home" or not is_reading_page(page):
        return ""
    zone, index, group = note_place(page)
    if zone is None:
        return ""
    zh = page.lang == "zh"
    lang = "zh" if zh else "en"
    stops = zone.get("stops", [])
    learn = BY_SRC.get("learn/README.md", {}).get(page.lang)
    track_href = page.rel(learn.url) + f'#track-{zone["id"]}' if learn else ""
    name = zone[lang] if stops else f'{zone[lang]} · {group.get(lang, "")}'

    def target(note):
        pair = BY_SRC.get(note, {})
        return pair.get(page.lang) or pair.get("zh")

    segs, rows = [], []
    for k, stop in enumerate(stops):
        t = target(stop["note"])
        here = k == index
        pid = prep_progress.identifier(stop["note"])
        label = f'{k + 1:02d} · {stop[lang]}'
        segs.append(f'<li><a class="rb-seg{" is-here" if here else ""}" href="{html.escape(page.rel(t.url), quote=True)}" '
                     f'data-progress-id="{pid}" title="{html.escape(label, quote=True)}"{" aria-current=\"page\"" if here else ""}>'
                     f'<span class="rb-bar"></span><span class="visually-hidden">{html.escape(stop[lang])}</span></a></li>')
        rows.append(f'<li><a class="rb-stop{" is-here" if here else ""}" href="{html.escape(page.rel(t.url), quote=True)}" data-progress-id="{pid}">'
                    f'<span class="rb-n">{k + 1:02d}</span><span>{html.escape(stop[lang])}</span></a></li>')
    if not stops:   # a shelf: its notes
        for section in NAV.get("_sections", []):
            if section.get("group") != group.get("id"):
                continue
            for pair in section["pages"]:
                t = pair.get(page.lang) or pair["zh"]
                here = t.url == page.url
                rows.append(f'<li><a class="rb-stop{" is-here" if here else ""}" href="{html.escape(page.rel(t.url), quote=True)}">'
                            f'<span class="rb-n"></span><span>{html.escape(nav_label(t))}</span></a></li>')
    turn = []
    if index is not None:
        if index > 0:
            prev = stops[index - 1]
            turn.append(f'<a class="rb-prev" href="{html.escape(page.rel(target(prev["note"]).url), quote=True)}">'
                        f'<span aria-hidden="true">← </span><span class="rb-turn-label">{html.escape(prev[lang])}</span>'
                        f'<span class="visually-hidden">{"上一站" if zh else "previous stop"}</span></a>')
        if index + 1 < len(stops):
            nxt = stops[index + 1]
            turn.append(f'<a class="rb-next" href="{html.escape(page.rel(target(nxt["note"]).url), quote=True)}">'
                        f'<span class="visually-hidden">{"下一站" if zh else "next stop"}</span>'
                        f'<span class="rb-turn-label">{html.escape(nxt[lang])}</span><span aria-hidden="true"> →</span></a>')
    elif stops and track_href:
        turn.append(f'<a class="rb-next" href="{html.escape(track_href, quote=True)}"><span class="rb-turn-label">{"回到这条线" if zh else "Back to the track"}</span><span aria-hidden="true"> →</span></a>')
    else:
        home = group.get("home")
        home_page = BY_SRC.get(home, {}).get(page.lang) if home else None
        if home_page and home_page.url != page.url:
            turn.append(f'<a class="rb-next" href="{html.escape(page.rel(home_page.url), quote=True)}"><span class="rb-turn-label">{"回到书架" if zh else "Back to the shelf"}</span><span aria-hidden="true"> →</span></a>')
    count = f'{index + 1:02d}/{len(stops):02d}' if index is not None else ""
    head_link = f'<a href="{html.escape(track_href, quote=True)}">{html.escape(name)}</a>' if stops and track_href else html.escape(name)
    label = ("学习线" if zh else "Track") if stops else ("书架" if zh else "Shelf")
    return (f'<nav class="reading-bar" data-reading-bar aria-label="{label}">'
            f'<div class="rb-panel" id="rb-panel" hidden><div class="rb-panel-head">{head_link}'
            f'{f"<span class=rb-panel-count>{count}</span>" if count else ""}</div><ol>{"".join(rows)}</ol></div>'
            f'<div class="rb-row"><button type="button" class="rb-name" aria-expanded="false" aria-controls="rb-panel">'
            f'<i class="rb-dot" aria-hidden="true"></i><span class="rb-label">{html.escape(name)}</span>'
            f'{f"<span class=rb-count>{count}</span>" if count else ""}<span class="rb-caret" aria-hidden="true">⌃</span></button>'
            f'<ol class="rb-segs">{"".join(segs)}</ol><div class="rb-turn">{"".join(turn)}</div></div></nav>')


def mobile_toc_html(page):
    toc = toc_html(page)
    if not toc:
        return ""
    label = "查看本页目录" if page.lang == "zh" else "On this page"
    return (f'<details class="mobile-toc"><summary>{label}'
            f'<span>{len(page.toc)}</span></summary><nav>{toc}</nav></details>')


def page_nav_html(page):
    if page.kind == "home":   # the cover and the start cards lead on; the lead card links the study map (#77)
        return ""
    if reading_bar_html(page):   # the reading bar turns the pages along the track; the end only leads back
        zone, index, group = note_place(page)
        zh = page.lang == "zh"
        learn = BY_SRC.get("learn/README.md", {}).get(page.lang)
        if zone.get("stops") and learn:
            href, text = page.rel(learn.url) + f'#track-{zone["id"]}', ("回到这条线 · " if zh else "Back to the track · ") + zone["zh" if zh else "en"]
            # and this track's questions on the self-check page (round 8): the end of a stop is where
            # a reader checks what stayed
            bank = BY_SRC.get(QUESTION_BANK, {}).get(page.lang)
            if bank:
                check = (f'<a class="page-turn-check" href="{html.escape(page.rel(bank.url) + "#q-" + zone["id"], quote=True)}">'
                         f'{"这条线的自测题" if zh else "This track's questions"} <span aria-hidden="true">→</span></a>')
                return (f'<nav class="page-turn page-turn-back" aria-label="{"继续阅读" if zh else "Continue reading"}">'
                        f'<a href="{html.escape(href, quote=True)}">{html.escape(text)}</a>{check}</nav>')
        else:
            home = BY_SRC.get(group.get("home", ""), {}).get(page.lang)
            if not home or home.url == page.url:
                return ""
            href, text = page.rel(home.url), ("回到书架 · " if zh else "Back to the shelf · ") + group["zh" if zh else "en"]
        return (f'<nav class="page-turn page-turn-back" aria-label="{"继续阅读" if zh else "Continue reading"}">'
                f'<a href="{html.escape(href, quote=True)}">{html.escape(text)}</a></nav>')
    if not page.previous and not page.next:
        return ""
    zh = page.lang == "zh"
    items = []
    for direction, target in (("prev", page.previous), ("next", page.next)):
        if not target:
            items.append('<span class="page-turn-empty"></span>')
            continue
        label = (("上一篇" if zh else "Previous") if direction == "prev"
                 else ("下一篇" if zh else "Next"))
        arrow = "←" if direction == "prev" else "→"
        items.append(
            f'<a class="page-turn-{direction}" href="{page.rel(target.url)}">'
            f'<small>{arrow} {label}</small><strong>{html.escape(target.title)}</strong></a>')
    overview = chapter_home(page)
    context = ""
    if overview and overview.url != page.url:
        label = "回到本章目录" if zh else "Back to chapter overview"
        context = (f'<div class="page-turn-context"><a href="{html.escape(page.rel(overview.url), quote=True)}">'
                   f'{label} · {html.escape(page.section["zh" if zh else "en"])}</a></div>')
    return f'<nav class="page-turn" aria-label="{"继续阅读" if zh else "Continue reading"}">' + context + "".join(items) + "</nav>"


def star_link(repo: str, zh: bool) -> str:
    """The one place the site asks for a GitHub Star: a quiet footer link (reader-hub.js hides it
    when the reader turns it off in the settings)."""
    return (f'<span class="star-link"><span class="sep" aria-hidden="true">·</span>'
            f'<a href="https://github.com/{repo}" target="_blank" rel="noopener">'
            f'{"☆ 在 GitHub 上给个 Star" if zh else "☆ Star it on GitHub"}</a></span>')


def footer_html(page, repo, built):
    if page.kind == "home":   # the home page ends on its own footer (home.toml)
        return ""
    when = page.updated[:10] if page.updated else built[:10]
    src = f"https://github.com/{repo}/blob/main/{page.src.relative_to(ROOT)}"
    zh = page.lang == "zh"
    return f"""
<footer class="page-foot">
  {collaboration.page_panel(page, collaboration.load_config(), repo)}
  <div class="foot-meta">
    <span class="updated">{'最后更新' if zh else 'Last updated'}
      <time datetime="{page.updated or built}">{when}</time></span>
    <span class="sep">·</span>
    <a href="{src}">{'查看源文件' if zh else 'View source'}</a>
    {star_link(repo, zh)}
  </div>
</footer>"""


def share_description(page) -> str:
    """The line a chat app or social card shows under the title: the note's own
    one-sentence framing (the recipe block's "解决什么问题" and "核心机制" cells) when the
    note has one, otherwise its first paragraph cut at a sentence end. The home
    page returns nothing and falls back to the tagline."""
    if page.kind == "home":
        return ""
    body = page.body or ""

    def clean(fragment: str) -> str:
        return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", fragment))).strip().rstrip("。．.;；")

    zh = page.lang == "zh"
    i = body.find('class="lesson-recipe')
    if i >= 0:
        cells = [clean(c) for c in re.findall(r"<strong>(.*?)</strong>", body[i:i + 3000], re.S)]
        cells = [c for c in cells if c]
        if len(cells) >= 3:
            return f"{cells[0]}；{cells[2]}。" if zh else f"{cells[0]}. {cells[2]}."
        if cells:
            return cells[0] + ("。" if zh else ".")
    j = body.find('class="article-body"')
    rest = re.sub(r"<blockquote.*?</blockquote>", "", body[j:] if j >= 0 else body, flags=re.S)  # skip the notices
    m = re.search(r"<p[^>]*>(.*?)</p>", rest, re.S)
    text = clean(m.group(1)) if m else ""
    if len(text) > 150:
        stops = [k for k, ch in enumerate(text[:150]) if ch in "。！？.!?" and k > 50]
        text = text[:stops[-1] + 1] if stops else text[:148].rstrip() + "…"
    return text


def reading_controls_html(page):
    chinese = page.lang == "zh"
    sibling = getattr(page, "sibling", None)
    label = "EN" if chinese else "中文"
    if not sibling:
        unavailable = "暂无英文版" if chinese else "Chinese version not available"
        return (f'<span class="lang-btn disabled" aria-disabled="true" '
                f'title="{unavailable}">{label}</span>')
    language = "en" if chinese else "zh-Hans"
    description = "切换到英文 / Read in English" if chinese else "切换到中文 / Read in Chinese"
    target = sibling.url
    if sibling.url == "index.html":
        target += "?lang=en"
    href = html.escape(page.rel(target), quote=True)
    return (f'<a class="lang-btn" href="{href}" lang="{language}" hreflang="{language}" data-language-switch="{"en" if chinese else "zh"}" '
            f'aria-label="{description}" title="{description}">{label}</a>')


# Content-Security-Policy as a <meta> tag: GitHub Pages cannot set response headers.
# Only the template's own inline scripts (theme bootstrap, window.SITE) are hashed.
# An inline script that reached a page any other way, e.g. raw HTML in a note, gets
# no hash, so the browser refuses to run it and site/htmlcheck.py fails the build.
KATEX = "https://cdn.jsdelivr.net/npm/katex@0.16.9/"
MERMAID = "https://cdn.jsdelivr.net/npm/mermaid@10.9.8/"
CSP = {
    "default-src": "'self'",
    "script-src": f"'self' {KATEX} {MERMAID}",
    # Markdown tables, generated figures and Mermaid all set inline styles.
    "style-src": f"'self' 'unsafe-inline' {KATEX}",
    "font-src": f"'self' {KATEX}",
    "img-src": "'self' data: https://avatars.githubusercontent.com https://github.com",
    "connect-src": "'self'",
    "object-src": "'none'",
    "base-uri": "'self'",
    "form-action": "'self'",
    "frame-src": "'none'",
    "worker-src": "'none'",
}
INLINE_SCRIPT = re.compile(r"<script>(.*?)</script>", re.S)


def csp_content(hashes):
    policy = dict(CSP)
    policy["script-src"] += "".join(f" 'sha256-{value}'" for value in sorted(hashes))
    return "; ".join(f"{key} {value}" for key, value in policy.items())


def script_hash(text):
    return base64.b64encode(hashlib.sha256(text.encode("utf-8")).digest()).decode("ascii")


def with_csp(output, template, prefix, lang, built):
    trusted = {script.replace("{{prefix}}", prefix).replace("{{lang}}", lang).replace("{{built}}", built)
               for script in INLINE_SCRIPT.findall(template)}
    hashes = {script_hash(script) for script in INLINE_SCRIPT.findall(output) if script in trusted}
    meta = f'<meta http-equiv="Content-Security-Policy" content="{html.escape(csp_content(hashes), quote=True)}">\n'
    return output.replace('<meta charset="utf-8">\n', '<meta charset="utf-8">\n' + meta, 1)


@functools.lru_cache(maxsize=None)
def asset_version(name):
    """A static file's content hash. The scheduled rebuilds change nothing here, so a returning
    reader keeps the cached copy until the file itself changes."""
    path = SITE / "static" / name
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12] if path.is_file() else None


@functools.lru_cache(maxsize=None)
def static_version():
    """One version for the files app.js loads on demand (the figure labs)."""
    digest = hashlib.sha256()
    for path in sorted((SITE / "static").rglob("*")):
        if path.is_file():
            digest.update(path.relative_to(SITE).as_posix().encode("utf-8"))
            digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


TEMPLATE_IF = re.compile(r"<!-- if:([^ ]+) -->(.*?)<!-- /if -->(\n?)", re.S)
MATH = re.compile(r"\$\$|\\\(|\\\[|\$[^$\n]+?\$")
NOT_PROSE = re.compile(r"<(script|style|pre|code)\b[^>]*>.*?</\1>", re.S)


def page_needs(condition, page, output):
    """Template blocks marked <!-- if:... --> stay only on pages that use them: the labs where
    their markers appear, KaTeX where there is math or a figure a script may write math into."""
    if condition == "math":
        return bool(MATH.search(NOT_PROSE.sub(" ", TEMPLATE_IF.sub(" ", output)))) or "data-widget=" in page.body \
            or re.search(r"data-[a-z-]+-lab\b", page.body) is not None
    if condition == "reading-bar":
        return "data-reading-bar" in output
    return any(marker in page.body for marker in condition.split("|"))


# A pull-request preview (python site/build.py --preview 156) is the same site with three
# differences: it says it is a preview, it asks search engines to skip it, and it keeps its own
# reading records, so trying a change never rewrites the live site's (same origin, same browser).
PREVIEW = None   # the pull request number while building a preview


def progress_key() -> str:
    """The localStorage key of the reader's records (static/prep-progress-store.js reads it from window.SITE)."""
    return f"cooking-agi:pr-{PREVIEW}:prep-progress" if PREVIEW else "cooking-agi:prep-progress"


def preview_marks(template: str, nav, zh: bool) -> str:
    if not PREVIEW:
        return template
    pull = f'https://github.com/{nav["site"]["repo"]}/pull/{PREVIEW}'
    label = f"预览 · PR #{PREVIEW}，不是正式站点" if zh else f"Preview · PR #{PREVIEW}, not the live site"
    return (template.replace('</head>', '<meta name="robots" content="noindex, nofollow">\n</head>', 1)
            .replace('</body>', f'<a class="preview-pill" href="{pull}">{label}</a>\n</body>', 1))


def assemble(page, sections, nav, built, template):
    site = nav["site"]
    template = preview_marks(template.replace("{{progress_key}}", progress_key()), nav, page.lang == "zh")
    template = (template.replace("{{assets}}", static_version())
                .replace("{{search_zh}}", SEARCH_VERSIONS["zh"])
                .replace("{{search_en}}", SEARCH_VERSIONS["en"]))
    zh = page.lang == "zh"
    html_lang = "zh-Hans" if zh else "en"
    site_title = site["title_zh" if zh else "title_en"]
    document_title = site_title if page.kind == "home" else f"{page.title} · {site_title}"
    sib = getattr(page, "sibling", None)
    lang_href = page.rel(sib.url) if sib else "#"
    lang_cls = "" if sib else " disabled"
    prefix = "../" * page.depth
    origin = site.get("origin", "").rstrip("/")
    canonical = f"{origin}/{page.url}" if origin else page.url
    og_type = "website" if page.kind in {"home", "index"} else "article"
    # Every page gets a card image: the note's first picture when it has one, else the site card.
    card = f"{origin}/static/og.png" if origin else f"{prefix}static/og.png"
    image_url, image_dims = card, '<meta property="og:image:width" content="1200">\n<meta property="og:image:height" content="630">\n'
    if page.kind != "home":
        # a paper's figure is shared with its credit on the page, never as a bare card image
        own_images = re.sub(r'<figure class="paper-fig.*?</figure>', "", page.body, flags=re.S)
        image_match = re.search(r'<img\s+[^>]*src="([^"]+\.(?:png|jpe?g|webp))"', own_images, re.I)
        if image_match:
            raw_image = image_match.group(1)
            if re.match(r"https?://", raw_image):
                image_url = raw_image
            else:
                image_path = os.path.normpath(str(page.out_rel.parent / raw_image)).replace(os.sep, "/")
                image_url = f"{origin}/{image_path}" if origin else image_path
            image_dims = ""
    escaped_image = html.escape(image_url, quote=True)
    social_image = (f'<meta property="og:image" content="{escaped_image}">\n{image_dims}'
                    f'<meta property="og:image:alt" content="{html.escape(page.title, quote=True)}">\n'
                    f'<meta name="twitter:image" content="{escaped_image}">')
    twitter_card = "summary_large_image"
    description = share_description(page) or site["tagline_zh" if zh else "tagline_en"]
    has_learning_views = learning_views.supports(page, ROOT)
    content = figures.tag(learning_views.render(page.lang, page.body)) if has_learning_views else page.body
    if has_learning_views:
        template = template.replace('</head>', f'<link rel="stylesheet" href="{prefix}static/learning-views.css?v={built}">\n<script defer src="{prefix}static/learning-views.js?v={built}"></script>\n</head>')
    # the reader's own records (saved notes, reading history, positions) and the reading drawer
    template = template.replace('</head>', f'<script defer src="{prefix}static/prep-progress-store.js?v={built}"></script>\n<script defer src="{prefix}static/prep-library-state.js?v={built}"></script>\n<script defer src="{prefix}static/prep-progress.js?v={built}"></script>\n<link rel="stylesheet" href="{prefix}static/reader-hub.css?v={built}">\n<script defer src="{prefix}static/reader-hub.js?v={built}"></script>\n</head>')
    if not is_reading_page(page):   # the study buddy stays off the notes, where it sat over the text
        template = template.replace('</head>', f'<link rel="stylesheet" href="{prefix}static/study-buddy.css?v={built}">\n<script defer src="{prefix}static/study-buddy.js?v={built}"></script>\n</head>')
    if 'class="topic-coverage"' in page.body:
        template = template.replace('</head>', f'<link rel="stylesheet" href="{prefix}static/topic-coverage.css?v={built}">\n</head>')
    if 'class="tech-timeline"' in page.body:
        template = template.replace('</head>', f'<link rel="stylesheet" href="{prefix}static/technology-tree.css?v={built}">\n</head>')
    if 'data-technology-tree' in page.body:
        template = template.replace('</head>', f'<link rel="stylesheet" href="{prefix}static/chronicle.css?v={built}">\n</head>')
        template = template.replace('</head>', f'<script defer src="{prefix}static/chronicle.js?v={built}"></script>\n</head>')
        template = template.replace('</head>', f'<script defer src="{prefix}static/chronicle-designs.js?v={built}"></script>\n</head>')
        template = template.replace('</head>', f'<script defer src="{prefix}static/chronicle-artifacts.js?v={built}"></script>\n</head>')
        template = template.replace('</head>', f'<script defer src="{prefix}static/chronicle-starmap.js?v={built}"></script>\n</head>')
        template = template.replace('<canvas class="sky" aria-hidden="true"></canvas>\n', "")
        template = re.sub(r'<script defer src="\{\{prefix\}\}static/sky\.js[^>]*></script>\n?', "", template)
    if 'class="paper-fig' in page.body:
        template = template.replace('</head>', f'<link rel="stylesheet" href="{prefix}static/paper-figures.css?v={built}">\n</head>')
    if 'class="method-map"' in page.body:
        template = template.replace('</head>', f'<link rel="stylesheet" href="{prefix}static/method-map.css?v={built}">\n</head>')
    if 'data-bert-story' in page.body:
        template = template.replace('</head>', f'<link rel="stylesheet" href="{prefix}static/bert-story.css?v={built}">\n<script defer src="{prefix}static/bert-story.js?v={built}"></script>\n</head>')
    if 'data-encoder-lab' in page.body:
        template = template.replace('</head>', f'<link rel="stylesheet" href="{prefix}static/encoder-lab.css?v={built}">\n<script defer src="{prefix}static/encoder-lab.js?v={built}"></script>\n</head>')
    if page.section.get("group") == "deep-rl" or 'class="drl-' in page.body:   # the flow diagrams also sit in post-training notes
        template = template.replace('</head>', f'<link rel="stylesheet" href="{prefix}static/deep-rl-lab.css?v={built}">\n<script defer src="{prefix}static/deep-rl-lab.js?v={built}"></script>\n</head>')
    if page.section.get("dir") == "07-evaluation/llm-as-a-judge":
        template = template.replace('</head>', f'<link rel="stylesheet" href="{prefix}static/judge-lab.css?v={built}">\n<script defer src="{prefix}static/judge-lab.js?v={built}"></script>\n</head>')
    config = collaboration.load_config()
    content = content.replace('<div data-collaboration-areas></div>',
                              collaboration.areas_html(config, site['repo'], zh))
    content = content.replace('<div data-community-credits></div>',
                              collaboration.acknowledgements_html(config, zh))
    page_class = f"page-{page.kind}"
    if 'data-technology-tree' in page.body:
        page_class += " page-technology-tree"
    elif is_reading_page(page):
        page_class += " page-reading"
    output = (template
            .replace("{{lang}}", html_lang)
            .replace("{{dir_class}}", "lang-zh" if zh else "lang-en")
            .replace("{{page_class}}", page_class)
            .replace("{{document_title}}", html.escape(document_title, quote=True))
            .replace("{{title}}", html.escape(page.title))
            .replace("{{site_title}}", html.escape(site_title))
            .replace("{{tagline}}", html.escape(site["tagline_zh" if zh else "tagline_en"]))
            .replace("{{description}}", html.escape(description, quote=True))
            .replace("{{canonical}}", html.escape(canonical, quote=True))
            .replace("{{og_type}}", og_type)
            .replace("{{social_image}}", social_image)
            .replace("{{twitter_card}}", twitter_card)
            .replace("{{og_locale}}", "zh_CN" if zh else "en_US")
            .replace("{{home}}", page.rel("index.zh.html" if zh else "index.html?lang=en"))
            .replace("{{prefix}}", prefix)
            .replace("{{sidebar}}", sidebar_html(page, sections, nav.get("group", [])))
            .replace("{{sidebar_label}}", "笔记导航" if zh else "Note navigation")
            .replace("{{hero}}", hero_html(page))
            .replace("{{tabs}}", tabs_html(page))
            .replace("{{toc}}", toc_html(page))
            .replace("{{mobile_toc}}", mobile_toc_html(page))
            .replace("{{toc_label}}", "本页目录" if zh else "On this page")
            .replace("{{skip_label}}", "跳到正文" if zh else "Skip to content")
            .replace("{{menu_label}}", "全部笔记" if zh else "All notes")
            .replace("{{menu_text}}", "全部笔记" if zh else "All notes")
            .replace("{{theme_label}}", "切换明暗主题" if zh else "Toggle color theme")
            .replace("{{search_ph}}", "搜索笔记" if zh else "Search notes")
            .replace("{{search_close}}", "关闭搜索" if zh else "Close search")
            .replace("{{search_input_ph}}", "想找什么？概念、模型或一道题…" if zh else "Find a concept, model, or exercise…")
            .replace("{{search_current}}", "中文笔记" if zh else "English notes")
            .replace("{{search_all}}", "中英一起搜" if zh else "Both languages")
            .replace("{{search_hint}}", "↑ ↓ 选择 · Enter 打开 · Esc 关闭" if zh else "↑ ↓ navigate · Enter open · Esc close")
            .replace("{{search_privacy}}", "仅在站内搜索" if zh else "Search stays on this site")
            .replace("{{lang_href}}", lang_href)
            .replace("{{lang_cls}}", lang_cls)
            .replace("{{lang_label}}", "EN" if zh else "中文")
            .replace("{{reading_controls}}", reading_controls_html(page))
            .replace("{{repo}}", site["repo"])
            .replace("{{content}}", content)
            .replace("{{page_header}}", page_header_html(page))
            .replace("{{page_nav}}", page_nav_html(page))
            .replace("{{reading_bar}}", reading_bar_html(page))
            .replace("{{glossary}}", glossary_html(page))
            .replace("{{footer}}", footer_html(page, site["repo"], built))
            .replace("{{built}}", built))
    output = TEMPLATE_IF.sub(lambda m: m.group(2) + m.group(3) if page_needs(m.group(1), page, output) else "", output)
    output = re.sub(r"(static/([\w./-]+\.(?:css|js)))\?v=" + re.escape(built),
                    lambda m: f"{m.group(1)}?v={asset_version(m.group(2)) or built}", output)
    return with_csp(output, template, prefix, html_lang, built)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--preview", type=int, metavar="PR", help="build the preview of this pull request (see PREVIEW)")
    args = ap.parse_args()
    global PREVIEW
    if args.preview is not None:
        if args.preview <= 0:
            ap.error("--preview takes a pull request number")
        PREVIEW = args.preview

    nav = load_nav()
    collaboration.validate(collaboration.load_config(), nav)
    terms = load_glossary()
    built = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    print("discovering pages...")
    pages, sections = discover(nav)
    print(f"  {len(pages)} pages in {len(sections)} sections")

    template = (SITE / "template.html").read_text(encoding="utf-8")

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    known = {str(p.out_rel).replace(os.sep, "/") for p in pages}

    print("rendering...")
    for page in pages:
        build_page(page, terms, nav['site']['repo'], known)
    # Every page links its index by content version, so the index is written first.
    for language in ("zh", "en"):
        text, SEARCH_VERSIONS[language] = search_index(pages, language)
        (OUT / f"search-index.{language}.json").write_text(text, encoding="utf-8")
    for page in pages:
        dest = OUT / page.out_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(assemble(page, sections, nav, built, template),
                        encoding="utf-8")
    print(f"  {len(pages)} pages")

    redirect_count = write_redirects(nav, known)
    if redirect_count:
        print(f"  {redirect_count} redirects")

    # static assets + every section's figures
    shutil.copytree(SITE / "static", OUT / "static")
    (OUT / 'static/prep-progress-catalog.json').write_text(
        json.dumps(prep_progress.catalog(BY_SRC), ensure_ascii=False), encoding='utf-8')
    # each note's section headings by anchor, so "pick up where you left off" can say which section
    # (reader-hub.js loads one language's file only when a reading position is on record)
    for language in ("zh", "en"):
        headings = {prep_progress.identifier(note_source(page)): {t["id"]: html.unescape(t["name"]) for t in page.toc if t["level"] == 2}
                    for page in pages if page.lang == language and page.toc}
        (OUT / f"static/note-headings.{language}.json").write_text(
            json.dumps(headings, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    # the README embeds these from the deployed site, so GitHub shows current numbers
    coverage = coverage_rows()
    for language in ("zh", "en"):
        for palette in topic_coverage.PALETTES:
            (OUT / f"static/topic-coverage-{language}-{palette}.svg").write_text(
                topic_coverage.svg(coverage, language, palette, built[:10]), encoding="utf-8")
    # README cards: an overview of what's inside (with the roadmap's now and next), and the people (site/readme_cards.py).
    # Contributors are shown on GitHub, not on the site, so they are collected only for the cards.
    people = contributors(nav["site"]["repo"])
    topics = readme_cards.topic_rows(NAV, NAV.get("_sections", []))
    milestones = readme_cards.load_milestones(SITE / "milestones.toml")
    outcomes = json.loads((ROOT / "community/outcomes.json").read_text(encoding="utf-8"))
    team = readme_cards.people_data(people, collaboration.load_config(), nav["site"]["repo"], outcomes)
    signals = {"reviewed": topic_coverage.totals(coverage)[1],  # the same count as the coverage chart
               "figures": len(FIGURE_LAB) + len(TX_LAB), "paper": len(PAPER_FIGURES)}
    for language in ("zh", "en"):
        for palette in readme_cards.PALETTES:
            for name, card in (("overview", readme_cards.overview_svg(topics, milestones, language, palette, built[:10], signals)),
                               ("people", readme_cards.people_svg(team, milestones, language, palette, built[:10]))):
                (OUT / f"static/readme-{name}-{language}-{palette}.svg").write_text(card, encoding="utf-8")
    for d in ROOT.glob("*/assets"):
        shutil.copytree(d, OUT / d.relative_to(ROOT))
        print(f"  assets: {d.relative_to(ROOT)}")

    api = agent_api.build(OUT)
    print(f"  agent API: {api['topics']} topics, {api['notes']} notes, {api['questions']} questions")
    (OUT / ".nojekyll").write_text("")
    print(f"\nbuilt -> {OUT}")

    if args.serve:
        import http.server
        import socketserver
        os.chdir(OUT)
        with socketserver.TCPServer(("", args.port),
                                    http.server.SimpleHTTPRequestHandler) as httpd:
            print(f"serving http://localhost:{args.port}  (ctrl-c to stop)")
            httpd.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
