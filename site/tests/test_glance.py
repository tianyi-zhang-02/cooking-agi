"""What a note answers, and one line per section (site/glance/*.toml).

Each written note has both languages; every section heading in the note has its line (reference lists and a
closing reading list excepted) and every line belongs to a heading that exists, so a renamed heading fails
here instead of losing its line quietly. Lines are short enough to read in the right rail.

Run directly with a file to check a draft before it goes into site/glance:
    python3 site/tests/test_glance.py path/to/draft.toml
"""
from pathlib import Path
import re
import sys
import tomllib
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build

# display width: a CJK character or full-width mark counts 2 (what fits the rail and the card)
LIMITS = {"answers": (80, 110), "points": (48, 64), "lines": (120, 160)}


def width(text):
    return sum(2 if re.match(r"[⺀-鿿＀-￯　-〿“”‘’]", ch) else 1 for ch in text)


_PAGES = {}


def pages():
    if not _PAGES:
        build.discover(build.load_nav())
        known = {page.url for pair in build.BY_SRC.values() for page in pair.values()}
        _PAGES["known"] = known
    return _PAGES


def headings(note, lang):
    """The section headings a reader sees in the note body: (id, title), reference lists and a closing reading
    list left out."""
    page = build.BY_SRC[note].get(lang)
    if page is None:
        return None
    if not getattr(page, "body", None):
        build.build_page(page, [], "owner/repo", pages()["known"])
    found = re.findall(r'<h2 (class="sec-ref" )?id="([^"]+)">(.*?)</h2>', page.body)
    return [(hid, build.strip_tags(title).strip()) for ref, hid, title in found
            if not ref and not build.FURTHER_HEADING.match(build.strip_tags(title).strip())]


def problems(entries):
    pages()
    out = []
    for note, entry in entries.items():
        if note not in build.BY_SRC:
            out.append(f"{note}: not a note on the site")
            continue
        if set(entry) != {"zh", "en"}:
            out.append(f"{note}: needs exactly zh and en, has {sorted(entry)}")
        for lang in ("zh", "en"):
            g = entry.get(lang, {})
            zh = lang == "zh"
            cap = lambda key: LIMITS[key][0 if zh else 1]
            if not g.get("answers"):
                out.append(f"{note} [{lang}]: no answers line")
            elif width(g["answers"]) > cap("answers"):
                out.append(f"{note} [{lang}]: answers is {width(g['answers'])} wide, limit {cap('answers')}")
            points = g.get("points", [])
            if len(points) != 3:
                out.append(f"{note} [{lang}]: needs 3 points, has {len(points)}")
            for point in points:
                if width(point) > cap("points"):
                    out.append(f"{note} [{lang}]: point is {width(point)} wide, limit {cap('points')}: {point}")
            heads = headings(note, lang)
            if heads is None:
                out.append(f"{note}: no {lang} page")
                continue
            ids = [hid for hid, _ in heads]
            lines = g.get("lines", {})
            for hid in lines:
                if hid not in ids:
                    out.append(f"{note} [{lang}]: no section heading with id {hid!r}")
            for hid, title in heads:
                if hid not in lines:
                    out.append(f"{note} [{lang}]: section {title!r} ({hid}) has no line")
            for hid, line in lines.items():
                if width(line) > cap("lines"):
                    out.append(f"{note} [{lang}]: line for {hid} is {width(line)} wide, limit {cap('lines')}")
    return out


class GlanceTests(unittest.TestCase):
    def test_missing_history_is_not_presented_as_a_new_revision(self):
        pages()
        for lang in ("zh", "en"):
            page = build.BY_SRC["05-post-training/after-ppo.md"][lang]
            dated = page.updated
            try:
                page.updated = ""
                footer = build.footer_html(page, "owner/repo")
                self.assertNotIn('class="updated"', footer)
                self.assertIn("owner/repo/blob/main/", footer)
                page.updated = "2025-07-10T10:25:00+00:00"
                self.assertIn(">2025-07-10</time>", build.footer_html(page, "owner/repo"))
            finally:
                page.updated = dated

    def test_every_written_note_is_complete_and_matches_its_headings(self):
        entries = build.written_glance()
        self.assertGreater(len(entries), 0)
        self.assertEqual(problems(entries), [])

    def test_the_note_shows_its_answer_its_lines_and_its_key_points(self):
        pages()
        page = build.BY_SRC["05-post-training/after-ppo.md"]["zh"]
        build.build_page(page, [], "owner/repo", pages()["known"])
        head = build.page_header_html(page)
        self.assertIn('class="note-brief"', head)
        prompts = head.split('<ol class="brief-points">')[1].split("</ol>")[0]
        self.assertEqual(prompts.count("<li>"), 3)
        self.assertIn('<p class="sec-line"><span>一句话</span>', page.body)
        self.assertIn("<b>", build.toc_html(page))
        self.assertNotIn('id="_8"', page.body)                         # 继续阅读 moved into the ending
        self.assertIn('class="note-related"', build.page_nav_html(page))
        self.assertIn('<h2 class="sec-ref" id="_9">', page.body)        # 参考论文 is not numbered


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1].endswith(".toml"):
        found = problems(tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
        print("\n".join(found) or "ok")
        sys.exit(1 if found else 0)
    unittest.main()
