"""Study plans (site/plans.toml, site/study_plans.py): the checks the build stops on, the numbers the pages
work out from the notes, and the catalog and each plan page in both languages. Addresses are read from the
build's own pages (build.BY_SRC), never written here."""
import contextlib
import copy
import html
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "site"))

import build  # noqa: E402
import leakcheck  # noqa: E402
import study_plans  # noqa: E402
import topics  # noqa: E402

LANGUAGES = ("zh", "en")
HREF = re.compile(r'<a class="(plan-row|plan-card|plan-go)" href="([^"]+)"')


class StudyPlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_nav, cls.old_sources = build.NAV.copy(), build.BY_SRC.copy()
        cls.nav = build.load_nav()
        build.BY_SRC.clear()
        cls.pages, cls.sections = build.discover(cls.nav)
        cls.known = {page.url for page in cls.pages}
        cls.built = {}
        for source in sorted(study_plans.SOURCES):
            for language in LANGUAGES:
                page = build.BY_SRC[source][language]
                build.build_page(page, [], cls.nav["site"]["repo"], cls.known)
                cls.built[source, language] = page

    @classmethod
    def tearDownClass(cls):
        build.NAV.clear()
        build.NAV.update(cls.old_nav)
        build.BY_SRC.clear()
        build.BY_SRC.update(cls.old_sources)

    def resolve(self, page, href):
        """A link on a built page as the address of the page it opens (its fragment dropped)."""
        return os.path.normpath(os.path.join(os.path.dirname(page.url), href.split("#")[0])).replace(os.sep, "/")

    def broken(self, change):
        plan = copy.deepcopy(study_plans.PLANS[0])
        change(plan)
        exists = lambda note: all(build.BY_SRC.get(note, {}).get(language) for language in LANGUAGES)
        return study_plans.problems([plan], exists, topics.topic_of)

    # ------------------------------------------------------------------ the data
    def test_every_note_has_both_pages_a_topic_and_one_place(self):
        self.assertTrue(study_plans.PLANS)
        for plan in study_plans.PLANS:
            listed = study_plans.notes(plan)
            with self.subTest(plan=plan["id"]):
                self.assertEqual(len(listed), len(set(listed)))
                for note in listed:
                    self.assertTrue(all(build.BY_SRC[note][language] for language in LANGUAGES), note)
                    self.assertIsNotNone(topics.topic_of(note), note)
        self.assertEqual(build.checked_plans(), study_plans.PLANS)

    def test_the_number_in_a_name_is_the_number_of_notes(self):
        core = study_plans.plan_at("learn/plans/core-75.md")
        self.assertEqual((core["en"], core["zh"]), ("Core 75", "核心 75 篇"))
        self.assertEqual((len(study_plans.notes(core)), len(core["section"])), (75, 15))
        for plan in study_plans.PLANS:
            for language in LANGUAGES:
                said = study_plans.named_count(plan[language])
                if said is not None:
                    self.assertEqual(said, len(study_plans.notes(plan)), plan[language])

    def test_the_checks_say_what_is_wrong(self):
        first = study_plans.PLANS[0]["section"][0]["notes"][0]
        cases = {
            "is listed twice": lambda plan: plan["section"][-1]["notes"].append(first),
            "has no page in both languages": lambda plan: plan["section"][0]["notes"].__setitem__(0, "learn/no-such-note.md"),
            "belongs to no topic": lambda plan: plan["section"][0]["notes"].__setitem__(0, "learn/mle-interview.md"),
            "but it lists 74 notes": lambda plan: plan["section"][0]["notes"].pop(),
            "line_en is empty": lambda plan: plan["section"][2].__setitem__("line_en", ""),
        }
        for message, change in cases.items():
            with self.subTest(message=message):
                self.assertTrue(any(message in line for line in self.broken(change)), self.broken(change))
        self.assertEqual(self.broken(lambda plan: None), [])

    def test_the_build_stops_on_a_broken_plan(self):
        plan = copy.deepcopy(study_plans.PLANS[0])
        plan["section"][0]["notes"].pop()
        with mock.patch.object(study_plans, "PLANS", [plan]):
            with self.assertRaisesRegex(ValueError, "says 75 but it lists 74"):
                build.checked_plans()
            with self.assertRaises(ValueError):
                build.study_plan_html(build.BY_SRC["learn/plans/core-75.md"]["en"])

    def test_leak_check_reads_the_plans(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "site").mkdir()
            (root / "site/plans.toml").write_text('en = "Notes from ByteDance"\n', encoding="utf-8")
            errors = io.StringIO()
            with mock.patch.object(leakcheck, "ROOT", root), mock.patch.object(leakcheck, "SCAN", []), \
                    mock.patch.object(leakcheck, "personal_record_hits", return_value=[]), \
                    contextlib.redirect_stderr(errors), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(leakcheck.main(), 1)
            self.assertIn("site/plans.toml:1", errors.getvalue())

    # ------------------------------------------------------------------ the plan page
    def test_the_plan_page_counts_from_the_notes(self):
        plan = study_plans.plan_at("learn/plans/core-75.md")
        listed = study_plans.notes(plan)
        for language in LANGUAGES:
            with self.subTest(language=language):
                zh = language == "zh"
                page = self.built["learn/plans/core-75.md", language]
                minutes = [build.estimate_minutes(build.BY_SRC[note][language].src) for note in listed]
                hours = f"{round(sum(minutes) / 60 * 2) / 2:g}"
                meta = f"75 篇 · 15 节 · 约 {hours} 小时" if zh else f"75 notes · 15 sections · about {hours} h"
                self.assertIn(f'<p class="plan-meta">{meta}</p>', page.body)
                self.assertEqual(re.findall(r'class="plan-no">(\d+)<', page.body), [str(n) for n in range(1, 76)])
                titles = re.findall(r'class="plan-title">([^<]+)<', page.body)
                self.assertEqual([html.unescape(title) for title in titles],
                                 [build.BY_SRC[note][language].title for note in listed])
                self.assertEqual(re.findall(r'class="plan-min">(\d+)', page.body), [str(m) for m in minutes])
                # each section says how many notes and minutes it holds
                start = 0
                for section in plan["section"]:
                    count = len(section["notes"])
                    total = sum(minutes[start:start + count])
                    start += count
                    words = f"{count} 篇 · {total} 分钟" if zh else f"{count} note{'s' if count > 1 else ''} · {total} min"
                    self.assertIn(f'<h2 id="{section["id"]}-title">', page.body)
                    self.assertIn(f'<p class="plan-section-meta">{words}<span data-plan-progress hidden>', page.body)
                summary = plan["summary_zh" if zh else "summary_en"].replace("{notes}", "75")
                self.assertIn(html.escape(summary, quote=True), page.body)
                self.assertNotIn("{notes}", page.body)

    def test_both_languages_have_their_own_head_and_links(self):
        plan = study_plans.plan_at("learn/plans/core-75.md")
        listed = study_plans.notes(plan)
        for language in LANGUAGES:
            with self.subTest(language=language):
                zh = language == "zh"
                page = self.built["learn/plans/core-75.md", language]
                self.assertEqual(build.page_header_html(page), "")       # one h1: the plan draws its own head
                self.assertEqual(build.page_nav_html(page), "")
                self.assertEqual(re.findall(r"<h1>([^<]+)</h1>", page.body), [plan[language]])
                self.assertEqual(page.title, plan[language])
                self.assertIn(">学习计划</a>" if zh else ">Study plans</a>", page.body)
                self.assertIn("适合谁" if zh else "Who it is for", page.body)
                self.assertIn("读完以后" if zh else "After this plan", page.body)
                self.assertIn("只保存在这个浏览器里" if zh else "Kept in this browser only", page.body)
                first = build.BY_SRC[listed[0]][language]
                start = ("开始：" if zh else "Start: ") + build.toc_label(first.title)
                self.assertIn(f"<span data-plan-go-label>{html.escape(start)}</span>", page.body)
                links = HREF.findall(page.body)
                rows = [self.resolve(page, href) for kind, href in links if kind == "plan-row"]
                self.assertEqual(rows, [build.BY_SRC[note][language].url for note in listed])
                go = [self.resolve(page, href) for kind, href in links if kind == "plan-go"]
                self.assertEqual(go, [first.url])
                crumb = re.search(r'<nav class="plan-crumbs"[^>]*><a href="([^"]+)"', page.body).group(1)
                self.assertEqual(self.resolve(page, crumb), build.BY_SRC[study_plans.CATALOG][language].url)
                self.assertEqual(page.body.count("data-plan-row"), 75)
                self.assertEqual(page.body.count('class="plan-stop"'), 15)
                self.assertEqual(page.body.count("data-plan-index="), 15)
                self.assertNotIn(".md", "".join(href for _, href in links))

    def test_progress_is_hidden_until_this_browser_has_read_something(self):
        for language in LANGUAGES:
            page = self.built["learn/plans/core-75.md", language]
            for match in re.finditer(r"<[^>]*data-plan-progress[^>]*>", page.body):
                self.assertIn("hidden", match.group(0))
            self.assertNotIn("is-next", page.body)
            self.assertNotIn("has-history", page.body)

    # ------------------------------------------------------------------ the catalog
    def test_the_catalog_lists_the_plans_and_the_six_step_guides(self):
        guides = [route for route in build.home_data()["routes"] if topics.topic_of(route["guide"]) is None]
        self.assertEqual(len(guides), 3)
        for language in LANGUAGES:
            with self.subTest(language=language):
                zh = language == "zh"
                page = self.built[study_plans.CATALOG, language]
                self.assertEqual(build.page_header_html(page), "")
                self.assertEqual(re.findall(r"<h1>([^<]+)</h1>", page.body), ["学习计划" if zh else "Study plans"])
                cards = [self.resolve(page, href) for kind, href in HREF.findall(page.body) if kind == "plan-card"]
                expected = [build.BY_SRC[study_plans.page_of(plan)][language].url for plan in study_plans.PLANS]
                expected += [build.BY_SRC[route["guide"]][language].url for route in guides]
                self.assertEqual(cards, expected)
                core = self.built["learn/plans/core-75.md", language]
                meta = re.search(r'<p class="plan-meta">([^<]+)</p>', core.body).group(1)
                self.assertIn(f'<span class="plan-card-meta">{meta}<span data-plan-progress hidden>', page.body)
                for route in guides:
                    self.assertEqual(study_plans.steps(build.BY_SRC[route["guide"]][language].src), 6)
                    self.assertIn(html.escape(route[language]), page.body)
                    self.assertIn(html.escape(route["line_" + language], quote=True), page.body)
                self.assertEqual(page.body.count("6 步</span>" if zh else "6 steps</span>"), 3)

    def test_search_finds_the_plan_pages_by_title_and_headings_only(self):
        for (source, language), page in self.built.items():
            with self.subTest(page=page.url):
                self.assertIn(source, build.SEARCH_HUBS)
                self.assertTrue(all(not text and not code for _, _, text, code in page.search_sections))

    def test_no_markdown_heading_frames_a_plan_as_interview_prep(self):
        for path in sorted((ROOT / study_plans.FOLDER).glob("*.md")):
            for line in re.findall(r"(?m)^#{1,6} .+$", path.read_text(encoding="utf-8")):
                self.assertNotRegex(line, re.compile(r"面试|interview", re.I), path.name)

    def test_plan_pages_are_site_pages_with_their_own_styles(self):
        for source in study_plans.SOURCES:
            self.assertTrue(topics.is_site_page(source))
            self.assertIsNone(topics.topic_of(source))
        template = (build.SITE / "template.html").read_text(encoding="utf-8")
        self.assertIn("<!-- if:data-study-plan|plan-catalog -->", template)
        styles = (build.SITE / "static/plans.css").read_text(encoding="utf-8")
        for height in re.findall(r"line-height: (\d+)px", styles):
            self.assertEqual(int(height) % 5, 0, height)

    # ------------------------------------------------------------------ library.js
    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_the_button_continues_at_the_first_note_not_read(self):
        script = """
const assert = require('node:assert/strict');
const {planState} = require(process.argv[1]);
assert.deepEqual(planState(['', '', '']), {opened: false, done: 0, next: 0});
assert.deepEqual(planState(['done', 'done', 'half', '']), {opened: true, done: 2, next: 2});
assert.deepEqual(planState(['', 'done', '']), {opened: true, done: 1, next: 0});
assert.deepEqual(planState(['done', 'done']), {opened: true, done: 2, next: -1});
"""
        subprocess.run([shutil.which("node"), "-e", script, str(build.SITE / "static/library.js")], check=True)


if __name__ == "__main__":
    unittest.main()
