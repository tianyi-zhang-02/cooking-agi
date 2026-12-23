"""The top bar, the sidebar and what search indexes (12-02): the places in the bar (Study plans once its page
exists, Notes, Self-check) and My reading as the bar's own button at its end; the sidebar opens only where
the page puts you; pages that list other notes are found by their name and headings, not by everything
they list; a deep dive says so in its search result."""
from pathlib import Path
import json
import re
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.parse import urljoin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build
import topics

STATIC = Path(__file__).resolve().parents[1] / "static"


class NavAndSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pages, cls.sections = build.discover(build.load_nav())
        known = {page.url for page in cls.pages}
        cls.by_note = {}
        for page in cls.pages:
            if page.lang == "zh" and build.note_source(page) in (
                    "topics/post-training.md", "learn/README.md", "learn/self-check.md", "README.md",
                    "05-post-training/rloo.md", "05-post-training/after-ppo.md"):
                build.build_page(page, [], "owner/repo", known)
                cls.by_note[build.note_source(page)] = page
        cls.index = json.loads(build.search_index(list(cls.by_note.values()), "zh")[0])

    def test_the_top_bar_has_its_places_and_no_track_map(self):
        page = build.BY_SRC["05-post-training/rloo.md"]["zh"]
        tabs = build.tabs_html(page)
        plans = ["学习计划"] if build.STUDY_PLANS in build.BY_SRC else []
        self.assertEqual(re.findall(r"<span>([^<]+)</span>", tabs), plans + ["笔记", "自测题"])
        self.assertNotIn("learn/index.zh.html", tabs)
        self.assertNotIn("my-reading", tabs)          # My reading left the tabs for its own button
        css = (STATIC / "shell.css").read_text(encoding="utf-8")
        self.assertRegex(css, r"\.topbar \.topbar-tabs \{[^}]*align-self: center; align-items: center")

    def test_study_plans_shows_only_once_its_page_exists(self):
        for lang, label in (("zh", "学习计划"), ("en", "Study plans")):
            with self.subTest(lang=lang):
                page = build.BY_SRC["05-post-training/rloo.md"][lang]
                with patch.dict(build.BY_SRC):
                    build.BY_SRC.pop(build.STUDY_PLANS, None)
                    self.assertNotIn(label, build.tabs_html(page))
                    # the page arrives (any address the build gives it): the tab links there, first in the bar
                    catalog = SimpleNamespace(url="learn/plans/somewhere.html", src=build.ROOT / build.STUDY_PLANS, lang=lang)
                    build.BY_SRC[build.STUDY_PLANS] = {lang: catalog}
                    tabs = build.tabs_html(page)
                    self.assertEqual(re.findall(r"<span>([^<]+)</span>", tabs)[0], label)
                    self.assertIn(f'href="{page.rel(catalog.url)}"', tabs)
                    self.assertNotIn("aria-current", tabs.split("</a>")[0])
                    # on a plan's own page the tab is the current place
                    plan = SimpleNamespace(url="learn/plans/core.html", src=build.ROOT / "learn/plans/core.md", lang=lang,
                                           rel=lambda value: value, section={}, kind="article")
                    self.assertIn(f'class=active aria-current=page><span>{label}</span>', build.tabs_html(plan))

    def test_my_reading_is_the_bars_own_button(self):
        for lang, label in (("zh", "我的阅读"), ("en", "My reading")):
            with self.subTest(lang=lang):
                note = build.BY_SRC["05-post-training/rloo.md"][lang]
                reading = build.BY_SRC["my-reading.md"][lang]
                button = build.reading_button_html(note)
                self.assertIn(f'href="{note.rel(reading.url)}"', button)
                self.assertIn(f"<span>{label}</span>", button)
                self.assertNotIn("aria-current", button)
                self.assertIn("aria-current=page", build.reading_button_html(reading))
                self.assertNotIn("aria-current", build.tabs_html(reading))   # no tab is current on My reading
        template = (build.SITE / "template.html").read_text(encoding="utf-8")
        right = template[template.index('<div class="topbar-right">'):template.index("</header>")]
        # search, language, GitHub, theme, then My reading at the end of the bar
        order = [right.index(mark) for mark in ("search-toggle", "{{reading_controls}}", "topbar-github", "icon-btn theme", "{{reading_button}}")]
        self.assertEqual(order, sorted(order))
        self.assertIn('href="https://github.com/{{repo}}" aria-label="{{repo_link_label}}"', right)
        css = (STATIC / "shell.css").read_text(encoding="utf-8")
        self.assertIn(":root:root .topbar :is(.topbar-reading, .topbar-github) { display: none; }", css)   # narrow screens

    def test_notes_and_self_check_have_distinct_destinations_and_directories(self):
        for lang in ("zh", "en"):
            catalog = build.BY_SRC["topics/README.md"][lang]
            bank = build.BY_SRC["learn/self-check.md"][lang]
            home = build.BY_SRC["README.md"][lang]
            with self.subTest(lang=lang):
                self.assertIn(f'href="{bank.rel(catalog.url)}"', build.tabs_html(bank))
                self.assertNotIn("aria-current", build.tabs_html(home))
                self.assertIn('class=active aria-current=page><span>' + ("笔记" if lang == "zh" else "Notes"), build.tabs_html(catalog))
                links = build.rewrite_links(build.topic_catalog_html(catalog), catalog, "owner/repo", {p.url for p in self.pages})
                self.assertEqual([urljoin(catalog.url, href) for href in re.findall('class="home-topic" href="([^"]+)"', links)],
                                 [build.topic_page_of(catalog, key).url for shelf in build.home_data()["shelf"] for key in shelf["topics"]])
                sidebar = build.sidebar_html(bank, self.sections, [])
                self.assertNotIn("data-lib-view", sidebar)
                tracks = ["q-" + bucket["id"] for bucket in build.bank_buckets(lang) if bucket["rows"]]
                practice = ["practice-all"] + ["practice-" + key for key in build.practice_counts(lang)]
                links = re.findall('href="#([^"]+)"', sidebar)
                self.assertCountEqual(links, practice + tracks)
                self.assertEqual([key for key in links if key.startswith("q-")], tracks)

    def test_practice_links_only_target_existing_questions(self):
        for lang in ("zh", "en"):
            bank = build.BY_SRC[build.QUESTION_BANK][lang]
            markup = build.question_bank_md(bank)
            counts = build.practice_counts(lang)
            anchors = re.findall(r'id="practice-([^"]+)" class="practice-anchor"', markup)
            self.assertCountEqual(anchors, counts.keys())
            for source, pair in build.BY_SRC.items():
                if lang not in pair:
                    continue
                scope = build.practice_scope(pair[lang])
                if scope:
                    self.assertIn(scope, counts, source)
                if build.prep_progress.identifier(source) in counts:
                    self.assertEqual(scope, build.prep_progress.identifier(source))
            self.assertEqual(markup.count('data-practice-note="'), build.bank_counts(lang)[0])

    def test_pages_that_list_notes_are_found_by_name_and_headings_only(self):
        entries = {entry["u"]: entry for entry in self.index}
        for note in ("topics/post-training.md", "learn/README.md", "learn/self-check.md", "README.md"):
            with self.subTest(note=note):
                entry = entries[self.by_note[note].url]
                self.assertTrue(all(text == "" and code == "" for _, _, text, code in entry["h"]))
        note = entries[self.by_note["05-post-training/after-ppo.md"].url]
        self.assertTrue(any(text for _, _, text, _ in note["h"]))       # a note keeps its prose
        self.assertEqual(note["p"], build.practice_scope(self.by_note["05-post-training/after-ppo.md"]))
        self.assertTrue(note["p"].startswith("note-"))

    def test_search_opens_the_note_scope_for_a_contextual_question(self):
        bank = self.by_note["learn/self-check.md"]
        entries = {entry["u"]: entry for entry in self.index}
        results = entries[bank.url]["h"]
        scope = build.practice_scope(build.BY_SRC["00-foundations/core/multi-head-attention.md"]["zh"])
        self.assertIn("practice-" + scope, [key for key, title, _, _ in results if "遮住下一个词" in title])
        self.assertNotIn("mask-question", [key for key, *_ in results])

    def test_search_keeps_paragraph_boundaries_and_code_out_of_citations(self):
        markup = '<h2 id="one">Heading</h2><p>First <b>paragraph</b>.</p><pre>code()</pre><p>Next.</p>'
        self.assertEqual(build.search_sections(markup), [["one", "Heading", "First paragraph .\nNext.", "code()"]])

    def test_a_deep_dive_says_so_in_search_and_carries_its_reading_order(self):
        entries = {entry["u"]: entry for entry in self.index}
        deep = entries[self.by_note["05-post-training/rloo.md"].url]
        core = entries[self.by_note["05-post-training/after-ppo.md"].url]
        self.assertTrue(deep["s"].endswith(" · 深入"))
        self.assertEqual((deep["x"], core["x"]), (1, 0))
        self.assertEqual(deep["o"], core["o"] + 1)                       # right after its core note
        self.assertEqual(entries[self.by_note["README.md"].url]["o"], 10000)

    def test_each_deep_dive_fold_keeps_its_own_state_and_topics_open_only_where_you_are(self):
        side = build.sidebar_html(build.BY_SRC["05-post-training/rloo.md"]["zh"], self.sections, build.NAV.get("group", []))
        keys = re.findall(r'<details class="lib-deep" data-grp="([^"]+)"', side)
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(len(keys), sum(1 for parent in topics.DEPTH if parent in build.BY_SRC))
        script = (STATIC / "sidebar.js").read_text(encoding="utf-8")
        self.assertIn('var topic = Boolean(detail.classList && detail.classList.contains("lib-topic-d"));', script)
        self.assertIn('if (!topic && !detail.querySelector("a.active")', script)


if __name__ == "__main__":
    unittest.main()
