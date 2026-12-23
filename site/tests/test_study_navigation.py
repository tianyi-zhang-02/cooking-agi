from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build

ROOT = Path(__file__).resolve().parents[2]


class StudyNavigationTests(unittest.TestCase):
    def setUp(self):
        self.old_nav = dict(build.NAV)
        self.old_sources = dict(build.BY_SRC)
        build.NAV.clear()
        build.BY_SRC.clear()
        self.nav = build.load_nav()
        build.NAV.update(self.nav)
        self.pages, self.sections = build.discover(self.nav)
        self.chinese = {page.src.relative_to(ROOT).as_posix(): page
                        for page in self.pages if page.lang == "zh"}

    def tearDown(self):
        build.NAV.clear()
        build.NAV.update(self.old_nav)
        build.BY_SRC.clear()
        build.BY_SRC.update(self.old_sources)

    def test_one_area_holds_the_notes_that_teach_a_topic(self):
        # Interview prep and Engineering practice left the site (2026-11); their topic notes moved
        # into Foundations and Tech history became part of it
        self.assertEqual([category['id'] for category in self.nav['category']], ['learn'])
        for source in ('00-foundations/core/multi-head-attention.md', '00-foundations/pytorch/README.md',
                       '00-foundations/pytorch/python-objects.md', 'learn/ml-exercises/README.md',
                       'learn/system-design/reading.md', '14-production-ml-and-recs/ml-system/README.md',
                       '06-systems/runtime-reading/README.md', 'learn/self-check.md', 'learn/start-small.md',
                       'learn/technology-timeline.md'):
            page = self.chinese[source]
            self.assertEqual(build.page_category(page), 'learn', source)
            self.assertEqual(build.page_category(page.sibling), 'learn', source)
        self.assertFalse([source for source in self.chinese if source.startswith(('interview/', 'practice/'))])

    def test_old_addresses_forward(self):
        redirects = self.nav['redirects']
        for old, new in {
            'interview/index.html': 'learn/index.html',
            'interview/leetcode.html': 'learn/index.html',
            'interview/system-design.html': 'learn/system-design/reading.html',
            'interview/python.html': '00-foundations/pytorch/python-objects.html',
            'interview/speedrun-start.en.html': 'learn/start-small.en.html',
            'interview/questions.html': 'learn/self-check.html',
            'practice/index.html': 'learn/index.html',
            'practice/ml-system/index.html': '14-production-ml-and-recs/ml-system/index.html',
            'practice/runtime-reading/nemo-rl.en.html': '06-systems/runtime-reading/nemo-rl.en.html',
            'practice/rag/index.html': '04-search/rag-evidence.html',
        }.items():
            self.assertEqual(redirects[old], new, old)
        urls = {page.url for page in self.pages}
        self.assertFalse(set(redirects) & urls)
        self.assertEqual(self.chinese['00-foundations/hand-write-kit.md'].url, '00-foundations/hand-write-kit.html')

    def test_header_and_mobile_menu_share_one_search_dialog(self):
        template = (ROOT / "site/template.html").read_text()
        self.assertEqual(template.count("data-search-open"), 2)
        self.assertEqual(template.count('id="note-search"'), 1)
        self.assertIn('class="side-search" data-search-open hidden', template)
        self.assertNotIn("{{subtabs}}", template)
        self.assertNotIn("search-launch", template)
        # the top bar's places since 2026-12-02 (the track map left it; My reading became its own button, Study plans
        # joins once its page exists), the self-check page marked current
        tabs = build.tabs_html(self.chinese["learn/self-check.md"])
        self.assertEqual(tabs.count("<a "), 3 if build.STUDY_PLANS in build.BY_SRC else 2)
        self.assertIn("class=active aria-current=page><span>自测题</span>", tabs)
        self.assertNotIn("学习路线", tabs)

    def test_papers_leave_primary_navigation_without_breaking_old_urls(self):
        for source in ('papers/README.md', 'EDITORIAL.md'):
            page = self.chinese[source]
            self.assertIsNone(build.page_category(page))
            self.assertIsNotNone(page.sibling)
        self.assertEqual(self.chinese['papers/README.md'].url, 'papers/index.html')
        for page in (self.chinese['learn/README.md'], self.chinese['learn/README.md'].sibling):
            sidebar = build.sidebar_html(page, self.sections, self.nav['group'])
            self.assertNotIn('data-grp="reference"', sidebar)
            self.assertIn('data-topic="basics"', sidebar)                     # the exercises sit in Foundations
            self.assertIn('data-note="learn/ml-exercises/README.md"', sidebar)
            self.assertNotIn('data-note="papers/README.md"', sidebar)

    def test_includes_have_a_single_owner(self):
        included = [source for section in self.nav["section"] for source in section.get("include", [])]
        self.assertEqual(len(included), len(set(included)))
        urls = [page.url for page in self.pages]
        self.assertEqual(len(urls), len(set(urls)))


if __name__ == "__main__":
    unittest.main()
