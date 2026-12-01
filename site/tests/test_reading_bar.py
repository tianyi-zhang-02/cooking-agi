"""Round 7: the note head (a mono place line and one plate of readouts) and the reading bar at the
bottom of a note, which turns pages along the track instead of along the old folders."""
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build

STATIC = Path(__file__).resolve().parents[1] / "static"


class ReadingBarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.patches = [patch.dict(build.NAV), patch.dict(build.BY_SRC)]
        for item in cls.patches:
            item.start()
        cls.nav = build.load_nav()
        cls.pages, cls.sections = build.discover(cls.nav)

    @classmethod
    def tearDownClass(cls):
        for item in cls.patches:
            item.stop()

    def page(self, source, language="zh"):
        page = build.BY_SRC[source][language]
        page.body = page.body or "<p>text</p>"
        return page

    def test_a_stop_gets_its_track_as_segments_and_the_neighbouring_stops(self):
        bar = build.reading_bar_html(self.page("00-foundations/deep-dives/training-step.md"))
        self.assertEqual(len(re.findall(r'class="rb-seg[ "]', bar)), 8)
        here = re.findall(r'class="rb-seg is-here"[^>]*title="([^"]+)"', bar)
        self.assertEqual(here, ["02 · 一步训练"])
        self.assertIn('class="rb-prev"', bar)
        self.assertIn("语言模型目标", bar.split('class="rb-prev"')[1])
        self.assertIn("优化器", bar.split('class="rb-next"')[1])
        self.assertIn('aria-controls="rb-panel"', bar)
        self.assertEqual(bar.count('class="rb-stop'), 8)        # the panel lists the whole track

    def test_the_first_and_last_stop_have_only_one_neighbour(self):
        first = build.reading_bar_html(self.page("00-foundations/deep-dives/language-model-objective.md"))
        self.assertNotIn('class="rb-prev"', first)
        last = build.reading_bar_html(self.page("00-foundations/scaling/compute-optimal.md", "en"))
        self.assertNotIn('class="rb-next"', last)
        self.assertIn("Stop", build.page_header_html(self.page("00-foundations/scaling/compute-optimal.md", "en")))

    def test_a_shelf_note_shows_its_shelf_and_a_way_back(self):
        bar = build.reading_bar_html(self.page("05-post-training/deep-rl/dqn.md"))
        self.assertIn("延伸 · 经典强化学习", bar)
        self.assertIsNone(re.search(r'class="rb-seg[ "]', bar))   # no stops on a shelf
        self.assertIn("回到书架", bar)

    def test_start_pages_and_the_cover_have_no_bar(self):
        for source in ("learn/self-check.md", "my-reading.md", "README.md"):
            self.assertEqual(build.reading_bar_html(self.page(source)), "", source)

    def test_the_page_end_leads_back_instead_of_along_the_old_folders(self):
        end = build.page_nav_html(self.page("00-foundations/deep-dives/training-step.md"))
        self.assertIn("回到这条线 · 模型怎么学", end)
        self.assertNotIn("多 token 预测", end)          # the old folder's next note

    def test_the_head_is_a_place_line_and_one_plate(self):
        head = build.page_header_html(self.page("00-foundations/deep-dives/training-step.md"))
        self.assertIn('class="kicker-dot"', head)
        self.assertIn("第 2 站，共 8 站", head)          # in the reading face, not a mono readout
        cells = re.findall(r"<dt>([^<]+)</dt>", head)
        self.assertEqual(cells[0], "时长")
        self.assertIn("先读", cells)
        self.assertIn("下一站", cells)
        self.assertNotIn("article-meta", head)
        self.assertNotIn("track-context", head)

    def test_the_bar_script_moves_nothing_by_itself(self):
        script = (STATIC / "reading-bar.js").read_text(encoding="utf-8")
        self.assertNotIn("setInterval", script)
        self.assertNotIn("setTimeout", script)
        self.assertIn("requestAnimationFrame", script)
        self.assertIn("openedNotes", script)
        styles = (STATIC / "sidebar.css").read_text(encoding="utf-8")
        self.assertIn("html.has-reading-bar body { padding-bottom: 48px; }", styles)
        self.assertIn("is-tucked", script)                 # tucked away only by the reader's own scrolling


if __name__ == "__main__":
    unittest.main()
