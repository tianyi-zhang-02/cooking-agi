import re
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build


class ReadingRoomTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(build.NAV), patch.dict(build.BY_SRC):
            cls.nav = build.load_nav()
            pages, sections = build.discover(cls.nav)
            cls.known = {page.url for page in pages}
            cls.home = {}
            for language in ('zh', 'en'):
                page = build.BY_SRC['README.md'][language]
                build.build_page(page, [], cls.nav['site']['repo'], cls.known)
                cls.home[language] = build.assemble(page, sections, cls.nav, 'test', (build.SITE / 'template.html').read_text())
        cls.styles = (build.SITE / 'static/reading-room.css').read_text()

    def test_old_home_anchors_are_preserved(self):
        # round 10: the new home keeps every old anchor, so links into the old cover, 例 01 and the bands land
        for output in self.home.values():
            for anchor in ('_1', '_2', 'start-here', 'first-calculation', 'whats-inside',
                           'how-the-notes-are-written', 'interview-coach', *build.HOME_LEGACY_IDS):
                self.assertIn(f'id="{anchor}"', output)

    def test_returning_readers_move_the_red_line_not_the_layout(self):
        template = (build.SITE / 'template.html').read_text()
        self.assertIn('classList.add("reader-back")', template)
        self.assertIn('cooking-agi:prep-progress', template)
        hub = (build.SITE / 'static/reader-hub.js').read_text()
        self.assertIn("classList.toggle('is-here'", hub)
        self.assertIn("classList.toggle('is-opened'", hub)
        self.assertNotIn('hero-ways', self.styles + hub)
        self.assertNotIn('hero-return', self.styles + hub)

    def test_layout_keeps_mobile_controls_and_text_preferences(self):
        self.assertIn('--site-header-height: 64px', self.styles)
        self.assertIn('body .topbar-brand .brand-full { position: static;', self.styles)
        self.assertIn('grid-template-columns: repeat(2, minmax(0, 1fr))', self.styles)
        self.assertIn('var(--text-scale, 1)', (build.SITE / 'static/reading.css').read_text())   # the note text moved there
        self.assertNotIn('localStorage', self.styles)
        self.assertNotIn('text-overflow', self.styles)
        self.assertNotIn('line-clamp', self.styles)

    def test_sky_measures_its_displayed_area(self):
        script = (build.SITE / 'static/sky.js').read_text()
        self.assertIn('canvas.getBoundingClientRect()', script)
        self.assertIn('prefers-reduced-motion: reduce', script)
        self.assertIn('document.hidden', script)


if __name__ == '__main__':
    unittest.main()
