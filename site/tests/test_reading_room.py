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

    def test_cover_and_routes_are_localized(self):
        for language, output in self.home.items():
            with self.subTest(language=language):
                cover = build.home_data()['cover']
                self.assertIn(cover['eyebrow_' + language], output)
                for line in cover['title_' + language]:
                    self.assertIn(line, output)
                self.assertIn('class="side-primary"', output)
                self.assertIn('class="side-search" data-search-open', output)
                self.assertIn('static/reading-room.css', output)

    def test_old_home_anchors_and_complete_example_are_preserved(self):
        for output in self.home.values():
            for anchor in ('_1', '_2', 'start-here', 'first-calculation', 'whats-inside',
                           'how-the-notes-are-written', 'interview-coach', *build.HOME_LEGACY_IDS):
                self.assertIn(f'id="{anchor}"', output)
            for marker in ('data-home-example=', 'data-part="predict"', 'data-part="loss"',
                           'data-part="update"', 'data-rate="0.1"', 'data-rate="1"'):
                self.assertIn(marker, output)

    def test_home_runs_in_bands_that_show_without_scripts(self):
        # cover, then 例 01 on paper, the areas on the red, the tracks on the night, then updates
        for output in self.home.values():
            for band in ('band-paper home-example', 'band-red home-areas', 'band-night home-tracks'):
                self.assertIn(f'<section class="home-band {band}"', output)
            areas = re.search(r'<section class="home-band band-red home-areas".*?</section>', output, re.S).group()
            self.assertEqual(areas.count('class="area-row"'), len(self.nav['area']))
            self.assertNotRegex(areas, r'\shidden[\s>=]')
            cards = re.search(r'<div class="track-cards".*?</section>', output, re.S).group()
            self.assertEqual(cards.count('class="track-card"'), len([z for z in self.nav['zone'] if z.get('stops')]))
            self.assertEqual(len(re.findall(r'class="ex-card[ "]', output)), 3)
            self.assertLess(output.index('id="start-here"'), output.index('id="first-calculation"'))
            self.assertLess(output.index('id="first-calculation"'), output.index('id="whats-inside"'))
            self.assertLess(output.index('id="whats-inside"'), output.index('id="recently-updated"'))

    def test_the_cover_strip_holds_every_stop_and_starts_at_the_first(self):
        tracks = len([z for z in self.nav['zone'] if z.get('stops')])
        stops = sum(len(z['stops']) for z in self.nav['zone'] if z.get('stops'))
        for output in self.home.values():
            strip = re.search(r'<div class="strip-bars".*?</div><p class="strip-note">', output, re.S).group()
            self.assertEqual(len(re.findall(r'class="strip-bar[ "]', strip)), stops)
            self.assertEqual(strip.count('class="strip-track"'), tracks)
            self.assertEqual(strip.count('is-here'), 1)
            self.assertIn('class="strip-bar is-here"', strip[:strip.index('</span>') + 200])   # the first stop of the first track
            for attribute in ('data-progress-id=', 'data-href=', 'data-pos=', 'data-min='):
                self.assertIn(attribute, strip)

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
