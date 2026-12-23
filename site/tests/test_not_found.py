from html.parser import HTMLParser
from pathlib import Path
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build
import htmlcheck


class Elements(HTMLParser):
    def __init__(self, markup):
        super().__init__()
        self.elements = []
        self.feed(markup)

    def handle_starttag(self, tag, attributes):
        self.elements.append((tag, dict(attributes)))


class NotFoundPageTests(unittest.TestCase):
    """404.html: GitHub Pages serves it at every missing address, so nothing in it may be relative."""

    @classmethod
    def setUpClass(cls):
        cls.old_nav, cls.old_sources = build.NAV.copy(), build.BY_SRC.copy()
        cls.nav = build.load_nav()
        cls.pages, cls.sections = build.discover(cls.nav)
        cls.template = (build.SITE / 'template.html').read_text()
        cls.page = build.NotFoundPage(cls.nav)
        cls.output = build.assemble(cls.page, cls.sections, cls.nav, 'test', cls.template)
        cls.root = cls.nav['site']['base_url'].rstrip('/') + '/'
        start = cls.output.index('<div class="article-body">')
        cls.body = cls.output[start:cls.output.index('</article>', start)]

    @classmethod
    def tearDownClass(cls):
        build.NAV.clear()
        build.NAV.update(cls.old_nav)
        build.BY_SRC.clear()
        build.BY_SRC.update(cls.old_sources)

    def test_the_build_writes_it_at_the_site_root(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(build, 'OUT', Path(folder)):
            build.write_not_found(self.nav, self.sections, 'test', self.template)
            self.assertEqual((Path(folder) / '404.html').read_text(), self.output)

    def test_every_address_is_absolute(self):
        addresses = re.findall(r'\b(?:href|src|data-site-root)="([^"]*)"', self.output)
        self.assertGreater(len(addresses), 50)   # the top bar, the sidebar's topics, the assets
        for address in addresses:
            if not address.startswith(('#', 'https://', 'data:')):
                self.assertTrue(address.startswith(self.root), address)
        # search and the reading drawer build their links from window.SITE.prefix
        self.assertIn(f'prefix: "{self.root}"', self.output)

    def test_english_first_with_one_chinese_line(self):
        self.assertIn('<html lang="en"', self.output)
        self.assertIn('<h1>Page not found</h1>', self.output)
        self.assertIn('<title>Page not found · Cooking AGI</title>', self.output)
        chinese = re.findall(r'<p lang="zh-Hans">(.*?)</p>', self.body)
        self.assertEqual(len(chinese), 1)
        self.assertLess(self.body.index('<p>This page'), self.body.index('<p lang="zh-Hans">'))
        home, notes = build.BY_SRC['README.md'], build.BY_SRC['topics/README.md']['en']
        links = [attrs['href'] for tag, attrs in Elements(self.body).elements if tag == 'a']
        self.assertEqual([link.split('?')[0] for link in links],
                         [self.page.rel(home['en'].url), self.page.rel(notes.url), self.page.rel(home['zh'].url)])
        self.assertIn(self.page.rel(home['zh'].url), chinese[0])
        # search needs JavaScript: the button stays hidden (and its row with it) until search.js shows it
        buttons = [attrs for tag, attrs in Elements(self.body).elements if tag == 'button']
        self.assertEqual(len(buttons), 1)
        self.assertIn('data-search-open', buttons[0])
        self.assertIn('hidden', buttons[0])
        # the top bar's language switch opens the Chinese home
        switch = [attrs for tag, attrs in Elements(self.output).elements if tag == 'a' and attrs.get('class') == 'lang-btn']
        self.assertEqual([attrs['href'] for attrs in switch], [self.page.rel(home['zh'].url)])

    def test_it_names_no_address_of_its_own(self):
        head = self.output[:self.output.index('</head>')]
        self.assertNotIn('rel="canonical"', head)
        self.assertNotIn('hreflang', head)
        self.assertIn('<meta name="robots" content="noindex">', head)
        self.assertEqual(build.page_addresses(self.page, self.nav['site']['origin'])[1], [])

    def test_no_tab_note_tools_or_note_footer(self):
        tabs = re.search(r'<nav class="topbar-tabs".*?</nav>', self.output, re.S).group()
        self.assertNotIn('aria-current', tabs)
        for marker in ('data-side-save', 'class="page-foot"', 'min read', 'page-turn'):
            self.assertNotIn(marker, self.output)

    def test_script_check_passes_and_its_script_comes_from_the_site(self):
        self.assertEqual(htmlcheck.check(self.output), [])
        self.assertRegex(self.output, rf'<script src="{re.escape(self.root)}static/not-found\.js\?v=[0-9a-f]+"></script>')
        self.assertRegex(self.output, rf'<link rel="stylesheet" href="{re.escape(self.root)}static/not-found\.css\?v=[0-9a-f]+">')

    def test_a_preview_build_points_at_its_own_copy(self):
        with patch.object(build, 'PREVIEW', 156):
            page = build.NotFoundPage(self.nav)
        self.assertEqual(page.rel('static/app.js'), f'{self.root}pr-preview/pr-156/static/app.js')

    @unittest.skipUnless(shutil.which('node'), 'Node is required for the guessed-address table')
    def test_guessed_file_names_lead_to_their_pages(self):
        """Every page's GitHub file name (X.md, X.en.md, X/README.md) and a folder README's .html
        spelling lead to that page; other missing addresses stay on the 404 page."""
        guesses = {}
        for page in self.pages:
            source = page.src.relative_to(build.ROOT).as_posix()
            guesses[self.root + source] = self.root + page.url
            if Path(source).name.startswith('README.'):
                guesses[self.root + source[:-len('.md')] + '.html'] = self.root + page.url
        stays = [self.root + 'missing/page.html', self.root + 'static/app.js', self.root, self.root + '404.html']
        script = ("const {candidate} = require(process.argv[1]); let input = '';"
                  "process.stdin.on('data', chunk => input += chunk).on('end', () =>"
                  " process.stdout.write(JSON.stringify(JSON.parse(input).map(candidate))));")
        result = subprocess.run([shutil.which('node'), '-e', script, str(build.SITE / 'static/not-found.js')],
                                input=json.dumps(list(guesses) + stays), text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        answers = json.loads(result.stdout)
        self.assertEqual(dict(zip(guesses, answers)), guesses)
        self.assertEqual(answers[len(guesses):], [None] * len(stays))

    def test_the_guess_table_lives_in_the_script_only(self):
        script = (build.SITE / 'static/not-found.js').read_text()
        self.assertEqual(script.count('var GUESSES'), 1)
        self.assertIn('method: "HEAD"', script)   # it checks the page exists before it moves
        self.assertIn('location.search + window.location.hash', script)


if __name__ == '__main__':
    unittest.main()
