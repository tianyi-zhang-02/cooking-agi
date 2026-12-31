from html.parser import HTMLParser
from pathlib import Path
import copy
import html
import json
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import urljoin, urlsplit
from xml.etree import ElementTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build
import paritycheck
import readme_hero


class Elements(HTMLParser):
    def __init__(self, markup):
        super().__init__()
        self.elements = []
        self.feed(markup)

    def handle_starttag(self, tag, attributes):
        self.elements.append((tag, dict(attributes)))


class LanguageEntryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_nav, cls.old_sources = build.NAV.copy(), build.BY_SRC.copy()
        cls.nav = build.load_nav()
        cls.pages, cls.sections = build.discover(cls.nav)
        cls.known = {page.url for page in cls.pages}
        cls.home = build.BY_SRC['README.md']

    @classmethod
    def tearDownClass(cls):
        build.NAV.clear()
        build.NAV.update(cls.old_nav)
        build.BY_SRC.clear()
        build.BY_SRC.update(cls.old_sources)

    def test_repository_default_and_home_are_english(self):
        self.assertEqual(self.home['en'].src, build.ROOT / 'README.md')
        self.assertEqual(self.home['en'].url, 'index.html')
        self.assertEqual(self.home['en'].title, 'WarmStart')
        self.assertEqual(self.home['zh'].src, build.ROOT / 'README.zh.md')
        self.assertEqual(self.home['zh'].url, 'index.zh.html')
        self.assertEqual(self.home['zh'].title, 'WarmStart')
        self.assertTrue(all(page.kind == 'home' for page in self.home.values()))
        self.assertEqual(len([page for page in self.pages if page.kind == 'home']), 2)

    def test_plain_html_has_full_english_home_and_chinese_link(self):
        for language, target in [('en', 'index.zh.html'), ('zh', 'index.html?lang=en')]:
            page = self.home[language]
            build.build_page(page, [], self.nav['site']['repo'], self.known)
            output = build.assemble(page, self.sections, self.nav, 'test',
                                    (build.SITE / 'template.html').read_text())
            elements = Elements(output).elements
            self.assertIn(('html', {'lang': 'en' if language == 'en' else 'zh-Hans',
                                     'class': 'lang-' + language}), elements)
            switches = [attrs for tag, attrs in elements if tag == 'a' and attrs.get('class') == 'lang-btn']
            self.assertEqual([attrs['href'] for attrs in switches], [target])
            self.assertEqual(len(re.findall(r'<li><a href="topics/index[^"]*\.html#topic-[\w-]+">', page.body)), len(build.topic_tree()))
            self.assertIn('<span id="start-here"></span>', output)
            self.assertNotIn('class="home-start-link"', output)
            self.assertNotIn('{{', output)

    def test_language_switch_only_advertises_named_anchors_in_both_editions(self):
        editions = build.BY_SRC['00-foundations/deep-dives/pretraining-pipeline.md']
        for page in editions.values():
            build.build_page(page, [], self.nav['site']['repo'], self.known)
        for page in editions.values():
            switch = dict(Elements(build.reading_controls_html(page)).elements[0][1])
            shared = switch['data-shared-anchors'].split()
            self.assertIn('weather-pack', shared)
            self.assertNotIn('packing-padding', shared)
            self.assertNotIn('packing-is-more-than-reducing-padding', shared)
            self.assertFalse(any(anchor.startswith('_') for anchor in shared))

    def test_brand_matches_navigation_readmes_and_hero_assets(self):
        for language, name in [('en', 'WarmStart'), ('zh', 'WarmStart')]:
            self.assertEqual(self.nav['site']['title_' + language], name)
            self.assertEqual(self.home[language].title, name)
            self.assertEqual(readme_hero.BRAND[language], name)
            self.assertNotIn('Super Intelligence', self.home[language].src.read_text())
            hero = ElementTree.parse(build.ROOT / '.github/media' / f'hero.{language}.svg').getroot()
            self.assertIn(name, hero.attrib['aria-label'])
            self.assertIn(name, list(hero.itertext()))
            page = self.home[language]
            build.build_page(page, [], self.nav['site']['repo'], self.known)
            output = build.assemble(page, self.sections, self.nav, 'test',
                                    (build.SITE / 'template.html').read_text())
            metadata = [attrs for tag, attrs in Elements(output).elements if tag == 'meta']
            self.assertIn({'property': 'og:site_name', 'content': name}, metadata)
            self.assertNotIn('AGI Study Notes', output)
            self.assertNotIn('AGI 学习笔记', output)

    def test_rebrand_keeps_repository_and_public_url_identity(self):
        self.assertEqual(self.nav['site']['repo'], 'tianyi-zhang-02/cooking-agi')
        self.assertEqual(self.nav['site']['base_url'], '/cooking-agi')
        self.assertEqual(self.nav['site']['origin'], 'https://tianyi-zhang-02.github.io/cooking-agi')
        self.assertEqual(self.nav['redirects']['index.en.html'], 'index.html')
        for source, anchors in [
            ('README.md', ['si-study-notes', 'agi-study-notes']),
            ('README.en.md', ['si-study-notes', 'agi-study-notes']),
            ('README.zh.md', ['si-学习笔记', 'agi-学习笔记']),
        ]:
            content = (build.ROOT / source).read_text()
            for anchor in anchors:
                self.assertIn(f'<span id="{anchor}"></span>', content)

    def test_page_and_share_titles_use_one_site_name(self):
        for source in ['README.md', 'learn/README.md', '09-personal-agi/README.md']:
            for language, page in build.BY_SRC[source].items():
                with self.subTest(source=source, language=language):
                    name = self.nav['site']['title_' + language]
                    expected = name if page.kind == 'home' else f'{page.title} · {name}'
                    build.build_page(page, [], self.nav['site']['repo'], self.known)
                    output = build.assemble(page, self.sections, self.nav, 'test',
                                            (build.SITE / 'template.html').read_text())
                    self.assertEqual(re.search(r'<title>(.*?)</title>', output).group(1), expected)
                    elements = Elements(output).elements
                    self.assertIn(('meta', {'property': 'og:title', 'content': expected}), elements)
                    self.assertIn(('meta', {'name': 'twitter:title', 'content': expected}), elements)
                    self.assertIn(f'<span class="brand-full">{name}</span>', output)
                    self.assertIn(f'<span class="brand-short" aria-hidden="true">{name}</span>', output)

    def test_published_notes_do_not_use_legacy_brand_names(self):
        legacy = re.compile(r'\b(?:SI\s*(?:Study\s+Notes|学习笔记)|(?:AGI|AI)\s*(?:Study\s+Notes|学习笔记|大杂烩))', re.I)
        for page in self.pages:
            with self.subTest(source=page.src):
                self.assertIsNone(legacy.search(page.src.read_text()))

    def test_mobile_brand_keeps_the_full_accessible_name(self):
        styles = (build.SITE / 'static/mobile-reading.css').read_text()
        self.assertIn('.topbar-brand .brand-short { display: none; }', styles)
        self.assertIn('body .topbar-brand .brand-short { display: inline;', styles)
        self.assertIn('body .topbar-brand .brand-full { position: absolute;', styles)
        self.assertNotIn('body .topbar-brand span {', styles)

    def home_output(self, language):
        page = self.home[language]
        build.build_page(page, [], self.nav['site']['repo'], self.known)
        return page, build.assemble(page, self.sections, self.nav, 'test', (build.SITE / 'template.html').read_text())

    def test_home_cover_starts_one_way_and_names_the_language(self):
        # the plan's links open its first note inside the plan (?plan=core-75, study_plans.carry)
        expected = {'en': ('learn/start-small.html?plan=core-75', 'index.zh.html', 'topics/basics.html'),
                    'zh': ('learn/start-small.zh.html?plan=core-75', 'index.html?lang=en', 'topics/basics.zh.html')}
        for language, (first, other, topic) in expected.items():
            with self.subTest(language=language):
                page, output = self.home_output(language)
                self.assertEqual(build.page_nav_html(page), '')
                # the first screen starts the first plan; the plan's card (with the old start anchors) starts its first note
                actions = re.search(r'<nav class="shelf-actions".*?</nav>', output, re.S).group()
                self.assertEqual(re.findall(r'<a [^>]*href="([^"]+)"', actions)[0],
                                 'learn/plans/core-75' + ('.html' if language == 'en' else '.zh.html'))
                start = re.search(r'<article class="way way-plan"><span id="_1"></span><span id="home-start-title">'
                                  r'</span><span id="start-here"></span>.*?</article>', output, re.S).group()
                self.assertEqual(re.findall(r'<a class="home-button way-start" href="([^"]+)"', start), [first])
                # a returning reader's plan link starts at the same note until library.js knows the next one
                back = re.search(r'<div class="back-plan" data-study-plan="core-75">.*?</div></div>', output, re.S).group()
                self.assertEqual(re.findall(r'<a class="back-plan-next" href="([^"]+)" data-plan-go', back), [first])
                guide = build.BY_SRC["learn/start-small.md"][language]
                build.build_page(guide, [], self.nav['site']['repo'], self.known)
                self.assertNotIn('class="sec-line"', guide.body)
                self.assertEqual(build.toc_html(guide).count('class=has-line'), 6)
                links = [attrs for tag, attrs in Elements(guide.body).elements
                         if tag == 'a' and attrs.get('class') == 'home-start-link']
                self.assertEqual([item['href'] for item in links],
                                 [guide.rel(build.BY_SRC[note][language].url) for note in build.topics.DATA['start']])
                self.assertEqual([item['data-progress-id'] for item in links],
                                 [build.prep_progress.identifier(note) for note in build.topics.DATA['start']])
                self.assertIn(f'href="{topic}"', output)
                self.assertRegex(output, rf'class="lang-btn" href="{re.escape(other)}"')
                self.assertIn('id="shelf-resume" href="my-reading' + ('' if language == 'en' else '.zh') + '.html"', output)

    def test_home_navigation_stays_in_its_language(self):
        for language in ['en', 'zh']:
            page = build.BY_SRC['learn/README.md'][language]
            home = 'index.html?lang=en' if language == 'en' else 'index.zh.html'
            build.build_page(page, [], self.nav['site']['repo'], self.known)
            output = build.assemble(page, self.sections, self.nav, 'test', (build.SITE / 'template.html').read_text())
            self.assertIn(f'class="topbar-brand" href="../{home}"', output)
            self.assertEqual(build.page_category(self.home[language]), 'home')

    def test_home_hides_repository_only_links_but_keeps_them_in_readmes(self):
        for language in ['en', 'zh']:
            page = self.home[language]
            source = page.src.read_text()
            repository_block = re.search(
                r'<!-- repository-only -->(.*?)<!-- /repository-only -->',
                source, re.S).group(1)
            self.assertIn(f'.github/media/hero.{language}.svg', repository_block)
            self.assertIn('https://tianyi-zhang-02.github.io/cooking-agi/', repository_block)
            build.build_page(page, [], self.nav['site']['repo'], self.known)
            self.assertNotIn('repository-only', page.body)
            self.assertNotIn('.github/media/', page.body)
            self.assertNotIn('static/readme-', page.body)  # the cards are for GitHub; the site has the real pages
            intro = re.search(r'<nav class="shelf-actions".*?</nav>', page.body, re.S).group()
            self.assertEqual(intro.count('<a '), 2)
            self.assertNotIn('href="https://', intro)
            self.assertIn('Bilingual' if language == 'en' else '中英双语', repository_block)
            # feedback, running locally, why and the changelog stay on GitHub only; the contributor card is gone
            for marker in ('Feedback and fixes', '反馈与修改', 'python3 site/build.py', 'Changelog', '更新记录</h2>'):
                self.assertNotIn(marker, page.body)
            self.assertIn('## ' + ('Feedback and fixes' if language == 'en' else '反馈与修改'), source)
            self.assertNotIn('readme-people', source)
            self.assertNotIn('#contributors', source)

    def test_home_update_shortcut_and_github_destinations(self):
        for language in ['en', 'zh']:
            page, output = self.home_output(language)
            # the heading links to itself; Watch project and Follow author sit in the footer with the site links
            self.assertEqual(output.count('href="#recently-updated"'), 1)
            foot = re.search(r'<footer class="home-foot"><nav.*?</nav>', output, re.S).group()
            links = [attrs['href'] for tag, attrs in Elements(foot).elements if tag == 'a']
            repo = 'https://github.com/' + self.nav['site']['repo']
            author = build.home_data()['updates']['author_profile']
            self.assertEqual(links[-3:], [repo, author, repo])     # Watch project, Follow author, the Star link
            self.assertIn('id="recently-updated"', output)
            self.assertIn(author, page.src.read_text())
            self.assertIn('**Watch**', page.src.read_text())
            rows = re.findall(r'<a class="home-update-link".*?</a>', output, re.S)
            self.assertEqual(len(rows), min(4, len(build.home_data()['updates']['item'])))
            for row in rows:
                self.assertIn('<time datetime=', row)

    def test_home_blocks_come_from_home_toml_and_the_navigation(self):
        data = build.home_data()
        for language in ['en', 'zh']:
            with self.subTest(language=language):
                page = self.home[language]
                build.build_page(page, [], self.nav['site']['repo'], self.known)
                heads = [html.unescape(re.sub(r'<[^>]+>', '', heading)) for heading in
                         re.findall(r'<h2 id="[^"]+">(.*?)</h2>', page.body)]
                # a returning reader's progress card and reading lists, a first visit's card and three ways, then every
                # topic, a returning reader's other ways in and the latest changes (each first screen hides the other's)
                back, ways = data['back'], data['ways']
                expected = [back['progress_' + language], back['reading_' + language], data['example']['label_' + language],
                            ways['title_' + language], ways['topics_' + language], ways['strip_' + language], data['updates'][language]]
                self.assertEqual(heads, expected)
                self.assertEqual(page.body.count('class="home-hero home-first"'), 1)
                self.assertEqual(page.body.count('class="home-ways home-first"'), 1)
                self.assertEqual(page.body.count('class="home-back home-returning"'), 1)
                self.assertNotIn('class="bookplate"', page.body)
                self.assertNotIn('route-choices', page.body)   # no tabs: every path is visible
                self.assertNotIn('<details class="shelf-group"', page.body)   # no folded topics
                self.assertEqual([route['id'] for route in data['routes']],
                                 ['prepare-mle', 'prepare-llm', 'prepare-serving', 'start-here'])
                for route in data['routes']:
                    guide = build.BY_SRC[route['guide']][language]
                    if route['id'] == 'start-here':     # Starting out opens Core 75; its anchor sits on the plan's card
                        self.assertIn('<span id="start-here"></span>', page.body)
                        continue
                    self.assertRegex(page.body, rf'<span id="{route["id"]}"></span><a href="{re.escape(guide.url)}"><span class="guide-art">'
                                                rf'.*?<span class="guide-name">{re.escape(html.escape(route[language]))}</span>')
                    self.assertNotIn('steps', route)
                self.assertNotIn('class="home-demo"', page.body)       # the first calculation is the card beside the title
                self.assertEqual(page.body.count('id="first-calculation"'), 1)
                for topic in build.topic_tree():
                    self.assertIn(f'<span class="topic-name">{html.escape(topic["short_" + language])}</span>'
                                  f'<span class="topic-count">{topic["count"]}</span>', page.body)
                self.assertEqual(page.body.count('href="#recently-updated"'), 1)
                self.assertNotIn('interview-coach" aria', page.body)
                # each topic opens the All notes list on that topic
                paths = re.findall(r'<li><a href="(topics/[^"]+)"><span class="topic-tile">', page.body)
                suffix = '.html' if language == 'en' else '.zh.html'
                self.assertEqual(paths, ['topics/index' + suffix + '#topic-' + topic for group in data['shelf'] for topic in group['topics']])
                self.assertEqual(len(set(paths)), len(build.topic_tree()))
                items = data['updates']['item']
                self.assertEqual([item['date'] for item in items], sorted((item['date'] for item in items), reverse=True))
                # GitHub keeps the routes table and the contribution details
                source = page.src.read_text()
                table = re.search(r'^\| .+ \|\n\| --- \| --- \|\n((?:\|.+\|\n)+)', source, re.M).group(1)
                self.assertEqual(len(table.strip().splitlines()), 5)
                self.assertIn('learn/plans/core-75', table.strip().splitlines()[0])
                self.assertIn('CODEOWNER', source)

    def test_links_to_sections_that_moved_to_github_go_there(self):
        page = build.BY_SRC['community/README.md']['zh']
        linked = build.rewrite_links('<a href="../README.zh.md#contributors">x</a>', page, self.nav['site']['repo'], self.known)
        self.assertIn('href="https://github.com/tianyi-zhang-02/cooking-agi/blob/main/README.zh.md#contributors"', linked)
        self.assertNotIn('index.zh.html#contributors', linked)
        for language in ['en', 'zh']:   # old links from elsewhere still land on the home footer
            home = self.home[language]
            build.build_page(home, [], self.nav['site']['repo'], self.known)
            ids = {attrs['id'] for tag, attrs in Elements(home.body).elements if 'id' in attrs}
            self.assertTrue(set(build.HOME_LEGACY_IDS) <= ids)

    def test_every_published_address_still_opens(self):
        # English owns the plain address and Chinese is X.zh.html; sources stay X.md (zh) and X.en.md (en)
        for language, suffix in [('zh', '.zh'), ('en', '')]:
            self.assertEqual(build.BY_SRC['14-production-ml-and-recs/ranking-system.md'][language].url,
                             f'14-production-ml-and-recs/ranking-system{suffix}.html')
            self.assertEqual(build.BY_SRC['learn/README.md'][language].url, f'learn/index{suffix}.html')
        for page in self.pages:
            if page.kind != 'home':
                self.assertTrue(page.url.endswith('.zh.html') == (page.lang == 'zh'), page.url)
                self.assertFalse(page.url.endswith('.en.html'), page.url)
        # every address the old scheme published is still a page or a redirect: X.html (Chinese
        # then) is now the English page, and X.en.html (English then) redirects to it
        redirects = build.redirect_map(self.nav, self.known)
        for page in self.pages:
            if page.kind == 'home':
                continue
            old = page.url.removesuffix('.zh.html') + '.html' if page.lang == 'zh' else page.url.removesuffix('.html') + '.en.html'
            self.assertTrue(old in self.known or redirects.get(old) == page.url, old)
        self.assertEqual(redirects['learn/index.en.html'], 'learn/index.html')
        # the removed areas' pages forward to the closest note; an old plain address goes to the
        # plain address, which follows the reader's saved choice, and an old English one to English
        self.assertEqual(self.nav['redirects']['interview/ai-roles-prep.html'], 'learn/index.html')
        self.assertEqual(self.nav['redirects']['interview/ai-roles-prep.en.html'], 'learn/index.html')
        self.assertFalse(any(target.partition('#')[0].endswith('.en.html') for target in self.nav['redirects'].values()))

    def test_old_addresses_redirect_to_the_right_edition(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(build, 'OUT', Path(folder)):
            count = build.write_redirects(self.nav, self.known)
            self.assertEqual(count, len(build.redirect_map(self.nav, self.known)))
            stub = lambda old: (Path(folder) / old).read_text()
            # an old English note: English for this visit, section kept, even in a browser that saved 中文
            note = stub('04-search/rag-evidence.en.html')
            self.assertIn('url=rag-evidence.html?lang=en"', note)
            self.assertRegex(note, r'<script src="\.\./static/moved\.js\?v=[0-9a-f]{12}" data-moved-to="rag-evidence\.html\?lang=en"></script>')
            self.assertNotIn('location.', note)        # no inline script: static/moved.js does the move
            self.assertIn('data-moved-to="index.html#contributors"', stub('contributors.html'))
            self.assertIn('url=index.html?lang=en"', stub('learn/index.en.html'))
            self.assertIn('url=index.html?lang=en"', stub('index.en.html'))
            # an old plain address that moved goes to the plain address, which follows a saved choice
            self.assertIn('url=../learn/index.html"', stub('interview/ai-roles-prep.html'))
            self.assertIn('url=../learn/index.html?lang=en"', stub('interview/ai-roles-prep.en.html'))
            self.assertIn('url=index.html#contributors"', stub('contributors.html'))
            self.assertIn('url=index.html?lang=en#contributors"', stub('contributors.en.html'))
            for page in self.pages:
                self.assertFalse((Path(folder) / page.url).exists(), page.url)   # stubs never replace a page
            # search engines are pointed at the page itself: its full public address, without ?lang=en or a section
            origin = self.nav['site']['origin']
            canonical = lambda old: re.search(r'<link rel="canonical" href="([^"]+)">', stub(old)).group(1)
            self.assertEqual(canonical('04-search/rag-evidence.en.html'), origin + '/04-search/rag-evidence.html')
            self.assertEqual(canonical('index.en.html'), origin + '/')
            self.assertEqual(canonical('learn/index.en.html'), origin + '/learn/index.html')
            self.assertEqual(canonical('contributors.en.html'), origin + '/')
            self.assertEqual(canonical('interview/ai-roles-prep.html'), origin + '/learn/index.html')
            by_url = {page.url: page for page in self.pages}
            for old, target in build.redirect_map(self.nav, self.known).items():
                self.assertEqual(canonical(old), build.page_addresses(by_url[target.partition('#')[0]], origin)[0], old)
        # a note with only a Chinese edition keeps its plain address too
        self.assertEqual(build.redirect_map({}, {'index.html', 'index.zh.html', 'a/b.zh.html'}),
                         {'index.en.html': 'index.html', 'a/b.html': 'a/b.zh.html'})
        with self.assertRaises(ValueError):
            build.redirect_map({'redirects': {'learn/index.html': 'index.html'}}, self.known)

    @unittest.skipUnless(shutil.which('node'), 'Node is required for the redirect script')
    def test_an_old_address_keeps_the_readers_query_and_section(self):
        """static/moved.js: the reader's query and #section come along, the target's own keys (?lang=en)
        and its own section win, and it never leaves the site."""
        site = 'https://example.org/cooking-agi/'
        cases = [('rag-evidence.html?lang=en', '04-search/rag-evidence.en.html?view=lab&step=2#s',
                  '04-search/rag-evidence.html?lang=en&view=lab&step=2#s'),
                 ('rag-evidence.html?lang=en', '04-search/rag-evidence.en.html?lang=zh', '04-search/rag-evidence.html?lang=en'),
                 ('index.html#contributors', 'contributors.html?from=share#old', 'index.html?from=share#contributors'),
                 ('../learn/index.html', 'interview/ai-roles-prep.html?lang=zh#x', 'learn/index.html?lang=zh#x'),
                 ('https://elsewhere.example/', 'index.en.html', None), ('//elsewhere.example/', 'index.en.html', None)]
        script = ("const {movedTo} = require(process.argv[1]); const site = process.argv[2];"
                  "process.stdout.write(JSON.stringify(JSON.parse(process.argv[3]).map(([target, old]) =>"
                  " movedTo(target, new URL(old, site).href))));")
        result = subprocess.run([shutil.which('node'), '-e', script, str(build.SITE / 'static/moved.js'), site,
                                 json.dumps([case[:2] for case in cases])], text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), [case[2] and site + case[2] for case in cases])

    def test_english_pages_name_their_chinese_edition_for_the_language_script(self):
        editions = build.BY_SRC['04-search/rag-evidence.md']
        for page in editions.values():
            build.build_page(page, [], self.nav['site']['repo'], self.known)
        outputs = {language: build.assemble(page, self.sections, self.nav, 'test', (build.SITE / 'template.html').read_text())
                   for language, page in editions.items()}
        scripts = {language: next(attrs for tag, attrs in Elements(output).elements
                                  if tag == 'script' and 'data-site-root' in attrs) for language, output in outputs.items()}
        self.assertEqual(scripts['en']['data-zh-edition'], '../04-search/rag-evidence.zh.html')
        chinese_only = scripts['en']['data-zh-anchors'].split()
        english_ids = {attrs['id'] for tag, attrs in Elements(outputs['en']).elements if 'id' in attrs}
        chinese_ids = {attrs['id'] for tag, attrs in Elements(editions['zh'].body).elements if 'id' in attrs}
        self.assertIn('3-5', chinese_only)   # a Chinese heading slug the English page does not have
        self.assertEqual(set(chinese_only), chinese_ids - english_ids)
        self.assertNotIn('data-zh-edition', outputs['zh'])   # a .zh.html page never moves
        self.assertNotIn('data-zh-anchors', outputs['zh'])
        page, output = self.home_output('en')
        home = next(attrs for tag, attrs in Elements(output).elements if tag == 'script' and 'data-site-root' in attrs)
        self.assertEqual(home['data-zh-edition'], 'index.zh.html')

    def test_links_from_chinese_pages_into_english_are_explicit(self):
        page = build.BY_SRC['04-search/rag-evidence.md']['zh']
        repo = self.nav['site']['repo']
        self.assertEqual(build.rewrite_links('<a href="rag-evidence.en.md#x">EN</a>', page, repo, self.known),
                         '<a href="rag-evidence.html?lang=en#x">EN</a>')
        self.assertEqual(build.rewrite_links('<a href="index.md">目录</a>', page, repo, self.known),
                         '<a href="index.zh.html">目录</a>')
        english = build.BY_SRC['04-search/rag-evidence.md']['en']
        self.assertEqual(build.rewrite_links('<a href="index.md">Index</a> <a href="../learn/">Learn</a>', english, repo, self.known),
                         '<a href="index.html">Index</a> <a href="../learn/index.html">Learn</a>')
        switch = dict(Elements(build.reading_controls_html(page)).elements[0][1])
        self.assertEqual(switch['href'], '../04-search/rag-evidence.html?lang=en')
        switch = dict(Elements(build.reading_controls_html(english)).elements[0][1])
        self.assertEqual(switch['href'], '../04-search/rag-evidence.zh.html')

    def test_question_bank_links_to_foundations_in_its_language(self):
        for language, suffix, label in [('zh', '.zh', '基础与原理'), ('en', '', 'Foundations')]:
            with self.subTest(language=language):
                page = build.BY_SRC['learn/self-check.md'][language]
                build.build_page(page, [], self.nav['site']['repo'], self.known)
                self.assertIn(f'<a href="index{suffix}.html">{label}</a>', page.body)

    def test_home_readmes_resolve_to_pages_not_github_sources(self):
        page = build.BY_SRC['learn/README.md']['en']
        for source, target in [('README.md', 'index.html?lang=en'), ('README.en.md', 'index.html?lang=en'),
                               ('README.zh.md', 'index.zh.html')]:
            markup = f'<a href="../{source}">Home</a>'
            self.assertEqual(build.rewrite_links(markup, page, self.nav['site']['repo'], self.known),
                             f'<a href="../{target}">Home</a>')

    def test_english_home_links_are_explicit_but_canonical_is_clean(self):
        for source in ['README.md', 'README.en.md']:
            page = self.home['zh']
            markup = f'<a href="{source}#start-here">English</a>'
            self.assertEqual(build.rewrite_links(markup, page, self.nav['site']['repo'], self.known),
                             '<a href="index.html?lang=en#start-here">English</a>')
        for page in [self.home['en'], self.home['zh'], build.BY_SRC['learn/README.md']['en']]:
            build.build_page(page, [], self.nav['site']['repo'], self.known)
            output = build.assemble(page, self.sections, self.nav, 'test',
                                    (build.SITE / 'template.html').read_text())
            for tag, attrs in Elements(output).elements:
                href = attrs.get('href', '')
                if tag == 'link' and attrs.get('rel') == 'canonical':
                    self.assertNotIn('?', href)
                target = urlsplit(urljoin('https://example.org/' + page.url, href))
                if tag == 'a' and not href.startswith('#') and target.netloc == 'example.org' and target.path == '/index.html':
                    self.assertIn('lang=en', target.query, href)

    def address(self, page):
        """What search engines should index: the page's own address, the site root for the English home."""
        return self.nav['site']['origin'] + '/' + ('' if page is self.home['en'] else page.url)

    def test_english_home_canonical_is_the_site_root(self):
        origin = self.nav['site']['origin']
        self.assertEqual(build.page_addresses(self.home['en'], origin)[0], origin + '/')
        self.assertEqual(build.page_addresses(self.home['zh'], origin)[0], origin + '/' + self.home['zh'].url)

    def test_search_engines_see_english_at_the_plain_address_and_chinese_at_zh_html(self):
        origin = self.nav['site']['origin']
        for source, english, chinese in [('README.md', '', 'index.zh.html'),
                                         ('learn/README.md', 'learn/index.html', 'learn/index.zh.html'),
                                         ('04-search/rag-evidence.md', '04-search/rag-evidence.html', '04-search/rag-evidence.zh.html'),
                                         ('learn/plans/core-75.md', 'learn/plans/core-75.html', 'learn/plans/core-75.zh.html')]:
            with self.subTest(source=source):
                editions = [('en', f'{origin}/{english}'), ('zh-Hans', f'{origin}/{chinese}'), ('x-default', f'{origin}/{english}')]
                self.assertEqual(build.page_addresses(build.BY_SRC[source]['en'], origin), (f'{origin}/{english}', editions))
                self.assertEqual(build.page_addresses(build.BY_SRC[source]['zh'], origin), (f'{origin}/{chinese}', editions))

    def test_top_bar_places_open_the_page_language_edition(self):
        for language, ending in (('en', r'(?<!\.zh)\.html'), ('zh', r'\.zh\.html')):
            page = build.BY_SRC['04-search/rag-evidence.md'][language]
            places = re.findall(r'href="([^"#?]+)', build.tabs_html(page) + build.reading_button_html(page))
            self.assertEqual([re.sub(r'^\.\./', '', href) for href in places],
                             [f'learn/plans/index{"" if language == "en" else ".zh"}.html',
                              f'topics/index{"" if language == "en" else ".zh"}.html',
                              f'learn/self-check{"" if language == "en" else ".zh"}.html',
                              f'my-reading{"" if language == "en" else ".zh"}.html'])
            for href in places:
                self.assertRegex(href, ending + '$')

    def test_every_pair_names_both_editions_with_english_as_default(self):
        origin, paired = self.nav['site']['origin'], 0
        for page in self.pages:
            with self.subTest(page=page.url):
                canonical, editions = build.page_addresses(page, origin)
                self.assertEqual(canonical, self.address(page))
                if page.sibling is None:
                    self.assertEqual(editions, [])
                    continue
                english, chinese = (page, page.sibling) if page.lang == 'en' else (page.sibling, page)
                self.assertEqual(editions, [('en', self.address(english)), ('zh-Hans', self.address(chinese)),
                                            ('x-default', self.address(english))])
                self.assertEqual(build.page_addresses(page.sibling, origin)[1], editions)   # reciprocal
                paired += 1
        self.assertGreater(paired, len(self.pages) // 2)

    def test_only_reciprocal_pairs_get_language_alternates(self):
        origin = self.nav['site']['origin']
        lone = copy.copy(build.BY_SRC['learn/README.md']['en'])
        lone.sibling = None
        self.assertEqual(build.page_addresses(lone, origin), (self.address(lone), []))
        one_way = copy.copy(build.BY_SRC['learn/README.md']['zh'])   # its sibling points back at the original
        self.assertEqual(build.page_addresses(one_way, origin), (self.address(one_way), []))

    def test_head_links_and_share_card_follow_the_page_language(self):
        origin = self.nav['site']['origin']
        for source in ['README.md', 'learn/README.md', '04-search/rag-evidence.md']:
            for language, page in build.BY_SRC[source].items():
                with self.subTest(source=source, language=language):
                    build.build_page(page, [], self.nav['site']['repo'], self.known)
                    output = build.assemble(page, self.sections, self.nav, 'test',
                                            (build.SITE / 'template.html').read_text())
                    elements = Elements(output[:output.index('</head>')]).elements
                    links = [attrs for tag, attrs in elements if tag == 'link']
                    canonical, editions = build.page_addresses(page, origin)
                    self.assertEqual([attrs['href'] for attrs in links if attrs.get('rel') == 'canonical'], [canonical])
                    self.assertEqual([(attrs['hreflang'], attrs['href']) for attrs in links if attrs.get('rel') == 'alternate'],
                                     editions)
                    self.assertEqual(sorted(code for code, _ in editions), ['en', 'x-default', 'zh-Hans'])
                    meta = {attrs.get('property') or attrs.get('name'): attrs['content']
                            for tag, attrs in elements if tag == 'meta' and 'content' in attrs}
                    self.assertEqual(meta['og:url'], canonical)
                    self.assertEqual((meta['og:locale'], meta['og:locale:alternate']),
                                     ('zh_CN', 'en_US') if language == 'zh' else ('en_US', 'zh_CN'))
                    card = 'og.png' if language == 'zh' else 'og.en.png'
                    self.assertEqual(meta['og:image'], f'{origin}/static/{card}')
                    self.assertEqual(meta['twitter:image'], meta['og:image'])
                    self.assertNotIn('{{', output)

    def test_each_language_has_its_own_share_card(self):
        cards = {}
        for name in ('og.png', 'og.en.png'):
            data = (build.SITE / 'static' / name).read_bytes()
            self.assertEqual(data[:8], b'\x89PNG\r\n\x1a\n')
            self.assertEqual(struct.unpack('>II', data[16:24]), (1200, 630))   # what og:image:width/height say
            cards[name] = data
        self.assertNotEqual(cards['og.png'], cards['og.en.png'])
        generator = (build.SITE / 'og_card.py').read_text()
        self.assertIn('"og.en.png"', generator)

    def test_language_switch_line_in_a_source_is_not_shown(self):
        for page in build.BY_SRC['learn/ml-exercises/projects.md'].values():
            build.build_page(page, [], self.nav['site']['repo'], self.known)
            first = re.search(r'<p>(.*?)</p>', page.body, re.S).group(1)
            self.assertFalse('English' in first and '中文' in first, first)

    def test_github_source_fallback_keeps_section_and_line_anchors(self):
        page = build.BY_SRC['learn/README.md']['en']
        for source, target in [
            ('../CONTRIBUTING.md#english', 'blob/main/CONTRIBUTING.md#english'),
            ('../site/build.py#L1', 'blob/main/site/build.py#L1'),
            ('../templates/#readme', 'tree/main/templates#readme'),
        ]:
            output = build.rewrite_links(f'<a href="{source}">Read</a>', page,
                                         self.nav['site']['repo'], self.known)
            self.assertEqual(output,
                             f'<a href="https://github.com/{self.nav["site"]["repo"]}/{target}">Read</a>')

    def test_old_english_home_is_an_explicit_english_redirect(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(build, 'OUT', Path(folder)):
            build.write_redirects({'redirects': {'index.en.html': 'index.html'}}, self.known)
            output = (Path(folder) / 'index.en.html').read_text()
            self.assertIn('url=index.html?lang=en', output)
            # a target without a section: static/moved.js keeps the reader's #section (and query)
            self.assertIn('data-moved-to="index.html?lang=en"', output)
            self.assertIn('href="index.html?lang=en"', output)

    def test_redirect_to_a_home_section_keeps_language_and_drops_old_anchor(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(build, 'OUT', Path(folder)):
            build.write_redirects({'redirects': {
                'community/old.en.html': 'index.html#contributors',
                'community/old.html': 'index.zh.html#contributors',
            }}, self.known)
            english = (Path(folder) / 'community/old.en.html').read_text()
            chinese = (Path(folder) / 'community/old.html').read_text()
            self.assertIn('url=../index.html?lang=en#contributors', english)
            self.assertIn('url=../index.zh.html#contributors', chinese)
            # the target names its section, which static/moved.js keeps over the old page's anchor
            self.assertIn('data-moved-to="../index.html?lang=en#contributors"', english)
            self.assertIn('data-moved-to="../index.zh.html#contributors"', chinese)
            for output in (english, chinese):
                self.assertNotIn('location.', output)
            with self.assertRaises(ValueError):
                build.write_redirects({'redirects': {'old.html': 'missing.html#contributors'}}, self.known)

    def test_readme_parity_checks_actual_bilingual_content(self):
        english = (build.ROOT / 'README.md').read_text()
        chinese = (build.ROOT / 'README.zh.md').read_text()
        self.assertEqual(paritycheck.shape(english), paritycheck.shape(chinese))
        self.assertGreater(paritycheck.shape(chinese)['h2'], 3)
        self.assertIn('main README', (build.ROOT / 'README.en.md').read_text())

    def test_readmes_link_the_plain_english_and_marked_chinese_addresses(self):
        site = 'https://tianyi-zhang-02.github.io/cooking-agi/'
        for filename in ['README.md', 'README.zh.md', 'README.en.md', 'LICENSE.md']:
            self.assertNotIn('.en.html', (build.ROOT / filename).read_text(), filename)
        # a link that names a language opens that language, even in a browser that saved the other one
        for filename in ['README.md', 'README.zh.md']:
            self.assertIn(f'<a href="{site}?lang=en">Read in English →</a>', (build.ROOT / filename).read_text())
        chinese = re.findall(re.escape(site) + r'([\w./-]+\.html)', (build.ROOT / 'README.zh.md').read_text())
        self.assertGreater(len(chinese), 20)
        self.assertTrue(all(path.endswith('.zh.html') for path in chinese), chinese)
        self.assertIn(f'[Read the notes]({site})', (build.ROOT / 'README.en.md').read_text())

    def test_readmes_offer_the_same_routes(self):
        routes = {}
        site = 'https://tianyi-zhang-02.github.io/cooking-agi/'
        for language, filename in [('en', 'README.md'), ('zh', 'README.zh.md')]:
            text = (build.ROOT / filename).read_text()
            route_section = re.split(r'(?m)^## ', text)[1]
            suffix = '.html' if language == 'en' else '.zh.html'
            entry_links = re.findall(r'\]\(([^)]+)\)', route_section)
            self.assertEqual(set(entry_links), {site + path + suffix + fragment for path, fragment in [
                ('learn/plans/core-75', ''), ('learn/plans/index', ''),
                ('learn/start-small', ''), ('learn/self-check', ''), ('topics/transformer', ''),
                ('learn/index', '#tracks'), ('learn/technology-timeline', '')]})
            online = [target.removeprefix(site) for target in re.findall(r'\]\(([^)]+)\)', text)
                      if target.startswith(site)]
            for destination in online:
                self.assertIn(destination.split('#')[0], self.known, destination)
            local = {target.split('#')[0] for target in re.findall(r'\]\(([^)]+)\)', text)
                     if not target.startswith(('https:', 'http:', '#'))}
            for target in local:
                self.assertTrue((build.ROOT / target).is_file(), target)
            site_routes = {target.replace('.zh.html', '.html') for target in online}
            self.assertIn('learn/coverage.html', site_routes)
            source_links = {target.replace('.en.md', '.md') for target in local
                            if target not in {'README.md', 'README.zh.md'}}
            routes[language] = site_routes, source_links
        self.assertEqual(routes['en'], routes['zh'])

    def test_readme_site_links_resolve_to_each_language(self):
        for language in ['en', 'zh']:
            page = self.home[language]
            build.build_page(page, [], self.nav['site']['repo'], self.known)
            links = {attrs['href'] for tag, attrs in Elements(page.body).elements
                     if tag == 'a' and 'href' in attrs}
            suffix = '.html' if language == 'en' else '.zh.html'
            output = build.assemble(page, self.sections, self.nav, 'test', (build.SITE / 'template.html').read_text())
            links |= {attrs['href'] for tag, attrs in Elements(output).elements if tag == 'a' and 'href' in attrs}
            # the track map left the top bar on 2026-12-02 (topics, core notes first, are the reading order)
            self.assertIn(f'learn/self-check{suffix}', links)
            self.assertFalse(any(target.startswith(('interview/', 'practice/')) for target in links))
            self.assertIn('learn/coverage' + suffix, links)
            self.assertFalse(any('quant/' in target or 'discussions/' in target or 'career/' in target
                                 for target in links))

    def test_coverage_summary_does_not_claim_global_completion(self):
        for filename, heading, status in [
            ('learn/coverage.md', '## 这轮先整理什么', '不代表全站已经核对完'),
            ('learn/coverage.en.md', '## What this update focuses on', 'not a completed site-wide audit'),
        ]:
            text = (build.ROOT / filename).read_text()
            self.assertIn(heading, text)
            self.assertIn(status, text)
            self.assertIn('../README.zh.md', text)
            self.assertIn('../README.md', text)
            self.assertIn('{#current-update}', text)

    def test_old_chinese_home_anchors_remain_valid_on_the_default_home(self):
        _, output = self.home_output('en')
        anchors = {attrs['id'] for tag, attrs in Elements(output).elements if 'id' in attrs}
        self.assertTrue({f'_{number}' for number in range(1, 6)} <= anchors)
        for anchor in ('start-here', 'whats-inside', 'home-study-route', 'how-the-notes-are-written', 'interview-coach'):
            self.assertIn(anchor, anchors)

    def test_new_home_details_do_not_shift_legacy_chinese_anchors(self):
        page, output = self.home_output('zh')
        ids = [attrs['id'] for tag, attrs in Elements(output).elements if 'id' in attrs]
        self.assertLess(ids.index('_1'), ids.index('start-here'))     # 从哪开始: now the three ways on the cover
        self.assertLess(ids.index('_2'), ids.index('whats-inside'))   # 内容一览: now the four doors
        self.assertEqual(page.toc, [])   # a short page of cards: no "on this page" list

    def test_no_first_visit_popup_and_the_language_script_loads_first(self):
        template = (build.SITE / 'template.html').read_text()
        # the home cover names the language in place; nothing pops up on any page
        self.assertNotIn('language-guide', template)
        self.assertIn('data-site-root="{{prefix}}"', template)
        self.assertIn('static/language.css', template)
        self.assertLess(template.index('static/language.js'), template.index('static/style.css'))

    @unittest.skipUnless(shutil.which('node'), 'Node is required for browser behavior tests')
    def test_language_preferences_behavior(self):
        result = subprocess.run([shutil.which('node'), str(build.SITE / 'tests/language-behavior.cjs')],
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
