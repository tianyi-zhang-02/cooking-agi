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
        self.assertEqual(self.home['en'].title, 'Cooking AGI')
        self.assertEqual(self.home['zh'].src, build.ROOT / 'README.zh.md')
        self.assertEqual(self.home['zh'].url, 'index.zh.html')
        self.assertEqual(self.home['zh'].title, 'AGI 大锅烩')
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
            self.assertEqual(len(re.findall(r'<li><a href="topics/[^"]+\.html">', page.body)), len(build.topic_tree()))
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
        for language, name in [('en', 'Cooking AGI'), ('zh', 'AGI 大锅烩')]:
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
                    self.assertIn('<span class="brand-short" aria-hidden="true">AGI</span>', output)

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
        expected = {'en': ('learn/start-small.en.html', 'index.zh.html', 'topics/basics.en.html'),
                    'zh': ('learn/start-small.html', 'index.html?lang=en', 'topics/basics.html')}
        for language, (first, other, topic) in expected.items():
            with self.subTest(language=language):
                page, output = self.home_output(language)
                self.assertEqual(build.page_nav_html(page), '')
                start = re.search(r'<li><span id="_1"></span><span id="home-start-title"></span><span id="start-here"></span>.*?</li>',
                                  output, re.S).group()
                self.assertEqual(re.findall(r'<a [^>]*href="([^"]+)"', start), [first])
                self.assertIn('id="home-start-title"', start)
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
                self.assertIn('id="shelf-resume" href="my-reading' + ('.en' if language == 'en' else '') + '.html"', output)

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
            self.assertEqual(intro.count('<a '), 3)
            self.assertNotIn('href="https://', intro)
            self.assertIn('Bilingual' if language == 'en' else '中英双语', repository_block)
            # contributors, joining, running locally, why and the changelog stay on GitHub only
            for marker in ('Contributors and reviewers', '贡献者与审稿人', 'python3 site/build.py', 'Changelog', '更新记录</h2>'):
                self.assertNotIn(marker, page.body)
            self.assertIn('## ' + ('Contributors and reviewers' if language == 'en' else '贡献者与审稿人'), source)

    def test_home_update_shortcut_and_github_destinations(self):
        for language in ['en', 'zh']:
            page, output = self.home_output(language)
            tools = re.search(r'<nav class="home-tools".*?</nav>', output, re.S).group()
            links = [attrs['href'] for tag, attrs in Elements(tools).elements if tag == 'a']
            repo = 'https://github.com/' + self.nav['site']['repo']
            author = build.home_data()['updates']['author_profile']
            self.assertEqual(links, ['#recently-updated', repo, author])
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
                # one kind of row from top to bottom: study paths, saved notes, topics, examples, updates
                expected = (['学习路线', '收藏', '全部专题', '动手试试'] if language == 'zh'
                            else ['Study paths', 'Saved', 'All topics', 'Worked examples'])
                expected.append(data['updates'][language])
                self.assertEqual(heads, expected)
                self.assertNotIn('class="bookplate"', page.body)
                self.assertNotIn('route-choices', page.body)   # no tabs: every path is visible
                self.assertNotIn('<details class="shelf-group"', page.body)   # no folded topics
                self.assertEqual([route['id'] for route in data['routes']],
                                 ['prepare-mle', 'prepare-llm', 'prepare-serving', 'start-here'])
                for route in data['routes']:
                    guide = build.BY_SRC[route['guide']][language]
                    self.assertIn(f'<span id="{route["id"]}"></span><a href="{guide.url}"><span class="row-name">'
                                  f'{html.escape(route[language])}</span><span class="row-line">'
                                  f'{html.escape(route["line_" + language])}</span>', page.body)
                    self.assertNotIn('steps', route)
                demos = re.findall(r'<details class="home-demo"><summary>(.*?)</summary>', page.body)
                self.assertEqual(demos, [data['example'][language]])   # the KV teaser lives in its own note
                for topic in build.topic_tree():
                    count = topic['count']
                    meta = f'{count} 篇' if language == 'zh' else f'{count} note' + ('' if count == 1 else 's')
                    self.assertIn(f'<span class="row-line">{html.escape(topic["summary_" + language])}</span>'
                                  f'<span class="row-meta">{meta}</span>', page.body)
                self.assertEqual(page.body.count('href="#recently-updated"'), 1)
                self.assertNotIn('interview-coach" aria', page.body)
                paths = re.findall(r'<li><a href="(topics/[^"]+\.html)">', page.body)
                suffix = '.en.html' if language == 'en' else '.html'
                self.assertEqual(paths, ['topics/' + topic + suffix for group in data['shelf'] for topic in group['topics']])
                self.assertEqual(len(set(paths)), len(build.topic_tree()))
                items = data['updates']['item']
                self.assertEqual([item['date'] for item in items], sorted((item['date'] for item in items), reverse=True))
                # GitHub keeps the routes table and the contribution details
                source = page.src.read_text()
                table = re.search(r'^\| .+ \|\n\| --- \| --- \|\n((?:\|.+\|\n)+)', source, re.M).group(1)
                self.assertEqual(len(table.strip().splitlines()), 4)
                self.assertIn('CODEOWNER', source)

    def test_links_to_sections_that_moved_to_github_go_there(self):
        page = build.BY_SRC['community/README.md']['zh']
        build.build_page(page, [], self.nav['site']['repo'], self.known)
        self.assertIn('href="https://github.com/tianyi-zhang-02/cooking-agi/blob/main/README.zh.md#contributors"', page.body)
        self.assertNotIn('index.zh.html#contributors', page.body)
        for language in ['en', 'zh']:   # old links from elsewhere still land on the home footer
            home = self.home[language]
            build.build_page(home, [], self.nav['site']['repo'], self.known)
            ids = {attrs['id'] for tag, attrs in Elements(home.body).elements if 'id' in attrs}
            self.assertTrue(set(build.HOME_LEGACY_IDS) <= ids)

    def test_existing_articles_keep_their_urls(self):
        for language, suffix in [('zh', ''), ('en', '.en')]:
            self.assertEqual(build.BY_SRC['14-production-ml-and-recs/ranking-system.md'][language].url,
                             f'14-production-ml-and-recs/ranking-system{suffix}.html')
            # the removed areas' pages forward to the closest note
            self.assertEqual(self.nav['redirects'][f'interview/ai-roles-prep{suffix}.html'], f'learn/index{suffix}.html')
            self.assertEqual(build.BY_SRC['learn/README.md'][language].url, f'learn/index{suffix}.html')

    def test_question_bank_links_to_foundations_in_its_language(self):
        for language, suffix, label in [('zh', '', '基础与原理'), ('en', '.en', 'Foundations')]:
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
            self.assertIn('location.hash', output)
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
            for output in (english, chinese):
                self.assertNotIn('location.hash', output)
            with self.assertRaises(ValueError):
                build.write_redirects({'redirects': {'old.html': 'missing.html#contributors'}}, self.known)

    def test_readme_parity_checks_actual_bilingual_content(self):
        english = (build.ROOT / 'README.md').read_text()
        chinese = (build.ROOT / 'README.zh.md').read_text()
        self.assertEqual(paritycheck.shape(english), paritycheck.shape(chinese))
        self.assertGreater(paritycheck.shape(chinese)['h2'], 3)
        self.assertIn('main README', (build.ROOT / 'README.en.md').read_text())

    def test_readmes_offer_the_same_routes(self):
        routes = {}
        site = 'https://tianyi-zhang-02.github.io/cooking-agi/'
        for language, filename in [('en', 'README.md'), ('zh', 'README.zh.md')]:
            text = (build.ROOT / filename).read_text()
            route_section = re.split(r'(?m)^## ', text)[1]
            suffix = '.en.html' if language == 'en' else '.html'
            entry_links = re.findall(r'\]\(([^)]+)\)', route_section)
            self.assertEqual(set(entry_links), {site + path + suffix + fragment for path, fragment in [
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
            site_routes = {target.replace('.en.html', '.html') for target in online}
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
            suffix = '.en.html' if language == 'en' else '.html'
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
