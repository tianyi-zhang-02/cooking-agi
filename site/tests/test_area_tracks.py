"""Interview prep and Engineering practice as tracks of stops, and the question bank by track."""
from collections import Counter
from html.parser import HTMLParser
import os
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import agent_api
import build
import curriculum


class Elements(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.elements = []
        self.feed(text)

    def handle_starttag(self, tag, attributes):
        self.elements.append((tag, dict(attributes)))


class AreaTrackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_nav = build.NAV.copy()
        cls.old_catalog = build.BY_SRC.copy()
        cls.navigation = build.load_nav()
        build.BY_SRC.clear()
        cls.pages, cls.sections = build.discover(cls.navigation)
        cls.catalog = build.BY_SRC.copy()
        cls.known = {page.url for page in cls.pages}
        cls.groups = {group['id']: group for group in cls.navigation['group']}
        cls.group_of = {pair['zh'].src.relative_to(build.ROOT).as_posix(): section['group']
                        for section in cls.sections for pair in section['pages']}

    @classmethod
    def tearDownClass(cls):
        build.NAV.clear()
        build.NAV.update(cls.old_nav)
        build.BY_SRC.clear()
        build.BY_SRC.update(cls.old_catalog)

    def render(self, page, markup):
        return build.rewrite_links(markup, page, self.navigation['site']['repo'], self.known)

    def test_each_area_track_is_one_sidebar_group_in_stop_order(self):
        areas = {'interview': 4, 'practice': 10}
        for area, count in areas.items():
            tracks = [zone for zone in self.navigation['zone'] if curriculum.zone_category(zone) == area]
            self.assertEqual(len(tracks), count)
            for zone in tracks:
                notes = [stop['note'] for stop in zone['stops']]
                groups = {self.group_of[note] for note in notes}
                with self.subTest(track=zone['id']):
                    self.assertEqual(len(groups), 1)
                    group = groups.pop()
                    self.assertEqual(self.groups[group]['category'], area)
                    sidebar = [pair['zh'].src.relative_to(build.ROOT).as_posix()
                               for section in self.sections if section['group'] == group for pair in section['pages']]
                    self.assertEqual(notes, [note for note in sidebar if note in notes])
                    self.assertTrue(all(stop['zh'] and stop['en'] for stop in zone['stops']))
        self.assertEqual({zone.get('part') for zone in self.navigation['zone'] if curriculum.zone_category(zone) == 'practice'},
                         {'projects', 'systems'})

    def test_the_home_page_route_still_takes_six_foundations_tracks(self):
        self.assertEqual(len(curriculum.tracks(self.navigation)), 7)
        for language in ('zh', 'en'):
            steps = build.study_route_steps(language)
            self.assertEqual(len(steps), 6)
            self.assertTrue(steps[0][0].startswith('00-foundations/from-linear-to-neural'))

    def test_interview_map_shows_its_rounds_and_the_system_design_track_it_borrows(self):
        for language in ('zh', 'en'):
            page = self.catalog['interview/README.md'][language]
            markup = curriculum.track_map(page, self.navigation, self.catalog, 'interview')
            ids = re.findall(r'<section class="track" id="track-([a-z-]+)"', markup)
            self.assertEqual(ids, ['concepts', 'ml-coding', 'algorithms', 'code-reading', 'system-design'])
            rendered = self.render(page, markup)
            self.assertNotIn('.md"', rendered)
            self.assertIn('在工程实践里' if language == 'zh' else 'in Engineering practice', markup)
            practice = self.catalog['practice/README.md'][language].url
            self.assertIn(os.path.relpath(practice, Path(page.url).parent) + '#track-system-design', rendered)
            # a track's name links to its overview when it has one
            self.assertIn(os.path.basename(self.catalog['interview/leetcode.md'][language].url), rendered)

    def test_practice_map_has_two_sets_and_every_stop_links_in_order(self):
        expected = {'projects': ['recsys', 'rag', 'posttraining', 'web'],
                    'systems': ['ml-system', 'production-ml', 'ai-infra', 'llm-runtime', 'source-reading', 'system-design']}
        for language in ('zh', 'en'):
            page = self.catalog['practice/README.md'][language]
            for part, ids in expected.items():
                markup = curriculum.track_map(page, self.navigation, self.catalog, 'practice', part)
                self.assertEqual(re.findall(r'<section class="track" id="track-([a-z-]+)"', markup), ids)
                rendered = self.render(page, markup)
                links = [attrs['href'] for tag, attrs in Elements(rendered).elements if tag == 'a']
                for href in links:
                    target = os.path.normpath(str(Path(page.url).parent / href.partition('#')[0]))
                    self.assertIn(target, self.known)
                    self.assertEqual(target.endswith('.en.html'), language == 'en')

    def test_track_context_points_back_to_the_area_the_track_lives_in(self):
        retrieval = self.catalog['practice/recommender-systems/02-candidate-retrieval.md']['en']
        line = curriculum.track_context(retrieval, self.navigation, self.catalog)
        self.assertIn('practice/index.en.html#track-recsys">Inside recommender systems</a> · stop 4 of 10', line)
        self.assertIn('03-ranking-and-diversity.en.html">Ranking</a>', line)
        reading = self.catalog['interview/system-design.md']['zh']
        line = curriculum.track_context(reading, self.navigation, self.catalog)
        self.assertIn('../practice/index.html#track-system-design', line)
        self.assertIn('第 5 站，共 5 站', line)
        bank = curriculum.track_context(self.catalog['interview/questions.md']['en'], self.navigation, self.catalog)
        self.assertIn('interview/index.en.html#track-concepts">Concept questions</a> · stop 5 of 5', bank)

    def test_both_area_homes_use_the_wide_layout_and_keep_old_anchors(self):
        anchors = {
            'interview/README.md': ['review', 'plan', '_2', 'prep-routes', 'ml', 'python', '_1'],
            'interview/README.en.md': ['code-exercises-turn-understanding-into-practice', 'review', 'plan',
                                       'how-to-review', 'prep-routes', 'ml-questions-implementations', 'python-algorithms', 'system-design'],
            'practice/README.md': ['_1', '_2', '_3', '_4', '_5', 'rag', 'system-design'],
            'practice/README.en.md': ['industry-practice', 'beyond-the-architecture-diagram', 'want-to-try-a-design-yourself',
                                      'start-with-recommendation-systems', 'recommendation-follow-one-feed-refresh',
                                      'rag-from-finding-documents-to-answering-correctly', 'post-training-check-what-the-model-is-learning',
                                      'system-design', 'pick-a-question', 'run-the-small-examples', 'join-us'],
        }
        for source, names in anchors.items():
            text = (build.ROOT / source).read_text()
            body, _ = build.render_markdown(re.sub(r"^# .+$", "", text, count=1, flags=re.M))   # the build renders the title apart
            ids = [attrs['id'] for _, attrs in Elements(body).elements if 'id' in attrs]
            with self.subTest(source=source):
                self.assertEqual(len(ids), len(set(ids)))
                for name in names:
                    self.assertIn(name, ids)
                self.assertIn('data-area-home', text)
                self.assertNotRegex(text, r'<small>[A-Z0-9 /]{4,}</small>')
        for chapter in ('interview/README', 'practice/README'):
            zh, en = [re.findall(r'\{#([^}]+)\}', (build.ROOT / f'{chapter}{suffix}.md').read_text()) for suffix in ('', '.en')]
            self.assertEqual(zh, en)


class QuestionBankTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_nav = build.NAV.copy()
        cls.old_catalog = build.BY_SRC.copy()
        cls.navigation = build.load_nav()
        build.BY_SRC.clear()
        cls.pages, cls.sections = build.discover(cls.navigation)
        cls.known = {page.url for page in cls.pages}
        build.bank_buckets.__dict__.pop('cache', None)

    @classmethod
    def tearDownClass(cls):
        build.NAV.clear()
        build.NAV.update(cls.old_nav)
        build.BY_SRC.clear()
        build.BY_SRC.update(cls.old_catalog)
        build.bank_buckets.__dict__.pop('cache', None)

    def test_both_languages_hold_the_same_questions_in_the_same_tracks(self):
        counts = {}
        for language in ('zh', 'en'):
            buckets = build.bank_buckets(language)
            self.assertEqual([b['id'] for b in buckets],
                             [z['id'] for z in self.navigation['zone'] if curriculum.zone_category(z) == 'learn'] + ['interview'])
            counts[language] = [(b['id'], len(b['rows']), sum(1 for r in b['rows'] if r['answer'])) for b in buckets]
            notes = [r['note'] for b in buckets for r in b['rows']]
            self.assertNotIn(build.QUESTION_BANK, notes)
        self.assertEqual(counts['zh'], counts['en'])
        total = sum(n for _, n, _ in counts['en'])
        self.assertGreater(total, 300)

    def test_every_question_a_note_holds_lands_in_the_bank_once(self):
        buckets = build.bank_buckets('en')
        rows = Counter((r['note'], r['q']) for b in buckets for r in b['rows'])
        self.assertTrue(all(count == 1 for count in rows.values()))
        for note in {note for note, _ in rows}:
            source = build.ROOT / note.replace('.md', '.en.md')
            held = [q for kind, _, _, q, _ in agent_api.questions(source.read_text()) if kind != 'concept']
            self.assertEqual(sorted(held), sorted(q for n, q in rows if n == note))

    def test_extraction_agrees_across_languages_note_by_note(self):
        for section in self.sections:
            for pair in section['pages']:
                if not pair['en']:
                    continue
                kinds = [Counter(kind for kind, *_ in agent_api.questions(pair[language].src.read_text()))
                         for language in ('zh', 'en')]
                with self.subTest(note=pair['zh'].src.relative_to(build.ROOT).as_posix()):
                    self.assertEqual((kinds[0]['interview'], kinds[0]['self-check']),
                                     (kinds[1]['interview'], kinds[1]['self-check']))

    def test_the_page_lists_each_track_with_answers_in_place_and_links_in_its_language(self):
        for language, suffix in (('zh', ''), ('en', '.en')):
            page = build.BY_SRC['interview/questions.md'][language]
            build.build_page(page, [], self.navigation['site']['repo'], self.known)
            buckets = [b for b in build.bank_buckets(language) if b['rows']]
            self.assertEqual(page.body.count('<details class="qa"'), sum(1 for b in buckets for r in b['rows'] if r['answer']))
            for bucket in buckets:
                self.assertIn(f'id="q-{bucket["id"]}"', page.body)
            self.assertIn('data-qbank-tools hidden', page.body)
            self.assertEqual(page.body.count('data-qb-show='), 3)
            links = [attrs.get('href', '') for tag, attrs in Elements(page.body).elements if tag == 'a']
            notes = [href for href in links if href.startswith('../') and '.html' in href]
            self.assertTrue(notes)
            for href in notes:
                target = os.path.normpath(str(Path(page.url).parent / href.partition('#')[0]))
                self.assertIn(target, self.known)
            self.assertNotIn('.md"', page.body)
            self.assertNotRegex(page.body, r'github\.com/[^"]*\.html')   # widget links are source paths the build can map
            # empty tracks are named in the index, not given an empty section
            self.assertIn('还没有题' if language == 'zh' else 'none yet', page.body)
            self.assertNotIn('id="q-check"', page.body)

    def test_the_interview_home_summarises_the_bank_and_can_draw_one(self):
        for language in ('zh', 'en'):
            page = build.BY_SRC['interview/README.md'][language]
            markup = build.bank_summary_html(page)
            self.assertEqual(markup.count('<li>'), len(build.bank_buckets(language)))
            rendered = build.rewrite_links(markup, page, self.navigation['site']['repo'], self.known)
            self.assertNotIn('github.com', rendered)
            self.assertIn('href="questions' + ('' if language == 'zh' else '.en') + '.html#random"', rendered)
            self.assertIn('#random"', markup)
            self.assertIn('#q-runs"', markup)


if __name__ == '__main__':
    unittest.main()
