"""Interview 50 (site/interview.toml, site/interview.py): the checks the build stops on, both pages, the links
into the notes and the card in the study-plan catalog. Addresses are read from the build's own pages."""
import copy
import os
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "site"))

import build  # noqa: E402
import interview  # noqa: E402

LANGUAGES = ("zh", "en")


class InterviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_nav, cls.old_sources = build.NAV.copy(), build.BY_SRC.copy()
        cls.nav = build.load_nav()
        build.BY_SRC.clear()
        cls.pages, _ = build.discover(cls.nav)
        known = {page.url for page in cls.pages}
        cls.built = {}
        for source in (interview.SOURCE, interview.CATALOG):
            for language in LANGUAGES:
                page = build.BY_SRC[source][language]
                build.build_page(page, [], cls.nav["site"]["repo"], known)
                cls.built[source, language] = page

    @classmethod
    def tearDownClass(cls):
        build.NAV.clear()
        build.NAV.update(cls.old_nav)
        build.BY_SRC.clear()
        build.BY_SRC.update(cls.old_sources)

    def resolve(self, page, href):
        """A link on a built page as the address of the page it opens."""
        return os.path.normpath(os.path.join(os.path.dirname(page.url), href.split("#")[0])).replace(os.sep, "/")

    def broken(self, change):
        sections = copy.deepcopy(interview.SECTIONS)
        change(sections)
        return interview.problems(sections, lambda note, lang: bool(build.BY_SRC.get(note, {}).get(lang)))

    def test_the_list_is_complete_and_says_its_own_length(self):
        self.assertEqual(self.broken(lambda sections: None), [])
        self.assertEqual(len(interview.questions()), 50)

    def test_mistakes_stop_the_build(self):
        cases = {
            "title says 50 but there are 49": lambda s: s[0]["q"].pop(),
            "say_en is empty": lambda s: s[0]["q"][0].update(say_en=" "),
            "used twice": lambda s: s[0]["q"][1].update(id=s[0]["q"][0]["id"]),
            "has no zh page": lambda s: s[0]["q"][0].update(note="00-foundations/core/nowhere.md"),
            "at needs": lambda s: s[0]["q"][0].update(at=["only-one"]),
        }
        for message, change in cases.items():
            with self.subTest(message=message):
                self.assertTrue(any(message in line for line in self.broken(change)), self.broken(change))
        sections = copy.deepcopy(interview.SECTIONS)
        wanted = {(q["note"], lang): {q["at"][i]} for q in interview.questions(sections) if "at" in q for i, lang in enumerate(LANGUAGES)}
        for q in interview.questions(sections):
            for i, lang in enumerate(LANGUAGES if "at" in q else ()):
                wanted[q["note"], lang].add(q["at"][i])
        self.assertEqual(interview.missing_sections(sections, lambda note, lang: wanted[note, lang]), [])
        sections[0]["q"][0]["at"] = ["gone", sections[0]["q"][0]["at"][1]]
        self.assertEqual(len(interview.missing_sections(sections, lambda note, lang: wanted[note, lang])), 1)

    def test_every_question_is_on_the_page_with_its_answer_and_its_note(self):
        for language in LANGUAGES:
            page = self.built[interview.SOURCE, language]
            blocks = re.findall(r'<details class="iq" id="([^"]+)".*?</details>', page.body, re.S)
            self.assertEqual(blocks, [q["id"] for q in interview.questions()])
            for q in interview.questions():
                block = re.search(rf'<details class="iq" id="{q["id"]}".*?</details>', page.body, re.S).group()
                with self.subTest(language=language, question=q["id"]):
                    for part in interview.TEXT:
                        self.assertIn(interview.text(q[part + language]), block)
                    href = re.search(r'<div class="iq-foot"><a href="([^"]+)"', block).group(1)
                    target = build.BY_SRC[q["note"]][language]
                    self.assertEqual(self.resolve(page, href), target.url)
                    self.assertEqual(href.split("#")[1:], [q["at"][LANGUAGES.index(language)]] if "at" in q else [])

    def test_controls_that_need_the_script_start_hidden(self):
        for language in LANGUAGES:
            output = self.built[interview.SOURCE, language].body
            for button in re.findall(r"<button[^>]*>", output):
                self.assertTrue("data-iq-" in button)
            self.assertEqual(len(re.findall(r'data-iq-tools hidden', output)), 51)      # the filter, and one pair of buttons per question
            self.assertIn("data-iq-tools data-iq-random hidden", output)
            self.assertNotIn("$", re.sub(r"<[^>]+>", "", output))

    def test_the_catalog_lists_it(self):
        for language in LANGUAGES:
            page = self.built[interview.CATALOG, language]
            card = re.search(r'<a class="plan-card" href="([^"]+)" data-iq-card="([^"]+)">(.*?)</a>', page.body, re.S)
            self.assertEqual(self.resolve(page, card.group(1)), build.BY_SRC[interview.SOURCE][language].url)
            self.assertEqual(card.group(2).split(), [q["id"] for q in interview.questions()])
            self.assertIn(interview.WORDS[language]["title"], card.group(3))


if __name__ == "__main__":
    unittest.main()
