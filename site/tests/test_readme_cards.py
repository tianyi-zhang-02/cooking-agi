"""README cards and hero: standalone SVGs GitHub can show as images."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from datetime import date
import urllib.error
from unittest import mock
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "site"))
import build
import readme_cards

CJK = re.compile(r"[　-〿一-鿿＀-￯]")


class ReadmeCardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        nav = build.load_nav()
        build.discover(nav)
        cls.topics = readme_cards.topic_rows(build.topic_tree(), build.NAV["_sections"])
        cls.milestones = readme_cards.load_milestones(ROOT / "site/milestones.toml")
        people = [{"name": "Codex", "login": None, "commits": 1, "kind": "ai", "first": "2026-10-13", "last": "2026-10-13"},
                  {"name": "Ada Lovelace", "login": "ada", "commits": 3, "kind": "human", "first": "2026-08-01", "last": "2026-09-01"}]
        collaboration = {"area": [{"zh": "评估", "en": "Evaluation", "reviewers": ["someone"]}]}
        outcomes = {"companies": {"example": "Example"}, "records": [{"company": "example", "consent": True},
                                                                      {"company": "example", "consent": False}]}
        with mock.patch.object(readme_cards, "avatar_uri", return_value=None), \
                mock.patch.object(readme_cards, "review_counts", return_value={}):
            cls.team = readme_cards.people_data(people, collaboration, "example/notes", outcomes, today=date(2026, 10, 17))
        cls.signals = {"reviewed": 10, "figures": 20, "paper": 30}
        cls.cards = {}
        for lang in ("zh", "en"):
            for palette in readme_cards.PALETTES:
                cls.cards[("overview", lang, palette)] = readme_cards.overview_svg(cls.topics, cls.milestones, lang, palette,
                                                                                  "2026-10-17", cls.signals)
                cls.cards[("people", lang, palette)] = readme_cards.people_svg(cls.team, cls.milestones, lang, palette, "2026-10-17")

    def test_cards_are_valid_standalone_svg(self):
        for key, svg in self.cards.items():
            root = ET.fromstring(svg)
            self.assertTrue(root.tag.endswith("svg"), key)
            self.assertNotIn("http://", svg.replace("http://www.w3.org/2000/svg", ""), key)
            self.assertNotIn("https://", svg, key)

    def test_english_cards_have_no_chinese(self):
        for (name, lang, _), svg in self.cards.items():
            if lang == "en":
                self.assertIsNone(CJK.search(svg), name)

    def test_overview_lists_every_topic_and_marks_drafts(self):
        tree = build.topic_tree()
        self.assertEqual(len(self.topics["topics"]), len(tree))
        for lang in ("en", "zh"):
            lines = " ".join(re.findall(r">([^<]+)</text>", self.cards[("overview", lang, "dark")]))
            for topic in tree:  # the same topics as the site's home page; a long name wraps onto two lines
                for word in topic[lang].split():
                    self.assertIn(readme_cards.esc(word), lines)
        # a draft count appears only while some notes are still drafts
        for lang, label in (("en", "in review)"), ("zh", "篇草稿待审核")):
            self.assertEqual(label in self.cards[("overview", lang, "dark")], bool(self.topics["drafts"]))
        # the label wraps onto two lines of the stat tile; read together they give the whole label
        lines = " ".join(re.findall(r">([^<]+)</text>", self.cards[("overview", "en", "dark")]))
        self.assertIn("notes re-read in both languages", lines)

    def test_cards_follow_the_github_theme(self):
        for name in ("overview", "people"):
            light, dark = self.cards[(name, "en", "light")], self.cards[(name, "en", "dark")]
            self.assertIn(readme_cards.LIGHT["tile"], light)
            self.assertIn(readme_cards.DARK["tile"], dark)
            self.assertNotEqual(light, dark)

    def test_overview_carries_now_and_next_and_people_carry_help_wanted(self):
        for lang in ("zh", "en"):
            overview, people = self.cards[("overview", lang, "dark")], self.cards[("people", lang, "dark")]
            for item in self.milestones["now"] + self.milestones["next"]:
                self.assertIn(readme_cards.esc(item[lang]), overview)
            self.assertIn(readme_cards.esc(self.milestones["open"][0][lang]), people)

    def test_crew_is_numbered_by_first_participation_and_shown_by_username(self):
        crew = self.team["crew"]
        self.assertEqual([(m["cg"], m["handle"]) for m in crew], [("CG 001", "@ada"), ("CG 002", "Codex")])
        self.assertEqual([m["this_week"] for m in crew], [False, True])  # week of 2026-10-12
        self.assertTrue(crew[1].get("mark"))  # AI collaborators carry their mark, not an avatar
        for lang in ("zh", "en"):
            card = self.cards[("people", lang, "dark")]
            self.assertIn("@ada", card)
            self.assertNotIn("Lovelace", card)  # GitHub usernames, not real names

    def test_next_stop_counts_only_consented_records(self):
        self.assertEqual([company["name"] for company in self.team["next"]], ["Example"])

    def test_roadmap_has_all_four_columns(self):
        for key in ("done", "now", "next", "open"):
            self.assertTrue(self.milestones.get(key), key)


class ContributorIdentityTests(unittest.TestCase):
    def test_one_entry_per_person_through_mailmap(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "full"
            shallow = Path(tmp) / "shallow"
            subprocess.run(["git", "init", "-q", str(source)], check=True)
            mailmap = (ROOT / ".mailmap").read_text()
            record = re.search(r"^(Michael Wang <[^>]+>) (Zijian Wang <[^>]+>)$", mailmap, re.M)
            self.assertIsNotNone(record)
            canonical, alias = record.groups()
            (source / ".mailmap").write_text(mailmap)
            subprocess.run(["git", "add", ".mailmap"], cwd=source, check=True)
            for author, message in [
                ("Earlier Author <earlier@example.org>", "Older commit"),
                ("Another Writer <writer@example.org>", f"Shared work\n\nCo-authored-by: {alias}"),
                (alias, f"One person, two signatures\n\nCo-authored-by: {canonical}"),
            ]:
                subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.org",
                                "-c", "commit.gpgSign=false", "-c", "core.hooksPath=/dev/null", "commit",
                                "-q", "--allow-empty", "--author", author, "-m", message], cwd=source, check=True)
            subprocess.run(["git", "clone", "-q", "--depth=2", source.as_uri(), str(shallow)], check=True)
            for checkout in (source, shallow):
                with self.subTest(checkout=checkout.name), mock.patch.object(build, "ROOT", checkout), \
                        mock.patch.object(build, "crew_countries", return_value={}), \
                        mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")):
                    self.assertEqual(build.git("rev-parse", "--is-shallow-repository"), str(checkout == shallow).lower())
                    people = build.contributors("example/notes")
                    names = [person["name"] for person in people]
                    self.assertEqual("Earlier Author" in names, checkout == source)
                    self.assertNotIn("Zijian Wang", names)
                    self.assertEqual(names.count("Michael Wang"), 1)
                    person = next(person for person in people if person["name"] == "Michael Wang")
                    self.assertEqual((person["login"], person["commits"]), ("Juggernaut0825", 2))


class ReadmeHeroTests(unittest.TestCase):
    def test_hero_is_self_contained_and_small(self):
        for lang in ("en", "zh"):
            readme = (ROOT / ("README.md" if lang == "en" else "README.zh.md")).read_text(encoding="utf-8")
            for name in (f"hero.{lang}.svg", f"hero.{lang}.dark.svg"):  # the light one is the default image
                path = ROOT / ".github/media" / name
                svg = path.read_text(encoding="utf-8")
                ET.fromstring(svg)
                self.assertLess(path.stat().st_size, 600_000)
                self.assertNotRegex(svg, r'href="https?://')
                self.assertIn("prefers-reduced-motion", svg)
                self.assertIn(f".github/media/{name}", readme)

    def test_tour_stills_exist_for_both_themes(self):
        for lang in ("en", "zh"):
            for name in ("figure", "paper", "frontier"):
                for theme in ("dark", "light"):
                    self.assertTrue((ROOT / f".github/media/tour/{lang}-{name}-{theme}.webp").is_file())


if __name__ == "__main__":
    unittest.main()
