"""The short index search lists first on a slow connection (build.py search_titles)."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build


class SearchTitles(unittest.TestCase):
    def test_keeps_what_a_result_shows_and_leaves_out_the_text(self):
        entry = {"u": "a.html", "t": "Attention", "l": "en", "s": "Transformers", "a": "注意力", "d": "One line.", "p": "note-1",
                 "links": ["b.html"], "connections": [{"x": 1}], "o": 3, "x": 0,
                 "h": [["", "", "The opening.", "x = 1"], ["why", "Why divide", "The reason.", ""]],
                 "asked": [["Why divide?", "why", "To keep the scale.", "The rest.", "And then?", "More.", "why scale"]],
                 "labs": [["step-1", "Lab"]], "glossary": [["注意力", "attention"]]}
        plain = {**entry, "u": "b.html", "o": 4}
        del plain["asked"]
        kept, other = json.loads(build.search_titles(json.dumps([entry, plain])))
        self.assertEqual({key: kept[key] for key in "utlsadpox"}, {key: entry[key] for key in "utlsadpox"})
        self.assertEqual(kept["h"], [["", "", "", ""], ["why", "Why divide", "", ""]])
        # whether a follow-up exists decides between two matching questions, so it stays; its answer does not
        self.assertEqual(kept["asked"], [["Why divide?", "why", "To keep the scale.", "", "And then?", "", "why scale"]])
        self.assertNotIn("asked", other)
        self.assertEqual(set(kept) - set("utlsadpoxh"), {"asked"})


if __name__ == "__main__":
    unittest.main()
