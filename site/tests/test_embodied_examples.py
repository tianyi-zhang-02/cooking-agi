from pathlib import Path
import re
import unittest


NOTES = Path(__file__).resolve().parents[2] / "13-embodied"


def versions(note):
    for suffix in (".md", ".en.md"):
        yield (NOTES / (note + suffix)).read_text(encoding="utf-8")


class EmbodiedExamples(unittest.TestCase):
    def test_screen_and_solid_occluder(self):
        def sightline(camera_x, camera_z, depth):
            return camera_x + (3 - camera_x) * (depth - camera_z) / (20 - camera_z)

        for text in versions("perception/reconstruction"):
            rows = re.findall(r"^\| \(([−\d.]+), (\d+)\)[^|]*\| ([\d.]+) \| (\S+) \|$", text, re.M)
            self.assertEqual(len(rows), 3)
            for camera_x, camera_z, crossing, verdict in rows:
                position = sightline(float(camera_x.replace("−", "-")), float(camera_z), 15)
                self.assertAlmostEqual(float(crossing), position)
                labels = ("挡住", "Blocked") if 1.5 <= position <= 3.5 else ("看得见", "Visible")
                self.assertIn(verdict, labels)
            self.assertIn(r"$x=-3.5+6.5\times16/20=1.7$", text)
        self.assertLess(sightline(-3.5, 0, 15), 1.5)
        self.assertTrue(1.5 <= sightline(-3.5, 0, 16) <= 3.5)

    def test_ray_samples_share_a_cell_not_its_centre(self):
        for text in versions("driving/bev-occupancy"):
            points = re.findall(r"^\| \d+ m \| [\d.]+ \| \((\d+), (\d+)\)", text, re.M)
            centres = [(int(depth) // 8 * 8 + 4, int(left) // 8 * 8 + 4) for depth, left in points]
            self.assertEqual(centres, [(4, 4), (12, 4), (12, 4), (20, 4)])
            self.assertTrue(all(int(left) / int(depth) == 0.25 for depth, left in points))
            self.assertIn(r"$[8,16)\times[0,8)$", text)
            self.assertIn("$(12,4)$", text)
            self.assertIn("$y/x=4/12=1/3$", text)

    def test_ttc_lookahead_is_not_the_simulation_horizon(self):
        offsets = [index / 10 for index in range(0, 10, 3)]
        closing_speed = 12 - 8
        gap = 30 - closing_speed * 4
        minimum = min(30 - closing_speed * (step / 10 + offset)
                      for step in range(41) for offset in offsets)
        self.assertGreater(minimum, 0)
        for text in versions("driving/end-to-end"):
            self.assertIn(f"{gap}/{closing_speed}={gap / closing_speed}", text)
            self.assertIn(rf"{gap}-{closing_speed}\times{max(offsets)}={minimum:.1f}", text)
            self.assertIn(r"(4+5+2)/12\approx0.917", text)
            self.assertIn("(4+0+2)/12=0.5", text)
