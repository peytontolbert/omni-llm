"""Offline regression checks for the public studio checkout (no weights required)."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import app
from specialists import TOOLS


class StudioTest(unittest.TestCase):
    def test_explicit_image_route_preserves_caption_without_planner(self):
        with patch.object(app.requests, "post", side_effect=AssertionError("unexpected planner call")):
            self.assertEqual(app.plan("a wooden violin", "image", [], False),
                             ("image", "a wooden violin", "", False))

    def test_catalog_covers_every_specialist_and_pins_downloads(self):
        catalog = json.loads(Path(__file__).with_name("models.json").read_text())
        expected = set(TOOLS) | {"planner", "image", "video", "far", "mesh", "mask"}
        self.assertEqual(set(catalog["tools"]), expected)
        for keys in catalog["tools"].values():
            for key in keys:
                group = catalog["groups"][key]
                self.assertRegex(group["revision"], r"^[0-9a-f]{40}$")
                for entry in group["files"]:
                    path = Path(entry["path"])
                    self.assertFalse(path.is_absolute())
                    self.assertNotIn("..", path.parts)
                    self.assertGreater(entry["bytes"], 0)
                    self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")


if __name__ == "__main__":
    unittest.main()
