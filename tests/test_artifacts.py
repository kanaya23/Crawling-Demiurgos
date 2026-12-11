from __future__ import annotations

import json
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "static" / "art"


class ArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = json.loads((ART / "catalog.json").read_text(encoding="utf-8"))

    def test_catalog_shape(self):
        self.assertEqual(len(self.catalog["styles"]), 9)
        self.assertEqual(len(self.catalog["plates"]), 36)
        self.assertEqual(set(self.catalog["sizes"]), {38, 70, 100, 140})

    def test_plates_are_transparent_glyphs(self):
        for plate in self.catalog["plates"]:
            path = ART / Path(plate["file"]).name
            self.assertTrue(path.is_file(), path)
            image = Image.open(path).convert("RGBA")
            self.assertEqual(image.size, (plate["width"], plate["height"]))
            alpha = image.getchannel("A")
            low, high = alpha.getextrema()
            self.assertLess(low, 20, f"{path.name} has an opaque background")
            self.assertGreater(high, 200, f"{path.name} has no visible glyphs")

    def test_ascii_catalogue(self):
        sized = [plate for plate in self.catalog["plates"] if plate.get("ascii")]
        self.assertEqual(len(sized), 18)
        for plate in sized:
            path = ART / "ascii" / Path(plate["ascii"]).name
            self.assertTrue(path.is_file(), path)
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertTrue(lines)
            self.assertEqual(max(len(line) for line in lines), plate["columns"])

    def test_all_styles_have_four_sizes(self):
        for style in self.catalog["styles"]:
            plates = [plate for plate in self.catalog["plates"] if plate["style"] == style["id"]]
            self.assertEqual(sorted(plate["columns"] for plate in plates), [38, 70, 100, 140])


if __name__ == "__main__":
    unittest.main()
