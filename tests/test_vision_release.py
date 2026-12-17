"""Check the standalone D release tooling without reading any private data."""
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def module(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    item = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(item)
    return item


cli = module("release_cli", "tools/vision_release.py")
geo = module("release_geometry", "src/vision/d_thin/geometry.py")


class ReleaseTests(unittest.TestCase):
    def test_digest_rejects_changed_bytes_of_same_size(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            good = hashlib.sha256(b"abc").hexdigest()
            (tmp / "weights.csv").write_text(
                f"id,path,bytes,sha256\na,m.pt,3,{good}\n", encoding="utf-8")
            model = tmp / "m.pt"
            with patch.object(cli, "ROOT", tmp), patch.object(cli, "RESULTS", tmp):
                with self.assertRaises(FileNotFoundError):
                    cli.weights(["a"])
                model.write_bytes(b"abc")
                self.assertEqual(cli.weights(["a"]), [model])
                model.write_bytes(b"bad")
                with self.assertRaises(ValueError):
                    cli.weights(["a"])

    def test_empty_mask_has_no_width(self):
        row = geo.describe(np.zeros((48, 48), np.uint8))
        self.assertIsNone(row["median_px"])
        self.assertIn("empty", row["flags"])
        self.assertFalse(row["physical_valid"])

    def test_oblique_section(self):
        y, x = np.mgrid[:160, :160] - 79.5
        mask = (abs(x + y) < 50 * np.sqrt(2)) & (abs(x - y) < 2 * np.sqrt(2))
        row = geo.describe(mask)
        self.assertGreater(row["sections"], 30)
        self.assertLess(abs(row["median_px"] - 4), 0.8)
        self.assertFalse(row["physical_valid"])

    def test_narrow_sections_are_flagged(self):
        image = np.zeros((80, 80), np.uint8)
        image[34:36, 8:72] = 1
        self.assertIn("below_3px", geo.describe(image)["flags"])


if __name__ == "__main__":
    unittest.main()
