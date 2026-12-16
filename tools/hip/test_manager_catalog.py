import json
import tempfile
import unittest
from pathlib import Path

from windows_local.manager_catalog import catalog


class ManagerCatalogTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def add(self, key, payload=None, raw=None):
        folder = self.root / key
        folder.mkdir()
        if raw is not None:
            (folder / "model.json").write_text(raw, encoding="utf-8")
        elif payload is not None:
            (folder / "model.json").write_text(json.dumps(payload), encoding="utf-8")
        return folder

    def test_known_models_are_friendly_ordered_and_have_display_metadata(self):
        names = [
            "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-PLE-Q8_0",
            "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-Q8_0",
            "Qwen4-35B-A3B-UD-Q4_K_XL-IQ4_NL",
            "Qwen4-35B-A3B-UD-IQ4_XS-IQ4_NL",
            "Qwen4-35B-A3B-GSQ-RCO-abliterated-Q8_0",
        ]
        for i, name in reversed(list(enumerate(names))):
            self.add(f"raw-{i}", {"name": name})
        models = catalog(self.root)
        self.assertEqual([m.name for m in models], names)
        self.assertEqual(
            [m.title for m in models], ["GSQ", "Swift", "Unsloth XL", "Unsloth IQ4", "GSQ Abliterated"]
        )
        self.assertEqual([m.theme for m in models], ["jade", "indigo", "blue", "amber", "rose"])
        self.assertEqual(
            [m.detail for m in models],
            ["IQ3_XXS  ·  Q8_0", "IQ3_S  ·  Q8_0", "Q4_K_XL  ·  IQ4_NL", "IQ4_XS  ·  IQ4_NL", "Q8_0"],
        )
        self.assertTrue(all(m.family == "Qwen4-35B-A3B" for m in models))
        self.assertEqual([m.key for m in models], [f"raw-{i}" for i in range(5)])

    def test_invalid_metadata_hidden_dirs_duplicates_and_unknowns(self):
        self.add("unfinished")
        self.add("broken", raw="{")
        self.add(".hidden", {"name": "Hidden-Q4_K"})
        self.add("dup-a", {"name": "Friendly Name"})
        self.add("dup-b", {"name": "Friendly Name"})
        self.add("unknown", {"name": "Odd Model"})
        models = catalog(self.root)
        self.assertEqual({m.key for m in models}, {"broken", "dup-a", "dup-b", "unknown"})
        self.assertEqual(next(m for m in models if m.key == "broken").name, "broken")
        duplicate_titles = [m.title for m in models if m.name == "Friendly Name"]
        self.assertEqual(len(set(duplicate_titles)), 2)
        unknown = next(m for m in models if m.key == "unknown")
        self.assertEqual(unknown.detail, "")
        self.assertEqual(unknown.title, "Odd Model")

    def test_missing_models_path_returns_empty(self):
        self.assertEqual(catalog(self.root / "absent"), [])


if __name__ == "__main__":
    unittest.main()
