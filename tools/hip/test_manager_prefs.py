import json
import tempfile
import unittest
from pathlib import Path

from windows_local.manager_prefs import load_preferences, save_preferences


class ManagerPreferencesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.good = {"model": "Model-raw", "ctx": "104K", "spec": "4", "effort": "xhigh", "fast_iq3": True}

    def tearDown(self):
        self.temp.cleanup()

    def test_round_trip_and_model_allowlist(self):
        save_preferences(self.root, self.good)
        self.assertEqual(load_preferences(self.root, ["Model-raw"]), self.good)
        self.assertEqual(load_preferences(self.root, ["Other"]), {})

    def test_only_allowlisted_fields_are_written(self):
        save_preferences(self.root, dict(self.good, api_key="secret", token="secret"))
        path = self.root / "state" / "manager-prefs.json"
        self.assertFalse(path.exists())
        save_preferences(self.root, self.good)
        self.assertEqual(
            set(json.loads(path.read_text(encoding="utf-8"))), {"model", "ctx", "spec", "effort", "fast_iq3"}
        )

    def test_bad_or_corrupt_file_falls_back_to_empty(self):
        path = self.root / "state" / "manager-prefs.json"
        path.parent.mkdir()
        for content in (
            "{",
            json.dumps(dict(self.good, ctx="104k")),
            json.dumps(dict(self.good, fast_iq3=1)),
        ):
            path.write_text(content, encoding="utf-8")
            self.assertEqual(load_preferences(self.root, ["Model-raw"]), {})

    def test_write_oserror_does_not_escape(self):
        blocked = self.root / "blocked"
        blocked.write_text("not a directory")
        save_preferences(blocked, self.good)
        self.assertEqual(blocked.read_text(), "not a directory")

    def test_invalid_and_oversize_preferences(self):
        save_preferences(self.root, dict(self.good, model=[]))
        self.assertFalse((self.root / "state").exists())
        save_preferences(self.root, self.good)
        path = self.root / "state" / "manager-prefs.json"
        path.write_text(json.dumps(self.good) + " " * 4096)
        self.assertEqual(load_preferences(self.root, ["Model-raw"]), {})


if __name__ == "__main__":
    unittest.main()
