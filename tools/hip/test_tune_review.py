"""Tests for offline local tuning review notes."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

if __package__:
    from . import test_pcie_policy as FIXTURES
    from .windows_local import tune_policy as policy
    from .windows_local import tune_review
else:
    import test_pcie_policy as FIXTURES
    from windows_local import tune_policy as policy
    from windows_local import tune_review


def group(rows, slots=9000):
    return {"rows": [copy.deepcopy(r) for r in rows if r["arm"] == "auto"], "slots": [slots] * 3}


class TestTuneReview(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cfg = FIXTURES.make_cfg(self.root)
        self.cfg["args"].extend(("--expert-cache", "auto", "--prefill", "2048", "--spec", "4"))
        self.cfg["effort"] = "xhigh"
        rows = FIXTURES.make_rows()
        self.base = group(rows)
        # A valid paired candidate that fails the strict minimum speed gate.
        self.slower = group([dict(r, predicted_ms=r["predicted_ms"] + 300) for r in rows])

    def test_review_written_sanitized_and_does_not_change_cfg(self):
        before = copy.deepcopy(self.cfg)
        result = tune_review.write_review(self.root, self.cfg, {"base": self.base, "transfer": self.slower})
        self.assertIn("速度取舍", result)
        target = policy.path(self.root, self.cfg).with_suffix(".review.json")
        data = json.loads(target.read_text(encoding="utf-8"))
        self.assertTrue(data["review_only"])
        self.assertEqual(set(data["candidates"]), {"transfer"})
        self.assertEqual(len(data["baseline"]["rows"]), 6)
        self.assertEqual(self.cfg, before)
        for leak in (self.cfg["exe"], self.cfg["env"]["profile"]):
            self.assertNotIn(leak, target.read_text(encoding="utf-8"))

    def test_output_difference_requires_quality_review(self):
        rows = FIXTURES.make_rows()
        cand = group([dict(r, predicted_ms=r["predicted_ms"] + 300, answer_sha256="a" * 64) for r in rows])
        result = tune_review.write_review(self.root, self.cfg, {"base": self.base, "transfer": cand})
        self.assertIn("需要质量复评", result)
        stored = json.loads(
            policy.path(self.root, self.cfg).with_suffix(".review.json").read_text(encoding="utf-8")
        )
        self.assertEqual(stored["candidates"]["transfer"]["quality"], "待人工复评")
        self.assertTrue(
            all(x["same_output_length"] for x in stored["candidates"]["transfer"]["paired_long_speed"])
        )

    def test_cache_slot_change_and_bad_pair_rejected(self):
        result = tune_review.write_review(
            self.root, self.cfg, {"base": self.base, "cache": {**self.slower, "slots": [8000] * 3}}
        )
        self.assertIn("速度取舍", result)
        bad = copy.deepcopy(self.slower)
        bad["rows"][0]["seed"] += 1
        self.assertEqual(
            tune_review.write_review(self.root, self.cfg, {"base": self.base, "transfer": bad}), ""
        )

    def test_fluctuating_cache_slots_are_kept_for_retest(self):
        result = tune_review.write_review(
            self.root, self.cfg, {"base": self.base, "cache": {**self.slower, "slots": [5788, 5765, 5815]}}
        )
        self.assertIn("缓存槽位波动，需重测", result)
        data = json.loads(
            policy.path(self.root, self.cfg).with_suffix(".review.json").read_text(encoding="utf-8")
        )
        self.assertEqual(data["candidates"]["cache"]["slots"], [5788, 5765, 5815])

    def test_pair_by_task_round_and_do_not_apply_review(self):
        cand = copy.deepcopy(self.slower)
        cand["rows"].reverse()
        cand["rows"][0]["output_tokens"] -= 1
        result = tune_review.write_review(self.root, self.cfg, {"base": self.base, "transfer": cand})
        self.assertIn("需要质量复评", result)
        saved = json.loads(policy.path(self.root, self.cfg).with_suffix(".review.json").read_bytes())
        self.assertEqual(
            saved["candidates"]["transfer"]["matched_pairs"],
            {"answer_sha256": 6, "reasoning_sha256": 6, "output_tokens": 5},
        )
        self.assertIs(policy.apply(self.root, self.cfg, ample=True), self.cfg)

    def test_winner_and_failed_recall_are_not_review_candidates(self):
        candidate = copy.deepcopy(self.base)
        for r in candidate["rows"]:
            r["predicted_ms"] *= 0.8
        results = {"base": self.base, "transfer": candidate}
        self.assertEqual(tune_review.write_review(self.root, self.cfg, results), "")
        candidate["rows"][0]["recall"] = 2
        self.assertEqual(tune_review.write_review(self.root, self.cfg, results), "")

    def test_no_candidate_removes_stale_review(self):
        target = policy.path(self.root, self.cfg).with_suffix(".review.json")
        target.parent.mkdir(parents=True)
        target.write_text("stale", encoding="utf-8")
        self.assertEqual(tune_review.write_review(self.root, self.cfg, {"base": self.base}), "")
        self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
