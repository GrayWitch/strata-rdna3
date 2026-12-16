"""Tests for the fail-closed local tuning policy."""

import copy
import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import test_pcie_policy as FIXTURES
    from .windows_local import tune_policy as policy
else:
    import test_pcie_policy as FIXTURES
    from windows_local import tune_policy as policy


def _group(rows, slots=9000):
    selected = [copy.deepcopy(row) for row in rows if row["arm"] == "auto"]
    return {"rows": selected, "slots": [slots, slots, slots]}


def _better_rows():
    rows = FIXTURES.make_rows()
    for row in rows:
        if row["arm"] == "kernel" and row["task"] == "long":
            row["predicted_ms"] = 800 + row["round"]
    return [dict(row, arm="auto") for row in rows if row["arm"] == "kernel"]


class TestTunePolicy(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cfg = FIXTURES.make_cfg(self.root)
        self.cfg["args"].extend(("--expert-cache", "auto", "--prefill", "2048", "--spec", "4"))
        self.cfg["effort"] = "xhigh"

    def results(self):
        return {
            "base": _group(FIXTURES.make_rows()),
            "transfer": _group(_better_rows()),
        }

    def test_direct_and_package_imports(self):
        directory = str(Path(__file__).resolve().parent / "windows_local")
        with patch.object(sys, "path", [directory, *sys.path]):
            direct = importlib.import_module("tune_policy")
        self.assertEqual(direct._CANDIDATES, policy._CANDIDATES)

    def test_path_uses_fingerprint_and_variants_change_only_args(self):
        first = policy.path(self.root, self.cfg)
        variants = policy.variants(self.cfg, 101)
        self.assertEqual(set(variants), {"transfer", "cache", "prefill", "combined"})
        for candidate in variants.values():
            self.assertEqual(
                {k: v for k, v in candidate.items() if k != "args"},
                {k: v for k, v in self.cfg.items() if k != "args"},
            )
        self.assertEqual(
            variants["cache"]["args"][variants["cache"]["args"].index("--expert-cache") + 1], "90"
        )
        self.assertEqual(
            variants["prefill"]["args"][variants["prefill"]["args"].index("--prefill") + 1], "4096"
        )
        self.assertEqual(variants["transfer"]["args"][-2:], ["--pcie-mode", "kernel"])
        self.assertEqual(variants["combined"]["args"][-2:], ["--pcie-mode", "kernel"])
        self.assertEqual(
            variants["combined"]["args"][variants["combined"]["args"].index("--prefill") + 1], "4096"
        )
        expected_combined = list(self.cfg["args"])
        expected_combined[expected_combined.index("--prefill") + 1] = "4096"
        expected_combined.extend(("--pcie-mode", "kernel"))
        self.assertEqual(variants["combined"]["args"], expected_combined)
        self.assertEqual(policy.path(self.root, copy.deepcopy(self.cfg)), first)
        self.assertNotEqual(policy.path(self.root, {**self.cfg, "effort": "high"}), first)

    def test_variants_validate_slots_and_reject_ineligible_configs(self):
        for value in (0, -1, 10241, True, 2.0):
            with self.subTest(slots=value), self.assertRaises(ValueError):
                policy.variants(self.cfg, value)
        for flag, value in (("--prefill", "4096"), ("--spec", "2")):
            bad = copy.deepcopy(self.cfg)
            bad["args"][bad["args"].index(flag) + 1] = value
            with self.assertRaises(ValueError):
                policy.variants(bad, 100)

    def test_record_apply_revalidates_and_isolates_directories(self):
        reason = policy.record(self.root, self.cfg, self.results())
        self.assertIn("采用transfer", reason)
        target = policy.path(self.root, self.cfg)
        stored = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(set(stored), {"version", "key", "baseline", "candidates", "winner"})
        self.assertEqual(stored["winner"], "transfer")
        before = copy.deepcopy(self.cfg)
        self.assertIs(policy.apply(self.root, self.cfg, ample=False), self.cfg)
        applied = policy.apply(self.root, self.cfg, ample=True)
        self.assertEqual(applied["args"][-2:], ["--pcie-mode", "kernel"])
        for field in ("cache_dir", "pin_dir"):
            self.assertIn("auto-tune-", applied[field])
            self.assertNotEqual(applied[field], self.cfg[field])
        self.assertIn("transfer", applied["profile_reason"])
        self.assertEqual(self.cfg, before)

    def test_record_rejects_missing_round_and_inconsistent_slots(self):
        bad = self.results()
        bad["transfer"]["rows"].pop()
        self.assertIn("候选均未达到", policy.record(self.root, self.cfg, bad))
        stored = json.loads(policy.path(self.root, self.cfg).read_text(encoding="utf-8"))
        self.assertNotIn("transfer", stored["candidates"])
        bad = self.results()
        bad["base"]["slots"][2] += 1
        self.assertIn("数据不合格", policy.record(self.root, self.cfg, bad))

    def test_bad_baseline_is_not_stored_even_without_usable_candidates(self):
        results = self.results()
        results["base"]["rows"][0]["reasoning_sha256"] = policy.pcie._EMPTY
        self.assertIn("数据不合格", policy.record(self.root, self.cfg, results))
        self.assertFalse(policy.path(self.root, self.cfg).exists())

    def test_elapsed_saving_uses_fractional_reduction(self):
        reason = policy.record(self.root, self.cfg, self.results())
        self.assertIn("长文总时长改善+13.30%", reason)

    def test_cache_candidate_must_change_actual_slots(self):
        results = self.results()
        results["cache"] = _group(_better_rows(), slots=9000)
        self.assertIn("采用transfer", policy.record(self.root, self.cfg, results))

    def test_unstable_candidate_is_discarded_without_blocking_other_candidate(self):
        results = self.results()
        results["cache"] = _group(_better_rows(), slots=8000)
        results["cache"]["slots"][2] = 8001
        self.assertIn("采用transfer", policy.record(self.root, self.cfg, results))
        data = json.loads(policy.path(self.root, self.cfg).read_text(encoding="utf-8"))
        self.assertNotIn("cache", data["candidates"])
        self.assertEqual(data["winner"], "transfer")

    def test_combined_candidate_can_win_on_total_time_with_slightly_slower_generation(self):
        rows = FIXTURES.make_rows()
        for row in rows:
            if row["arm"] == "kernel":
                if row["task"] == "long":
                    row["prompt_ms"] = 200 + row["round"]
                    row["predicted_ms"] = 1010 + row["round"]
                else:
                    row["prompt_ms"] = 80 + row["round"]
        results = self.results()
        results["combined"] = _group([dict(row, arm="auto") for row in rows if row["arm"] == "kernel"])
        reason = policy.record(self.root, self.cfg, results)
        self.assertIn("采用combined", reason)
        applied = policy.apply(self.root, self.cfg, ample=True)
        self.assertEqual(applied["args"][-2:], ["--pcie-mode", "kernel"])
        self.assertEqual(applied["args"][applied["args"].index("--prefill") + 1], "4096")

    def test_tampering_corruption_and_fingerprint_mismatch_fail_closed(self):
        policy.record(self.root, self.cfg, self.results())
        target = policy.path(self.root, self.cfg)
        data = json.loads(target.read_text(encoding="utf-8"))
        data["winner"] = "cache"
        target.write_text(json.dumps(data), encoding="utf-8")
        self.assertIs(policy.apply(self.root, self.cfg, ample=True), self.cfg)
        target.write_text("{broken", encoding="utf-8")
        self.assertIs(policy.apply(self.root, self.cfg, ample=True), self.cfg)
        policy.record(self.root, self.cfg, self.results())
        changed = copy.deepcopy(self.cfg)
        changed["env"]["profile"] = "different-fingerprint"
        self.assertIs(policy.apply(self.root, changed, ample=True), changed)

    def test_forged_rows_and_unknown_fields_cannot_select_variant(self):
        policy.record(self.root, self.cfg, self.results())
        target = policy.path(self.root, self.cfg)
        data = json.loads(target.read_text(encoding="utf-8"))
        data["candidates"]["transfer"]["rows"][0]["arm"] = "kernel"
        target.write_text(json.dumps(data), encoding="utf-8")
        self.assertIs(policy.apply(self.root, self.cfg, ample=True), self.cfg)
        policy.record(self.root, self.cfg, self.results())
        data = json.loads(target.read_text(encoding="utf-8"))
        data["args"] = ["--pcie-mode", "kernel"]
        target.write_text(json.dumps(data), encoding="utf-8")
        self.assertIs(policy.apply(self.root, self.cfg, ample=True), self.cfg)


if __name__ == "__main__":
    unittest.main()
