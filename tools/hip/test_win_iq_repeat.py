import importlib.util
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("win_iq_repeat.py")
SPEC = importlib.util.spec_from_file_location("win_iq_repeat", SCRIPT)
bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench)


class WinIQRepeatTests(unittest.TestCase):
    def test_fixed_round_order_and_seed_schedule(self):
        self.assertEqual(bench.ORDER, (("baseline", "auto"), ("auto", "baseline"), ("baseline", "auto")))
        self.assertEqual(bench.SEEDS, (42000, 42001, 42002))

    def test_model_slot_budgets(self):
        self.assertEqual(bench.SLOTS[bench.SWIFT_KEY], 9213)
        self.assertEqual(bench.SLOTS["GSQ"], 10240)

    def test_mismatched_output_keeps_speed_but_invalidates_row(self):
        row = bench.safe_row({"seed": 42001, "answer_sha256": "b", "reasoning_sha256": "r",
            "finish": "stop", "sse_done": True, "usage": {"completion_tokens": 20},
            "timings": {"predicted_n": 20, "predicted_ms": 1000, "cache_n": 0},
            "worker_metrics": {"expert_cache_slots": 9213, "zero_doorbell": "present"},
            "auto_marker": "gfx1100 IQ auto 16-lane down"}, arm="auto", round_no=1,
            task="t", seed=42001, prompt_sha="p", expected={"answer_sha256": "a", "reasoning_sha256": "r"})
        self.assertFalse(row["valid"])
        self.assertEqual(row["decode_tok_s"], 20.0)
        self.assertIn("answer_sha256 differs", row["differences"])

    def test_rejects_nonfinite_speed_and_missing_markers(self):
        digest = "a" * 64
        row = bench.safe_row({"seed": 1, "answer_sha256": digest, "reasoning_sha256": digest,
            "prompt_sha256": "p" * 64, "finish": "stop", "sse_done": True,
            "usage": {"completion_tokens": 1}, "timings": {"predicted_n": 1, "predicted_ms": float("nan"), "cache_n": 0},
            "worker_metrics": {"expert_cache_slots": 1}}, arm="auto", round_no=1,
            task="t", seed=1, prompt_sha="p")
        self.assertFalse(row["valid"])
        self.assertIn("invalid decode timings", row["differences"])
        self.assertIn("auto marker missing", row["differences"])
        self.assertNotIn("zero-doorbell marker missing", row["differences"])

    def test_swift_accepts_real_slots_independent_of_cache_budget(self):
        row = bench.safe_row({"seed": 42000, "answer_sha256": "a" * 64, "reasoning_sha256": "c" * 64,
            "finish": "stop", "sse_done": True, "usage": {"completion_tokens": 10},
            "timings": {"predicted_n": 10, "predicted_ms": 1000, "cache_n": 0},
            "worker_metrics": {"expert_cache_slots": 9726},
            "auto_marker": "gfx1100 IQ auto 16-lane down"}, arm="auto", round_no=1,
            task="workload", seed=42000, prompt_sha="b" * 64)
        self.assertTrue(row["valid"])

    def test_context_dict_and_error_rows_are_report_safe(self):
        self.assertEqual(bench.context_limit({"context": {"native": 262144, "max_positions": 262144}}), 262144)
        summary = bench.report([{"arm": "baseline", "round": 1, "task": "x", "error": "failed", "valid": False}])
        self.assertFalse(summary["passed"])

    def test_deployed_baseline_does_not_require_legacy_marker(self):
        row = bench.safe_row({"seed": 1, "answer_sha256": "a" * 64, "reasoning_sha256": "c" * 64,
            "prompt_sha256": "b" * 64, "finish": "stop", "sse_done": True,
            "usage": {"completion_tokens": 1}, "timings": {"predicted_n": 1, "predicted_ms": 10, "cache_n": 0},
            "worker_metrics": {"expert_cache_slots": 9726}, "baseline_markers_required": False},
            arm="baseline", round_no=1, task="t", seed=1, prompt_sha="b" * 64)
        self.assertTrue(row["valid"])

    def test_report_requires_exact_three_pairs_unique_six_caches_and_no_cache_hits(self):
        rows = []
        for rnd in range(1, 4):
            for arm in ("baseline", "auto"):
                rows.append({"arm": arm, "round": rnd, "task": "t", "valid": True,
                    "decode_tok_s": 10.0, "answer_sha256": "a" * 64, "reasoning_sha256": "c" * 64,
                    "prompt_sha256": "b" * 64, "seed": 42, "usage": {"completion_tokens": 10},
                    "timings": {"predicted_n": 10, "predicted_ms": 1000, "cache_n": 0},
                    "worker_metrics": {"expert_cache_slots": 9000}, "cache_dir": f"cache-{rnd}-{arm}"})
        self.assertTrue(bench.report(rows, ["t"])["passed"])
        self.assertFalse(bench.report(rows[:-1], ["t"])["passed"])
        rows[0]["timings"]["cache_n"] = 1
        self.assertFalse(bench.report(rows, ["t"])["passed"])


if __name__ == "__main__":
    unittest.main()
