import importlib.util
import hashlib
from contextlib import redirect_stdout
from io import StringIO
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SCRIPT = Path(__file__).with_name("win_prefill_ab.py")
SPEC = importlib.util.spec_from_file_location("win_prefill_ab", SCRIPT)
bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench)


class WinPrefillABTests(unittest.TestCase):
    def test_fixed_paths_hash_and_order(self):
        self.assertEqual(str(bench.BASELINE), r"D:\AI-Build\independent\Strata-rdna3-iq-auto\strata.exe")
        self.assertEqual(str(bench.CANDIDATE), r"D:\AI-Build\independent\Strata-rdna3-tile256\strata.exe")
        self.assertEqual(bench.BASELINE_SHA256, "6FDEBA866DD82F091373B72590693682BA8254D1868A57C6F33DE30FB6BD6C63")
        self.assertEqual(bench.ORDER, (("baseline", "candidate"), ("candidate", "baseline"), ("baseline", "candidate")))

    def test_sha256_and_candidate_env_replacement_parser(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "engine.exe"
            path.write_bytes(b"candidate")
            import hashlib
            self.assertEqual(bench.sha(path), hashlib.sha256(b"candidate").hexdigest().upper())
        self.assertEqual(bench.parse_candidate_env(["STRATA_FUSE_WAIT=1", "STRATA_FUSE_HITS=0",
            "STRATA_DF_PLE=1", "STRATA_RDNA_PAIR=0", "STRATA_GFX1100_PF_TILE=5", "STRATA_GFX1100_GU_FAST=1"]),
            {"STRATA_FUSE_WAIT": "1", "STRATA_FUSE_HITS": "0", "STRATA_DF_PLE": "1",
             "STRATA_RDNA_PAIR": "0", "STRATA_GFX1100_PF_TILE": "5", "STRATA_GFX1100_GU_FAST": "1"})
        for invalid in (["STRATA_ANYTHING=1"], ["STRATA_GFX1100_PF_FAST=2"],
                        ["STRATA_GFX1100_PF_FAST=1"], ["STRATA_GFX1100_GU_FIXED=1"],
                        ["STRATA_GFX1100_GU_FAST=x"], ["STRATA_GFX1100_PF_TILE=6"],
                        ["STRATA_FUSE_WAIT=2"], ["STRATA_FUSE_HITS=x"], ["STRATA_DF_PLE=2"],
                        ["STRATA_RDNA_PAIR=-1"]):
            with self.assertRaises(ValueError):
                bench.parse_candidate_env(invalid)
        common = "gfx1100 IQ auto 16-lane down\ngfx1100 fast KV streaming\n"
        self.assertTrue(bench.markers_ok("candidate", common + "PF\nGU", ["PF", "GU"]))
        self.assertFalse(bench.markers_ok("candidate", common + "PF", ["PF", "GU"]))
        self.assertTrue(bench.markers_ok("baseline", common, ["PF", "GU"]))
        self.assertFalse(bench.markers_ok("baseline", common + "GU", ["PF", "GU"]))
        self.assertTrue(bench.markers_ok("candidate", "gfx1100 IQ auto 16-lane down\nPF", ["PF"], require_kv=False))
        self.assertFalse(bench.markers_ok("candidate", "KV only\nPF", ["PF"], require_kv=False))

    def test_mocked_main_runs_three_long_pairs_and_real_validators(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            base, candidate = folder / "base.exe", folder / "candidate.exe"
            base.write_bytes(b"base"); candidate.write_bytes(b"candidate")
            out = folder / "run"
            core = SimpleNamespace(config=lambda *args, **kwargs: {"model_name": "fake-model"})
            calls = []

            def make_cfg(core, key, mode, value, work, **kwargs):
                self.assertEqual(key, bench.iq.SWIFT_KEY)
                engine = Path(kwargs["engine"])
                return ({"exe": str(engine), "cache_dir": str(work / "cache"), "log": str(work / "worker.log"),
                        "env": {"STRATA_GFX1100_IQ_AUTO": "0", "STRATA_GFX1100_KV_FAST": "0",
                                "STRATA_GFX1100_PF_FAST": "1", "STRATA_GFX1100_PF_TILE": "0",
                                "STRATA_GFX1100_GU_FIXED": "1", "STRATA_VERIFY_DEVICE_PLAN": "1",
                                "STRATA_FUSE_WAIT": "0", "STRATA_FUSE_HITS": "0",
                                "STRATA_DF_PLE": "0", "STRATA_RDNA_PAIR": "0",
                                "STRATA_PREFILL_TIMING": "1"}},
                        {"STRATA_GFX1100_PF_FAST": "1", "STRATA_GFX1100_GU_FIXED": "1",
                         "STRATA_VERIFY_DEVICE_PLAN": "1", "STRATA_FUSE_WAIT": "0"})

            def fake_run(core, args, arm, cfg, env, tasks, rnd, rows):
                calls.append((args.output, args.model_key, arm, tasks, rnd))
                self.assertEqual(args.output, Path(cfg["cache_dir"]).parent)
                candidate_arm = Path(cfg["exe"]) != base
                self.assertEqual(cfg["env"]["STRATA_GFX1100_IQ_AUTO"], "1")
                self.assertEqual(cfg["env"]["STRATA_GFX1100_KV_FAST"], "1")
                self.assertNotIn("STRATA_PREFILL_TIMING", cfg["env"])
                self.assertEqual(cfg["env"].get("STRATA_GFX1100_PF_TILE"), "3" if candidate_arm else None)
                self.assertEqual(cfg["env"].get("STRATA_FUSE_WAIT"), "1" if candidate_arm else None)
                for cleared in ("STRATA_GFX1100_PF_FAST", "STRATA_GFX1100_GU_FIXED", "STRATA_VERIFY_DEVICE_PLAN"):
                    self.assertNotIn(cleared, cfg["env"])
                    self.assertNotIn(cleared, env)
                self.assertEqual(env.get("STRATA_FUSE_WAIT"), "1" if candidate_arm else None)
                log = Path(cfg["log"])
                markers = "PF marker\nGU marker\n" if candidate_arm else ""
                log.write_text("gfx1100 IQ auto 16-lane down\ngfx1100 fast KV streaming\n" + markers, encoding="utf-8")
                digest = hashlib.sha256(f"{rnd}-long".encode()).hexdigest()
                rows.append({"arm": arm, "round": rnd, "task": "long", "seed": 42003,
                    "valid": True, "differences": [], "prompt_sha256": digest, "answer_sha256": digest,
                    "reasoning_sha256": digest, "usage": {"prompt_tokens": 258000, "completion_tokens": 10},
                    "timings": {"cache_n": 0, "prompt_n": 258000, "prompt_ms": 1000,
                                "predicted_n": 10, "predicted_ms": 1000},
                    "worker_metrics": {"expert_cache_slots": 9000}, "recall": 3, "ttft_s": 1.2,
                    "decode_tok_s": 10, "cache_dir": str(Path(cfg["cache_dir"]))})

            args = ["--model-key", "swift", "--engine", str(candidate), "--candidate-env", "STRATA_GFX1100_PF_TILE=3",
                    "--candidate-env", "STRATA_FUSE_WAIT=1", "--marker", "PF marker", "--marker", "GU marker",
                    "--output", str(out), "--run"]
            with patch.object(bench, "BASELINE", base), patch.object(bench, "sha", side_effect=[bench.BASELINE_SHA256, "C" * 64]), \
                 patch.object(bench.swift, "load_core", return_value=core), \
                 patch.object(bench.swift, "supported_model", return_value=True), \
                 patch.object(bench.swift, "existing_strata", return_value=False), \
                 patch.object(bench.os, "name", "nt"), \
                 patch.object(bench.swift, "candidate_config", side_effect=make_cfg), \
                 patch.object(bench.iq, "run_arm", side_effect=fake_run), \
                 patch.object(bench.iq, "annotate_pair", wraps=bench.iq.annotate_pair) as annotate:
                with redirect_stdout(StringIO()):
                    self.assertEqual(bench.main(args), 0)
            self.assertEqual(annotate.call_count, 6)
            self.assertEqual(len(calls), 6)
            self.assertTrue(all(call[3][0][0] == "long" and call[3][0][3] is not None for call in calls))
            self.assertEqual([call[2] for call in calls], ["auto"] * 6)
            records = json.loads((out / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(len(records), 6)
            self.assertEqual({row["arm"] for row in records}, {"baseline", "auto"})
            self.assertEqual({row["experiment_arm"] for row in records}, {"baseline", "candidate"})
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["passed"])
            self.assertEqual(summary["consistency_errors"], [])
            self.assertIn(bench.LONG_MARKER.pattern, records[0]["configuration"]["markers"])
            self.assertEqual(len(list((out / "arms").glob("**/results.json"))), 6)

    def test_screen_calls_candidate_once_with_long_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            base, candidate = folder / "base.exe", folder / "candidate.exe"
            base.write_bytes(b"base"); candidate.write_bytes(b"candidate")
            core = SimpleNamespace(config=lambda *args, **kwargs: {"model_name": "fake-model"})
            captured = []

            def fake_run(core, args, arm, cfg, env, tasks, rnd, rows):
                captured.append((arm, tasks, rnd, args.output))
                Path(cfg["log"]).write_text("gfx1100 IQ auto 16-lane down\ngfx1100 fast KV streaming\nPF marker", encoding="utf-8")
                rows.append({"arm": arm, "task": "long", "round": rnd, "valid": True, "differences": []})

            out = folder / "screen"
            with patch.object(bench, "BASELINE", base), patch.object(bench, "sha", side_effect=[bench.BASELINE_SHA256, "C" * 64]), \
                 patch.object(bench.swift, "load_core", return_value=core), patch.object(bench.swift, "supported_model", return_value=True), \
                 patch.object(bench.swift, "existing_strata", return_value=False), patch.object(bench.os, "name", "nt"), \
                 patch.object(bench.swift, "candidate_config", return_value=({"exe": str(candidate), "cache_dir": str(out / "arms" / "round-01-candidate" / "cache"),
                     "log": str(out / "arms" / "round-01-candidate" / "worker.log")}, {})), \
                 patch.object(bench.iq, "run_arm", side_effect=fake_run):
                with redirect_stdout(StringIO()):
                    self.assertEqual(bench.main(["--model-key", "GSQ", "--engine", str(candidate), "--candidate-env", "STRATA_DF_PLE=1",
                                                 "--marker", "PF marker", "--marker", "GU marker",
                                                 "--output", str(out), "--screen"]), 2)
            self.assertEqual(len(captured), 1)
            arm, tasks, rnd, run_output = captured[0]
            self.assertEqual((arm, rnd), ("auto", 1))
            self.assertEqual(tasks[0][0], "long")
            self.assertIsNotNone(tasks[0][3])
            self.assertTrue((run_output / "results.json").is_file())
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["screen_only"])
            self.assertFalse(summary["passed"])
            self.assertFalse(summary["records"][0]["valid"])

    def test_short_three_round_summary_and_screen_without_kv_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            base, candidate = folder / "base.exe", folder / "candidate.exe"
            base.write_bytes(b"base"); candidate.write_bytes(b"candidate")
            core = SimpleNamespace(config=lambda *args, **kwargs: {"model_name": "fake-model"})

            def fake_run(core, args, arm, cfg, env, tasks, rnd, rows):
                is_candidate = Path(cfg["exe"]) != base
                self.assertEqual(cfg["env"].get("STRATA_GFX1100_PF_TILE"), "4" if is_candidate else None)
                self.assertEqual(cfg["env"].get("STRATA_RDNA_PAIR"), "1" if is_candidate else None)
                self.assertEqual(cfg["env"]["STRATA_GFX1100_KV_FAST"], "1")
                self.assertNotIn("STRATA_PREFILL_TIMING", cfg["env"])
                self.assertEqual(env.get("STRATA_RDNA_PAIR"), "1" if is_candidate else None)
                self.assertNotIn("STRATA_VERIFY_DEVICE_PLAN", env)
                # Short-task logs intentionally omit the KV marker.
                Path(cfg["log"]).write_text("gfx1100 IQ auto 16-lane down\n" +
                    ("PF tile marker\nGU fixed marker\n" if is_candidate else ""), encoding="utf-8")
                for task, prompt, seed, _ in tasks:
                    digest = hashlib.sha256(f"{rnd}:{task}".encode()).hexdigest()
                    rows.append({"arm": arm, "round": rnd, "task": task, "seed": seed,
                        "valid": True, "differences": [], "prompt_sha256": digest, "answer_sha256": digest,
                        "reasoning_sha256": digest, "usage": {"prompt_tokens": 100, "completion_tokens": 10},
                        "timings": {"cache_n": 0, "prompt_n": 100, "prompt_ms": 10,
                                    "predicted_n": 10, "predicted_ms": 10},
                        "worker_metrics": {"expert_cache_slots": 9000}, "decode_tok_s": 1000,
                        "cache_dir": str(Path(cfg["cache_dir"]))})

            def make_cfg(core, key, mode, value, work, **kwargs):
                exe = Path(kwargs["engine"])
                return ({"exe": str(exe), "cache_dir": str(work / "cache"), "log": str(work / "worker.log"),
                        "env": {"STRATA_GFX1100_PF_TILE": "0", "STRATA_GFX1100_GU_FIXED": "0",
                                "STRATA_GFX1100_KV_FAST": "0", "STRATA_VERIFY_DEVICE_PLAN": "1",
                                "STRATA_DF_PLE": "0", "STRATA_RDNA_PAIR": "0",
                                "STRATA_PREFILL_TIMING": "1"}},
                        {"STRATA_VERIFY_DEVICE_PLAN": "1", "STRATA_RDNA_PAIR": "0",
                         "STRATA_GFX1100_GU_FIXED": "1", "STRATA_PREFILL_TIMING": "1"})

            def run_with_patches(out, extra):
                with patch.object(bench, "BASELINE", base), \
                     patch.object(bench, "sha", side_effect=lambda path: bench.BASELINE_SHA256 if Path(path) == base else "C" * 64), \
                     patch.object(bench.swift, "load_core", return_value=core), \
                     patch.object(bench.swift, "supported_model", return_value=True), \
                     patch.object(bench.swift, "existing_strata", return_value=False), \
                     patch.object(bench.os, "name", "nt"), \
                     patch.object(bench.swift, "candidate_config", side_effect=make_cfg), \
                     patch.object(bench.iq, "run_arm", side_effect=fake_run):
                    with redirect_stdout(StringIO()):
                        return bench.main(["--model-key", "swift", "--suite", "short", "--engine", str(candidate),
                            "--candidate-env", "STRATA_GFX1100_PF_TILE=4", "--candidate-env", "STRATA_RDNA_PAIR=1",
                            "--marker", "PF tile marker", "--marker", "GU fixed marker", "--output", str(out), *extra])

            out = folder / "short-run"
            self.assertEqual(run_with_patches(out, ["--run"]), 0)
            results = json.loads((out / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(len(results), 18)
            self.assertEqual({r["task"] for r in results}, set(bench.swift.task_name(i, "workload") for i in range(3)))
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["passed"])
            self.assertEqual(summary["consistency_errors"], [])
            self.assertNotIn(bench.LONG_MARKER.pattern, results[0]["configuration"]["markers"])

            screen = folder / "short-screen"
            self.assertEqual(run_with_patches(screen, ["--screen"]), 0)
            screen_results = json.loads((screen / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(len(screen_results), 3)
            self.assertTrue(all(r["valid"] for r in screen_results))
            self.assertNotIn(bench.LONG_MARKER.pattern, screen_results[0]["configuration"]["markers"])


if __name__ == "__main__":
    unittest.main()
