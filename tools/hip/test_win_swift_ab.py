import importlib.util
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("win_swift_ab.py")
SPEC = importlib.util.spec_from_file_location("win_swift_ab", SCRIPT)
ab = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ab)


class FakeCore:
    ENV = {"PATH": "runtime", "STRATA_DATA_DIR": "production-state",
           "STRATA_API_KEY": "must-not-leak", "STRATA_SPEC_COST": "1"}
    PY = Path("C:/deploy/runtime/python/python.exe")
    FRONT = Path("C:/deploy/frontend")

    @staticmethod
    def config(key, ctx, spec, effort):
        return {"model_name": (ab.GSQ_MODEL_NAME if key == "GSQ" else "Swift 1.5 test"), "exe": "C:/deploy/bin/strata.exe", "cwd": "C:/deploy/bin",
                "args": ["--max-context", str(ctx), "--spec", str(spec), "--expert-cache", "auto",
                         "--vram-reserve-mib", "2048", "--mtp-q4", "proj"], "env": {}}


class WinSwiftABTests(unittest.TestCase):
    def test_model_identity_accepts_swift_and_exact_gsq_only(self):
        self.assertTrue(ab.supported_model("swift", "Swift 1.5 test"))
        self.assertTrue(ab.supported_model("GSQ", ab.GSQ_MODEL_NAME))
        self.assertFalse(ab.supported_model("other", ab.GSQ_MODEL_NAME))
        self.assertFalse(ab.supported_model("GSQ", "Qwen4-35B-A3B-GSQ"))
        self.assertFalse(ab.supported_model("other", "Other model"))

    def test_gsq_config_passes_candidate_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg, _ = ab.candidate_config(FakeCore, "GSQ", "reserve-mib", 1500, Path(tmp))
            self.assertEqual(cfg["model_name"], ab.GSQ_MODEL_NAME)

    def test_core_reader_skips_top_level_side_effects(self):
        with tempfile.TemporaryDirectory() as tmp:
            core = Path(tmp) / "core.py"
            marker = Path(tmp) / "should-not-exist"
            core.write_text(
                "from pathlib import Path\nimport os,sys,json,re\n"
                "ROOT=Path(__file__).resolve().parent\nMODELS=ROOT/'models'\nFRONT=ROOT/'frontend'\n"
                "ROC=ROOT/'runtime/rocm'\nPY=ROOT/'runtime/python/python.exe'\n"
                "ENV=dict(os.environ,PATH='x')\n\n"
                "def config(key,ctx=1,spec=1,effort='xhigh'):\n"
                " return {'model_name':'Swift','args':['--max-context',str(ctx),'--spec',str(spec),"
                "'--vram-reserve-mib','2048'],'env':{}}\n"
                f"Path({str(marker)!r}).touch()\n", encoding="utf-8")
            loaded = ab.load_core(core)
            self.assertFalse(marker.exists())
            self.assertEqual(loaded.config("swift", 262144, 4, "xhigh")["model_name"], "Swift")

    def test_dry_run_does_not_block_on_existing_service_check(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch
        from contextlib import redirect_stdout
        from io import StringIO
        with patch.object(ab, "load_core", return_value=FakeCore), \
             patch.object(ab, "existing_strata", side_effect=AssertionError("dry-run checked processes")), \
             redirect_stdout(StringIO()):
            self.assertEqual(ab.main(["--model-key", "swift", "--reserve-mib", "1500"]), 0)

    def test_combined_dry_run_reports_the_real_two_arm_configuration(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch
        import json
        with tempfile.TemporaryDirectory() as tmp:
            engine = Path(tmp) / "strata.exe"
            engine.write_bytes(b"STRATA_GFX1100_IQ3_DOWN16")
            output = StringIO()
            with patch.object(ab, "load_core", return_value=FakeCore), redirect_stdout(output):
                self.assertEqual(ab.main(["--model-key", "swift", "--combined", "--engine", str(engine)]), 0)
            plan = json.loads(output.getvalue())
            self.assertEqual(plan["arms"]["baseline"]["exe"], "C:/deploy/bin/strata.exe")
            self.assertEqual(plan["arms"]["baseline"]["reserve_mib"], 2048)
            self.assertFalse(plan["arms"]["baseline"]["iq3_down16"])
            self.assertEqual(Path(plan["arms"]["candidate"]["exe"]), engine.resolve())
            self.assertEqual(plan["arms"]["candidate"]["reserve_mib"], 768)
            self.assertTrue(plan["arms"]["candidate"]["iq3_down16"])

    def test_fixed_slots_is_restricted_to_iq3_down_cli_mode(self):
        from unittest.mock import patch
        with patch.object(ab, "load_core", side_effect=AssertionError("validation should happen first")):
            with self.assertRaises(SystemExit):
                ab.main(["--model-key", "swift", "--reserve-mib", "768", "--fixed-slots", "9213"])
            with tempfile.TemporaryDirectory() as tmp:
                engine = Path(tmp) / "strata.exe"
                engine.write_bytes(b"test")
                with self.assertRaises(SystemExit):
                    ab.main(["--model-key", "swift", "--combined", "--engine", str(engine),
                             "--fixed-slots", "9213"])
            with self.assertRaises(SystemExit):
                ab.main(["--model-key", "swift", "--iq3-down", "--engine", "x.exe",
                         "--baseline-reserve-mib", "512"])

    def test_dry_run_arm_modes_and_no_suffix_draft_match_requested_plan(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch
        import json
        with tempfile.TemporaryDirectory() as tmp:
            engine = Path(tmp) / "new-strata.exe"
            engine.write_bytes(b"STRATA_GFX1100_IQ3_DOWN16")
            for extra, expected_base, base_on, candidate_on in (
                ([], "new-strata.exe", False, True),
                (["--deployed-baseline"], "strata.exe", False, True),
                (["--aa"], "new-strata.exe", False, False),
            ):
                output = StringIO()
                with patch.object(ab, "load_core", return_value=FakeCore), redirect_stdout(output):
                    self.assertEqual(ab.main(["--model-key", "swift", "--iq3-down", "--engine", str(engine),
                                              "--fixed-slots", "9213", "--no-suffix-draft", *extra]), 0)
                plan = json.loads(output.getvalue())
                self.assertEqual(Path(plan["arms"]["baseline"]["exe"]).name, expected_base)
                self.assertEqual(plan["arms"]["baseline"]["iq3_down16"], base_on)
                self.assertEqual(plan["arms"]["candidate"]["iq3_down16"], candidate_on)
                self.assertEqual(plan["arms"]["baseline"]["suffix_draft"], "0")
                self.assertEqual(plan["arms"]["candidate"]["suffix_draft"], "0")
                self.assertEqual(plan["arms"]["baseline"]["expert_cache_budget_blobs"], "9213")

    def test_actual_run_uses_single_planned_configuration_for_each_arm(self):
        from unittest.mock import patch
        from contextlib import redirect_stdout
        from io import StringIO
        import hashlib, json
        with tempfile.TemporaryDirectory() as tmp:
            engine = Path(tmp) / "new-strata.exe"
            engine.write_bytes(b"STRATA_GFX1100_IQ3_DOWN16")
            cases = (
                ([], "new-strata.exe", "new-strata.exe", [False, True]),
                (["--deployed-baseline"], "strata.exe", "new-strata.exe", [False, True]),
                (["--aa"], "new-strata.exe", "new-strata.exe", [False, False]),
            )
            for case_no, (extra, expected_base, expected_candidate, on_values) in enumerate(cases):
                captured = []
                def fake_arm(core, arm, round_no, seed, prompt, run_dir, cfg, env, iq3_required=False):
                    captured.append((arm, Path(cfg["exe"]).name, env.get("STRATA_GFX1100_IQ3_DOWN16"),
                                     cfg["cwd"], cfg["args"][cfg["args"].index("--suffix-draft") + 1]))
                    rate = 12.0 if env.get("STRATA_GFX1100_IQ3_DOWN16") == "1" else 10.0
                    return {"seed": seed, "answer_sha256": "a", "reasoning_sha256": "r",
                            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                            "usage": {"completion_tokens": 100}, "decode_tok_s": rate,
                            "timings": {"predicted_n": 100, "predicted_ms": 10000 / rate},
                            "worker_metrics": {"iq3_down16": "IQ3_S 16-lane down" if iq3_required else None,
                                               "expert_cache_slots": 77},
                            "configuration": ab.arm_metadata(cfg, env)}
                out = Path(tmp) / ("out" + str(case_no))
                with patch.object(ab, "load_core", return_value=FakeCore), patch.object(ab, "arm_once", side_effect=fake_arm), redirect_stdout(StringIO()):
                    rc = ab.main(["--model-key", "swift", "--iq3-down", "--engine", str(engine),
                                  "--fixed-slots", "9213", "--no-suffix-draft", "--output", str(out), "--run", *extra])
                self.assertEqual(len(captured), 6)
                for arm_name, exe, on, cwd, suffix in captured:
                    expected = expected_base if arm_name == "baseline" else expected_candidate
                    self.assertEqual(exe, expected)
                    if expected == "new-strata.exe":
                        self.assertEqual(Path(cwd), engine.resolve().parent)
                    else:
                        self.assertEqual(Path(cwd).name, "bin")
                    self.assertEqual(on == "1", on_values[0 if arm_name == "baseline" else 1])
                    self.assertEqual(suffix, "0")
                if "--aa" in extra:
                    self.assertEqual(rc, 2)
                    self.assertFalse(json.loads((out / "summary.json").read_text(encoding="utf-8"))["passed"])
                else:
                    self.assertEqual(rc, 0)

    def test_candidate_is_isolated_and_keeps_context_mtp(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            cfg, env = ab.candidate_config(FakeCore, "swift", "exp-mode", 9, work)
            self.assertEqual(cfg["args"][cfg["args"].index("--max-context") + 1], "262144")
            self.assertEqual(cfg["args"][cfg["args"].index("--spec") + 1], "4")
            self.assertEqual(cfg["args"][cfg["args"].index("--vram-reserve-mib") + 1], "2048")
            self.assertEqual(env["STRATA_EXP_MODE"], "9")
            self.assertNotIn("STRATA_SPEC_COST", env)
            self.assertNotIn("STRATA_API_KEY", env)
            self.assertEqual(cfg["cache_dir"], str(work / "cache"))
            self.assertEqual(cfg["args"][cfg["args"].index("--vram-reserve-mib") + 1], "2048")

    def test_candidate_options_are_mutually_exclusive(self):
        parser = ab.argparse.ArgumentParser()
        group = parser.add_mutually_exclusive_group(required=True)
        group.add_argument("--reserve-mib", type=int)
        group.add_argument("--exp-mode", type=int)
        group.add_argument("--spec-cost", action="store_true")
        with self.assertRaises(SystemExit):
            parser.parse_args(["--reserve-mib", "1500", "--spec-cost"])

    def test_iq3_down_requires_engine_marker_and_clears_other_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = Path(tmp) / "strata.exe"
            engine.write_bytes(b"stub STRATA_GFX1100_IQ3_DOWN16 build")
            cfg, env = ab.candidate_config(FakeCore, "swift", "iq3-down", 1, Path(tmp), engine=engine,
                                           baseline_reserve=768, fixed_slots=9213)
            self.assertEqual(Path(cfg["exe"]), engine.resolve())
            self.assertEqual(cfg["cwd"], str(engine.resolve().parent))
            self.assertEqual(env["STRATA_GFX1100_IQ3_DOWN16"], "1")
            self.assertEqual(cfg["args"][cfg["args"].index("--vram-reserve-mib") + 1], "768")
            self.assertEqual(cfg["args"][cfg["args"].index("--expert-cache") + 1], "9213")
            self.assertNotIn("STRATA_SPEC_COST", env)
            self.assertNotIn("STRATA_EXP_MODE", env)
            cfg, env = ab.candidate_config(FakeCore, "swift", "spec-cost", 1, Path(tmp))
            self.assertNotIn("STRATA_GFX1100_IQ3_DOWN16", env)
            self.assertEqual(env["STRATA_SPEC_COST"], "1")
            base, base_env = ab.candidate_config(FakeCore, "swift", "reserve-mib", 2048,
                                                 Path(tmp), engine=engine, baseline_reserve=768, fixed_slots=9213)
            self.assertEqual(base["exe"], str(engine.resolve()))
            self.assertEqual(base["cwd"], str(engine.resolve().parent))
            self.assertNotIn("STRATA_GFX1100_IQ3_DOWN16", base_env)
            self.assertEqual(base["args"][base["args"].index("--expert-cache") + 1], "9213")

            deployed, off_env = ab.candidate_config(FakeCore, "swift", "reserve-mib", 2048, Path(tmp))
            combined, on_env = ab.candidate_config(FakeCore, "swift", "combined", 768, Path(tmp), engine=engine)
            self.assertEqual(deployed["exe"], "C:/deploy/bin/strata.exe")
            self.assertEqual(deployed["args"][deployed["args"].index("--vram-reserve-mib") + 1], "2048")
            self.assertNotIn("STRATA_GFX1100_IQ3_DOWN16", off_env)
            self.assertEqual(combined["exe"], str(engine.resolve()))
            self.assertEqual(combined["args"][combined["args"].index("--vram-reserve-mib") + 1], "768")
            self.assertEqual(on_env["STRATA_GFX1100_IQ3_DOWN16"], "1")

    def test_every_round_has_a_distinct_prompt_across_three_task_types(self):
        prompts = [ab.prompt_for_round(i) for i in range(9)]
        self.assertEqual(len(set(prompts)), len(prompts))
        self.assertIn("×", prompts[0])
        self.assertIn("def f(n)", prompts[1])
        self.assertIn("用中文", prompts[2])
        workloads = [ab.workload_prompt_for_round(i) for i in range(3)]
        self.assertIn("LRUCache", workloads[0])
        self.assertIn("应用题", workloads[1])
        self.assertIn("ARCHIVE-7Q4M-0002-29ZX", workloads[2])
        self.assertEqual(ab.prompt_for_suite(0, "default"), ab.prompt_for_round(0))
        self.assertEqual(ab.prompt_for_suite(0, "workload"), workloads[0])

    def test_stream_rejects_empty_answer_before_hashing(self):
        import json
        class Response:
            def __enter__(self):
                return iter([b"data: " + json.dumps({"choices": [{"delta": {"content": ""}, "finish_reason": "stop"}]}).encode() + b"\n",
                             b"data: [DONE]\n"])
            def __exit__(self, *args):
                return False
        class Opener:
            def open(self, *args, **kwargs):
                self.request = args[0]
                return Response()
        opener = Opener()
        with self.assertRaisesRegex(RuntimeError, "空答案"):
            ab.stream_completion(opener, "http://127.0.0.1", "m", 42, "prompt")
        self.assertNotIn("max_tokens", json.loads(opener.request.data))

    def test_worker_log_metrics_are_required_and_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "worker.log"
            log.write_text("expert cache 123 slots, 4.50 GiB of VRAM\n"
                           "strata verify: window up to 4 tokens (100% VRAM resident: zero-doorbell graph)\n"
                           "strata serve: 512 MiB of VRAM free with everything loaded\n", encoding="utf-8")
            self.assertEqual(ab.parse_worker_metrics(log), {"expert_cache_slots": 123,
                "zero_doorbell": "100% VRAM resident: zero-doorbell graph", "iq3_down16": None,
                "gsq_mixed_down16": None, "non_finite_logits": None,
                "vram_free_mib": 512})
            with log.open("a", encoding="utf-8") as f:
                f.write("IQ3_S 16-lane down\n")
            self.assertEqual(ab.parse_worker_metrics(log)["iq3_down16"], "IQ3_S 16-lane down")
            with log.open("a", encoding="utf-8") as f:
                f.write("GSQ mixed 16-lane down\nnon-finite logits detected; retrying\n")
            metrics = ab.parse_worker_metrics(log)
            self.assertEqual(metrics["gsq_mixed_down16"], "GSQ mixed 16-lane down")
            self.assertTrue(metrics["non_finite_logits"])

    def test_gsq_mixed_configuration_is_candidate_only_and_requires_both_markers(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch
        import json
        with tempfile.TemporaryDirectory() as tmp:
            engine = Path(tmp) / "strata.exe"
            engine.write_bytes(b"STRATA_GFX1100_IQ3_DOWN16 STRATA_GFX1100_GSQ_DOWN16")
            with patch.object(ab, "load_core", return_value=FakeCore), redirect_stdout(StringIO()) as output:
                self.assertEqual(ab.main(["--model-key", "GSQ", "--gsq-mixed", "--engine", str(engine),
                                          "--fixed-slots", "10240", "--deployed-baseline",
                                          "--no-suffix-draft"]), 0)
            plan = json.loads(output.getvalue())
            self.assertFalse(plan["arms"]["baseline"]["iq3_down16"])
            self.assertFalse(plan["arms"]["baseline"]["gsq_down16"])
            self.assertTrue(plan["arms"]["candidate"]["iq3_down16"])
            self.assertTrue(plan["arms"]["candidate"]["gsq_down16"])
            self.assertEqual(plan["arms"]["baseline"]["exe"], "C:/deploy/bin/strata.exe")
            self.assertEqual(plan["arms"]["baseline"]["expert_cache_budget_blobs"], "10240")
            self.assertEqual(plan["arms"]["candidate"]["expert_cache_budget_blobs"], "10240")
            self.assertEqual(plan["arms"]["baseline"]["suffix_draft"], "0")
            self.assertEqual(plan["arms"]["candidate"]["suffix_draft"], "0")
            with self.assertRaises(SystemExit):
                ab.main(["--model-key", "GSQ", "--gsq-mixed", "--engine", str(engine), "--aa"])
            with self.assertRaises(SystemExit):
                ab.main(["--model-key", "swift", "--gsq-mixed", "--engine", str(engine)])
            with self.assertRaises(ValueError):
                ab.candidate_config(FakeCore, "GSQ", "gsq-mixed", 1, Path(tmp), engine=Path(tmp) / "bad.exe")

    def test_gsq_mixed_real_run_records_both_arm_metadata_without_starting_service(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch
        import hashlib, json
        with tempfile.TemporaryDirectory() as tmp:
            engine = Path(tmp) / "strata.exe"
            engine.write_bytes(b"STRATA_GFX1100_IQ3_DOWN16 STRATA_GFX1100_GSQ_DOWN16")
            seen = []
            def fake_arm(core, arm, round_no, seed, prompt, run_dir, cfg, env, iq3_required=False):
                seen.append((arm, dict(env), ab.arm_metadata(cfg, env)))
                rate = 12.0 if iq3_required else 10.0
                return {"seed": seed, "answer_sha256": "a", "reasoning_sha256": "r",
                        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                        "usage": {"completion_tokens": 100}, "decode_tok_s": rate,
                        "timings": {"predicted_n": 100, "predicted_ms": 10000 / rate},
                        "worker_metrics": {"iq3_down16": "IQ3_S 16-lane down" if iq3_required else None,
                                           "gsq_mixed_down16": "GSQ mixed 16-lane down" if iq3_required else None,
                                           "expert_cache_slots": 88},
                        "configuration": ab.arm_metadata(cfg, env)}
            out = Path(tmp) / "run"
            with patch.object(ab, "load_core", return_value=FakeCore), \
                 patch.object(ab, "arm_once", side_effect=fake_arm), redirect_stdout(StringIO()):
                rc = ab.main(["--model-key", "GSQ", "--gsq-mixed", "--engine", str(engine),
                              "--fixed-slots", "10240", "--deployed-baseline", "--no-suffix-draft",
                              "--rounds", "3", "--output", str(out), "--run"])
            self.assertEqual(rc, 0)
            self.assertEqual(len(seen), 6)
            for arm, env, metadata in seen:
                expected = arm == "candidate"
                self.assertEqual(env.get("STRATA_GFX1100_IQ3_DOWN16") == "1", expected)
                self.assertEqual(env.get("STRATA_GFX1100_GSQ_DOWN16") == "1", expected)
                self.assertEqual(metadata["iq3_down16"], expected)
                self.assertEqual(metadata["gsq_down16"], expected)
                self.assertEqual(metadata["expert_cache_budget_blobs"], "10240")
                self.assertEqual(metadata["suffix_draft"], "0")
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["candidate_mode"], "gsq-mixed")

    def test_grade_rejects_non_finite_even_when_present_on_baseline(self):
        rows = self.rows()
        rows[0]["worker_metrics"]["non_finite_logits"] = "non-finite logits"
        ok, reason = ab.grade(rows)
        self.assertFalse(ok)
        self.assertIn("non-finite", reason)

    @staticmethod
    def rows(candidate_rates=(12, 12, 12), candidate_hash="same"):
        rows = []
        for seed, bps, cps in zip((42, 2027, 314159), (10, 10, 10), candidate_rates):
            for arm, rate in (("baseline", bps), ("candidate", cps)):
                rows.append({"arm": arm, "seed": seed, "answer_sha256": candidate_hash if arm == "candidate" else "same",
                             "reasoning_sha256": "reason", "prompt_sha256": "prompt",
                             "decode_tok_s": rate, "usage": {"completion_tokens": 100},
                             "timings": {"predicted_n": 100, "predicted_ms": 10000 / rate},
                             "worker_metrics": {"iq3_down16": "IQ3_S 16-lane down" if arm == "candidate" else None}})
        return rows

    def test_grade_requires_matching_hashes_and_stable_gain(self):
        self.assertEqual(ab.grade(self.rows()), (True, "通过"))
        self.assertFalse(ab.grade(self.rows(candidate_hash="different"))[0])
        self.assertTrue(ab.grade(self.rows(candidate_rates=(12, 12, 9)))[0])
        self.assertFalse(ab.grade(self.rows(candidate_rates=(12, 9, 9)))[0])
        self.assertFalse(ab.grade(self.rows(candidate_rates=(10, 10, 10)))[0])
        mismatch = self.rows()
        mismatch[1]["usage"]["completion_tokens"] = 99
        self.assertFalse(ab.grade(mismatch)[0])
        self.assertTrue(ab.grade(self.rows(), candidate_mode="iq3-down")[0])
        no_marker = self.rows()
        no_marker[1]["worker_metrics"]["iq3_down16"] = None
        self.assertFalse(ab.grade(no_marker, candidate_mode="iq3-down")[0])
        mismatch_slots = self.rows()
        mismatch_slots[1]["worker_metrics"]["expert_cache_slots"] = 999
        self.assertFalse(ab.grade(mismatch_slots, candidate_mode="aa", require_fixed_slots=True)[0])
        self.assertFalse(ab.grade(self.rows(), candidate_mode="aa")[0])
        self.assertIn("A/A", ab.grade(self.rows(), candidate_mode="aa")[1])


if __name__ == "__main__":
    unittest.main()
