import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch


SCRIPT = Path(__file__).with_name("launch_gsq_mixed.py")
SPEC = importlib.util.spec_from_file_location("launch_gsq_mixed", SCRIPT)
gsq = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gsq)


class FakeCore:
    ENV = {"PATH": "runtime", "STRATA_DATA_DIR": "deployment-state",
           "STRATA_API_KEY": "must-not-leak", "STRATA_MONITOR_KEY": "also-secret",
           "OPENAI_API_KEY": "secret", "STRATA_EXP_MODE": "9", "STRATA_SPEC_COST": "1",
           "STRATA_GFX1100_GSQ_DOWN16": "0", "STRATA_GFX1100_IQ3_DOWN16": "0"}
    PY = Path("C:/deploy/runtime/python/python.exe")
    ROC = Path("C:/deploy/runtime/rocm")
    FRONT = Path("C:/deploy/frontend")
    key_reads = 0

    @staticmethod
    def config(key, ctx, spec, effort):
        return {"model_name": gsq.MODEL_NAME if key == "GSQ" else "other",
                "exe": "C:/deploy/bin/strata.exe", "cwd": "C:/deploy/bin",
                "args": ["--max-context", str(ctx), "--spec", str(spec),
                         "--vram-reserve-mib", "2048", "--expert-cache", "auto"]}

    @classmethod
    def read_api_key(cls):
        cls.key_reads += 1
        return "unused-test-key"


class LaunchGSQMixedTests(unittest.TestCase):
    def test_fixed_configuration_and_clean_environment(self):
        cfg = gsq.make_config(FakeCore)
        env = gsq.clean_environment(FakeCore)
        self.assertEqual(cfg["model_name"], gsq.MODEL_NAME)
        self.assertEqual(Path(cfg["exe"]), gsq.ENGINE)
        args = cfg["args"]
        for flag, expected in (("--max-context", "262144"), ("--spec", "4"),
                               ("--vram-reserve-mib", "2048"), ("--expert-cache", "10240"),
                               ("--suffix-draft", "0")):
            self.assertEqual(args[args.index(flag) + 1], expected)
        self.assertEqual(env["STRATA_GFX1100_GSQ_DOWN16"], "1")
        self.assertEqual(env["STRATA_GFX1100_IQ3_DOWN16"], "1")
        for name in (*gsq.SECRET_ENV, "STRATA_EXP_MODE", "STRATA_SPEC_COST"):
            self.assertNotIn(name, env)

    def test_rejects_any_non_exact_model_name(self):
        class BadCore(FakeCore):
            @staticmethod
            def config(key, ctx, spec, effort):
                cfg = FakeCore.config(key, ctx, spec, effort)
                cfg["model_name"] = gsq.MODEL_NAME + "-renamed"
                return cfg
        with self.assertRaisesRegex(RuntimeError, "精确名称"):
            gsq.make_config(BadCore)

    def test_pending_hash_fails_before_process_check_or_key_read(self):
        FakeCore.key_reads = 0
        with tempfile.TemporaryDirectory() as tmp:
            engine = Path(tmp) / "strata.exe"
            engine.write_bytes(b"pending hash fake binary")
            with patch.object(gsq, "load_core", return_value=FakeCore), \
                 patch.object(gsq, "ENGINE", engine), \
                 patch.object(gsq, "ENGINE_SHA256", "PENDING"), \
                 patch.object(gsq, "existing_strata", side_effect=AssertionError("process check too early")), \
                 redirect_stdout(StringIO()):
                with self.assertRaisesRegex(RuntimeError, "尚未验收"):
                    gsq.main(["--serve"])
        self.assertEqual(FakeCore.key_reads, 0)

    def test_hash_validation_accepts_matching_fake_binary(self):
        payload = b"temporary fake strata binary for hash test"
        with tempfile.TemporaryDirectory() as tmp:
            engine = Path(tmp) / "strata.exe"
            engine.write_bytes(payload)
            expected = gsq.hashlib.sha256(payload).hexdigest().upper()
            self.assertEqual(gsq.validate_engine(engine, expected), engine.resolve())

    def test_hash_validation_rejects_mismatching_fake_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = Path(tmp) / "strata.exe"
            engine.write_bytes(b"temporary fake binary with wrong digest")
            with self.assertRaisesRegex(RuntimeError, "SHA256"):
                gsq.validate_engine(engine, "0" * 64)

    def test_dry_run_does_not_check_engine_process_port_or_read_key(self):
        FakeCore.key_reads = 0
        output = StringIO()
        with patch.object(gsq, "load_core", return_value=FakeCore), \
             patch.object(gsq, "validate_engine", side_effect=AssertionError("dry-run hashed engine")), \
             patch.object(gsq, "existing_strata", side_effect=AssertionError("dry-run checked process")), \
             patch.object(gsq.socket, "socket", side_effect=AssertionError("dry-run checked port")), \
             redirect_stdout(output):
            self.assertEqual(gsq.main(["--dry-run"]), 0)
        plan = json.loads(output.getvalue())
        self.assertFalse(plan["would_start_service"])
        self.assertEqual(plan["host"], "127.0.0.1")
        self.assertEqual(plan["port"], 18993)
        for secret in FakeCore.ENV.values():
            if secret in {"must-not-leak", "also-secret", "secret"}:
                self.assertNotIn(secret, output.getvalue())
        self.assertEqual(FakeCore.key_reads, 0)

    def test_invalid_cli_cannot_fall_through_to_serve(self):
        with patch.object(gsq, "load_core", side_effect=AssertionError("parsed too late")):
            with self.assertRaises(SystemExit):
                gsq.main([])
            with self.assertRaises(SystemExit):
                gsq.main(["--serve", "--dry-run"])


if __name__ == "__main__":
    unittest.main()
