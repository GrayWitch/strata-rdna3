import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch


SCRIPT = Path(__file__).with_name("launch_ud_iq4.py")
SPEC = importlib.util.spec_from_file_location("launch_ud_iq4", SCRIPT)
ud4 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ud4)


class FakeCore:
    ENV = {"PATH": "runtime", "STRATA_API_KEY": "never-print-this",
           "STRATA_MONITOR_KEY": "secret-monitor", "OPENAI_API_KEY": "secret-openai",
           "STRATA_DATA_DIR": "deployed-data", "STRATA_EXP_MODE": "9",
           "STRATA_GFX1100_UD4": "0", "STRATA_GFX1100_KV_FAST": "0",
           "STRATA_DF_PLE": "0", "STRATA_GFX1100_IQ_AUTO": "1",
           "STRATA_ADAPT_OVERLAP": "1", "STRATA_ADAPT_OVERLAP_RESIDENT": "1",
           "STRATA_ADAPT_OVERLAP_SLOW_US": "900", "STRATA_PIN_BY_NEED": "1",
           "STRATA_PIN_BY_NEED_SKIP": "4", "STRATA_EXPERIMENT_SKIP": "1",
           "STRATA_TEST_RESIDENT": "1", "STRATA_TEST_SLOW_US": "30",
           "STRATA_ARENA_PIN_GIB": "99"}
    PY, ROC, FRONT = Path("C:/runtime/python.exe"), Path("C:/runtime/rocm"), Path("C:/frontend")
    key_reads = 0
    configured_key = None

    @staticmethod
    def config(key, ctx, spec, effort):
        FakeCore.configured_key = key
        return {"model_name": ud4.MODEL_NAME, "arch": ud4.EXPECTED_ARCH,
                "exe": "C:/deployed/strata.exe", "args": ["--pack", "unused", "--native", "unused",
                "--max-context", str(ctx), "--spec", str(spec), "--expert-cache", "auto",
                "--vram-reserve-mib", "auto"], "env": {"STRATA_TEST_SWITCH": "leak"}}

    @classmethod
    def read_api_key(cls):
        cls.key_reads += 1
        return "fake-test-key"


class FakeInspector:
    def __init__(self):
        self.temp = tempfile.TemporaryDirectory()
        self.table = Path(self.temp.name) / "native_experts.txt"
        self.write_rows()
        self.result = {"path": str(self.table), "found": True, "valid_40_layers": True,
                       "gguf_architecture": ud4.EXPECTED_GGUF_ARCH}

    def write_rows(self, pairs=None):
        pairs = pairs or [(23, 12)] * 40
        self.table.write_text("# layer gu down\n" + "\n".join(
            f"{i} {pair[0]} {pair[1]} 0 1" for i, pair in enumerate(pairs)) + "\n", encoding="utf-8")

    def inspect_pack(self, core, key):
        self.asserted_key = key
        return self.result


class LaunchUDIQ4Tests(unittest.TestCase):
    def setUp(self):
        self.inspector = FakeInspector()

    def tearDown(self):
        self.inspector.temp.cleanup()

    def test_fixed_model_settings_and_experiment_environment(self):
        cfg, _ = ud4.configure(FakeCore, self.inspector)
        self.assertEqual(self.inspector.asserted_key, ud4.MODEL_KEY)
        self.assertEqual(FakeCore.configured_key, ud4.MODEL_KEY)
        self.assertEqual(Path(cfg["exe"]), ud4.ENGINE)
        for flag, value in (("--max-context", str(ud4.CONTEXT)), ("--spec", str(ud4.SPEC)),
                            ("--expert-cache", "7000"), ("--suffix-draft", "0"),
                            ("--vram-reserve-mib", "2048")):
            self.assertEqual(cfg["args"][cfg["args"].index(flag) + 1], value)
        self.assertEqual(cfg["env"], {"STRATA_ARENA_PIN_GIB": "8"})
        env = ud4.clean_environment(FakeCore)
        self.assertEqual(env["STRATA_GFX1100_UD4"], "2")
        self.assertEqual(env["STRATA_GFX1100_KV_FAST"], "1")
        self.assertEqual(env["STRATA_DF_PLE"], "1")
        self.assertEqual(env["STRATA_ADAPT_OVERLAP"], "0")
        for key in (*ud4.SECRET_ENV, "STRATA_DATA_DIR", *ud4.EXPERIMENT_ENV):
            if key not in {"STRATA_GFX1100_UD4", "STRATA_GFX1100_KV_FAST",
                           "STRATA_DF_PLE", "STRATA_ADAPT_OVERLAP"}:
                self.assertNotIn(key, env)
        for key in ("STRATA_ADAPT_OVERLAP_RESIDENT", "STRATA_ADAPT_OVERLAP_SLOW_US",
                    "STRATA_PIN_BY_NEED", "STRATA_PIN_BY_NEED_SKIP", "STRATA_EXPERIMENT_SKIP",
                    "STRATA_TEST_RESIDENT", "STRATA_TEST_SLOW_US", "STRATA_ARENA_PIN_GIB"):
            self.assertNotIn(key, env)

    def test_rejects_invalid_expert_rows(self):
        rows = [[23, 12] for _ in range(40)]
        rows[5] = [16, 22]
        self.inspector.write_rows(rows)
        with self.assertRaisesRegex(RuntimeError, "GU_TYPE=23"):
            ud4.configure(FakeCore, self.inspector)

        rows[5] = [23, 12]
        rows[39] = [23, 12]
        lines = [f"{i} {p[0]} {p[1]} 0 1" for i, p in enumerate(rows)]
        lines[-1] = lines[0]
        self.inspector.table.write_text("\n".join(lines), encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "重复"):
            ud4.configure(FakeCore, self.inspector)

        self.inspector.write_rows()
        self.inspector.result["gguf_architecture"] = "wrong"
        with self.assertRaisesRegex(RuntimeError, "GGUF"):
            ud4.configure(FakeCore, self.inspector)

        self.inspector.result["gguf_architecture"] = ud4.EXPECTED_GGUF_ARCH
        self.inspector.result["found"] = False
        with self.assertRaisesRegex(RuntimeError, "未找到"):
            ud4.configure(FakeCore, self.inspector)

        self.inspector.result["found"] = True
        self.inspector.result["valid_40_layers"] = False
        with self.assertRaisesRegex(RuntimeError, "有效 40 层"):
            ud4.configure(FakeCore, self.inspector)

    def test_wrong_model_name_and_config_arch_rejected(self):
        class BadCore(FakeCore):
            @staticmethod
            def config(key, ctx, spec, effort):
                cfg = FakeCore.config(key, ctx, spec, effort)
                cfg["model_name"] += "-renamed"
                return cfg
        with self.assertRaisesRegex(RuntimeError, "model_name"):
            ud4.configure(BadCore, self.inspector)
        class BadArch(FakeCore):
            @staticmethod
            def config(key, ctx, spec, effort):
                cfg = FakeCore.config(key, ctx, spec, effort)
                cfg["arch"] = "wrong"
                return cfg
        with self.assertRaisesRegex(RuntimeError, "arch"):
            ud4.configure(BadArch, self.inspector)

    def test_dry_run_hashes_engine_without_reading_key_or_checking_process(self):
        output = StringIO()
        FakeCore.key_reads = 0
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "strata.exe"
            binary.write_bytes(b"dry-run real hash fixture")
            digest = hashlib.sha256(binary.read_bytes()).hexdigest().upper()
            launcher = ud4.load_launcher()
            launcher.ENGINE, launcher.ENGINE_SHA256 = binary, digest
            launcher.load_core = lambda: FakeCore
            launcher.inspect_pack = self.inspector.inspect_pack
            with patch.object(ud4, "ENGINE", binary), patch.object(ud4, "ENGINE_SHA256", digest), \
             patch.object(ud4, "load_launcher", return_value=launcher), \
             patch.object(ud4, "load_process_guard", side_effect=AssertionError("process check")), \
             patch.object(ud4.socket, "socket", side_effect=AssertionError("port check")), \
             redirect_stdout(output):
                self.assertEqual(ud4.main(["--dry-run"]), 0)
        plan = json.loads(output.getvalue())
        self.assertFalse(plan["would_start_service"])
        self.assertEqual(plan["engine_sha256"], digest)
        self.assertEqual(plan["suite"], "all")
        self.assertEqual(plan["environment"]["STRATA_GFX1100_UD4"], "2")
        self.assertEqual(plan["environment"]["STRATA_ADAPT_OVERLAP"], "0")
        self.assertEqual(plan["config_environment"], {"STRATA_ARENA_PIN_GIB": "8"})
        self.assertEqual(plan["vram_reserve_mib"], 2048)
        self.assertEqual(FakeCore.key_reads, 0)
        for secret in ("never-print-this", "secret-monitor", "secret-openai", "fake-test-key"):
            self.assertNotIn(secret, output.getvalue())

    def test_dry_run_rejects_engine_sha_mismatch(self):
        FakeCore.key_reads = 0
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "strata.exe"
            binary.write_bytes(b"dry-run wrong hash fixture")
            launcher = ud4.load_launcher()
            launcher.ENGINE, launcher.ENGINE_SHA256 = binary, "0" * 64
            launcher.load_core = lambda: FakeCore
            launcher.inspect_pack = self.inspector.inspect_pack
            with patch.object(ud4, "ENGINE", binary), patch.object(ud4, "ENGINE_SHA256", "0" * 64), \
                 patch.object(ud4, "load_launcher", return_value=launcher):
                with self.assertRaisesRegex(RuntimeError, "SHA256"):
                    ud4.main(["--dry-run"])
        self.assertEqual(FakeCore.key_reads, 0)

    def test_engine_hash_accepts_matching_bytes_and_rejects_wrong_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "strata.exe"
            binary.write_bytes(b"test engine bytes")
            expected = hashlib.sha256(binary.read_bytes()).hexdigest().upper()
            with patch.object(ud4, "ENGINE", binary), patch.object(ud4, "ENGINE_SHA256", expected):
                module = ud4.load_launcher()
                self.assertEqual(module.validate_engine(), binary.resolve())
                module.ENGINE_SHA256 = "0" * 64
                with self.assertRaisesRegex(RuntimeError, "SHA256"):
                    module.validate_engine()

    def test_serve_checks_guard_and_passes_core_to_key_loader(self):
        calls = []
        guard = lambda: calls.append("guard") or False
        fake_module = SimpleNamespace(
            load_core=lambda: FakeCore,
            validate_engine=lambda: Path("C:/isolated/strata.exe"),
            sha256_file=lambda path: "B" * 64,
            load_api_key=lambda core: calls.append(("key", core)) or "mock-serve-key",
            inspect_pack=self.inspector.inspect_pack,
        )
        class FakeSocket:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def bind(self, address): calls.append(("bind", address))
        class FakeProc:
            def wait(self): return 0
            def poll(self): return 0
        served_configs = []
        def fake_popen(command, **kwargs):
            config_path = Path(command[command.index("--config") + 1])
            served_configs.append(json.loads(config_path.read_text(encoding="utf-8")))
            return FakeProc()
        FakeCore.key_reads = 0
        with tempfile.TemporaryDirectory() as tmp, patch.object(ud4, "load_launcher", return_value=fake_module), \
             patch.object(ud4, "load_process_guard", return_value=guard), \
             patch.object(ud4.socket, "socket", return_value=FakeSocket()), \
             patch.object(ud4.tempfile, "gettempdir", return_value=tmp), \
             patch.object(ud4.time, "strftime", return_value="fixed-time"), \
             patch.object(ud4.subprocess, "Popen", side_effect=fake_popen) as popen, \
             redirect_stdout(StringIO()):
            self.assertEqual(ud4.main(["--serve"]), 0)
        self.assertEqual(calls[0], "guard")
        self.assertEqual(calls[1], ("bind", ("127.0.0.1", 18993)))
        self.assertEqual(calls[2], ("key", FakeCore))
        self.assertEqual(FakeCore.key_reads, 0)
        command = popen.call_args.args[0]
        self.assertIn("--offline", command)
        self.assertEqual(command[command.index("--parallel") + 1], "1")
        child_env = popen.call_args.kwargs["env"]
        self.assertEqual(child_env["STRATA_GFX1100_UD4"], "2")
        self.assertEqual(child_env["STRATA_GFX1100_KV_FAST"], "1")
        self.assertEqual(child_env["STRATA_DF_PLE"], "1")
        self.assertEqual(child_env["STRATA_ADAPT_OVERLAP"], "0")
        served_cfg = served_configs[0]
        self.assertEqual(served_cfg["env"], {"STRATA_ARENA_PIN_GIB": "8"})
        self.assertEqual(served_cfg["args"][served_cfg["args"].index("--vram-reserve-mib") + 1], "2048")

    def test_empty_api_key_refuses_unauthenticated_serve(self):
        core = SimpleNamespace(ENV=FakeCore.ENV, PY=FakeCore.PY, ROC=FakeCore.ROC,
                               FRONT=FakeCore.FRONT, config=FakeCore.config)
        calls = []
        fake_module = SimpleNamespace(
            load_core=lambda: core,
            validate_engine=lambda: Path("C:/isolated/strata.exe"),
            sha256_file=lambda path: "B" * 64,
            load_api_key=lambda received: calls.append(received) or "  ",
            inspect_pack=self.inspector.inspect_pack,
        )
        with patch.object(ud4, "load_launcher", return_value=fake_module), \
             patch.object(ud4, "load_process_guard", return_value=lambda: False), \
             patch.object(ud4.socket, "socket", return_value=type("Sock", (), {
                 "__enter__": lambda self: self, "__exit__": lambda self, *args: False,
                 "bind": lambda self, address: None})()), \
             patch.object(ud4.subprocess, "Popen", side_effect=AssertionError("must not launch")):
            with self.assertRaisesRegex(RuntimeError, "API key 为空"):
                ud4.main(["--serve"])
        self.assertEqual(calls, [core])

    def test_pending_sha_fails_before_process_check_or_key_read(self):
        with patch.object(ud4, "load_launcher", return_value=SimpleNamespace(
                load_core=lambda: FakeCore, inspect_pack=self.inspector.inspect_pack,
                validate_engine=lambda: (_ for _ in ()).throw(RuntimeError("尚未验收 SHA256")))), \
             patch.object(ud4, "load_process_guard", side_effect=AssertionError("process checked too early")):
            with self.assertRaisesRegex(RuntimeError, "SHA256"):
                ud4.main(["--serve"])
        self.assertEqual(FakeCore.key_reads, 0)

    def test_cli_rejects_both_modes(self):
        with patch.object(ud4, "load_launcher", side_effect=AssertionError("parsed too late")):
            with self.assertRaises(SystemExit):
                ud4.main([])
            with self.assertRaises(SystemExit):
                ud4.main(["--serve", "--dry-run"])
            with self.assertRaises(SystemExit):
                ud4.main(["--model-key", "other", "--dry-run"])


if __name__ == "__main__":
    unittest.main()
