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


SCRIPT = Path(__file__).with_name("launch_ud_xl.py")
SPEC = importlib.util.spec_from_file_location("launch_ud_xl", SCRIPT)
xl = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(xl)


class FakeCore:
    ENV = {"PATH": "runtime", "STRATA_API_KEY": "do-not-print", "STRATA_MONITOR_KEY": "secret",
           "OPENAI_API_KEY": "secret2", "STRATA_DATA_DIR": "deployed", "STRATA_GFX1100_UD4": "2",
           "STRATA_GFX1100_KV_FAST": "0", "STRATA_DF_PLE": "0", "STRATA_ADAPT_OVERLAP": "1",
           "STRATA_Q4F_BLOCKS": "384", "STRATA_Q4F": "0", "STRATA_Q4E": "0",
           "STRATA_Q4E_RG": "1", "STRATA_ADAPT_OVERLAP_RESIDENT": "1",
           "STRATA_ADAPT_OVERLAP_SLOW_US": "500", "STRATA_PIN_BY_NEED": "1",
           "STRATA_PIN_BY_NEED_SKIP": "5", "STRATA_UNRELATED_SKIP": "1"}
    PY, ROC, FRONT = Path("C:/runtime/python.exe"), Path("C:/runtime/rocm"), Path("C:/frontend")

    @staticmethod
    def config(key, ctx, spec, effort):
        FakeCore.key = key
        return {"model_name": xl.MODEL_NAME, "arch": xl.EXPECTED_ARCH,
                "exe": "C:/deploy/strata.exe", "args": ["--expert-cache", "auto",
                    "--max-context", str(ctx), "--prefill", "8192", "--vram-reserve-mib", "1",
                    "--spec", str(spec)], "env": {"STRATA_Q4E": "from-config", "OTHER": "removed"}}


class FakePack:
    def __init__(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "native_experts.txt"
        self.write()

    def write(self, pairs=None):
        if pairs is None:
            pairs = [pair for start, end, gu, down in xl.EXPECTED_LAYER_RANGES
                     for pair in [(gu, down)] * (end - start + 1)]
        self.path.write_text("# header\n" + "\n".join(
            f"{i} {gu} {down} 0 1" for i, (gu, down) in enumerate(pairs)) + "\n", encoding="utf-8")

    def probe(self, **updates):
        result = {"path": str(self.path), "found": True, "valid_40_layers": True,
                  "gguf_architecture": xl.EXPECTED_GGUF_ARCH}
        result.update(updates)
        return result


class LaunchUDXLTests(unittest.TestCase):
    def setUp(self):
        self.pack = FakePack()
        self.iq4 = xl.load_iq4()
        self.helper = SimpleNamespace(inspect_pack=lambda core, key: self.pack.probe(),
                                      clean_environment=lambda core, candidate=False:
                                          self.iq4.clean_environment(core))

    def tearDown(self):
        self.pack.temp.cleanup()

    def test_exact_model_parameters_and_environment(self):
        cfg, probe = xl.configure(FakeCore, self.helper)
        self.assertEqual(FakeCore.key, xl.MODEL_KEY)
        self.assertEqual(xl.MODEL_NAME, "Qwen4-35B-A3B-UD-Q4_K_XL-IQ4_NL")
        self.assertEqual(probe["ud_q4_xl_layer_types"]["ranges"], {
            "0-15": [12, 13], "16-23": [12, 14], "24-39": [13, 14]})
        args = cfg["args"]
        for flag, value in (("--expert-cache", "4800"), ("--max-context", "262144"),
                            ("--prefill", "2048"), ("--vram-reserve-mib", "2048"),
                            ("--spec", "4"), ("--suffix-draft", "0")):
            self.assertEqual(args[args.index(flag) + 1], value)
        self.assertEqual(cfg["env"], {"STRATA_ARENA_PIN_GIB": "8"})
        env = xl.clean_environment(FakeCore, self.helper)
        self.assertNotIn("STRATA_GFX1100_UD4", env)
        self.assertEqual(env["STRATA_GFX1100_KV_FAST"], "1")
        self.assertEqual(env["STRATA_DF_PLE"], "1")
        self.assertEqual(env["STRATA_ADAPT_OVERLAP"], "0")
        self.assertEqual(env["STRATA_Q4F_BLOCKS"], "256")
        for key in ("STRATA_Q4F", "STRATA_Q4E", "STRATA_Q4E_RG", "STRATA_ADAPT_OVERLAP_RESIDENT",
                    "STRATA_ADAPT_OVERLAP_SLOW_US", "STRATA_PIN_BY_NEED", "STRATA_PIN_BY_NEED_SKIP",
                    "STRATA_UNRELATED_SKIP", "STRATA_ARENA_PIN_GIB", "STRATA_API_KEY"):
            self.assertNotIn(key, env)

    def test_rejects_wrong_layer_range_format_and_missing_pack(self):
        bad = [(12, 13)] * 40
        bad[16] = (13, 14)
        self.pack.write(bad)
        with self.assertRaisesRegex(RuntimeError, "layer 16"):
            xl.configure(FakeCore, self.helper)
        with self.assertRaisesRegex(RuntimeError, "未找到"):
            xl.configure(FakeCore, SimpleNamespace(inspect_pack=lambda core, key: self.pack.probe(found=False)))
        with self.assertRaisesRegex(RuntimeError, "有效 40 层"):
            xl.configure(FakeCore, SimpleNamespace(inspect_pack=lambda core, key: self.pack.probe(valid_40_layers=False)))
        with self.assertRaisesRegex(RuntimeError, "GGUF"):
            xl.configure(FakeCore, SimpleNamespace(inspect_pack=lambda core, key: self.pack.probe(gguf_architecture="wrong")))

    def test_duplicate_and_incomplete_layers_rejected(self):
        lines = [f"{i} 12 13 0 1" for i in range(40)]
        lines[-1] = lines[0]
        self.pack.path.write_text("\n".join(lines), encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "重复"):
            xl.validate_layer_table(self.pack.probe())
        self.pack.path.write_text("0 12 13 0 1\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "0..39"):
            xl.validate_layer_table(self.pack.probe())

    def test_rejects_wrong_model_name_or_arch(self):
        class BadName:
            config = staticmethod(lambda *args, **kwargs: {"model_name": "other", "arch": xl.EXPECTED_ARCH})
        with self.assertRaisesRegex(RuntimeError, "model_name"):
            xl.configure(BadName, self.helper)
        class BadArch:
            config = staticmethod(lambda *args, **kwargs: {"model_name": xl.MODEL_NAME, "arch": "wrong"})
        with self.assertRaisesRegex(RuntimeError, "arch"):
            xl.configure(BadArch, self.helper)

    def test_engine_hash_matching_and_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "strata.exe"
            binary.write_bytes(b"xl engine hash fixture")
            helper = SimpleNamespace(sha256_file=lambda path: hashlib.sha256(path.read_bytes()).hexdigest().upper())
            digest = helper.sha256_file(binary)
            with patch.object(xl, "ENGINE", binary), patch.object(xl, "ENGINE_SHA256", digest):
                self.assertEqual(xl.validate_engine(helper), binary.resolve())
            with patch.object(xl, "ENGINE", binary), patch.object(xl, "ENGINE_SHA256", "0" * 64):
                with self.assertRaisesRegex(RuntimeError, "SHA256"):
                    xl.validate_engine(helper)

    def test_dry_run_hashes_engine_without_key_or_service(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "strata.exe"
            binary.write_bytes(b"dry run xl fixture")
            digest = hashlib.sha256(binary.read_bytes()).hexdigest().upper()
            helper = SimpleNamespace(load_core=lambda: FakeCore,
                                     inspect_pack=self.helper.inspect_pack,
                                     clean_environment=self.helper.clean_environment,
                                     sha256_file=lambda path: hashlib.sha256(path.read_bytes()).hexdigest().upper())
            iq4 = SimpleNamespace(load_launcher=lambda: helper,
                                  load_process_guard=lambda: (_ for _ in ()).throw(AssertionError("guard")))
            output = StringIO()
            with patch.object(xl, "ENGINE", binary), patch.object(xl, "ENGINE_SHA256", digest), \
                 patch.object(xl, "load_iq4", return_value=iq4), \
                 patch.object(xl.socket, "socket", side_effect=AssertionError("port")), \
                 redirect_stdout(output):
                self.assertEqual(xl.main(["--dry-run"]), 0)
            plan = json.loads(output.getvalue())
            self.assertEqual(plan["engine_sha256"], digest)
            self.assertFalse(plan["would_start_service"])
            self.assertEqual(plan["environment"]["STRATA_GFX1100_UD4"], "cleared")
        self.assertEqual(plan["environment"]["STRATA_Q4F_BLOCKS"], "256")
        self.assertNotIn("do-not-print", output.getvalue())

    def test_serve_guard_auth_and_launch_configuration_are_isolated(self):
        calls = []
        helper = SimpleNamespace(load_core=lambda: FakeCore, inspect_pack=self.helper.inspect_pack,
            clean_environment=self.helper.clean_environment,
            validate_engine=lambda *args: Path("C:/isolated/strata.exe"), sha256_file=lambda path: "A" * 64,
            load_api_key=lambda core: calls.append(("key", core)) or "mock-key")
        guard = lambda: calls.append(("guard",)) or False
        iq4 = SimpleNamespace(load_launcher=lambda: helper, load_process_guard=lambda: guard)
        class Sock:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def bind(self, address): calls.append(("bind", address))
        class Proc:
            def wait(self): return 0
            def poll(self): return 0
        configs = []
        def fake_popen(command, **kwargs):
            cfg_file = Path(command[command.index("--config") + 1])
            configs.append(json.loads(cfg_file.read_text(encoding="utf-8")))
            calls.append(("launch", command, kwargs["env"]))
            return Proc()
        with tempfile.TemporaryDirectory() as tmp, patch.object(xl, "load_iq4", return_value=iq4), \
             patch.object(xl, "socket") as sockets, patch.object(sockets, "socket", return_value=Sock()), \
             patch.object(xl.tempfile, "gettempdir", return_value=tmp), \
             patch.object(xl.time, "strftime", return_value="fixed"), \
             patch.object(xl, "validate_engine", return_value=Path("C:/isolated/strata.exe")), \
             patch.object(xl.subprocess, "Popen", side_effect=fake_popen), redirect_stdout(StringIO()):
            self.assertEqual(xl.main(["--serve"]), 0)
        self.assertEqual(calls[0], ("guard",))
        self.assertEqual(calls[1], ("bind", ("127.0.0.1", 18993)))
        self.assertEqual(calls[2], ("key", FakeCore))
        _, command, env = calls[3]
        self.assertIn("--offline", command)
        self.assertEqual(command[command.index("--parallel") + 1], "1")
        self.assertNotIn("STRATA_GFX1100_UD4", env)
        self.assertEqual(configs[0]["env"], {"STRATA_ARENA_PIN_GIB": "8"})

    def test_empty_key_refuses_service_start(self):
        core = SimpleNamespace(ENV=FakeCore.ENV, PY=FakeCore.PY, ROC=FakeCore.ROC, FRONT=FakeCore.FRONT,
                               config=FakeCore.config)
        helper = SimpleNamespace(load_core=lambda: core, inspect_pack=self.helper.inspect_pack,
            clean_environment=self.helper.clean_environment,
            validate_engine=lambda *args: Path("C:/isolated/strata.exe"), sha256_file=lambda path: "A" * 64,
            load_api_key=lambda received: " ")
        iq4 = SimpleNamespace(load_launcher=lambda: helper, load_process_guard=lambda: lambda: False)
        with patch.object(xl, "load_iq4", return_value=iq4), patch.object(xl.socket, "socket", return_value=type(
                "Sock", (), {"__enter__": lambda self: self, "__exit__": lambda self, *args: False,
                             "bind": lambda self, address: None})()), \
             patch.object(xl, "validate_engine", return_value=Path("C:/isolated/strata.exe")), \
             patch.object(xl.subprocess, "Popen", side_effect=AssertionError("launched")):
            with self.assertRaisesRegex(RuntimeError, "API key 为空"):
                xl.main(["--serve"])


if __name__ == "__main__":
    unittest.main()
