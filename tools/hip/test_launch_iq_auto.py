import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import patch


SCRIPT = Path(__file__).with_name("launch_iq_auto.py")
SPEC = importlib.util.spec_from_file_location("launch_iq_auto", SCRIPT)
iq = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(iq)


class FakeCore:
    ENV = {"PATH": "runtime", "STRATA_API_KEY": "secret", "STRATA_GFX1100_IQ_AUTO": "0",
           "STRATA_EXP_MODE": "9", "STRATA_SPEC_COST": "1"}
    PY, FRONT, ROC = Path("python.exe"), Path("front"), Path("rocm")
    key_reads = 0

    def __init__(self, models):
        self.MODELS = models

    def config(self, key, ctx, spec, effort):
        pack = getattr(self, "pack_override", self.MODELS / key / "pack")
        native = getattr(self, "native_override", self.MODELS / key / "native.gguf")
        return {"model_name": "Example third party", "exe": str(self.MODELS / key / "deployed.exe"), "cwd": "deploy",
                "arch": getattr(self, "config_arch", "qwen4exp_q4_lite"),
                "args": ["--pack", str(pack), "--native", str(native),
                         "--max-context", str(ctx), "--spec", str(spec),
                         "--vram-reserve-mib", "auto", "--expert-cache", "auto"]}

    @classmethod
    def read_api_key(cls):
        cls.key_reads += 1
        return "unused"


class LaunchIQAutoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.models = self.root / "models"
        (self.models / "demo" / "pack").mkdir(parents=True)
        (self.models / "demo" / "model.json").write_text("{}", encoding="utf-8")
        # Minimal GGUF v3 metadata: general.architecture = qwen4exp.
        native = self.models / "demo" / "native.gguf"
        key, value = b"general.architecture", b"qwen4exp"
        native.write_bytes(b"GGUF" + (3).to_bytes(4, "little") + (0).to_bytes(8, "little") +
                           (1).to_bytes(8, "little") + len(key).to_bytes(8, "little") + key +
                           (8).to_bytes(4, "little") + len(value).to_bytes(8, "little") + value)
        (self.models / "demo" / "deployed.exe").write_bytes(b"fake deployment engine")
        rows = [f"{i} 0 {16 if i == 0 else 22 if i == 1 else 19} 0 1" for i in range(40)]
        (self.models / "demo" / "pack" / "native_experts.txt").write_text(
            "# native expert rows\n" + "\n".join(rows) + "\n", encoding="utf-8")
        self.core = FakeCore(self.models)

    def tearDown(self):
        self.tmp.cleanup()

    def test_probe_counts_supported_down_types(self):
        result = iq.inspect_pack(self.core, "demo")
        self.assertEqual(result["down_type_layers"], {"16": 1, "17": 0, "18": 0, "21": 0, "22": 1})
        self.assertTrue(result["valid_40_layers"])

    def test_candidate_environment_clears_inherited_experiments(self):
        env = dict(FakeCore.ENV)
        env.update({"STRATA_GFX1100_IQ3_DOWN16": "1", "STRATA_GFX1100_GSQ_DOWN16": "1",
                    "STRATA_GFX1100_KV_FAST": "1", "STRATA_KV_GROW_INIT": "1"})
        class DirtyCore:
            ENV = env
        clean = iq.clean_environment(DirtyCore, candidate=True)
        self.assertEqual(clean["STRATA_GFX1100_IQ_AUTO"], "1")
        for key in ("STRATA_GFX1100_IQ3_DOWN16", "STRATA_GFX1100_GSQ_DOWN16",
                    "STRATA_GFX1100_KV_FAST", "STRATA_KV_GROW_INIT"):
            self.assertNotIn(key, clean)
        self.assertNotIn("STRATA_API_KEY", clean)

    def test_dry_run_never_reads_key_or_checks_engine(self):
        output = StringIO()
        with patch.object(iq, "load_core", return_value=self.core), \
             patch.object(iq, "validate_engine", side_effect=AssertionError("engine check")), \
             redirect_stdout(output):
            self.assertEqual(iq.main(["--model-key", "demo", "--dry-run"]), 0)
        plan = json.loads(output.getvalue())
        self.assertTrue(plan["candidate_enabled"])
        self.assertFalse(plan["would_start_service"])
        self.assertEqual(self.core.key_reads, 0)
        self.assertNotIn("secret", output.getvalue())

    def test_no_hit_falls_back_to_deployed_engine(self):
        rows = [f"{i} 0 19 0 1" for i in range(40)]
        (self.models / "demo" / "pack" / "native_experts.txt").write_text("\n".join(rows) + "\n")
        output = StringIO()
        errors = StringIO()
        with patch.object(iq, "load_core", return_value=self.core), redirect_stdout(output), redirect_stderr(errors):
            iq.main(["--model-key", "demo", "--dry-run"])
        plan = json.loads(output.getvalue())
        self.assertFalse(plan["candidate_enabled"])
        self.assertEqual(Path(plan["engine"]).name, "deployed.exe")
        self.assertRegex(errors.getvalue(), "回退")
        self.assertRegex(plan["engine_sha256"], r"^[A-F0-9]{64}$")

    def test_duplicate_or_incomplete_layer_table_never_matches(self):
        rows = [f"{i} 0 16 0 1" for i in range(40)]
        rows[-1] = rows[0]
        table = self.models / "demo" / "pack" / "native_experts.txt"
        table.write_text("\n".join(rows) + "\n", encoding="utf-8")
        probe = iq.inspect_pack(self.core, "demo")
        self.assertFalse(probe["valid_40_layers"])
        self.assertEqual(sum(probe["down_type_layers"].values()), 0)

    def test_config_architecture_must_match_exactly(self):
        self.core.config_arch = "qwen4exp"
        with self.assertRaisesRegex(RuntimeError, "只接受 qwen4exp_q4_lite"):
            iq.inspect_pack(self.core, "demo")

    def test_pack_must_resolve_inside_selected_model(self):
        outside = self.models / "other" / "pack"
        outside.mkdir(parents=True)
        self.core.pack_override = outside
        with self.assertRaisesRegex(ValueError, "--pack.*所选模型目录"):
            iq.inspect_pack(self.core, "demo")

    def test_invalid_model_key_rejected(self):
        with patch.object(iq, "load_core", return_value=self.core), self.assertRaises(SystemExit):
            iq.main(["--model-key", "../outside", "--dry-run"])


if __name__ == "__main__":
    unittest.main()
