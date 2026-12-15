import importlib.util
import json
from pathlib import Path
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

SCRIPT = Path(__file__).with_name("launch_iq_tile.py")
SPEC = importlib.util.spec_from_file_location("launch_iq_tile", SCRIPT)
tile = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tile)


class FakeLauncher:
    APPROVED_MODELS = {"GSQ": "Exact GSQ main", "swift-key": "Exact Swift main"}

    def __init__(self, model_key="GSQ", model_name="Exact GSQ main", candidate=True):
        self.model_key, self.model_name, self.candidate = model_key, model_name, candidate
        self.ENGINE = tile.ENGINE
        self.ENGINE_SHA256 = tile.ENGINE_SHA256
        self.core = SimpleNamespace(ENV={
            "STRATA_API_KEY": "do-not-print", "STRATA_GFX1100_IQ_AUTO": "0",
            "STRATA_GFX1100_KV_FAST": "0", "STRATA_GFX1100_PF_TILE": "2",
            "STRATA_GFX1100_GU_FAST": "1", "STRATA_DF_PLE": "0",
            "STRATA_FUSE_WAIT": "1", "STRATA_FUSE_HITS": "1", "STRATA_RDNA_PAIR": "1",
            "STRATA_VERIFY_DEVICE_PLAN": "1", "STRATA_GFX1100_PF_FAST": "1",
            "STRATA_GFX1100_GU_FIXED": "1", "STRATA_PREFILL_TIMING": "1",
            "STRATA_THIRD_PARTY_OPT": "retained",
        })

    def make_config(self, core, model_key, candidate, workdir):
        return {"model_key": model_key, "model_name": self.model_name,
                "exe": str(tile.ENGINE if candidate else Path("deployed.exe")),
                "args": ["--api-key", "do-not-print", "--max-context", "262144", "--spec", "4"],
                "env": {key: value for key, value in core.ENV.items() if key.startswith("STRATA_")}}

    def clean_environment(self, core, candidate):
        return dict(core.ENV)

    def validate_engine(self):
        return self.ENGINE

    def sha256_file(self, path):
        return "B7E37CB155C79907384C38DD743A1CA677A3A9FA447383744AFCF7D62B8F8549" if Path(path) == self.ENGINE else "D" * 64

    def main(self, argv):
        self.args = argv
        if "--list" in argv:
            print("GSQ\nSwift")
            return 0
        candidate = self.candidate
        cfg = self.make_config(self.core, self.model_key, candidate, Path("work"))
        env = self.clean_environment(self.core, candidate)
        self.final_env, self.final_cfg = env, cfg
        if "--dry-run" in argv:
            print(json.dumps({"dry_run": True, "model_key": self.model_key, "model": self.model_name,
                              "candidate_enabled": candidate, "fallback": not candidate,
                              "engine": cfg["exe"], "engine_sha256": "stale-fixed-hash",
                              "environment": {"STRATA_GFX1100_IQ_AUTO": env.get("STRATA_GFX1100_IQ_AUTO", "cleared"),
                                              "STRATA_GFX1100_KV_FAST": env.get("STRATA_GFX1100_KV_FAST", "cleared")},
                              "args": cfg["args"], "would_start_service": False}))
            return 0
        self.final_env, self.final_cfg = env, cfg
        return 0


class LaunchIQTileTests(unittest.TestCase):
    def run_fake(self, fake, args):
        with patch.object(tile, "load_launcher", return_value=fake), redirect_stdout(StringIO()) as out:
            code = tile.main(args)
        return code, out.getvalue()

    def test_dry_run_reports_actual_switches_hash_without_auth_or_args(self):
        fake = FakeLauncher()
        code, output = self.run_fake(fake, ["--model-key", "GSQ", "--dry-run"])
        plan = json.loads(output)
        self.assertEqual(code, 0)
        self.assertEqual(plan["engine_sha256"], tile.ENGINE_SHA256)
        self.assertEqual(plan["engine"], str(tile.ENGINE))
        self.assertEqual(plan["environment"]["STRATA_GFX1100_IQ_AUTO"], "1")
        self.assertEqual(plan["environment"]["STRATA_GFX1100_KV_FAST"], "1")
        self.assertEqual(plan["environment"]["STRATA_GFX1100_PF_TILE"], "cleared")
        self.assertEqual(plan["environment"]["STRATA_GFX1100_GU_FAST"], "1")
        self.assertEqual(plan["environment"]["STRATA_DF_PLE"], "1")
        self.assertEqual(plan["args"][plan["args"].index("--max-context") + 1], "262144")
        self.assertEqual(plan["args"][plan["args"].index("--spec") + 1], "4")
        self.assertIn("<redacted>", plan["args"])
        self.assertNotIn("do-not-print", output)
        self.assertIn("--kv-fast", fake.args)
        for key in tile.EXPERIMENT_ENV:
            self.assertEqual(plan["environment"][key], fake.final_env.get(key, "cleared"))

    def test_gu_fast_only_for_exact_gsq_model(self):
        for model_key, model_name, should_enable in (
            ("GSQ", "Exact GSQ main", True), ("swift-key", "Exact Swift main", False),
            ("GSQ", "GSQ derivative", False), ("other", "Exact GSQ main", False),
        ):
            fake = FakeLauncher(model_key, model_name)
            _, output = self.run_fake(fake, ["--model-key", model_key, "--dry-run"])
            plan = json.loads(output)
            self.assertEqual(fake.final_env.get("STRATA_GFX1100_GU_FAST") == "1", should_enable)
            self.assertEqual(fake.final_cfg["env"].get("STRATA_GFX1100_GU_FAST"), None)
            self.assertEqual(fake.final_env.get("STRATA_DF_PLE") == "1", model_key in ("GSQ", "swift-key") and model_name == fake.APPROVED_MODELS[model_key])
            self.assertEqual(fake.final_env.get("STRATA_GFX1100_PF_TILE") == "5", model_key == "swift-key" and model_name == fake.APPROVED_MODELS[model_key])
            for key in tile.EXPERIMENT_ENV:
                self.assertEqual(plan["environment"][key], fake.final_env.get(key, "cleared"))

    def test_clears_old_and_new_switches_but_preserves_other_opt_in(self):
        fake = FakeLauncher(model_key="swift-key", model_name="Exact Swift main", candidate=True)
        self.run_fake(fake, ["--model-key", "swift-key"])
        self.assertEqual(fake.final_env["STRATA_GFX1100_IQ_AUTO"], "1")
        self.assertEqual(fake.final_env["STRATA_GFX1100_KV_FAST"], "1")
        self.assertEqual(fake.final_env["STRATA_GFX1100_PF_TILE"], "5")
        self.assertEqual(fake.final_env["STRATA_DF_PLE"], "1")
        self.assertNotIn("STRATA_GFX1100_GU_FAST", fake.final_env)
        self.assertEqual(fake.final_env["STRATA_THIRD_PARTY_OPT"], "retained")
        for key in tile.EXPERIMENT_ENV:
            self.assertNotIn(key, fake.final_cfg["env"])
        self.assertNotIn("STRATA_PREFILL_TIMING", fake.final_env)
        active = {"STRATA_GFX1100_IQ_AUTO", "STRATA_GFX1100_KV_FAST", "STRATA_GFX1100_PF_TILE", "STRATA_DF_PLE"}
        for key in tile.EXPERIMENT_ENV:
            if key in active:
                self.assertEqual(fake.final_env[key], "1" if key != "STRATA_GFX1100_PF_TILE" else "5")
            else:
                self.assertNotIn(key, fake.final_env)

    def test_no_match_falls_back_without_candidate_switches(self):
        fake = FakeLauncher("demo", "Third party", candidate=False)
        self.run_fake(fake, ["--model-key", "demo", "--experimental-opt-in"])
        self.assertEqual(fake.final_cfg["exe"], "deployed.exe")
        self.assertEqual(fake.final_env["STRATA_THIRD_PARTY_OPT"], "retained")
        for key in ("STRATA_GFX1100_IQ_AUTO", "STRATA_GFX1100_KV_FAST", "STRATA_GFX1100_PF_TILE", "STRATA_GFX1100_GU_FAST"):
            self.assertNotIn(key, fake.final_env)

    def test_list_passthrough_and_private_loader(self):
        fake = FakeLauncher()
        code, output = self.run_fake(fake, ["--list"])
        self.assertEqual(code, 0)
        self.assertEqual(output, "GSQ\nSwift\n")
        self.assertEqual(fake.args, ["--list", "--kv-fast"])
        one = tile.load_launcher()
        two = tile.load_launcher()
        self.assertIsNot(one, two)
        self.assertEqual(one.ENGINE, tile.ENGINE)
        self.assertEqual(one.ENGINE_SHA256, tile.ENGINE_SHA256)


if __name__ == "__main__":
    unittest.main()
