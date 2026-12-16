import copy
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load():
    spec = importlib.util.spec_from_file_location(
        "pcie_policy_under_test", HERE / "windows_local" / "pcie_policy.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha(data):
    return hashlib.sha256(data).hexdigest()


def make_cfg(root):
    root = Path(root)
    exe = root / "exe" / "engine.bin"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"E" * 4096)
    weights = root / "weights"
    samples = {
        "qwen4-moe.gguf": b"H" * (160 * 1024),
        "pack/native_experts.txt": "0 1\n",
        "mtp/dense.bin": b"D" * 2048,
        "mtp/experts.bin": b"X" * 2048,
        "mtp-draft-vocab": "a b\n",
        "expert-profile": "40\n",
    }
    for name, data in samples.items():
        path = weights / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data if isinstance(data, bytes) else data.encode())
    gguf = str(weights / "qwen4-moe.gguf")
    args = [
        "--native",
        gguf,
        "--ple-gguf",
        gguf,
        "--pack",
        str(weights / "pack"),
        "--mtp",
        str(weights / "mtp"),
        "--mtp-draft-vocab",
        str(weights / "mtp-draft-vocab"),
        "--expert-profile",
        str(weights / "expert-profile"),
        "--max-context",
        "8192",
    ]
    return {
        "exe": str(exe),
        "args": args,
        "env": {"profile": "alpha-strata", "batch": "256"},
        "effort": "high",
        "device": {"name": "RX7900XT", "count": 1, "gpu_mib": 20480, "supported": True},
        "cache_dir": str(root / "cache"),
        "pin_dir": str(root / "pin"),
        "profile_reason": "default",
    }


def make_rows(long_win=True, short_bad=False, long_in=7500, short_in=4096):
    specs = (
        ("long", long_in, 512, 500.0, 1000.0, 800.0 if long_win else 1200.0, 3),
        ("short", short_in, 256, 120.0, 100.0, 160.0 if short_bad else 100.5, None),
    )
    rows = []
    for task, inp, out, pms, gen_auto, gen_kernel, recall in specs:
        for rnd in (1, 2, 3):
            hashes = {
                "prompt_sha256": sha(task.encode() + b"p"),
                "answer_sha256": sha(task.encode() + b"a"),
                "reasoning_sha256": sha(task.encode() + b"r"),
            }
            for arm in ("auto", "kernel"):
                rows.append(
                    dict(
                        arm=arm,
                        round=rnd,
                        task=task,
                        seed=9000 + rnd,
                        **hashes,
                        input_tokens=inp,
                        output_tokens=out,
                        prompt_ms=pms + rnd,
                        predicted_ms=(gen_auto if arm == "auto" else gen_kernel) + rnd,
                        valid=True,
                        recall=recall,
                    )
                )
    return rows


class TestPCIEPolicy(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cfg = make_cfg(self.root)
        self.m = load()

    def cache_path(self, key):
        return self.m.cache_path(self.root, key)

    def test_evaluate_thresholds(self):
        mode, reason = self.m.evaluate(make_rows())
        self.assertEqual(mode, "kernel")
        self.assertIsInstance(reason, str)
        for case in ({"long_win": False}, {"short_bad": True}):
            with self.subTest(case=case):
                self.assertEqual(self.m.evaluate(make_rows(**case))[0], "auto")

    def test_threshold_margin_and_round_wins(self):
        rows = make_rows()
        for r in rows:
            if r["task"] == "long":
                r["predicted_ms"] = 1001.0 if r["arm"] == "auto" else 971.0
        self.assertEqual(self.m.evaluate(rows)[0], "kernel")
        for r in rows:
            if r["task"] == "long" and r["arm"] == "kernel":
                r["predicted_ms"] = 973.0
        self.assertEqual(self.m.evaluate(rows)[0], "auto")

        rows = make_rows()
        for r in rows:
            if r["task"] == "long" and r["arm"] == "kernel":
                r["predicted_ms"] = {1: 100.0, 2: 2000.0, 3: 2000.0}[r["round"]]
        self.assertEqual(self.m.evaluate(rows)[0], "auto")

    def test_evaluate_malformed_rows_fall_back(self):
        bad = [
            (f, v)
            for f, values in (
                ("predicted_ms", (float("inf"), float("nan"), True, -1, "800", None)),
                ("prompt_ms", (float("nan"), 0, False)),
                ("input_tokens", (0, -3, 2.5, True)),
                ("output_tokens", (0,)),
                ("valid", (1, "yes", False)),
                ("answer_sha256", (sha(b""),)),
                ("prompt_sha256", ("A" * 64, "ab" * 31)),
                ("recall", (None, "3")),
                ("arm", ("Auto",)),
                ("task", ("mid",)),
                ("round", (0, 4)),
                ("seed", (-1, 1.5)),
            )
            for v in values
        ]
        for field, value in bad:
            with self.subTest(field=field, value=value):
                rows = make_rows()
                rows[0][field] = value
                self.assertEqual(self.m.evaluate(rows)[0], "auto")
        for key in ("arm", "round", "seed", "prompt_ms", "valid", "recall", "answer_sha256"):
            with self.subTest(missing=key):
                rows = make_rows()
                del rows[3][key]
                self.assertEqual(self.m.evaluate(rows)[0], "auto")
        for rows in ([], make_rows()[:11], make_rows() + make_rows()[:1], ["x"] * 12):
            with self.subTest(size=len(rows)):
                self.assertEqual(self.m.evaluate(rows)[0], "auto")

    def test_evaluate_pair_mismatch(self):
        for field, value in (
            ("seed", 1),
            ("prompt_sha256", sha(b"x")),
            ("input_tokens", 7499),
            ("output_tokens", 513),
            ("round", 2),
        ):
            with self.subTest(field=field):
                rows = make_rows()
                rows[1][field] = value
                self.assertEqual(self.m.evaluate(rows)[0], "auto")

    def test_fingerprint_shape_changes_and_rejects(self):
        key = self.m.fingerprint(self.cfg)
        self.assertRegex(key, r"^[0-9a-f]{64}$")
        self.assertEqual(key, self.m.fingerprint(copy.deepcopy(self.cfg)))
        weights = self.root / "weights"
        big = weights / "qwen4-moe.gguf"
        cases = [
            ("hardware", lambda: self.cfg["device"].update(gpu_mib=16384)),
            ("args", lambda: self.cfg["args"].extend(["--threads", "8"])),
            (
                "context",
                lambda: self.cfg["args"].__setitem__(self.cfg["args"].index("--max-context") + 1, "4096"),
            ),
            ("env", lambda: self.cfg["env"].update(profile="omega-unknown")),
            ("effort", lambda: self.cfg.update(effort="low")),
            ("exe", lambda: Path(self.cfg["exe"]).write_bytes(b"Z" * 5000)),
            ("weight-tail", lambda: big.write_bytes(big.read_bytes()[:-64] + b"T" * 64)),
            ("weight-size", lambda: big.write_bytes(big.read_bytes() + b"\0")),
            ("pack", lambda: (weights / "pack" / "native_experts.txt").write_text("9\n")),
            ("mtp", lambda: (weights / "mtp" / "dense.bin").write_bytes(b"Q" * 3000)),
            ("vocab", lambda: (weights / "mtp-draft-vocab").write_text("z\n")),
            ("expert-profile", lambda: (weights / "expert-profile").write_text("41\n")),
        ]
        for name, mutate in cases:
            with self.subTest(case=name):
                before = copy.deepcopy(self.cfg)
                key = self.m.fingerprint(self.cfg)
                mutate()
                snapshot = copy.deepcopy(self.cfg)
                self.assertNotEqual(self.m.fingerprint(self.cfg), key)
                self.assertEqual(self.cfg, snapshot)
                self.cfg = before
        for name, mutate in (
            ("unsupported", lambda c: c["device"].update(supported=False)),
            ("multi-gpu", lambda c: c["device"].update(count=2)),
            ("no-exe", lambda c: c.pop("exe")),
            ("explicit-mode", lambda c: c["args"].extend(["--pcie-mode", "kernel"])),
            (
                "missing-weight",
                lambda c: Path(c["args"][c["args"].index("--mtp") + 1], "experts.bin").unlink(),
            ),
        ):
            with self.subTest(reject=name):
                cfg = copy.deepcopy(self.cfg)
                mutate(cfg)
                with self.assertRaises((ValueError, OSError)):
                    self.m.fingerprint(cfg)

    def test_record_apply_kernel(self):
        key = self.m.fingerprint(self.cfg)
        mode, reason = self.m.record(self.root, self.cfg, make_rows())
        self.assertEqual(mode, "kernel")
        self.assertIsInstance(reason, str)
        path = self.cache_path(key)
        self.assertTrue(path.is_file())
        self.assertLessEqual(path.stat().st_size, 128 * 1024)
        text = path.read_text(encoding="utf-8", errors="ignore")
        for leak in (self.cfg["exe"], self.cfg["env"]["profile"], str(self.root / "weights")):
            self.assertNotIn(leak, text)
        before = copy.deepcopy(self.cfg)
        out = self.m.apply(self.root, self.cfg)
        self.assertIsNot(out, self.cfg)
        self.assertEqual(out["args"], self.cfg["args"] + ["--pcie-mode", "kernel"])
        self.assertEqual(self.cfg, before)
        for field in ("cache_dir", "pin_dir"):
            self.assertIn("auto-pcie-" + key[:16], out[field])
        self.assertIsInstance(out["profile_reason"], str)
        self.assertNotEqual(out["profile_reason"], "default")
        for field in ("exe", "env", "effort", "device"):
            self.assertEqual(out[field], self.cfg[field])
        self.assertEqual(load().apply(self.root, self.cfg)["args"][-2:], ["--pcie-mode", "kernel"])

    def test_record_unqualified_or_negative(self):
        for name, rows in (
            ("short-long", make_rows(short_in=9000)),
            ("long-short", make_rows(long_in=1000)),
            ("over-context", make_rows(long_in=8000)),
            ("negative", make_rows(long_win=False)),
        ):
            with self.subTest(case=name):
                root = Path(tempfile.mkdtemp(dir=self.root))
                cfg = make_cfg(root)
                if name == "negative":
                    self.assertEqual(self.m.record(root, cfg, rows)[0], "auto")
                else:
                    with self.assertRaises(ValueError):
                        self.m.record(root, cfg, rows)
                self.assertEqual(self.m.apply(root, cfg)["args"], cfg["args"])
        self.m.record(self.root, self.cfg, make_rows(long_win=False))
        self.assertTrue(self.cache_path(self.m.fingerprint(self.cfg)).is_file())

    def test_failed_rerecord_removes_old_cache(self):
        key = self.m.fingerprint(self.cfg)
        self.m.record(self.root, self.cfg, make_rows())
        self.assertTrue(self.cache_path(key).is_file())
        with self.assertRaises(ValueError):
            self.m.record(self.root, self.cfg, make_rows(long_in=1000))
        self.assertFalse(self.cache_path(key).exists())
        self.assertEqual(self.m.apply(self.root, self.cfg)["args"], self.cfg["args"])

    def test_record_rejects_context_mismatch_and_clears_cache(self):
        key = self.m.fingerprint(self.cfg)
        self.m.record(self.root, self.cfg, make_rows())
        rows = make_rows()
        for r in rows:
            if r["task"] == "long":
                r["input_tokens"] = 7000
        with self.assertRaises(ValueError):
            self.m.record(self.root, self.cfg, rows)
        self.assertFalse(self.cache_path(key).exists())

    def test_apply_missing_explicit_or_corrupt_cache(self):
        self.assertEqual(self.m.apply(self.root, self.cfg)["args"], self.cfg["args"])
        self.m.record(self.root, self.cfg, make_rows())
        path = self.cache_path(self.m.fingerprint(self.cfg))
        self.cfg["args"] += ["--pcie-mode", "auto"]
        self.assertEqual(self.m.apply(self.root, self.cfg)["args"], self.cfg["args"])
        self.cfg["args"] = self.cfg["args"][:-2]
        for name, content in (
            ("text", "not json"),
            ("empty", ""),
            ("huge", json.dumps({"rows": make_rows()}) + " " * (140 * 1024)),
        ):
            with self.subTest(case=name):
                path.write_text(content, encoding="utf-8")
                self.assertEqual(self.m.apply(self.root, self.cfg)["args"], self.cfg["args"])

    def test_apply_ignores_cached_mode_field(self):
        self.m.record(self.root, self.cfg, make_rows(long_win=False))
        path = self.cache_path(self.m.fingerprint(self.cfg))
        data = json.loads(path.read_text(encoding="utf-8"))
        data.update(mode="kernel", command=["--pcie-mode", "kernel"])
        path.write_text(json.dumps(data), encoding="utf-8")
        self.assertEqual(self.m.apply(self.root, self.cfg)["args"], self.cfg["args"])

    def test_unknown_profile_not_routed_by_name(self):
        other = copy.deepcopy(self.cfg)
        other["env"]["profile"] = "totally-unknown"
        other["exe"] = str(self.root / "exe" / "weird-model-name.exe")
        Path(other["exe"]).write_bytes(b"W" * 4096)
        key = self.m.fingerprint(other)
        self.assertNotEqual(key, self.m.fingerprint(self.cfg))
        self.assertEqual(self.m.apply(self.root, other)["args"], other["args"])
        self.m.record(self.root, other, make_rows())
        out = self.m.apply(self.root, other)
        self.assertEqual(out["args"], other["args"] + ["--pcie-mode", "kernel"])
        self.assertIn("auto-pcie-" + key[:16], out["cache_dir"])
        self.assertEqual(self.m.apply(self.root, self.cfg)["args"], self.cfg["args"])


if __name__ == "__main__":
    unittest.main()
