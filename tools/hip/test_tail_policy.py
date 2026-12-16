import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

if __package__:
    from . import test_pcie_policy as pcie_test
    from .windows_local import tail_policy
else:
    import test_pcie_policy as pcie_test
    from windows_local import tail_policy


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_cfg(root):
    cfg = pcie_test.make_cfg(root)
    args = cfg["args"]
    args[args.index("--max-context") + 1] = "32768"
    args.extend(("--spec", "4", "--prefill", "2048", "--expert-cache", "10240"))
    cfg["effort"] = "xhigh"
    return cfg


def make_rounds():
    """Six synthetic win_tail_ab rounds; no external report file is needed."""
    rounds = []
    order = (("A", "B"), ("B", "A"), ("A", "B"))
    for rnd, arms in enumerate(order, 1):
        for arm in arms:
            requests = []
            for index, question in enumerate(("first distinct question", "second distinct question"), 1):
                # Prompt and answer/reasoning digests are paired across arms, while
                # the two questions and their outputs remain distinct.
                prompt = f"shared-task-input:{index}:{question}"
                speedup = arm == "B" and index == 2
                cache_n = 0 if index == 1 else (12000 if arm == "B" else 8000)
                ttft = 0.80 + rnd * 0.001
                elapsed = 1.80 + rnd * 0.001
                requests.append(
                    {
                        "index": index,
                        "prompt_sha256": _sha(prompt),
                        "answer_sha256": _sha(f"answer:{index}"),
                        "reasoning_sha256": _sha(f"reasoning:{index}"),
                        "finish": "stop",
                        "sse_done": True,
                        "recall": 3,
                        "count_tokens_input_tokens": 30000,
                        "count_tokens_delta": 0,
                        "ttft_s": ttft * (0.88 if speedup else 1.0),
                        "elapsed_s": elapsed * (0.94 if speedup else 1.0),
                        "input_tokens": 30000,
                        "output_tokens": 256,
                        "timings": {
                            "prompt_n": 30000 - cache_n,
                            "cache_n": cache_n,
                            "prompt_ms": 1000.0,
                            "predicted_n": 256,
                            "predicted_ms": 500.0,
                        },
                    }
                )
            rounds.append({"arm": arm, "round": rnd, "requests": requests})
    return rounds


class TailPolicyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cfg = make_cfg(self.root)
        self.m = tail_policy

    def assert_not_applied(self, rounds):
        before = copy.deepcopy(self.cfg)
        self.assertFalse(self.m.record(self.root, self.cfg, rounds))
        self.assertEqual(self.cfg, before)
        self.assertEqual(self.m.apply(self.root, self.cfg)["args"], before["args"])

    def test_missing_fingerprint_is_not_recorded(self):
        self.assertFalse(self.m.record(self.root, {}, make_rounds()))
        self.assertFalse((self.root / "state").exists())

    def test_do_not_extend_checkpoint_to_other_contexts(self):
        args = self.cfg["args"]
        args[args.index("--max-context") + 1] = "131072"
        rounds = make_rounds()
        for run in rounds:
            for row in run["requests"]:
                row["input_tokens"] = row["count_tokens_input_tokens"] = 128000
                row["timings"]["prompt_n"] = 128000 - row["timings"]["cache_n"]
        self.assert_not_applied(rounds)

    def test_path_is_isolated_by_real_configuration_fingerprint(self):
        path = self.m.path(self.root, self.cfg)
        self.assertIsInstance(path, Path)
        self.assertEqual(path.parent, self.root / "state" / "local-tuning")
        changed = copy.deepcopy(self.cfg)
        changed["args"][changed["args"].index("--expert-cache") + 1] = "9000"
        self.assertNotEqual(path, self.m.path(self.root, changed))

    def test_qualified_evidence_adds_only_tail_flag_without_mutating_cfg(self):
        before = copy.deepcopy(self.cfg)
        rounds = make_rounds()
        self.assertTrue(self.m.record(self.root, self.cfg, rounds))
        path = self.m.path(self.root, self.cfg)
        self.assertTrue(path.is_file())
        self.assertLessEqual(path.stat().st_size, 128 * 1024)
        out = self.m.apply(self.root, self.cfg)
        self.assertIsNot(out, self.cfg)
        self.assertEqual(out["args"], before["args"] + ["--prompt-cache-tail"])
        self.assertEqual(self.cfg, before)
        self.assertEqual(self.m.apply(self.root, self.cfg)["args"], out["args"])
        self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["key"], path.name)

    def test_bad_records_and_failed_gates_are_never_applied(self):
        cases = []
        malformed = make_rounds()
        del malformed[0]["requests"][0]["timings"]["predicted_n"]
        cases.append(("missing metric", malformed))
        mismatch = make_rounds()
        mismatch[1]["requests"][0]["prompt_sha256"] = _sha("different task input")
        cases.append(("input hash mismatch", mismatch))
        mismatch = make_rounds()
        mismatch[1]["requests"][0]["answer_sha256"] = _sha("different answer")
        cases.append(("answer hash mismatch", mismatch))
        mismatch = make_rounds()
        mismatch[1]["requests"][0]["reasoning_sha256"] = _sha("different reasoning")
        cases.append(("reasoning hash mismatch", mismatch))
        no_cache = make_rounds()
        for row in no_cache:
            if row["arm"] == "B":
                row["requests"][1]["timings"].update(cache_n=8000, prompt_n=22000)
        cases.append(("no cache improvement", no_cache))
        first_regresses = make_rounds()
        for row in first_regresses:
            if row["arm"] == "B":
                row["requests"][0]["ttft_s"] *= 1.2
        cases.append(("first request regresses", first_regresses))
        insufficient = make_rounds()
        for row in insufficient:
            if row["arm"] == "B":
                row["requests"][1]["elapsed_s"] *= 0.97 / 0.94
                row["requests"][1]["ttft_s"] *= 0.97 / 0.88
        cases.append(("below speed thresholds", insufficient))
        for name, rounds in cases:
            with self.subTest(case=name):
                self.assert_not_applied(rounds)

    def test_missing_corrupt_oversized_and_fingerprint_mismatch_cache_fall_back(self):
        original = copy.deepcopy(self.cfg)
        self.assertEqual(self.m.apply(self.root, self.cfg)["args"], original["args"])
        self.assertTrue(self.m.record(self.root, self.cfg, make_rounds()))
        path = self.m.path(self.root, self.cfg)
        valid = json.loads(path.read_bytes())
        valid["key"] = "wrong.tail.json"
        path.write_text(json.dumps(valid), encoding="utf-8")
        self.assertIs(self.m.apply(self.root, self.cfg), self.cfg)
        valid["key"] = path.name
        valid["rounds"][0]["requests"][1]["answer_sha256"] = _sha("altered")
        path.write_text(json.dumps(valid), encoding="utf-8")
        self.assertIs(self.m.apply(self.root, self.cfg), self.cfg)
        path.write_text("not json", encoding="utf-8")
        self.assertEqual(self.m.apply(self.root, self.cfg)["args"], original["args"])
        path.write_text(json.dumps({"fingerprint": "0" * 64}), encoding="utf-8")
        self.assertEqual(self.m.apply(self.root, self.cfg)["args"], original["args"])
        path.write_text(json.dumps({"fingerprint": path.stem}) + " " * (128 * 1024), encoding="utf-8")
        self.assertEqual(self.m.apply(self.root, self.cfg)["args"], original["args"])
        self.assertTrue(self.m.record(self.root, self.cfg, make_rounds()))
        changed = copy.deepcopy(self.cfg)
        changed["args"][changed["args"].index("--max-context") + 1] = "65536"
        self.assertEqual(self.m.apply(self.root, changed)["args"], changed["args"])


if __name__ == "__main__":
    unittest.main()
