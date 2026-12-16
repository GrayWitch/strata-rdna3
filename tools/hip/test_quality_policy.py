"""Quality gate regression tests, no engine, weights or keys needed."""

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import test_pcie_policy
from test_quality_compare import make_records, ANSWERS
import win_quality_ab as runner
from windows_local import quality_policy as policy


class PolicyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = test_pcie_policy.make_cfg(self.root)
        args = self.cfg["args"]
        args[args.index("--max-context") + 1] = "131072"
        args.extend(["--prefill", "2048", "--expert-cache", "auto", "--spec", "4"])
        self.cfg["effort"] = "xhigh"
        self.records = make_records()
        for rec in self.records:
            rec.update(
                suite=runner.suite_id(),
                fingerprint=policy.tune.pcie.fingerprint(self.cfg),
            )

    def publish(self):
        return policy.publish(self.root, self.cfg, self.records, ANSWERS)

    def test_promotion_and_isolation(self):
        self.assertEqual(policy.SUITE, runner.suite_id())
        self.assertTrue(self.publish()["eligible"])
        active = policy.apply(self.root, self.cfg)
        self.assertEqual(active["args"][-2:], ["--pcie-mode", "kernel"])
        self.assertIn("4096", active["args"])
        self.assertNotEqual(active["cache_dir"], self.cfg["cache_dir"])
        self.assertNotIn("4096", self.cfg["args"])
        self.cfg["args"][self.cfg["args"].index("131072")] = "262144"
        self.assertIs(policy.apply(self.root, self.cfg), self.cfg)

    def test_invalid_replacement_never_overwrites_and_corruption_falls_back(self):
        self.publish()
        target = policy.path(self.root, self.cfg)
        saved = target.read_bytes()
        self.records[1]["rows"][-2]["values"]["retrieval01"] = None
        with self.assertRaises(ValueError):
            self.publish()
        self.assertEqual(target.read_bytes(), saved)
        data = json.loads(saved)
        data["answers"]["math20"] = "22"
        for raw in (
            json.dumps(data).encode(),
            b"{}",
            b"x" * (policy.MAX_BYTES + 1),
            b"\xff",
        ):
            target.write_bytes(raw)
            self.assertIs(policy.apply(self.root, self.cfg), self.cfg)

    def test_speed_slots_and_critical_regression(self):
        for rid, field, value, reason in [
            ("math20", "values", {"math20": "22"}, "math20_regression"),
            ("probe", "tg", 9999, "probe_speed_gate"),
            ("long", "seconds", 200, "long_speed_gate"),
            ("code05", "seconds", 100, "short_time_gate"),
        ]:
            row = next(row for row in self.records[1]["rows"] if row["id"] == rid)
            old = row[field]
            row[field] = value
            with self.assertRaisesRegex(ValueError, reason):
                self.publish()
            row[field] = old
        self.records[1]["slots"] += 1
        with self.assertRaisesRegex(ValueError, "slots_inconsistent"):
            self.publish()


class RequestTests(unittest.TestCase):
    def test_numeric_and_instruction_parsing(self):
        self.assertEqual(runner.parse_answer("math20", " +021 "), "21")
        for ambiguous in ("21 or 22", "21.0", "answer: 21", "21\n22"):
            self.assertIsNone(runner.parse_answer("math20", ambiguous))
        self.assertEqual(runner.parse_answer("instruction06", " TRUE "), "TRUE")
        self.assertEqual(
            runner.parse_numbers("[true, 4]", ["a", "b"]), {"a": None, "b": "4"}
        )
        for value in ("[3]", "[1,2,3]", "not JSON"):
            self.assertEqual(
                runner.parse_numbers(value, ["a", "b"]), {"a": None, "b": None}
            )

    def response(self, finish="stop", cached=0, done=True):
        opener = Mock()
        chunk = dict(
            choices=[
                dict(
                    delta=dict(content="21", reasoning_content="private test trace"),
                    finish_reason=finish,
                )
            ],
            usage=dict(prompt_tokens=32, completion_tokens=8, total_tokens=40),
            timings=dict(
                prompt_n=32,
                predicted_n=8,
                cache_n=cached,
                prompt_ms=10,
                predicted_ms=10,
            ),
        )
        opener.open.return_value = io.BytesIO(
            b"data: "
            + json.dumps(chunk).encode()
            + b"\n"
            + (b"data: [DONE]\n" if done else b"")
        )
        return (opener, "http://127.0.0.1", "test", None)

    def test_redaction_stop_and_probe(self):
        text, row = runner.request(self.response(), "question", 8, 1)
        self.assertEqual(text, "21")
        self.assertNotIn("private test trace", json.dumps(row))
        runner.request(
            self.response(finish="length"), "question", 8, 1, diagnostic=True
        )
        for server in (
            self.response(finish="length"),
            self.response(cached=1),
            self.response(done=False),
        ):
            with self.assertRaises(RuntimeError):
                runner.request(server, "question", 8, 1)
        with self.assertRaises(RuntimeError):
            runner.request(self.response(), "question", 8, 1, diagnostic=True)
