import hashlib
import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

SCRIPT = Path(__file__).with_name("win_tail_ab.py")
SPEC = importlib.util.spec_from_file_location("win_tail_ab", SCRIPT)
tail = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tail)


def record(index, prompt):
    return {
        "index": index,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "answer_sha256": f"a{index}",
        "reasoning_sha256": f"r{index}",
        "finish": "stop",
        "sse_done": True,
        "recall": 3,
        "input_tokens": 100,
        "output_tokens": 20,
        "timings": {
            "prompt_n": 60,
            "cache_n": 40,
            "prompt_ms": 80.0,
            "predicted_n": 20,
            "predicted_ms": 50.0,
        },
        "ttft_s": 0.5,
        "elapsed_s": 2.0,
    }


class WinTailABTests(unittest.TestCase):
    def test_dry_run_defaults_and_does_not_load_or_start_services(self):
        output = io.StringIO()
        with (
            mock.patch.object(tail.swift, "load_core") as load_core,
            mock.patch.object(tail.pcie, "_service") as service,
            redirect_stdout(output),
        ):
            self.assertEqual(tail.main(["--deploy", "fake", "--model-key", "swift"]), 0)
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["ctx"], 32768)
        self.assertEqual(plan["order"], [["A", "B"], ["B", "A"], ["A", "B"]])
        load_core.assert_not_called()
        service.assert_not_called()

    def test_summary_reports_three_round_means_and_per_round_second_request(self):
        results = []
        for rnd, order in enumerate(tail.ORDER, 1):
            for arm in order:
                one, two = record(1, "common-one"), record(2, "common-two")
                one["timings"]["cache_n"] = rnd * (10 if arm == "A" else 20)
                two["timings"]["cache_n"] = rnd * (30 if arm == "A" else 40)
                results.append({"arm": arm, "round": rnd, "requests": [one, two]})
        summary = tail._summary(results)
        self.assertEqual(summary["per_arm_means"]["A"]["2"]["cache_n_mean"], 60)
        self.assertEqual(summary["per_arm_means"]["B"]["2"]["cache_n_mean"], 80)
        self.assertEqual(len(summary["round_2nd_request_comparison"]), 3)
        self.assertEqual(summary["round_2nd_request_comparison"][2]["B"]["cache_n"], 120)

    def test_prompt_pair_keeps_long_prefix_and_changes_only_final_question(self):
        prefix = "a long shared archive prefix"
        template = prefix + tail.OLD_TAIL
        with (
            mock.patch.object(
                tail.win_iq_long, "_build_prompt", return_value=(template, ("f1", "f2", "f3"), 30000)
            ),
            mock.patch.object(tail.win_iq_long, "_token_count", return_value=30000),
        ):
            pair, facts = tail._prompt_pair(object(), "http://localhost", "m", 32768)
        p1, p2 = pair[0][0], pair[1][0]
        self.assertEqual(p1[: len(prefix)], prefix)
        self.assertEqual(p2[: len(prefix)], prefix)
        self.assertNotEqual(p1, p2)
        self.assertEqual(facts, ("f1", "f2", "f3"))

    def test_optional_outputs_are_separate_and_redacted(self):
        payload = {
            "rounds": [
                {"arm": "A", "round": 1, "requests": [record(1, "p")]},
                {"arm": "B", "round": 1, "requests": [record(1, "p")]},
            ],
            "summary": {"per_arm_means": {}, "round_2nd_request_comparison": []},
        }
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            tail._write_outputs(payload, Path(tmp))
            self.assertEqual({p.name for p in Path(tmp).iterdir()}, {"A.json", "B.json", "summary.json"})
            arm = json.loads((Path(tmp) / "A.json").read_text(encoding="utf-8"))
            self.assertEqual(arm["rounds"][0]["requests"][0]["answer_sha256"], "a1")
            self.assertNotIn("answer", arm["rounds"][0]["requests"][0])

    def test_run_executes_ab_ba_ab_with_identical_inputs_and_only_b_flag(self):
        core = SimpleNamespace(
            ENV={}, config=mock.Mock(return_value={"exe": "strata.exe", "args": ["--serve"]})
        )
        seen = []

        class FakeService:
            def __init__(self, core_arg, args, arm, cfg, env, rnd):
                seen.append(("B" if "--prompt-cache-tail" in cfg["args"] else "A", rnd, list(cfg["args"])))

            def __enter__(self):
                return object(), "http://localhost", "model", Path("worker.log")

            def __exit__(self, *_args):
                return False

        prompts = [("shared-prefix question-one", 100), ("shared-prefix question-two", 101)]
        fake_rows = [
            record(index, prompt) for _ in range(6) for index, (prompt, _count) in enumerate(prompts, 1)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            output = io.StringIO()
            with (
                mock.patch.object(tail.os, "name", "nt"),
                mock.patch.object(tail.pcie, "engine_pids", return_value=set()),
                mock.patch.object(tail.swift, "load_core", return_value=core),
                mock.patch.object(tail.pcie, "_build_env", return_value={}),
                mock.patch.object(tail.pcie, "_service", side_effect=lambda *a: FakeService(*a)),
                mock.patch.object(tail, "_prompt_pair", return_value=(prompts, ("f1", "f2", "f3"))),
                mock.patch.object(tail, "_request", side_effect=fake_rows),
                mock.patch.object(tail.pcie, "_check_worker_log"),
                redirect_stdout(output),
            ):
                self.assertEqual(tail.main(["--deploy", tmp, "--model-key", "swift", "--run"]), 0)
        self.assertEqual(
            [(arm, rnd) for arm, rnd, _ in seen], [("A", 1), ("B", 1), ("B", 2), ("A", 2), ("A", 3), ("B", 3)]
        )
        for arm, _rnd, args in seen:
            self.assertEqual(args.count("--prompt-cache-tail"), int(arm == "B"))
        payload = json.loads(output.getvalue())
        self.assertTrue(payload["input_identical_across_all_rounds_and_arms"])
        self.assertEqual(len(payload["rounds"]), 6)
        self.assertEqual(len(payload["summary"]["round_2nd_request_comparison"]), 3)

    def test_request_accepts_cached_tokens_as_part_of_usage_prompt(self):
        answer = "Fact one; Fact two; Fact three"
        sse = [
            {"choices": [{"delta": {"reasoning_content": "thinking"}}]},
            {"choices": [{"delta": {"content": answer}}]},
            {
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 7},
                "timings": {
                    "prompt_n": 60,
                    "cache_n": 40,
                    "prompt_ms": 80,
                    "predicted_n": 7,
                    "predicted_ms": 30,
                },
            },
        ]
        wire = b"".join(b"data: " + json.dumps(item).encode() + b"\n\n" for item in sse) + b"data: [DONE]\n\n"

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def __iter__(self):
                return iter(wire.splitlines(keepends=True))

        class Opener:
            def open(self, *_args, **_kwargs):
                return Response()

        count = 30100
        sse[-1]["usage"]["prompt_tokens"] = count + 2
        sse[-1]["timings"]["prompt_n"] = count - 38
        sse[-1]["timings"]["cache_n"] = 40
        wire = b"".join(b"data: " + json.dumps(item).encode() + b"\n\n" for item in sse) + b"data: [DONE]\n\n"
        got = tail._request(
            Opener(),
            "http://localhost",
            "m",
            "prompt",
            count,
            ("Fact one", "Fact two", "Fact three"),
            2,
            32768,
        )
        self.assertEqual(got["recall"], 3)
        self.assertEqual(got["timings"]["cache_n"], 40)
        self.assertEqual(got["count_tokens_delta"], 2)
        self.assertIsNotNone(got["ttft_s"])
        self.assertEqual(set(got) & {"answer", "reasoning"}, set())


if __name__ == "__main__":
    unittest.main()
