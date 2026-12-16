import importlib.util
import io
import json
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("win_iq_long.py")
SPEC = importlib.util.spec_from_file_location("win_iq_long", SCRIPT)
long = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(long)


class Response:
    def __init__(self, data):
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def __iter__(self):
        return iter(self.data.splitlines(keepends=True))

    def read(self):
        return self.data


class FakeOpener:
    def __init__(self):
        self.completion_body = None
        self.count_calls = 0
        self.counted_tokens = None
        self.count_sequence = None
        self.count_urls = []

    def open(self, request, timeout):
        self.assert_timeout(timeout)
        if request.full_url.endswith("/v1/messages/count_tokens"):
            self.count_calls += 1
            self.count_urls.append(request.full_url)
            payload = json.loads(request.data)
            if payload["model"] != "test-model":
                raise AssertionError("wrong count model")
            if payload["output_config"] != {"effort": "xhigh"}:
                raise AssertionError("wrong count reasoning effort")
            if payload["messages"][0]["role"] != "user":
                raise AssertionError("wrong count message role")
            count = (self.count_sequence.pop(0) if self.count_sequence else
                     int(len(payload["messages"][0]["content"]) * 0.275) + 2)
            self.counted_tokens = count
            return Response(json.dumps({"input_tokens": count}).encode())
        self.completion_body = json.loads(request.data)
        content = self.completion_body["messages"][0]["content"]
        facts = long._facts(self.completion_body["seed"])
        answer = "\n".join(f"{label}: {fact}" for label, fact in zip(("BEGINNING", "MIDDLE", "END"), facts))
        sse = [
            {"choices": [{"delta": {"reasoning_content": "checking"}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": answer}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}],
             "usage": {"prompt_tokens": self.counted_tokens + 2, "completion_tokens": 25},
             "timings": {"prompt_ms": 1000, "prompt_n": self.counted_tokens, "cache_n": 2}},
        ]
        wire = b"".join(b"data: " + json.dumps(item).encode() + b"\n\n" for item in sse) + b"data: [DONE]\n\n"
        return Response(wire)

    @staticmethod
    def assert_timeout(timeout):
        if timeout < 100:
            raise AssertionError("long request timeout is too short")


class WinIqLongTests(unittest.TestCase):
    def test_facts_are_seeded_and_placed_at_start_middle_end(self):
        a, facts_a = long._content(42, 12)
        b, facts_b = long._content(42, 12)
        self.assertEqual(a, b)
        self.assertEqual(facts_a, facts_b)
        rows = a.splitlines()
        self.assertIn(facts_a[0], rows[2])
        self.assertIn(facts_a[1], rows[2 + 12 // 2])
        self.assertIn(facts_a[2], rows[2 + 11])
        self.assertNotEqual(facts_a, long._facts(43))

    def test_run_long_measures_target_streams_and_returns_redacted_metrics(self):
        opener = FakeOpener()
        result = long.run_long(opener, "http://localhost:5310/", "test-model", 2027)
        body = opener.completion_body
        self.assertGreaterEqual(result["prompt_tokens"], long.MIN_TOKENS)
        self.assertLessEqual(result["prompt_tokens"], long.MAX_TOKENS)
        self.assertEqual(result["usage_prompt_tokens"], result["prompt_tokens"])
        self.assertEqual(result["count_tokens_delta"], 2)
        self.assertGreaterEqual(result["output_slack_tokens"], 2000)
        self.assertEqual(result["recall"], 3)
        self.assertEqual(result["finish"], "stop")
        self.assertTrue(result["sse_done"])
        self.assertIsNotNone(result["ttft_s"])
        self.assertGreater(result["prefill_tok_s"], 0)
        self.assertEqual(body["reasoning_effort"], "xhigh")
        self.assertEqual((body["temperature"], body["top_p"], body["seed"]), (0, 1, 2027))
        self.assertNotIn("max_tokens", body)
        self.assertGreaterEqual(opener.count_calls, 2)
        self.assertTrue(all(url.endswith("/v1/messages/count_tokens") for url in opener.count_urls))
        self.assertNotIn("answer", result)
        self.assertNotIn("reasoning", result)
        self.assertEqual(len(result["prompt_sha256"]), 64)

    def test_smaller_context_only_changes_this_request(self):
        for ctx in (65536, 131072):
            opener = FakeOpener()
            result = long.run_long(opener, "http://localhost:5310", "test-model", 42003,
                                   context=ctx, max_tokens=2048)
            self.assertLessEqual(abs(result["prompt_tokens"] - (ctx - 2644)), 500)
            self.assertEqual(result["output_slack_tokens"], ctx - result["prompt_tokens"])
            self.assertEqual(opener.completion_body["max_tokens"], 2048)
        self.assertEqual(long.CONTEXT_TOKENS, 262144)

    def test_calibration_retries_after_oversized_candidate(self):
        opener = FakeOpener()
        opener.count_sequence = [100, 260500, 259600]
        result = long.run_long(opener, "http://localhost:5310", "test-model", 7)
        self.assertEqual(opener.count_calls, 3)
        self.assertEqual(result["count_tokens_input_tokens"], 259600)
        self.assertEqual(result["usage_prompt_tokens"], 259602)
        self.assertGreaterEqual(result["output_slack_tokens"], 2000)

    def test_unsupported_tokenizer_fails_before_generation(self):
        class MissingTokenizer:
            def open(self, request, timeout):
                raise OSError("404")

        with self.assertRaisesRegex(RuntimeError, "未发送生成请求"):
            long.run_long(MissingTokenizer(), "http://localhost:5310", "m", 1)


if __name__ == "__main__":
    unittest.main()
