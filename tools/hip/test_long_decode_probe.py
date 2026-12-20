import io
import types
import unittest
from unittest import mock

import long_decode_probe as p

DONE = (
    "DONE 256 131072 29004.4 1499.7 length 120 194 0 0 0 0 0 0.0 "
    "131072 0 chunk=6144 experts_streamed=41844"
)


def _res(**changes):
    base = {
        "done": DONE,
        "generated": 256,
        "decode": 1499.7,
        "reused": False,
        "read_tokens": 131072,
        "read": 29004.4,
    }
    base.update(changes)
    return base


class PromptTests(unittest.TestCase):
    seeds = (518, 519, 520)

    def test_m_build_prompt_contract_with_list_encoder(self):
        for seed in self.seeds:
            with self.subTest(seed=seed):
                ids, expected = p.m.build_prompt(seed, 2048, list)
                self.assertEqual(len(ids), 2048)
                self.assertEqual(ids[-len(p.m.TAIL):], list(p.m.TAIL))
                self.assertIsInstance(expected, str)

    def test_build_probe_prompt_length_marker_expected_and_suffix(self):
        chat_suffix = p.m.TAIL[p.m.TAIL.index("<|im_end|>"):]
        new_suffix = (
            "\n第一行只输出复核单上的六位最终出库编号。"
            "第二行起撰写一份至少1200汉字的详细物流风险分析和改善建议。"
            + chat_suffix
        )
        for seed in self.seeds:
            with self.subTest(seed=seed):
                ids, expected = p.build_probe_prompt(seed, 2048, list)
                text = "".join(ids)
                self.assertEqual(len(ids), 2048)
                self.assertTrue(expected)
                self.assertIn("复核单", text)
                self.assertIn(p.m.MARKER + expected, text)
                self.assertTrue(text.endswith(new_suffix))


class CheckResultTests(unittest.TestCase):
    def test_grade_content_and_format_separately(self):
        self.assertEqual(p.grade_first_line("编号：**114250**\n其他信息", "114250"),
                         {"id_correct": True, "first_line_exact": False})
        self.assertEqual(p.grade_first_line("114250\n正文", "114250"),
                         {"id_correct": True, "first_line_exact": True})
        for bad in ("", "0114250", "114250 或 224250", "正文\n114250", "224250"):
            self.assertFalse(p.grade_first_line(bad, "114250")["id_correct"])

    def test_valid_done_line(self):
        stats = p.check_result(_res(), 256, 131072)
        self.assertEqual(
            stats,
            {
                "read_tps": round(131072 * 1000 / 29004.4, 2),
                "gen_tps": round(256 * 1000 / 1499.7, 2),
                "drafts_accepted": 120,
                "drafts_offered": 194,
            },
        )

    def test_rejects_reused_prefix(self):
        with self.assertRaises(p.m.ProtocolError):
            p.check_result(_res(reused=True), 256, 131072)

    def test_rejects_wrong_read_count(self):
        bad_done = DONE.replace("0.0 131072 0", "0.0 131071 0")
        for res in (_res(read_tokens=131071), _res(done=bad_done)):
            with self.subTest(res=res):
                with self.assertRaises(p.m.ProtocolError):
                    p.check_result(res, 256, 131072)

    def test_rejects_bad_result_fields(self):
        cases = [
            ("partial generation", _res(generated=255)),
            ("bad finish", _res(done=DONE.replace(" length ", " stop "))),
            ("zero time", _res(decode=0.0)),
        ]
        for label, res in cases:
            with self.subTest(label=label):
                with self.assertRaises(p.m.ProtocolError):
                    p.check_result(res, 256, 131072)


class OverflowTests(unittest.TestCase):
    def test_rejects_context_overflow(self):
        args = types.SimpleNamespace(tokens=p.MAX_CONTEXT - 64, gen=64)

        with self.assertRaisesRegex(ValueError, "context overflow"):
            p.run_probe(args)


    def test_smaller_window_also_needs_reserve(self):
        args = types.SimpleNamespace(tokens=65536 - 64, gen=64, window=65536)
        with self.assertRaisesRegex(ValueError, "context overflow"):
            p.run_probe(args)


class TestDFlashArgs(unittest.TestCase):
    def setUp(self):
        self.cmd = ["eng", "--serve", "--pack", "pk", "--native", "n", "--native-dense-gguf", "n",
            "--ple-gguf", "ple", "--expert-profile", "ep", "--mtp", "m", "--mtp-draft-vocab", "v",
            "--expert-cache", "c", "--prefill", "6144", "--max-context", "262144", "--kv", "int8",
            "--vram-reserve-mib", "2048", "--kv-grow", "--conversation-cache-slots", "0", "--spec", "4",
            "--spec-min-p", "0.5", "--mtp-q4", "proj", "--suffix-draft", "0"]
        self.expected = ["eng", "--serve", "--pack", "pk", "--native", "n", "--native-dense-gguf", "n",
            "--ple-gguf", "ple", "--expert-profile", "ep", "--expert-cache", "c", "--prefill", "6144",
            "--max-context", "262144", "--kv", "int8", "--vram-reserve-mib", "2048", "--kv-grow",
            "--conversation-cache-slots", "0", "--spec", "8", "--suffix-draft", "3", "--draft-conf",
            "0.35", "--draft", "dflash2", "--draft-model", "pk", "--draft-fallback", "none",
            "--draft-tap", "block-input"]

    def test_convert_and_no_mutate(self):
        before = list(self.cmd)
        self.assertEqual(p.dflash_args(self.cmd, "pk"), self.expected)
        self.assertEqual(self.cmd, before)

    def test_malformed(self):
        for bad in ([], "not-list", self.cmd + [1], self.cmd[:-1], self.cmd + ["--spec", "2"]):
            with self.assertRaises(ValueError):
                p.dflash_args(bad, "pk")
        with self.assertRaises(ValueError):
            p.dflash_args(self.cmd, None)


class TestLongDecodeProbeMain(unittest.TestCase):
    BASE_ARGV = [
        "--engine", "engine",
        "--deployment", "deployment",
        "--model-dir", "model",
        "--output", "output",
        "--tokens", "1024",
        "--seed", "518",
    ]

    def test_safe_defaults(self):
        with mock.patch.object(p, "run_probe") as run_probe:
            p.main(self.BASE_ARGV)
        run_probe.assert_called_once()
        args = run_probe.call_args.args[0]
        self.assertEqual(args.window, p.MAX_CONTEXT)
        self.assertEqual(args.cache, "auto")
        self.assertEqual(args.drafter, "mtp")
        self.assertEqual(args.gen, 256)
        self.assertEqual(args.reserve_mib, 2048)
        self.assertFalse(args.auto_residency)
        self.assertFalse(args.draft_cost)
        self.assertIsNone(args.adapt_decay)
        self.assertIsNone(args.kv_init)
        self.assertFalse(args.profile)
        self.assertEqual(args.tokens, 1024)
        self.assertEqual(args.seed, 518)

    def test_opt_in_boundaries(self):
        for kv_init in (32768, 65536):
            for reserve_mib in (2048, 16384):
                with self.subTest(kv_init=kv_init, reserve_mib=reserve_mib):
                    argv = self.BASE_ARGV + [
                        "--auto-residency",
                        "--kv-init", str(kv_init),
                        "--reserve-mib", str(reserve_mib),
                        "--profile",
                    ]
                    with mock.patch.object(p, "run_probe") as run_probe:
                        p.main(argv)
                    run_probe.assert_called_once()
                    args = run_probe.call_args.args[0]
                    self.assertTrue(args.auto_residency)
                    self.assertEqual(args.kv_init, kv_init)
                    self.assertEqual(args.reserve_mib, reserve_mib)
                    self.assertTrue(args.profile)

    def test_invalid_boundaries(self):
        cases = [
            (["--window", "65537"], "invalid choice"),
            (["--reserve-mib", "2047"], "--reserve-mib must be in 2048..16384"),
            (["--reserve-mib", "16385"], "--reserve-mib must be in 2048..16384"),
            (["--kv-init", "32767"], "invalid choice"),
            (["--kv-init", "65537"], "invalid choice"),
            (["--gen", "0"], "--gen must be positive"),
            (["--draft-cost"], "requires --drafter dflash2"),
            (["--adapt-decay", "nan"], "--adapt-decay must be between"),
            (["--adapt-decay", "1"], "--adapt-decay must be between"),
            (["--draft-cost", "--adapt-decay", "0.92"], "not allowed with argument"),
        ]
        for extra, expected_error in cases:
            with self.subTest(extra=extra):
                with mock.patch.object(p, "run_probe") as run_probe:
                    with mock.patch("sys.stderr", new_callable=io.StringIO) as stderr:
                        with self.assertRaises(SystemExit) as raised:
                            p.main(self.BASE_ARGV + extra)
                self.assertEqual(raised.exception.code, 2)
                run_probe.assert_not_called()
                self.assertIn(expected_error, stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
