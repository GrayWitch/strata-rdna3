import io
import json
import random
import re
import tempfile
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

class FakeTokenizer:
    last = None
    def __init__(self, tokens, merges, token_type, pre, special_ids):
        self.args = (tokens, merges, token_type, pre, special_ids)
        FakeTokenizer.last = self
    def encode(self, text, parse_special=False):
        return [ord(c) for c in text]
    def decode(self, ids):
        return "".join(map(chr, ids))

import mmq_prompt_bench as bench

class FakeOut:
    def __init__(self, lines):
        self.lines = iter(lines)
    def readline(self):
        return next(self.lines, "")

class BenchTests(unittest.TestCase):
    def test_tokens_and_output(self):
        for n in (1024, 262080):
            self.assertEqual(bench.validate_tokens(n), n)
        for n in (1023, 262081):
            with self.assertRaises(ValueError):
                bench.validate_tokens(n)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "new"
            self.assertEqual(bench.make_output(out), out)
            self.assertTrue((out / "state").is_dir())
            with self.assertRaises(FileExistsError):
                bench.make_output(out)

    @patch.object(bench.strata_tokenizer, "Tokenizer", FakeTokenizer)
    def test_tokenizer_loader(self):
        with tempfile.TemporaryDirectory() as td:
            pack = Path(td) / "pack"
            t = pack / "tokenizer"
            t.mkdir(parents=True)
            (t / "vocab.json").write_text(json.dumps({"a": 1, "b": 0}), encoding="utf8")
            (t / "tokenizer.json").write_text(json.dumps({"pre": {"x": 1}, "special_ids": [0]}), encoding="utf8")
            (t / "merges.txt").write_text("a b\nc d", encoding="utf8")
            (t / "token_type.json").write_text('["x", "y"]', encoding="utf8")
            tok = bench.load_tokenizer(pack)
            self.assertIs(tok, FakeTokenizer.last)
            tokens, merges, types_, pre, special = tok.args
            self.assertEqual(tokens, ["b", "a"])
            self.assertEqual(merges, ["a b", "c d"])
            self.assertEqual(types_, ["x", "y"])
            self.assertEqual(pre, {"x": 1})
            self.assertEqual(special, [0])

    def test_model_layouts(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            std = root / "std"
            (std / "pack").mkdir(parents=True)
            (std / "trunk.gguf").write_text("x")
            (std / "mtp").mkdir()
            m = bench.resolve_model(std)
            self.assertEqual((m.pack, m.native, m.mtp),
                             (std / "pack", std / "trunk.gguf", std / "mtp"))
            leg = root / "legacy"
            (leg / "gsq-native-pack").mkdir(parents=True)
            (leg / "qwen4-gsq-trunk40.gguf").write_text("x")
            (leg / "mtp-q4-from-gsq").mkdir()
            (leg / "ple.gguf").write_text("x")
            m = bench.resolve_model(leg)
            self.assertEqual(m.pack, leg / "gsq-native-pack")
            self.assertEqual(m.ple, leg / "ple.gguf")
            with self.assertRaises(FileNotFoundError):
                bench.resolve_model(root / "missing")

    def test_args_and_env(self):
        dep = Path("dep")
        m = bench.Model(Path("p"), Path("n"), Path("m"), Path("ple"))
        a = bench.build_engine_args(Path("exe"), dep, m, 131072)
        i = a.index("--max-context")
        self.assertEqual(a[0], "exe")
        self.assertIn("--ple-gguf", a)
        self.assertEqual(a[i + 1], "262144")
        a2 = bench.build_engine_args(Path("exe"), dep, bench.Model(Path("p"), Path("n"), Path("m"), None), 1024)
        self.assertEqual(a2[a2.index("--max-context") + 1], "131072")
        self.assertNotIn("--ple-gguf", a2)
        base = {"STRATA_X": "1", "HIP_X": "2", "ROCM_X": "3", "AMD_X": "4",
                "ROCBLAS_X": "5", "SystemRoot": "C:/Windows", "OPENAI_API_KEY": "secret"}
        with patch.dict("os.environ", base, clear=True):
            e = bench.build_env(dep, Path("state"), "mmq")
        self.assertNotIn("STRATA_X", e)
        self.assertNotIn("OPENAI_API_KEY", e)
        self.assertEqual(e["STRATA_PF_F16"], "0")
        self.assertEqual(e["STRATA_PF_FUSED"], "0")
        self.assertEqual(e["STRATA_ARENA_PIN_GIB"], "8")
        self.assertEqual(e["STRATA_DATA_DIR"], "state")
        with patch.dict("os.environ", {}, clear=True):
            q = bench.build_env(dep, Path("state"), "quad")
            d = bench.build_env(dep, Path("state"), "default")
        self.assertEqual(q["STRATA_PF_F16_QUAD"], "128")
        self.assertNotIn("STRATA_PF_F16", d)

    def test_prompt(self):
        self.assertEqual(bench.CITIES, ("广州", "上海", "成都", "郑州", "杭州", "苏州"))
        self.assertEqual(bench.HEAD, "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n第")
        self.assertEqual(bench.TAIL, "\n请只输出复核单上的六位最终出库编号，不要解释。<|im_end|>\n<|im_start|>assistant\n<think></think>")
        tok = FakeTokenizer([], [], [], {}, {})
        seed = 518
        ids, expected = bench.build_prompt(seed, 1024, tok.encode)
        self.assertEqual(len(ids), 1024)
        self.assertEqual(expected, str(random.Random(seed).randrange(100000, 999999)))
        head = tok.encode(bench.HEAD + str(seed) + "批物流收据。查找复核单上唯一的最终出库编号。\n")
        tail = tok.encode(bench.TAIL)
        marker = tok.encode(bench.MARKER + expected + "。\n")
        size = 1024 - len(head) - len(tail) - len(marker)
        pos = int(size * 0.12)
        self.assertEqual(ids[len(head) + pos:len(head) + pos + len(marker)], marker)
        text = tok.decode(ids)
        self.assertTrue(text.endswith(bench.TAIL))
        cities = set(re.findall(r"记录\d+：([^仓]+)仓库", text))
        self.assertTrue(cities)
        self.assertTrue(cities <= set(bench.CITIES))
        for seed, frac in ((519, 0.51), (520, 0.88)):
            ids2, expected2 = bench.build_prompt(seed, 1024, tok.encode)
            marker2 = tok.encode(bench.MARKER + expected2 + "。\n")
            pos2 = int(size * frac)
            self.assertEqual(ids2[len(head) + pos2:len(head) + pos2 + len(marker2)], marker2)

    def test_protocol_valid_and_ready(self):
        inp = io.StringIO()
        out = FakeOut(["RESUME 0\n", "PP 2 2 10 200.0\n", "REUSED 0\n", "T 65\n", "DONE 1 2 10.0 5.0 ok 0 0 0\n"])
        res = bench.generate(inp, out, [1, 2], 4, FakeTokenizer([], [], [], {}, {}).decode)
        self.assertEqual(inp.getvalue(), "GEN 4 1 2\n")
        self.assertEqual(res["answer"], "A")
        self.assertEqual(res["read"], 10.0)
        self.assertEqual(res["decode"], 5.0)
        self.assertEqual(res["read_tokens"], 2)
        self.assertEqual(res["reused"], 0)
        self.assertEqual(res["done"], "DONE 1 2 10.0 5.0 ok 0 0 0")
        self.assertEqual(bench.wait_ready(FakeOut(["info\n", "READY 1\n"])), "READY 1")
        with self.assertRaises(bench.ProtocolError):
            bench.wait_ready(FakeOut([]))

    def test_protocol_rejects(self):
        cases = [
            ("DONE 1 3 10.0 5.0 ok 0 0 0", [1, 2], [65]),
            ("DONE 1 2 10.0 5.0 ok 0 0 1", [1, 2], [65]),
            ("DONE 1 2 10.0 5.0 nonfinite 0 0 0", [1, 2], [65]),
            ("DONE 1 2 nan 5.0 ok 0 0 0", [1, 2], [65]),
            ("DONE 0 2 10.0 5.0 ok 0 0 0", [1, 2], []),
            ("DONE 2 2 10.0 5.0 ok 0 0 0", [1, 2], [65]),
        ]
        for line, ids, toks in cases:
            with self.assertRaises(bench.ProtocolError):
                bench.parse_done(line, len(ids), toks, 4)
        with self.assertRaises(bench.ProtocolError):
            bench.generate(io.StringIO(), FakeOut(["ERR boom\n"]), [1], 2, str)
        with self.assertRaises(bench.ProtocolError):
            bench.generate(io.StringIO(), FakeOut(["WHAT\n"]), [1], 2, str)


class CleanupProtocolTests(unittest.TestCase):
    class FakeProc:
        def __init__(self, out):
            self.stdin, self.stdout, self.killed, self.waits = io.StringIO(), io.StringIO(out), False, []
        def poll(self): return None
        def kill(self): self.killed = True
        def wait(self, timeout=None):
            self.waits.append(timeout)
            return 0

    def _run(self, output, timer_cls=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "engine").write_text("x")
        (root / "deploy").mkdir()
        proc = self.FakeProc(output)
        tok = SimpleNamespace(encode=lambda text, parse_special=True: [1, 2],
                              decode=lambda ids: " ".join(map(str, ids)))
        args = SimpleNamespace(tokens=1024, engine=root / "engine", deployment=root / "deploy",
                               model_dir=root / "model", ple=None, output=root / "out", route="default")
        if timer_cls is None:
            class Timer:
                def __init__(self, *a): pass
                def start(self): pass
                def cancel(self): pass
            timer_cls = Timer
        patches = [
            patch.object(bench, "resolve_model", lambda *a, **k: SimpleNamespace(ple=root / "ple", pack=root / "pack")),
            patch.object(bench, "load_tokenizer", lambda p: tok),
            patch.object(bench, "build_env", lambda *a, **k: {}),
            patch.object(bench, "build_engine_args", lambda *a, **k: ["engine"]),
            patch.object(bench.subprocess, "Popen", lambda *a, **k: proc),
            patch.object(bench.threading, "Timer", timer_cls),
        ]
        with ExitStack() as stack:
            for p in patches: stack.enter_context(p)
            try: return bench.run_benchmark(args), root, proc
            except Exception as exc: return exc, root, proc

    def test_err_cleans_subprocess(self):
        exc, root, proc = self._run("READY\nERR bad\n")
        self.assertIsInstance(exc, bench.ProtocolError)
        self.assertTrue(proc.killed)
        self.assertEqual(proc.waits, [5])
        self.assertTrue(proc.stdin.closed and proc.stdout.closed)
        self.assertTrue((root / "out" / "failure.json").is_file())

    def test_cache_reuse_rejected(self):
        for line in ("RESUME 1\n", "REUSED 2\n"):
            with self.assertRaises(bench.ProtocolError):
                bench.generate(io.StringIO(), io.StringIO(line), [1, 2], 4, lambda ids: "")
        with self.assertRaises(bench.ProtocolError):
            bench.generate(io.StringIO(), io.StringIO("T 7\nDONE 1 4 1.0 0.1 ok 0 0 1\n"),
                           [1, 2, 3, 4], 4, lambda ids: "")

    def test_timeout_kills_engine(self):
        class ImmediateTimer:
            def __init__(self, interval, function): self.function = function
            def start(self): self.function()
            def cancel(self): pass
        exc, root, proc = self._run("", ImmediateTimer)
        self.assertIsInstance(exc, TimeoutError)
        self.assertTrue(proc.killed)
        self.assertTrue(proc.stdin.closed and proc.stdout.closed)


if __name__ == "__main__":
    unittest.main()
