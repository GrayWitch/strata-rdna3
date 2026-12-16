import tempfile
import unittest
from pathlib import Path
from unittest import mock

import win_pcie_tune as t

EXPECTED_PAIRS = [("auto", 1), ("kernel", 1), ("kernel", 2), ("auto", 2), ("auto", 3), ("kernel", 3)]


def make_rec(**overrides):
    rec = {
        "usage": {"prompt_tokens": 12, "completion_tokens": 7, "total_tokens": 19},
        "timings": {"prompt_n": 12, "predicted_n": 7, "cache_n": 0, "prompt_ms": 120.0, "predicted_ms": 60.0},
        "finish": "stop",
        "sse_done": True,
        "answer_sha256": "a" * 64,
        "reasoning_sha256": "b" * 64,
    }
    rec.update(overrides)
    return rec


class PcieTuneTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.deploy = tmp.name

    def _patch(self, patcher):
        patcher.start()
        self.addCleanup(patcher.stop)

    def _argv(self, run):
        argv = ["--deploy", self.deploy, "--model-key", "test", "--ctx", "65536"]
        return argv + (["--run"] if run else [])

    def _invoke(self, run=True):
        return t.main(self._argv(run))

    def _start_run(
        self,
        existing=None,
        fp="fp1",
        slots=2,
        slots_change=False,
        raise_on=None,
        fp_after=None,
        auto_pcie=None,
    ):
        fake_os = mock.Mock(wraps=t.os)
        fake_os.name = "nt"
        env = {} if auto_pcie is None else {"STRATA_LOCAL_AUTO_PCIE": auto_pcie}
        self._patch(mock.patch.object(t, "os", fake_os))
        fake_os.environ = env
        self._patch(mock.patch.object(t.swift, "existing_strata", return_value=existing))
        self._patch(mock.patch.object(t.swift, "load_core"))
        self._patch(mock.patch.object(t.pcie_policy, "fingerprint", return_value=fp))
        self._patch(mock.patch.object(t.pcie_policy, "record"))
        t.swift.load_core.return_value.ENV = {}
        t.pcie_policy.record.return_value = ("auto", "keep default")
        t.swift.load_core.return_value.config.return_value = {"model_key": "test", "ctx": 65536}
        state = {"n": 0}

        def run_arm(core, args, arm, cfg, base_env, rnd, prompt, sha):
            state["n"] += 1
            if raise_on is not None and state["n"] == raise_on:
                raise RuntimeError("mid-run failure")
            if fp_after is not None and state["n"] == fp_after:
                t.pcie_policy.fingerprint.return_value = "fp2"
            value = slots + 1 if slots_change and state["n"] > 2 else slots
            return [{"arm": arm, "round": rnd}] * 2, value

        self._patch(mock.patch.object(t, "_run_arm", side_effect=run_arm))
        return t._run_arm, t.pcie_policy.record

    @staticmethod
    def pair(call):
        if "arm" in call.kwargs:
            return call.kwargs["arm"], call.kwargs["rnd"]
        return call.args[2], call.args[5]

    def test_dry_run_never_loads_core(self):
        with (
            mock.patch.object(t.swift, "load_core") as load_core,
            mock.patch.object(t.swift, "existing_strata", return_value=None),
            mock.patch.object(t.pcie_policy, "fingerprint", return_value="fp"),
            mock.patch.object(t.pcie_policy, "record") as record,
            mock.patch.object(t, "_run_arm") as run_arm,
        ):
            self._invoke(run=False)
        load_core.assert_not_called()
        run_arm.assert_not_called()
        record.assert_not_called()

    def test_windows_run_six_calls_twelve_rows_single_record(self):
        run_arm, record = self._start_run()
        self.assertEqual(self._invoke(), 0)
        self.assertEqual(run_arm.call_count, 6)
        self.assertEqual([self.pair(c) for c in run_arm.call_args_list], EXPECTED_PAIRS)
        record.assert_called_once()
        rows = record.call_args.args[2]
        self.assertEqual(len(rows), 12)
        self.assertEqual(
            [(r["arm"], r["round"]) for r in rows], [(a, r) for a, r in EXPECTED_PAIRS for _ in range(2)]
        )

    def test_existing_service_refuses_without_record(self):
        run_arm, record = self._start_run(existing=["strata-running"])
        with self.assertRaises(RuntimeError):
            self._invoke()
        record.assert_not_called()
        run_arm.assert_not_called()

    def test_fingerprint_change_mid_run_refuses(self):
        _, record = self._start_run(fp_after=2)
        with self.assertRaises(RuntimeError):
            self._invoke()
        record.assert_not_called()

    def test_slot_change_across_arms_refuses(self):
        _, record = self._start_run(slots_change=True)
        with self.assertRaises(RuntimeError):
            self._invoke()
        record.assert_not_called()

    def test_auto_pcie_env_refuses(self):
        run_arm, record = self._start_run(auto_pcie="1")
        with self.assertRaises(RuntimeError):
            self._invoke()
        record.assert_not_called()
        run_arm.assert_not_called()

    def test_mid_run_exception_refuses(self):
        _, record = self._start_run(raise_on=3)
        path = t.pcie_policy.cache_path(self.deploy, "fp1")
        path.parent.mkdir(parents=True)
        path.write_text("old result")
        with self.assertRaisesRegex(RuntimeError, "mid-run failure"):
            self._invoke()
        self.assertFalse(path.exists())
        record.assert_not_called()

    def test_worker_must_run_exact_command_once(self):
        log = Path(self.deploy, "worker.log")
        base = "test.exe --serve --max-context 65536"
        cmd = base + " --pcie-mode kernel"
        with mock.patch.object(t.swift, "parse_worker_metrics", return_value={"expert_cache_slots": 72}):
            for lines in ([base], [cmd, cmd], [cmd + " #879"], []):
                log.write_text("".join("engine started: " + line + "\n" for line in lines))
                with self.assertRaises(RuntimeError):
                    t._check_worker_log(log, "kernel", cmd)
            log.write_text("engine started: " + cmd + "\n")
            self.assertEqual(t._check_worker_log(log, "kernel", cmd), 72)

    def test_environment_whitelist(self):
        env = {
            "TEMP": "tmp",
            "PATH": "bin",
            "STRATA_API_KEY": "fake",
            "OTHER_SECRET": "fake",
            "PYTHONPATH": "ignore",
        }
        self.assertEqual(t._build_env(mock.Mock(ENV=env)), {"TEMP": "tmp", "PATH": "bin"})

    def test_validate_accepts_normal_rec(self):
        t._validate(make_rec())

    def test_validate_missing_field_raises(self):
        for field in ("usage", "timings", "finish", "sse_done", "answer_sha256", "reasoning_sha256"):
            rec = make_rec()
            del rec[field]
            with self.assertRaises(RuntimeError):
                t._validate(rec)
        for group, field in (
            ("usage", "prompt_tokens"),
            ("usage", "completion_tokens"),
            ("usage", "total_tokens"),
            ("timings", "prompt_n"),
            ("timings", "predicted_n"),
            ("timings", "cache_n"),
            ("timings", "prompt_ms"),
            ("timings", "predicted_ms"),
        ):
            rec = make_rec()
            del rec[group][field]
            with self.assertRaises(RuntimeError):
                t._validate(rec)

    def test_validate_bad_finish_raises(self):
        with self.assertRaises(RuntimeError):
            t._validate(make_rec(finish="length"))

    def test_validate_sse_not_done_raises(self):
        with self.assertRaises(RuntimeError):
            t._validate(make_rec(sse_done=False))

    def test_validate_nonzero_cache_n_raises(self):
        rec = make_rec()
        rec["timings"]["cache_n"] = 3
        with self.assertRaises(RuntimeError):
            t._validate(rec)

    def test_validate_token_count_mismatch_raises(self):
        rec = make_rec()
        rec["usage"]["total_tokens"] = 20
        with self.assertRaises(RuntimeError):
            t._validate(rec)
        rec = make_rec()
        rec["timings"]["prompt_n"] = 99
        with self.assertRaises(RuntimeError):
            t._validate(rec)


if __name__ == "__main__":
    unittest.main()
