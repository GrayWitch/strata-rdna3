"""Simulated three-round local calibration; never starts an engine or queries a GPU."""

import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import win_local_tune as tune


class LocalTuningTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.cfg = {
            "effort": "xhigh",
            "device": {"free_mib": 19800, "gpu_mib": 20464, "supported": True},
            "args": ["--expert-cache", "4800", "--prefill", "2048", "--spec", "4"],
        }
        self.core = SimpleNamespace(
            ROOT=Path("fake"),
            ENV={},
            log=Mock(),
            fast_memory_available=Mock(return_value=True),
            config=Mock(return_value=self.cfg),
        )
        self.path = self.mock(tune.policy, "path", return_value=Mock())
        self.record = self.mock(tune.policy, "record", return_value="success")
        self.review = self.mock(tune.tune_review, "write_review", return_value="")
        self.apply = self.mock(tune.policy, "apply", return_value={"args": []})
        self.arm = self.mock(tune.bench, "_run_arm", side_effect=self.measure)
        self.same_slots = False
        self.faster_prefill = True

    def mock(self, obj, attr, **kw):
        p = patch.object(obj, attr, **kw)
        self.addCleanup(p.stop)
        return p.start()

    def measure(self, core, args, arm, cfg, env, rnd, prompt, sha):
        self.assertEqual(args.deploy, self.core.ROOT)
        self.assertEqual(arm, "auto")
        slots = 5000 if "auto" in cfg["args"] and not self.same_slots else 4800
        ms = 800 if "4096" in cfg["args"] and self.faster_prefill else 1000
        return [
            {"round": rnd},
            {
                "round": rnd,
                "input_tokens": 62875,
                "output_tokens": 300,
                "prompt_ms": ms,
                "predicted_ms": 2100,
            },
        ], slots

    def test_interleaved_three_rounds_with_conditional_pair(self):
        self.assertEqual(tune.run(self.core, "imported", 65536), "success")
        self.assertEqual(self.arm.call_count, 15)
        results = self.record.call_args.args[2]
        self.assertEqual(set(results), set(tune.LABELS))
        for item in results.values():
            self.assertEqual([r["round"] for r in item["rows"]], [1, 1, 2, 2, 3, 3])
        self.assertNotIn("--pcie-mode", self.cfg["args"])
        self.assertEqual(results["cache"]["slots"], [5000] * 3)
        self.assertEqual(self.arm.call_args_list[4].args[3]["args"][-2:], ["--pcie-mode", "kernel"])

    def test_review_is_independent_of_fast_path_and_tail_selection(self):
        self.review.return_value = "需要复评"
        self.assertEqual(tune.run(self.core, "new", 131072), "success")
        self.review.assert_called_once_with(self.core.ROOT, self.cfg, self.record.call_args.args[2])
        self.core.log.assert_any_call("需要复评")
        self.apply.return_value = self.cfg
        self.review.side_effect = OSError("no space")
        with (
            patch("win_tail_ab.measure", return_value=[]) as measure,
            patch.object(tune.tail_policy, "record", return_value=True),
        ):
            self.assertIn("检查点", tune.run(self.core, "new", 32768))
            measure.assert_called_once()
        self.assertTrue(any("no space" in str(c) for c in self.core.log.call_args_list))

    def test_skips_duplicates_and_unpromising_pair(self):
        self.same_slots = True
        self.faster_prefill = False
        tune.run(self.core, "new", 32768)
        self.assertEqual(set(self.record.call_args.args[2]), {"base", "transfer", "prefill"})
        self.assertEqual(self.arm.call_count, 10)

    def test_tail_test_only_follows_untuned_base_at_shorter_limits(self):
        self.apply.return_value = self.cfg
        with (
            patch("win_tail_ab.measure", return_value=[]) as measure,
            patch.object(tune.tail_policy, "record", return_value=True),
        ):
            self.assertIn("检查点", tune.run(self.core, "new", 32768))
            self.assertEqual(tune.run(self.core, "new", 131072), "success")
            measure.assert_called_once()

    def test_old_pcie_win_is_preserved(self):
        self.core.config.side_effect = [self.cfg, {"args": ["--pcie-mode", "kernel"]}]
        self.assertIn("保留", tune.run(self.core, "xl", 262144))
        self.arm.assert_not_called()
        self.record.assert_not_called()

    def test_bad_context_and_manual_override(self):
        with self.assertRaises(ValueError):
            tune.run(self.core, "new", 8192)
        with patch.dict(os.environ, {"STRATA_LOCAL_AUTO_PCIE": "0"}), self.assertRaises(ValueError):
            tune.run(self.core, "new", 65536)
        self.arm.assert_not_called()

    def test_resource_pressure_or_failure_never_publishes_partial_results(self):
        self.core.fast_memory_available.side_effect = [True, True, False]
        with self.assertRaises(RuntimeError):
            tune.run(self.core, "new", 65536)
        self.assertEqual(self.arm.call_count, 1)
        self.core.fast_memory_available.side_effect = None
        self.arm.side_effect = RuntimeError("bad worker")
        with self.assertRaisesRegex(RuntimeError, "worker"):
            tune.run(self.core, "new", 65536)
        self.record.assert_not_called()

    def test_vram_probe_required_and_bounded(self):
        for free in (None, 0, False, 18415, 20999):
            self.cfg["device"]["free_mib"] = free
            with self.assertRaises(RuntimeError):
                tune.run(self.core, "new", 65536)
        self.arm.assert_not_called()

    def test_configuration_changed_or_failed_write(self):
        self.path.side_effect = [Path("a"), Path("b")]
        with self.assertRaisesRegex(RuntimeError, "配置"):
            tune.run(self.core, "new", 65536)
        self.record.assert_not_called()
        self.path.side_effect = None
        self.path.return_value.is_file.return_value = False
        with self.assertRaises(RuntimeError):
            tune.run(self.core, "new", 65536)


class IsolationTests(unittest.TestCase):
    def test_only_exact_launcher_is_ignored(self):
        with (
            patch.object(tune.bench.swift, "strata_pids", return_value={12, 34}),
            patch.object(tune.bench, "_is_launcher", side_effect=lambda pid, root: pid == 12),
        ):
            self.assertEqual(tune.bench.engine_pids(Path("root")), {34})

    def test_user_service_only_stops_owned_test_tree(self):
        from unittest.mock import MagicMock

        proc = Mock()
        proc.poll.return_value = None
        done = Mock()
        done.wait.side_effect = [False, False, True]
        with (
            patch.object(tune.bench.socket, "create_connection", side_effect=[OSError(), MagicMock()]),
            patch.object(tune.bench, "_stop_test") as stop,
        ):
            tune.bench._yield_to_manager(proc, done)
            stop.assert_called_once_with(proc)

    def test_no_user_service_and_finished_test_never_send_kill(self):
        proc = Mock()
        proc.poll.side_effect = [None, 0]
        done = Mock()
        done.wait.side_effect = [False, False, True]
        with (
            patch.object(tune.bench.socket, "create_connection", side_effect=OSError()),
            patch.object(tune.bench, "_stop_test") as stop,
        ):
            tune.bench._yield_to_manager(proc, done)
            stop.assert_not_called()
