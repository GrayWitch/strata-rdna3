import unittest
from residency_counters import parse_done, parse_profile

DONE = "DONE 256 261632 54093.0 1985.7 length 114 231 0 119630 119711 0 0 0.0 261632 289 chunk=6144 experts_streamed=89827"
TIMING = "strata decode timing: {w} windows, 12.5 tokens/window, 100.0 ms/window, verify 80.0 + draft 20.0, CPU experts 10.0, VRAM hits 30.0, PCIe 5.0, 1.0 swaps/window"
GPU = "strata decode GPU stages (ms/window): total 100.0 ms/window over {gw} windows | GDN layers waitA 1.5 waitB 2.0 PCIe grp 3.0 | QSA layers waitCPU 0.5 VRAM hits 4.0"

WARM = TIMING.format(w=1) + "\n" + GPU.format(gw=1) + "\n"


class TestResidencyCounters(unittest.TestCase):
    def test_done_offloaded_index_and_rates(self):
        d = parse_done(DONE)
        self.assertEqual(d["offloaded"], 289)
        self.assertAlmostEqual(d["hit_rate"], 119630 / 119711)
        self.assertAlmostEqual(d["routed_hit_rate"], 119630 / (119711 + 289))
        self.assertAlmostEqual(d["draft_rate"], 114 / 231)
        self.assertAlmostEqual(d["offloaded_per_token"], 289 / 256)

    def test_done_zeros_have_none_rates(self):
        d = parse_done("DONE 1 1 1.0 1.0 length 0 0 0 0 0 0 0 0.0 1 0 experts_streamed=0")
        self.assertIsNone(d["hit_rate"])
        self.assertIsNone(d["routed_hit_rate"])

    def test_done_rejects_invalid_counts(self):
        bad = [
            "DONE 1 1 1.0 1.0 length 0 0 0 0 0 0 0 0.0 1 -1 experts_streamed=0",
            "DONE 1 2 1.0 1.0 length 0 0 0 0 0 0 0 0.0 1 0 experts_streamed=0",
            "DONE 1 1 1.0 1.0 length 0 0 1 0 0 0 0 0.0 1 0 experts_streamed=0",
        ]
        for line in bad:
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse_done(line)

    def test_profile_uses_warmup_and_real_request(self):
        text = "\n".join([
            TIMING.format(w=1, gw=1),
            GPU.format(gw=1).replace("total 100.0", "total 999.0"),
            TIMING.format(w=4, gw=4),
            GPU.format(gw=4),
        ])
        p = parse_profile(text)
        self.assertEqual(p["windows"], 4)
        self.assertEqual(p["gpu_windows"], 4)
        self.assertEqual(p["tokens_per_window"], 12.5)
        self.assertEqual(p["gpu_total_ms"], 100.0)

    def test_gpu_stage_addition_and_missing_stages(self):
        p = parse_profile(WARM + TIMING.format(w=4, gw=4) + "\n" + GPU.format(gw=4))
        self.assertAlmostEqual(p["gpu_wait_ms"], 4.0)
        self.assertEqual(p["gpu_wait_stages_ms"], {"waitA": 1.5, "waitB": 2.0, "waitCPU": 0.5})
        self.assertAlmostEqual(p["gpu_pcie_ms"], 3.0)
        self.assertAlmostEqual(p["gpu_hits_ms"], 4.0)
        gpu = "strata decode GPU stages (ms/window): total 10.0 ms/window over 4 windows | GDN layers waitA 1.5 | QSA layers waitB 2.0"
        p = parse_profile(WARM + TIMING.format(w=4, gw=4) + "\n" + gpu)
        self.assertAlmostEqual(p["gpu_wait_ms"], 3.5)
        self.assertIsNone(p["gpu_wait_stages_ms"]["waitCPU"])
        self.assertIsNone(p["gpu_pcie_ms"])
        self.assertIsNone(p["gpu_hits_ms"])

    def test_cpu_gpu_windows_differ_by_one(self):
        p = parse_profile(WARM + TIMING.format(w=4, gw=3) + "\n" + GPU.format(gw=3))
        self.assertEqual(p["windows"], 4)
        self.assertEqual(p["gpu_windows"], 3)

    def test_warmup_alone_is_not_a_measurement(self):
        with self.assertRaises(ValueError):
            parse_profile(WARM)

    def test_missing_final_gpu_stages_raises(self):
        text = "\n".join([TIMING.format(w=4, gw=4), GPU.format(gw=4), TIMING.format(w=4, gw=4)])
        with self.assertRaises(ValueError):
            parse_profile(text)

if __name__ == "__main__":
    unittest.main()
