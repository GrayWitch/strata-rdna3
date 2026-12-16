"""Independent fact, placement, and answer checks for quality_long."""

import re
import unittest

if __package__:
    from . import quality_long
else:
    import quality_long


class TestQualityLong(unittest.TestCase):
    values = (17, 23, 31, 12, 44, 19, 28, 36, 15, 41)

    def test_document_is_deterministic_and_respects_requested_scale(self):
        short = quality_long.document(20)
        long = quality_long.document(200)
        self.assertEqual(short, quality_long.document(20))
        self.assertEqual(len(short.splitlines()), 100)
        self.assertEqual(len(long.splitlines()), 200)

    def test_ten_authoritative_facts_are_evenly_spread(self):
        rows = quality_long.document(1000).splitlines()
        positions = []
        for i, value in enumerate(self.values, 1):
            matches = [
                p for p, row in enumerate(rows) if f"[CURRENT R{i:02d}-A]" in row
            ]
            self.assertEqual(len(matches), 1)
            pos = matches[0]
            positions.append(pos)
            row = rows[pos]
            self.assertIn(f"cargo count {value}; ACTIVE", row)
            self.assertIn(f"R{i:02d}-B test count {value + 100}", row)
            self.assertIn(f"R{i:02d}-A rev0 count {value + 7}", row)
        ratios = [p / len(rows) for p in positions]
        self.assertAlmostEqual(ratios[0], 0.01, delta=0.002)
        self.assertAlmostEqual(ratios[-1], 0.99, delta=0.002)
        for gap in (b - a for a, b in zip(positions, positions[1:])):
            self.assertAlmostEqual(gap, 0.98 * len(rows) / 9, delta=1)

    def test_cases_and_synthesis_answers_are_independently_calculated(self):
        cases = quality_long.cases()
        self.assertEqual(len(cases), 20)
        self.assertEqual(
            [case[0] for case in cases],
            [f"retrieval{i:02d}" for i in range(1, 11)]
            + [f"synthesis{i:02d}" for i in range(1, 11)],
        )
        a, b, c, d, e, f, g, h, i, j = self.values
        calculations = [
            sum(x for x in (a, c, e, g, i) if x > 20),
            (a + f + j) % 6,
            sorted((a, c, e, h, j))[2],
            sum(x >= 20 for x in (b, d, f, h, j)),
            (a + e + j) % 7,
            (b + h) * 2,
            sum(x > 25 for x in (b, e, g, j)),
            sum(x >= 15 for x in (a, d, f, i)),
            sum((b, c, h, j)) - max(b, c, h, j),
            sorted((a, b, f, g, j))[2] * 3,
        ]
        expected = [*self.values, *calculations]
        self.assertEqual([answer for _, _, answer in cases], [str(x) for x in expected])
        self.assertTrue(all(re.fullmatch(r"\d+", answer) for _, _, answer in cases))
        self.assertTrue(all("只回答" not in prompt for _, prompt, _ in cases))
        for _, prompt, _ in cases[10:]:
            ids = [int(x) for x in re.findall(r"R(\d{2})-A", prompt)]
            self.assertGreaterEqual(max(ids) - min(ids), 6)

    def test_no_rule_directive_and_invalid_sizes_rejected(self):
        self.assertNotIn("[RULE]", quality_long.document(100))
        for value in (0, -1, 1.5, "10", True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                quality_long.document(value)


if __name__ == "__main__":
    unittest.main()
