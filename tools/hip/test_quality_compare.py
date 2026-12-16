"""Tests for the stand-alone three-round quality and speed comparator."""

import hashlib
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import quality_compare
import quality_long
import quality_math_logic
import quality_short


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


ANSWERS = dict(
    (item[0], item[2])
    for item in quality_math_logic.cases()
    + quality_short.cases()
    + quality_long.cases()
)
SUITE = digest("quality suite")
FINGERPRINT = digest("same baseline")


def make_records(target="combined"):
    result = []
    order = [
        (1, "base"),
        (1, target),
        (2, target),
        (2, "base"),
        (3, "base"),
        (3, target),
    ]
    for round_no, arm in order:
        rows = []

        def common(rid, n, long=False):
            return {
                "id": rid,
                "prompt": digest(
                    "fixed probe input" if rid == "probe" else f"{rid}:round{round_no}"
                ),
                "seed": 7 if rid == "probe" else 100 + round_no,
                "answer": digest(f"answer:{rid}:{round_no}:{arm}"),
                "reasoning": digest(f"reason:{rid}:{round_no}:{arm}"),
                "n": n,
                "out": 768 if rid == "probe" else 20,
                "pp": 1.0,
                "tg": 768 / (20 if arm == "base" else 20),
                "ttft": 0.01,
                "seconds": (120.0 if rid == "long" else 1.0 if rid == "probe" else 0.1)
                * (0.94 if rid == "long" and arm != "base" else 1.0),
                "finish": "length" if rid == "probe" else "stop",
                "values": {},
            }

        for qid in sorted(quality_compare._SHORT):
            row = common(qid, 100)
            row["values"] = {qid: ANSWERS[qid]}
            rows.append(row)
        row = common("long", 118000)
        row["values"] = {qid: ANSWERS[qid] for qid in quality_compare._LONG}
        rows.append(row)
        rows.append(common("probe", 125000))
        result.append(
            {
                "fingerprint": FINGERPRINT,
                "ctx": 131072,
                "arm": arm,
                "round": round_no,
                "slots": 2,
                "suite": SUITE,
                "rows": rows,
            }
        )
    return result


class QualityCompareTests(unittest.TestCase):
    def test_valid_three_round_comparison_allows_reasoning_differences(self):
        result = quality_compare.compare(make_records(), ANSWERS, SUITE)
        self.assertTrue(result["eligible"], result["reasons"])
        self.assertGreater(result["thinking_different"]["total_requests"], 0)
        self.assertEqual(result["thinking_different"]["long_requests"], 3)
        self.assertEqual(result["correct"]["combined"]["total"], 300)
        self.assertEqual(result["long_wins"], 3)

    def test_prefill_variant_valid_path(self):
        result = quality_compare.compare(make_records("prefill"), ANSWERS, SUITE)
        self.assertTrue(result["eligible"], result["reasons"])
        self.assertEqual(result["target_arm"], "prefill")

    def test_rejects_bool_integer_and_changed_fingerprint(self):
        records = make_records()
        records[0]["rows"][0]["seed"] = True
        with self.assertRaises(ValueError):
            quality_compare.compare(records, ANSWERS, SUITE)
        records = make_records()
        records[5]["fingerprint"] = digest("different baseline")
        with self.assertRaises(ValueError):
            quality_compare.compare(records, ANSWERS, SUITE)

    def test_rejects_bad_order_and_missing_answer(self):
        records = make_records()
        records[2], records[3] = records[3], records[2]
        with self.assertRaises(ValueError):
            quality_compare.compare(records, ANSWERS, SUITE)
        with self.assertRaises(ValueError):
            quality_compare.compare(
                make_records(),
                {k: v for k, v in ANSWERS.items() if k != "math20"},
                SUITE,
            )

    def test_rejects_unpaired_prompt_and_constant_cross_round_input(self):
        records = make_records()
        records[1]["rows"][0]["prompt"] = digest("mismatched")
        with self.assertRaises(ValueError):
            quality_compare.compare(records, ANSWERS, SUITE)
        records = make_records()
        for rec in records:
            for row in rec["rows"]:
                if row["id"] == "math01":
                    row["prompt"] = digest("same all rounds")
                    row["seed"] = 1
                    row["n"] = 100
        with self.assertRaises(ValueError):
            quality_compare.compare(records, ANSWERS, SUITE)


class ContentAuditTests(unittest.TestCase):
    def test_verified_format_error_is_not_twenty_wrong_facts(self):
        import random

        records = make_records()
        row = records[1]["rows"][-2]
        ids = sorted(row["values"])
        random.Random(4722).shuffle(ids)
        row["values"] = dict.fromkeys(ids)
        row["answer"] = digest(",".join(ANSWERS[k] for k in ids))
        report = quality_compare.compare(records, ANSWERS, SUITE)
        self.assertFalse(report["eligible"])
        self.assertEqual(report["correct"]["combined"]["total"], 280)
        self.assertEqual(report["audit"]["combined"]["content_correct"], 300)
        self.assertEqual(report["audit"]["combined"]["format_failures"], [[1, "long"]])
        row["answer"] = digest("anything else")
        report = quality_compare.compare(records, ANSWERS, SUITE)
        self.assertEqual(report["audit"]["combined"]["content_correct"], 280)
        self.assertEqual(report["audit"]["combined"]["unresolved"], [[1, "long"]])


if __name__ == "__main__":
    unittest.main()
