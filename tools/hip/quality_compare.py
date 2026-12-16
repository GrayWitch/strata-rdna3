"""Validation and comparison of a three-round, paired quality/speed run."""

from __future__ import annotations

import hashlib
import math
import random
import re
from collections import defaultdict
from statistics import mean
from typing import Any


_HEX = re.compile(r"^[0-9a-fA-F]{64}$")
_SHORT = (
    {f"math{i:02d}" for i in range(1, 21)}
    | {f"logic{i:02d}" for i in range(1, 21)}
    | {f"code{i:02d}" for i in range(1, 21)}
    | {f"chinese{i:02d}" for i in range(1, 11)}
    | {f"instruction{i:02d}" for i in range(1, 11)}
)
_LONG = {f"retrieval{i:02d}" for i in range(1, 11)} | {
    f"synthesis{i:02d}" for i in range(1, 11)
}
_IDS = _SHORT | _LONG
_CLASSES = {
    "math": {x for x in _SHORT if x.startswith("math")},
    "logic": {x for x in _SHORT if x.startswith("logic")},
    "code": {x for x in _SHORT if x.startswith("code")},
    "chinese": {x for x in _SHORT if x.startswith("chinese")},
    "instruction": {x for x in _SHORT if x.startswith("instruction")},
    "retrieval": {x for x in _LONG if x.startswith("retrieval")},
    "synthesis": {x for x in _LONG if x.startswith("synthesis")},
}


def _integer(v: Any, label: str, minimum: int = 0) -> int:
    if not isinstance(v, int) or isinstance(v, bool) or v < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return v


def _number(v: Any, label: str, *, positive: bool = False) -> float:
    if (
        isinstance(v, bool)
        or not isinstance(v, (int, float))
        or not math.isfinite(v)
        or (positive and v <= 0)
        or (not positive and v < 0)
    ):
        raise ValueError(
            f"{label} must be a finite {'positive' if positive else 'nonnegative'} number"
        )
    return float(v)


def _digest(v: Any, label: str) -> str:
    if not isinstance(v, str) or not _HEX.fullmatch(v):
        raise ValueError(f"{label} must be a 64-character hex digest")
    return v.lower()


def _content(row, rnd, answers):
    """Audit presentation-only errors separately. Never override the strict ledger."""
    values = row["values"]
    if None not in values.values() or row["id"].startswith("instruction"):
        return values
    # Synthetic finals were originally retained by digest only. Credit a rendering
    # in the secondary report only if the *entire* byte string can be verified.
    if row["id"] == "long":
        keys = sorted(_LONG)
        random.Random(4721 + rnd).shuffle(keys)
        numbers = [answers[k] for k in keys]
        renderings = []
        for separator in (",", ", "):
            sequence = separator.join(numbers)
            renderings.extend(
                (
                    sequence,
                    "```json\n[" + sequence + "]\n```",
                    "```\n[" + sequence + "]\n```",
                )
            )
    else:
        keys = [row["id"]]
        number = answers[row["id"]]
        renderings = ["**" + number + "**", "`" + number + "`", number + "。"]
    if any(
        hashlib.sha256(text.encode()).hexdigest() == row["answer"]
        for text in renderings
    ):
        return {k: answers[k] for k in keys}
    return values


def _audit(records, answers):
    result = {}
    for rec in records:
        stats = result.setdefault(
            rec["arm"], {"content_correct": 0, "format_failures": [], "unresolved": []}
        )
        for row in rec["rows"]:
            if not row["values"]:
                continue
            values = _content(row, rec["round"], answers)
            stats["content_correct"] += sum(v == answers[k] for k, v in values.items())
            if None in row["values"].values():
                stats["format_failures"].append([rec["round"], row["id"]])
            if None in values.values():
                stats["unresolved"].append([rec["round"], row["id"]])
    return result


def compare(records: list[dict], answers: dict[str, str], suite: str) -> dict:
    """Validate six AB/BA/AB runs and compare combined (or prefill) to base."""
    if not isinstance(records, list) or len(records) != 6:
        raise ValueError("records must contain exactly six arms")
    if (
        not isinstance(answers, dict)
        or set(answers) != _IDS
        or any(not isinstance(v, str) for v in answers.values())
    ):
        raise ValueError(
            "answers must contain exactly the 100 canonical question IDs with string answers"
        )
    suite = _digest(suite, "suite")

    all_rows: dict[tuple[int, str, str], dict] = {}
    fingerprints: list[str] = []
    slots: list[int] = []
    ctx_seen: set[int] = set()
    for rec in records:
        if not isinstance(rec, dict):
            raise ValueError("each arm must be an object")
        fp = _digest(rec.get("fingerprint"), "fingerprint")
        fingerprints.append(fp)
        ctx = _integer(rec.get("ctx"), "ctx", 1)
        if ctx not in (131072, 262144):
            raise ValueError("ctx must be 131072 or 262144")
        ctx_seen.add(ctx)
        arm = rec.get("arm")
        if arm not in ("base", "combined", "prefill"):
            raise ValueError("arm must be base, combined, or prefill")
        round_no = _integer(rec.get("round"), "round", 1)
        if round_no > 3:
            raise ValueError("round must be 1..3")
        slots.append(_integer(rec.get("slots"), "slots", 1))
        if slots[-1] > 10240:
            raise ValueError("expert slot count out of range")
        if _digest(rec.get("suite"), "record suite") != suite:
            raise ValueError("record suite does not match requested suite")
        rows = rec.get("rows")
        if not isinstance(rows, list) or len(rows) != 82:
            raise ValueError("each arm must contain 82 rows")
        local: set[str] = set()
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("each row must be an object")
            rid = row.get("id")
            if (
                not isinstance(rid, str)
                or rid not in _SHORT | {"long", "probe"}
                or rid in local
            ):
                raise ValueError("row IDs must be unique canonical IDs, long, or probe")
            local.add(rid)
            _digest(row.get("prompt"), "prompt")
            _digest(row.get("answer"), "answer")
            _digest(row.get("reasoning"), "reasoning")
            _integer(row.get("seed"), "seed")
            n = _integer(row.get("n"), "n", 1)
            out = _integer(row.get("out"), "out", 1)
            if n + out > ctx:
                raise ValueError("input plus output tokens exceed context")
            _number(row.get("pp"), "pp", positive=True)
            _number(row.get("tg"), "tg", positive=True)
            _number(row.get("ttft"), "ttft", positive=True)
            _number(row.get("seconds"), "seconds", positive=True)
            if row["ttft"] > row["seconds"]:
                raise ValueError("first token after request end")
            finish = row.get("finish")
            vals = row.get("values")
            if rid == "probe":
                if out != 768 or finish != "length" or vals != {} or n < ctx * 0.95:
                    raise ValueError(
                        "probe requires 768 output tokens, length finish, empty values, and >=95% context"
                    )
            elif rid == "long":
                if (
                    finish != "stop"
                    or n < ctx * 0.9
                    or not isinstance(vals, dict)
                    or set(vals) != _LONG
                ):
                    raise ValueError(
                        "long row requires >=90% context and exactly 20 long-answer values"
                    )
            else:
                if (
                    finish != "stop"
                    or n >= 8192
                    or not isinstance(vals, dict)
                    or set(vals) != {rid}
                ):
                    raise ValueError(
                        "short row requires <8192 tokens and exactly its answer value"
                    )
            for qid, value in vals.items():
                if value is not None and not isinstance(value, str):
                    raise ValueError("answer values must be strings or None")
            all_rows[round_no, arm, rid] = row
            if rid == "long":
                for qid in _LONG:
                    all_rows[round_no, arm, qid] = row
        if local != _SHORT | {"long", "probe"}:
            raise ValueError(
                "each arm must include all 80 short questions, long, and probe"
            )
    if len(ctx_seen) != 1:
        raise ValueError("all arms must use the same context length")
    if len(set(fingerprints)) != 1:
        raise ValueError("all six arms must share the same baseline fingerprint")
    slot_consistent = len(set(slots)) == 1
    target = records[1]["arm"]
    if target not in ("combined", "prefill"):
        raise ValueError("second arm must be combined or prefill")
    expected_order = [
        (1, "base"),
        (1, target),
        (2, target),
        (2, "base"),
        (3, "base"),
        (3, target),
    ]
    if [(rec["round"], rec["arm"]) for rec in records] != expected_order:
        raise ValueError("arms must be ordered base/target, target/base, base/target")

    by_round: dict[tuple[int, str], dict[str, dict]] = defaultdict(dict)
    for (rnd, arm, rid), row in all_rows.items():
        by_round[(rnd, arm)][rid] = row
    # Paired prompts and tokenized inputs must be identical; long/probe IDs are paired too.
    for rnd in range(1, 4):
        for rid in (*sorted(_SHORT), "probe", "long"):
            a, b = by_round[(rnd, "base")][rid], by_round[(rnd, target)][rid]
            if (a["prompt"], a["seed"], a["n"]) != (b["prompt"], b["seed"], b["n"]):
                raise ValueError(
                    "paired rows must share prompt, seed, and input token count"
                )
    for rid in (*sorted(_SHORT), "long"):
        signatures = {
            (
                by_round[(rnd, "base")][rid]["prompt"],
                by_round[(rnd, "base")][rid]["seed"],
                by_round[(rnd, "base")][rid]["n"],
            )
            for rnd in range(1, 4)
        }
        if len(signatures) != 3:
            raise ValueError(f"{rid} input signature must vary across rounds")
    probe_signatures = {
        (
            by_round[(rnd, "base")]["probe"]["prompt"],
            by_round[(rnd, "base")]["probe"]["seed"],
            by_round[(rnd, "base")]["probe"]["n"],
        )
        for rnd in range(1, 4)
    }
    if len(probe_signatures) != 1:
        raise ValueError("probe input and seed must remain fixed across rounds")

    correct: dict[str, dict[str, int]] = {"base": {}, target: {}}
    changes = {}
    thinking_diff: dict[str, int] = {}
    allcats = {**_CLASSES, "total": _IDS}
    for arm in ("base", target):
        for cat, ids in allcats.items():
            correct[arm][cat] = sum(
                by_round[(r, arm)][i].get("values", {}).get(i) == answers[i]
                for r in range(1, 4)
                for i in ids
            )
    for cat, ids in {**allcats, **{k: {k} for k in sorted(_IDS)}}.items():
        stats = {
            "original_correct_candidate_wrong": 0,
            "original_wrong_candidate_correct": 0,
            "both_wrong": 0,
        }
        for rnd in range(1, 4):
            for qid in ids:
                av = by_round[(rnd, "base")][qid].get("values", {}).get(qid)
                bv = by_round[(rnd, target)][qid].get("values", {}).get(qid)
                ac, bc = av == answers[qid], bv == answers[qid]
                if ac and not bc:
                    stats["original_correct_candidate_wrong"] += 1
                elif not ac and bc:
                    stats["original_wrong_candidate_correct"] += 1
                elif not ac and not bc:
                    stats["both_wrong"] += 1
        changes[cat] = stats
    thinking_diff = {
        cat: sum(
            by_round[(r, "base")][rid]["reasoning"]
            != by_round[(r, target)][rid]["reasoning"]
            for r in range(1, 4)
            for rid in ids
        )
        for cat, ids in _CLASSES.items()
        if ids <= _SHORT
    }
    thinking_diff["long_requests"] = sum(
        by_round[(r, "base")]["long"]["reasoning"]
        != by_round[(r, target)]["long"]["reasoning"]
        for r in range(1, 4)
    )
    thinking_diff["total_requests"] = sum(thinking_diff.values())

    speed: dict[str, Any] = {}
    for cat, ids in {"short": _SHORT, "long": {"long"}, "probe": {"probe"}}.items():
        times = {
            arm: [
                by_round[(r, arm)][rid]["seconds"] for r in range(1, 4) for rid in ids
            ]
            for arm in ("base", target)
        }
        am, bm = mean(times["base"]), mean(times[target])
        pp = {
            arm: mean(by_round[(r, arm)][rid]["pp"] for r in range(1, 4) for rid in ids)
            for arm in ("base", target)
        }
        tg = {
            arm: mean(by_round[(r, arm)][rid]["tg"] for r in range(1, 4) for rid in ids)
            for arm in ("base", target)
        }
        rates = {
            arm: mean(
                by_round[(r, arm)][rid]["out"] / (by_round[(r, arm)][rid]["tg"] / 1000)
                for r in range(1, 4)
                for rid in ids
            )
            for arm in ("base", target)
        }
        speed[cat] = {
            **{
                name + "_mean_ttft_s": mean(
                    by_round[(r, arm)][rid]["ttft"] for r in range(1, 4) for rid in ids
                )
                for name, arm in [("base", "base"), ("candidate", target)]
            },
            **{
                name + "_mean_prefill_tokens_per_second": mean(
                    1000 * by_round[(r, arm)][rid]["n"] / by_round[(r, arm)][rid]["pp"]
                    for r in range(1, 4)
                    for rid in ids
                )
                for name, arm in [("base", "base"), ("candidate", target)]
            },
            "base_mean_seconds": am,
            "candidate_mean_seconds": bm,
            "seconds_change_percent": (bm / am - 1) * 100,
            "base_mean_pp_ms": pp["base"],
            "candidate_mean_pp_ms": pp[target],
            "pp_change_percent": (pp[target] / pp["base"] - 1) * 100,
            "base_mean_tg_ms": tg["base"],
            "candidate_mean_tg_ms": tg[target],
            "tg_change_percent": (tg[target] / tg["base"] - 1) * 100,
            "base_mean_generation_tokens_per_second": rates["base"],
            "candidate_mean_generation_tokens_per_second": rates[target],
            "generation_rate_change_percent": (rates[target] / rates["base"] - 1) * 100,
        }
    long_wins = sum(
        by_round[(r, target)]["long"]["seconds"]
        < by_round[(r, "base")]["long"]["seconds"]
        for r in range(1, 4)
    )
    probe_change = speed["probe"]["generation_rate_change_percent"]
    reasons = []
    for cat in allcats:
        if correct[target][cat] < correct["base"][cat]:
            reasons.append(f"quality:{cat}")
    if correct[target]["total"] < 0.95 * 3 * len(_IDS):
        reasons.append("quality:total_below_95_percent")
    if correct[target]["retrieval"] != 30:
        reasons.append("retrieval_not_perfect")
    if changes["math20"]["original_correct_candidate_wrong"]:
        reasons.append("math20_regression")
    if any(
        v["original_correct_candidate_wrong"] >= 2
        for q, v in changes.items()
        if q in _IDS
    ):
        reasons.append("repeated_question_regression")
    if not slot_consistent:
        reasons.append("slots_inconsistent")
    if long_wins < 2 or speed["long"]["seconds_change_percent"] > -5:
        reasons.append("long_speed_gate")
    if probe_change < -5:
        reasons.append("probe_speed_gate")
    if speed["short"]["seconds_change_percent"] > 5:
        reasons.append("short_time_gate")
    audit = _audit(records, answers)
    if audit[target]["content_correct"] < audit["base"]["content_correct"]:
        reasons.append("content_regression")
    return {
        "audit": audit,
        "eligible": not reasons,
        "reasons": reasons,
        "target_arm": target,
        "correct": correct,
        "changes": changes,
        "thinking_different": thinking_diff,
        "speed": speed,
        "long_wins": long_wins,
        "probe_generation_rate_change_percent": probe_change,
        "slots": slots[0] if slot_consistent else slots,
    }
