"""Offline, non-applying review notes for local tuning candidates."""

import json

try:
    from . import pcie_policy as pcie
    from . import tune_policy as policy
except ImportError:
    import pcie_policy as pcie
    import tune_policy as policy


def _review(cfg, base, name, raw):
    item = policy._clean_group(raw, name, require_stable=False)
    if not policy._valid_baseline(cfg, item):
        return None
    indexed = {(r["task"], r["round"]): r for r in item["rows"]}
    pairs = [(r, indexed[r["task"], r["round"]]) for r in base["rows"]]
    if any(a[k] != b[k] for a, b in pairs for k in ("seed", "prompt_sha256", "input_tokens")):
        return None
    counts = {
        k: sum(a[k] == b[k] for a, b in pairs) for k in ("answer_sha256", "reasoning_sha256", "output_tokens")
    }
    changed = min(counts.values()) < len(pairs)
    fluctuates = len(set(item["slots"])) > 1
    different = item["slots"][0] != base["slots"][0]
    if not fluctuates and different == (name == "cache") and policy._compare(cfg, base, item) is not None:
        return None  # Already eligible for automatic selection.
    if fluctuates:
        category = "缓存槽位波动，需重测"
    elif different and name != "cache":
        category = "缓存槽位变化，需再测"
    elif name == "cache" and not different:
        return None  # Same physical configuration as the baseline.
    elif changed:
        category = "需要质量复评"
    else:
        category = "速度取舍"
    # Collect raw rates, but never rank dissimilar outputs by wall time.
    speeds = []
    for a, b in pairs:
        if a["task"] != "long":
            continue
        rates = {
            f"{arm}_{phase}_tps": pcie._rate(row[n], row[ms])
            for arm, row in (("base", a), ("candidate", b))
            for phase, n, ms in (
                ("prefill", "input_tokens", "prompt_ms"),
                ("decode", "output_tokens", "predicted_ms"),
            )
        }
        if None in rates.values():
            return None
        speeds.append(
            {"round": a["round"], "same_output_length": a["output_tokens"] == b["output_tokens"], **rates}
        )
    return {
        "category": category,
        "quality": "待人工复评" if changed else "输出一致；质量仍待确认",
        "matched_pairs": counts,
        "slots": item["slots"],
        "paired_long_speed": speeds,
        "candidate_rows": [b for a, b in pairs],
    }


def write_review(root, cfg, results):
    """Write redacted evidence outside launch records. Invalid comparisons cannot qualify."""
    policy._check_base(cfg)
    target = policy.path(root, cfg).with_suffix(".review.json")
    reviews = {}
    if type(results) is dict and "base" in results and set(results) <= {"base", *policy._CANDIDATES}:
        base = policy._clean_group(results["base"], "base")
        if policy._valid_baseline(cfg, base):
            for name in policy._CANDIDATES:
                if name not in results:
                    continue
                try:
                    item = _review(cfg, base, name, results[name])
                except (ValueError, TypeError, KeyError, ArithmeticError):
                    continue
                if item is not None:
                    reviews[name] = item
    if not reviews:
        target.unlink(missing_ok=True)
        return ""
    data = {"version": 1, "key": target.name, "review_only": True, "baseline": base, "candidates": reviews}
    pcie._write(target, json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    return "复评清单（未启用）：" + "；".join(
        f"{policy._LABELS[k]}：{v['category']}" for k, v in reviews.items()
    )
