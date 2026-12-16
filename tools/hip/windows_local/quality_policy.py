"""Revalidate explicitly published objective A/B evidence. Never read review queues."""

import copy
import hashlib
import json
from pathlib import Path

if __package__:
    from . import tune_policy as tune
else:
    import tune_policy as tune

try:
    from ..quality_compare import compare
except ImportError:
    from quality_compare import compare

VERSION = 1
SUITE = "a325adc82493abbe696f67688c1d121f6bdd8b3e16f1457cff25b28cdf92b8cf"
ANSWERS = "20102bb4ddc73d518326c4f5d356838834b8fbb0e777e868cdc121d6247adc65"
MAX_BYTES = 512 * 1024


def path(root, cfg):
    return tune.path(root, cfg).with_suffix(".quality.json")


def _check(cfg, data):
    tune._check_base(cfg)
    if (
        type(data) is not dict
        or set(data) != {"version", "answers", "records"}
        or type(data["version"]) is not int
        or data["version"] != VERSION
    ):
        raise ValueError("unknown evidence format")
    answer_bytes = json.dumps(
        data["answers"], sort_keys=True, separators=(",", ":")
    ).encode()
    if hashlib.sha256(answer_bytes).hexdigest() != ANSWERS:
        raise ValueError("unknown answer key")
    records = data["records"]
    report = compare(records, data["answers"], SUITE)
    if not report["eligible"]:
        raise ValueError(
            "quality or performance gate failed: " + str(report["reasons"])
        )
    if records[0]["fingerprint"] != tune.pcie.fingerprint(cfg) or str(
        records[0]["ctx"]
    ) != tune.pcie._flag_value(cfg["args"], "--max-context"):
        raise ValueError("wrong model, device, engine, configuration or context")
    return report


def publish(root, cfg, records, answers):
    """Explicit offline promotion only. Failure leaves any prior evidence untouched."""
    target = path(root, cfg)
    data = dict(version=VERSION, records=copy.deepcopy(records), answers=answers)
    report = _check(cfg, data)
    for rec in data["records"]:
        for row in rec["rows"]:
            row.pop("unparsed_final", None)
    raw = json.dumps(data, separators=(",", ":"), allow_nan=False)
    if len(raw) > MAX_BYTES:
        raise ValueError("oversized evidence")
    tune.pcie._write(target, raw)
    return report


def apply(root, cfg):
    """Called only after normal resource checks, manual settings and earlier wins."""
    try:
        target = path(root, cfg)
        with target.open("rb") as f:
            raw = f.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            return cfg
        report = _check(cfg, json.loads(raw.decode("utf-8")))
        arm = report["target_arm"]
        # Derive every launch argument from code, never from the evidence file.
        if arm not in ("prefill", "combined"):
            return cfg
        candidate = tune.variants(cfg, report["slots"])[arm]
        subdir = "quality-v1-" + target.name[:16] + "-" + arm
        for k in ("cache_dir", "pin_dir"):
            candidate[k] = str(Path(cfg[k]) / subdir)
        candidate["profile_reason"] = (
            cfg.get("profile_reason", "")
            + "；本机三轮质量复评通过："
            + tune._LABELS[arm]
        )
        return candidate
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        ArithmeticError,
        RecursionError,
    ):
        return cfg
