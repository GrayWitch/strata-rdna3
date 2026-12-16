"""Qualify reuse of a single extra existing-chunk checkpoint, never a KV format change."""

import json
from pathlib import Path

if __package__:
    from . import pcie_policy as pcie
else:
    import pcie_policy as pcie


_FIELDS = (
    "index",
    "input_tokens",
    "output_tokens",
    "prompt_sha256",
    "reasoning_sha256",
    "answer_sha256",
    "finish",
    "recall",
    "sse_done",
    "ttft_s",
    "elapsed_s",
    "count_tokens_input_tokens",
)
_HASHES = ("prompt_sha256", "reasoning_sha256", "answer_sha256")
_FLAG = "--prompt-cache-tail"


def path(root, cfg):
    return Path(root) / "state" / "local-tuning" / (pcie.fingerprint(cfg) + ".tail.json")


def _sample(raw, index, limit):
    row = {k: raw[k] for k in _FIELDS}
    row["timings"] = {k: raw["timings"][k] for k in ("prompt_n", "cache_n", "predicted_n")}
    t = row["timings"]
    n = row["input_tokens"]
    if not (
        type(row["index"]) is int
        and row["index"] == index
        and row["finish"] == "stop"
        and row["sse_done"] is True
        and type(row["recall"]) is int
        and row["recall"] == 3
        and all(pcie._is_hash(row[k]) and row[k] != pcie._EMPTY for k in _HASHES)
        and pcie._pos_int(n)
        and limit * 0.9 <= n < limit
        and n == row["count_tokens_input_tokens"]
        and pcie._pos_int(row["output_tokens"])
        and row["output_tokens"] + n <= limit
        and pcie._pos_int(t["predicted_n"])
        and t["predicted_n"] == row["output_tokens"]
        and type(t["cache_n"]) is int
        and t["cache_n"] >= 0
        and pcie._pos_int(t["prompt_n"])
        and t["prompt_n"] + t["cache_n"] == n
        and (index == 2 or t["cache_n"] == 0)
        and pcie._pos_num(row["ttft_s"])
        and pcie._pos_num(row["elapsed_s"])
        and row["ttft_s"] <= row["elapsed_s"] < 7200
    ):
        raise ValueError("invalid checkpoint measurement")
    return row


def _qualify(cfg, rounds):
    args = cfg["args"]
    if (
        _FLAG in args
        or pcie._has_explicit(args)
        or cfg.get("effort") != "xhigh"
        or pcie._flag_value(args, "--prefill") != "2048"
        or pcie._flag_value(args, "--spec") != "4"
        or type(rounds) is not list
        or len(rounds) != 6
    ):
        return None
    limit = int(pcie._flag_value(args, "--max-context"))
    if limit not in (32768, 65536):
        return None
    table = {}
    for run in rounds:
        arm, rnd = run["arm"], run["round"]
        if arm not in ("A", "B") or type(rnd) is not int or rnd not in (1, 2, 3) or len(run["requests"]) != 2:
            return None
        table[arm, rnd] = [_sample(r, i, limit) for i, r in enumerate(run["requests"], 1)]
    if len(table) != 6:
        return None
    one, two = table["A", 1]
    if one["prompt_sha256"] == two["prompt_sha256"]:
        return None
    for rnd in (1, 2, 3):
        a, b = table["A", rnd], table["B", rnd]
        for row, alt, ref in zip(a, b, (one, two)):
            if row["prompt_sha256"] != ref["prompt_sha256"] or any(
                row[k] != alt[k] for k in (*_HASHES, "input_tokens", "output_tokens")
            ):
                return None
        if b[1]["timings"]["cache_n"] <= a[1]["timings"]["cache_n"] or b[1]["ttft_s"] >= a[1]["ttft_s"]:
            return None
    for index, field, ratio in (
        (0, "elapsed_s", 1.03),
        (0, "ttft_s", 1.03),
        (1, "ttft_s", 0.90),
        (1, "elapsed_s", 0.95),
    ):
        base, tail = [sum(table[arm, i][index][field] for i in (1, 2, 3)) for arm in ("A", "B")]
        if tail > base * ratio:
            return None
    return [{"arm": arm, "round": rnd, "requests": pair} for (arm, rnd), pair in table.items()]


def record(root, cfg, rounds):
    try:
        target = path(root, cfg)
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError, RecursionError):
        return False
    try:
        clean = _qualify(cfg, rounds)
    except (KeyError, TypeError, ValueError, ArithmeticError):
        clean = None
    if not clean:
        target.unlink(missing_ok=True)
        return False
    pcie._write(target, json.dumps({"version": 1, "key": target.name, "rounds": clean}, allow_nan=False))
    return True


def apply(root, cfg):
    try:
        target = path(root, cfg)
        with target.open("rb") as f:
            raw = f.read(65537)
        if len(raw) > 65536:
            return cfg
        data = json.loads(raw)
        if (
            type(data) is not dict
            or set(data) != {"version", "key", "rounds"}
            or data["key"] != target.name
            or type(data["version"]) is not int
            or data["version"] != 1
            or not _qualify(cfg, data["rounds"])
        ):
            return cfg
        sub = "tail-" + target.name[:16]
        return dict(
            cfg,
            args=[*cfg["args"], _FLAG],
            cache_dir=str(Path(cfg["cache_dir"]) / sub),
            pin_dir=str(Path(cfg["pin_dir"]) / sub),
            profile_reason=(cfg.get("profile_reason") or "") + "；本机已验证：长文末段检查点",
        )
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError, RecursionError):
        return cfg
