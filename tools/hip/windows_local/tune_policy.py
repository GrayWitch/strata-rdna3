"""Fail-closed storage and selection for local tuning measurements."""

import copy
import json
import math
import os
from pathlib import Path

try:
    from . import pcie_policy as pcie
except ImportError:  # Direct import from the deployed windows_local directory.
    import pcie_policy as pcie

VERSION = 1
_MAX_FILE = 128 * 1024
_LABELS = {
    "transfer": "专家传输",
    "cache": "专家缓存",
    "prefill": "长文分块",
    "combined": "长文分块 + 专家传输",
}
_CANDIDATES = tuple(_LABELS)


def path(root, cfg):
    """Return the isolated state path for a default (2048 prefill) config."""
    return Path(root) / "state" / "local-tuning" / (pcie.fingerprint(cfg) + ".json")


def vram_available(cfg):
    """Keep unexpected VRAM use within the existing safety reserve; never reduce that reserve."""
    device = cfg.get("device") or {}
    free, total = device.get("free_mib"), device.get("gpu_mib")
    return (
        device.get("supported") is True
        and type(free) is int
        and type(total) is int
        and 19000 <= total <= 21504
        and total - 2048 <= free <= total
    )


def _flag_index(args, name):
    pcie._flag_value(args, name)
    return args.index(name)


def _check_base(cfg):
    if type(cfg) is not dict or type(cfg.get("args")) is not list:
        raise ValueError("配置错误")
    args = cfg["args"]
    if pcie._has_explicit(args):
        raise ValueError("默认配置不能包含显式 --pcie-mode")
    if pcie._flag_value(args, "--prefill") != "2048":
        raise ValueError("仅支持默认 2048 prefill 配置")
    if pcie._flag_value(args, "--spec") != "4":
        raise ValueError("仅支持 spec=4")
    if cfg.get("effort") != "xhigh":
        raise ValueError("仅支持 xhigh 思考强度")
    cache = pcie._flag_value(args, "--expert-cache")
    if cache != "auto" and (
        not cache.isascii() or not cache.isdecimal() or int(cache) < 1 or int(cache) > 10240
    ):
        raise ValueError("expert-cache 必须为 auto 或 1..10240")


def _slots(value):
    if type(value) is not int or not 1 <= value <= 10240:
        raise ValueError("slots 必须为 1..10240 的整数")
    return value


def variants(cfg, slots):
    """Build the allowlisted one-factor variants and the prefill/transfer pair."""
    _check_base(cfg)
    slots = _slots(slots)
    out = {}
    for name in _CANDIDATES:
        candidate = copy.deepcopy(cfg)
        args = candidate["args"]
        if name == "transfer":
            args.extend(("--pcie-mode", "kernel"))
        elif name == "cache":
            index = _flag_index(args, "--expert-cache")
            current = args[index + 1]
            args[index + 1] = str(max(1, slots * 9 // 10)) if current == "auto" else "auto"
        elif name == "prefill":
            index = _flag_index(args, "--prefill")
            args[index + 1] = "4096"
        else:
            index = _flag_index(args, "--prefill")
            args[index + 1] = "4096"
            args.extend(("--pcie-mode", "kernel"))
        out[name] = candidate
    return out


def _clean_group(value, name, *, require_stable=True):
    if type(value) is not dict or set(value) != {"rows", "slots"}:
        raise ValueError(name + " 数据结构错误")
    rows, slots = value["rows"], value["slots"]
    if type(rows) is not list or len(rows) != 6 or type(slots) is not list or len(slots) != 3:
        raise ValueError(name + " 必须含三轮 short/long 行和槽位")
    clean_rows = []
    seen = set()
    for row in rows:
        if type(row) is not dict or any(key not in row for key in pcie.ROW_FIELDS):
            raise ValueError(name + " 行数据不完整")
        if (
            row["arm"] != "auto"
            or row["task"] not in ("short", "long")
            or row["round"] not in (1, 2, 3)
            or type(row["reasoning_sha256"]) is not str
            or not row["reasoning_sha256"]
            or row["reasoning_sha256"] == pcie._EMPTY
        ):
            raise ValueError(name + " 行标签错误")
        pair = (row["task"], row["round"])
        if pair in seen:
            raise ValueError(name + " 行重复")
        seen.add(pair)
        clean_rows.append({key: row[key] for key in pcie.ROW_FIELDS})
    if seen != {(task, rnd) for task in ("short", "long") for rnd in (1, 2, 3)}:
        raise ValueError(name + " 缺少轮次")
    clean_slots = [_slots(item) for item in slots]
    if require_stable and len(set(clean_slots)) != 1:
        raise ValueError(name + " 三轮实际 slots 不一致")
    return {"rows": clean_rows, "slots": clean_slots}


def _compare(cfg, baseline, candidate):
    combined = copy.deepcopy(baseline["rows"])
    combined.extend({**row, "arm": "kernel"} for row in candidate["rows"])
    table = pcie._parse_rows(combined)
    if table is None or not pcie._fits_context(cfg, combined):
        return None

    # Keep per-round measurements for win counts and averages for qualification.
    def values(task, arm, metric):
        result = []
        for rnd in (1, 2, 3):
            row = table[(task, arm, rnd)]
            if metric == "total":
                result.append(row["prompt_ms"] + row["predicted_ms"])
            elif metric == "gen":
                result.append(pcie._rate(row["output_tokens"], row["predicted_ms"]))
            else:
                result.append(pcie._rate(row["input_tokens"], row["prompt_ms"]))
        return result

    def change(task, metric, lower_is_better=False):
        old, new = values(task, "auto", metric), values(task, "kernel", metric)
        if None in old or None in new:
            return None
        old_mean, new_mean = sum(old) / 3, sum(new) / 3
        if lower_is_better:
            return (1 - new_mean / old_mean) * 100
        return (new_mean / old_mean - 1) * 100

    total = change("long", "total", True)
    long_gen = change("long", "gen")
    short_gen = change("short", "gen")
    long_prefill = change("long", "prefill")
    short_prefill = change("short", "prefill")
    if None in (total, long_gen, short_gen, long_prefill, short_prefill):
        return None
    if not all(math.isfinite(value) for value in (total, long_gen, short_gen, long_prefill, short_prefill)):
        return None
    metric = "total" if total >= 3.0 - 1e-9 else "gen" if long_gen >= 3.0 - 1e-9 else None
    if metric is None:
        return None
    old = values("long", "auto", metric)
    new = values("long", "kernel", metric)
    wins = sum(n < o if metric == "total" else n > o for o, n in zip(old, new))
    if (
        wins < 2
        or long_gen < -2.0 - 1e-9
        or short_gen < -2.0 - 1e-9
        or long_prefill < -2.0 - 1e-9
        or short_prefill < -5.0 - 1e-9
    ):
        return None
    return {"long_total_pct": total, "long_gen_pct": long_gen, "wins": wins}


def _valid_baseline(cfg, baseline):
    paired = list(baseline["rows"])
    paired.extend({**row, "arm": "kernel"} for row in baseline["rows"])
    return pcie._parse_rows(paired) is not None and pcie._fits_context(cfg, paired)


def _rank(cfg, baseline, candidates):
    if not _valid_baseline(cfg, baseline):
        raise ValueError("baseline 数据不合格")
    if type(candidates) is not dict or not set(candidates) <= set(_CANDIDATES):
        raise ValueError("候选不合格")
    available = {}
    scored = {}
    for name, raw in candidates.items():
        try:
            item = _clean_group(raw, name)
            slot = item["slots"][0]
            base_slot = baseline["slots"][0]
            if (name == "cache" and slot == base_slot) or (name != "cache" and slot != base_slot):
                continue
            score = _compare(cfg, baseline, item)
            if score is not None:
                available[name] = item
                scored[name] = score
        except (ValueError, TypeError, KeyError):
            continue
    winner = max(
        scored, key=lambda name: (scored[name]["long_total_pct"], scored[name]["long_gen_pct"]), default=None
    )
    return available, winner, scored.get(winner)


def record(root, cfg, results):
    """Validate and atomically store a sanitized comparison result."""
    target = None
    try:
        _check_base(cfg)
        key = pcie.fingerprint(cfg)
        target = Path(root) / "state" / "local-tuning" / (key + ".json")
        if type(results) is not dict or "base" not in results or not set(results) <= {"base", *_CANDIDATES}:
            raise ValueError("结果必须含 base 且只能包含已知候选")
        baseline = _clean_group(results["base"], "base")
        available, winner, score = _rank(cfg, baseline, {k: v for k, v in results.items() if k != "base"})
        data = {
            "version": VERSION,
            "key": key,
            "baseline": baseline,
            "candidates": available,
            "winner": winner,
        }
        pcie._write(target, json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
        if winner is None:
            return "候选均未达到改善门槛，保留默认配置"
        return f"采用{winner}（{_LABELS[winner]}）：长文总时长改善{score['long_total_pct']:+.2f}%，长生成改善{score['long_gen_pct']:+.2f}%，{score['wins']}/3轮获胜"
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError) as exc:
        if target is not None:
            try:
                target.unlink(missing_ok=True)
            except OSError:
                pass
        if isinstance(exc, ValueError):
            return f"数据不合格，未记录：{exc}"
        return f"记录失败，未应用：{exc}"


def apply(root, cfg, *, ample):
    """Apply a freshly revalidated winning variant when explicitly permitted."""
    try:
        if ample is not True:
            return cfg
        _check_base(cfg)
        key = pcie.fingerprint(cfg)
        target = Path(root) / "state" / "local-tuning" / (key + ".json")
        with target.open("rb") as stream:
            raw = stream.read(_MAX_FILE + 1)
        if len(raw) > _MAX_FILE:
            return cfg
        data = json.loads(raw.decode("utf-8"))
        if (
            type(data) is not dict
            or set(data) != {"version", "key", "baseline", "candidates", "winner"}
            or type(data["version"]) is not int
            or data["version"] != VERSION
            or data["key"] != key
        ):
            return cfg
        baseline = _clean_group(data["baseline"], "baseline")
        _, winner, _ = _rank(cfg, baseline, data["candidates"])
        if winner is None or winner != data["winner"]:
            return cfg
        candidate_cfg = variants(cfg, baseline["slots"][0])[winner]
        old_reason = cfg.get("profile_reason", "")
        if old_reason is not None and type(old_reason) is not str:
            return cfg
        output = copy.deepcopy(cfg)
        output["args"] = candidate_cfg["args"]
        subdir = "auto-tune-" + key[:16] + "-" + winner
        output["cache_dir"] = os.path.join(cfg["cache_dir"], subdir)
        output["pin_dir"] = os.path.join(cfg["pin_dir"], subdir)
        output["profile_reason"] = (
            (old_reason + "；" if old_reason else "") + "本地自动调优：" + _LABELS[winner] + f" ({winner})"
        )
        return output
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
        return cfg
