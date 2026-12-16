"""Fail-closed, evidence-based PCIe mode selection for a local Windows HIP launch."""

import hashlib
import json
import math
import os
import stat
import tempfile
from pathlib import Path

VERSION, _SMALL, _MAX_JSON = 1, 1 << 20, 128 * 1024
ROW_FIELDS = (
    "arm",
    "round",
    "task",
    "seed",
    "prompt_sha256",
    "answer_sha256",
    "reasoning_sha256",
    "input_tokens",
    "output_tokens",
    "prompt_ms",
    "predicted_ms",
    "valid",
    "recall",
)
_EMPTY = hashlib.sha256(b"").hexdigest()
_HEX = frozenset("0123456789abcdef")


def _is_hash(v):
    return type(v) is str and len(v) == 64 and all(c in _HEX for c in v)


def _pos_int(v):
    return type(v) is int and v > 0


def _pos_num(v):
    if type(v) not in (int, float):
        return False
    try:
        f = float(v)
    except (OverflowError, ValueError):
        return False
    return math.isfinite(f) and f > 0


def _parse_rows(rows):
    if type(rows) is not list or len(rows) != 12:
        return None
    table = {}
    for r in rows:
        if type(r) is not dict or any(k not in r for k in ROW_FIELDS):
            return None
        arm, rnd, task, rec = r["arm"], r["round"], r["task"], r["recall"]
        if (
            arm not in ("auto", "kernel")
            or task not in ("long", "short")
            or type(rnd) is not int
            or rnd not in (1, 2, 3)
            or type(r["seed"]) is not int
            or r["seed"] < 0
            or r["valid"] is not True
            or not (
                _is_hash(r["prompt_sha256"])
                and _is_hash(r["reasoning_sha256"])
                and _is_hash(r["answer_sha256"])
            )
            or r["answer_sha256"] == _EMPTY
            or not (
                _pos_int(r["input_tokens"])
                and _pos_int(r["output_tokens"])
                and _pos_num(r["prompt_ms"])
                and _pos_num(r["predicted_ms"])
            )
        ):
            return None
        if (task == "long" and (type(rec) is not int or rec != 3)) or (
            task == "short" and not (rec is None or type(rec) is int)
        ):
            return None
        if (task, arm, rnd) in table:
            return None
        table[(task, arm, rnd)] = r
    for task in ("long", "short"):
        for rnd in (1, 2, 3):
            a, k = table.get((task, "auto", rnd)), table.get((task, "kernel", rnd))
            if a is None or k is None:
                return None
            if any(
                a[f] != k[f]
                for f in (
                    "seed",
                    "prompt_sha256",
                    "answer_sha256",
                    "reasoning_sha256",
                    "input_tokens",
                    "output_tokens",
                )
            ):
                return None
    return table


def _rate(tokens, ms):
    try:
        v = float(tokens) * 1000.0 / float(ms)
    except (ArithmeticError, ValueError):
        return None
    return v if math.isfinite(v) and v > 0 else None


def _mean3(xs):
    v = (xs[0] + xs[1] + xs[2]) / 3.0
    return v if math.isfinite(v) and v > 0 else None


def _pct(new, old):
    try:
        v = (new / old - 1.0) * 100.0
    except ArithmeticError:
        return None
    return v if math.isfinite(v) else None


def _metrics(t):
    m = {}
    for task in ("long", "short"):
        for arm in ("auto", "kernel"):
            rs = [t[(task, arm, i)] for i in (1, 2, 3)]
            gs = [_rate(r["output_tokens"], r["predicted_ms"]) for r in rs]
            ps = [_rate(r["input_tokens"], r["prompt_ms"]) for r in rs]
            if None in gs or None in ps:
                return None
            g, p = _mean3(gs), _mean3(ps)
            if None in (g, p):
                return None
            m[(task, arm)] = (g, p)
    fast = 0
    for i in (1, 2, 3):
        a, k = t[("long", "auto", i)], t[("long", "kernel", i)]
        ag, kg = _rate(a["output_tokens"], a["predicted_ms"]), _rate(k["output_tokens"], k["predicted_ms"])
        if ag is None or kg is None:
            return None
        fast += kg > ag
    lg, lp = [_pct(m[("long", "kernel")][j], m[("long", "auto")][j]) for j in (0, 1)]
    sg, sp = [_pct(m[("short", "kernel")][j], m[("short", "auto")][j]) for j in (0, 1)]
    return None if None in (lg, sg, lp, sp) else (lg, sg, lp, sp, fast)


def evaluate(rows):
    try:
        t = _parse_rows(rows)
        if t is None:
            return ("auto", "数据不合格，保守保留默认")
        m = _metrics(t)
        if m is None:
            return ("auto", "数据异常，保守保留默认")
        return _decision(m)
    except (KeyError, TypeError, ValueError, ArithmeticError):
        return ("auto", "数据异常，保守保留默认")


def _decision(m):
    lg, sg, lp, sp, fast = m
    ok = lg >= 3.0 - 1e-9 and fast >= 2 and sg >= -2.0 - 1e-9 and lp >= -5.0 - 1e-9 and sp >= -5.0 - 1e-9
    reason = f"长生成{lg:+.2f}%({fast}/3轮更快)，短生成{sg:+.2f}%，预填充长{lp:+.2f}%/短{sp:+.2f}%，{'采用kernel' if ok else '保留默认'}"
    return ("kernel" if ok else "auto", reason)


def _entry(path, label, full=False):
    p = Path(path)
    st = p.stat()
    if not stat.S_ISREG(st.st_mode) or st.st_size == 0:
        raise ValueError("模型文件不可用")
    if full or st.st_size <= _SMALL:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return {"path": str(label), "size": st.st_size, "sha256": h.hexdigest()}
    h1, h2 = hashlib.sha256(), hashlib.sha256()
    with p.open("rb") as f:
        h1.update(f.read(65536))
        f.seek(-65536, os.SEEK_END)
        h2.update(f.read(65536))
    return {
        "path": str(label),
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "head": h1.hexdigest(),
        "tail": h2.hexdigest(),
    }


def _canon(obj):
    try:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as e:
        raise ValueError("配置不可序列化") from e


def _flag_value(args, flag):
    if args.count(flag) != 1:
        raise ValueError("缺失或重复参数: " + flag)
    idx = args.index(flag)
    if idx < 0 or idx + 1 >= len(args) or type(args[idx + 1]) is not str or not args[idx + 1]:
        raise ValueError("参数错误")
    return args[idx + 1]


def _has_explicit(args):
    return type(args) is list and any(
        type(a) is str and (a == "--pcie-mode" or a.startswith("--pcie-mode=")) for a in args
    )


def fingerprint(cfg):
    if type(cfg) is not dict:
        raise ValueError("配置错误")
    try:
        exe, args, env, effort, dev = cfg["exe"], cfg["args"], cfg["env"], cfg["effort"], cfg["device"]
    except (KeyError, TypeError) as e:
        raise ValueError("配置缺项") from e
    if (
        type(exe) is not str
        or not exe
        or type(args) is not list
        or any(type(a) is not str for a in args)
        or _has_explicit(args)
    ):
        raise ValueError("配置错误")
    if type(env) is not dict or any(type(k) is not str for k in env) or type(dev) is not dict:
        raise ValueError("配置错误")
    if any(k not in dev for k in ("name", "count", "gpu_mib", "supported")):
        raise ValueError("device缺项")
    if (
        dev["supported"] is not True
        or type(dev["count"]) is not int
        or dev["count"] != 1
        or not _pos_int(dev["gpu_mib"])
        or not isinstance(dev["name"], str)
        or not dev["name"]
    ):
        raise ValueError("仅支持单卡")
    device = {k: dev[k] for k in ("name", "count", "gpu_mib", "supported")}
    pack, mtp = _flag_value(args, "--pack"), _flag_value(args, "--mtp")
    if not Path(pack).is_dir() or not Path(mtp).is_dir():
        raise ValueError("模型目录不可用")
    pairs = [
        ("--native", _flag_value(args, "--native")),
        ("--ple-gguf", _flag_value(args, "--ple-gguf")),
        ("--pack/native_experts.txt", os.path.join(pack, "native_experts.txt")),
        ("--mtp/dense.bin", os.path.join(mtp, "dense.bin")),
        ("--mtp/experts.bin", os.path.join(mtp, "experts.bin")),
        ("--mtp-draft-vocab", _flag_value(args, "--mtp-draft-vocab")),
        ("--expert-profile", _flag_value(args, "--expert-profile")),
    ]
    payload = {
        "v": VERSION,
        "device": device,
        "args": args,
        "env": env,
        "effort": effort,
        "exe": _entry(exe, exe, True),
        "files": {k: _entry(p, p) for k, p in pairs},
    }
    return hashlib.sha256(_canon(payload).encode("utf-8")).hexdigest()


def _fits_context(cfg, rows):
    limit = int(_flag_value(cfg["args"], "--max-context"))
    return all(
        r["input_tokens"] + r["output_tokens"] <= limit
        and (r["input_tokens"] * 10 >= limit * 9 if r["task"] == "long" else r["input_tokens"] < 8192)
        for r in rows
    )


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def cache_path(root, key):
    return Path(root) / "state" / "pcie-tuning" / (key + ".json")


def record(root, cfg, rows):
    path = None
    try:
        key = fingerprint(cfg)
        path = cache_path(root, key)
        table = _parse_rows(rows)
        if table is None:
            raise ValueError("数据不合格，未记录")
        if not _fits_context(cfg, rows):
            raise ValueError("上下文不匹配，未记录")
        metrics = _metrics(table)
        if metrics is None:
            raise ValueError("数据异常，未记录")
        mode, reason = _decision(metrics)
        clean = [{k: r[k] for k in ROW_FIELDS} for r in rows]
        text = json.dumps(
            {"version": VERSION, "key": key, "rows": clean},
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        _write(path, text)
        return (mode, reason)
    except (ValueError, KeyError, TypeError, OverflowError) as exc:
        if path is not None:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        if isinstance(exc, ValueError):
            raise
        raise ValueError(f"记录失败，未记录：{exc}") from exc


def apply(root, cfg):
    try:
        if type(cfg) is not dict or _has_explicit(cfg.get("args")):
            return cfg
        key = fingerprint(cfg)
        p = cache_path(root, key)
        if not p.is_file():
            return cfg
        with p.open("rb") as f:
            raw = f.read(_MAX_JSON + 1)
        if len(raw) > _MAX_JSON:
            return cfg
        data = json.loads(raw.decode("utf-8"))
        if (
            type(data) is not dict
            or type(data.get("version")) is not int
            or data["version"] != VERSION
            or data.get("key") != key
        ):
            return cfg
        mode, reason = evaluate(data.get("rows"))
        if mode != "kernel" or not _fits_context(cfg, data["rows"]):
            return cfg
        cd, pd, old = cfg.get("cache_dir"), cfg.get("pin_dir"), cfg.get("profile_reason", "")
        if type(cd) is not str or type(pd) is not str or not (old is None or type(old) is str):
            return cfg
        out = cfg.copy()
        sub = "auto-pcie-" + key[:16]
        out["args"] = list(cfg["args"]) + ["--pcie-mode", "kernel"]
        out["cache_dir"] = os.path.join(cd, sub)
        out["pin_dir"] = os.path.join(pd, sub)
        out["profile_reason"] = (old + "；" if old else "") + "PCIe自动调优：" + reason
        return out
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
        return cfg
