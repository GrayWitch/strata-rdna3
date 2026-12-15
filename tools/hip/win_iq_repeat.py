#!/usr/bin/env python3
"""Isolated same-config A/B evaluation of the GFX1100 IQ auto engine."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
sys.path.insert(0, str(Path(__file__).resolve().parent))

import win_swift_ab as swift

AUTO_ENGINE = Path(r"D:\AI-Build\independent\Strata-rdna3-iq-auto\strata.exe")
SWIFT_KEY = "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-Q8_0"
SLOTS = {SWIFT_KEY: 9213, "GSQ": 10240, "swift": 9213}
BASELINE_ENGINES = {
    SWIFT_KEY: Path(r"D:\AI-Build\independent\Strata-rdna3\strata.exe"),
    "swift": Path(r"D:\AI-Build\independent\Strata-rdna3\strata.exe"),
    "GSQ": Path(r"D:\AI-Build\independent\Strata-rdna3-gsq-mixed\strata.exe"),
}
SEEDS = (42000, 42001, 42002)
ORDER = (("baseline", "auto"), ("auto", "baseline"), ("baseline", "auto"))
AUTO_LOG = re.compile(r"gfx1100 IQ auto 16-lane down", re.I)
KV_LOG = re.compile(r"gfx1100 fast KV streaming", re.I)
IQ3_LOG = re.compile(r"IQ3_S 16-lane down", re.I)
GSQ_LOG = re.compile(r"GSQ mixed 16-lane down", re.I)


def context_limit(status):
    value = status.get("context")
    if isinstance(value, dict):
        values = [value.get(k) for k in ("native", "max_positions")]
        values = [v for v in values if isinstance(v, int) and not isinstance(v, bool)]
        return min(values) if values else None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def safe_row(result, *, arm, round_no, task, seed, prompt_sha, expected=None):
    row = dict(result)
    row.update(arm=arm, round=round_no, task=task, seed=seed,
               prompt_sha256=prompt_sha, valid=False, differences=[])
    issues = row["differences"]
    if expected and row.get("answer_sha256") != expected.get("answer_sha256"):
        issues.append("answer_sha256 differs")
    if expected and row.get("reasoning_sha256") != expected.get("reasoning_sha256"):
        issues.append("reasoning_sha256 differs")
    if row.get("seed") != seed:
        issues.append("seed mismatch")
    if row.get("prompt_sha256") != prompt_sha:
        issues.append("prompt hash mismatch")
    for field in ("prompt_sha256", "answer_sha256", "reasoning_sha256"):
        value = row.get(field)
        if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
            issues.append(field + " missing or malformed")
    if row.get("finish") != "stop" or row.get("sse_done") is not True:
        issues.append("incomplete stop/SSE")
    usage = row.get("usage") or {}
    timings = row.get("timings") or {}
    n, ms = timings.get("predicted_n"), timings.get("predicted_ms")
    if not usage.get("completion_tokens") or usage.get("completion_tokens") != n:
        issues.append("completion token count mismatch")
    if not isinstance(n, (int, float)) or not isinstance(ms, (int, float)) or not math.isfinite(n) or not math.isfinite(ms) or n <= 0 or ms <= 0:
        issues.append("invalid decode timings")
    else:
        row["decode_tok_s"] = n / (ms / 1000)
    if timings.get("cache_n") != 0:
        issues.append("timings.cache_n missing or indicates cache reuse")
    metrics = row.get("worker_metrics") or {}
    if metrics.get("non_finite_logits"):
        issues.append("non-finite logits")
    actual_slots = metrics.get("expert_cache_slots")
    if not isinstance(actual_slots, int) or actual_slots <= 0:
        issues.append("actual expert cache slots missing or invalid")
    if row.get("model_key") == "GSQ":
        if not metrics.get("zero_doorbell"):
            issues.append("GSQ zero-doorbell marker missing")
        if metrics.get("expert_cache_slots") != 10240:
            issues.append("GSQ actual slots are not 10240")
    if row.get("paired_slots") and metrics.get("expert_cache_slots") != row["paired_slots"]:
        issues.append("paired actual expert cache slots differ")
    if arm == "auto" and not row.get("auto_marker"):
        issues.append("auto marker missing")
    if arm == "baseline" and row.get("baseline_markers_required", True) and not row.get("baseline_iq3_marker"):
        issues.append("baseline IQ3 marker missing")
    if arm == "baseline" and row.get("baseline_markers_required", True) and row.get("model_key") == "GSQ" and not row.get("baseline_gsq_marker"):
        issues.append("baseline GSQ marker missing")
    if arm == "auto" and row.get("kv_fast_required") and not row.get("kv_fast_marker"):
        issues.append("fast KV marker missing")
    if row.get("task") == "long" and row.get("recall") != 3:
        issues.append("long recall is not 3")
    row["valid"] = not issues
    return row


def annotate_pair(records, latest):
    mate = next((r for r in records[:-1] if r.get("task") == latest.get("task") and
                 r.get("round") == latest.get("round") and r.get("arm") != latest.get("arm")), None)
    if mate is None:
        return
    checks = (
        (mate.get("prompt_sha256") == latest.get("prompt_sha256") and mate.get("seed") == latest.get("seed"), "paired input/seed mismatch"),
        ((mate.get("usage") or {}).get("completion_tokens") == (latest.get("usage") or {}).get("completion_tokens"), "paired completion token count mismatch"),
        (mate.get("answer_sha256") == latest.get("answer_sha256"), "paired answer hash mismatch"),
        (mate.get("reasoning_sha256") == latest.get("reasoning_sha256"), "paired reasoning hash mismatch"),
        ((mate.get("worker_metrics") or {}).get("expert_cache_slots") == (latest.get("worker_metrics") or {}).get("expert_cache_slots"), "paired actual slots mismatch"),
    )
    for ok, message in checks:
        if not ok:
            for row in (mate, latest):
                diffs = row.setdefault("differences", [])
                if message not in diffs:
                    diffs.append(message)
                row["valid"] = False


def report(records, expected_tasks=None):
    rows = [dict(r) for r in records]
    tasks = sorted(set(expected_tasks or (r.get("task") for r in rows if r.get("task"))))
    out = {"tasks": {}, "rounds": {}}
    for task in tasks:
        tr = [r for r in rows if r.get("task") == task]
        arms = {}
        for arm in ("baseline", "auto"):
            ar = [r for r in tr if r.get("arm") == arm]
            rates = [r["decode_tok_s"] for r in ar if isinstance(r.get("decode_tok_s"), (int, float)) and math.isfinite(r["decode_tok_s"])]
            arms[arm] = {"mean_tok_s": statistics.mean(rates) if rates else None, "rates": rates,
                         "all_valid": len(ar) == 3 and all(r.get("valid") is True and "decode_tok_s" in r for r in ar)}
        ratios, wins = [], 0
        for rnd in range(1, 4):
            pair = [r for r in tr if r.get("round") == rnd]
            b = [r for r in pair if r.get("arm") == "baseline"]
            c = [r for r in pair if r.get("arm") == "auto"]
            if len(b) != 1 or len(c) != 1:
                continue
            b, c = b[0], c[0]
            br, cr = b.get("decode_tok_s"), c.get("decode_tok_s")
            if isinstance(br, (int, float)) and isinstance(cr, (int, float)) and br > 0 and cr > 0:
                ratios.append(cr / br)
                wins += cr > br
        out["tasks"][task] = {"arms": arms, "auto_over_baseline_range": [min(ratios), max(ratios)] if ratios else None,
                              "wins": wins, "pairs": len(ratios),
                              "first_token_s": {f"{r.get('arm')}_r{r.get('round')}": r.get("ttft_s") for r in tr}}
    for rnd in range(1, 4):
        rr = [r for r in rows if r.get("round") == rnd]
        arm_summary = {}
        for arm in ("baseline", "auto"):
            ar = [r for r in rr if r.get("arm") == arm and isinstance(r.get("decode_tok_s"), (int, float))]
            token_n = sum((r.get("timings") or {}).get("predicted_n", 0) for r in ar)
            time_ms = sum((r.get("timings") or {}).get("predicted_ms", 0) for r in ar)
            arm_summary[arm] = {"mean_tok_s": statistics.mean([r["decode_tok_s"] for r in ar]) if ar else None,
                                "total_token_weighted_tok_s": token_n / (time_ms / 1000) if time_ms > 0 else None}
        out["rounds"][str(rnd)] = {"order": ORDER[rnd - 1], "arms": arm_summary}

    exact_pairs = True
    cache_by_group = {}
    for r in rows:
        cache = r.get("cache_dir")
        group = (r.get("round"), r.get("arm"))
        cache_by_group.setdefault(group, set()).add(cache)
    cache_unique = (len(cache_by_group) == 6 and
                    all(len(paths) == 1 and None not in paths for paths in cache_by_group.values()) and
                    len({next(iter(paths)) for paths in cache_by_group.values() if len(paths) == 1}) == 6)
    for task in tasks:
        for rnd in range(1, 4):
            pair = [r for r in rows if r.get("task") == task and r.get("round") == rnd]
            b = [r for r in pair if r.get("arm") == "baseline"]
            c = [r for r in pair if r.get("arm") == "auto"]
            if len(pair) != 2 or len(b) != 1 or len(c) != 1:
                exact_pairs = False
                continue
            b, c = b[0], c[0]
            bt = (b.get("usage") or {}).get("completion_tokens")
            ct = (c.get("usage") or {}).get("completion_tokens")
            btim, ctim = b.get("timings") or {}, c.get("timings") or {}
            bs = (b.get("worker_metrics") or {}).get("expert_cache_slots")
            cs = (c.get("worker_metrics") or {}).get("expert_cache_slots")
            if not all((b.get("valid") is True, c.get("valid") is True,
                        "decode_tok_s" in b, "decode_tok_s" in c,
                        b.get("prompt_sha256") == c.get("prompt_sha256"), b.get("seed") == c.get("seed"),
                        isinstance(bt, int), bt == ct,
                        btim.get("predicted_n") == bt, ctim.get("predicted_n") == ct,
                        btim.get("cache_n") == 0, ctim.get("cache_n") == 0,
                        all(isinstance(h, str) and re.fullmatch(r"[0-9a-f]{64}", h) for h in
                            (b.get("prompt_sha256"), c.get("prompt_sha256"), b.get("answer_sha256"),
                             c.get("answer_sha256"), b.get("reasoning_sha256"), c.get("reasoning_sha256"))),
                        b.get("answer_sha256") == c.get("answer_sha256"),
                        b.get("reasoning_sha256") == c.get("reasoning_sha256"),
                        isinstance(bs, int), bs > 0, bs == cs)):
                exact_pairs = False
    out["passed"] = bool(tasks) and len(rows) == len(tasks) * 6 and exact_pairs and cache_unique and all(r.get("valid") is True and not r.get("error") for r in rows)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deployed-baseline", action="store_true")
    p.add_argument("--model-key", required=True)
    p.add_argument("--output", type=Path, default=Path.cwd() / ("win-iq-repeat-" + time.strftime("%Y%m%d-%H%M%S")))
    p.add_argument("--run", action="store_true", help="启动本工具隔离服务并实测")
    p.add_argument("--suite", choices=("default", "long", "all"), default="default")
    p.add_argument("--kv-fast", action="store_true", help="候选臂启用并核验 fast KV streaming")
    a = p.parse_args(argv)
    if a.model_key not in SLOTS:
        p.error("--model-key 仅支持 swift 或 GSQ")
    if a.model_key == "swift":
        a.model_key = SWIFT_KEY
    if not AUTO_ENGINE.is_file():
        p.error("找不到 IQ auto 引擎：" + str(AUTO_ENGINE))
    core = swift.load_core()
    cfg0 = core.config(a.model_key, ctx=swift.CONTEXT, spec=swift.MTP, effort="xhigh")
    if not swift.supported_model(a.model_key, cfg0["model_name"]):
        p.error("部署配置模型与 --model-key 不匹配")
    if not a.run:
        print(json.dumps({"dry_run": True, "engine": str(AUTO_ENGINE), "baseline": str(cfg0.get("exe") if a.deployed_baseline else BASELINE_ENGINES[a.model_key]),
                          "auto_env": {"STRATA_GFX1100_IQ_AUTO": "1", **({"STRATA_GFX1100_KV_FAST": "1"} if a.kv_fast else {})}, "model": cfg0["model_name"], "context": 262144,
                          "slots": SLOTS[a.model_key], "no_suffix_draft": True, "mtp": 4, "rounds": 3,
                          "suite": a.suite, "kv_fast": a.kv_fast, "would_start_service": False}, ensure_ascii=False, indent=2))
        return 0
    if os.name != "nt":
        raise RuntimeError("本工具仅支持 Windows 进程隔离")
    if swift.existing_strata():
        raise RuntimeError("检测到既有 strata.exe，拒绝启动")
    if a.suite in ("long", "all"):
        long_path = Path(__file__).with_name("win_iq_long.py")
        if not long_path.is_file():
            raise RuntimeError("缺少 win_iq_long.py")
        spec = importlib.util.spec_from_file_location("win_iq_long", long_path)
        long_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(long_mod)
    else:
        long_mod = None
    short_tasks = [(swift.task_name(i, "workload"), swift.workload_prompt_for_round(i), SEEDS[i], None) for i in range(3)]
    if a.suite == "long":
        short_tasks = []
    tasks = short_tasks + ([ ("long", None, 42003, long_mod) ] if long_mod else [])
    a.output.mkdir(parents=True, exist_ok=False)
    records = []
    core_root = a.output / "arms"
    core_root.mkdir()
    engine_base = core.config(a.model_key, ctx=swift.CONTEXT, spec=swift.MTP, effort="xhigh").get("exe") if a.deployed_baseline else BASELINE_ENGINES[a.model_key]
    if not Path(engine_base).is_file():
        raise RuntimeError("找不到基线引擎：" + str(engine_base))
    for round_no in range(1, 4):
        order = ORDER[round_no - 1]
        for arm in order:
            run_root = core_root / f"round-{round_no:02d}-{arm}"
            run_root.mkdir()
            selected_engine = engine_base if arm == "baseline" else AUTO_ENGINE
            cfg, env = swift.candidate_config(core, a.model_key, "reserve-mib", 2048, run_root,
                engine=selected_engine, baseline_reserve=2048, fixed_slots=SLOTS[a.model_key], no_suffix_draft=True)
            for key in ("STRATA_GFX1100_IQ_AUTO", "STRATA_GFX1100_KV_FAST", "STRATA_GFX1100_IQ3_DOWN16", "STRATA_GFX1100_GSQ_DOWN16"):
                env.pop(key, None)
            if arm == "baseline":
                if not a.deployed_baseline:
                    env["STRATA_GFX1100_IQ3_DOWN16"] = "1"
                    if a.model_key == "GSQ":
                        env["STRATA_GFX1100_GSQ_DOWN16"] = "1"
            elif arm == "auto":
                env["STRATA_GFX1100_IQ_AUTO"] = "1"
                if a.kv_fast:
                    env["STRATA_GFX1100_KV_FAST"] = "1"
            run_arm(core, a, arm, cfg, env, tasks, round_no, records)
    summary = report(records, [task[0] for task in tasks])
    summary.update({"suite": a.suite, "model": cfg0["model_name"], "model_key": a.model_key,
                    "kv_fast": a.kv_fast, "context": 262144, "mtp": 4, "reasoning_effort": "xhigh"})
    (a.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["passed"] else 2


def run_arm(core, args, arm, cfg, env, tasks, round_no, records):
    if swift.existing_strata():
        raise RuntimeError("发现非本工具 strata.exe 进程，停止以保证隔离")
    root = Path(cfg["cache_dir"]).parent
    cfg["data_dir"] = str(root / "data")
    for name in ("data", "cache", "pins"):
        (root / name).mkdir(exist_ok=True)
    config_path = root / "config.json"
    config_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    env.update(cfg["env"])
    env["STRATA_DATA_DIR"] = str(root / "data")
    dirs = [Path(core.PY).parent, Path(core.ROC) / "bin", Path(core.ROC) / "lib", Path(cfg["exe"]).parent]
    env["PATH"] = os.pathsep.join([*(str(x) for x in dirs), env.get("PATH", "")])
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0)); port = sock.getsockname()[1]
    base = "http://127.0.0.1:" + str(port)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    frontend_log = (root / "frontend.log").open("wb", buffering=0)
    cmd = [str(core.PY), "-B", "-X", "utf8", "-u", "-m", "serve.server", "--engine", "strata", "--config", str(config_path),
           "--host", "127.0.0.1", "--port", str(port), "--offline", "--no-api-key", "--parallel", "1"]
    before = swift.strata_pids()
    proc = subprocess.Popen(cmd, cwd=str(core.FRONT), env=env, stdin=subprocess.DEVNULL, stdout=frontend_log,
                            stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"{arm} 服务崩溃，详情见 {root / 'frontend.log'}")
            try:
                status = swift.request_json(opener, base + "/v1/status", timeout=3)
                if status.get("loaded"):
                    break
            except (OSError, ValueError, urllib.error.URLError):
                time.sleep(1)
        else:
            raise RuntimeError(f"{arm} 服务未能加载")
        limit = context_limit(status)
        if not status.get("loaded") or (limit is not None and limit < 262144):
            raise RuntimeError(f"{arm} 服务上下文/资源不适宜")
        model = swift.request_json(opener, base + "/v1/models")["data"][0]["id"]
        warm = swift.stream_completion(opener, base, model, 7, swift.WARMUP)
        if warm["finish"] != "stop" or not warm["sse_done"]:
            raise RuntimeError("热身未完整结束")
        for task, prompt, seed, long_task in tasks:
            try:
                if long_task:
                    result = long_task.run_long(opener, base, model, seed)
                    prompt_sha = result.get("prompt_sha256")
                    used = result.get("prompt_tokens")
                    if not prompt_sha or type(result.get("recall")) is not int:
                        raise RuntimeError("long result 缺少 prompt_sha256/整型 recall")
                    if not isinstance(used, int) or not 258000 <= used <= 262144:
                        raise RuntimeError("long prompt token 数不在 258000..262144")
                else:
                    prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
                    result = swift.stream_completion(opener, base, model, seed, prompt)
                    result["prompt_sha256"] = prompt_sha
                status = swift.request_json(opener, base + "/v1/status")
                limit = context_limit(status)
                if not status.get("loaded") or (limit is not None and limit < 262144):
                    raise RuntimeError("服务 crash 或上下文/资源状态不适宜")
                metrics = swift.parse_worker_metrics(Path(cfg["log"]))
                logtext = Path(cfg["log"]).read_text(encoding="utf-8", errors="replace")
                result["worker_metrics"] = metrics
                result["auto_marker"] = bool(AUTO_LOG.search(logtext)) if arm == "auto" else None
                result["baseline_iq3_marker"] = bool(IQ3_LOG.search(logtext)) if arm == "baseline" and not args.deployed_baseline else None
                result["baseline_gsq_marker"] = bool(GSQ_LOG.search(logtext)) if arm == "baseline" and args.model_key == "GSQ" and not args.deployed_baseline else None
                result["kv_fast_marker"] = bool(KV_LOG.search(logtext)) if arm == "auto" and args.kv_fast and task == "long" else None
                result["kv_fast_required"] = bool(args.kv_fast and task == "long")
                result["model_key"] = args.model_key
                result["baseline_markers_required"] = bool(arm == "baseline" and not args.deployed_baseline)
                row = safe_row(result, arm=arm, round_no=round_no, task=task, seed=seed, prompt_sha=prompt_sha)
                row["vram"] = status.get("vram")
                row["cache_dir"] = str(root / "cache")
            except (RuntimeError, OSError, urllib.error.URLError, ValueError, KeyError) as exc:
                if proc.poll() is not None:
                    raise RuntimeError(f"{arm} 服务崩溃：{exc}") from exc
                row = {"arm": arm, "round": round_no, "task": task, "seed": seed, "valid": False,
                       "differences": [str(exc)], "error": str(exc), "cache_dir": str(root / "cache")}
            records.append(row)
            annotate_pair(records, row)
            (args.output / "results.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"round {round_no}/3 {arm} {task}: {'OK' if row.get('valid') else 'DIFF/INVALID'}", flush=True)
    finally:
        if proc.poll() is None:
            subprocess.run(["taskkill.exe", "/PID", str(proc.pid), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        proc.wait(timeout=20)
        frontend_log.close()
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if not (swift.strata_pids() - before):
                break
            time.sleep(0.25)
        if swift.strata_pids() - before:
            raise RuntimeError("关闭服务后 20 秒仍残留本轮启动的 strata.exe")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, KeyError, IndexError) as exc:
        raise SystemExit("FAIL CLOSED: " + str(exc))
