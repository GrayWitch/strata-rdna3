#!/usr/bin/env python3
"""Isolated IQ_AUTO + KV_FAST prefill A/B for Windows GFX1100."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import win_iq_repeat as iq
import win_swift_ab as swift

BASELINE = Path(r"D:\AI-Build\independent\Strata-rdna3-iq-auto\strata.exe")
CANDIDATE = Path(r"D:\AI-Build\independent\Strata-rdna3-tile256\strata.exe")
BASELINE_SHA256 = "6FDEBA866DD82F091373B72590693682BA8254D1868A57C6F33DE30FB6BD6C63"
ORDER = (("baseline", "candidate"), ("candidate", "baseline"), ("baseline", "candidate"))
LONG_MARKER = re.compile(r"gfx1100 fast KV streaming", re.I)
CANDIDATE_ENV = {"STRATA_GFX1100_PF_TILE", "STRATA_GFX1100_GU_FAST", "STRATA_FUSE_WAIT",
                 "STRATA_FUSE_HITS", "STRATA_DF_PLE", "STRATA_RDNA_PAIR"}
CLEARED_ENV = {"STRATA_GFX1100_IQ_AUTO", "STRATA_GFX1100_KV_FAST", "STRATA_GFX1100_IQ3_DOWN16",
               "STRATA_GFX1100_GSQ_DOWN16", *CANDIDATE_ENV, "STRATA_GFX1100_PF_FAST",
               "STRATA_GFX1100_GU_FIXED", "STRATA_VERIFY_DEVICE_PLAN", "STRATA_PREFILL_TIMING",
               "STRATA_KV_GROW_INIT", "STRATA_EXP_MODE", "STRATA_SPEC_COST"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest().upper()


def parse_candidate_env(items):
    result = {}
    for item in items:
        name, sep, value = item.partition("=")
        allowed = (("0", "1", "2", "3", "4", "5") if name == "STRATA_GFX1100_PF_TILE" else ("0", "1"))
        if not sep or name not in CANDIDATE_ENV or value not in allowed:
            raise ValueError("--candidate-env 仅接受 PF_TILE=0..5，以及 GU_FAST/FUSE_WAIT/FUSE_HITS/DF_PLE/RDNA_PAIR=0/1")
        result[name] = value
    return result


def markers_ok(arm, log, markers, require_kv=True):
    if not iq.AUTO_LOG.search(log) or (require_kv and not LONG_MARKER.search(log)):
        return False
    hits = [marker in log for marker in markers]
    return all(hits) if arm == "candidate" else not any(hits)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-key", choices=("GSQ", "swift"), required=True)
    p.add_argument("--suite", choices=("short", "long", "all"), default="long")
    p.add_argument("--engine", type=Path, default=CANDIDATE)
    p.add_argument("--candidate-env", action="append", default=[])
    p.add_argument("--marker", action="append", required=True, help="可重复；每条候选 worker 日志都必须命中")
    p.add_argument("--output", type=Path, default=Path.cwd() / ("win-prefill-ab-" + time.strftime("%Y%m%d-%H%M%S")))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="正式运行三轮 AB/BA/AB")
    mode.add_argument("--screen", action="store_true", help="只运行一次候选预筛，不代表通过")
    a = p.parse_args(argv)
    # run_arm consumes these compatibility flags from the older harness.
    a.deployed_baseline = False
    a.kv_fast = True
    try:
        custom = parse_candidate_env(a.candidate_env)
    except ValueError as exc:
        p.error(str(exc))
    if not custom:
        p.error("必须显式提供至少一个 --candidate-env")
    if any(not marker for marker in a.marker):
        p.error("--marker 不能为空")
    if not a.engine.is_file() or not BASELINE.is_file():
        p.error("找不到 baseline 或 candidate strata.exe")
    baseline_hash = sha(BASELINE)
    if baseline_hash != BASELINE_SHA256:
        p.error("baseline SHA256 与已验收值不符：" + baseline_hash)
    core = swift.load_core()
    key = iq.SWIFT_KEY if a.model_key == "swift" else "GSQ"
    cfg0 = core.config(key, ctx=swift.CONTEXT, spec=swift.MTP, effort="xhigh")
    if not swift.supported_model(key, cfg0["model_name"]):
        p.error("部署配置模型与 --model-key 不匹配")
    candidate_hash = sha(a.engine)
    settings = custom
    if not a.run and not a.screen:
        print(json.dumps({"dry_run": True, "baseline": str(BASELINE), "baseline_sha256": baseline_hash,
                          "candidate": str(a.engine.resolve()), "candidate_sha256": candidate_hash,
                          "candidate_env": settings, "markers": a.marker, "suite": a.suite,
                          "model_key": a.model_key, "would_start_service": False}, indent=2))
        return 0
    if os.name != "nt" or swift.existing_strata():
        raise RuntimeError("需要 Windows 且不得已有 strata.exe 进程")
    if a.suite in ("long", "all"):
        spec = importlib.util.spec_from_file_location("win_iq_long", Path(__file__).with_name("win_iq_long.py"))
        long_mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(long_mod)
    else:
        long_mod = None
    tasks = ([] if a.suite == "long" else
             [(swift.task_name(i, "workload"), swift.workload_prompt_for_round(i), iq.SEEDS[i], None) for i in range(3)])
    if long_mod: tasks.append(("long", None, 42003, long_mod))
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "arms").mkdir()
    records = []
    selected = [(1, "candidate")] if a.screen else [(rnd, arm) for rnd, order in enumerate(ORDER, 1) for arm in order]
    for rnd, arm in selected:
        root = a.output / "arms" / f"round-{rnd:02d}-{arm}"
        root.mkdir()
        engine = BASELINE if arm == "baseline" else a.engine.resolve()
        cfg, env = swift.candidate_config(core, key, "reserve-mib", 2048, root, engine=engine,
            baseline_reserve=2048, fixed_slots=iq.SLOTS[key], no_suffix_draft=True)
        arm_env = {"STRATA_GFX1100_IQ_AUTO": "1", "STRATA_GFX1100_KV_FAST": "1",
                   **(settings if arm == "candidate" else {})}
        cfg_env = dict(cfg.get("env") or {})
        for name in CLEARED_ENV | CANDIDATE_ENV:
            env.pop(name, None)
            cfg_env.pop(name, None)
        env.update(arm_env)
        cfg_env.update(arm_env)
        cfg["env"] = cfg_env
        local = []
        run_options = vars(a).copy()
        run_options.update(output=root, model_key=key)
        arm_args = SimpleNamespace(**run_options)
        iq.run_arm(core, arm_args, "auto", cfg, env, tasks, rnd, local)
        log = Path(cfg["log"]).read_text(encoding="utf-8", errors="replace")
        required = markers_ok(arm, log, a.marker, require_kv=a.suite != "short")
        for row in local:
            row["experiment_arm"] = arm
            row["arm"] = "baseline" if arm == "baseline" else "auto"
            row["configuration"] = {"exe": str(engine), "exe_sha256": baseline_hash if arm == "baseline" else candidate_hash,
                                     "env": arm_env,
                                     "markers": [iq.AUTO_LOG.pattern, *([LONG_MARKER.pattern] if a.suite != "short" else []),
                                                 *(a.marker if arm == "candidate" else [])]}
            if not required:
                row["valid"] = False
                row.setdefault("differences", []).append("required worker marker missing")
            records.append(row)
            iq.annotate_pair(records, row)
        (root / "results.json").write_text(json.dumps(local, ensure_ascii=False, indent=2), encoding="utf-8")
        for done_round in {r["round"] for r in records}:
            for done_arm in ("baseline", "auto"):
                arm_rows = [r for r in records if r.get("round") == done_round and
                            (r.get("experiment_arm") == "baseline" if done_arm == "baseline" else r.get("experiment_arm") == "candidate")]
                if arm_rows:
                    arm_name = "baseline" if done_arm == "baseline" else "candidate"
                    arm_file = a.output / "arms" / f"round-{done_round:02d}-{arm_name}" / "results.json"
                    arm_file.write_text(json.dumps(arm_rows, ensure_ascii=False, indent=2), encoding="utf-8")
        (a.output / "results.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        if a.screen: break
    if a.screen:
        summary = {"screen_only": True, "passed": False, "claim": "pre-screen only; no pass asserted", "records": records}
    else:
        summary = iq.report(records, [t[0] for t in tasks])
        validate_path = Path(__file__).with_name("iq_repeat_summary.py")
        spec = importlib.util.spec_from_file_location("iq_repeat_summary", validate_path)
        validator = importlib.util.module_from_spec(spec); spec.loader.exec_module(validator)
        _, errors = validator.validate(records)
        summary["consistency_errors"] = errors
        summary["passed"] = summary["passed"] and not errors
    summary.update({"suite": a.suite, "model_key": a.model_key, "model": cfg0["model_name"],
                    "baseline_sha256": baseline_hash, "candidate_sha256": candidate_hash,
                    "candidate_env": settings, "marker": a.marker})
    (a.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if (a.screen and all(r.get("valid") is True for r in records)) or summary.get("passed") else 2


if __name__ == "__main__":
    raise SystemExit(main())
