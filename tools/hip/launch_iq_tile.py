#!/usr/bin/env python3
"""Opt-in IQ_AUTO/KV_FAST launcher for the isolated tile256 candidate."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys

ENGINE = Path(r"D:\AI-Build\independent\Strata-rdna3-tile256\strata.exe")
ENGINE_SHA256 = "B7E37CB155C79907384C38DD743A1CA677A3A9FA447383744AFCF7D62B8F8549"
EXPERIMENT_ENV = (
    "STRATA_GFX1100_IQ_AUTO", "STRATA_GFX1100_KV_FAST", "STRATA_GFX1100_IQ3_DOWN16",
    "STRATA_GFX1100_GSQ_DOWN16", "STRATA_GFX1100_PF_FAST", "STRATA_GFX1100_GU_FAST",
    "STRATA_GFX1100_PF_TILE", "STRATA_GFX1100_GU_FIXED", "STRATA_FUSE_WAIT",
    "STRATA_FUSE_HITS", "STRATA_DF_PLE", "STRATA_RDNA_PAIR", "STRATA_VERIFY_DEVICE_PLAN",
    "STRATA_PREFILL_TIMING", "STRATA_KV_GROW_INIT", "STRATA_EXP_MODE", "STRATA_SPEC_COST",
)


def load_launcher():
    path = Path(__file__).with_name("launch_iq_auto.py")
    spec = importlib.util.spec_from_file_location("_iq_tile_private_launch_iq_auto", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("无法加载 launch_iq_auto.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ENGINE, module.ENGINE_SHA256 = ENGINE, ENGINE_SHA256
    return module


def configure(module):
    state = {}
    make_config = module.make_config
    clean_environment = module.clean_environment

    def make_tile_config(core, model_key, candidate, workdir):
        cfg = make_config(core, model_key, candidate, workdir)
        cfg_env = dict(cfg.get("env") or {})
        for key in EXPERIMENT_ENV:
            cfg_env.pop(key, None)
        cfg["env"] = cfg_env
        state.update(candidate=bool(candidate), model_key=model_key, model_name=cfg.get("model_name"),
                     exe=cfg.get("exe"), args=list(cfg.get("args") or []))
        return cfg

    def clean_tile_environment(core, candidate):
        env = clean_environment(core, candidate)
        for key in EXPERIMENT_ENV:
            env.pop(key, None)
        if candidate:
            env.update(STRATA_GFX1100_IQ_AUTO="1", STRATA_GFX1100_KV_FAST="1")
            key, name = state.get("model_key"), state.get("model_name")
            if key == "GSQ" and name == module.APPROVED_MODELS.get("GSQ"):
                env.update(STRATA_GFX1100_GU_FAST="1", STRATA_DF_PLE="1")
            elif key != "GSQ" and module.APPROVED_MODELS.get(key) == name:
                env.update(STRATA_GFX1100_PF_TILE="5", STRATA_DF_PLE="1")
        state["final_env"] = dict(env)
        return env

    module.make_config = make_tile_config
    module.clean_environment = clean_tile_environment
    return state


def safe_args(args):
    result, redact_next = [], False
    for arg in args:
        value = str(arg)
        if redact_next:
            result.append("<redacted>")
            redact_next = False
            continue
        flag = value.split("=", 1)[0].lower()
        sensitive = flag != "--model-key" and any(
            word in flag for word in ("api-key", "monitor-key", "token", "secret", "password", "auth", "credential"))
        if value.startswith("-") and sensitive:
            if "=" in value:
                value = value.split("=", 1)[0] + "=<redacted>"
            else:
                redact_next = True
        result.append(value)
    return result


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    module = load_launcher()
    state = configure(module)
    if args and "--kv-fast" not in args:
        args.append("--kv-fast")
    if "--list" in args:
        return module.main(args)
    if "--dry-run" not in args:
        return module.main(args)

    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        result = module.main(args)
    try:
        plan = json.loads(output.getvalue())
    except json.JSONDecodeError as exc:
        raise RuntimeError("旧启动器 dry-run 未返回有效 JSON") from exc
    candidate = bool(plan.get("candidate_enabled"))
    if candidate:
        engine = module.validate_engine()
        digest = module.sha256_file(engine)
    else:
        engine = Path(plan["engine"])
        digest = module.sha256_file(engine)
    plan["args"] = safe_args(state.get("args", plan.get("args", [])))
    plan["engine"] = str(engine)
    plan["engine_sha256"] = digest
    final_env = state.get("final_env", {})
    plan["environment"] = {key: final_env.get(key, "cleared") for key in EXPERIMENT_ENV}
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, KeyError, IndexError) as exc:
        raise SystemExit("拒绝执行：" + str(exc)) from None
