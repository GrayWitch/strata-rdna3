#!/usr/bin/env python3
"""Isolated launcher for the fixed Qwen4 UD IQ4 experiment."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time


ENGINE = Path(r"D:\AI-Build\independent\Strata-rdna3-ud4\strata.exe")
ENGINE_SHA256 = "2A1D99C815E78F8AB81D2010BBC492C663204E9BE9D24350A14A76E9727184BB"
MODEL_KEY = "Qwen4-35B-A3B-UD-IQ4_XS-IQ4_NL"
MODEL_NAME = "Qwen4-35B-A3B-UD-IQ4_XS-IQ4_NL"
EXPECTED_ARCH = "qwen4exp_q4_lite"
EXPECTED_GGUF_ARCH = "qwen4exp"
EXPECTED_GU_TYPE = 23
EXPECTED_DOWN_TYPE = 12
HOST, PORT = "127.0.0.1", 18993

# Fixed experiment settings; edit here after measurements are supplied.
CONTEXT = 262144
SPEC = 4
EFFORT = "xhigh"
EXPERT_CACHE_SLOTS = 7000
SUFFIX_DRAFT = 0
KV_FAST = "1"
GFX1100_UD4 = "2"
DF_PLE = "1"
ADAPT_OVERLAP = "0"
RESERVE_MIB = 2048
SUITE = "all"

SECRET_ENV = ("STRATA_API_KEY", "STRATA_MONITOR_KEY", "OPENAI_API_KEY")
EXPERIMENT_ENV = (
    "STRATA_GFX1100_IQ_AUTO", "STRATA_GFX1100_KV_FAST", "STRATA_GFX1100_IQ3_DOWN16",
    "STRATA_GFX1100_GSQ_DOWN16", "STRATA_GFX1100_PF_FAST", "STRATA_GFX1100_GU_FAST",
    "STRATA_GFX1100_PF_TILE", "STRATA_GFX1100_GU_FIXED", "STRATA_FUSE_WAIT",
    "STRATA_FUSE_HITS", "STRATA_DF_PLE", "STRATA_RDNA_PAIR", "STRATA_VERIFY_DEVICE_PLAN",
    "STRATA_PREFILL_TIMING", "STRATA_KV_GROW_INIT", "STRATA_EXP_MODE", "STRATA_SPEC_COST",
    "STRATA_GFX1100_UD4", "STRATA_ADAPT_OVERLAP", "STRATA_ADAPT_OVERLAP_RESIDENT",
    "STRATA_ADAPT_OVERLAP_SLOW_US", "STRATA_PIN_BY_NEED", "STRATA_PIN_BY_NEED_SKIP",
    "STRATA_ARENA_PIN_GIB",
)


def load_launcher():
    path = Path(__file__).with_name("launch_iq_auto.py")
    spec = importlib.util.spec_from_file_location("_ud_iq4_private_launch_iq_auto", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("无法加载 IQ pack 检查与鉴权模块")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # The private IQ module supplies pack inspection and production key loading;
    # pin all engine checks in that module to this launcher's independent binary.
    module.ENGINE, module.ENGINE_SHA256 = ENGINE, ENGINE_SHA256
    return module


def load_process_guard():
    path = Path(__file__).with_name("win_swift_ab.py")
    spec = importlib.util.spec_from_file_location("_ud_iq4_win_swift_ab", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("无法加载 strata.exe 进程隔离检查")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    guard = getattr(helper, "existing_strata", None)
    if not callable(guard):
        raise RuntimeError("win_swift_ab.py 缺少 existing_strata 进程守卫")
    return guard


def validate_expert_table(probe):
    """Validate every layer's explicit GU_TYPE/DOWN_TYPE pair from the probed table."""
    try:
        table = Path(probe["path"])
        lines = table.read_text(encoding="utf-8-sig").splitlines()
    except (KeyError, OSError, TypeError) as exc:
        raise RuntimeError("无法读取 pack 的 native_experts.txt") from exc
    rows = {}
    for line_no, line in enumerate(lines, 1):
        cols = line.split()
        if not cols or cols[0].startswith("#"):
            continue
        try:
            layer = int(cols[0], 10)
            gu_type = int(cols[1], 10)
            down_type = int(cols[2], 10)
        except (ValueError, IndexError) as exc:
            raise RuntimeError(f"native_experts.txt 第 {line_no} 行格式错误") from exc
        if layer in rows:
            raise RuntimeError(f"native_experts.txt layer {layer} 重复")
        if (gu_type, down_type) != (EXPECTED_GU_TYPE, EXPECTED_DOWN_TYPE):
            raise RuntimeError(f"native_experts.txt 第 {line_no} 行必须为 GU_TYPE=23、DOWN_TYPE=12")
        rows[layer] = (gu_type, down_type)
    if set(rows) != set(range(40)):
        raise RuntimeError("native_experts.txt 必须恰含首列 layer 0..39，各一次")
    return {"layers": len(rows), "gu_type": EXPECTED_GU_TYPE,
            "down_type": EXPECTED_DOWN_TYPE}


def configure(core, inspector):
    cfg = dict(core.config(MODEL_KEY, ctx=CONTEXT, spec=SPEC, effort=EFFORT))
    if cfg.get("model_name") != MODEL_NAME:
        raise RuntimeError("部署配置 model_name 与唯一允许模型不符")
    if cfg.get("arch") != EXPECTED_ARCH:
        raise RuntimeError(f"部署配置 arch 必须为 {EXPECTED_ARCH}")
    probe = inspector.inspect_pack(core, MODEL_KEY)
    if probe.get("gguf_architecture") != EXPECTED_GGUF_ARCH:
        raise RuntimeError(f"native GGUF 架构必须为 {EXPECTED_GGUF_ARCH}")
    if not probe.get("found"):
        raise RuntimeError("pack 的 native_experts.txt 未找到")
    if not probe.get("valid_40_layers"):
        raise RuntimeError("pack 检查未确认 native_experts.txt 恰含有效 40 层")
    probe["ud_iq4_layer_types"] = validate_expert_table(probe)

    args = list(cfg.get("args") or [])
    for flag, value in (("--max-context", str(CONTEXT)), ("--spec", str(SPEC)),
                        ("--expert-cache", str(EXPERT_CACHE_SLOTS)),
                        ("--suffix-draft", str(SUFFIX_DRAFT)),
                        ("--vram-reserve-mib", str(RESERVE_MIB))):
        if flag in args:
            index = args.index(flag)
            if index + 1 >= len(args):
                raise RuntimeError(f"部署配置缺少 {flag} 的值")
            args[index + 1] = value
        else:
            args.extend((flag, value))
    cfg.update(args=args, exe=str(ENGINE), cwd=str(ENGINE.parent))
    cfg["env"] = {"STRATA_ARENA_PIN_GIB": "8"}
    return cfg, probe


def clean_environment(core):
    env = dict(core.ENV)
    for key in list(env):
        related_pollution = (key.startswith("STRATA_PIN_BY_NEED") or
                             (key.startswith("STRATA_") and "_SKIP" in key) or
                             (key.startswith("STRATA_") and key.endswith("_RESIDENT")) or
                             (key.startswith("STRATA_") and key.endswith("_SLOW_US")))
        if key in (*SECRET_ENV, "STRATA_DATA_DIR", *EXPERIMENT_ENV) or related_pollution:
            env.pop(key, None)
    env.update(STRATA_GFX1100_KV_FAST=KV_FAST,
               STRATA_GFX1100_UD4=GFX1100_UD4,
               STRATA_DF_PLE=DF_PLE,
               STRATA_ADAPT_OVERLAP=ADAPT_OVERLAP)
    return env


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run", action="store_true", help="只预检，不读密钥或启动服务")
    action.add_argument("--serve", action="store_true", help="启动固定模型的隔离本机服务")
    args = parser.parse_args(argv)

    module = load_launcher()
    core = module.load_core()
    cfg, probe = configure(core, module)
    env = clean_environment(core)
    engine = module.validate_engine()
    engine_sha256 = module.sha256_file(engine)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "model_key": MODEL_KEY, "model": MODEL_NAME,
                          "probe": probe, "engine": str(engine), "engine_sha256": engine_sha256,
                          "host": HOST, "port": PORT, "context": CONTEXT, "spec": SPEC,
                          "reasoning_effort": EFFORT, "suite": SUITE,
                          "expert_cache_slots": EXPERT_CACHE_SLOTS,
                          "vram_reserve_mib": RESERVE_MIB,
                          "suffix_draft": SUFFIX_DRAFT, "environment": {
                              key: env.get(key, "cleared") for key in EXPERIMENT_ENV},
                          "config_environment": cfg["env"],
                          "dll_search_path_prefix": [str(Path(core.PY).parent),
                              str(Path(core.ROC) / "bin"), str(Path(core.ROC) / "lib"), str(ENGINE.parent)],
                          "args": cfg["args"], "would_start_service": False},
                         ensure_ascii=False, indent=2))
        return 0

    if load_process_guard()():
        raise RuntimeError("检测到已有 strata.exe，拒绝启动，未接触现有进程")
    with socket.socket() as sock:
        try:
            sock.bind((HOST, PORT))
        except OSError as exc:
            raise RuntimeError("127.0.0.1:18993 已被占用；拒绝启动") from exc

    api_key = module.load_api_key(core)
    if not isinstance(api_key, str) or not api_key.strip():
        raise RuntimeError("生产 API key 为空；拒绝无鉴权启动")
    run_dir = Path(tempfile.gettempdir()) / "strata-ud-iq4" / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    for name in ("cache", "pins", "data"):
        (run_dir / name).mkdir()
    cfg["exe"], cfg["cwd"] = str(engine), str(engine.parent)
    cfg["cache_dir"], cfg["pin_dir"] = str(run_dir / "cache"), str(run_dir / "pins")
    cfg["log"] = str(run_dir / "worker.log")
    env["STRATA_DATA_DIR"], env["STRATA_API_KEY"] = str(run_dir / "data"), api_key
    dll_dirs = [Path(core.PY).parent, Path(core.ROC) / "bin", Path(core.ROC) / "lib", engine.parent]
    env["PATH"] = os.pathsep.join([*(str(path) for path in dll_dirs), env.get("PATH", "")])
    config_path = run_dir / "config.json"
    config_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    command = [str(core.PY), "-B", "-X", "utf8", "-u", "-m", "serve.server", "--engine", "strata",
               "--config", str(config_path), "--host", HOST, "--port", str(PORT), "--offline",
               "--parallel", "1"]
    print(f"启动隔离 UD IQ4 服务：http://{HOST}:{PORT}")
    print("配置与日志目录：" + str(run_dir))
    proc = subprocess.Popen(command, cwd=str(core.FRONT), env=env)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        if proc.poll() is None:
            subprocess.run(["taskkill.exe", "/PID", str(proc.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            proc.wait()
        return 130


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, KeyError, IndexError) as exc:
        raise SystemExit("拒绝执行：" + str(exc)) from None
