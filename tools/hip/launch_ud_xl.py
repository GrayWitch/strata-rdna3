#!/usr/bin/env python3
"""Isolated launcher for the fixed UD Q4_K_XL experiment."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time


IQ4_PATH = Path(__file__).with_name("launch_ud_iq4.py")
MODEL_KEY = "Qwen4-35B-A3B-UD-Q4_K_XL-IQ4_NL"
MODEL_NAME = MODEL_KEY
EXPECTED_ARCH = "qwen4exp_q4_lite"
EXPECTED_GGUF_ARCH = "qwen4exp"
EXPECTED_LAYER_RANGES = ((0, 15, 12, 13), (16, 23, 12, 14), (24, 39, 13, 14))
ENGINE = Path(r"D:\AI-Build\independent\Strata-rdna3-ud4\strata.exe")
ENGINE_SHA256 = "2A1D99C815E78F8AB81D2010BBC492C663204E9BE9D24350A14A76E9727184BB"
HOST, PORT = "127.0.0.1", 18993
CONTEXT, SPEC, EFFORT = 262144, 4, "xhigh"
EXPERT_CACHE_SLOTS, PREFILL, RESERVE_MIB, SUFFIX_DRAFT = 4800, 2048, 2048, 0
KV_FAST, DF_PLE, ADAPT_OVERLAP, Q4F_BLOCKS, ARENA_PIN_GIB = "1", "1", "0", "256", "8"
SUITE = "all"


def load_iq4():
    spec = importlib.util.spec_from_file_location("_ud_xl_iq4_helpers", IQ4_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("无法加载 UD-IQ4 公用启动辅助函数")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper


def validate_layer_table(probe):
    try:
        path = Path(probe["path"])
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except (KeyError, OSError, TypeError) as exc:
        raise RuntimeError("无法读取 pack 的 native_experts.txt") from exc
    rows = {}
    for line_no, line in enumerate(lines, 1):
        cols = line.split()
        if not cols or cols[0].startswith("#"):
            continue
        try:
            layer, gu_type, down_type = (int(cols[i], 10) for i in range(3))
        except (ValueError, IndexError) as exc:
            raise RuntimeError(f"native_experts.txt 第 {line_no} 行格式错误") from exc
        if layer in rows:
            raise RuntimeError(f"native_experts.txt layer {layer} 重复")
        rows[layer] = (gu_type, down_type)
    if set(rows) != set(range(40)):
        raise RuntimeError("native_experts.txt 必须恰含 layer 0..39，各一次")
    for first, last, gu_type, down_type in EXPECTED_LAYER_RANGES:
        for layer in range(first, last + 1):
            if rows[layer] != (gu_type, down_type):
                raise RuntimeError(
                    f"native_experts.txt layer {layer} 必须为 GU_TYPE={gu_type}, DOWN_TYPE={down_type}")
    return {"layers": 40, "ranges": {f"{first}-{last}": [gu, down]
                                     for first, last, gu, down in EXPECTED_LAYER_RANGES}}


def configure(core, helper):
    cfg = dict(core.config(MODEL_KEY, ctx=CONTEXT, spec=SPEC, effort=EFFORT))
    if cfg.get("model_name") != MODEL_NAME:
        raise RuntimeError("部署配置 model_name 与唯一允许模型不符")
    if cfg.get("arch") != EXPECTED_ARCH:
        raise RuntimeError(f"部署配置 arch 必须为 {EXPECTED_ARCH}")
    probe = helper.inspect_pack(core, MODEL_KEY)
    if probe.get("gguf_architecture") != EXPECTED_GGUF_ARCH:
        raise RuntimeError(f"native GGUF 架构必须为 {EXPECTED_GGUF_ARCH}")
    if not probe.get("found"):
        raise RuntimeError("pack 的 native_experts.txt 未找到")
    if not probe.get("valid_40_layers"):
        raise RuntimeError("pack 检查未确认 native_experts.txt 恰含有效 40 层")
    probe["ud_q4_xl_layer_types"] = validate_layer_table(probe)

    args = list(cfg.get("args") or [])
    fixed_args = (("--max-context", CONTEXT), ("--spec", SPEC),
                  ("--expert-cache", EXPERT_CACHE_SLOTS), ("--prefill", PREFILL),
                  ("--vram-reserve-mib", RESERVE_MIB), ("--suffix-draft", SUFFIX_DRAFT))
    for flag, value in fixed_args:
        value = str(value)
        if flag in args:
            index = args.index(flag)
            if index + 1 >= len(args):
                raise RuntimeError(f"部署配置缺少 {flag} 的值")
            args[index + 1] = value
        else:
            args.extend((flag, value))
    cfg.update(args=args, exe=str(ENGINE), cwd=str(ENGINE.parent),
               env={"STRATA_ARENA_PIN_GIB": ARENA_PIN_GIB})
    return cfg, probe


def clean_environment(core, helper):
    env = helper.clean_environment(core, candidate=False)
    for key in list(env):
        if (key == "STRATA_GFX1100_UD4" or key.startswith("STRATA_Q4F") or
                key.startswith("STRATA_Q4E") or key.startswith("STRATA_PIN_BY_NEED") or
                (key.startswith("STRATA_") and ("_SKIP" in key or
                 key.endswith("_RESIDENT") or key.endswith("_SLOW_US")))):
            env.pop(key, None)
    env.update(STRATA_GFX1100_KV_FAST=KV_FAST, STRATA_DF_PLE=DF_PLE,
               STRATA_ADAPT_OVERLAP=ADAPT_OVERLAP, STRATA_Q4F_BLOCKS=Q4F_BLOCKS)
    return env


def validate_engine(helper):
    if len(ENGINE_SHA256) != 64:
        raise RuntimeError("候选引擎 SHA256 未设置；拒绝启动")
    engine = ENGINE.resolve(strict=True)
    if not engine.is_file() or helper.sha256_file(engine) != ENGINE_SHA256.upper():
        raise RuntimeError("候选引擎 SHA256 与已验收版本不符；拒绝启动")
    return engine


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run", action="store_true", help="只预检，不读密钥或启动服务")
    action.add_argument("--serve", action="store_true", help="启动固定模型的隔离本机服务")
    args = parser.parse_args(argv)

    iq4 = load_iq4()
    helper = iq4.load_launcher()
    core = helper.load_core()
    cfg, probe = configure(core, helper)
    env = clean_environment(core, helper)
    engine = validate_engine(helper)
    digest = helper.sha256_file(engine)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "model_key": MODEL_KEY, "model": MODEL_NAME,
                          "probe": probe, "engine": str(engine), "engine_sha256": digest,
                          "host": HOST, "port": PORT, "suite": SUITE, "context": CONTEXT,
                          "spec": SPEC, "reasoning_effort": EFFORT,
                          "expert_cache_slots": EXPERT_CACHE_SLOTS, "prefill": PREFILL,
                          "vram_reserve_mib": RESERVE_MIB, "suffix_draft": SUFFIX_DRAFT,
                          "environment": {key: env.get(key, "cleared") for key in (
                              "STRATA_GFX1100_UD4", "STRATA_GFX1100_KV_FAST", "STRATA_DF_PLE",
                              "STRATA_ADAPT_OVERLAP", "STRATA_Q4F_BLOCKS", "STRATA_Q4E")},
                          "config_environment": cfg["env"], "args": cfg["args"],
                          "dll_search_path_prefix": [str(Path(core.PY).parent),
                              str(Path(core.ROC) / "bin"), str(Path(core.ROC) / "lib"), str(engine.parent)],
                          "would_start_service": False}, ensure_ascii=False, indent=2))
        return 0

    if iq4.load_process_guard()():
        raise RuntimeError("检测到已有 strata.exe，拒绝启动，未接触现有进程")
    with socket.socket() as sock:
        try:
            sock.bind((HOST, PORT))
        except OSError as exc:
            raise RuntimeError(f"{HOST}:{PORT} 已被占用；拒绝启动") from exc
    api_key = helper.load_api_key(core)
    if not isinstance(api_key, str) or not api_key.strip():
        raise RuntimeError("生产 API key 为空；拒绝无鉴权启动")

    run_dir = Path(tempfile.gettempdir()) / "strata-ud-q4-xl" / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    for name in ("cache", "pins", "data"):
        (run_dir / name).mkdir()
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
    print(f"启动隔离 UD Q4_K_XL 服务：http://{HOST}:{PORT}")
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
