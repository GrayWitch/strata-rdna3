#!/usr/bin/env python3
"""Opt-in Windows launcher for isolated Swift VRAM reserve experiments."""

import argparse
import importlib.util
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time


DEPLOY_CORE = Path(r"D:\AI-Deploy\Strata-rdna3\core.py")
HOST = "127.0.0.1"
PORT = 18993
CONTEXT = 262144
SPEC = 4
EFFORT = "xhigh"
ALLOWED_RESERVES = (768, 1024, 2048)
SECRET_ENV = ("STRATA_API_KEY", "STRATA_MONITOR_KEY", "OPENAI_API_KEY")
FIXED_MTP_SHA256 = "D5FC08767463769D84B40B5F6DC0C7A197DE5AA4BA09550F5C5A94A739F267F5"
FIXED_MTP_EXPERT_CACHE_BUDGET = 9213


def load_core():
    spec = importlib.util.spec_from_file_location("strata_deploy_core", DEPLOY_CORE)
    if spec is None or spec.loader is None:
        raise RuntimeError("无法加载独立部署目录的 core.py")
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    for name in ("config", "ENV", "PY", "FRONT", "read_api_key"):
        if not hasattr(core, name):
            raise RuntimeError("部署 core.py 缺少 " + name)
    return core


def default_model_key(core):
    candidates = []
    for folder in core.MODELS.iterdir():
        info_path = folder / "model.json"
        if folder.is_dir() and info_path.is_file():
            try:
                if "swift" in json.loads(info_path.read_text(encoding="utf-8-sig"))["name"].casefold():
                    candidates.append(folder.name)
            except (OSError, ValueError, KeyError, TypeError):
                continue
    if len(candidates) != 1:
        raise RuntimeError("需要在独立部署目录中恰有一个可识别的 Swift 模型")
    return candidates[0]


def existing_strata():
    if os.name != "nt":
        raise RuntimeError("此启动脚本只支持 Windows；无法检查 strata.exe 进程")
    result = subprocess.run(["tasklist.exe", "/FO", "CSV", "/NH"], capture_output=True,
                            text=True, errors="replace", check=True)
    import csv
    return any(row and row[0].casefold() == "strata.exe"
               for row in csv.reader(result.stdout.splitlines()))


def make_config(core, model_key, reserve_mib, engine, fixed_mtp=False):
    cfg = core.config(model_key, ctx=CONTEXT, spec=SPEC, effort=EFFORT)
    if "swift" not in cfg["model_name"].casefold():
        raise RuntimeError("所选部署模型不是 Swift")
    args = list(cfg["args"])
    if "--max-context" not in args or args[args.index("--max-context") + 1] != str(CONTEXT):
        raise RuntimeError("core 配置未提供要求的 262144 上下文")
    if "--spec" not in args or args[args.index("--spec") + 1] != str(SPEC):
        raise RuntimeError("core 配置未提供 spec4")
    if "--vram-reserve-mib" not in args:
        raise RuntimeError("core 配置缺少 --vram-reserve-mib")
    args[args.index("--vram-reserve-mib") + 1] = str(reserve_mib)
    if fixed_mtp:
        for flag, value in (("--expert-cache", str(FIXED_MTP_EXPERT_CACHE_BUDGET)),
                            ("--suffix-draft", "0")):
            if flag in args:
                args[args.index(flag) + 1] = value
            else:
                args.extend((flag, value))
    cfg = dict(cfg)
    cfg["args"] = args
    if engine is not None:
        engine = engine.resolve(strict=True)
        if not engine.is_file():
            raise ValueError("--engine 必须指向现有文件")
        cfg["exe"] = str(engine)
        cfg["cwd"] = str(engine.parent)
    return cfg


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", action="store_true", help="启动隔离的本机 Swift 服务；缺省只做 dry run")
    parser.add_argument("--dry-run", action="store_true", help="显式只显示计划；不读 key、不启动服务")
    parser.add_argument("--fixed-mtp-profile", action="store_true",
                        help="实验配置：要求 --engine 与 --iq3-down，固定 2048 MiB reserve")
    parser.add_argument("--reserve-mib", type=int, choices=ALLOWED_RESERVES, default=2048)
    parser.add_argument("--engine", type=Path, help="显式候选 strata.exe；必须与 --iq3-down 同时使用")
    parser.add_argument("--iq3-down", action="store_true", help="显式设置 STRATA_GFX1100_IQ3_DOWN16=1")
    parser.add_argument("--model-key", help="部署 models 下的 Swift 模型目录名；缺省自动识别唯一 Swift 模型")
    args = parser.parse_args(argv)
    if args.fixed_mtp_profile:
        if args.engine is None or not args.iq3_down:
            parser.error("--fixed-mtp-profile 必须与 --engine PATH 和 --iq3-down 同时使用")
        if args.reserve_mib != 2048:
            parser.error("--fixed-mtp-profile 固定要求 --reserve-mib 2048")
        try:
            engine_path = args.engine.resolve(strict=True)
            digest = hashlib.sha256(engine_path.read_bytes()).hexdigest().upper()
        except OSError as exc:
            parser.error("无法读取候选引擎：" + str(exc))
        if digest != FIXED_MTP_SHA256:
            parser.error("候选引擎 SHA256 与实验固定版本不符；拒绝执行")
        args.engine = engine_path
    if (args.engine is None) != (not args.iq3_down):
        parser.error("--engine PATH 与 --iq3-down 必须同时提供")

    core = load_core()
    model_key = args.model_key or default_model_key(core)
    cfg = make_config(core, model_key, args.reserve_mib, args.engine, args.fixed_mtp_profile)
    env = dict(core.ENV)
    for key in SECRET_ENV:
        env.pop(key, None)
    env.pop("STRATA_GFX1100_IQ3_DOWN16", None)
    env.pop("STRATA_EXP_MODE", None)
    env.pop("STRATA_SPEC_COST", None)
    if args.iq3_down:
        env["STRATA_GFX1100_IQ3_DOWN16"] = "1"

    if not args.serve or args.dry_run:
        fixed_details = ({"experiment": "deployed-vs-iq3-fixed-nosfx",
                          "candidate_sha256": FIXED_MTP_SHA256,
                          "expert_cache_budget": FIXED_MTP_EXPERT_CACHE_BUDGET,
                          "expert_cache_note": "预算值，不代表实际槽数；实际槽数需从 worker.log 核实",
                          "suffix_draft": 0, "STRATA_EXP_MODE": "cleared",
                          "STRATA_SPEC_COST": "cleared"} if args.fixed_mtp_profile else {})
        print(json.dumps({"dry_run": True, "model": cfg["model_name"], "host": HOST, "port": PORT,
                          "reserve_mib": args.reserve_mib, "context": CONTEXT, "spec": SPEC,
                          "reasoning_effort": EFFORT, "engine": cfg["exe"],
                          "iq3_down_opt_in": args.iq3_down, "fixed_mtp_profile": fixed_details,
                          "would_start_service": False},
                         ensure_ascii=False, indent=2))
        return 0

    if existing_strata():
        raise RuntimeError("检测到已有 strata.exe，拒绝启动，未接触现有进程")
    with socket.socket() as sock:
        try:
            sock.bind((HOST, PORT))
        except OSError as exc:
            raise RuntimeError("127.0.0.1:18993 已被占用；拒绝启动") from exc

    api_key = core.read_api_key()
    run_dir = Path(tempfile.gettempdir()) / "strata-swift-resident" / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    for name in ("cache", "pins", "data"):
        (run_dir / name).mkdir()
    cfg["cache_dir"] = str(run_dir / "cache")
    cfg["pin_dir"] = str(run_dir / "pins")
    cfg["log"] = str(run_dir / "worker.log")
    env["STRATA_DATA_DIR"] = str(run_dir / "data")
    env["STRATA_API_KEY"] = api_key
    config_path = run_dir / "config.json"
    config_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    command = [str(core.PY), "-B", "-X", "utf8", "-u", "-m", "serve.server", "--engine", "strata",
               "--config", str(config_path), "--host", HOST, "--port", str(PORT), "--offline", "--parallel", "1"]
    print("启动隔离 Swift 服务：http://127.0.0.1:18993")
    print("配置与日志目录：" + str(run_dir))
    proc = subprocess.Popen(command, cwd=str(core.FRONT), env=env)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        # The child shares this console and receives Ctrl+C too. Ensure it is reaped even
        # if its server wrapper does not handle the console event promptly.
        if proc.poll() is None:
            subprocess.run(["taskkill.exe", "/PID", str(proc.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        return 130


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, KeyError, IndexError) as exc:
        raise SystemExit("拒绝执行：" + str(exc)) from None
