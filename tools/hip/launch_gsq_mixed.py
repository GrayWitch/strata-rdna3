#!/usr/bin/env python3
"""Opt-in isolated launcher for the fixed GSQ mixed-down experiment."""

import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import types


DEPLOY_CORE = Path(r"D:\AI-Deploy\Strata-rdna3\core.py")
ENGINE = Path(r"D:\AI-Build\independent\Strata-rdna3-gsq-mixed\strata.exe")
ENGINE_SHA256 = "72C9EDED382EC40CF2928F4F96C9BCA6C1CD17A1E557F851AA881D42BBD05E5D"
MODEL_KEY = "GSQ"
MODEL_NAME = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-PLE-Q8_0"
HOST = "127.0.0.1"
PORT = 18993
CONTEXT = 262144
SPEC = 4
EFFORT = "xhigh"
RESERVE_MIB = 2048
EXPERT_CACHE = 10240
SECRET_ENV = ("STRATA_API_KEY", "STRATA_MONITOR_KEY", "OPENAI_API_KEY")


def load_core(path=DEPLOY_CORE):
    """Load only deploy/core.py configuration and key-reader definitions."""
    names = {"ROOT", "MODELS", "FRONT", "ROC", "PY", "ENV"}
    tree = ast.parse(Path(path).read_text(encoding="utf-8-sig"), filename=str(path))
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id in names for target in node.targets):
            nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in ("config", "read_api_key"):
            nodes.append(node)
    found = {target.id for node in nodes if isinstance(node, ast.Assign)
             for target in node.targets if isinstance(target, ast.Name)}
    functions = {node.name for node in nodes if isinstance(node, ast.FunctionDef)}
    if not names.issubset(found) or not {"config", "read_api_key"}.issubset(functions):
        raise RuntimeError("core.py 缺少预期配置定义")
    module = types.SimpleNamespace(Path=Path, os=os, sys=sys, json=json,
                                   re=__import__("re"), __file__=str(path))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), vars(module))
    return module


def _swift_existing_strata():
    """Reuse the process guard without importing deploy core or reading credentials."""
    helper_path = Path(__file__).with_name("launch_swift_resident.py")
    spec = importlib.util.spec_from_file_location("strata_swift_process_guard", helper_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("无法加载 strata.exe 进程检查辅助函数")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper.existing_strata


existing_strata = _swift_existing_strata()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def make_config(core):
    cfg = core.config(MODEL_KEY, ctx=CONTEXT, spec=SPEC, effort=EFFORT)
    if cfg.get("model_name") != MODEL_NAME:
        raise RuntimeError("部署配置模型名称与唯一允许的 GSQ 精确名称不符")
    cfg = dict(cfg)
    args = list(cfg["args"])
    for flag, value in (("--max-context", str(CONTEXT)), ("--spec", str(SPEC)),
                        ("--vram-reserve-mib", str(RESERVE_MIB)),
                        ("--expert-cache", str(EXPERT_CACHE)), ("--suffix-draft", "0")):
        if flag in args:
            args[args.index(flag) + 1] = value
        else:
            args.extend((flag, value))
    cfg["args"] = args
    cfg["exe"] = str(ENGINE)
    cfg["cwd"] = str(ENGINE.parent)
    return cfg


def clean_environment(core):
    env = dict(core.ENV)
    for name in (*SECRET_ENV, "STRATA_EXP_MODE", "STRATA_SPEC_COST",
                 "STRATA_GFX1100_GSQ_DOWN16", "STRATA_GFX1100_IQ3_DOWN16"):
        env.pop(name, None)
    env["STRATA_GFX1100_GSQ_DOWN16"] = "1"
    env["STRATA_GFX1100_IQ3_DOWN16"] = "1"
    return env


def validate_engine(engine_path=None, expected_sha256=None):
    engine_path = ENGINE if engine_path is None else engine_path
    expected_sha256 = ENGINE_SHA256 if expected_sha256 is None else expected_sha256
    if expected_sha256 == "PENDING" or len(expected_sha256) != 64:
        raise RuntimeError("候选引擎 SHA256 尚未验收；拒绝启动")
    try:
        engine = Path(engine_path).resolve(strict=True)
        actual = sha256_file(engine)
    except OSError as exc:
        raise RuntimeError("无法验证固定候选引擎") from exc
    if not engine.is_file() or actual != expected_sha256.upper():
        raise RuntimeError("候选引擎 SHA256 与实验固定版本不符；拒绝启动")
    return engine


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--serve", action="store_true", help="启动隔离的本机 GSQ 服务")
    action.add_argument("--dry-run", action="store_true", help="显示计划；不读 key、不启动服务")
    args = parser.parse_args(argv)

    core = load_core()
    cfg = make_config(core)
    env = clean_environment(core)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "model": cfg["model_name"], "engine": str(ENGINE),
                          "engine_sha256": ENGINE_SHA256, "host": HOST, "port": PORT,
                          "context": CONTEXT, "spec": SPEC, "reasoning_effort": EFFORT,
                          "reserve_mib": RESERVE_MIB, "expert_cache": EXPERT_CACHE,
                          "suffix_draft": 0, "environment": {
                              "STRATA_GFX1100_GSQ_DOWN16": "1",
                              "STRATA_GFX1100_IQ3_DOWN16": "1",
                              "STRATA_EXP_MODE": "cleared", "STRATA_SPEC_COST": "cleared"},
                          "would_start_service": False}, ensure_ascii=False, indent=2))
        return 0

    engine = validate_engine()
    if existing_strata():
        raise RuntimeError("检测到已有 strata.exe，拒绝启动，未接触现有进程")
    with socket.socket() as sock:
        try:
            sock.bind((HOST, PORT))
        except OSError as exc:
            raise RuntimeError("127.0.0.1:18993 已被占用；拒绝启动") from exc

    api_key = core.read_api_key()
    run_dir = Path(tempfile.gettempdir()) / "strata-gsq-mixed" / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    for name in ("cache", "pins", "data"):
        (run_dir / name).mkdir()
    cfg["cache_dir"] = str(run_dir / "cache")
    cfg["pin_dir"] = str(run_dir / "pins")
    cfg["log"] = str(run_dir / "worker.log")
    cfg["env"] = {"STRATA_ARENA_PIN_GIB": "8"}
    env["STRATA_DATA_DIR"] = str(run_dir / "data")
    env["STRATA_API_KEY"] = api_key
    dll_dirs = [Path(core.PY).parent, Path(core.ROC) / "bin", Path(core.ROC) / "lib", engine.parent]
    env["PATH"] = os.pathsep.join([*(str(path) for path in dll_dirs), env.get("PATH", "")])
    config_path = run_dir / "config.json"
    config_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    command = [str(core.PY), "-B", "-X", "utf8", "-u", "-m", "serve.server", "--engine", "strata",
               "--config", str(config_path), "--host", HOST, "--port", str(PORT), "--offline",
               "--parallel", "1"]
    print("启动隔离 GSQ 服务：http://127.0.0.1:18993")
    print("配置与日志目录：" + str(run_dir))
    proc = subprocess.Popen(command, cwd=str(core.FRONT), env=env)
    try:
        return proc.wait()
    except KeyboardInterrupt:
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
