#!/usr/bin/env python3
"""Isolated opt-in IQ down-type probe and experimental launcher."""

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


DEPLOY_CORE = Path(r"D:\AI-Deploy\Strata-rdna3\core.py")
ENGINE = Path(r"D:\AI-Build\independent\Strata-rdna3-iq-auto\strata.exe")
ENGINE_SHA256 = "6FDEBA866DD82F091373B72590693682BA8254D1868A57C6F33DE30FB6BD6C63"
HOST, PORT = "127.0.0.1", 18993
CONTEXT, SPEC, EFFORT = 262144, 4, "xhigh"
SECRET_ENV = ("STRATA_API_KEY", "STRATA_MONITOR_KEY", "OPENAI_API_KEY")
DOWN_TYPES = (16, 17, 18, 21, 22)
EXPECTED_ARCH = "qwen4exp_q4_lite"
EXPECTED_GGUF_ARCH = "qwen4exp"
APPROVED_MODELS = {
    "GSQ": "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-PLE-Q8_0",
    "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-Q8_0": "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-Q8_0",
}


def load_core():
    helper_path = Path(__file__).with_name("win_swift_ab.py")
    spec = importlib.util.spec_from_file_location("iq_auto_win_swift_ab", helper_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("无法加载 win_swift_ab.load_core")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper.load_core()


def valid_model_keys(core):
    result = []
    for folder in core.MODELS.iterdir():
        if folder.is_dir() and not folder.is_symlink() and (folder / "model.json").is_file():
            result.append(folder.name)
    return sorted(result, key=str.casefold)


def inspect_pack(core, model_key):
    cfg = core.config(model_key, ctx=CONTEXT, spec=SPEC, effort=EFFORT)
    args = list(cfg["args"])
    models_root = Path(core.MODELS).resolve(strict=True)
    model_dir = (models_root / model_key).resolve(strict=True)
    if model_dir.parent != models_root or not model_dir.is_dir():
        raise ValueError("model-key 必须是 models 下的单层模型目录")
    if cfg.get("arch") != EXPECTED_ARCH:
        raise RuntimeError(f"只接受 {EXPECTED_ARCH} 配置架构")
    paths = {}
    for flag in ("--pack", "--native"):
        if flag not in args or args.index(flag) + 1 >= len(args):
            raise RuntimeError(f"core.config 未返回有效的 {flag} 路径")
        paths[flag] = Path(args[args.index(flag) + 1]).resolve(strict=True)
        if model_dir not in paths[flag].parents:
            raise ValueError(f"core.config 的 {flag} 必须位于所选模型目录内")
    pack, native = paths["--pack"], paths["--native"]
    if not pack.is_dir() or not native.is_file():
        raise RuntimeError("core.config 的 --pack/--native 类型无效")
    table = pack / "native_experts.txt"
    gguf_arch = read_gguf_architecture(native)
    if gguf_arch != EXPECTED_GGUF_ARCH:
        raise RuntimeError(f"GGUF 架构必须为 {EXPECTED_GGUF_ARCH}")
    counts = {str(kind): 0 for kind in DOWN_TYPES}
    if not table.is_file():
        return {"path": str(table), "found": False, "valid_40_layers": False,
                "reason": "native_experts.txt missing", "down_type_layers": counts,
                "gguf_architecture": gguf_arch, "configured_architecture": cfg["arch"]}
    if pack not in table.resolve(strict=True).parents:
        raise ValueError("native_experts.txt 必须位于所选 pack 目录内")
    rows, error = {}, None
    for line_no, line in enumerate(table.read_text(encoding="utf-8-sig").splitlines(), 1):
        cols = line.split()
        if not cols or cols[0].startswith("#"):
            continue
        try:
            layer = int(cols[0], 10)
            kind = int(cols[2], 10)
        except (ValueError, IndexError):
            error = f"malformed row {line_no}"
            break
        if layer in rows:
            error = f"duplicate layer {layer}"
            break
        rows[layer] = kind
    if error is None and set(rows) != set(range(40)):
        error = f"expected layers 0..39 exactly once; found {len(rows)} rows"
    if error is None:
        for kind in rows.values():
            if str(kind) in counts:
                counts[str(kind)] += 1
    return {"path": str(table), "found": True, "valid_40_layers": error is None,
            "reason": error, "down_type_layers": counts,
            "gguf_architecture": gguf_arch, "configured_architecture": cfg["arch"]}


def read_gguf_architecture(path):
    """Read only GGUF metadata through general.architecture; tensor data is untouched."""
    with Path(path).open("rb") as stream:
        def read_exact(size):
            data = stream.read(size)
            if len(data) != size:
                raise RuntimeError("GGUF metadata is truncated")
            return data

        def read_u32():
            return int.from_bytes(read_exact(4), "little")

        def read_u64():
            return int.from_bytes(read_exact(8), "little")

        if read_exact(4) != b"GGUF":
            raise RuntimeError("core.config 的 --native 不是 GGUF")
        version = read_u32()
        if version not in (2, 3):
            raise RuntimeError("不支持此 GGUF 版本的只读架构探测")
        read_u64()  # tensor count
        metadata_count = read_u64()
        if metadata_count > 1_000_000:
            raise RuntimeError("GGUF metadata 项过多")

        def read_string():
            size = read_u64()
            if size > 1024 * 1024:
                raise RuntimeError("GGUF metadata 字段过长")
            return read_exact(size).decode("utf-8")

        widths = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4,
                  7: 1, 10: 8, 11: 8, 12: 8}

        def skip_value(kind):
            if kind == 8:
                read_string()
            elif kind == 9:
                element_kind = read_u32()
                count = read_u64()
                if count > 10_000_000:
                    raise RuntimeError("GGUF metadata array 过长")
                for _ in range(count):
                    skip_value(element_kind)
            elif kind in widths:
                stream.seek(widths[kind], 1)
            else:
                raise RuntimeError(f"未知 GGUF metadata 类型 {kind}")

        for _ in range(metadata_count):
            key = read_string()
            kind = read_u32()
            if key == "general.architecture" and kind == 8:
                return read_string()
            skip_value(kind)
    raise RuntimeError("GGUF 缺少 general.architecture")


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest().upper()


def validate_engine():
    if ENGINE_SHA256 == "PENDING" or len(ENGINE_SHA256) != 64:
        raise RuntimeError("候选引擎 SHA256 尚未验收；拒绝启动")
    path = ENGINE.resolve(strict=True)
    if not path.is_file() or sha256_file(path) != ENGINE_SHA256.upper():
        raise RuntimeError("候选引擎 SHA256 不匹配；拒绝启动")
    return path


def pe_machine(path):
    """Return the PE machine code without loading or executing the image."""
    with Path(path).open("rb") as stream:
        if stream.read(2) != b"MZ":
            raise RuntimeError("引擎不是有效的 Windows PE 文件")
        stream.seek(0x3C)
        offset = int.from_bytes(stream.read(4), "little")
        stream.seek(offset)
        if stream.read(4) != b"PE\0\0":
            raise RuntimeError("引擎 PE 标头无效")
        return int.from_bytes(stream.read(2), "little")


def contains_arch_marker(path, arch):
    marker = arch.encode("ascii")
    overlap = len(marker) - 1
    tail = b""
    with Path(path).open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                return False
            data = tail + block
            if marker in data:
                return True
            tail = data[-overlap:]


def make_config(core, model_key, candidate, workdir):
    cfg = dict(core.config(model_key, ctx=CONTEXT, spec=SPEC, effort=EFFORT))
    cfg["args"] = list(cfg["args"])
    # Preserve established profiles. All other models retain core's automatic budgets.
    fixed = model_key in APPROVED_MODELS and cfg.get("model_name") == APPROVED_MODELS[model_key]
    if fixed:
        for flag, val in (("--expert-cache", "10240" if model_key == "GSQ" else "9213"),
                          ("--suffix-draft", "0")):
            if flag in cfg["args"]:
                cfg["args"][cfg["args"].index(flag) + 1] = val
            else:
                cfg["args"].extend((flag, val))
    if candidate:
        cfg["exe"], cfg["cwd"] = str(ENGINE), str(ENGINE.parent)
    cfg["cache_dir"], cfg["pin_dir"] = str(workdir / "cache"), str(workdir / "pins")
    cfg["log"] = str(workdir / "worker.log")
    return cfg


def clean_environment(core, candidate):
    env = dict(core.ENV)
    for key in SECRET_ENV + ("STRATA_EXP_MODE", "STRATA_SPEC_COST", "STRATA_GFX1100_IQ_AUTO",
                             "STRATA_GFX1100_IQ3_DOWN16", "STRATA_GFX1100_GSQ_DOWN16",
                             "STRATA_GFX1100_KV_FAST", "STRATA_KV_GROW_INIT"):
        env.pop(key, None)
    if candidate:
        env["STRATA_GFX1100_IQ_AUTO"] = "1"
    return env


def load_api_key(core):
    """Extract the established key reader and invoke it only on the serving path."""
    tree = ast.parse(DEPLOY_CORE.read_text(encoding="utf-8-sig"), filename=str(DEPLOY_CORE))
    reader = next((node for node in tree.body if isinstance(node, ast.FunctionDef)
                   and node.name == "read_api_key"), None)
    if reader is None:
        raise RuntimeError("部署 core.py 缺少既有 read_api_key 鉴权函数")
    import re
    scope = {"Path": Path, "re": re, "ROOT": core.ROOT}
    exec(compile(ast.Module(body=[reader], type_ignores=[]), str(DEPLOY_CORE), "exec"), scope)
    return scope["read_api_key"]()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--list", action="store_true", help="列出部署模型目录 key")
    p.add_argument("--model-key", help="models 下的精确目录名")
    p.add_argument("--dry-run", action="store_true", help="只输出探测与启动计划")
    p.add_argument("--kv-fast", action="store_true", help="候选引擎实验性 KV fast 开关；默认关闭")
    p.add_argument("--experimental-opt-in", action="store_true",
                   help="明确允许启动未验收的第三方模型实验")
    p.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    interactive = argv is None and len(sys.argv) == 1 or argv == []
    a = p.parse_args(argv)
    core = load_core()
    keys = valid_model_keys(core)
    if a.list:
        print("\n".join(keys))
        return 0
    if a.model_key and not a.dry_run:
        a.serve = True
    if not a.model_key:
        if a.dry_run or a.serve:
            p.error("--dry-run/启动时必须明确提供 --model-key")
        print("可用模型 key：")
        for i, key in enumerate(keys, 1):
            print(f"{i}. {key}")
        choice = input("选择编号（留空退出）：").strip()
        if not choice.isdigit() or not 1 <= int(choice) <= len(keys):
            print("未选择有效模型；退出。")
            return 2
        a.model_key = keys[int(choice) - 1]
        a.serve = True
    if a.model_key not in keys:
        p.error("model-key 不是 models 下的合法目录 key")
    cfg0 = core.config(a.model_key, ctx=CONTEXT, spec=SPEC, effort=EFFORT)
    probe = inspect_pack(core, a.model_key)
    hits = probe["down_type_layers"]
    candidate = any(int(v) for v in hits.values())
    established = a.model_key in APPROVED_MODELS and cfg0.get("model_name") == APPROVED_MODELS[a.model_key]
    if a.serve and not established and not a.experimental_opt_in:
        if interactive and input("此第三方模型未验收。输入 EXPERIMENT 明确 opt-in：").strip() == "EXPERIMENT":
            a.experimental_opt_in = True
        else:
            raise RuntimeError("第三方未验收模型启动须额外指定 --experimental-opt-in")
    if not candidate:
        reason = probe.get("reason") or "no matching down type 16/17/18/21/22"
        print(f"无候选命中（{reason}）；回退原部署配置及引擎。", file=sys.stderr)
    workdir = Path(tempfile.gettempdir()) / "strata-iq-auto-dry"
    cfg = make_config(core, a.model_key, candidate, workdir)
    env_plan = clean_environment(core, candidate)
    if candidate and a.kv_fast:
        env_plan["STRATA_GFX1100_KV_FAST"] = "1"
    plan_engine = Path(cfg["exe"])
    dll_dirs = [Path(core.PY).parent, Path(core.ROC) / "bin", Path(core.ROC) / "lib",
                plan_engine.parent]
    if a.dry_run or not a.serve:
        engine_sha256 = ENGINE_SHA256 if candidate else sha256_file(cfg["exe"])
        print(json.dumps({"dry_run": True, "model_key": a.model_key, "model": cfg["model_name"],
                          "probe": probe, "candidate_enabled": candidate,
                          "fallback": not candidate, "engine": cfg["exe"],
                          "engine_sha256": engine_sha256,
                          "environment": {key: env_plan.get(key, "cleared") for key in
                                          ("STRATA_GFX1100_IQ_AUTO", "STRATA_GFX1100_KV_FAST",
                                           "STRATA_KV_GROW_INIT", "STRATA_GFX1100_IQ3_DOWN16",
                                           "STRATA_GFX1100_GSQ_DOWN16", "STRATA_EXP_MODE",
                                           "STRATA_SPEC_COST")},
                          "arena_pin_gib": (cfg.get("env") or {}).get("STRATA_ARENA_PIN_GIB"),
                          "dll_search_path_prefix": [str(path) for path in dll_dirs],
                          "args": cfg["args"], "would_start_service": False},
                         ensure_ascii=False, indent=2))
        return 0
    if candidate:
        engine = validate_engine()
        deployed_engine = Path(cfg0["exe"]).resolve(strict=True)
        arch = probe["gguf_architecture"]
        if (pe_machine(engine) != pe_machine(deployed_engine) or
                not contains_arch_marker(engine, arch) or not contains_arch_marker(deployed_engine, arch)):
            raise RuntimeError("候选引擎与部署引擎的 PE/模型架构不匹配；拒绝启动")
        cfg["exe"], cfg["cwd"] = str(engine), str(engine.parent)
    helper = importlib.util.spec_from_file_location("iq_auto_win_swift_ab", Path(__file__).with_name("win_swift_ab.py"))
    mod = importlib.util.module_from_spec(helper); helper.loader.exec_module(mod)
    if mod.strata_pids():
        raise RuntimeError("检测到已有 strata.exe，拒绝启动")
    with socket.socket() as sock:
        sock.bind((HOST, PORT))
    api_key = load_api_key(core)
    run_dir = Path(tempfile.gettempdir()) / "strata-iq-auto" / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    for sub in ("cache", "pins", "data"):
        (run_dir / sub).mkdir()
    cfg = make_config(core, a.model_key, candidate, run_dir)
    env = clean_environment(core, candidate)
    if candidate and a.kv_fast:
        env["STRATA_GFX1100_KV_FAST"] = "1"
    env["STRATA_DATA_DIR"], env["STRATA_API_KEY"] = str(run_dir / "data"), api_key
    env["PATH"] = os.pathsep.join([*(str(path) for path in dll_dirs), env.get("PATH", "")])
    config_path = run_dir / "config.json"
    config_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    command = [str(core.PY), "-B", "-X", "utf8", "-u", "-m", "serve.server", "--engine", "strata",
               "--config", str(config_path), "--host", HOST, "--port", str(PORT), "--offline", "--parallel", "1"]
    print(f"启动模型：{cfg['model_name']}")
    print(f"服务地址：http://{HOST}:{PORT}")
    print(f"运行日志：{cfg['log']}")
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
