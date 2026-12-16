"""Opt-in serial, isolated calibration of the deployed automatic vs kernel expert transfers."""

import argparse
import copy
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

# The bundled Windows Python runs isolated and does not add the script directory.
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import win_iq_long
import win_swift_ab as swift

if (HERE / "windows_local" / "pcie_policy.py").is_file():
    from windows_local import pcie_policy
else:
    # Deployed layout: core.py and the single shared policy live in the deployment root.
    if str(HERE.parents[1]) not in sys.path:
        sys.path.insert(0, str(HERE.parents[1]))
    import pcie_policy

ORDER = (("auto", "kernel"), ("kernel", "auto"), ("auto", "kernel"))


def _build_env(core):
    allowed = {
        "PATH",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "PATHEXT",
        "PROGRAMDATA",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "TEMP",
        "TMP",
        "USERPROFILE",
        "APPDATA",
        "LOCALAPPDATA",
        "NUMBER_OF_PROCESSORS",
        "HIP_PATH",
        "ROCM_PATH",
        "PYTHONUTF8",
        "STRATA_GGUF_PY",
    }
    return {k: str(v) for k, v in core.ENV.items() if k.upper() in allowed and v is not None}


def _is_launcher(pid, root):
    """The waiting GUI stub has the same basename as the engine under bin/."""
    import ctypes
    from ctypes import wintypes

    try:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = wintypes.HANDLE
        handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            buf = ctypes.create_unicode_buffer(32768)
            size = wintypes.DWORD(len(buf))
            if not kernel.QueryFullProcessImageNameW(wintypes.HANDLE(handle), 0, buf, ctypes.byref(size)):
                return False
            return Path(buf.value).samefile(root / "Strata.exe")
        finally:
            kernel.CloseHandle(wintypes.HANDLE(handle))
    except (OSError, ValueError, AttributeError):
        return False


def engine_pids(root):
    return {pid for pid in swift.strata_pids() if not _is_launcher(pid, root)}


def _stop_test(proc):
    if proc.poll() is None:
        subprocess.run(
            [
                str(Path(os.environ["SystemRoot"]) / "System32/taskkill.exe"),
                "/PID",
                str(proc.pid),
                "/T",
                "/F",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )


def _yield_to_manager(proc, done):
    # Only stop the isolated process tree we started. Never touch the user's service.
    while not done.wait(1):
        if proc.poll() is not None:
            return
        try:
            with socket.create_connection(("127.0.0.1", 18993), timeout=0.25):
                pass
        except OSError:
            continue
        print("本地服务已启动，正在停止本次校准。", file=sys.stderr, flush=True)
        _stop_test(proc)
        return


@contextmanager
def _service(core, args, arm, base_cfg, base_env, rnd):
    if engine_pids(args.deploy):
        raise RuntimeError("发现已有 strata.exe 进程，停止以保证隔离")
    logs = args.deploy / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix=f"{arm}-r{rnd}-", dir=str(logs)))
    for name in ("cache", "pins", "data"):
        (root / name).mkdir()
    cfg = copy.deepcopy(base_cfg)
    if arm == "kernel":
        cfg["args"] += ["--pcie-mode", "kernel"]
    cfg.update(
        cache_dir=str(root / "cache"),
        pin_dir=str(root / "pins"),
        data_dir=str(root / "data"),
        log=str(root / "worker.log"),
    )
    cfg["env"] = {
        str(k): str(v)
        for k, v in (cfg.get("env") or {}).items()
        if v is not None and not str(k).upper().endswith(("_KEY", "_TOKEN"))
    }
    config_path = root / "config.json"
    config_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    env = dict(base_env)
    env.update(cfg["env"])
    env["STRATA_DATA_DIR"] = cfg["data_dir"]
    old_path = next((v for k, v in env.items() if k.upper() == "PATH"), "")
    for key in [k for k in env if k.upper() == "PATH"]:
        env.pop(key, None)
    dirs = [Path(core.PY).parent, Path(core.ROC) / "bin", Path(core.ROC) / "lib", Path(cfg["exe"]).parent]
    env["PATH"] = os.pathsep.join([*(str(x) for x in dirs), old_path])
    port = swift.free_loopback_port()
    base = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    cmd = [
        str(core.PY),
        "-B",
        "-X",
        "utf8",
        "-u",
        "-m",
        "serve.server",
        "--engine",
        "strata",
        "--config",
        str(config_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--offline",
        "--no-api-key",
        "--parallel",
        "1",
    ]
    if engine_pids(args.deploy):
        raise RuntimeError("检测到其他服务启动，中止")
    print(f"{rnd}/3 {arm}: {root}", flush=True)
    frontend_log = (root / "frontend.log").open("wb", buffering=0)
    proc = monitor = None
    done = threading.Event()
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(core.FRONT),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=frontend_log,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if port != 18993:
            task = threading.Thread(target=_yield_to_manager, args=(proc, done), daemon=True)
            task.start()
            monitor = task
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"{arm} 服务崩溃，详情见 {root / 'frontend.log'}")
            try:
                if swift.request_json(opener, base + "/v1/status", timeout=3).get("loaded"):
                    break
            except (OSError, ValueError, urllib.error.URLError):
                pass
            time.sleep(0.5)
        else:
            raise RuntimeError(f"{arm} 服务未能加载")
        model = swift.request_json(opener, base + "/v1/models")["data"][0]["id"]
        yield opener, base, model, root / "worker.log"
    finally:
        done.set()
        if monitor is not None:
            monitor.join(timeout=2)
        if proc is not None:
            _stop_test(proc)
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("测试服务未能退出") from exc
        frontend_log.close()
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and engine_pids(args.deploy):
            time.sleep(0.25)
        if engine_pids(args.deploy):
            raise RuntimeError("检测到残留服务，停止测试")


def _validate(rec):
    if rec.get("finish") != "stop" or rec.get("sse_done") is not True:
        raise RuntimeError(f"响应未完整结束: finish={rec.get('finish')!r} sse_done={rec.get('sse_done')!r}")
    usage, timings = rec.get("usage"), rec.get("timings")
    if not isinstance(usage, dict) or not isinstance(timings, dict):
        raise RuntimeError("响应缺少 usage/timings")  # noqa: TRY004 - invalid response from the running server
    if any(k not in usage for k in ("prompt_tokens", "completion_tokens")) or any(
        k not in timings for k in ("prompt_n", "predicted_n", "cache_n", "prompt_ms", "predicted_ms")
    ):
        raise RuntimeError("usage/timings 字段不完整")
    if timings["prompt_n"] != usage["prompt_tokens"] or timings["predicted_n"] != usage["completion_tokens"]:
        raise RuntimeError("usage 与 timings 计数不一致")
    if usage.get("total_tokens") != usage["prompt_tokens"] + usage["completion_tokens"]:
        raise RuntimeError("响应总数不一致")
    if timings["cache_n"] != 0 or (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0):
        raise RuntimeError(f"cache_n 非 0: {timings['cache_n']}")
    if any(k not in rec for k in ("answer_sha256", "reasoning_sha256")):
        raise RuntimeError("响应缺少摘要")


def _check_worker_log(logpath, arm, expected):
    text = Path(logpath).read_text(encoding="utf-8", errors="replace")
    if "#879" in text or "non-finite" in text.lower():
        raise RuntimeError("worker.log 出现 #879 或 non-finite")
    commands = re.findall(r"engine started: (.*)", text)
    if len(commands) != 1 or commands[0] != expected:
        raise RuntimeError(f"{arm} 引擎启动参数不匹配或服务重启")
    slots = swift.parse_worker_metrics(Path(logpath))["expert_cache_slots"]
    if slots is None:
        raise RuntimeError("worker.log 缺少 expert_cache_slots")
    return slots


def _row(arm, rnd, task, seed, psha, rec, recall):
    usage, timings = rec["usage"], rec["timings"]
    return {
        "arm": arm,
        "round": rnd,
        "task": task,
        "seed": seed,
        "prompt_sha256": psha,
        "answer_sha256": rec["answer_sha256"],
        "reasoning_sha256": rec["reasoning_sha256"],
        "input_tokens": usage["prompt_tokens"],
        "output_tokens": usage["completion_tokens"],
        "prompt_ms": timings["prompt_ms"],
        "predicted_ms": timings["predicted_ms"],
        "valid": True,
        "recall": recall,
    }


def _run_arm(core, args, arm, cfg, base_env, rnd, short_prompt, short_sha):
    with _service(core, args, arm, cfg, base_env, rnd) as (opener, base, model, logpath):
        warm = swift.stream_completion(opener, base, model, 7, swift.WARMUP, max_tokens=2048)
        if warm.get("finish") != "stop" or warm.get("sse_done") is not True:
            raise RuntimeError("热身未完整结束")
        srec = swift.stream_completion(opener, base, model, 42002, short_prompt, max_tokens=8192)
        _validate(srec)
        srow = _row(arm, rnd, "short", 42002, short_sha, srec, None)
        lrec = win_iq_long.run_long(opener, base, model, 42003, max_tokens=2048, context=args.ctx)
        lsha, recall, count_in = lrec["prompt_sha256"], lrec["recall"], lrec["count_tokens_input_tokens"]
        _validate(lrec)
        if type(recall) is not int or recall != 3:
            raise RuntimeError(f"长任务 recall 异常: {recall!r}")
        if count_in != lrec["usage"]["prompt_tokens"]:
            raise RuntimeError("长任务输入 token 核对失败")
        if not isinstance(lsha, str) or not lsha:
            raise RuntimeError("长任务缺少 prompt_sha256")
        lrow = _row(arm, rnd, "long", 42003, lsha, lrec, recall)
        expected = cfg["exe"] + " --serve " + " ".join(cfg["args"])
        slots = _check_worker_log(logpath, arm, expected + (" --pcie-mode kernel" if arm == "kernel" else ""))
    return [srow, lrow], slots


def _print_plan(args):
    print("DRY-RUN: 未传 --run，仅打印方案；不读取部署目录，不启动服务。")
    print(f"deploy={args.deploy} model_key={args.model_key} ctx={args.ctx}")
    print("三轮串行顺序: AB BA AB；A=auto 保留原命令行，B=kernel 仅追加 ['--pcie-mode','kernel']")
    print(
        "每次独立服务与 deploy/logs 下独立临时目录；warm 后运行 short(round=2,seed=42002) 与 long(seed=42003)"
    )
    print(
        "校验: finish=stop/sse_done/usage=timings/cache_n=0/long recall=3与输入token/worker.log参数及metrics"
    )
    print("完成后复核配置指纹，交 pcie_policy.record 原子判定；仅保存脱敏 rows")


def main(argv=None):
    parser = argparse.ArgumentParser(
        allow_abbrev=False, description="Windows HIP Strata expert 传输自动校准（离线）"
    )
    parser.add_argument("--deploy", type=Path, required=True)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--ctx", type=int, choices=(65536, 131072, 262144), default=262144)
    parser.add_argument("--run", action="store_true")
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if any(a == "--pcie-mode" or a.startswith("--pcie-mode=") for a in raw_argv):
        parser.error("禁止显式传入 --pcie-mode")
    args = parser.parse_args(raw_argv)
    if not args.run:
        _print_plan(args)
        return 0
    if os.name != "nt":
        raise RuntimeError("仅支持在 Windows 上执行校准")
    for var in ("STRATA_LOCAL_XL_PCIE_KERNEL", "STRATA_LOCAL_AUTO_PCIE"):
        if os.environ.get(var, "").strip() == "1":
            raise RuntimeError(f"拒绝运行：环境变量 {var}=1")
    if swift.existing_strata():
        raise RuntimeError("发现已有 strata.exe 进程，拒绝运行")
    args.deploy = args.deploy.resolve()
    core = swift.load_core(args.deploy / "core.py")
    cfg = core.config(args.model_key, args.ctx, 4, "xhigh")
    fingerprint = pcie_policy.fingerprint(cfg)
    short_prompt = swift.workload_prompt_for_round(2)
    short_sha = hashlib.sha256(short_prompt.encode("utf-8")).hexdigest()
    # A failed or interrupted recalibration must not leave an old positive result active.
    pcie_policy.cache_path(args.deploy, fingerprint).unlink(missing_ok=True)
    base_env = _build_env(core)
    rows, ref_slots = [], None
    for rnd, arms in enumerate(ORDER, 1):
        for arm in arms:
            arm_rows, slots = _run_arm(core, args, arm, cfg, base_env, rnd, short_prompt, short_sha)
            if ref_slots is None:
                ref_slots = slots
            elif slots != ref_slots:
                raise RuntimeError(f"expert_cache_slots 不一致: {ref_slots} != {slots} ({arm}, round {rnd})")
            rows.extend(arm_rows)
    if pcie_policy.fingerprint(core.config(args.model_key, args.ctx, 4, "xhigh")) != fingerprint:
        raise RuntimeError("校准期间配置指纹发生变化，拒绝落盘")
    mode, reason = pcie_policy.record(args.deploy, cfg, rows)
    print(f"mode={mode} reason={reason}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        raise SystemExit(1)
