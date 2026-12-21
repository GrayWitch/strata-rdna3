"""Fast, guarded per-model hardware probe for Strata RDNA3 Web Hub.

Tests context tiers in descending order (512K -> 256K -> 128K -> 64K) under
strict commit-memory and VRAM safety guards, measures real resident slots,
zero-doorbell status, and short-prompt generation throughput, and persists
recommendations to state/model-probe.json.
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

TIERS: list[tuple[str, int]] = [
    ("512K", 524288),
    ("256K", 262144),
    ("128K", 131072),
    ("64K", 65536),
]

MIN_PRE_COMMIT_GIB = 10.0
ABORT_COMMIT_GIB = 2.5
SAFE_MIN_COMMIT_GIB = 4.0
SAFE_MIN_VRAM_MIB = 1024
SAFE_MIN_TG_TPS = 100.0
PROBE_PORT = 18997
LOAD_TIMEOUT_S = 95.0
PROMPT_LINES = 160  # ~4K tokens: fast (~1s prefill) yet realistic


def probe_file(root: Path) -> Path:
    return root / "state" / "model-probe.json"


def load_all(root: Path) -> dict[str, Any]:
    path = probe_file(root)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def save_entry(root: Path, model_key: str, entry: dict[str, Any]) -> None:
    path = probe_file(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = load_all(root)
    data[model_key] = entry
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _mem_gib() -> tuple[float, float, float, float]:
    """Return (phys_avail, phys_total, commit_avail, commit_total) in GiB."""
    if os.name != "nt":
        return (0.0, 0.0, 0.0, 0.0)

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    g = 1024.0**3
    return (m.ullAvailPhys / g, m.ullTotalPhys / g, m.ullAvailPageFile / g, m.ullTotalPageFile / g)


def _build_probe_prompt() -> str:
    body = "\n".join(
        f"Log {i:03d}: worker={i % 13:02d} code={(i * 7919) % 99991:05d} status=OK"
        for i in range(PROMPT_LINES)
    )
    return body + "\n\n请用Python写一个二分查找函数，并一句话说明时间复杂度。"


def _chat(base: str, api_key: str, model_name: str, prompt: str, max_tokens: int) -> dict[str, Any]:
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "reasoning_effort": "xhigh",
        "seed": 42,
        "temperature": 0.0,
        "top_p": 1.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    usage: dict[str, Any] = {}
    times: dict[str, Any] = {}
    with opener.open(req, timeout=180) as resp:
        for line in resp:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                break
            obj = json.loads(raw)
            if obj.get("error"):
                raise RuntimeError(str(obj["error"]))
            usage = obj.get("usage") or usage
            times = obj.get("timings") or times
    n_in = int(usage.get("prompt_tokens") or 0)
    n_out = int(usage.get("completion_tokens") or 0)
    pp_ms = float(times.get("prompt_ms") or 0.0)
    tg_ms = float(times.get("predicted_ms") or 0.0)
    return {
        "in_tok": n_in,
        "out_tok": n_out,
        "pp_tps": round(n_in / (pp_ms / 1000.0), 1) if pp_ms > 0 else 0.0,
        "tg_tps": round(n_out / (tg_ms / 1000.0), 1) if tg_ms > 0 else 0.0,
    }


def _kill_proc(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=8)
    except Exception:
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
            else:
                proc.kill()
        except Exception:
            pass


def _wait_no_strata(timeout_s: float = 15.0) -> None:
    if os.name != "nt":
        return
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            out = subprocess.check_output(
                ["tasklist", "/FI", "IMAGENAME eq strata.exe"],
                text=True,
                errors="ignore",
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            if "strata.exe" not in out.lower():
                return
        except Exception:
            return
        time.sleep(0.4)


def _probe_tier(
    core: Any,
    model_key: str,
    label: str,
    ctx: int,
    work_dir: Path,
    cancel_event: threading.Event,
    on_proc: Callable[[subprocess.Popen[Any] | None], None],
) -> dict[str, Any]:
    _wait_no_strata()
    phys_pre, phys_tot, commit_pre, commit_tot = _mem_gib()
    rec: dict[str, Any] = {
        "ctx_label": label,
        "ctx": ctx,
        "ok": False,
        "safe": False,
        "phys_tot_gib": round(phys_tot, 1),
        "commit_tot_gib": round(commit_tot, 1),
    }
    if cancel_event.is_set():
        rec["err"] = "已取消"
        return rec
    if commit_pre < MIN_PRE_COMMIT_GIB:
        rec["err"] = f"启动前系统提交余量过低（{commit_pre:.1f} GiB），已跳过"
        return rec

    cfg = core.config(model_key, ctx, 8, "xhigh", local_launch=True, vision=False)
    tier_dir = work_dir / label
    tier_dir.mkdir(parents=True, exist_ok=True)
    worker_log = tier_dir / "worker.log"
    server_log = tier_dir / "server.log"
    cfg_path = tier_dir / "cfg.json"
    cfg["log"] = str(worker_log)
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    api_key = "probe-local-key"
    env = core.engine_environment(api_key, cfg["env"])
    base = f"http://127.0.0.1:{PROBE_PORT}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    min_phys = phys_pre
    min_commit = commit_pre
    proc: subprocess.Popen[Any] | None = None
    t0 = time.perf_counter()

    with server_log.open("wb") as lf:
        proc = subprocess.Popen(
            [
                str(core.PY), "-B", "-X", "utf8", "-u", "-m", "serve.server",
                "--engine", "strata", "--config", str(cfg_path),
                "--host", "127.0.0.1", "--port", str(PROBE_PORT),
                "--offline", "--parallel", "1",
            ],
            cwd=str(core.FRONT),
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        on_proc(proc)
        try:
            ready = False
            deadline = time.time() + LOAD_TIMEOUT_S
            while time.time() < deadline:
                if cancel_event.is_set():
                    rec["err"] = "已取消"
                    break
                ap, _, ac, _ = _mem_gib()
                min_phys = min(min_phys, ap)
                min_commit = min(min_commit, ac)
                if proc.poll() is not None:
                    rec["err"] = f"加载退出（rc={proc.returncode}）"
                    break
                if ac < ABORT_COMMIT_GIB:
                    rec["err"] = f"系统提交余量低于 {ABORT_COMMIT_GIB} GiB，已保护性中止"
                    break
                try:
                    with opener.open(base + "/health", timeout=1.5) as r:
                        if r.status == 200:
                            ready = True
                            break
                except Exception:
                    pass
                time.sleep(0.5)
            if not ready and "err" not in rec:
                rec["err"] = "加载超时"
            if ready and not cancel_event.is_set():
                # Tiny warmup + ~4K prompt decode check
                _chat(base, api_key, cfg["model_name"], "1+1=? 只答数字。", 32)
                if cancel_event.is_set():
                    rec["err"] = "已取消"
                else:
                    gen = _chat(base, api_key, cfg["model_name"], _build_probe_prompt(), 192)
                    ap, _, ac, _ = _mem_gib()
                    min_phys = min(min_phys, ap)
                    min_commit = min(min_commit, ac)
                    rec.update(gen)
                    rec["ok"] = True
        except Exception as exc:
            rec["err"] = str(exc)[:180]
        finally:
            _kill_proc(proc)
            on_proc(None)
            _wait_no_strata()

    rec["elapsed_s"] = round(time.perf_counter() - t0, 1)
    rec["min_phys_gib"] = round(min_phys, 2)
    rec["min_commit_gib"] = round(min_commit, 2)
    wtxt = worker_log.read_text(encoding="utf-8", errors="replace") if worker_log.is_file() else ""
    m_slots = re.search(r"token graph hit path:\s*(\d+)\s*resident experts", wtxt)
    m_vram = re.search(r"(-?\d+)\s*MiB of VRAM free with everything loaded", wtxt)
    rec["slots"] = int(m_slots.group(1)) if m_slots else None
    rec["free_vram_mib"] = int(m_vram.group(1)) if m_vram else None
    rec["zero_doorbell"] = ("zero-doorbell graph" in wtxt) and ("doorbell graph runs" not in wtxt)
    rec["non_finite"] = len(re.findall(r"non[- ]finite logits?", wtxt, re.I))
    rec["safe"] = bool(
        rec["ok"]
        and rec["non_finite"] == 0
        and float(rec.get("tg_tps") or 0.0) >= SAFE_MIN_TG_TPS
        and (rec["free_vram_mib"] or 0) >= SAFE_MIN_VRAM_MIB
        and rec["min_commit_gib"] >= SAFE_MIN_COMMIT_GIB
    )
    return rec


def run_probe(
    root: Path,
    core: Any,
    model_key: str,
    *,
    cancel_event: threading.Event | None = None,
    on_log: Callable[[str], None] | None = None,
    on_step: Callable[[str], None] | None = None,
    on_proc: Callable[[subprocess.Popen[Any] | None], None] | None = None,
) -> dict[str, Any]:
    cancel = cancel_event or threading.Event()
    log = on_log or (lambda _msg: None)
    step = on_step or (lambda _msg: None)
    set_proc = on_proc or (lambda _p: None)

    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="strata-probe-") as td:
        work_dir = Path(td)
        for label, ctx in TIERS:
            if cancel.is_set():
                break
            step(f"自检 {label}…")
            log(f"开始探测 {model_key} @ {label}（{ctx}）…")
            r = _probe_tier(core, model_key, label, ctx, work_dir, cancel, set_proc)
            results.append(r)
            if r["ok"]:
                zd_txt = " · 零门铃" if r["zero_doorbell"] else ""
                log(
                    f"  ✓ {label}: {r['slots']} 槽{zd_txt} | 生成 {r['tg_tps']} t/s | "
                    f"余显存 {r['free_vram_mib']} MiB | 余内存 {r['min_phys_gib']} GiB | "
                    f"余提交 {r['min_commit_gib']} GiB"
                )
                # Fast-stop once 512K is already 10240 zero-doorbell safe,
                # or once we have a safe tier and checked one step lower (if partial).
                if label == "512K" and r["safe"] and r["zero_doorbell"] and (r["slots"] or 0) >= 10240:
                    log("  → 512K 已达成全专家零门铃安全运行，跳过更小档位。")
                    break
                if r["safe"] and label == "256K":
                    break
                if r["safe"] and label in ("128K", "64K"):
                    break
            else:
                log(f"  ✗ {label}: {r.get('err') or '未通过'}")

    if cancel.is_set():
        raise RuntimeError("自检已取消")

    safe_tiers = [r for r in results if r["safe"]]
    usable_tiers = [r for r in results if r["ok"] and r["non_finite"] == 0 and float(r.get("tg_tps") or 0) >= 80.0]
    best = safe_tiers[0] if safe_tiers else (usable_tiers[0] if usable_tiers else None)
    if best is None:
        raise RuntimeError("未找到可稳定运行的上下文档位，请检查显存/内存占用或查看日志。")

    note_parts = []
    if best["zero_doorbell"]:
        note_parts.append("全专家零门铃")
    elif best["slots"]:
        note_parts.append(f"混合驻留 {best['slots']} 槽")
    if best["min_phys_gib"] < 1.5:
        note_parts.append("物理内存偏紧（建议少开重型后台）")
    if not best["safe"]:
        note_parts.append("余量偏紧（建议降低一档上下文或切 Q4 KV）")
    note = "，".join(note_parts) if note_parts else "已实测通过"

    entry: dict[str, Any] = {
        "model_key": model_key,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "recommended": {
            "ctx": best["ctx_label"],
            "ctx_int": best["ctx"],
            "slots": best["slots"],
            "zero_doorbell": best["zero_doorbell"],
            "tg_tps": best["tg_tps"],
            "pp_tps": best["pp_tps"],
            "free_vram_mib": best["free_vram_mib"],
            "min_phys_gib": best["min_phys_gib"],
            "min_commit_gib": best["min_commit_gib"],
            "safe": best["safe"],
            "reason": f"本机实测推荐 {best['ctx_label']}（{note}，生成 {best['tg_tps']} tok/s）",
        },
        "results": results,
    }
    save_entry(root, model_key, entry)
    log(f"自检完成：{entry['recommended']['reason']}")
    return entry
