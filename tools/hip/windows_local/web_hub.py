"""Resident Web Control Hub & zero-buffer reverse proxy for Strata RDNA3.

Listens permanently on http://127.0.0.1:18993 (or STRATA_HOST:18993):
- Serves the unified Strata Web UI (模型 / 聊天 / 监控 / 关于) even when no model is loaded.
- Manages the child `serve/server.py` + `strata.exe` lifecycle on an internal loopback port.
- Streams OpenAI / Anthropic / SSE / metrics endpoints transparently without buffering.
"""

from __future__ import annotations

import collections
import ctypes
import http.client
import json
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "frontend"))

import core
from hip_device import probe_device
from manager_catalog import catalog
from manager_prefs import load_preferences, save_preferences
from model_profiles import select_profile

try:
    import psutil  # type: ignore
except ImportError:
    psutil = None

WEB_DIR = core.FRONT / "serve" / "web"
FONTS_DIR = WEB_DIR / "fonts"
DFLASH2_PACK = ROOT / "dflash2" / "qwen4-35b-a3b-dflash2.pack"
VISION_EXE = ROOT / "bin" / "strata-vision.exe"
VISION_MMPROJ = ROOT / "vision" / "mmproj-Qwen4-35B-A3B-BF16.gguf"
HUB_HOST = os.environ.get("STRATA_HOST", "127.0.0.1")
HUB_PORT = int(os.environ.get("STRATA_PORT", "18993"))

CTX_OPTIONS = [
    ("32K", 32768),
    ("64K", 65536),
    ("96K", 98304),
    ("104K", 106496),
    ("128K", 131072),
    ("256K", 262144),
    ("512K", 524288),
]
CTX_BY_LABEL = dict(CTX_OPTIONS)
HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
}


class _MEMORYSTATUSEX(ctypes.Structure):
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


def win_memory_info() -> dict[str, Any]:
    try:
        if os.name == "nt":
            m = _MEMORYSTATUSEX()
            m.dwLength = ctypes.sizeof(m)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return {
                    "ram_total": int(m.ullTotalPhys),
                    "ram_used": int(m.ullTotalPhys - m.ullAvailPhys),
                    "ram_avail": int(m.ullAvailPhys),
                    "commit_total": int(m.ullTotalPageFile),
                    "commit_avail": int(m.ullAvailPageFile),
                    "commit_used": int(m.ullTotalPageFile - m.ullAvailPageFile),
                }
    except Exception:
        pass
    if psutil is not None:
        vm = psutil.virtual_memory()
        return {
            "ram_total": int(vm.total),
            "ram_used": int(vm.used),
            "ram_avail": int(vm.available),
            "commit_total": int(vm.total),
            "commit_avail": int(vm.available),
            "commit_used": int(vm.used),
        }
    return {}


def find_free_port(start: int = 18994, end: int = 19030) -> int:
    for port in range(start, end):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("找不到可用的内部回环端口")


def kill_tree(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(
            [
                str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/taskkill.exe"),
                "/PID",
                str(pid),
                "/T",
                "/F",
            ],
            creationflags=subprocess.CREATE_NO_WINDOW,
            capture_output=True,
            check=False,
        )
    else:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass


def dir_size_bytes(path: Path) -> int:
    total = 0
    try:
        for root, _, files in os.walk(path):
            for name in files:
                try:
                    total += (Path(root) / name).stat().st_size
                except OSError:
                    pass
    except OSError:
        pass
    return total


class HubController:
    """Thread-safe controller for engine processes, model catalog, logs, and idle telemetry."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.state = "stopped"  # stopped | starting | ready | stopping | importing | error
        self.state_message = "未启动模型"
        self.last_error = ""
        self.proc: subprocess.Popen[Any] | None = None
        self.import_proc: subprocess.Popen[Any] | None = None
        self.engine_port: int | None = None
        self.active_cfg: dict[str, Any] | None = None
        self.active_params: dict[str, Any] | None = None
        self.started_at: float | None = None
        self.ready_at: float | None = None
        self.import_step = ""
        self.probe_step = ""
        self.probe_model = ""
        self.probe_proc: subprocess.Popen[Any] | None = None
        self._probe_cancel = threading.Event()

        self._log_seq = 0
        self._logs: collections.deque[dict[str, Any]] = collections.deque(maxlen=600)
        self._worker_log_pos = 0
        self._worker_tail_stop = threading.Event()
        self._engine_highlights: dict[str, Any] = {}

        self._model_meta_cache: dict[str, dict[str, Any]] = {}
        self._device_info: dict[str, Any] = {}
        self._device_probe_at = 0.0
        self._idle_history: dict[str, collections.deque[float | None]] = {
            k: collections.deque(maxlen=60)
            for k in (
                "tok_s",
                "prefill_tok_s_mean",
                "gpu_util",
                "gpu_mem_used",
                "gpu_temp",
                "gpu_power",
                "gpu_pcie_rx_mb",
                "cpu",
                "disk_read_mb",
            )
        }
        self._last_disk = None
        self._last_disk_t = 0.0
        self._shutdown_cb = None

        self._log("Strata RDNA3 网页控制中心已就绪。")
        self._refresh_device(force=True)
        self._bg_stop = threading.Event()
        threading.Thread(target=self._telemetry_loop, daemon=True).start()

    def _log(self, text: str, source: str = "hub") -> None:
        line = text.rstrip("\r\n")
        if not line:
            return
        with self.lock:
            self._log_seq += 1
            self._logs.append(
                {
                    "seq": self._log_seq,
                    "t": time.strftime("%H:%M:%S"),
                    "src": source,
                    "msg": line[-600:],
                }
            )
            if source == "worker":
                self._parse_worker_line(line)

    def _parse_worker_line(self, line: str) -> None:
        h = self._engine_highlights
        m = re.search(r"expert cache (\d+) slots,\s*([0-9.]+) GiB", line)
        if m:
            h["expert_slots"] = int(m.group(1))
            h["expert_cache_gib"] = float(m.group(2))
        if "100% VRAM resident: zero-doorbell graph" in line:
            h["zero_doorbell"] = True
        elif "the doorbell graph" in line:
            h["zero_doorbell"] = False
        m = re.search(r"strata dflash2: (\d+)-token draft head \(([^)]+)\), drafter (\d+) MiB", line)
        if m:
            h["drafter_kind"] = "dflash2"
            h["drafter_head_tokens"] = int(m.group(1))
            h["drafter_vram_mib"] = int(m.group(3))
        m = re.search(r"DFlash2 drafter on .*graphs captured in (\d+) ms", line)
        if m:
            h["drafter_kind"] = "dflash2"
            h["drafter_capture_ms"] = int(m.group(1))
        m = re.search(r"strata mtp: draft layer loaded .*, (\d+) MiB of VRAM", line)
        if m:
            h["drafter_kind"] = "mtp"
            h["drafter_vram_mib"] = int(m.group(1))
        m = re.search(r"prompt experts on the FP16 WMMA pair kernels: (\d+) of (\d+) layers", line)
        if m:
            h["wmma_layers"] = f"{m.group(1)}/{m.group(2)}"
        m = re.search(r"(\d+) MiB of VRAM free", line)
        if m:
            v = int(m.group(1))
            h["free_vram_mib"] = v
            prev = h.get("min_free_vram_mib")
            h["min_free_vram_mib"] = v if prev is None else min(prev, v)
        if "KV streaming:" in line:
            m = re.search(r"KV streaming:\s*([0-9.]+)%", line)
            if m:
                h["kv_hit_pct"] = float(m.group(1))
        if "K/V streamed from RAM" in line:
            h["kv_streamed"] = True
        if "pcie_frac 1:" in line:
            h["pcie_mode"] = "kernel"
        if "pin by need:" in line and "100.0 %" in line:
            h["pin_by_need"] = "100%"
        elif "pin by need: all 10240" in line:
            h["pin_by_need"] = "全驻留"
        if "WARNING" in line and ("#1630" in line or "#1607" in line):
            warns = h.setdefault("warnings", [])
            if len(warns) < 4 and line not in warns:
                warns.append(line)

    def _refresh_device(self, force: bool = False) -> dict[str, Any]:
        now = time.time()
        if not force and (now - self._device_probe_at) < 4.0 and self._device_info:
            return self._device_info
        # Avoid calling HIP probe while the child engine is in the middle of initializing VRAM
        if not force and self.state == "starting":
            return self._device_info
        try:
            dev = probe_device(core.ROC / "bin" / "amdhip64_7.dll")
            if isinstance(dev, dict) and dev.get("supported"):
                self._device_info = dev
                self._device_probe_at = now
        except Exception:
            pass
        return self._device_info

    def _telemetry_loop(self) -> None:
        if psutil is not None:
            try:
                psutil.cpu_percent(interval=None)
            except Exception:
                pass
        while not self._bg_stop.is_set():
            try:
                if self.state != "ready":
                    self._sample_idle_telemetry()
            except Exception:
                pass
            self._bg_stop.wait(2.0)

    def _sample_idle_telemetry(self) -> None:
        cpu_pct = None
        disk_r = None
        if psutil is not None:
            try:
                cpu_pct = float(psutil.cpu_percent(interval=None))
            except Exception:
                pass
            try:
                io = psutil.disk_io_counters()
                now = time.time()
                if io is not None and self._last_disk is not None and now > self._last_disk_t:
                    dt = now - self._last_disk_t
                    disk_r = max(0.0, (io.read_bytes - self._last_disk.read_bytes) / dt / (1024 * 1024))
                self._last_disk = io
                self._last_disk_t = now
            except Exception:
                pass
        dev = self._refresh_device(force=False)
        vram_used = None
        if dev.get("gpu_mib") and dev.get("free_mib") is not None:
            vram_used = max(0, int(dev["gpu_mib"]) - int(dev["free_mib"])) * 1048576
        with self.lock:
            self._idle_history["tok_s"].append(None)
            self._idle_history["prefill_tok_s_mean"].append(None)
            self._idle_history["gpu_util"].append(0.0)
            self._idle_history["gpu_mem_used"].append(vram_used)
            self._idle_history["gpu_temp"].append(None)
            self._idle_history["gpu_power"].append(None)
            self._idle_history["gpu_pcie_rx_mb"].append(0.0)
            self._idle_history["cpu"].append(cpu_pct)
            self._idle_history["disk_read_mb"].append(disk_r)

    def idle_metrics_payload(self) -> dict[str, Any]:
        mem = win_memory_info()
        dev = self._refresh_device(force=False)
        gpu_total = int(dev["gpu_mib"]) * 1048576 if dev.get("gpu_mib") else None
        gpu_free = int(dev["free_mib"]) * 1048576 if dev.get("free_mib") is not None else None
        gpu_used = max(0, gpu_total - gpu_free) if (gpu_total is not None and gpu_free is not None) else None
        cpu_now = self._idle_history["cpu"][-1] if self._idle_history["cpu"] else None
        disk_now = self._idle_history["disk_read_mb"][-1] if self._idle_history["disk_read_mb"] else None
        with self.lock:
            hist = {k: list(v) for k, v in self._idle_history.items()}
            active = self.active_params or {}
            st = self.state
            msg = self.state_message
        return {
            "hub_idle": True,
            "hub_state": st,
            "live": {
                "state": "reading" if st == "starting" else ("error" if st == "error" else "idle"),
                "phase": "",
                "queued": 0,
                "prompt_tokens": 0,
                "generated": 0,
                "tok_s": None,
                "prefill_tok_s_mean": None,
                "hub_message": msg,
            },
            "hardware": {
                "gpu_util": 0 if st == "stopped" else None,
                "gpu_mem_used": gpu_used,
                "gpu_mem_total": gpu_total,
                "gpu_temp": None,
                "gpu_power": None,
                "gpu_power_limit": None,
                "gpu_pcie_gen": None,
                "gpu_pcie_width": None,
                "gpu_pcie_rx_mb": 0.0,
                "cpu": cpu_now,
                "ram_used": mem.get("ram_used"),
                "ram_total": mem.get("ram_total"),
                "disk_read_mb": disk_now,
                "disk_write_mb": 0.0 if disk_now is not None else None,
            },
            "hardware_static": {
                "gpu_name": dev.get("name") or "AMD Radeon RX 7900 XT",
                "gpu_vram_total_mib": dev.get("gpu_mib"),
                "cpu_name": platform.processor() or "x86_64",
                "cores": psutil.cpu_count(logical=False) if psutil else None,
                "threads": os.cpu_count(),
                "psutil": psutil is not None,
            },
            "engine": {
                "model": active.get("model_name") or "",
                "max_context": active.get("ctx_int") or 0,
                "kv": "int8",
                "expert_slots": self._engine_highlights.get("expert_slots") or 0,
                "expert_cache_mib": int((self._engine_highlights.get("expert_cache_gib") or 0) * 1024),
                "spec": active.get("spec") or 0,
            },
            "history": hist,
            "requests": [],
            "requests_kept": 0,
            "totals": {"requests": 0},
            "conversation_cache": None,
        }

    def list_models(self, refresh: bool = False) -> list[dict[str, Any]]:
        entries = catalog(core.MODELS)
        dev = self._refresh_device(force=False)
        gpu_mib = dev.get("gpu_mib") if dev and dev.get("supported") else 20464
        try:
            from tools.gguf_reader import GGUFFile
        except Exception:
            GGUFFile = None

        out: list[dict[str, Any]] = []
        import model_probe
        probes = model_probe.load_all(ROOT)
        for entry in entries:
            cached = None if refresh else self._model_meta_cache.get(entry.key)
            if cached is None:
                folder = core.MODELS / entry.key
                size_gib = round(dir_size_bytes(folder) / (1024**3), 1)
                standard = (folder / "pack", folder / "trunk.gguf", folder / "mtp")
                legacy = (folder / "gsq-native-pack", folder / "qwen4-gsq-trunk40.gguf", folder / "mtp-q4-from-gsq")
                if standard[0].is_dir() and standard[1].is_file():
                    pack, native, mtp = standard
                else:
                    pack, native, mtp = legacy
                ple = folder / "ple.gguf"
                prof_id, ple_type, cache_mode, reason = None, None, "auto", ""
                if GGUFFile is not None and native.is_file() and ple.is_file():
                    try:
                        sel, rsn = select_profile(native, pack, ple, mtp, GGUFFile, gpu_mib)
                        reason = rsn
                        if sel:
                            prof_id = sel.get("id")
                            ple_type = sel.get("ple_type")
                            cache_mode = sel.get("cache", "auto")
                    except Exception:
                        pass
                if prof_id == "gsq":
                    max_ctx_rec = "512K"
                    res_tag = "全专家零门铃 (10240)"
                elif prof_id == "swift":
                    max_ctx_rec = "512K"
                    res_tag = "全专家零门铃 (10240)"
                elif prof_id == "kquants":
                    max_ctx_rec = "512K"
                    res_tag = "混合驻留 (~7780 槽)"
                elif prof_id == "iq4":
                    max_ctx_rec = "512K"
                    res_tag = "混合驻留 (~7690 槽)"
                elif prof_id == "xl":
                    max_ctx_rec = "256K"
                    res_tag = "混合驻留 (~6100 槽)"
                elif "ThinkingCap" in entry.name and "Q4_K_M" in entry.name:
                    max_ctx_rec = "512K"
                    res_tag = "混合驻留 (~6400 槽)"
                elif "Swift" in entry.name and "Q4_K_M" in entry.name:
                    max_ctx_rec = "256K"
                    res_tag = "混合驻留 (~6030 槽)"
                else:
                    max_ctx_rec = "256K"
                    res_tag = "自动弹性缓存"
                cached = {
                    "size_gib": size_gib,
                    "profile": prof_id or "generic",
                    "ple_type": ple_type or "",
                    "cache_mode": cache_mode,
                    "max_ctx_rec": max_ctx_rec,
                    "resident_tag": res_tag,
                    "profile_reason": reason,
                    "has_mtp": (mtp / "experts.bin").is_file(),
                }
                self._model_meta_cache[entry.key] = cached
            rec_probe = probes.get(entry.key) if isinstance(probes.get(entry.key), dict) else None
            probe_rec = rec_probe.get("recommended") if rec_probe and isinstance(rec_probe.get("recommended"), dict) else None
            eff_max_ctx = probe_rec["ctx"] if probe_rec and probe_rec.get("ctx") else cached["max_ctx_rec"]
            eff_res_tag = cached["resident_tag"]
            if probe_rec:
                if probe_rec.get("zero_doorbell"):
                    eff_res_tag = f"已测零门铃 ({probe_rec.get('slots') or 10240})"
                elif probe_rec.get("slots"):
                    eff_res_tag = f"已测 {probe_rec['slots']} 槽"
            out.append(
                {
                    "key": entry.key,
                    "name": entry.name,
                    "title": entry.title,
                    "detail": entry.detail,
                    "family": entry.family,
                    "theme": entry.theme,
                    **cached,
                    "max_ctx_rec": eff_max_ctx,
                    "resident_tag": eff_res_tag,
                    "probe": rec_probe,
                }
            )
        return out

    def get_state(self, include_key: bool = False) -> dict[str, Any]:
        models = self.list_models()
        model_keys = [m["key"] for m in models]
        prefs = load_preferences(ROOT, model_keys)
        if not prefs and models:
            default_key = (
                "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-PLE-Q8_0"
                if "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-PLE-Q8_0" in model_keys
                else models[0]["key"]
            )
            prefs = {
                "model": default_key,
                "ctx": "128K",
                "spec": "8",
                "effort": "xhigh",
                "fast_iq3": False,
                "drafter": "dflash2" if DFLASH2_PACK.is_file() else "mtp",
                "prefill": 6144,
                "suffix_draft": 3,
                "vision": True,
                "kv": "int8",
                "alias": "",
            }
        mem = win_memory_info()
        dev = self._refresh_device(force=False)
        api_key = ""
        if include_key:
            try:
                api_key = core.read_api_key()
            except Exception:
                api_key = ""
        with self.lock:
            payload: dict[str, Any] = {
                "state": self.state,
                "state_message": self.state_message,
                "last_error": self.last_error,
                "import_step": self.import_step,
                "probe_step": self.probe_step,
                "probe_model": self.probe_model,
                "active": dict(self.active_params) if self.active_params else None,
                "highlights": dict(self._engine_highlights),
                "prefs": prefs,
                "models": models,
                "dflash2_ready": DFLASH2_PACK.is_file(),
                "dflash2_mib": round(DFLASH2_PACK.stat().st_size / 1048576.0, 1) if DFLASH2_PACK.is_file() else 0,
                "vision_ready": VISION_EXE.is_file() and VISION_MMPROJ.is_file(),
                "vision_mib": round(VISION_MMPROJ.stat().st_size / 1048576.0, 1) if VISION_MMPROJ.is_file() else 0,
                "ctx_options": [label for label, _ in CTX_OPTIONS],
                "hardware": {
                    "gpu_name": dev.get("name") or "AMD Radeon RX 7900 XT",
                    "gpu_mib": dev.get("gpu_mib"),
                    "free_vram_mib": dev.get("free_mib"),
                    "ram_total_gib": round(mem["ram_total"] / (1024**3), 1) if mem.get("ram_total") else None,
                    "ram_avail_gib": round(mem["ram_avail"] / (1024**3), 1) if mem.get("ram_avail") else None,
                    "commit_total_gib": round(mem["commit_total"] / (1024**3), 1) if mem.get("commit_total") else None,
                    "commit_avail_gib": round(mem["commit_avail"] / (1024**3), 1) if mem.get("commit_avail") else None,
                },
                "log_seq": self._log_seq,
                "hub_url": f"http://{HUB_HOST}:{HUB_PORT}",
                "uptime_s": round(time.time() - self.ready_at, 1) if (self.state == "ready" and self.ready_at) else None,
            }
            if include_key:
                payload["api_key"] = api_key
            return payload

    def get_logs(self, after: int = 0) -> dict[str, Any]:
        with self.lock:
            items = [x for x in self._logs if x["seq"] > after]
            return {"seq": self._log_seq, "lines": items}

    def clear_logs(self) -> None:
        with self.lock:
            self._logs.clear()

    def stop_engine(self, reason: str = "已停止服务") -> dict[str, Any]:
        with self.lock:
            if self.state == "probing":
                self._probe_cancel.set()
                p_proc = self.probe_proc
                self.state_message = "正在取消自检并释放显存…"
            else:
                p_proc = None
        if p_proc is not None:
            try:
                kill_tree(p_proc.pid)
            except Exception:
                pass
            return {"ok": True, "state": "stopping"}
        with self.lock:
            proc = self.proc
            if proc is None:
                self.state = "stopped"
                self.state_message = "未启动模型"
                self.active_cfg = None
                self.active_params = None
                self.engine_port = None
                self._engine_highlights = {}
                return {"ok": True, "state": self.state}
            self.state = "stopping"
            self.state_message = "正在停止推理引擎并释放显存…"
            self._worker_tail_stop.set()
            pid = proc.pid

        self._log(f"正在停止推理服务 (PID {pid})…")
        try:
            kill_tree(pid)
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
        except Exception as exc:
            self._log(f"停止进程时出现提示：{exc}")

        with self.lock:
            if self.proc is proc:
                self.proc = None
                self.engine_port = None
                self.active_cfg = None
                self.active_params = None
                self.ready_at = None
                self._engine_highlights = {}
                self.state = "stopped"
                self.state_message = reason
        self._refresh_device(force=True)
        self._log("推理引擎已停止，显存已释放。")
        return {"ok": True, "state": "stopped"}

    def start_engine(self, params: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if self.state in ("importing", "probing"):
                raise ValueError("当前正在执行导入或自检任务，请等待完成或先点击停止。")

        models = {m["key"]: m for m in self.list_models()}
        key = str(params.get("model") or "").strip()
        if key not in models:
            raise ValueError(f"未找到模型：{key}")
        ctx_label = str(params.get("ctx") or "128K").strip().upper()
        if ctx_label not in CTX_BY_LABEL:
            raise ValueError(f"不支持的上下文长度：{ctx_label}")
        ctx_int = CTX_BY_LABEL[ctx_label]

        drafter = str(params.get("drafter") or ("dflash2" if DFLASH2_PACK.is_file() else "mtp")).strip().lower()
        if drafter not in ("dflash2", "mtp", "off"):
            drafter = "dflash2" if DFLASH2_PACK.is_file() else "mtp"
        if drafter == "dflash2" and not DFLASH2_PACK.is_file():
            drafter = "mtp"

        raw_spec = params.get("spec")
        if drafter == "off":
            spec = 1
        elif drafter == "dflash2":
            spec = int(raw_spec) if str(raw_spec or "") in ("6", "8") else 8
        else:
            spec = int(raw_spec) if str(raw_spec or "") in ("1", "2", "3", "4") else 4

        effort = str(params.get("effort") or "xhigh").strip().lower()
        if effort not in ("high", "xhigh"):
            effort = "xhigh"

        prefill_raw = params.get("prefill", 6144)
        prefill = int(prefill_raw) if str(prefill_raw) in ("2048", "4096", "6144", "8192") else 6144
        suffix_draft = 3 if params.get("suffix_draft", True) not in (False, 0, "0", "false") else 0
        vision_on = params.get("vision", True) not in (False, 0, "0", "false")
        kv_mode = str(params.get("kv") or "int8").strip().lower()
        if kv_mode not in ("int8", "q4_0"):
            kv_mode = "int8"
        alias = str(params.get("alias") or "").strip()[:128]

        # Stop any running engine first
        if self.proc is not None:
            self.stop_engine("正在切换模型…")

        api_key = core.read_api_key()
        cfg = core.config(
            key,
            ctx_int,
            spec,
            effort,
            local_launch=True,
            use_tuning=False,
            drafter=drafter,
            prefill_override=prefill,
            suffix_draft=suffix_draft,
            vision=vision_on,
            kv=kv_mode,
            alias=alias,
        )
        port = find_free_port(18994, 19030)
        cfg_path = ROOT / "config.json"
        cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        child_env = core.engine_environment(api_key, cfg["env"])

        worker_log = Path(cfg["log"])
        worker_log.parent.mkdir(parents=True, exist_ok=True)
        start_worker_pos = worker_log.stat().st_size if worker_log.is_file() else 0

        active_params = {
            "model": key,
            "model_name": cfg["model_name"],
            "title": models[key]["title"],
            "detail": models[key]["detail"],
            "ctx": ctx_label,
            "ctx_int": ctx_int,
            "drafter": cfg["drafting"],
            "spec": spec,
            "prefill": prefill,
            "effort": effort,
            "suffix_draft": suffix_draft,
            "vision": bool(cfg.get("vision")),
            "kv": kv_mode,
            "alias": alias,
            "profile": cfg.get("profile") or "generic",
            "profile_reason": cfg.get("profile_reason") or "",
            "internal_port": port,
        }

        self._log(
            f"开始加载 {models[key]['title']} ({ctx_label} · {cfg['drafting'].upper()} spec={spec} · prefill={prefill} · kv={kv_mode} · {effort})"
        )
        serve_log = ROOT / "logs" / "serve.log"
        log_fh = serve_log.open("wb")
        proc = subprocess.Popen(
            [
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
                str(cfg_path),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--offline",
                "--parallel",
                "1",
            ],
            cwd=str(core.FRONT),
            env=child_env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        log_fh.close()

        with self.lock:
            self.proc = proc
            self.engine_port = port
            self.active_cfg = cfg
            self.active_params = active_params
            self.started_at = time.time()
            self.ready_at = None
            self.last_error = ""
            self._engine_highlights = {
                "drafter_kind": cfg["drafting"],
                "kv_mode": "Q4_0" if kv_mode == "q4_0" else "INT8",
                "avx512": True,
                "prefill_chunk": prefill,
                "suffix_draft": suffix_draft,
            }
            self.state = "starting"
            self.state_message = f"正在加载 {models[key]['title']} ({ctx_label})…"
            self._worker_log_pos = start_worker_pos
            self._worker_tail_stop = threading.Event()

        threading.Thread(
            target=self._watch_engine,
            args=(proc, port, api_key, serve_log, worker_log, start_worker_pos, active_params),
            daemon=True,
        ).start()
        return {"ok": True, "state": "starting", "active": active_params}

    def _watch_engine(
        self,
        proc: subprocess.Popen[Any],
        port: int,
        api_key: str,
        serve_log: Path,
        worker_log: Path,
        worker_pos: int,
        active_params: dict[str, Any],
    ) -> None:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        serve_pos = 0
        ready = False
        stop_ev = self._worker_tail_stop

        def pump_file(path: Path, pos: int, src: str) -> int:
            try:
                if not path.is_file():
                    return pos
                sz = path.stat().st_size
                if sz < pos:
                    pos = 0
                if sz == pos:
                    return pos
                with path.open("rb") as f:
                    f.seek(pos)
                    chunk = f.read(65536)
                    pos = f.tell()
                for raw in chunk.splitlines():
                    self._log(raw.decode("utf-8", "replace"), src)
            except OSError:
                pass
            return pos

        while not stop_ev.is_set():
            serve_pos = pump_file(serve_log, serve_pos, "serve")
            worker_pos = pump_file(worker_log, worker_pos, "worker")
            rc = proc.poll()
            if rc is not None:
                # Drain any final lines
                serve_pos = pump_file(serve_log, serve_pos, "serve")
                worker_pos = pump_file(worker_log, worker_pos, "worker")
                with self.lock:
                    if self.proc is proc:
                        self.proc = None
                        self.engine_port = None
                        if self.state != "stopping":
                            self.state = "error" if rc != 0 else "stopped"
                            self.last_error = f"引擎进程异常退出（退出码 {rc}），请查看下方日志。" if rc != 0 else ""
                            self.state_message = "启动失败" if rc != 0 else "已停止"
                if rc != 0:
                    self._log(f"引擎退出，退出码 {rc}", "hub")
                return

            if not ready:
                try:
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/v1/status",
                        headers={"Authorization": "Bearer " + api_key},
                    )
                    with opener.open(req, timeout=1.0) as resp:
                        data = json.load(resp)
                    if data.get("loaded"):
                        ready = True
                        with self.lock:
                            if self.proc is proc:
                                self.state = "ready"
                                self.ready_at = time.time()
                                self.state_message = f"{active_params['title']} · {active_params['ctx']} 已就绪"
                        save_preferences(
                            ROOT,
                            {
                                "model": active_params["model"],
                                "ctx": active_params["ctx"],
                                "spec": str(active_params["spec"]),
                                "effort": active_params["effort"],
                                "fast_iq3": False,
                                "drafter": active_params["drafter"],
                                "prefill": active_params["prefill"],
                                "suffix_draft": active_params["suffix_draft"],
                                "vision": active_params["vision"],
                                "kv": active_params.get("kv", "int8"),
                                "alias": active_params.get("alias", ""),
                            },
                        )
                        self._log(
                            f"模型已就绪：{active_params['title']} ({active_params['ctx']} · {active_params['drafter'].upper()})",
                            "hub",
                        )
                except Exception:
                    pass
            time.sleep(0.5 if not ready else 0.8)

    def inspect_gguf(self, main_path: str, ple_path: str) -> dict[str, Any]:
        main = Path(main_path.strip().strip('"'))
        ple = Path(ple_path.strip().strip('"'))
        if not main.is_file():
            raise ValueError(f"找不到主分片文件：{main}")
        if not ple.is_file():
            raise ValueError(f"找不到 PLE / 第二分片文件：{ple}")
        kind = core.inspect(main, ple)
        shared = False
        try:
            gsq_ple = core.MODELS / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-PLE-Q8_0" / "ple.gguf"
            shared = gsq_ple.is_file() and ple.resolve() == gsq_ple.resolve() and kind == "Q8_0"
        except OSError:
            pass
        need_bytes = main.stat().st_size + (0 if shared else ple.stat().st_size) + (4 << 30)
        free_bytes = shutil.disk_usage(core.MODELS).free
        return {
            "ok": True,
            "ple_type": kind,
            "shared_ple": shared,
            "need_gib": round(need_bytes / (1024**3), 1),
            "free_gib": round(free_bytes / (1024**3), 1),
            "enough_space": free_bytes >= need_bytes,
        }

    def start_probe(self, model_key: str) -> dict[str, Any]:
        models = {m["key"]: m for m in self.list_models()}
        key = str(model_key or "").strip()
        if key not in models:
            raise ValueError(f"未找到模型：{key}")
        with self.lock:
            if self.state in ("starting", "ready", "importing", "probing", "stopping"):
                raise ValueError("请先停止当前运行的模型（或等待当前任务完成）后再运行自检。")
            self.state = "probing"
            self.probe_model = key
            self.probe_step = "准备自检…"
            self.state_message = f"正在自检 {models[key]['title']}…"
            self.last_error = ""
            self._probe_cancel = threading.Event()
            cancel_ev = self._probe_cancel

        self._log(f"开始硬件/上下文快速自检：{key}", "probe")

        def _worker() -> None:
            import model_probe

            def _set_proc(p: subprocess.Popen[Any] | None) -> None:
                with self.lock:
                    self.probe_proc = p

            def _set_step(msg: str) -> None:
                with self.lock:
                    self.probe_step = msg
                    self.state_message = f"{models[key]['title']}：{msg}"

            try:
                entry = model_probe.run_probe(
                    ROOT,
                    core,
                    key,
                    cancel_event=cancel_ev,
                    on_log=lambda m: self._log(m, "probe"),
                    on_step=_set_step,
                    on_proc=_set_proc,
                )
                with self.lock:
                    self.probe_proc = None
                    self.probe_model = ""
                    self.probe_step = ""
                    self._model_meta_cache.clear()
                    self.state = "stopped"
                    self.state_message = entry["recommended"]["reason"]
            except Exception as exc:
                with self.lock:
                    self.probe_proc = None
                    self.probe_model = ""
                    self.probe_step = ""
                    self.state = "stopped" if cancel_ev.is_set() else "error"
                    self.last_error = "" if cancel_ev.is_set() else str(exc)
                    self.state_message = "自检已取消" if cancel_ev.is_set() else f"自检未完成：{exc}"
                self._log(f"自检结束：{exc}", "probe")
            finally:
                self._refresh_device(force=True)

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True, "state": "probing", "model": key}

    def start_import(self, main_path: str, ple_path: str) -> dict[str, Any]:
        info = self.inspect_gguf(main_path, ple_path)
        if not info["enough_space"]:
            raise ValueError(f"磁盘空间不足：需要约 {info['need_gib']} GiB，当前仅剩 {info['free_gib']} GiB")
        with self.lock:
            if self.state in ("starting", "ready", "importing"):
                raise ValueError("导入前请先停止当前运行的模型（或等待当前任务完成）。")
            self.state = "importing"
            self.state_message = "正在导入 GGUF 模型…"
            self.import_step = "1/5 准备导入"
            self.last_error = ""

        main = str(Path(main_path.strip().strip('"')))
        ple = str(Path(ple_path.strip().strip('"')))
        add_log = ROOT / "logs" / "add.log"
        self._log(f"开始导入 GGUF：{Path(main).name} + {Path(ple).name}")
        log_fh = add_log.open("wb")
        proc = subprocess.Popen(
            [str(core.PY), "-X", "utf8", "-B", "-u", str(ROOT / "core.py"), "add", main, ple],
            cwd=str(ROOT),
            env=dict(core.ENV),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        log_fh.close()
        with self.lock:
            self.import_proc = proc

        def watch_import() -> None:
            pos = 0
            while True:
                try:
                    if add_log.is_file():
                        with add_log.open("rb") as f:
                            f.seek(pos)
                            chunk = f.read(65536)
                            pos = f.tell()
                        for raw in chunk.splitlines():
                            line = raw.decode("utf-8", "replace").strip()
                            if line:
                                self._log(line, "import")
                                if re.match(r"^\d/5\s+", line):
                                    with self.lock:
                                        self.import_step = line
                                        self.state_message = f"导入中：{line}"
                except OSError:
                    pass
                rc = proc.poll()
                if rc is not None:
                    with self.lock:
                        self.import_proc = None
                        self._model_meta_cache.clear()
                        if rc == 0:
                            self.state = "stopped"
                            self.state_message = "模型导入完成，随时可以启动！"
                            self.import_step = "完成"
                        else:
                            self.state = "error"
                            self.last_error = f"导入失败（退出码 {rc}），请查看下方日志。"
                            self.state_message = "导入失败"
                    self._log("模型导入已完成。" if rc == 0 else f"导入失败（退出码 {rc}）", "hub")
                    return
                time.sleep(0.5)

        threading.Thread(target=watch_import, daemon=True).start()
        return {"ok": True, "state": "importing", "info": info}

    def pick_file(self, title: str, initial_dir: str = "") -> str:
        helper = (
            "import sys, tkinter as tk\n"
            "from tkinter import filedialog\n"
            "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True)\n"
            "kw = {'title': sys.argv[1], 'filetypes': [('GGUF 模型文件', '*.gguf'), ('所有文件', '*.*')]}\n"
            "if len(sys.argv) > 2 and sys.argv[2]: kw['initialdir'] = sys.argv[2]\n"
            "p = filedialog.askopenfilename(**kw)\n"
            "r.destroy()\n"
            "print(p or '')\n"
        )
        res = subprocess.run(
            [str(core.PY), "-X", "utf8", "-c", helper, title, initial_dir],
            env=dict(core.ENV),
            capture_output=True,
            text=True,
            timeout=300,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        return (res.stdout or "").strip()


HUB = HubController()


class HubHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        return  # Keep console clean

    def _is_same_origin(self) -> bool:
        sfs = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sfs and sfs not in ("same-origin", "none"):
            return False
        origin = (self.headers.get("Origin") or "").strip()
        if origin:
            u = urllib.parse.urlsplit(origin)
            if u.hostname not in ("127.0.0.1", "localhost", "::1", HUB_HOST) or u.port not in (HUB_PORT, None):
                return False
        return True

    def _send_bytes(self, code: int, body: bytes, ctype: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra:
            for k, v in extra.items():
                self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, code: int, obj: Any) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send_bytes(code, raw, "application/json; charset=utf-8")

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or "0")
        if length <= 0:
            return {}
        if length > 2 << 20:
            raise ValueError("请求体过大")
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        return data if isinstance(data, dict) else {}

    def _serve_static(self, path: str) -> bool:
        if path in ("/", "/index.html"):
            f = WEB_DIR / "index.html"
            if f.is_file():
                self._send_bytes(200, f.read_bytes(), "text/html; charset=utf-8")
                return True
        if path.startswith("/web/"):
            rel = path[len("/web/"):]
            if "/" in rel or "\\" in rel or ".." in rel:
                self._json(404, {"error": "not found"})
                return True
            f = WEB_DIR / rel
            types = {
                ".css": "text/css; charset=utf-8",
                ".js": "text/javascript; charset=utf-8",
                ".svg": "image/svg+xml",
                ".html": "text/html; charset=utf-8",
            }
            ctype = types.get(f.suffix.lower())
            if ctype and f.is_file():
                self._send_bytes(200, f.read_bytes(), ctype)
                return True
            self._json(404, {"error": "not found"})
            return True
        if path.startswith("/fonts/"):
            rel = path[len("/fonts/"):]
            if "/" in rel or "\\" in rel or ".." in rel or not rel.endswith(".woff2"):
                self._json(404, {"error": "not found"})
                return True
            f = FONTS_DIR / rel
            if f.is_file():
                self._send_bytes(200, f.read_bytes(), "font/woff2", {"Cache-Control": "public, max-age=86400"})
                return True
            self._json(404, {"error": "not found"})
            return True
        return False

    def _handle_hub(self, path: str, query: str) -> None:
        if path == "/hub/ping":
            self._json(200, {"ok": True, "hub": "strata-rdna3", "state": HUB.state})
            return
        if not self._is_same_origin():
            self._json(403, {"error": "forbidden"})
            return
        try:
            if self.command == "GET":
                if path == "/hub/state":
                    self._json(200, HUB.get_state(include_key=True))
                elif path == "/hub/logs":
                    qs = urllib.parse.parse_qs(query)
                    after = int((qs.get("after") or ["0"])[0])
                    self._json(200, HUB.get_logs(after))
                else:
                    self._json(404, {"error": "unknown hub endpoint"})
            elif self.command == "POST":
                body = self._read_json_body()
                if path == "/hub/start":
                    self._json(200, HUB.start_engine(body))
                elif path == "/hub/stop":
                    self._json(200, HUB.stop_engine())
                elif path == "/hub/logs/clear":
                    HUB.clear_logs()
                    self._json(200, {"ok": True})
                elif path == "/hub/pick-file":
                    title = str(body.get("title") or "选择 GGUF 模型文件")
                    initial = str(body.get("initial_dir") or "")
                    chosen = HUB.pick_file(title, initial)
                    self._json(200, {"ok": True, "path": chosen})
                elif path == "/hub/inspect-gguf":
                    self._json(200, HUB.inspect_gguf(str(body.get("main") or ""), str(body.get("ple") or "")))
                elif path == "/hub/import":
                    self._json(200, HUB.start_import(str(body.get("main") or ""), str(body.get("ple") or "")))
                elif path == "/hub/probe":
                    self._json(200, HUB.start_probe(str(body.get("model") or "")))
                elif path == "/hub/refresh-models":
                    self._json(200, {"ok": True, "models": HUB.list_models(refresh=True)})
                elif path == "/hub/open-folder":
                    which = str(body.get("target") or "logs")
                    folder = core.MODELS if which == "models" else (ROOT / "logs")
                    if os.name == "nt" and folder.exists():
                        os.startfile(str(folder))  # type: ignore[attr-defined]
                    self._json(200, {"ok": True})
                elif path == "/hub/shutdown":
                    self._json(200, {"ok": True, "message": "正在关闭 Strata 后台服务…"})

                    def _bye() -> None:
                        time.sleep(0.25)
                        HUB.stop_engine("已退出")
                        if HUB._shutdown_cb:
                            HUB._shutdown_cb()

                    threading.Thread(target=_bye, daemon=True).start()
                else:
                    self._json(404, {"error": "unknown hub endpoint"})
            else:
                self._json(405, {"error": "method not allowed"})
        except Exception as exc:
            self._json(400, {"error": str(exc)})

    def _proxy(self, path: str, query: str) -> None:
        with HUB.lock:
            port = HUB.engine_port
            st = HUB.state
            active = dict(HUB.active_params) if HUB.active_params else None

        if port is None or st not in ("ready", "starting"):
            if path == "/health":
                self._json(
                    200,
                    {
                        "status": st,
                        "loaded": False,
                        "model": (active or {}).get("model_name") or "",
                        "images": False,
                        "image_generation": False,
                        "max_context": (active or {}).get("ctx_int") or 0,
                        "hub": True,
                    },
                )
                return
            if path == "/metrics":
                self._json(200, HUB.idle_metrics_payload())
                return
            if path == "/mcp":
                self._json(200, {"servers": [], "tools": 0})
                return
            if path == "/config":
                self._json(404, {"error": {"message": "no active engine"}})
                return
            if path in ("/v1/models", "/models"):
                self._json(200, {"object": "list", "data": []})
                return
            if path == "/v1/status":
                self._json(200, {"loaded": False, "state": st, "model": ""})
                return
            self._json(503, {"error": {"message": "当前未启动模型，请先在「模型」页面选择并启动一个模型。"}})
            return

        # Proxy to internal serve/server.py
        req_len = int(self.headers.get("Content-Length") or "0")
        body = self.rfile.read(req_len) if req_len > 0 else None
        fwd_headers: dict[str, str] = {}
        for k, v in self.headers.items():
            kl = k.lower()
            if kl in HOP_BY_HOP or kl == "host":
                continue
            fwd_headers[k] = v
        # Auto-authorize same-origin local Web UI telemetry calls on first paint to avoid transient 401 toasts
        if (
            self._is_same_origin()
            and path in ("/metrics", "/mcp", "/config", "/settings", "/status", "/props", "/slots")
            and not any(k.lower() == "authorization" for k in fwd_headers)
        ):
            try:
                fwd_headers["Authorization"] = "Bearer " + core.read_api_key()
            except Exception:
                pass
        # Rewrite Origin/Referer only for verified same-origin Hub requests so internal server CSRF check matches port
        if self._is_same_origin():
            for hk in list(fwd_headers):
                if hk.lower() == "origin":
                    fwd_headers[hk] = f"http://127.0.0.1:{port}"
                elif hk.lower() == "referer":
                    fwd_headers[hk] = f"http://127.0.0.1:{port}/"
        fwd_headers["Host"] = f"127.0.0.1:{port}"
        target = path + (f"?{query}" if query else "")

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
        try:
            conn.request(self.command, target, body=body, headers=fwd_headers)
            resp = conn.getresponse()
        except Exception:
            conn.close()
            if path == "/health":
                self._json(200, {"status": st, "loaded": False, "model": (active or {}).get("model_name") or "", "hub": True})
                return
            if path == "/metrics":
                self._json(200, HUB.idle_metrics_payload())
                return
            if path == "/mcp":
                self._json(200, {"servers": [], "tools": 0})
                return
            self._json(503, {"error": {"message": "模型正在加载中，请稍候片刻再试。"}})
            return

        try:
            ctype = resp.getheader("Content-Type") or ""
            is_sse = "text/event-stream" in ctype.lower()
            raw_cl = resp.getheader("Content-Length")
            self.send_response(resp.status, resp.reason)
            for k, v in resp.getheaders():
                kl = k.lower()
                if kl in HOP_BY_HOP or kl == "content-length":
                    continue
                self.send_header(k, v)

            if is_sse or raw_cl is None:
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "close")
                self.close_connection = True
                self.end_headers()
                if self.command != "HEAD":
                    while True:
                        chunk = resp.read1(4096)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
            else:
                data = resp.read()
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        finally:
            conn.close()

    def _dispatch(self) -> None:
        parts = urllib.parse.urlsplit(self.path)
        path = parts.path or "/"
        query = parts.query or ""
        if path.startswith("/hub/"):
            self._handle_hub(path, query)
            return
        if self.command in ("GET", "HEAD") and self._serve_static(path):
            return
        self._proxy(path, query)

    def do_GET(self) -> None:
        self._dispatch()

    def do_HEAD(self) -> None:
        self._dispatch()

    def do_POST(self) -> None:
        self._dispatch()

    def do_DELETE(self) -> None:
        self._dispatch()

    def do_OPTIONS(self) -> None:
        self._dispatch()


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def hub_is_alive(host: str = HUB_HOST, port: int = HUB_PORT) -> bool:
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://{host}:{port}/hub/ping", timeout=1.0) as resp:
            return resp.status == 200 and json.load(resp).get("hub") == "strata-rdna3"
    except Exception:
        return False


def serve_forever(open_browser: bool = False) -> int:
    try:
        httpd = ReusableThreadingHTTPServer((HUB_HOST, HUB_PORT), HubHandler)
    except OSError as exc:
        print(f"[strata-hub] 无法监听 {HUB_HOST}:{HUB_PORT}：{exc}", flush=True)
        return 1

    tray = None

    def _stop_server() -> None:
        HUB._bg_stop.set()
        try:
            httpd.shutdown()
        finally:
            if tray is not None:
                try:
                    tray.stop()
                except Exception:
                    pass

    HUB._shutdown_cb = _stop_server

    if os.name == "nt" and os.environ.get("STRATA_NO_TRAY") != "1":
        try:
            from tray_icon import TrayIcon

            def _tray_open() -> None:
                __import__("webbrowser").open(f"http://{HUB_HOST}:{HUB_PORT}/")

            def _tray_open_logs() -> None:
                logs_dir = ROOT / "logs"
                logs_dir.mkdir(parents=True, exist_ok=True)
                os.startfile(str(logs_dir))

            def _tray_exit() -> None:
                HUB.stop_engine("已从托盘退出 Strata 后台")
                _stop_server()

            def _tray_status() -> str:
                st = HUB.state
                params = HUB.active_params or {}
                title = str(params.get("title") or params.get("model_name") or "模型")
                ctx = str(params.get("ctx") or "")
                label = f"{title} ({ctx})" if ctx else title
                if st == "ready":
                    return f"Strata · {label} 运行中"
                if st == "starting":
                    return f"Strata · 正在加载 {label}…"
                if st == "stopping":
                    return "Strata · 正在停止并释放显存…"
                if st == "importing":
                    return "Strata · 正在导入模型…"
                if st == "error":
                    return "Strata · 启动失败"
                return "Strata · 未加载模型"

            def _tray_active() -> bool:
                return bool(HUB.active_params) and HUB.state in ("starting", "ready")

            tray = TrayIcon(
                on_open=_tray_open,
                on_stop_model=lambda: HUB.stop_engine("已从托盘停止服务"),
                on_exit=_tray_exit,
                get_status=_tray_status,
                is_model_active=_tray_active,
                on_open_logs=_tray_open_logs,
            )
            tray.start()
        except Exception as exc:
            print(f"[strata-hub] 系统托盘初始化失败（忽略）：{exc}", flush=True)
            tray = None

    if open_browser:
        url = f"http://{HUB_HOST}:{HUB_PORT}/#models"
        threading.Timer(0.35, lambda: __import__("webbrowser").open(url)).start()

    print(f"[strata-hub] Strata RDNA3 Web Control Center listening at http://{HUB_HOST}:{HUB_PORT}/", flush=True)
    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        if tray is not None:
            try:
                tray.stop()
            except Exception:
                pass
        HUB.stop_engine("已退出")
        HUB._bg_stop.set()
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(serve_forever(open_browser="--open" in sys.argv))
