#!/usr/bin/env python3
"""Isolated, opt-in Windows A/B acceptance run for Swift or the local GSQ model configured by deploy/core.py."""
import argparse
import ast
import csv
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

DEPLOY_CORE = Path(r"D:\AI-Deploy\Strata-rdna3\core.py")
BASELINE_MIB = 2048
CONTEXT = 262144
MTP = 4
def prompt_for_round(index):
    """Vary every prompt while cycling arithmetic, code, and Chinese reasoning tasks."""
    n = index + 3
    if index % 3 == 0:
        a, b, c = 187 + index, 23 + index, 419 + index
        return f"请用中文解答：{a} × {b} + {c} 等于多少？写出算式和结果。"
    if index % 3 == 1:
        return (f"Explain this Python function briefly and calculate f({n}): "
                "def f(n): return sum(i*i for i in range(n))")
    return f"用中文说明固定随机种子如何帮助第 {index + 1} 轮推理 A/B 验收，并给一个简短例子。"


def workload_prompt_for_round(index):
    kind = index % 3
    if kind == 0:
        capacity = 3 + index // 3
        return (f"用 Python 实现一个容量为 {capacity} 的 LRUCache，提供 get(key) 和 put(key, value)。"
                "请说明数据结构与 O(1) 操作方式，给出可运行的完整实现，并附 unittest 边界测试：容量、更新已有键、"
                "最近访问改变淘汰顺序、淘汰最久未访问项、读取不存在键、非法容量。解释每个测试验证的行为，"
                "并说明复杂度、常见实现错误和测试如何发现这些错误；回答目标约 300–1500 tokens。")
    if kind == 1:
        delta = 5 + index
        total = 37 + 5 * index
        return (f"应用题：仓库有甲、乙、丙三类零件共 {total} 件。甲比乙多 {delta} 件，丙的数量是乙的 2 倍。"
                "请设未知数，列方程，逐步推导三类数量，代回检查总数和两个关系；再说明如果总数少报 1 件，"
                "哪些约束会首先暴露矛盾，并给出独立核算步骤。请用中文写清推理，不要只报答案，目标约 300–1500 tokens。")
    marker = f"ARCHIVE-7Q4M-{index:04d}-29ZX"
    rows = []
    for n in range(48):
        if n == 23:
            fact = f"The sealed record marker is {marker}; its retrieval code is RAVEN-6-2-9."
        else:
            fact = f"The routine reference code is REF-{n:02d}-{(n * 7 + index) % 31:02d}; no sealed marker is assigned."
        rows.append(
            f"Document {n:02d} — Quarterly facilities archive. {fact} "
            "This entry describes ordinary maintenance scheduling, inventory reconciliation, and handoff procedures. "
            "Technicians verify dates against the weekly ledger, record who checked each item, and keep unresolved "
            "requests in a separate queue until a supervisor signs the release. Similar entries may repeat these "
            "general instructions, but their reference codes and operational details are not interchangeable. "
            "When summarizing this document, preserve exact identifiers and do not infer a missing code from nearby "
            "records. The archive is intentionally repetitive because it combines several months of routine reports."
        )
    return (f"从以下重复度较高的档案中检索唯一标记 {marker} 对应的 retrieval code。请先给出精确 code，"
            "再说明匹配记录、检索步骤、为何相似编号不符合，以及如何复核唯一性；不要根据相似编号猜测。"
            "回答目标约 300–1500 tokens。\n\n" + "\n\n".join(rows))


def task_name(index, suite):
    if suite == "workload":
        return ("lru-boundaries", "chinese-logic", "document-retrieval")[index % 3]
    return ("arithmetic-zh", "python-code", "chinese-reasoning")[index % 3]


def prompt_for_suite(index, suite):
    return workload_prompt_for_round(index) if suite == "workload" else prompt_for_round(index)


def arm_metadata(cfg, env):
    args = cfg["args"]
    return {"exe": cfg["exe"], "cwd": cfg.get("cwd"),
            "reserve_mib": int(args[args.index("--vram-reserve-mib") + 1]),
            "expert_cache_budget_blobs": args[args.index("--expert-cache") + 1] if "--expert-cache" in args else None,
            "suffix_draft": args[args.index("--suffix-draft") + 1] if "--suffix-draft" in args else None,
            "iq3_down16": env.get("STRATA_GFX1100_IQ3_DOWN16") == "1",
            "gsq_down16": env.get("STRATA_GFX1100_GSQ_DOWN16") == "1",
            "exp_mode": env.get("STRATA_EXP_MODE"), "spec_cost": env.get("STRATA_SPEC_COST") == "1"}
WARMUP = "请用两句话解释为什么天空通常是蓝色的。"
SENSITIVE_ENV = ("STRATA_API_KEY", "STRATA_MONITOR_KEY", "OPENAI_API_KEY")
LOG_METRICS = {
    "expert_cache_slots": re.compile(r"expert cache (\d+) slots,", re.I),
    "zero_doorbell": re.compile(r"100% VRAM resident: zero-doorbell graph", re.I),
    "iq3_down16": re.compile(r"IQ3_S 16-lane down", re.I),
    "gsq_mixed_down16": re.compile(r"GSQ mixed 16-lane down", re.I),
    "non_finite_logits": re.compile(r"non[- ]finite logits?", re.I),
    "vram_free_mib": re.compile(r"(-?\d+) MiB of VRAM free with everything loaded", re.I),
}
GSQ_MODEL_KEY = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-PLE-Q8_0"
GSQ_MODEL_NAME = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-PLE-Q8_0"


def supported_model(model_key, model_name):
    """Accept existing Swift configs or the one explicitly identified local GSQ config."""
    return ("swift" in model_name.casefold() or
            (model_key == GSQ_MODEL_KEY and model_name == GSQ_MODEL_NAME))


def strata_pids():
    if os.name != "nt":
        raise RuntimeError("此工具只支持 Windows；无法安全检查 strata.exe 进程。")
    result = subprocess.run(["tasklist.exe", "/FO", "CSV", "/NH"], capture_output=True,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                            text=True, errors="replace", check=True)
    return {int(row[1].strip()) for row in csv.reader(result.stdout.splitlines())
            if len(row) > 1 and row[0].strip().casefold() == "strata.exe" and row[1].strip().isdigit()}


def existing_strata():
    return bool(strata_pids())


def free_loopback_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def engine_has_marker(engine, marker):
    carry = b""
    with Path(engine).open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                return False
            data = carry + chunk
            if marker in data:
                return True
            carry = data[-(len(marker) - 1):]


@lru_cache(maxsize=8)
def engine_has_iq3_down(engine):
    return engine_has_marker(engine, b"STRATA_GFX1100_IQ3_DOWN16")


def load_core(path=DEPLOY_CORE):
    """Read only core's path/env constants and config() definition; skip all top-level side effects."""
    import types
    tree = ast.parse(Path(path).read_text(encoding="utf-8-sig"), filename=str(path))
    names = {"ROOT", "MODELS", "FRONT", "ROC", "PY", "ENV"}
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets):
            nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name == "config":
            nodes.append(node)
    found = {t.id for n in nodes if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    if not names.issubset(found) or not any(isinstance(n, ast.FunctionDef) and n.name == "config" for n in nodes):
        raise RuntimeError("core.py 缺少预期的配置定义")
    module = types.SimpleNamespace(Path=Path, os=os, sys=sys, json=json, re=__import__("re"), __file__=str(path))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), vars(module))
    return module


def candidate_config(core, model_key, mode, value, workdir, engine=None, baseline_reserve=BASELINE_MIB,
                     fixed_slots=None, no_suffix_draft=False):
    cfg = core.config(model_key, ctx=CONTEXT, spec=MTP, effort="xhigh")
    if not supported_model(model_key, cfg["model_name"]):
        raise RuntimeError("仅支持 Swift 或指定的 GSQ 模型：" + cfg["model_name"])
    cfg = dict(cfg)
    cfg["args"] = list(cfg["args"])
    args = cfg["args"]
    if engine is not None:
        cfg["exe"] = str(Path(engine).resolve())
        cfg["cwd"] = str(Path(engine).resolve().parent)
    if "--max-context" not in args or args[args.index("--max-context") + 1] != str(CONTEXT):
        raise RuntimeError("部署配置没有保留 262144 上下文")
    if "--spec" not in args or args[args.index("--spec") + 1] != str(MTP):
        raise RuntimeError("部署配置没有保留 MTP4")
    if "--vram-reserve-mib" not in args:
        raise RuntimeError("core 配置缺少 --vram-reserve-mib")
    args[args.index("--vram-reserve-mib") + 1] = str(baseline_reserve)
    if fixed_slots is not None:
        if fixed_slots <= 0 or "--expert-cache" not in args:
            raise ValueError("--fixed-slots 必须为正数，且 core 配置须包含 --expert-cache")
        args[args.index("--expert-cache") + 1] = str(fixed_slots)
    if no_suffix_draft:
        if "--suffix-draft" in args:
            args[args.index("--suffix-draft") + 1] = "0"
        else:
            args.extend(("--suffix-draft", "0"))
    cfg["cache_dir"] = str(workdir / "cache")
    cfg["pin_dir"] = str(workdir / "pins")
    cfg["log"] = str(workdir / "worker.log")
    env = dict(core.ENV)
    for key in SENSITIVE_ENV:
        env.pop(key, None)
    for key in ("STRATA_SPEC_COST", "STRATA_EXP_MODE"):
        env.pop(key, None)
    env.pop("STRATA_GFX1100_IQ3_DOWN16", None)
    env.pop("STRATA_GFX1100_GSQ_DOWN16", None)
    env["STRATA_DATA_DIR"] = str(workdir / "data")
    if mode == "reserve-mib":
        if value <= 0:
            raise ValueError("--reserve-mib 必须大于 0")
        args[args.index("--vram-reserve-mib") + 1] = str(value)
    elif mode == "exp-mode":
        if not 0 <= value <= 9:
            raise ValueError("--exp-mode 必须在 0..9")
        env["STRATA_EXP_MODE"] = str(value)
    elif mode == "spec-cost":
        env["STRATA_SPEC_COST"] = "1"
    elif mode in ("iq3-down", "combined", "iq3-aa", "gsq-mixed"):
        if engine is None or not Path(engine).is_file():
            raise ValueError("IQ3 down16 实验必须配合存在的 --engine 可执行文件")
        if not engine_has_iq3_down(engine):
            raise ValueError("--engine 未包含 STRATA_GFX1100_IQ3_DOWN16 标记，无法确认支持此候选")
        if mode == "gsq-mixed":
            if model_key != GSQ_MODEL_KEY or cfg["model_name"] != GSQ_MODEL_NAME:
                raise ValueError("--gsq-mixed 仅支持 --model-key GSQ")
            if not engine_has_marker(engine, b"STRATA_GFX1100_GSQ_DOWN16"):
                raise ValueError("--engine 未包含 STRATA_GFX1100_GSQ_DOWN16 标记")
            env["STRATA_GFX1100_IQ3_DOWN16"] = "1"
            env["STRATA_GFX1100_GSQ_DOWN16"] = "1"
        if mode == "combined":
            args[args.index("--vram-reserve-mib") + 1] = str(value)
        if mode != "iq3-aa":
            env["STRATA_GFX1100_IQ3_DOWN16"] = "1"
    else:
        raise ValueError("未知候选参数")
    cfg["env"] = {"STRATA_ARENA_PIN_GIB": "8"}
    return cfg, env


def request_json(opener, url, payload=None, timeout=30):
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with opener.open(req, timeout=timeout) as response:
        return json.load(response)


def stream_completion(opener, base, model, seed, prompt, *, max_tokens=None):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "reasoning_effort": "xhigh", "seed": seed, "temperature": 0,
            "top_p": 1, "stream": True, "stream_options": {"include_usage": True}}
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    req = urllib.request.Request(base + "/v1/chat/completions",
                                 json.dumps(body, ensure_ascii=False).encode("utf-8"),
                                 {"Content-Type": "application/json"})
    answer, reasoning, usage, timing, finish, done = [], [], {}, {}, None, False
    started = time.perf_counter()
    with opener.open(req, timeout=900) as response:
        for raw in response:
            if not raw.startswith(b"data:"):
                continue
            item = raw[5:].strip()
            if item == b"[DONE]":
                done = True
                break
            obj = json.loads(item)
            if obj.get("error"):
                raise RuntimeError("推理 API 返回错误")
            usage = obj.get("usage") or usage
            timing = obj.get("timings") or timing
            for choice in obj.get("choices", []):
                delta = choice.get("delta", {})
                if delta.get("content"):
                    answer.append(delta["content"])
                if delta.get("reasoning_content"):
                    reasoning.append(delta["reasoning_content"])
                finish = choice.get("finish_reason") or finish
    elapsed = time.perf_counter() - started
    answer_text = "".join(answer)
    if not answer_text.strip():
        raise RuntimeError("推理返回空答案，拒绝生成有效哈希或计分")
    return {"seed": seed, "answer_sha256": hashlib.sha256(answer_text.encode()).hexdigest(),
            "reasoning_sha256": hashlib.sha256("".join(reasoning).encode()).hexdigest(),
            "finish": finish, "sse_done": done, "usage": usage, "timings": timing,
            "elapsed_s": elapsed}


def parse_worker_metrics(path):
    if not path.is_file():
        raise RuntimeError("缺少隔离 worker.log，无法核实资源与驻留状态")
    text = path.read_text(encoding="utf-8", errors="replace")
    slots = LOG_METRICS["expert_cache_slots"].findall(text)
    free = LOG_METRICS["vram_free_mib"].findall(text)
    if not slots or not free:
        raise RuntimeError("worker.log 缺少 expert cache slots 或加载完成后的 VRAM free 记录")
    slots_n, free_n = int(slots[-1]), int(free[-1])
    if slots_n <= 0 or free_n < 0:
        raise RuntimeError("worker.log 的 expert cache 或 VRAM free 值无效")
    zero_match = LOG_METRICS["zero_doorbell"].search(text)
    down_match = LOG_METRICS["iq3_down16"].search(text)
    gsq_match = LOG_METRICS["gsq_mixed_down16"].search(text)
    non_finite = LOG_METRICS["non_finite_logits"].search(text)
    return {"expert_cache_slots": slots_n, "zero_doorbell": zero_match.group(0) if zero_match else None,
            "iq3_down16": down_match.group(0) if down_match else None,
            "gsq_mixed_down16": gsq_match.group(0) if gsq_match else None,
            "non_finite_logits": non_finite.group(0) if non_finite else None, "vram_free_mib": free_n}


def arm_once(core, arm_name, round_no, seed, prompt, run_dir, cfg, env, iq3_required=False):
    if existing_strata():
        raise RuntimeError("检测到 strata.exe；本臂拒绝启动，未触碰现有进程。")
    port = free_loopback_port()
    run_dir.mkdir()
    cfg_path = run_dir / "config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    env.update(cfg["env"])
    dll_dirs = [Path(core.PY).parent, Path(core.ROC) / "bin", Path(core.ROC) / "lib", Path(cfg["exe"]).parent]
    env["PATH"] = os.pathsep.join([*(str(x) for x in dll_dirs), env.get("PATH", "")])
    base = "http://127.0.0.1:" + str(port)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with (run_dir / "frontend.log").open("wb", buffering=0) as log:
        cmd = [str(core.PY), "-B", "-X", "utf8", "-u", "-m", "serve.server", "--engine", "strata",
               "--config", str(cfg_path), "--host", "127.0.0.1", "--port", str(port), "--offline",
               "--no-api-key", "--parallel", "1"]
        before_pids = strata_pids()
        proc = subprocess.Popen(cmd, cwd=str(core.FRONT), env=env, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            deadline = time.monotonic() + 300
            status = None
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError("本工具启动的隔离服务提前退出")
                try:
                    status = request_json(opener, base + "/v1/status", timeout=3)
                    if status.get("loaded"):
                        break
                except (OSError, ValueError, urllib.error.URLError):
                    pass
                time.sleep(1)
            if not status or not status.get("loaded"):
                raise RuntimeError("隔离 Swift 服务未能就绪")
            model = request_json(opener, base + "/v1/models")["data"][0]["id"]
            warm = stream_completion(opener, base, model, 7, WARMUP)
            if warm["finish"] != "stop" or not warm["sse_done"]:
                raise RuntimeError("隔离服务热身未完整结束")
            result = stream_completion(opener, base, model, seed, prompt)
            status = request_json(opener, base + "/v1/status")
            if result["finish"] != "stop" or not result["sse_done"]:
                raise RuntimeError("请求未以完整 stop 结束")
            if not result["usage"].get("completion_tokens") or not result["answer_sha256"]:
                raise RuntimeError("答案为空或 API 未报告 completion token 数")
            predicted_n = result["timings"].get("predicted_n")
            predicted_ms = result["timings"].get("predicted_ms")
            if not isinstance(predicted_n, (int, float)) or not isinstance(predicted_ms, (int, float)) or predicted_n <= 0 or predicted_ms <= 0:
                raise RuntimeError("缺少有效 timings.predicted_n/predicted_ms，拒绝计分")
            if int(predicted_n) != int(result["usage"]["completion_tokens"]):
                raise RuntimeError("API completion_tokens 与 engine predicted_n 不一致")
            result["decode_tok_s"] = predicted_n / (predicted_ms / 1000.0)
            result["prompt_sha256"] = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            result["worker_metrics"] = parse_worker_metrics(Path(cfg["log"]))
            if result["worker_metrics"]["non_finite_logits"]:
                raise RuntimeError("worker.log 出现 non-finite logits，拒绝通过")
            if iq3_required and not result["worker_metrics"]["iq3_down16"]:
                raise RuntimeError("候选 worker.log 未出现 'IQ3_S 16-lane down'，新路径未生效")
            if env.get("STRATA_GFX1100_GSQ_DOWN16") == "1" and not result["worker_metrics"]["gsq_mixed_down16"]:
                raise RuntimeError("候选 worker.log 未出现 'GSQ mixed 16-lane down'，新路径未生效")
            result["vram"] = status.get("vram")
            result["machine_gpu"] = (status.get("machine") or {}).get("gpu")
            result["resident"] = {"loaded": status.get("loaded"), "uptime_s": status.get("uptime_s"),
                                   "model": status.get("model"), "context": status.get("context")}
            result["configuration"] = arm_metadata(cfg, env)
            return result
        finally:
            if proc.poll() is None:
                subprocess.run(["taskkill.exe", "/PID", str(proc.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("taskkill 后无法确认本工具启动的前端已退出") from exc
            deadline = time.monotonic() + 20
            owned_engine_pids = set()
            while time.monotonic() < deadline:
                current = strata_pids()
                owned_engine_pids.update(current - before_pids)
                if not (owned_engine_pids & current):
                    time.sleep(1.0)
                    current = strata_pids()
                    owned_engine_pids.update(current - before_pids)
                    if not (owned_engine_pids & current):
                        break
                time.sleep(0.25)
            else:
                raise RuntimeError("taskkill 后 20 秒内本轮新启动的 strata.exe 未全部退出")


def grade(records, candidate_mode=None, require_fixed_slots=False):
    if any((r.get("worker_metrics") or {}).get("non_finite_logits") for r in records):
        return False, "出现 non-finite logits，拒绝通过"
    baseline = [r for r in records if r["arm"] == "baseline"]
    candidate = [r for r in records if r["arm"] == "candidate"]
    if len(baseline) != len(candidate) or len(baseline) < 3:
        return False, "样本不足"
    for left, right in zip(baseline, candidate):
        if (left["seed"] != right["seed"] or left["prompt_sha256"] != right["prompt_sha256"] or
                left["usage"].get("completion_tokens") != right["usage"].get("completion_tokens") or
                any(left[k] != right[k] for k in ("answer_sha256", "reasoning_sha256"))):
            return False, "答案或 reasoning 哈希不一致"
        if candidate_mode in ("iq3-down", "fixed-slots", "gsq-mixed") and not right.get("worker_metrics", {}).get("iq3_down16"):
            return False, "候选未由 worker.log 证实使用 IQ3_S 16-lane down 路径"
        if candidate_mode == "gsq-mixed" and not right.get("worker_metrics", {}).get("gsq_mixed_down16"):
            return False, "候选未由 worker.log 证实使用 GSQ mixed 16-lane down 路径"
        if require_fixed_slots:
            left_slots = (left.get("worker_metrics") or {}).get("expert_cache_slots")
            right_slots = (right.get("worker_metrics") or {}).get("expert_cache_slots")
            if not left_slots or not right_slots or left_slots != right_slots:
                return False, "配对实际 expert cache slots 缺失或不一致"
    if candidate_mode == "aa":
        return False, "A/A 自复现对照：不进行优化通过判定"
    ratios = [c["decode_tok_s"] / b["decode_tok_s"] for b, c in zip(baseline, candidate)]
    med = statistics.median(ratios)
    wins = sum(ratio > 1.0 for ratio in ratios)
    base_n = sum(b["timings"]["predicted_n"] for b in baseline)
    cand_n = sum(c["timings"]["predicted_n"] for c in candidate)
    base_ms = sum(b["timings"]["predicted_ms"] for b in baseline)
    cand_ms = sum(c["timings"]["predicted_ms"] for c in candidate)
    weighted_ratio = (cand_n / cand_ms) / (base_n / base_ms)
    if med < 1.03 or weighted_ratio <= 1.0 or wins < (2 * len(ratios) + 2) // 3:
        return False, "提速不达标或不稳定（中位数须至少 +3%，加权提升且至少三分之二配对胜出）"
    return True, "通过"


def planned_arm(core, a, mode, value, arm, workdir):
    def config(*args, **kwargs):
        kwargs["no_suffix_draft"] = a.no_suffix_draft
        return candidate_config(*args, **kwargs)
    if mode == "combined":
        if arm == "baseline":
            return config(core, a.model_key, "reserve-mib", BASELINE_MIB, workdir,
                                    baseline_reserve=BASELINE_MIB)
        return config(core, a.model_key, "combined", 768, workdir, engine=a.engine)
    if mode == "iq3-down":
        if a.aa:
            return config(core, a.model_key, "iq3-aa", 1, workdir, engine=a.engine,
                                    baseline_reserve=a.baseline_reserve_mib, fixed_slots=a.fixed_slots)
        if arm == "baseline" and a.deployed_baseline:
            return config(core, a.model_key, "reserve-mib", a.baseline_reserve_mib,
                                    workdir, baseline_reserve=a.baseline_reserve_mib,
                                    fixed_slots=a.fixed_slots)
        if arm == "baseline":
            return config(core, a.model_key, "reserve-mib", a.baseline_reserve_mib,
                                    workdir, engine=a.engine, baseline_reserve=a.baseline_reserve_mib,
                                    fixed_slots=a.fixed_slots)
        return config(core, a.model_key, "iq3-down", 1, workdir, engine=a.engine,
                                baseline_reserve=a.baseline_reserve_mib, fixed_slots=a.fixed_slots)
    if mode == "gsq-mixed":
        fixed = {"fixed_slots": a.fixed_slots}
        if arm == "baseline" and a.deployed_baseline:
            return config(core, a.model_key, "reserve-mib", a.baseline_reserve_mib,
                          workdir, baseline_reserve=a.baseline_reserve_mib, **fixed)
        if arm == "baseline":
            return config(core, a.model_key, "reserve-mib", a.baseline_reserve_mib,
                          workdir, engine=a.engine, baseline_reserve=a.baseline_reserve_mib, **fixed)
        return config(core, a.model_key, "gsq-mixed", 1, workdir, engine=a.engine,
                      baseline_reserve=a.baseline_reserve_mib, **fixed)
    if arm == "baseline":
        return config(core, a.model_key, "reserve-mib", a.baseline_reserve_mib,
                                workdir, baseline_reserve=a.baseline_reserve_mib)
    return config(core, a.model_key, mode, value, workdir,
                            baseline_reserve=a.baseline_reserve_mib)


def arm_workdir(root, arm_name, round_no, seed):
    return root / (arm_name + "-round-%03d-seed-%d" % (round_no, seed))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-key", help="供 core.config 使用的模型目录名；支持 Swift 或 GSQ（Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-PLE-Q8_0）")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--reserve-mib", type=int)
    group.add_argument("--exp-mode", type=int, choices=(9,))
    group.add_argument("--spec-cost", action="store_true")
    group.add_argument("--iq3-down", action="store_true")
    group.add_argument("--gsq-mixed", action="store_true")
    group.add_argument("--combined", action="store_true",
                       help="对比部署引擎 2048 MiB/OFF 与 --engine 768 MiB/ON")
    p.add_argument("--engine", type=Path, help="IQ3 down16 实验引擎；用于 --iq3-down、--combined 或 --gsq-mixed")
    p.add_argument("--deployed-baseline", action="store_true", help="仅与 --iq3-down 配合；部署 exe 对比新引擎")
    p.add_argument("--aa", action="store_true", help="仅与 --iq3-down 配合；两臂同一新引擎且均关闭 IQ3 开关")
    p.add_argument("--no-suffix-draft", action="store_true", help="诊断：两侧追加 --suffix-draft 0；默认配置不变")
    p.add_argument("--baseline-reserve-mib", type=int, choices=(768, 1024, 2048), default=BASELINE_MIB)
    p.add_argument("--fixed-slots", type=int, help="仅配合 --iq3-down；设置两侧 --expert-cache 最大专家 blob 个数；实际槽数从日志读取")
    p.add_argument("--suite", choices=("default", "workload"), default="default")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--output", type=Path, default=Path.cwd() / ("win-swift-ab-" + time.strftime("%Y%m%d-%H%M%S")))
    p.add_argument("--run", action="store_true", help="明确授权启动本工具自己的隔离推理服务")
    a = p.parse_args(argv)
    if not a.model_key:
        p.error("必须提供 --model-key")
    if a.rounds < 3:
        p.error("--rounds 至少为 3")
    mode, value = (("reserve-mib", a.reserve_mib) if a.reserve_mib is not None else
                   ("exp-mode", a.exp_mode) if a.exp_mode is not None else
                   ("spec-cost", 1) if a.spec_cost else
                   ("iq3-down", 1) if a.iq3_down else ("gsq-mixed", 1) if a.gsq_mixed else ("combined", 768))
    if a.engine is not None and not a.engine.is_file():
        p.error("--engine 文件不存在")
    if mode in ("iq3-down", "combined", "gsq-mixed") and a.engine is None:
        p.error("--iq3-down 必须配合 --engine")
    if mode not in ("iq3-down", "combined", "gsq-mixed") and a.engine is not None:
        p.error("--engine 仅与 --iq3-down、--combined 或 --gsq-mixed 配合使用")
    if a.aa and mode != "iq3-down":
        p.error("--aa 仅配合 --iq3-down")
    if a.deployed_baseline and mode not in ("iq3-down", "gsq-mixed"):
        p.error("--deployed-baseline 仅配合 --iq3-down 或 --gsq-mixed")
    if a.deployed_baseline and a.aa:
        p.error("--deployed-baseline 与 --aa 不能同时使用")
    if a.fixed_slots is not None and mode not in ("iq3-down", "gsq-mixed"):
        p.error("--fixed-slots 仅用于 --iq3-down 或 --gsq-mixed")
    if mode == "gsq-mixed" and a.model_key != GSQ_MODEL_KEY:
        p.error("--gsq-mixed 仅与 --model-key GSQ 同用")
    if mode == "combined" and a.baseline_reserve_mib != BASELINE_MIB:
        p.error("--combined 固定比较基线 reserve 2048 与候选 768")
    core = load_core()
    # Validate config and model identity on dry-run too; no files are created.
    if not a.run:
        cfg = core.config(a.model_key, ctx=CONTEXT, spec=MTP, effort="xhigh")
        if not supported_model(a.model_key, cfg["model_name"]):
            raise SystemExit("仅支持 Swift 或指定的 GSQ 模型")
        baseline_cfg, baseline_env = planned_arm(core, a, mode, value, "baseline",
            Path(tempfile.gettempdir()) / "win-swift-ab-dry-baseline")
        candidate_cfg, candidate_env = planned_arm(core, a, mode, value, "candidate",
            Path(tempfile.gettempdir()) / "win-swift-ab-dry-candidate")
        plan = {"baseline": arm_metadata(baseline_cfg, baseline_env),
                "candidate": arm_metadata(candidate_cfg, candidate_env)}
        print(json.dumps({"dry_run": True, "model": cfg["model_name"], "context": CONTEXT,
                          "reasoning_effort": "xhigh", "mtp": MTP, "suite": a.suite, "arms": plan,
                          "candidate_mode": mode, "deployed_baseline": a.deployed_baseline,
                          "aa": a.aa, "no_suffix_draft": a.no_suffix_draft,
                          "fixed_slots_budget_blobs": a.fixed_slots, "rounds": a.rounds,
                          "would_start_service": False}, ensure_ascii=False, indent=2))
        return 0
    a.output.mkdir(parents=True, exist_ok=False)
    arms_dir = a.output / "arms"
    arms_dir.mkdir()
    records = []
    for i in range(a.rounds):
        seed = 42000 + i
        prompt = prompt_for_suite(i, a.suite)
        order = ("baseline", "candidate") if i % 2 == 0 else ("candidate", "baseline")
        for arm in order:
            run_dir = arm_workdir(arms_dir, arm, i + 1, seed)
            arm_cfg, arm_env = planned_arm(core, a, mode, value, arm, run_dir)
            iq3_required = mode in ("iq3-down", "combined", "gsq-mixed") and not a.aa and arm == "candidate"
            row = arm_once(core, arm, i + 1, seed, prompt, run_dir, arm_cfg, arm_env, iq3_required)
            row["arm"] = arm
            row["round"] = i + 1
            row["suite"] = a.suite
            row["task"] = task_name(i, a.suite)
            records.append(row)
            (a.output / "results.json").write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    grade_mode = "aa" if a.aa else "fixed-slots" if a.fixed_slots is not None and mode != "gsq-mixed" else mode
    ok, reason = grade(records, candidate_mode=grade_mode, require_fixed_slots=a.fixed_slots is not None)
    summary = {"passed": ok, "reason": reason, "candidate_mode": mode,
               "baseline_reserve_mib": BASELINE_MIB if mode == "combined" else a.baseline_reserve_mib,
               "suite": a.suite, "fixed_slots_budget_blobs": a.fixed_slots, "aa": a.aa,
               "no_suffix_draft": a.no_suffix_draft,
               "deployed_baseline": a.deployed_baseline,
               "candidate": {"mode": mode, "value": value}, "rounds": a.rounds,
               "engine": str(a.engine.resolve()) if a.engine else None,
               "arm_configurations": [r["configuration"] for r in records],
               "context": CONTEXT, "mtp": MTP, "reasoning_effort": "xhigh"}
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if ok else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, KeyError, IndexError) as exc:
        raise SystemExit("FAIL CLOSED: " + str(exc))
