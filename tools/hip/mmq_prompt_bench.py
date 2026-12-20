"""Probe uncached Chinese retrieval on one local Strata HIP engine, without starting HTTP.

Supply the deployment root (containing runtime/ and frontend/), a native model
folder and a new output path. Compare read_tps, not decode rates for short IDs.
"""
import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import NamedTuple, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import strata_tokenizer

TIMEOUT_S = 720
SEEDS = (518, 519, 520)
CITIES = ("广州", "上海", "成都", "郑州", "杭州", "苏州")
HEAD = ("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>user\n第")
TAIL = ("\n请只输出复核单上的六位最终出库编号，不要解释。<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>")
MARKER = "\n复核单：本批最终出库编号为"
ROUTE_ENV = {
    "default": {},
    "mmq": {"STRATA_PF_F16": "0", "STRATA_PF_FUSED": "0"},
    "quad": {"STRATA_PF_F16_QUAD": "128"},
}

class ProtocolError(RuntimeError):
    pass

class Model(NamedTuple):
    pack: Path
    native: Path
    mtp: Path
    ple: Optional[Path]

def validate_tokens(n):
    if not 1024 <= n <= 262080:
        raise ValueError("tokens must be in 1024..262080")
    return n

def build_prompt(seed, n, encode):
    if seed not in SEEDS:
        raise ValueError(f"seed must be one of {SEEDS}")
    r = random.Random(seed)
    expected = str(r.randrange(100000, 999999))
    head = encode(HEAD + str(seed) + "批物流收据。查找复核单上唯一的最终出库编号。\n")
    tail = encode(TAIL)
    marker = encode(MARKER + expected + "。\n")
    size = n - len(head) - len(tail) - len(marker)
    if size < 1:
        raise ValueError("token budget too small for prompt")
    pos = int(size * (0.12, 0.51, 0.88)[seed - 518])
    buf = []
    row = 0
    while len(buf) < size:
        lines = []
        for _ in range(512):
            row += 1
            lines.append(
                f"记录{row}：{r.choice(CITIES)}仓库收到物料{r.randrange(1000, 9999)}，"
                f"数量{r.randrange(10, 900)}箱，临时流水号{r.randrange(100000, 999999)}。\n"
            )
        buf.extend(encode("".join(lines)))
    ids = head + buf[:pos] + marker + buf[pos:size] + tail
    if len(ids) != n:
        raise ValueError(f"prompt token length {len(ids)} != {n}")
    return ids, expected

def load_tokenizer(pack):
    tdir = Path(pack) / "tokenizer"
    if not tdir.is_dir():
        tdir = Path(pack)
    def load(name):
        return json.loads((tdir / name).read_text(encoding="utf8"))
    vocab = load("vocab.json")
    tokens = [None] * len(vocab)
    for token, i in vocab.items():
        tokens[i] = token
    cfg = load("tokenizer.json")
    merges = (tdir / "merges.txt").read_text(encoding="utf8").split("\n")
    return strata_tokenizer.Tokenizer(tokens, merges, load("token_type.json"), cfg["pre"], cfg["special_ids"])

def resolve_model(model_dir, ple=None):
    d = Path(model_dir)
    if (d / "pack").is_dir() and (d / "trunk.gguf").is_file() and (d / "mtp").exists():
        pack, native, mtp = d / "pack", d / "trunk.gguf", d / "mtp"
    elif (d / "gsq-native-pack").is_dir() and (d / "qwen4-gsq-trunk40.gguf").is_file():
        pack, native, mtp = d / "gsq-native-pack", d / "qwen4-gsq-trunk40.gguf", d / "mtp-q4-from-gsq"
    elif d.name == "gsq-native-pack" and (d / "tokenizer").is_dir() and (d.parent / "qwen4-gsq-trunk40.gguf").is_file():
        pack, native, mtp = d, d.parent / "qwen4-gsq-trunk40.gguf", d.parent / "mtp-q4-from-gsq"
    else:
        raise FileNotFoundError(f"unrecognized model layout: {d}")
    if not mtp.exists():
        raise FileNotFoundError(f"missing mtp: {mtp}")
    ple_path = Path(ple) if ple else None
    if ple_path is not None:
        if not ple_path.is_file():
            raise FileNotFoundError(f"missing ple: {ple_path}")
    else:
        candidates = (d.parent / "ple.gguf",) if d.name == "gsq-native-pack" else (d / "ple.gguf",)
        for cand in candidates:
            if cand.is_file():
                ple_path = cand
                break
    return Model(pack, native, mtp, ple_path)

def build_engine_args(engine, deployment, model, tokens):
    args = [str(engine), "--serve", "--pack", str(model.pack), "--native", str(model.native),
            "--native-dense-gguf", str(model.native)]
    if model.ple:
        args += ["--ple-gguf", str(model.ple)]
    max_context = 131072 if tokens <= 131072 - 32 else 262144
    args += ["--expert-profile", str(deployment / "frontend/data/qwen4-prior-profile.bin"),
             "--mtp", str(model.mtp), "--mtp-draft-vocab", str(deployment / "frontend/data/draft_vocab.bin"),
             "--expert-cache", "auto", "--prefill", "6144", "--max-context", str(max_context),
             "--kv", "int8", "--vram-reserve-mib", "2048", "--kv-grow",
             "--conversation-cache-slots", "0", "--spec", "4", "--spec-min-p", "0.5",
             "--mtp-q4", "proj", "--suffix-draft", "0"]
    return args

def build_env(deployment, state, route):
    if route not in ROUTE_ENV:
        raise ValueError(f"unknown route: {route}")
    keep = {"SYSTEMROOT", "WINDIR", "TEMP", "TMP", "USERPROFILE", "LOCALAPPDATA",
            "APPDATA", "PROGRAMDATA", "PROGRAMFILES", "PROCESSOR_ARCHITECTURE",
            "NUMBER_OF_PROCESSORS", "COMSPEC", "SYSTEMDRIVE"}
    env = {k: v for k, v in os.environ.items() if k.upper() in keep}
    roc = deployment / "runtime/rocm"
    parts = [deployment / "bin", roc / "bin", roc / "lib"]
    root = os.environ.get("SystemRoot")
    if root:
        parts += [Path(root) / "System32", Path(root)]
    env.update(PATH=os.pathsep.join(map(str, parts)), STRATA_ARENA_PIN_GIB="8",
               STRATA_DATA_DIR=str(state), HIP_PATH=str(roc), ROCM_PATH=str(roc))
    env.update(ROUTE_ENV[route])
    return env

def _readline(stream):
    line = stream.readline()
    if not line:
        raise ProtocolError("engine closed stdout")
    line = line.strip()
    if not line or line.startswith("ERR"):
        raise ProtocolError(line or "empty protocol line")
    return line

def parse_done(line, input_len, out, k):
    v = line.split()
    if len(v) < 9 or v[0] != "DONE":
        raise ProtocolError("bad DONE: " + line[:120])
    try:
        gen = int(v[1])
        read_tokens = int(v[2])
        read = float(v[3])
        decode = float(v[4])
        reused = int(v[8])
    except (ValueError, IndexError) as exc:
        raise ProtocolError("bad DONE: " + line[:120]) from exc
    if (v[5] == "nonfinite" or read_tokens != input_len or
            not (0 < len(out) == gen <= k) or reused != 0):
        raise ProtocolError("invalid DONE: " + line[:120])
    if not (math.isfinite(read) and read > 0 and math.isfinite(decode) and decode >= 0):
        raise ProtocolError("invalid timings: " + line[:120])
    return {"done": line, "read": read, "decode": decode,
            "read_tokens": read_tokens, "reused": reused, "generated": gen}

def generate(stdin, stdout, ids, k, decode):
    stdin.write("GEN " + str(k) + " " + " ".join(map(str, ids)) + "\n")
    stdin.flush()
    out = []
    while True:
        line = _readline(stdout)
        v = line.split()
        if v in (["RESUME", "0"], ["REUSED", "0"]) or v[0] in ("PP", "INFO", "VRAM", "PSTAT"):
            continue  # Fresh prompt and per-chunk progress. DONE is authoritative.
        if v[0] == "T":
            if len(v) != 2:
                raise ProtocolError("bad token line: " + line[:80])
            try:
                out.append(int(v[1]))
            except ValueError as exc:
                raise ProtocolError("bad token line: " + line[:80]) from exc
            if len(out) > k:
                raise ProtocolError("too many tokens")
        elif v[0] == "DONE":
            meta = parse_done(line, len(ids), out, k)
            res = {"answer": decode(out).replace("<|im_end|>", "").strip()}
            res.update(meta)
            res["sha256"] = hashlib.sha256(" ".join(map(str, out)).encode()).hexdigest()
            return res
        else:
            raise ProtocolError("unexpected line: " + line[:120])

def wait_ready(stdout):
    while True:
        line = _readline(stdout)
        if line.split()[0] == "READY":
            return line

def make_output(path):
    p = Path(path)
    p.mkdir(parents=True, exist_ok=False)
    (p / "state").mkdir()
    return p

def cleanup_process(p):
    if not p:
        return
    for f in (p.stdin, p.stdout):
        if f:
            try:
                f.close()
            except OSError:
                pass
    if p.poll() is None:
        try:
            p.kill()
            p.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            pass

def run_benchmark(args):
    tokens = validate_tokens(args.tokens)
    engine = Path(args.engine).resolve()
    if not engine.is_file():
        raise FileNotFoundError(f"missing engine: {engine}")
    deployment = Path(args.deployment).resolve()
    if not deployment.is_dir():
        raise FileNotFoundError(f"missing deployment: {deployment}")
    model = resolve_model(args.model_dir.resolve(), args.ple.resolve() if args.ple else None)
    if not model.ple:
        raise FileNotFoundError("missing ple.gguf, provide --ple")
    tok = load_tokenizer(model.pack)
    encode = lambda text: tok.encode(text, parse_special=True)
    out = make_output(args.output.resolve())
    stderr_path = out / "engine.stderr.log"
    results_path = out / "results.jsonl"
    env = build_env(deployment, out / "state", args.route)
    cmd = build_engine_args(engine, deployment, model, tokens)
    proc = None
    timer = None
    log = None
    timed_out = threading.Event()
    start = time.monotonic()
    try:
        log = stderr_path.open("wb")
        proc = subprocess.Popen(cmd, cwd=engine.parent, env=env, stderr=log,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                text=True, encoding="utf8", errors="replace")
        def timeout():
            timed_out.set()
            if proc.poll() is None:
                proc.kill()
        timer = threading.Timer(TIMEOUT_S, timeout)
        timer.daemon = True
        timer.start()
        wait_ready(proc.stdout)
        generate(proc.stdin, proc.stdout, [510, 412, 900, 211] * 256, 64, tok.decode)
        for seed in SEEDS:
            ids, expected = build_prompt(seed, tokens, encode)
            res = generate(proc.stdin, proc.stdout, ids, 32, tok.decode)
            res.update(expected=expected, exact=res["answer"] == expected,
                       input_sha256=hashlib.sha256(str(ids).encode()).hexdigest(),
                       seed=seed, n=tokens, route=args.route,
                       read_tps=round(tokens * 1000 / res["read"], 2),
                       elapsed_since_start_s=round(time.monotonic() - start, 2),
                       engine_stderr=str(stderr_path))
            with results_path.open("a", encoding="utf8") as f:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
        proc.stdin.close()
        rc = proc.wait(timeout=25)
        if rc != 0:
            raise RuntimeError(f"engine exited {rc}")
        (out / "complete.json").write_text(json.dumps({
            "tokens": tokens, "route": args.route, "seeds": SEEDS,
            "engine_sha256": hashlib.sha256(engine.read_bytes()).hexdigest(),
            "model": model.native.parent.name,
        }, indent=2), encoding="utf8")
        return out
    except BaseException as exc:
        try:
            (out / "failure.json").write_text(json.dumps(
                {"error": f"{type(exc).__name__}: {exc}", "engine_stderr": str(stderr_path)},
                ensure_ascii=False, indent=2), encoding="utf8")
        except OSError:
            pass
        if timed_out.is_set() and not isinstance(exc, TimeoutError):
            raise TimeoutError(f"engine timed out after {TIMEOUT_S}s") from exc
        raise
    finally:
        if timer:
            timer.cancel()
        cleanup_process(proc)
        if log:
            log.close()

def _token_arg(value):
    try:
        return validate_tokens(int(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc))

def main(argv=None):
    p = argparse.ArgumentParser(description="Run Strata HIP MMQ prompt benchmark")
    p.add_argument("--engine", required=True, type=Path)
    p.add_argument("--deployment", required=True, type=Path)
    p.add_argument("--model-dir", required=True, type=Path)
    p.add_argument("--ple", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--tokens", type=_token_arg, default=32768)
    p.add_argument("--route", choices=tuple(ROUTE_ENV), default="default")
    run_benchmark(p.parse_args(argv))

if __name__ == "__main__":
    main()
