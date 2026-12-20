"""Measure cold read, edited tail, and cache correctness on a single HIP server."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import threading
import time

import long_decode_probe as d
import mmq_prompt_bench as m


def query(proc, tok, ids, expected, max_reuse):
    t0 = time.perf_counter()
    proc.stdin.write("GEN 32 " + " ".join(map(str, ids)) + "\n")
    proc.stdin.flush()
    resume = reused = ttft = None
    out = []
    while True:
        raw = m._readline(proc.stdout)
        p = raw.split()
        if p[0] in ("PP", "VRAM", "INFO", "PSTAT"):
            continue
        if p[0] == "RESUME" and len(p) == 2 and resume is None:
            resume = int(p[1])
        elif p[0] == "REUSED" and len(p) == 2 and resume is not None and reused is None:
            reused = int(p[1])
        elif p[0] == "T" and len(p) == 2 and reused is not None and len(out) < 32:
            if not out:
                ttft = (time.perf_counter() - t0) * 1000
            out.append(int(p[1]))
        elif p[0] == "DONE" and len(p) >= 16 and out:
            elapsed = (time.perf_counter() - t0) * 1000
            break
        else:
            raise m.ProtocolError("unexpected response: " + raw[:120])
    fresh = int(p[14])
    if not (resume == reused == int(p[8]) and 0 <= reused <= max_reuse and fresh == len(ids) - reused):
        raise m.ProtocolError("invalid reuse accounting: " + raw)
    if p[5] != "stop" or int(p[1]) != len(out) or int(p[2]) != len(ids):
        raise m.ProtocolError("incomplete output: " + raw)
    if not all(math.isfinite(float(x)) and float(x) >= 0 for x in p[3:5]):
        raise m.ProtocolError("invalid timing")
    return dict(answer=tok.decode(out).replace("<|im_end|>", "").strip(), expected=expected,
                reused=reused, fresh=fresh, read_ms=float(p[3]), ttft_ms=ttft, elapsed_ms=elapsed,
                input_sha256=hashlib.sha256(str(ids).encode()).hexdigest(), done=raw)


def branch(seed, n, encode):
    ids, original = m.build_prompt(seed, n, encode)
    tail = encode(m.TAIL)
    if not tail or ids[-len(tail):] != tail:
        raise ValueError("mismatched tail")
    # A different expected value catches accidental reuse *past* the first changed token.
    changed = str(100000 + (int(original) + 123456) % 900000)
    edit = encode("\n更正：复核单上的原编号已作废，新的最终出库编号为" + changed + "。" + m.TAIL)
    revised = ids[:-len(tail)] + edit
    common = next(i for i, (a, b) in enumerate(zip(ids, revised)) if a != b)
    return [(ids, original, 0), (revised, changed, common), (ids, original, common)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "deployment", "model-dir", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", required=True, type=int, choices=m.SEEDS)
    parser.add_argument("--tokens", required=True, type=int)
    parser.add_argument("--tail", action="store_true")
    parser.add_argument("--no-auto-residency", action="store_true", help="Use the deployment baseline without the experimental KV planner")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--keep-recent-tail", action="store_true")
    args = parser.parse_args()
    if args.keep_recent_tail and not args.tail:
        parser.error("--keep-recent-tail requires --tail")
    engine, deploy = args.engine.resolve(), args.deployment.resolve()
    model = m.resolve_model(args.model_dir.resolve())
    tok = m.load_tokenizer(model.pack)
    tasks = branch(args.seed, m.validate_tokens(args.tokens), lambda s: tok.encode(s, parse_special=True))
    if max(len(item[0]) for item in tasks) + 32 + d.CONTEXT_RESERVE > d.MAX_CONTEXT:
        raise ValueError("context overflow")
    out = m.make_output(args.output.resolve())
    cmd = d.dflash_args(m.build_engine_args(engine, deploy, model, d.MAX_CONTEXT),
                        deploy / "dflash2/qwen4-35b-a3b-dflash2.pack")
    if args.tail:
        cmd.append("--prompt-cache-tail")
    env = m.build_env(deploy, out / "state", d.ROUTE)
    if not args.no_auto_residency:
        env["STRATA_AUTO_RESIDENCY"] = "1"
    if args.keep_recent_tail:
        env["STRATA_KEEP_RECENT_TAIL"] = "1"
    if args.trace:
        env["STRATA_TRACE"] = "1"
    engine_sha = hashlib.sha256(engine.read_bytes()).hexdigest()
    with (out / "engine.stderr.log").open("wb") as log:
        proc = subprocess.Popen(cmd, cwd=engine.parent, env=env, stderr=log, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, text=True, encoding="utf8")
        timer = threading.Timer(m.TIMEOUT_S, proc.kill)
        timer.start()
        try:
            m.wait_ready(proc.stdout)
            warm = m.generate(proc.stdin, proc.stdout, [510, 412, 900, 211] * 256, 64, tok.decode)
            if warm["generated"] != 64:
                raise m.ProtocolError("warmup failed")
            rows = [query(proc, tok, *task) for task in tasks]
            proc.stdin.close()
            if proc.wait(timeout=25) != 0:
                raise RuntimeError("prefix probe exited abnormally")
        finally:
            timer.cancel()
            m.cleanup_process(proc)
    result = dict(auto_residency=not args.no_auto_residency, tail=args.tail, trace=args.trace, keep_recent_tail=args.keep_recent_tail,
                  model=model.native.parent.name, seed=args.seed, engine_sha256=engine_sha,
                  common=tasks[1][2], requests=rows)
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    for r in rows:
        print(r["answer"] == r["expected"], r["reused"], r["fresh"], round(r["ttft_ms"], 2))


if __name__ == "__main__":
    main()
