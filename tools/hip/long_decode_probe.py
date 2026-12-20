"""One uncached HIP decode trial. Use separate processes and a new directory for each arm."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

import mmq_prompt_bench as m

MAX_CONTEXT = 262144
CONTEXT_RESERVE = 32
ROUTE = "default"


def build_probe_prompt(seed, tokens, encode):
    old_tail = encode(m.TAIL)
    chat_suffix = m.TAIL[m.TAIL.index("<|im_end|>"):]
    new_tail = encode("\n第一行只输出复核单上的六位最终出库编号。第二行起撰写一份至少1200汉字的详细物流风险分析和改善建议。" + chat_suffix)
    base_n = tokens - len(new_tail) + len(old_tail)
    if base_n <= 0:
        raise ValueError("prompt too short")
    ids, expected = m.build_prompt(seed, base_n, encode)
    if not old_tail or ids[-len(old_tail):] != old_tail:
        raise RuntimeError("original prompt tail mismatch")
    return ids[:-len(old_tail)] + new_tail, expected


def grade_first_line(answer, expected):
    # Extra words or markdown fail the format test, not necessarily retrieval.
    first = (answer.splitlines() or [""])[0].strip()
    return {"first_line_exact": first == expected,
            "id_correct": re.findall(r"(?<!\d)[0-9]{6}(?!\d)", first) == [expected]}


def check_result(res, gen, tokens):
    fields = res["done"].split()
    if res["generated"] != gen or fields[5] != "length" or res["decode"] <= 0:
        raise m.ProtocolError("incomplete decode: " + res["done"])
    if res["reused"] or res["read_tokens"] != tokens or len(fields) < 15 or int(fields[14]) != tokens:
        raise m.ProtocolError("incomplete input or reused prefix")
    return {"read_tps": round(tokens * 1000 / res["read"], 2),
            "gen_tps": round(gen * 1000 / res["decode"], 2),
            "drafts_accepted": int(fields[6]), "drafts_offered": int(fields[7])}


def dflash_args(cmd, pack):
    drop = {"--mtp", "--mtp-draft-vocab", "--spec-min-p", "--mtp-q4"}
    vals = {"--pack", "--native", "--native-dense-gguf", "--ple-gguf", "--expert-profile",
            "--expert-cache", "--prefill", "--max-context", "--kv", "--vram-reserve-mib", "--conversation-cache-slots",
            "--spec", "--suffix-draft"} | drop
    bare = {"--serve", "--kv-grow"}
    if not isinstance(cmd, list) or not cmd or not all(isinstance(x, str) and x for x in cmd):
        raise ValueError("malformed command")
    if pack is None or not str(pack).strip():
        raise ValueError("malformed command")
    out, seen, i = [cmd[0]], set(), 1
    while i < len(cmd):
        flag = cmd[i]
        if flag in seen or flag not in vals | bare:
            raise ValueError("malformed command")
        seen.add(flag)
        if flag in bare:
            out.append(flag)
            i += 1
            continue
        if i + 1 >= len(cmd) or cmd[i + 1].startswith("--"):
            raise ValueError("malformed command")
        val = cmd[i + 1]
        i += 2
        if flag in drop:
            continue
        if flag == "--spec":
            val = "8"
        elif flag == "--suffix-draft":
            val = "3"
        out += [flag, val]
    if (vals | bare) - seen:
        raise ValueError("malformed command")
    return out + ["--draft-conf", "0.35", "--draft", "dflash2", "--draft-model", str(pack),
                  "--draft-fallback", "none", "--draft-tap", "block-input"]


def run_probe(args):
    tokens = m.validate_tokens(args.tokens)
    gen = args.gen
    window = getattr(args, "window", MAX_CONTEXT)
    if tokens + gen + CONTEXT_RESERVE > window:
        raise ValueError(
            f"context overflow: tokens={tokens} + gen={gen} + "
            f"{CONTEXT_RESERVE} > {window}"
        )

    engine = Path(args.engine).resolve()
    if not engine.is_file():
        raise FileNotFoundError(f"missing engine: {engine}")
    deployment = Path(args.deployment).resolve()
    if not deployment.is_dir():
        raise FileNotFoundError(f"missing deployment: {deployment}")
    model_dir = Path(args.model_dir).resolve()
    model = m.resolve_model(model_dir)
    if not model.ple:
        raise FileNotFoundError("missing ple.gguf")

    tok = m.load_tokenizer(model.pack)
    encode = lambda text: tok.encode(text, parse_special=True)

    out = m.make_output(Path(args.output).resolve())
    stderr_path = out / "engine.stderr.log"
    result_path = out / "result.json"
    tmp_path = out / "result.json.tmp"

    env = m.build_env(deployment, out / "state", ROUTE)
    if args.auto_residency:
        env["STRATA_AUTO_RESIDENCY"] = "1"
    if args.kv_init:
        env["STRATA_KV_GROW_INIT"] = str(args.kv_init)
    if args.profile:
        env["STRATA_VERIFY_PROFILE"] = "1"
        env["STRATA_DECODE_TIMING"] = "1"
    cmd = m.build_engine_args(engine, deployment, model, MAX_CONTEXT)
    cmd[cmd.index("--max-context") + 1] = str(window)
    cmd[cmd.index("--expert-cache") + 1] = args.cache
    cmd[cmd.index("--vram-reserve-mib") + 1] = str(args.reserve_mib)
    if args.drafter == "dflash2":
        pack = deployment / "dflash2/qwen4-35b-a3b-dflash2.pack"
        if not pack.is_file():
            raise FileNotFoundError(pack)
        cmd = dflash_args(cmd, pack)
    if args.adapt_decay is not None:
        cmd += ["--adapt-decay", str(args.adapt_decay)]
    if args.draft_cost:
        env["STRATA_DF2_COST"] = "1"
    engine_sha = hashlib.sha256(engine.read_bytes()).hexdigest()
    ids, expected = build_probe_prompt(args.seed, tokens, encode)
    if len(ids) != tokens:
        raise RuntimeError("input length mismatch")

    proc = None
    timer = None
    log = None
    timed_out = threading.Event()
    start = time.monotonic()

    try:
        log = stderr_path.open("wb")
        proc = subprocess.Popen(
            cmd,
            cwd=engine.parent,
            env=env,
            stderr=log,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf8",
            errors="replace",
        )

        def on_timeout():
            timed_out.set()
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass

        timer = threading.Timer(m.TIMEOUT_S, on_timeout)
        timer.daemon = True
        timer.start()

        m.wait_ready(proc.stdout)
        ready_s = time.monotonic() - start

        warmup_ids = [510, 412, 900, 211] * 256
        warmup_start = time.monotonic()
        warm = m.generate(proc.stdin, proc.stdout, warmup_ids, 64, tok.decode)
        warmup_s = time.monotonic() - warmup_start
        if warm.get("generated") != 64:
            raise m.ProtocolError(
                f"warmup generated {warm.get('generated')} tokens, expected 64"
            )

        measure_start = time.monotonic()
        res = m.generate(proc.stdin, proc.stdout, ids, gen, tok.decode)
        measure_s = time.monotonic() - measure_start
        stats = check_result(res, gen, tokens)
        stats.update(grade_first_line(res["answer"], expected))
        proc.stdin.close()
        rc = proc.wait(timeout=25)
        if rc != 0 or timed_out.is_set():
            raise RuntimeError(f"engine exited {rc}")
        result = dict(res, **stats, expected=expected,
                      input_sha256=hashlib.sha256(str(ids).encode()).hexdigest(), seed=args.seed,
                      auto_residency=args.auto_residency, reserve_mib=args.reserve_mib,
                      profile=args.profile, drafter=args.drafter, kv_init=args.kv_init,
                      draft_cost=args.draft_cost, adapt_decay=args.adapt_decay, window=window,
                      engine_sha256=engine_sha, engine_args=cmd,
                      model=model.native.parent.name, cache=args.cache, warmup=warm["done"],
                      measure_elapsed_s=round(measure_s, 3), ready_s=round(ready_s, 3),
                      warmup_elapsed_s=round(warmup_s, 3))
        tmp_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
        os.replace(tmp_path, result_path)
        print(result["done"], stats, "first line:", result["first_line_exact"], flush=True)
    except BaseException as exc:
        (out / "failure.json").write_text(json.dumps({"error": str(exc)}), encoding="utf8")
        if timed_out.is_set():
            raise TimeoutError("engine timeout") from exc
        raise
    finally:
        if timer:
            timer.cancel()
        m.cleanup_process(proc)
        if log:
            log.close()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run a long-context uncached retrieval and long-decode probe"
    )
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--deployment", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--window", type=int, choices=(65536, 131072, MAX_CONTEXT), default=MAX_CONTEXT)
    parser.add_argument("--tokens", required=True, type=int)
    parser.add_argument("--gen", type=int, default=256)
    parser.add_argument("--seed", type=int, choices=m.SEEDS, required=True)
    parser.add_argument("--cache", choices=("auto", "10240"), default="auto")
    parser.add_argument("--drafter", choices=("mtp", "dflash2"), default="mtp")
    parser.add_argument("--reserve-mib", type=int, default=2048, help="Raise the VRAM reserve to simulate tighter budgets")
    parser.add_argument("--auto-residency", action="store_true", help="Enable experimental HIP residency planning")
    parser.add_argument("--kv-init", type=int, choices=(32768, 65536), default=None)
    parser.add_argument("--profile", action="store_true")
    experiments = parser.add_mutually_exclusive_group()
    experiments.add_argument("--adapt-decay", type=float, help="Decay factor for the existing expert usage history")
    experiments.add_argument("--draft-cost", action="store_true", help="Allow DFlash2 to trim expensive proposals")
    args = parser.parse_args(argv)
    if args.draft_cost and args.drafter != "dflash2":
        parser.error("--draft-cost requires --drafter dflash2")
    if args.adapt_decay is not None and not 0 < args.adapt_decay < 1:
        parser.error("--adapt-decay must be between 0 and 1")
    if not 2048 <= args.reserve_mib <= 16384:
        parser.error("--reserve-mib must be in 2048..16384")
    if args.gen < 1:
        parser.error("--gen must be positive")
    run_probe(args)


if __name__ == "__main__":
    main()
