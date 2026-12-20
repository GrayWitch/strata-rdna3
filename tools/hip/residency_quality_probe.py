"""Paired native DFlash2 quality screen, not the HTTP xhigh release gate."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import threading

import long_decode_probe as d
import mmq_prompt_bench as m
import win_quality_ab as q


def final_text(text, focus):
    if not focus:
        return text
    # Thinking begins in the prompt. Never publish or score the preceding scratch text.
    if text.count("</think>") != 1:
        return ""
    return text.partition("</think>")[2].strip()


def run_quality(proc, tok, rnd, focus=False):
    answers = q.answers()
    requests, wrong = [], []
    seen = set()

    def ask(prompt, keys):
        effort = "xhigh" if focus else "off"
        wrapped = (f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"
                   "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n<think>"
                   + ("" if focus else "</think>"))
        ids = tok.encode(wrapped, parse_special=True)
        single = len(keys) == 1
        limit = 12288 if focus else (512 if single else 1024)
        result = m.generate(proc.stdin, proc.stdout, ids, limit, tok.decode)
        parts = result["done"].split()
        if (result["read_tokens"] != len(ids) or result["reused"] or len(parts) < 16
                or int(parts[14]) != len(ids) or parts[5] not in ("stop", "length")):
            raise m.ProtocolError("invalid quality request: " + result["done"])
        text = final_text(result["answer"], focus)
        values = ({keys[0]: q.parse_answer(keys[0], text)} if single else q.parse_numbers(text, keys))
        if len(set(keys)) != len(keys) or seen.intersection(keys):
            raise ValueError("duplicate quality id")
        seen.update(keys)
        wrong.extend(k for k in keys if parts[5] != "stop" or values[k] != answers[k])
        requests.append(dict(ids=keys, input_sha256=hashlib.sha256(str(ids).encode()).hexdigest(),
                             output_sha256=result["sha256"], input_tokens=len(ids),
                             generated=result["generated"], finish=parts[5], values=values,
                             unparsed=text[:256] if None in values.values() else None))

    # Cross the 32K threshold, then return to short requests in the same process.
    ask(*q.long_prompt(1450, rnd))
    cases = q.quality_math_logic.cases() + q.quality_short.cases()
    if focus:
        cases = [x for x in cases if x[0] in ("math20", "logic11", "code16")]
    random.Random(9527 + rnd).shuffle(cases)
    cases.sort(key=lambda row: row[0] != "math20")
    for key, prompt, _ in cases:
        ask(q.short_prompt(key, prompt, rnd), [key])
    expected = ({k for k, _, _ in q.quality_long.cases()} | {"math20", "logic11", "code16"}
                if focus else set(answers))
    if seen != expected or len(requests) != (4 if focus else 81):
        raise ValueError("incomplete quality suite")
    return dict(requests=requests, wrong=wrong, correct=len(seen) - len(wrong))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "deployment", "model-dir", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--round", required=True, type=int, choices=(1, 2, 3))
    parser.add_argument("--auto-residency", action="store_true")
    parser.add_argument("--focus-xhigh", action="store_true",
                        help="Target long synthesis, candy, logic11 and code16 with thinking enabled")
    args = parser.parse_args()
    engine, deploy = args.engine.resolve(), args.deployment.resolve()
    model = m.resolve_model(args.model_dir.resolve())
    tok = m.load_tokenizer(model.pack)
    out = m.make_output(args.output.resolve())
    cmd = d.dflash_args(m.build_engine_args(engine, deploy, model, d.MAX_CONTEXT),
                        deploy / "dflash2/qwen4-35b-a3b-dflash2.pack")
    env = m.build_env(deploy, out / "state", d.ROUTE)
    if args.auto_residency:
        env["STRATA_AUTO_RESIDENCY"] = "1"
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
            result = run_quality(proc, tok, args.round, args.focus_xhigh)
            proc.stdin.close()
            if proc.wait(timeout=25) != 0:
                raise RuntimeError("quality probe exited abnormally")
        finally:
            timer.cancel()
            m.cleanup_process(proc)
    result.update(round=args.round, auto_residency=args.auto_residency, model=model.native.parent.name,
                  suite=q.suite_id(), focus_xhigh=args.focus_xhigh, engine_sha256=engine_sha)
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    print(result["correct"], "of", result["correct"] + len(result["wrong"]), "misses:", result["wrong"])


if __name__ == "__main__":
    main()
