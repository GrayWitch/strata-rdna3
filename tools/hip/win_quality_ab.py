"""Isolated Windows HIP quality/performance rechecks, never a launcher or a model editor."""

import argparse
import hashlib
import json
import math
import os
import re
import random
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import urllib.request

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import win_pcie_tune as bench
import win_local_tune as tune
import quality_long
import quality_math_logic
import quality_short


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def request(server, prompt, limit, seed, *, diagnostic=False):
    opener, base, model, _ = server
    payload = dict(
        model=model,
        messages=[dict(role="user", content=prompt)],
        reasoning_effort="xhigh",
        seed=seed,
        temperature=0,
        top_p=1,
        stream=True,
        stream_options=dict(include_usage=True),
        max_tokens=limit,
    )
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        json.dumps(payload, ensure_ascii=False).encode(),
        {"Content-Type": "application/json"},
    )
    answer = []
    thought = hashlib.sha256()
    first = finish = None
    usage, times = {}, {}
    done = False
    start = time.perf_counter()
    with opener.open(req, timeout=1800) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                done = True
                break
            obj = json.loads(raw)
            if obj.get("error"):
                raise RuntimeError("inference error")
            usage = obj.get("usage") or usage
            times = obj.get("timings") or times
            for choice in obj.get("choices", []):
                delta = choice.get("delta") or {}
                text = delta.get("content") or ""
                reason = delta.get("reasoning_content") or ""
                if first is None and (text or reason):
                    first = time.perf_counter() - start
                answer.append(text)
                thought.update(reason.encode())
                finish = choice.get("finish_reason") or finish
    elapsed = time.perf_counter() - start
    answer = "".join(answer).strip()
    if (
        not done
        or not first
        or thought.hexdigest() == digest("")
        or (finish != "length" if diagnostic else finish != "stop" or not answer)
    ):
        raise RuntimeError(f"incomplete or wrong stop: {finish}, {done}, {usage}")
    n, out = usage["prompt_tokens"], usage["completion_tokens"]
    if (
        not all(type(x) is int and x > 0 for x in (n, out))
        or n != times["prompt_n"]
        or out != times["predicted_n"]
        or times["cache_n"] != 0
        or (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        or n + out != usage["total_tokens"]
        or out > limit
        or (diagnostic and out != limit)
        or not all(
            type(x) in (int, float) and math.isfinite(x) and x > 0
            for x in (times["prompt_ms"], times["predicted_ms"])
        )
    ):
        raise RuntimeError(f"invalid timing or cache hit: {times}, {usage}")
    return answer, dict(
        prompt=digest(prompt),
        seed=seed,
        answer=digest(answer),
        reasoning=thought.hexdigest(),
        n=n,
        out=out,
        pp=times["prompt_ms"],
        tg=times["predicted_ms"],
        ttft=first,
        seconds=elapsed,
        finish=finish,
        offered=times.get("draft_n"),
        accepted=times.get("draft_n_accepted"),
    )


def run_arm(core, key, ctx, arm, rnd, work):
    if not core.fast_memory_available():
        raise RuntimeError("insufficient free memory")
    cfg = core.config(key, ctx, 4, "xhigh")
    fp = tune.policy.pcie.fingerprint(cfg)
    if not tune.policy.vram_available(cfg):
        raise RuntimeError("insufficient free VRAM")
    tune.policy._check_base(cfg)
    if arm != "base":
        if arm not in ("combined", "transfer", "prefill"):
            raise ValueError(arm)
        cfg = tune.policy.variants(cfg, 1)[arm]
    args = SimpleNamespace(deploy=core.ROOT, ctx=ctx)
    print(time.ctime(), key, ctx, arm, rnd, flush=True)
    with bench._service(core, args, "auto", cfg, bench._build_env(core), rnd) as server:
        request(server, bench.swift.WARMUP, 2048, 7)
        rows = work(server)
        slots = bench._check_worker_log(
            server[3], arm, cfg["exe"] + " --serve " + " ".join(cfg["args"])
        )
    if fp != tune.policy.pcie.fingerprint(core.config(key, ctx, 4, "xhigh")):
        raise RuntimeError("profile changed")
    return dict(fingerprint=fp, ctx=ctx, arm=arm, round=rnd, slots=slots, rows=rows)


def probe(server, ctx):
    doc, _, _ = bench.win_iq_long._build_prompt(*server[:3], 42003, offset=ctx - 262144)
    prompt = (
        "根据下列档案，写一份不少于三千字的中文审计报告，详细介绍每个地点和各班次，分章节举例说明。\n"
        + doc[doc.index("Record 000000:") : doc.rindex("\n\nReturn")]
    )
    count = bench.win_iq_long._token_count(*server[:3], prompt)
    _, row = request(server, prompt, 768, 42003, diagnostic=True)
    if count != row["n"] or not ctx * 0.95 <= count <= ctx - 768:
        raise RuntimeError("wrong input length")
    return [row]


def answers():
    return {
        key: value
        for key, _, value in quality_math_logic.cases()
        + quality_short.cases()
        + quality_long.cases()
    }


def short_prompt(key, prompt, rnd):
    if not key.startswith("instruction"):
        prompt += "\n最终答案只写一个十进制整数，不加单位或解释。"
    if key in (
        "math15",
        "math20",
        "logic03",
        "logic11",
        "logic17",
        "code12",
        "code20",
        "chinese08",
    ):
        # Force a genuine multi-block prefill, with unrelated text preceding the question.
        prompt = (
            f"资料编号 {key}-{rnd}。前面的系统记录不参与计算，请回答文末独立问题。\n"
            + "\n".join(
                f"Notice {i}: archive entry {i * 7919 % 10007}, no action required."
                for i in range(330)
            )
            + "\n问题："
            + prompt
        )
    return prompt


def long_prompt(lines, rnd):
    items = quality_long.cases()
    random.Random(4721 + rnd).shuffle(items)
    prompt = (
        "阅读下面的日志，按末尾要求回答问题。只使用 CURRENT 且 ACTIVE 的记录，不使用测试和过期的值。\n"
        + quality_long.document(lines)
        + "\n问题：\n"
        + "\n".join(f"{i}. {q}" for i, (_, q, _) in enumerate(items, 1))
        + "\n最终只输出含20个整数的 JSON 数组，严格按题目顺序排列，不加题号、说明或代码围栏。"
    )
    return prompt, [k for k, _, _ in items]


def suite_id():
    material = [
        1,
        answers(),
        [long_prompt(120, r) for r in range(1, 4)],
        [
            short_prompt(k, q, 1)
            for k, q, _ in quality_math_logic.cases() + quality_short.cases()
        ],
    ]
    return digest(json.dumps(material, ensure_ascii=False, separators=(",", ":")))


def parse_numbers(text, ids):
    try:
        values = json.loads(text)
    except (ValueError, RecursionError):
        values = None
    if type(values) is not list or len(values) != len(ids):
        return dict.fromkeys(ids)
    return {
        key: str(val) if type(val) is int else None for key, val in zip(ids, values)
    }


def parse_answer(key, text):
    text = text.strip()
    if key.startswith("instruction"):
        return text if len(text) <= 128 else None
    if not re.fullmatch(r"[+-]?[0-9]{1,24}", text):
        return None
    return str(int(text))


def graded_row(row, key, text, values):
    # Keep only a bounded synthetic FINAL answer for manual review of parse failures.
    # Neither this field nor an answer hash grants credit.
    if None in values.values() and len(text) <= 1024:
        row["unparsed_final"] = text
    return dict(row, id=key, values=values)


def long_test(server, ctx, rnd):
    limit = 10240
    target = ctx - limit - 512
    lines = target // 22
    for _ in range(8):
        prompt, ids = long_prompt(lines, rnd)
        n = bench.win_iq_long._token_count(*server[:3], prompt)
        if abs(n - target) <= 256:
            break
        lines = round(lines * target / n)
    else:
        raise RuntimeError("long input size mismatch")
    text, row = request(server, prompt, limit, 31600 + rnd)
    if row["n"] != n:
        raise RuntimeError("count_tokens mismatch")
    return graded_row(dict(row, lines=lines), "long", text, parse_numbers(text, ids))


def workload(server, ctx, rnd):
    expected = answers()
    rows = []

    def add(row):
        rows.append(row)
        wrong = [k for k, v in row["values"].items() if v != expected[k]]
        print(
            time.strftime("%H:%M:%S"),
            row["id"],
            row["n"],
            row["out"],
            round(row["seconds"], 2),
            "miss:",
            wrong,
            flush=True,
        )

    add(long_test(server, ctx, rnd))
    cases = quality_math_logic.cases() + quality_short.cases()
    random.Random(9527 + rnd).shuffle(cases)
    cases.sort(key=lambda item: item[0] != "math20")
    for i, (key, question, _) in enumerate(cases):
        text, row = request(
            server, short_prompt(key, question, rnd), 16384, 81000 + rnd * 100 + i
        )
        add(graded_row(row, key, text, {key: parse_answer(key, text)}))
    add(dict(probe(server, ctx)[0], id="probe", values={}))
    return rows


def order(candidate):
    return [
        (1, "base"),
        (1, candidate),
        (2, candidate),
        (2, "base"),
        (3, "base"),
        (3, candidate),
    ]


def run_suite(core, key, ctx, candidate, output, *, publish_only=False):
    suite = suite_id()
    fp = tune.policy.pcie.fingerprint(core.config(key, ctx, 4, "xhigh"))
    records = []
    # A resumed run must be an ordered prefix, not a mixture of different trials.
    sequence = order(candidate)
    files = {path.name for path in output.glob("[123]-*.json")}
    if files != {f"{r}-{a}.json" for r, a in sequence[: len(files)]}:
        raise ValueError(
            "inconsistent trial directory; select a fresh output directory"
        )
    for rnd, arm in sequence:
        path = output / f"{rnd}-{arm}.json"
        if path.exists():
            record = json.loads(path.read_bytes())
        elif publish_only:
            raise ValueError("cannot promote an incomplete run")
        else:
            record = run_arm(
                core, key, ctx, arm, rnd, lambda server: workload(server, ctx, rnd)
            )
            record["suite"] = suite
            tune.policy.pcie._write(path, json.dumps(record, allow_nan=False, indent=2))
        if (
            record["fingerprint"],
            record["suite"],
            record["arm"],
            record["ctx"],
            record["round"],
        ) != (fp, suite, arm, ctx, rnd):
            raise ValueError(
                "profile, suite or trial changed; select a fresh output directory"
            )
        records.append(record)
    from quality_compare import compare

    report = compare(records, answers(), suite)
    tune.policy.pcie._write(
        output / "score.json",
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2),
    )
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "changes"}, ensure_ascii=False
        ),
        flush=True,
    )
    if publish_only:
        if bench.engine_pids(core.ROOT):
            raise RuntimeError("cannot publish while the engine is running")
        if (HERE / "windows_local" / "quality_policy.py").is_file():
            from windows_local import quality_policy
        else:
            import quality_policy
        if not (core.ROOT / "quality_policy.py").is_file():
            raise RuntimeError("install the matching manager policy before publishing")
        cfg = core.config(key, ctx, 4, "xhigh")
        quality_policy.publish(core.ROOT, cfg, records, answers())
        print("Saved verified profile:", quality_policy.path(core.ROOT, cfg))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deploy", type=Path, required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--ctx", type=int, choices=(131072, 262144), required=True)
    parser.add_argument("--candidate", choices=("combined", "prefill"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--publish-only",
        action="store_true",
        help="Revalidate and publish an existing complete A/B run; never starts a benchmark",
    )
    mode.add_argument(
        "--screen",
        action="store_true",
        help="One fixed-length timing screen only, never an acceptance run",
    )
    args = parser.parse_args()
    if not re.fullmatch("[A-Za-z0-9_-][A-Za-z0-9._-]*", args.key):
        parser.error("invalid imported model directory name")
    if any(
        k in os.environ
        for k in (
            "STRATA_LOCAL_AUTO_PCIE",
            "STRATA_LOCAL_XL_PCIE_KERNEL",
            "STRATA_LOCAL_XL_PREFILL_8192",
            "STRATA_LOCAL_IQ3_PREFILL_4096",
        )
    ):
        parser.error("unset manual profile flags before running a paired review")
    sys.path.insert(0, str(args.deploy.resolve()))
    import core

    if args.screen:
        for arm in ("base", "combined", "prefill", "transfer"):
            rec = run_arm(
                core, args.key, args.ctx, arm, 1, lambda server: probe(server, args.ctx)
            )
            tune.policy.pcie._write(
                args.output / f"probe-{arm}.json", json.dumps(rec, indent=2)
            )
        return
    run_suite(
        core,
        args.key,
        args.ctx,
        args.candidate,
        args.output,
        publish_only=args.publish_only,
    )


if __name__ == "__main__":
    main()
