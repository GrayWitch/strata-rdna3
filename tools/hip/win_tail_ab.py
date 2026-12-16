"""Opt-in A/B measurement of the optional near-tail prompt-cache checkpoint."""

import argparse
import hashlib
import json
import math
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import win_iq_long
import win_pcie_tune as pcie
import win_swift_ab as swift

ORDER = (("A", "B"), ("B", "A"), ("A", "B"))
SEED = 730241
MAX_TOKENS = 2048
QUESTIONS = (
    "Give the three protected reference facts in beginning, middle, end order, and briefly verify their positions.",
    "Which exact protected facts occur at the beginning, middle, and end? List all three in order and check their placement.",
)
OLD_TAIL = "\n\nReturn exactly three labeled facts (BEGINNING, MIDDLE, END), followed by one brief verification sentence."
METRIC_KEYS = ("prompt_n", "cache_n", "prompt_ms", "predicted_n", "predicted_ms")


def _prompt_pair(opener, base, model, context):
    offset = context - win_iq_long.CONTEXT_TOKENS
    template, facts, _ = win_iq_long._build_prompt(opener, base, model, SEED, offset=offset)
    if not template.endswith(OLD_TAIL):
        raise RuntimeError("长文提示模板末尾与预期不符")
    prefix = template[: -len(OLD_TAIL)]
    result = []
    for question in QUESTIONS:
        prompt = prefix + "\n\n" + question
        count = win_iq_long._token_count(opener, base, model, prompt)
        if not win_iq_long.MIN_TOKENS + offset <= count <= win_iq_long.MAX_TOKENS + offset:
            raise RuntimeError(f"长文请求 token 数超出 ctx={context}: {count}")
        result.append((prompt, count))
    if result[0][0] == result[1][0]:
        raise RuntimeError("两次请求的末尾问法未产生分歧")
    return result, facts


def _request(opener, base, model, prompt, count_tokens, facts, index, context):
    rec = win_iq_long._send_prompt(
        opener, base, model, SEED, MAX_TOKENS, context, prompt, facts, count_tokens
    )
    n = rec["usage"].get("completion_tokens")
    timing = rec["timings"]
    if (
        type(n) is not int
        or n <= 0
        or type(timing.get("predicted_n")) is not int
        or n != timing["predicted_n"]
    ):
        raise RuntimeError("响应生成 token 计数不一致")
    if any(
        type(timing.get(k)) not in (int, float) or not math.isfinite(timing[k]) or timing[k] <= 0
        for k in ("prompt_ms", "predicted_ms")
    ):
        raise RuntimeError("响应计时无效")
    if rec["recall"] != 3:
        raise RuntimeError(f"第 {index} 次请求未找全三条信息")
    if index == 1 and timing["cache_n"] != 0:
        raise RuntimeError("首个请求意外命中缓存")
    return {
        **{
            key: rec[key]
            for key in (
                "prompt_sha256",
                "answer_sha256",
                "reasoning_sha256",
                "finish",
                "sse_done",
                "recall",
                "count_tokens_input_tokens",
                "count_tokens_delta",
                "ttft_s",
                "elapsed_s",
            )
        },
        "index": index,
        "input_tokens": rec["prompt_tokens"],
        "output_tokens": n,
        "timings": {key: timing[key] for key in METRIC_KEYS},
    }


def _run_arm(core, args, arm, cfg, base_env, rnd, prompt_hashes):
    arm_cfg = dict(cfg)
    arm_cfg["args"] = list(cfg["args"])
    if arm == "B":
        if "--prompt-cache-tail" not in arm_cfg["args"]:
            arm_cfg["args"].append("--prompt-cache-tail")
    elif "--prompt-cache-tail" in arm_cfg["args"]:
        raise RuntimeError("A 臂基础配置已包含 --prompt-cache-tail")
    rows = []
    # Keep stdout a single JSON document so callers can safely redirect it to a file.
    with (
        redirect_stdout(sys.stderr),
        pcie._service(core, args, "auto", arm_cfg, base_env, rnd) as (opener, base, model, logpath),
    ):
        prompts, facts = _prompt_pair(opener, base, model, args.ctx)
        for index, (prompt, count) in enumerate(prompts, 1):
            digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            prior = prompt_hashes.setdefault(index, digest)
            if prior != digest:
                raise RuntimeError(f"第 {index} 次请求在轮次/实验臂间输入不一致")
            rows.append(_request(opener, base, model, prompt, count, facts, index, args.ctx))
        expected = str(arm_cfg["exe"]) + " --serve " + " ".join(arm_cfg["args"])
        pcie._check_worker_log(logpath, arm, expected)
    return {"arm": arm, "round": rnd, "requests": rows}


def _mean(values):
    return sum(values) / len(values) if values else None


def _summary(results):
    arms = {}
    for arm in ("A", "B"):
        rounds = [r for r in results if r["arm"] == arm]
        metrics = {}
        for request_index in (1, 2):
            selected = [r["requests"][request_index - 1] for r in rounds]
            metrics[str(request_index)] = {
                "cache_n_mean": _mean([x["timings"]["cache_n"] for x in selected]),
                "prompt_n_mean": _mean([x["timings"]["prompt_n"] for x in selected]),
                "ttft_s_mean": _mean([x["ttft_s"] for x in selected]),
                "elapsed_s_mean": _mean([x["elapsed_s"] for x in selected]),
            }
        arms[arm] = metrics
    comparisons = []
    by_round = {r: {x["arm"]: x for x in results if x["round"] == r} for r in (1, 2, 3)}
    for rnd in (1, 2, 3):
        comparison = {"round": rnd}
        for i, (left, right) in enumerate(
            zip(by_round[rnd]["A"]["requests"], by_round[rnd]["B"]["requests"]), 1
        ):
            if (
                left["prompt_sha256"] != right["prompt_sha256"]
                or left["input_tokens"] != right["input_tokens"]
            ):
                raise RuntimeError("两组的长文输入不一致")
            comparison[f"output_{i}_identical"] = all(
                left[k] == right[k] for k in ("answer_sha256", "reasoning_sha256", "output_tokens")
            )
        for arm in ("A", "B"):
            second = by_round[rnd][arm]["requests"][1]
            comparison[arm] = {
                "cache_n": second["timings"]["cache_n"],
                "prompt_n": second["timings"]["prompt_n"],
                "ttft_s": second["ttft_s"],
                "elapsed_s": second["elapsed_s"],
            }
        comparisons.append(comparison)
    return {"per_arm_means": arms, "round_2nd_request_comparison": comparisons}


def _write_outputs(payload, output):
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        for arm in ("A", "B"):
            arm_payload = {"arm": arm, "rounds": [r for r in payload["rounds"] if r["arm"] == arm]}
            (output / f"{arm}.json").write_text(
                json.dumps(arm_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        (output / "summary.json").write_text(
            json.dumps(payload["summary"], ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(encoded)


def _dry_run(args):
    print(
        json.dumps(
            {
                "mode": "dry-run",
                "deploy": str(args.deploy),
                "model_key": args.model_key,
                "ctx": args.ctx,
                "order": [list(pair) for pair in ORDER],
                "requests_per_service": 2,
                "A": "默认 prompt-cache 配置",
                "B": "仅追加 --prompt-cache-tail（在现有分块附近保存额外 KV 检查点）",
                "output": "答案/思考仅输出 SHA-256；计时及 token 计数分臂汇总",
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def measure(core, args, cfg, base_env, check_memory=None):
    prompt_hashes, results = {}, []
    for rnd, arms in enumerate(ORDER, 1):
        for arm in arms:
            if check_memory and not check_memory():
                raise RuntimeError("可用内存不足，停止复用测试。")
            print(f"长文复用第 {rnd}/3 轮 · {arm}", file=sys.stderr, flush=True)
            results.append(_run_arm(core, args, arm, cfg, base_env, rnd, prompt_hashes))
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    parser.add_argument("--deploy", type=Path, required=True)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--ctx", type=int, choices=(32768, 65536), default=32768)
    parser.add_argument("--run", action="store_true", help="明确允许启动六个隔离的本地服务")
    parser.add_argument("--output", type=Path, help="可选目录，写入脱敏 A.json、B.json、summary.json")
    args = parser.parse_args(argv)
    if not args.run:
        _dry_run(args)
        return 0
    if os.name != "nt":
        raise RuntimeError("仅支持 Windows 本地运行")
    if pcie.engine_pids(args.deploy):
        raise RuntimeError("发现已有 strata.exe 进程，拒绝运行")
    args.deploy = args.deploy.resolve()
    core = swift.load_core(args.deploy / "core.py")
    cfg = core.config(args.model_key, args.ctx, 4, "xhigh")
    cfg = dict(cfg)
    cfg["args"] = list(cfg["args"])
    if "--prompt-cache-tail" in cfg["args"]:
        raise RuntimeError("core 默认配置已包含 --prompt-cache-tail，无法构造干净 A 臂")
    base_env = pcie._build_env(core)
    results = measure(core, args, cfg, base_env)
    payload = {
        "experiment": "prompt-cache-tail-ab",
        "model_key": args.model_key,
        "ctx": args.ctx,
        "order": [list(pair) for pair in ORDER],
        "input_identical_across_all_rounds_and_arms": True,
        "rounds": results,
        "summary": _summary(results),
    }
    _write_outputs(payload, args.output)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        raise SystemExit(1)
