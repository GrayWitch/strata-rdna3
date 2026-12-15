#!/usr/bin/env python3
"""Read-only Chinese Markdown summary for win_iq_repeat results.json."""

import json
import math
import sys
from pathlib import Path


ARMS = ("baseline", "auto")
ROUNDS = (1, 2, 3)
SHORT_TASKS = ("lru-boundaries", "chinese-logic", "document-retrieval")
TASK_ORDER = SHORT_TASKS + ("long",)


def _finite_number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _is_sha256(value):
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def _mean(values):
    return sum(values) / len(values) if values else None


def _fmt(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def _row_errors(row, index, task):
    label = f"第 {index} 行"
    errors = []
    if not isinstance(row, dict):
        return [f"{label}不是对象"]
    if row.get("valid") is not True:
        errors.append(f"{label} valid 不为 true")
    if row.get("differences") != []:
        errors.append(f"{label} differences 非空或缺失")
    if type(row.get("seed")) is not int:
        errors.append(f"{label} seed 缺失或不是整数")
    for key in ("prompt_sha256", "answer_sha256", "reasoning_sha256"):
        if not _is_sha256(row.get(key)):
            errors.append(f"{label} {key} 缺失或格式错误")

    usage = row.get("usage")
    timings = row.get("timings")
    worker = row.get("worker_metrics")
    if not isinstance(usage, dict):
        errors.append(f"{label} usage 缺失或格式错误")
        usage = {}
    if not isinstance(timings, dict):
        errors.append(f"{label} timings 缺失或格式错误")
        timings = {}
    if not isinstance(worker, dict):
        errors.append(f"{label} worker_metrics 缺失或格式错误")
        worker = {}

    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    if type(prompt_tokens) is not int or prompt_tokens <= 0:
        errors.append(f"{label} usage.prompt_tokens 无效")
    if type(completion_tokens) is not int or completion_tokens <= 0:
        errors.append(f"{label} usage.completion_tokens 无效")
    if type(timings.get("cache_n")) is not int or timings.get("cache_n") != 0:
        errors.append(f"{label} timings.cache_n 必须为 0")
    if type(timings.get("prompt_n")) is not int or timings.get("prompt_n") != prompt_tokens:
        errors.append(f"{label} timings.prompt_n 与 usage.prompt_tokens 不匹配")
    if type(timings.get("predicted_n")) is not int or timings.get("predicted_n") != completion_tokens:
        errors.append(f"{label} timings.predicted_n 与 usage.completion_tokens 不匹配")
    if not _finite_number(timings.get("prompt_ms")) or timings["prompt_ms"] <= 0:
        errors.append(f"{label} timings.prompt_ms 无效")
    if not _finite_number(timings.get("predicted_ms")) or timings["predicted_ms"] <= 0:
        errors.append(f"{label} timings.predicted_ms 无效")

    slots = worker.get("expert_cache_slots")
    if type(slots) is not int or slots <= 0:
        errors.append(f"{label} worker_metrics.expert_cache_slots 无效")

    if task == "long":
        if type(row.get("recall")) is not int or row.get("recall") != 3:
            errors.append(f"{label} long recall 必须为整数 3")
        if not _finite_number(row.get("ttft_s")) or row["ttft_s"] <= 0:
            errors.append(f"{label} long ttft_s 无效")

    return errors


def validate(records):
    """Return (rows-by-key, errors); any error invalidates the whole report."""
    errors = []
    if not isinstance(records, list):
        return {}, ["results.json 顶层必须是列表"]
    if not records:
        return {}, ["results.json 列表为空"]

    rows = {}
    present_tasks = set()
    for index, row in enumerate(records, 1):
        if not isinstance(row, dict):
            errors.extend(_row_errors(row, index, None))
            continue
        task, arm, round_no = row.get("task"), row.get("arm"), row.get("round")
        if task not in TASK_ORDER:
            errors.append(f"第 {index} 行 task 不支持：{task!r}")
            continue
        present_tasks.add(task)
        if arm not in ARMS:
            errors.append(f"第 {index} 行 arm 必须是 baseline 或 auto")
            continue
        if type(round_no) is not int or round_no not in ROUNDS:
            errors.append(f"第 {index} 行 round 必须是 1..3 整数")
            continue
        key = (task, round_no, arm)
        if key in rows:
            errors.append(f"重复记录：task={task}, round={round_no}, arm={arm}")
            continue
        rows[key] = row
        errors.extend(_row_errors(row, index, task))

    short_set = set(SHORT_TASKS)
    if present_tasks not in (short_set, {"long"}, short_set | {"long"}):
        errors.append("任务集合必须是三个短题、仅 long，或三个短题加 long；不接受缺项")

    for task in TASK_ORDER:
        if task not in present_tasks:
            continue
        for round_no in ROUNDS:
            pair = [rows.get((task, round_no, arm)) for arm in ARMS]
            if any(row is None for row in pair):
                errors.append(f"缺少配对：task={task}, round={round_no} 必须各有 baseline 和 auto")
                continue
            baseline, auto = pair
            for field in ("seed", "prompt_sha256", "answer_sha256", "reasoning_sha256"):
                if baseline.get(field) != auto.get(field):
                    errors.append(f"配对不匹配：task={task}, round={round_no}, {field}")
            for field in ("prompt_tokens", "completion_tokens"):
                if (baseline.get("usage") or {}).get(field) != (auto.get("usage") or {}).get(field):
                    errors.append(f"配对不匹配：task={task}, round={round_no}, usage.{field}")
            b_slots = (baseline.get("worker_metrics") or {}).get("expert_cache_slots")
            a_slots = (auto.get("worker_metrics") or {}).get("expert_cache_slots")
            if b_slots != a_slots:
                errors.append(f"配对不匹配：task={task}, round={round_no}, 实际槽位")

    return rows, errors


def _speed(row, timing_key):
    timings = row["timings"]
    return timings[timing_key + "_n"] / (timings[timing_key + "_ms"] / 1000.0)


def render(records):
    rows, errors = validate(records)
    if errors:
        lines = ["# IQ repeat 汇总失败", "", "输入未通过完整性校验；未计算或剔除任何记录。", ""]
        lines.extend(f"- {message}" for message in errors)
        lines.extend(("", "一致性校验通过只说明配对数据可比，不代表提速具有统计显著性。"))
        return "\n".join(lines) + "\n", False

    tasks = {row["task"] for row in records}
    short_tasks = [task for task in SHORT_TASKS if task in tasks]
    lines = ["# IQ auto 重复测试汇总", "", "校验：所有任务均有 3 轮 baseline/auto 配对；每对的 seed、prompt/answer/reasoning 哈希、prompt/completion token 数和实际槽位一致；cache_n 均为 0。", ""]

    if short_tasks:
        lines.extend(("## 短题合计（不含 long）", "", "按 completion tokens 加权：每轮速率 = 本轮短题 completion tokens 总和 ÷ decode 毫秒总和。", "", "| 轮次 | baseline tokens | baseline tok/s | auto tokens | auto tok/s |", "|---:|---:|---:|---:|---:|"))
        round_rates = {arm: [] for arm in ARMS}
        for round_no in ROUNDS:
            values = {}
            for arm in ARMS:
                chosen = [rows[(task, round_no, arm)] for task in short_tasks]
                token_sum = sum(row["timings"]["predicted_n"] for row in chosen)
                ms_sum = sum(row["timings"]["predicted_ms"] for row in chosen)
                values[arm] = (token_sum, token_sum / (ms_sum / 1000.0))
                round_rates[arm].append(values[arm][1])
            lines.append(f"| {round_no} | {values['baseline'][0]} | {_fmt(values['baseline'][1])} | {values['auto'][0]} | {_fmt(values['auto'][1])} |")
        lines.append("| 三轮算术均值 | — | " + _fmt(_mean(round_rates["baseline"])) + " | — | " + _fmt(_mean(round_rates["auto"])) + " |")
        for arm in ARMS:
            token_sum = sum(rows[(task, rnd, arm)]["timings"]["predicted_n"] for task in short_tasks for rnd in ROUNDS)
            ms_sum = sum(rows[(task, rnd, arm)]["timings"]["predicted_ms"] for task in short_tasks for rnd in ROUNDS)
            round_rates[arm + "_all"] = token_sum / (ms_sum / 1000.0)
        lines.append("| 全程加权 | — | " + _fmt(round_rates["baseline_all"]) + " | — | " + _fmt(round_rates["auto_all"]) + " |")
        lines.extend(("", "### 各短题速度", "", "单位：completion tokens/s；胜场按同轮 auto 是否快于 baseline 计算。", "", "| 任务 | baseline R1 | R2 | R3 | 均值 | auto R1 | R2 | R3 | 均值 | auto 胜场 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"))
        for task in short_tasks:
            rates = {arm: [_speed(rows[(task, rnd, arm)], "predicted") for rnd in ROUNDS] for arm in ARMS}
            wins = sum(a > b for a, b in zip(rates["auto"], rates["baseline"]))
            cols = [task, *(_fmt(v) for v in rates["baseline"]), _fmt(_mean(rates["baseline"])),
                    *(_fmt(v) for v in rates["auto"]), _fmt(_mean(rates["auto"])), f"{wins}/3"]
            lines.append("| " + " | ".join(cols) + " |")
        lines.append("")

    if "long" in tasks:
        lines.extend(("## 长题（单独统计，不与短题合计）", "", "prefill 按 prompt_n / prompt_ms 计算；解码按 predicted_n / predicted_ms 计算。", "", "| 轮次 | arm | 首字秒 | prefill tok/s | 解码 tok/s | recall |", "|---:|---|---:|---:|---:|---:|"))
        long_values = {arm: {"ttft": [], "prefill": [], "decode": [], "recall": []} for arm in ARMS}
        for round_no in ROUNDS:
            for arm in ARMS:
                row = rows[("long", round_no, arm)]
                prefill = _speed(row, "prompt")
                decode = _speed(row, "predicted")
                ttft = row["ttft_s"]
                recall = row["recall"]
                vals = long_values[arm]
                vals["ttft"].append(ttft)
                vals["prefill"].append(prefill)
                vals["decode"].append(decode)
                vals["recall"].append(recall)
                lines.append(f"| {round_no} | {arm} | {_fmt(ttft, 3)} | {_fmt(prefill)} | {_fmt(decode)} | {recall}/3 |")
        for arm in ARMS:
            vals = long_values[arm]
            lines.append(f"| 均值 | {arm} | {_fmt(_mean(vals['ttft']), 3)} | {_fmt(_mean(vals['prefill']))} | {_fmt(_mean(vals['decode']))} | {_fmt(_mean(vals['recall']), 2)}/3 |")
        lines.append("")

    lines.append("一致性校验通过只说明三轮配对结果可比；三轮样本不构成统计显著性检验，也不单独证明提速。")
    return "\n".join(lines) + "\n", True


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("用法：python iq_repeat_summary.py <results.json>", file=sys.stderr)
        return 2
    path = Path(argv[0])
    try:
        with path.open("r", encoding="utf-8-sig") as stream:
            records = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        report = f"# IQ repeat 汇总失败\n\n- 无法读取 JSON：{exc}\n"
        sys.stdout.write(report)
        return 2
    report, ok = render(records)
    sys.stdout.write(report)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
