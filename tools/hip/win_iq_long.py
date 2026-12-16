#!/usr/bin/env python3
"""Deterministic near-context-limit recall request for Windows IQ acceptance runs."""

import hashlib
import json
import random
import time
import urllib.request

TARGET_TOKENS = 259500
MIN_TOKENS = 259000
MAX_TOKENS = 260000
CONTEXT_TOKENS = 262144
MIN_OUTPUT_SLACK = 2000
COUNT_TIMEOUT = 180
COMPLETION_TIMEOUT = 3600


def _facts(seed):
    rng = random.Random(seed)
    return (
        f"{rng.choice(('amber', 'cobalt', 'copper', 'indigo'))} / "
        f"{rng.choice(('heron', 'lynx', 'otter', 'wren'))} / "
        f"{rng.randrange(1000, 10000):04d}",
        f"{rng.choice(('cedar', 'maple', 'willow', 'yew'))} / "
        f"{rng.choice(('north', 'east', 'south', 'west'))} / "
        f"{rng.randrange(1000, 10000):04d}",
        f"{rng.choice(('quartz', 'slate', 'topaz', 'zircon'))} / "
        f"{rng.choice(('red', 'silver', 'teal', 'white'))} / "
        f"{rng.randrange(1000, 10000):04d}",
    )


def _content(seed, paragraphs):
    facts = _facts(seed)
    rng = random.Random(seed ^ 0x51A7C0DE)
    places = ("depot", "archive", "workshop", "observatory", "harbor", "greenhouse")
    actions = ("checked the ledger", "sealed the sample", "moved the crate",
               "logged the inspection", "counted the parcels", "reconciled the map")
    rows = []
    for i in range(paragraphs):
        fact = facts[0] if i == 0 else facts[1] if i == paragraphs // 2 else facts[2] if i == paragraphs - 1 else None
        if fact:
            line = f"Record {i:06d}: the protected reference is {fact}."
        else:
            line = (f"Record {i:06d}: at the {rng.choice(places)}, the clerk {rng.choice(actions)}; "
                    f"batch {rng.randrange(100000, 999999)}, aisle {rng.randrange(1, 80):02d}, "
                    f"shift {rng.choice(('morning', 'afternoon', 'night'))}. The entry is routine, "
                    "and its values must not be inferred from adjacent records.")
        rows.append(line)
    prompt = (
        "Read this synthetic, deliberately long archive. Three protected reference facts appear at the "
        "beginning, middle, and end. Ignore routine records. After reading, give the three protected "
        "facts in their original order and a brief check that each came from its matching position. "
        "Keep the response concise, explain the check in one short sentence, and finish naturally.\n\n"
        + "\n".join(rows)
        + "\n\nReturn exactly three labeled facts (BEGINNING, MIDDLE, END), followed by one brief verification sentence."
    )
    return prompt, facts


def _token_count(opener, base, model, prompt):
    """Count the exact user message through the server's Anthropic Messages count route.

    The count route and Chat Completions both call encode_prompt. output_config carries the same xhigh
    template effort as reasoning_effort on the generation request.
    """
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "output_config": {"effort": "xhigh"},
    }
    req = urllib.request.Request(
        base.rstrip("/") + "/v1/messages/count_tokens",
        json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    try:
        with opener.open(req, timeout=COUNT_TIMEOUT) as response:
            result = json.load(response)
    except Exception as exc:
        raise RuntimeError("无法通过 /v1/messages/count_tokens 精确核验长文输入；未发送生成请求") from exc
    count = result.get("input_tokens") if isinstance(result, dict) else None
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise RuntimeError("/v1/messages/count_tokens 未返回有效 input_tokens；未发送生成请求")
    return count


def _build_prompt(opener, base, model, seed, *, offset=0):
    # Scale the number of distinct records from an initial small probe, then verify the complete
    # prompt. A correction pass handles token/character ratio drift without repeatedly tokenizing
    # a growing prefix.
    probe, _ = _content(seed, 32)
    probe_n = _token_count(opener, base, model, probe)
    paragraphs = max(32, int(32 * (TARGET_TOKENS + offset) / probe_n))
    for _ in range(12):
        prompt, facts = _content(seed, paragraphs)
        count = _token_count(opener, base, model, prompt)
        if MIN_TOKENS + offset <= count <= MAX_TOKENS + offset:
            return prompt, facts, count
        next_paragraphs = max(32, int(paragraphs * (TARGET_TOKENS + offset) / count))
        if next_paragraphs == paragraphs:
            next_paragraphs += 1 if count < TARGET_TOKENS + offset else -1
        paragraphs = next_paragraphs
    raise RuntimeError(f"无法构造合规长文，最后一次 count_tokens 结果为 {count} tokens")


def run_long(opener, base, model, seed, *, max_tokens=None, context=None):
    """Send one deterministic near-limit recall request and return redacted metrics.

    The caller supplies a urllib-compatible opener and an API base URL, e.g.
    ``run_long(opener, 'http://127.0.0.1:5310', model, 42)``.
    """
    if context is None:
        context = CONTEXT_TOKENS
    offset = context - CONTEXT_TOKENS
    prompt, facts, prompt_tokens = _build_prompt(opener, base, model, seed, offset=offset)
    return _send_prompt(opener, base, model, seed, max_tokens, context, prompt, facts, prompt_tokens)


def _send_prompt(opener, base, model, seed, max_tokens, context, prompt, facts, prompt_tokens):
    """Stream and validate one prepared synthetic document, including a possible prefix hit."""
    offset = context - CONTEXT_TOKENS
    started = time.perf_counter()
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "reasoning_effort": "xhigh",
        "seed": seed,
        "temperature": 0,
        "top_p": 1,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    req = urllib.request.Request(
        base.rstrip("/") + "/v1/chat/completions",
        json.dumps(body, ensure_ascii=False).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    answer, reasoning, usage, timing = [], [], {}, {}
    finish, done, ttft = None, False, None
    with opener.open(req, timeout=COMPLETION_TIMEOUT) as response:
        for raw in response:
            if not raw.startswith(b"data:"):
                continue
            item = raw[5:].strip()
            if item == b"[DONE]":
                done = True
                break
            chunk = json.loads(item)
            if chunk.get("error"):
                raise RuntimeError("推理 API 返回错误")
            usage = chunk.get("usage") or usage
            timing = chunk.get("timings") or timing
            for choice in chunk.get("choices", []):
                delta = choice.get("delta") or {}
                content = delta.get("content") or ""
                thought = delta.get("reasoning_content") or ""
                if (content or thought) and ttft is None:
                    ttft = time.perf_counter() - started
                if content:
                    answer.append(content)
                if thought:
                    reasoning.append(thought)
                finish = choice.get("finish_reason") or finish
    answer_text = "".join(answer)
    if not answer_text.strip() or finish != "stop" or not done:
        raise RuntimeError("长文请求没有自然 stop 或 SSE 未完整结束")
    actual_prompt_tokens = usage.get("prompt_tokens")
    if isinstance(actual_prompt_tokens, bool) or not isinstance(actual_prompt_tokens, int):
        raise RuntimeError("SSE usage 缺少整数 prompt_tokens")
    if not MIN_TOKENS + offset <= actual_prompt_tokens <= MAX_TOKENS + offset:
        raise RuntimeError(f"SSE usage.prompt_tokens 超出目标范围：{actual_prompt_tokens}")
    output_slack = context - actual_prompt_tokens
    if output_slack < MIN_OUTPUT_SLACK:
        raise RuntimeError(f"实际 usage.prompt_tokens 只留下 {output_slack} tokens 输出余量")
    answer_folded = answer_text.casefold()
    recall = sum(fact.casefold() in answer_folded for fact in facts)
    if not 0 <= recall <= 3:
        raise RuntimeError("recall 计分越界")
    prompt_ms = timing.get("prompt_ms")
    prefill_n = timing.get("prompt_n")
    cache_n = timing.get("cache_n")
    if (not isinstance(prompt_ms, (int, float)) or prompt_ms <= 0
            or isinstance(prefill_n, bool) or not isinstance(prefill_n, int)
            or isinstance(cache_n, bool) or not isinstance(cache_n, int)
            or prefill_n < 0 or cache_n < 0
            or prefill_n + cache_n != actual_prompt_tokens):
        raise RuntimeError("SSE timings 缺少有效 prompt_ms/prompt_n/cache_n，或与 usage.prompt_tokens 不一致")
    prefill_tok_s = prefill_n / (prompt_ms / 1000.0)
    answer_digest = hashlib.sha256(answer_text.encode("utf-8")).hexdigest()
    reasoning_digest = hashlib.sha256("".join(reasoning).encode("utf-8")).hexdigest()
    return {
        "seed": seed,
        "answer_sha256": answer_digest,
        "reasoning_sha256": reasoning_digest,
        "finish": finish,
        "sse_done": done,
        "usage": usage,
        "timings": timing,
        "elapsed_s": time.perf_counter() - started,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "prompt_tokens": actual_prompt_tokens,
        "count_tokens_input_tokens": prompt_tokens,
        "count_tokens_delta": actual_prompt_tokens - prompt_tokens,
        "usage_prompt_tokens": actual_prompt_tokens,
        "recall": int(recall),
        "ttft_s": ttft,
        "prefill_tok_s": prefill_tok_s,
        "output_slack_tokens": output_slack,
    }
