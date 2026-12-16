"""Offline, bounded three-round tuning for the local Windows manager. No background work."""

import hashlib
import os
from types import SimpleNamespace

import win_pcie_tune as bench

if (bench.HERE / "windows_local" / "tune_policy.py").is_file():
    from windows_local import tail_policy, tune_review
    from windows_local import tune_policy as policy
else:
    import tail_policy
    import tune_policy as policy
    import tune_review

CONTEXTS = (32768, 65536, 98304, 106496, 131072, 262144)
ORDER = (
    ("base", "transfer", "cache", "prefill", "combined"),
    ("combined", "prefill", "cache", "transfer", "base"),
    ("cache", "base", "prefill", "combined", "transfer"),
)
LABELS = {"base": "原配置", **policy._LABELS}


def run(core, key, ctx):
    """Use only synthetic inputs; never touch a user's server, keys, cache or sampling settings."""
    if ctx not in CONTEXTS:
        raise ValueError("不支持的上下文长度")
    if (
        any(
            name in os.environ
            for name in (
                "STRATA_LOCAL_AUTO_PCIE",
                "STRATA_LOCAL_XL_PCIE_KERNEL",
                "STRATA_LOCAL_XL_PREFILL_8192",
                "STRATA_LOCAL_IQ3_PREFILL_4096",
            )
        )
        or os.environ.get("STRATA_LOCAL_TUNING", "1") != "1"
    ):
        raise ValueError("请先取消手动启动参数，并允许本机校准。")
    if not core.fast_memory_available():
        raise RuntimeError("可用内存不足，请先关闭其他模型或大型应用。")
    cfg = core.config(key, ctx, 4, "xhigh")
    active = core.config(key, ctx, 4, "xhigh", local_launch=True, use_tuning=False)
    if "--pcie-mode" in active["args"]:
        return "已有验证通过的 PCIe 组合，保留该组合，不重复校准。"
    target = policy.path(core.ROOT, cfg)
    if not policy.vram_available(cfg):
        raise RuntimeError("可用显存不足或无法核实，请关闭其他显卡应用后重试。")
    args = SimpleNamespace(deploy=core.ROOT, ctx=ctx)
    env = bench._build_env(core)
    short = bench.swift.workload_prompt_for_round(2)
    sha = hashlib.sha256(short.encode("utf-8")).hexdigest()
    configs = {"base": cfg}
    results = {}
    core.log(f"正在校准 {key} · {ctx // 1024}K · MTP 4 · xhigh。使用本地合成题，不读取聊天内容。")
    for rnd, arms in enumerate(ORDER, 1):
        for arm in arms:
            if arm not in configs:
                continue
            core.log(f"第 {rnd}/3 轮 · {LABELS[arm]}")
            if not core.fast_memory_available():
                raise RuntimeError("可用内存不足，已中止；未写入本轮结果。")
            # Run each complete config as the unmodified arm. The shared harness checks the
            # actual command line, recalls, token counts, cache misses and worker health.
            rows, slots = bench._run_arm(core, args, "auto", configs[arm], env, rnd, short, sha)
            if arm == "base" and rnd == 1:
                configs.update(policy.variants(cfg, slots))
            sample = results.setdefault(arm, {"rows": [], "slots": []})
            sample["rows"].extend(rows)
            sample["slots"].append(slots)
            long = rows[-1]
            core.log(
                f"实际专家槽 {slots}，长文读取 {1000 * long['input_tokens'] / long['prompt_ms']:.1f}，生成 {1000 * long['output_tokens'] / long['predicted_ms']:.1f} token/s"
            )
            if arm == "prefill" and rnd == 1:
                # Explore joint settings only when a larger block actually helped ingestion.
                baseline = results["base"]["rows"][-1]
                if long["prompt_ms"] >= baseline["prompt_ms"] * 0.97:
                    del configs["combined"]
            if arm == "cache" and rnd == 1 and slots == results["base"]["slots"][0]:
                core.log("缓存请求映射到相同的实际槽位，跳过重复测试。")
                del configs[arm], results[arm]
    if policy.path(core.ROOT, core.config(key, ctx, 4, "xhigh")) != target:
        raise RuntimeError("校准期间配置发生变化，已放弃保存。")
    reason = policy.record(core.ROOT, cfg, results)
    if not target.is_file():
        raise RuntimeError(reason)
    # Archive promising non-equivalent runs for separate grading. They cannot
    # supply launch arguments, replace a winner, or suppress the tail test.
    try:
        review = tune_review.write_review(core.ROOT, cfg, results)
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError) as exc:
        core.log(f"未能保存复评清单，不影响已完成的校准：{exc}")
    else:
        if review:
            core.log(review)
    # Measure branches separately, only for the exact original profile. No extrapolation
    # from the synthetic cold-prefill workloads and no unmeasured combination of flags.
    if ctx in (32768, 65536) and policy.apply(core.ROOT, cfg, ample=True) is cfg:
        import win_tail_ab

        core.log(reason)
        core.log("继续测试相同长文换问题时的缓存复用。")
        pairs = win_tail_ab.measure(core, args, cfg, env, core.fast_memory_available)
        if policy.path(core.ROOT, core.config(key, ctx, 4, "xhigh")) != target:
            raise RuntimeError("复用测试期间配置变化，不写入结果。")
        if tail_policy.record(core.ROOT, cfg, pairs):
            return "已验证长文末段检查点；同一篇长文换问题时可复用更多内容。"
        return "长文复用对照未达标，保留原设置。"
    return reason
