"""Summarize single-card HIP long_decode_probe output. Never mix profiled and timed runs."""
import argparse
import json
import math
from pathlib import Path
import re


def parse_done(line: str) -> dict:
    # generate.cpp: offloaded entries (15) are *not* in the lookup count (10).
    # experts_streamed describes prefill, not the decode transfers.
    p = line.split()
    if len(p) < 17 or p[0] != "DONE" or p[5] != "length":
        raise ValueError("bad DONE")
    gen, read, acc, offered, reused, hits, looks, ram, files, fresh, off = (
        int(p[i]) for i in (1, 2, 6, 7, 8, 9, 10, 11, 12, 14, 15))
    blobs = [int(t.split("=", 1)[1]) for t in p[16:] if t.startswith("experts_streamed=")]
    if len(blobs) != 1 or min(blobs[0], acc, hits, ram, files, off) < 0:
        raise ValueError("missing or negative counters")
    if gen <= 0 or read <= 0 or reused or read != fresh or acc > offered or hits > looks:
        raise ValueError("invalid token or expert counts")
    if not all(math.isfinite(float(p[i])) and float(p[i]) > 0 for i in (3, 4)):
        raise ValueError("invalid timings")
    return dict(drafts_accepted=acc, drafts_offered=offered, hits=hits, lookups=looks,
                offloaded=off, prompt_blobs=blobs[0], hit_rate=hits / looks if looks else None,
                routed_hit_rate=hits / (looks + off) if looks + off else None,
                draft_rate=acc / offered if offered else None, offloaded_per_token=off / gen)


def _num(pat, line, cast=float):
    match = re.search(pat, line)
    if not match:
        raise ValueError("missing field: " + pat)
    value = cast(match[1])
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid profile value")
    return value


_N = r"\d+(?:\.\d+)?"


def parse_profile(text: str) -> dict:
    # Only the final request after warmup. Never attach warmup GPU stamps to an incomplete run.
    lines = text.splitlines()
    timings = [i for i, line in enumerate(lines) if re.match(r"strata decode timing: \d+ windows,", line)]
    if len(timings) < 2:
        raise ValueError("expected warmup and measurement")
    idx = timings[-1]
    t = lines[idx]
    stages = [l for l in lines[idx + 1:] if l.startswith("strata decode GPU stages (ms/window):")]
    if len(stages) != 1:
        raise ValueError("expected one GPU profile after final timing")
    g = stages[0]
    windows = _num(r"timing: (\d+) windows", t, int)
    tokens = _num(r"(" + _N + r")\s+tokens/window", t)
    ms = _num(r"(" + _N + r")\s+ms/window", t)
    verify = _num(r"\bverify\s+(" + _N + r")", t)
    draft = _num(r"\+\s*draft\s+(" + _N + r")", t)
    cpu = _num(r"CPU experts\s+(" + _N + r")", t)
    vram = _num(r"VRAM hits\s+(" + _N + r")", t)
    pcie = _num(r"\bPCIe\s+(" + _N + r")", t)
    swaps = _num(r"(" + _N + r")\s+swaps/window", t)
    gtotal = _num(r"\btotal\s+(" + _N + r")\s+ms/window", g)
    gwins = _num(r"\bover\s+(\d+)\s+windows", g, int)
    sections = g.split("|")
    gdn = next((s for s in sections if "GDN layers" in s), None)
    qsa = next((s for s in sections if "QSA layers" in s), None)
    if gdn is None or qsa is None:
        raise ValueError("missing GPU sections")
    if not windows or not gwins or not ms or not gtotal:
        raise ValueError("empty profile")

    def stage_sum(label):
        # profile_report omits stages with no positive measurement. Preserve absent fields as None.
        vals = re.findall(r"\b" + re.escape(label) + r"\s+(" + _N + r")", gdn + " " + qsa)
        return round(sum(map(float, vals)), 4) if vals else None

    waits = [stage_sum(k) for k in ("waitA", "waitB", "waitCPU")]
    wait = round(sum(x for x in waits if x is not None), 4) if any(x is not None for x in waits) else None
    gpcie, ghits = stage_sum("PCIe grp"), stage_sum("VRAM hits")
    return {
        "windows": windows,
        "tokens_per_window": tokens,
        "ms_per_window": ms,
        "verify_ms": verify,
        "draft_ms": draft,
        "cpu_experts": cpu,
        "vram_hits": vram,
        "pcie_experts": pcie,
        "swaps_per_window": swaps,
        "gpu_wait_ms": wait,
        "gpu_wait_stages_ms": dict(zip(("waitA", "waitB", "waitCPU"), waits)),
        "gpu_pcie_ms": gpcie,
        "gpu_hits_ms": ghits,
        "gpu_total_ms": gtotal,
        "gpu_windows": gwins,
    }

def summarize(folder):
    folder = Path(folder)
    r = json.loads((folder / 'result.json').read_text(encoding='utf-8-sig'))
    log = (folder / 'engine.stderr.log').read_text(encoding='utf-8-sig')
    p = r['done'].split()
    counters = parse_done(r['done'])
    if (int(p[1]), int(p[2])) != (r['generated'], r['read_tokens']):
        raise ValueError('token counts do not match')
    row = {k: r[k] for k in ('model', 'engine_sha256', 'seed', 'auto_residency', 'input_sha256', 'sha256',
                              'profile', 'read_tokens', 'generated', 'read_tps', 'gen_tps', 'id_correct',
                              'first_line_exact', 'ready_s', 'measure_elapsed_s', 'reserve_mib')}
    row.update(counters, expert_slots=_num(r'expert cache (\d+) slots', log, int),
               kv_cells=_num(r'elastic K/V: (\d+) of', log, int),
               full_graph='100% VRAM resident: zero-doorbell graph' in log,
               residency=re.findall(r'^strata residency: (.+)$', log, re.M), done=r['done'])
    if r['profile']:
        profile = parse_profile(log)
        if abs(r['generated'] / profile['windows'] - profile['tokens_per_window']) > 0.0051:
            raise ValueError('profile and measurement do not match')
        row['timing'] = profile
    return row


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folders', type=Path, nargs='+')
    print(json.dumps([summarize(p) for p in cli.parse_args().folders], indent=2, allow_nan=False))
