"""Structural validation and measured Windows HIP profiles for Qwen4-35B-A3B."""
from __future__ import annotations

import hashlib
import re
import struct
from pathlib import Path


# These signatures and launch settings are copied from the four measured entries in
# core.py. The signature covers the 40 (layer, gate/up type, down type) index rows.
_PROFILES = (
    # Exact validated 40-layer sequence from the mixed Q2_K/Q3_K, Q4_K,
    # IQ4_XS pack. Keep this exact signature so other profiles sharing some
    # of the supported type pairs cannot be selected accidentally.
    ("b0202d51f0132b0d2e1f67508127c7b617622d8e6a4e1a4bb9de91033601df81",
     "gsq_k", "auto", "bin/kquants/strata.exe", {}, {"Q8_0"}),
    ("a6689fbeb610b0485a81e2ba9deca96cb0368af702270d568018255da3afbe96",
     "gsq", "10240", "bin/strata.exe",
     {"STRATA_GFX1100_IQ_AUTO": "1", "STRATA_GFX1100_KV_FAST": "1",
      "STRATA_GFX1100_GU_FAST": "1", "STRATA_DF_PLE": "1"}, {"Q8_0", "BF16"}),
    ("6da9f92f1423af397e80a01e7dcad87953c7b63cbf2c9e92b0d8d3e8659880fd",
     "swift", "9213", "bin/strata.exe",
     {"STRATA_GFX1100_IQ_AUTO": "1", "STRATA_GFX1100_KV_FAST": "1",
      "STRATA_GFX1100_PF_TILE": "5", "STRATA_DF_PLE": "1"}, {"Q8_0", "BF16"}),
    ("40ca14b7138ca435d51c81bf6b5f083c51107ebac833d839744ebed1da2d59b3",
     "iq4", "7000", "bin/ud4/strata.exe",
     {"STRATA_GFX1100_KV_FAST": "1", "STRATA_DF_PLE": "1",
      "STRATA_ADAPT_OVERLAP": "0", "STRATA_GFX1100_UD4": "2"}, {"IQ4_NL"}),
    ("f171c88ec43cc96a9cbcdd3b1c5d68cba7732cc2cf63263c449dcaa97c1002ad",
     "xl", "4800", "bin/ud4/strata.exe",
     {"STRATA_GFX1100_KV_FAST": "1", "STRATA_DF_PLE": "1",
      "STRATA_ADAPT_OVERLAP": "0", "STRATA_Q4F_BLOCKS": "256"}, {"IQ4_NL"}),
)
_PLE_SHAPE = [128, 160003584]
_EXPERT_NAMES = ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")
_RECURRENT_LAYOUT = [True, True, True, False] * 10
_COMPRESS_LAYOUT = [0, 0, 0, 4] * 10


def _fail(message: str):
    return None, message


def _in_bounds(file, tensor, file_size: int) -> bool:
    size = tensor.expected_bytes()
    return (size is not None and tensor.offset >= 0 and
            file.data_start + tensor.offset + size <= file_size)


def _check_mtp(path: Path) -> str | None:
    required = ("dense.bin", "dense.txt", "experts.bin", "experts.txt", "draft_vocab_full.bin")
    sizes = {}
    for name in required:
        p = path / name
        if not p.is_file():
            return f"MTP 缺少有效文件 {name}"
        sizes[name] = p.stat().st_size
        if sizes[name] <= 0:
            return f"MTP 缺少有效文件 {name}"
    try:
        rows = (path / "dense.txt").read_text(encoding="utf-8-sig").splitlines()
        if len(rows) < 20:
            return "MTP dense.txt 索引不完整"
        for line in rows:
            fields = line.split()
            if len(fields) != 6 or not re.fullmatch(r"[A-Za-z0-9_.]+", fields[0]):
                return "MTP dense.txt 格式无效"
            if fields[1] not in {"q8_0", "f32", "bf16"}:
                return "MTP dense.txt 含不支持的数据类型"
            dims_offsets = [int(x) for x in fields[2:]]
            if (any(x <= 0 for x in dims_offsets[:2]) or dims_offsets[2] < 0 or
                    dims_offsets[3] <= 0 or dims_offsets[2] + dims_offsets[3] > sizes["dense.bin"]):
                return "MTP dense.txt 含无效形状或偏移"
        fields = {}
        for line in (path / "experts.txt").read_text(encoding="utf-8-sig").splitlines():
            item = line.split()
            if len(item) != 2 or item[0] in fields:
                return "MTP experts.txt 格式无效"
            fields[item[0]] = item[1]
        expected = {"format": "native", "gu_type": "2", "d_type": "2",
                    "n_expert": "256", "n_embd": "2048", "n_ff": "512"}
        if any(fields.get(k) != v for k, v in expected.items()):
            return "MTP experts.txt 结构不匹配"
        if (int(fields.get("blob_bytes", "0")) != 1769472 or
                int(fields.get("blob_bytes", "0")) * int(fields["n_expert"]) !=
                sizes["experts.bin"]):
            return "MTP experts.bin 长度与索引不匹配"
    except (OSError, UnicodeError, ValueError):
        return "MTP 索引无法读取或格式损坏"
    return None


def select_profile(native: Path, pack: Path, ple: Path, mtp: Path, reader, gpu_mib: int | None):
    """Return (measured profile, reason); unsupported or damaged inputs return (None, reason).

    ``reader`` is the caller-provided GGUFFile class. Paths are pathlib.Path objects.
    ``gpu_mib`` is a previously verified RX7900 XT VRAM size in the supported range.
    """
    try:
        native, pack, ple, mtp = Path(native), Path(pack), Path(ple), Path(mtp)
        if (isinstance(gpu_mib, bool) or not isinstance(gpu_mib, int) or
                not 19000 <= gpu_mib <= 21504):
            return _fail("未启用实测 profile：GPU 显存未知或不在 19000–21504 MiB 范围")
        if not native.is_file() or not ple.is_file() or not pack.is_dir() or not mtp.is_dir():
            return _fail("native、pack、PLE 或 MTP 路径不存在")

        g = reader(native)
        m = g.metadata
        if m.get("general.architecture") != "qwen4exp":
            return _fail("GGUF 架构不是 qwen4exp")
        for key, value in (("block_count", 40), ("embedding_length", 2048),
                           ("expert_count", 256), ("expert_used_count", 8),
                           ("expert_feed_forward_length", 512),
                           ("attention.head_count", 16), ("attention.head_count_kv", 2),
                           ("attention.key_length", 256), ("attention.value_length", 256),
                           ("full_attention_interval", 4), ("ssm.conv_kernel", 4),
                           ("ssm.state_size", 128), ("ssm.group_count", 16),
                           ("ssm.time_step_rank", 32), ("ssm.inner_size", 4096),
                           ("embedding_length_per_layer_input", 128), ("ple.ngram_size", 3),
                           ("ple.heads_per_ngram", 8)):
            if m.get("qwen4exp." + key) != value:
                return _fail(f"主干结构不匹配：qwen4exp.{key}")
        recurrent = m.get("qwen4exp.attention.recurrent_layers")
        compress = m.get("qwen4exp.attention.compress_ratios")
        if (not isinstance(recurrent, list) or len(recurrent) != 40 or
                any(type(value) is not bool for value in recurrent) or
                recurrent != _RECURRENT_LAYOUT or
                not isinstance(compress, list) or len(compress) != 40 or
                any(type(value) is not int for value in compress) or
                compress != _COMPRESS_LAYOUT):
            return _fail("主干 recurrent/compress 布局与实测结构不一致")

        by_name = {}
        native_size = g.path.stat().st_size
        for t in g.tensors:
            if t.name in by_name:
                return _fail(f"GGUF 含重复张量：{t.name}")
            if (not t.shape or any(type(d) is not int or d <= 0 for d in t.shape) or
                    not _in_bounds(g, t, native_size)):
                return _fail(f"GGUF 张量形状、类型或数据范围无效：{t.name}")
            by_name[t.name] = t
        triples = []
        for layer in range(40):
            layer_types = []
            for suffix in _EXPERT_NAMES:
                t = by_name.get(f"blk.{layer}.{suffix}")
                expected_shape = ([2048, 512, 256] if suffix != _EXPERT_NAMES[2]
                                  else [512, 2048, 256])
                if t is None or t.shape != expected_shape:
                    return _fail(f"第 {layer} 层专家 {suffix} 缺失、形状错误或数据不完整")
                layer_types.append(t.type_id)
            if layer_types[0] != layer_types[1]:
                return _fail(f"第 {layer} 层 gate/up 类型不一致")
            triples.append((layer, layer_types[0], layer_types[2]))
        if any(name.startswith("blk.40.") for name in by_name):
            return _fail("native 应是 40 层主干；发现额外 blk.40 张量")

        index = pack / "native_experts.txt"
        if not index.is_file():
            return _fail("pack 缺少 native_experts.txt")
        rows = []
        expected_group_off = 0
        try:
            for line in index.read_text(encoding="utf-8-sig").splitlines():
                fields = line.split()
                if not fields or fields[0].startswith("#"):
                    continue
                if len(fields) != 8:
                    return _fail("native_experts.txt 行格式无效")
                nums = [int(x) for x in fields[:8]]
                layer, gu_type, d_type, group_off, blob_bytes, gate_off, up_off, down_off = nums
                if layer >= 40 or layer != len(rows) or min(nums[1:]) < 0:
                    return _fail("native_experts.txt 层号、类型或偏移无效")
                if (gu_type, d_type) != (triples[layer][1], triples[layer][2]):
                    return _fail(f"native_experts.txt 与 GGUF 第 {layer} 层类型不一致")
                expert_tensors = [by_name[f"blk.{layer}.{suffix}"] for suffix in _EXPERT_NAMES]
                expected_blob = sum(t.expected_bytes() for t in expert_tensors) // 256
                expected_offsets = [g.data_start + t.offset for t in expert_tensors]
                if (group_off != expected_group_off or blob_bytes != expected_blob or
                        [gate_off, up_off, down_off] != expected_offsets):
                    return _fail(f"native_experts.txt 第 {layer} 层偏移或 blob_bytes 与 GGUF 不一致")
                rows.append(f"{layer}:{gu_type}:{d_type}")
                expected_group_off += blob_bytes * 256
        except (OSError, UnicodeError, ValueError):
            return _fail("native_experts.txt 无法读取或格式损坏")
        if len(rows) != 40:
            return _fail("native_experts.txt 必须恰有 40 层索引")
        digest = hashlib.sha256("\n".join(rows).encode("ascii")).hexdigest()

        p = reader(ple)
        pts = [t for t in p.tensors if t.name == "per_layer_token_embd.weight"]
        if len(p.tensors) != 1 or len(pts) != 1:
            return _fail("PLE 必须只包含一个 per_layer_token_embd.weight")
        pt = pts[0]
        if (pt.shape != _PLE_SHAPE or pt.type_name not in {"Q8_0", "BF16", "IQ4_NL"} or
                not _in_bounds(p, pt, p.path.stat().st_size)):
            return _fail("PLE 形状、类型或数据长度不受支持")

        mtp_error = _check_mtp(mtp)
        if mtp_error:
            return _fail(mtp_error)
        match = next((entry for entry in _PROFILES if entry[0] == digest), None)
        if match is None:
            return _fail(f"结构有效但 native_experts 类型序列未匹配实测 profile（PLE {pt.type_name}）")
        _, profile_id, measured_cache, exe, env, ple_types = match
        if pt.type_name not in ple_types:
            return _fail(f"该优化配置未实测兼容 PLE {pt.type_name}")
        cache = measured_cache
        profile = {"id": profile_id, "cache": cache, "exe": exe, "env": dict(env),
                   "ple_type": pt.type_name}
        why = f"结构与实测 {profile_id} 专家类型序列匹配；PLE={pt.type_name}，缓存={cache}"
        return profile, why
    except (OSError, ValueError, TypeError, KeyError, OverflowError, struct.error, IndexError) as exc:
        return _fail(f"模型结构验证失败：{exc}")
