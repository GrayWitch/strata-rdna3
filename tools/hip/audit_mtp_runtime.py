#!/usr/bin/env python3
"""Compare two Qwen4 Strata MTP runtime directories without loading an engine."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

FILES = ("dense.bin", "dense.txt", "experts.bin", "experts.txt")
CHUNK = 1024 * 1024
DEFAULT_VOCAB_SIZE = 248320


class AuditError(ValueError):
    """An input runtime or vocabulary is missing, damaged, or invalid."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _compare_bytes(left: Path, right: Path) -> bool:
    with left.open("rb") as a, right.open("rb") as b:
        while True:
            ca, cb = a.read(CHUNK), b.read(CHUNK)
            if ca != cb:
                return False
            if not ca:
                return True


def _read_text(path: Path) -> list[str]:
    try:
        return path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as exc:
        raise AuditError(f"无法读取文本元数据 {path}: {exc}") from exc


def _parse_dense(path: Path, size: int) -> dict[str, dict[str, int | str]]:
    rows: dict[str, dict[str, int | str]] = {}
    spans = []
    for number, line in enumerate(_read_text(path), 1):
        fields = line.split()
        if len(fields) != 6:
            raise AuditError(f"{path}:{number}: dense.txt 每行必须有 6 列")
        name, kind, *numbers = fields
        if name in rows:
            raise AuditError(f"{path}:{number}: 重复 tensor 名 {name}")
        try:
            nrow, ncol, offset, length = map(int, numbers)
        except ValueError as exc:
            raise AuditError(f"{path}:{number}: 非整数形状或偏移") from exc
        if (not name.replace(".", "").replace("_", "").isalnum() or
                kind not in {"q8_0", "f32", "bf16"} or nrow <= 0 or ncol <= 0 or
                offset < 0 or length <= 0 or offset + length > size):
            raise AuditError(f"{path}:{number}: tensor 元数据无效或超出 dense.bin")
        rows[name] = {"kind": kind, "rows": nrow, "cols": ncol, "offset": offset, "bytes": length}
        spans.append((offset, offset + length, name))
    if not rows:
        raise AuditError(f"{path}: dense.txt 为空")
    spans.sort()
    if any(spans[i][1] > spans[i + 1][0] for i in range(len(spans) - 1)):
        raise AuditError(f"{path}: dense.txt tensor 区间重叠")
    return rows


def _parse_experts(path: Path, size: int) -> dict[str, str | int]:
    fields: dict[str, str | int] = {}
    for number, line in enumerate(_read_text(path), 1):
        parts = line.split()
        if len(parts) != 2 or parts[0] in fields:
            raise AuditError(f"{path}:{number}: experts.txt 格式无效或键重复")
        key, value = parts
        if key == "format":
            fields[key] = value
        else:
            try:
                fields[key] = int(value)
            except ValueError as exc:
                raise AuditError(f"{path}:{number}: {key} 应为整数") from exc
    required = {"format", "gu_type", "d_type", "n_expert", "n_embd", "n_ff", "blob_bytes"}
    if not required.issubset(fields) or fields["format"] != "native":
        raise AuditError(f"{path}: experts.txt 缺少必需字段或格式不是 native")
    ints = [fields[k] for k in required - {"format"}]
    if any(not isinstance(v, int) or v <= 0 for v in ints):
        raise AuditError(f"{path}: experts.txt 含非正整数")
    if fields["n_expert"] * fields["blob_bytes"] != size:
        raise AuditError(f"{path}: experts.bin 大小与 n_expert × blob_bytes 不符")
    return fields


def _inspect_runtime(path: Path) -> dict:
    path = Path(path)
    if not path.is_dir():
        raise AuditError(f"runtime 目录不存在: {path}")
    files = {}
    for name in FILES:
        file_path = path / name
        if not file_path.is_file():
            raise AuditError(f"{path}: 缺少必需文件 {name}")
        size = file_path.stat().st_size
        if size <= 0:
            raise AuditError(f"{file_path}: 文件为空")
        files[name] = {"path": str(file_path), "bytes": size, "sha256": _sha256(file_path)}
    dense = _parse_dense(path / "dense.txt", files["dense.bin"]["bytes"])
    experts = _parse_experts(path / "experts.txt", files["experts.bin"]["bytes"])
    return {"path": str(path), "files": files, "metadata": {"dense": dense, "experts": experts}}


def _inspect_vocab(path: Path, vocab_size: int) -> dict:
    path = Path(path)
    if not path.is_file():
        raise AuditError(f"draft vocab 文件不存在: {path}")
    size = path.stat().st_size
    if size == 0 or size % 4:
        raise AuditError(f"{path}: draft vocab 必须是非空 int32 数组（字节数需为 4 的倍数）")
    digest, seen, count, minimum, maximum = hashlib.sha256(), set(), 0, None, None
    with path.open("rb") as stream:
        while raw := stream.read(CHUNK):
            digest.update(raw)
            if len(raw) % 4:
                raise AuditError(f"{path}: int32 数据被截断")
            for (token_id,) in struct.iter_unpack("<i", raw):
                if token_id < 0 or token_id >= vocab_size:
                    raise AuditError(f"{path}: token id {token_id} 超出 [0, {vocab_size})")
                if token_id in seen:
                    raise AuditError(f"{path}: draft vocab 含重复 token id {token_id}")
                seen.add(token_id)
                count += 1
                minimum = token_id if minimum is None else min(minimum, token_id)
                maximum = token_id if maximum is None else max(maximum, token_id)
    return {"path": str(path), "bytes": size, "count": count, "sha256": digest.hexdigest(),
            "min_id": minimum, "max_id": maximum, "vocab_size_limit": vocab_size}


def audit(left_path: Path, right_path: Path, left_vocab: Path | None = None,
          right_vocab: Path | None = None, vocab_size: int = DEFAULT_VOCAB_SIZE) -> dict:
    if (left_vocab is None) != (right_vocab is None):
        raise AuditError("外部 draft vocab 必须同时提供左、右两个文件")
    if vocab_size <= 0:
        raise AuditError("vocab-size 必须是正整数")
    left, right = _inspect_runtime(left_path), _inspect_runtime(right_path)
    comparisons = {}
    for name in FILES:
        a, b = Path(left["files"][name]["path"]), Path(right["files"][name]["path"])
        comparisons[name] = {"bytes_equal": _compare_bytes(a, b),
                             "same_size": left["files"][name]["bytes"] == right["files"][name]["bytes"]}
    weights_equal = all(comparisons[n]["bytes_equal"] for n in ("dense.bin", "experts.bin"))
    meta_a, meta_b = left["metadata"], right["metadata"]
    differences = {}
    for section in ("dense", "experts"):
        keys = sorted(set(meta_a[section]) | set(meta_b[section]))
        delta = {key: {"left": meta_a[section].get(key), "right": meta_b[section].get(key)}
                 for key in keys if meta_a[section].get(key) != meta_b[section].get(key)}
        differences[section] = delta
    result = {"left": left, "right": right, "file_comparisons": comparisons,
              "weights_byte_identical": weights_equal, "metadata_differences": differences}
    if left_vocab is not None:
        va, vb = _inspect_vocab(left_vocab, vocab_size), _inspect_vocab(right_vocab, vocab_size)
        vocab_equal = _compare_bytes(Path(va["path"]), Path(vb["path"]))
        result["draft_vocab"] = {"left": va, "right": vb, "bytes_equal": vocab_equal,
                                 "same_weights_different_vocab": weights_equal and not vocab_equal}
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path, help="左侧 MTP runtime 目录")
    parser.add_argument("right", type=Path, help="右侧 MTP runtime 目录")
    parser.add_argument("--left-vocab", type=Path, help="左侧外部 int32 draft vocab")
    parser.add_argument("--right-vocab", type=Path, help="右侧外部 int32 draft vocab")
    parser.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE,
                        help=f"token id 上界（不含）；默认 {DEFAULT_VOCAB_SIZE}")
    args = parser.parse_args(argv)
    try:
        result = audit(args.left, args.right, args.left_vocab, args.right_vocab, args.vocab_size)
    except (AuditError, OSError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
