"""Convert the official Qwen4 MTP (1207) safetensors shards to Strata's layout.

Only numpy and llama.cpp's gguf-py are used; BF16 tensors are read through
memmap and expanded by bit reinterpretation. No model framework is imported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
import struct
import sys
import tempfile
from typing import Any

import numpy as np

SHARDS = {
    "model-00031-of-00033.safetensors": (3990681344, "666d902ca53b8fe0be9053cb79a30337ded64a500432c16094e75c77c9e0f0b3"),
    "model-00032-of-00033.safetensors": (3983571640, "38bdaf8a27f15e6d82ae29932db913535edf8cff958e08f18d55a12726930a24"),
    "model-00033-of-00033.safetensors": (1775812056, "2d1211f241b8887c6b9cd19a67b52e0ddb8d5d23dc33d9fbb9e6dd9e09c1de6e"),
}
EXPECTED_REVISION = "3f89f3c485f3e34ba0a0f85c82df437190f9ab3d"
N, NE, FF = 2048, 256, 512


def bf16_to_f32(bits: np.ndarray) -> np.ndarray:
    """Expand little-endian BF16 words to float32 without torch."""
    words = np.asarray(bits, dtype="<u2")
    return (words.astype("<u4") << 16).view("<f4")


class SafetensorsSet:
    def __init__(self, source: Path):
        self.source = source.resolve()
        self.headers: dict[str, dict[str, Any]] = {}
        self.maps: dict[str, np.memmap] = {}
        self.weight_map: dict[str, str] = {}
        for name, (expected_size, expected_hash) in SHARDS.items():
            path = self.source / name
            if not path.is_file():
                raise FileNotFoundError(f"required official shard missing: {path}")
            if path.stat().st_size != expected_size:
                raise ValueError(f"{name}: size {path.stat().st_size}, expected {expected_size}")
            got = sha256_file(path)
            if got != expected_hash:
                raise ValueError(f"{name}: SHA256 {got}, expected {expected_hash}")
            with path.open("rb") as f:
                raw_len = f.read(8)
                if len(raw_len) != 8:
                    raise ValueError(f"{name}: truncated safetensors prefix")
                header_len = struct.unpack("<Q", raw_len)[0]
                if header_len > path.stat().st_size - 8:
                    raise ValueError(f"{name}: invalid safetensors header length")
                header = json.loads(f.read(header_len))
            data_start = 8 + header_len
            if not isinstance(header, dict):
                raise ValueError(f"{name}: safetensors header is not an object")
            for tensor_name, desc in header.items():
                if tensor_name == "__metadata__":
                    continue
                if tensor_name in self.weight_map:
                    raise ValueError(f"duplicate tensor {tensor_name!r} in {self.weight_map[tensor_name]} and {name}")
                if not isinstance(desc, dict):
                    raise ValueError(f"{name}: invalid tensor descriptor for {tensor_name}")
                self.weight_map[tensor_name] = name
            self.headers[name] = {"data_start": data_start, "tensors": header}
            self.maps[name] = np.memmap(path, mode="r", dtype=np.uint8)

    def read(self, name: str, shape: tuple[int, ...], dtype: str = "BF16", first_index: int | None = None) -> np.ndarray:
        shard = self.weight_map.get(name)
        if shard not in SHARDS:
            raise KeyError(f"{name}: absent or mapped outside the three official shards")
        desc = self.headers[shard]["tensors"].get(name)
        if not desc:
            raise KeyError(f"{name}: missing from {shard} safetensors header")
        if desc.get("dtype") != dtype or tuple(desc.get("shape", ())) != shape:
            raise ValueError(f"{name}: got {desc.get('dtype')} {desc.get('shape')}, expected {dtype} {shape}")
        start, end = desc["data_offsets"]
        nbytes = int(np.prod(shape)) * 2
        if end - start != nbytes:
            raise ValueError(f"{name}: invalid BF16 byte span {end-start}, expected {nbytes}")
        data_start = self.headers[shard]["data_start"]
        raw = np.ndarray(shape, dtype="<u2", buffer=self.maps[shard], offset=data_start + start)
        if first_index is not None:
            raw = raw[first_index]
        return bf16_to_f32(raw)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def split_gate_up(gate_up_for_one_expert: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split one checkpoint expert [2*ff, hidden] into gate and up matrices."""
    if gate_up_for_one_expert.ndim != 2 or gate_up_for_one_expert.shape[0] % 2:
        raise ValueError(f"expert gate_up must be [2*ff, hidden], got {gate_up_for_one_expert.shape}")
    midpoint = gate_up_for_one_expert.shape[0] // 2
    return gate_up_for_one_expert[:midpoint, :], gate_up_for_one_expert[midpoint:, :]


def import_gguf(gguf_py: Path):
    sys.path.insert(0, str(gguf_py.resolve()))
    from gguf import GGMLQuantizationType as Q, quants  # type: ignore[import-not-found]
    return Q, quants


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True, help="directory containing the three official safetensors shards")
    ap.add_argument("--out", type=Path, required=True, help="new output directory (must not already exist)")
    ap.add_argument("--gguf-py", type=Path, help="gguf-py directory; auto-detected beside this script or in llama-dependency")
    args = ap.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(f"output directory must be new: {out}")

    if args.gguf_py is None:
        candidates = [Path(__file__).resolve().parent / "gguf-py"]
        candidates.extend(parent / "llama-dependency" / "gguf-py"
                          for parent in Path(__file__).resolve().parents)
        gguf_py = next((p for p in candidates if (p / "gguf").is_dir()), None)
        if gguf_py is None:
            raise FileNotFoundError("gguf-py not found; pass --gguf-py explicitly")
    else:
        gguf_py = args.gguf_py
    Q, quants = import_gguf(gguf_py)
    src = SafetensorsSet(args.source)

    def tensor(key, shape):
        return src.read("mtp." + key, shape)

    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=out.name + ".staging-", dir=out.parent))
    dense_rows: list[str] = []

    def write_dense(f, name: str, values: np.ndarray, qtype, label: str) -> None:
        values = np.asarray(values, dtype="<f4")
        if not np.isfinite(values).all():
            raise ValueError(f"non-finite values in {name}")
        values = np.ascontiguousarray(values.reshape(1, -1) if values.ndim == 1 else values)
        payload = quants.quantize(values, qtype).tobytes()
        dense_rows.append(f"{name}.weight {label} {values.shape[0]} {values.shape[1]} {f.tell()} {len(payload)}")
        f.write(payload)

    def write_bf16(f, name: str, values: np.ndarray) -> None:
        values = np.asarray(values, dtype="<f4")
        if not np.isfinite(values).all():
            raise ValueError(f"non-finite values in {name}")
        values = np.ascontiguousarray(values.reshape(1, -1) if values.ndim == 1 else values)
        bits = (values.view("<u4") >> 16).astype("<u2")
        dense_rows.append(f"{name}.weight bf16 {values.shape[0]} {values.shape[1]} {f.tell()} {values.size * 2}")
        f.write(bits.tobytes())

    # Qwen conversion applies gamma + 1 once. Store those F32 values directly.
    try:
        with (staging / "dense.bin").open("wb") as f:
            write_dense(f, "fc_embedding", tensor("fc_embedding.weight", (N, N)), Q.Q8_0, "q8_0")
            write_dense(f, "fc_hidden", tensor("fc_hidden.weight", (N, N)), Q.Q8_0, "q8_0")
            for src_name, dst_name, shape in (
                ("self_attn.q_proj.weight", "self_attn.q_proj", (4 * N, N)),
                ("self_attn.k_proj.weight", "self_attn.k_proj", (512, N)),
                ("self_attn.v_proj.weight", "self_attn.v_proj", (512, N)),
                ("self_attn.o_proj.weight", "self_attn.o_proj", (N, 2 * N)),
                ("mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.gate_proj", (FF, N)),
                ("mlp.shared_expert.up_proj.weight", "mlp.shared_expert.up_proj", (FF, N)),
                ("mlp.shared_expert.down_proj.weight", "mlp.shared_expert.down_proj", (N, FF)),
            ):
                write_dense(f, dst_name, tensor("layers.0." + src_name, shape), Q.Q8_0, "q8_0")

            for src_name, dst_name, size in (
                ("pre_fc_norm_embedding.weight", "pre_fc_norm_embedding", N),
                ("pre_fc_norm_hidden.weight", "pre_fc_norm_hidden", 4 * N),
                ("layers.0.self_attn.q_norm.weight", "self_attn.q_norm", 256),
                ("layers.0.self_attn.k_norm.weight", "self_attn.k_norm", 256),
            ):
                gamma = tensor(src_name, (size,)) + np.float32(1)
                write_dense(f, dst_name, gamma, Q.F32, "f32")

            # Keep each HC norm next to its own weights, as in make-draft.py.
            for module in ("attn_hyper_connection", "mlp_hyper_connection"):
                gamma = tensor(f"layers.0.{module}.hc_norm.weight", (4 * N,)) + np.float32(1)
                write_dense(f, f"{module}.hc_norm", gamma, Q.F32, "f32")
                for suffix, shape in (("input_mix_weight_down", (256, 4 * N)),
                                      ("block_inject_weight", (4, 4 * N)),
                                      ("input_mix_weight_up", (4 * N, 256))):
                    write_bf16(f, f"{module}.{suffix}",
                               tensor(f"layers.0.{module}.{suffix}.weight", shape))

            gamma = tensor("hyper_connection_mixer.hc_norm.weight", (4 * N,)) + np.float32(1)
            write_dense(f, "hyper_connection_mixer.hc_norm", gamma, Q.F32, "f32")
            write_bf16(f, "hyper_connection_mixer.input_mix_weight_down",
                       tensor("hyper_connection_mixer.input_mix_weight_down.weight", (256, 4 * N)))
            write_bf16(f, "hyper_connection_mixer.input_mix_weight_up",
                       tensor("hyper_connection_mixer.input_mix_weight_up.weight", (4 * N, 256)))
            write_bf16(f, "mlp.gate", tensor("layers.0.mlp.gate.weight", (NE, N)))
            write_bf16(f, "mlp.shared_expert_gate",
                       tensor("layers.0.mlp.shared_expert_gate.weight", (1, N)))
        (staging / "dense.txt").write_text("\n".join(dense_rows) + "\n", encoding="ascii")

        blob_bytes = 3 * N * FF * 18 // 32
        with (staging / "experts.bin").open("wb") as f:
            for i in range(NE):
                packed = src.read("mtp.layers.0.mlp.experts.gate_up_proj",
                                  (NE, 2 * FF, N), first_index=i)
                gate_i, up_i = split_gate_up(packed)
                down_i = src.read("mtp.layers.0.mlp.experts.down_proj",
                                  (NE, N, FF), first_index=i)
                for matrix in (gate_i, up_i, down_i):
                    if not np.isfinite(matrix).all():
                        raise ValueError(f"non-finite expert {i}")
                    f.write(quants.quantize(np.ascontiguousarray(matrix), Q.Q4_0).tobytes())
                if (i + 1) % 32 == 0:
                    print(f"{i+1}/{NE} experts", flush=True)
            if f.tell() != NE * blob_bytes:
                raise ValueError(f"expert blob size {f.tell()} != {NE*blob_bytes}")
        (staging / "experts.txt").write_text(
            f"format native\ngu_type 2\nd_type 2\nn_expert {NE}\nn_embd {N}\nn_ff {FF}\nblob_bytes {blob_bytes}\n",
            encoding="ascii",
        )

        # Compatibility identity vocabulary. Runtime --mtp-draft-vocab uses
        # the deployment's bundled vocabulary instead.
        np.arange(248320, dtype="<i4").tofile(staging / "draft_vocab_full.bin")
        (staging / "provenance.json").write_text(json.dumps({
            "source": "official Qwen4 MTP Update MTP weights (1207)",
            "revision": EXPECTED_REVISION,
            "shards_sha256": {name: digest for name, (_, digest) in SHARDS.items()},
            "experts": "Q4_0; gate_up_proj split along axis 1 into gate then up",
            "dense_layout": "Strata windows_local/make-draft.py; projections Q8_0, norms F32, hyper-connection and gate weights BF16",
            "rms_norm": "checkpoint gamma + 1 once, following llama-dependency/conversion/qwen.py; stored F32",
            "draft_vocab_full.bin": "compatibility identity map 0..248319, little-endian int32; runtime --mtp-draft-vocab uses deployment-bundled vocabulary",
        }, indent=2) + "\n", encoding="utf-8")

        if out.exists():
            raise FileExistsError(f"output directory appeared during conversion: {out}")
        staging.rename(out)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(f"MTP ready: {out} ({len(dense_rows)} dense tensors; {NE} Q4_0 experts)")


if __name__ == "__main__":
    main()
