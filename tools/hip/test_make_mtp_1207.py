"""Small, offline CPU checks for make_mtp_1207's data transforms."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import struct
import tempfile
from unittest.mock import patch
from pathlib import Path
import unittest

import numpy as np

SCRIPT = Path(__file__).with_name("windows_local") / "make_mtp_1207.py"
SPEC = importlib.util.spec_from_file_location("make_mtp_1207", SCRIPT)
assert SPEC and SPEC.loader
mtp = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mtp)


class Mtp1207CpuTests(unittest.TestCase):
    @staticmethod
    def _shard(root, name):
        header = json.dumps({"mtp.test": {"shape": [2, 2], "data_offsets": [0, 8],
                                         "dtype": "BF16"}}).encode()
        data = struct.pack("<Q", len(header)) + header + struct.pack("<4H", 0, 0, 0x3F80, 0xC000)
        (root / name).write_bytes(data)
        return len(data), hashlib.sha256(data).hexdigest()

    def test_reads_only_requested_expert_and_rejects_bad_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(mtp, "SHARDS", {"x": self._shard(root, "x")}):
                src = mtp.SafetensorsSet(root)
                np.testing.assert_array_equal(src.read("mtp.test", (2, 2), first_index=1), [1, -2])
                with self.assertRaises(ValueError):
                    src.read("mtp.test", (4, 1))
                del src

    def test_rejects_changed_shard_and_duplicate_tensor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shards = {k: self._shard(root, k) for k in ("x", "y")}
            with patch.object(mtp, "SHARDS", shards):
                with self.assertRaisesRegex(ValueError, "duplicate tensor"):
                    mtp.SafetensorsSet(root)
                (root / "x").write_bytes(bytes(shards["x"][0]))
                with self.assertRaisesRegex(ValueError, "SHA256"):
                    mtp.SafetensorsSet(root)

    def test_bf16_expansion_is_bit_exact(self) -> None:
        # 1, -2, and 0.5 in IEEE BF16 little-endian representation.
        words = np.array([0x3F80, 0xC000, 0x3F00], dtype="<u2")
        got = mtp.bf16_to_f32(words)
        np.testing.assert_array_equal(got, np.array([1.0, -2.0, 0.5], dtype="<f4"))

    def test_gate_up_is_split_on_intermediate_dimension(self) -> None:
        # Same [2*ff, hidden] slice shape passed by the production expert loop.
        packed = np.arange(4 * 3, dtype=np.float32).reshape(4, 3)
        gate, up = mtp.split_gate_up(packed)
        np.testing.assert_array_equal(gate, packed[:2, :])
        np.testing.assert_array_equal(up, packed[2:, :])

    def test_gate_up_rejects_unexpected_shape(self) -> None:
        with self.assertRaises(ValueError):
            mtp.split_gate_up(np.zeros((3, 3), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
