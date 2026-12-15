"""Small CPU-only tests for audit_mtp_runtime.py."""
import importlib.util
from pathlib import Path
import struct
import tempfile
import unittest

SCRIPT = Path(__file__).with_name("audit_mtp_runtime.py")
SPEC = importlib.util.spec_from_file_location("audit_mtp_runtime", SCRIPT)
audit_tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit_tool)


def make_runtime(path: Path, dense=b"dense", experts=b"expert", cols=2):
    path.mkdir()
    (path / "dense.bin").write_bytes(dense)
    (path / "dense.txt").write_text(f"tensor.weight q8_0 1 {cols} 0 {len(dense)}\n", encoding="ascii")
    (path / "experts.bin").write_bytes(experts)
    (path / "experts.txt").write_text(
        "format native\ngu_type 2\nd_type 2\nn_expert 1\nn_embd 2\nn_ff 1\nblob_bytes "
        f"{len(experts)}\n", encoding="ascii")


class AuditMtpRuntimeTests(unittest.TestCase):
    def test_equal_weight_bytes_and_metadata_diff_are_reported(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_runtime(root / "left")
            make_runtime(root / "right", cols=3)
            result = audit_tool.audit(root / "left", root / "right")
            self.assertTrue(result["weights_byte_identical"])
            self.assertTrue(result["file_comparisons"]["dense.bin"]["bytes_equal"])
            self.assertIn("tensor.weight", result["metadata_differences"]["dense"])
            self.assertNotIn("draft_vocab", result)

    def test_different_weight_and_text_bytes_are_compared(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_runtime(root / "left")
            make_runtime(root / "right", dense=b"Dense", experts=b"other")
            result = audit_tool.audit(root / "left", root / "right")
            self.assertFalse(result["weights_byte_identical"])
            self.assertFalse(result["file_comparisons"]["dense.bin"]["bytes_equal"])
            self.assertFalse(result["file_comparisons"]["experts.bin"]["bytes_equal"])

    def test_same_weights_different_external_vocab_is_explicit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            make_runtime(root / "left")
            make_runtime(root / "right")
            va, vb = root / "a.bin", root / "b.bin"
            va.write_bytes(struct.pack("<3i", 0, 3, 2))
            vb.write_bytes(struct.pack("<3i", 0, 2, 3))
            result = audit_tool.audit(root / "left", root / "right", va, vb, vocab_size=4)
            self.assertTrue(result["draft_vocab"]["same_weights_different_vocab"])
            self.assertFalse(result["draft_vocab"]["bytes_equal"])

    def test_vocab_rejects_duplicates_range_and_truncated_int32(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "vocab.bin"
            for data in (struct.pack("<2i", 1, 1), struct.pack("<2i", 0, 4), b"\x00\x01"):
                path.write_bytes(data)
                with self.assertRaises(audit_tool.AuditError):
                    audit_tool._inspect_vocab(path, 4)

    def test_missing_files_and_malformed_metadata_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            left, right = root / "left", root / "right"
            make_runtime(left)
            make_runtime(right)
            (right / "dense.txt").write_text("broken\n", encoding="ascii")
            with self.assertRaises(audit_tool.AuditError):
                audit_tool.audit(left, right)
            (right / "dense.txt").unlink()
            with self.assertRaises(audit_tool.AuditError):
                audit_tool.audit(left, right)


if __name__ == "__main__":
    unittest.main()
