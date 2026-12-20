import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import nemochonk_probe as probe


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class TestNemoChonkProbe(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.control = root / "control"
        self.engine = root / "engine"
        for d in ("python", "serve", "tools"):
            (self.control / d).mkdir(parents=True)
        (self.engine / "lib/gfx1100").mkdir(parents=True)
        (self.control / "VERSION").write_text(probe.VERSION + "\n", encoding="utf8")
        for rel in probe.CONTROL_FILES:
            (self.control / rel).write_bytes(rel.encode())
        for rel in ("serve/nemochonk_kind.py", "tools/nemochonk_tokenizer.py", "serve/nemochonk_dialect.py"):
            (self.control / rel).write_bytes(rel.encode())
        (self.engine / probe.EXE).write_bytes(b"exe")
        (self.engine / "lib/gfx1100/k.bin").write_bytes(b"kernel")
        digests = {rel: _sha(self.control / rel) for rel in probe.CONTROL_FILES}
        p = mock.patch.object(probe, "CONTROL_FILES", digests)
        p.start()
        self.addCleanup(p.stop)
        self.write_manifest()
        p2 = mock.patch.object(probe, "MANIFEST_SHA", self.manifest_sha)
        p2.start()
        self.addCleanup(p2.stop)

    def write_manifest(self, platform="windows-x86_64", exe_sha=None):
        exe = self.engine / probe.EXE
        kernel = self.engine / "lib/gfx1100/k.bin"
        files = [{"path": probe.EXE, "sha256": exe_sha or _sha(exe), "bytes": exe.stat().st_size},
                 {"path": "lib/gfx1100/k.bin", "sha256": _sha(kernel), "bytes": kernel.stat().st_size}]
        manifest = {"schema_version": 2, "id": "strata-nemochonk", "version": probe.VERSION,
                    "platform": platform, "backend": "hip", "entrypoint": probe.EXE,
                    "archs": ["gfx1100"], "files": files}
        raw = json.dumps(manifest).encode("utf8")
        (self.engine / "engine-component.json").write_bytes(raw)
        self.manifest_sha = hashlib.sha256(raw).hexdigest()

    def test_rejects_wrong_platform(self):
        self.write_manifest(platform="linux-x86_64")
        with mock.patch.object(probe, "MANIFEST_SHA", self.manifest_sha), self.assertRaisesRegex(ValueError, "Windows HIP gfx1100"):
            probe.inspect_bundle(self.control, self.engine)

    def test_rejects_wrong_exe_digest(self):
        self.write_manifest(exe_sha="0" * 64)
        with mock.patch.object(probe, "MANIFEST_SHA", self.manifest_sha), self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            probe.inspect_bundle(self.control, self.engine)

    def test_rejects_sidecar_pack(self):
        sidecar = Path(self._tmp.name) / "NemoChonk-Nano-95B-A7B-Vision.strata"
        with self.assertRaisesRegex(ValueError, "Compact or Ultra"):
            probe.inspect_bundle(self.control, self.engine, sidecar)

    def test_absent_model_is_unverified(self):
        report = probe.inspect_bundle(self.control, self.engine)
        self.assertFalse(report["model_verified"])
        self.assertNotIn("model", report)
        self.assertEqual(report["control_version"], probe.VERSION)

    def test_preview_config_is_separate_nemochonk_contract(self):
        model = Path(self._tmp.name) / "models/NemoChonk-Nano-95B-A7B-Compact.strata"
        state = Path(self._tmp.name) / "state"
        cfg = probe.preview_config(self.engine, model, 65536, state)
        self.assertEqual(cfg["arch"], "nemochonk")
        self.assertEqual(cfg["backend"], "hip")
        self.assertEqual(cfg["model_name"], "nemochonk-compact")
        self.assertEqual(cfg["ctx"], 65536)
        self.assertEqual(cfg["exe"], str(self.engine / probe.EXE))
        self.assertEqual(cfg["cwd"], str(self.engine))
        self.assertEqual(cfg["tokenizer"], str(state / "nemochonk-compact/tokenizer-serve"))
        self.assertEqual(cfg["args"], ["--model", str(model), "--ctx", "65536"])
        self.assertNotEqual(cfg["arch"], "qwen4")

    def test_rejects_bad_tokenizer_and_bad_pack_of_right_size(self):
        root = Path(self._tmp.name)
        model = root / next(iter(probe.MODELS))
        model.write_bytes(b"model")
        tok = root / "tokenizer" / "tekken.json"
        tok.parent.mkdir()
        tok.write_bytes(b"ok")
        with mock.patch.object(probe, "MODELS", {model.name: (5, _sha(model))}), \
                mock.patch.object(probe, "TOKENIZER", {tok.name: (2, _sha(tok))}):
            self.assertTrue(probe.inspect_bundle(self.control, self.engine, model)["model_verified"])
            tok.write_bytes(b"no")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                probe.inspect_bundle(self.control, self.engine, model)
            tok.write_bytes(b"ok")
            model.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                probe.inspect_bundle(self.control, self.engine, model)

    def test_rejects_nonlocal_and_ambiguous_inputs(self):
        for path in (Path("relative"), Path("//server/share/weights")):
            with self.assertRaisesRegex(ValueError, "local path"):
                probe.inspect_bundle(path, self.engine)


if __name__ == "__main__":
    unittest.main()
