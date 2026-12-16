"""Offline structural regression tests for measured Windows local profiles."""
from __future__ import annotations

import importlib.util
import json
import os
import struct
import sys
import tempfile
import unittest
from contextlib import contextmanager, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


HIP = Path(__file__).resolve().parent
WINDOWS_LOCAL = HIP / "windows_local"
SOURCE = HIP.parents[1]
with patch.object(sys, "path", [str(SOURCE), *sys.path]):
    from tools.gguf_reader import GGUFFile
    from tools.hip.windows_local import model_profiles as profiles


# The type pairs below are the 40 real layer rows from the measured native pack
# indices. Keeping only these compact signatures avoids using any deployed files.
TYPE_ROWS = {
    "gsq": [
        (16, 21), (29, 16), (16, 17), (22, 22), (16, 21), (17, 21), (22, 21), (21, 21),
        (22, 18), (16, 21), (22, 18), (22, 21), (17, 22), (18, 21), (16, 21), (21, 21),
        (21, 21), (22, 21), (22, 21), (21, 21), (21, 21), (21, 21), (17, 21), (21, 21),
        (21, 21), (21, 21), (17, 18), (21, 21), (22, 22), (21, 21), (21, 21), (21, 21),
        (21, 21), (22, 21), (18, 21), (21, 22), (21, 21), (18, 18), (21, 21), (21, 21),
    ],
    "swift": [
        (16, 21), (29, 21), (16, 22), (17, 21), (22, 21), (21, 21), (21, 21), (21, 21),
        (18, 21), (18, 21), (21, 21), (18, 21), (18, 21), (18, 21), (21, 21), (21, 18),
        (21, 21), (21, 21), (18, 21), (21, 21), (21, 21), (21, 21), (22, 21), (21, 21),
        *[(21, 21)] * 11, (21, 18), (21, 21), (18, 21), (21, 21), (21, 21),
    ],
    "iq4": [(23, 12)] * 40,
    "xl": [(12, 13)] * 16 + [(12, 14)] * 8 + [(13, 14)] * 16,
    "gsq_k": [
        (10, 23), (11, 23), (11, 23), (23, 23), (23, 23), (23, 23), (23, 23), (23, 12),
        (23, 23), (23, 12), (12, 12), (23, 23), (11, 23), (11, 12), (23, 23), (23, 23),
        (23, 12), (23, 23), (23, 23), (23, 23), (12, 12), (23, 23), (23, 12), (23, 12),
        (23, 23), (23, 12), (23, 23), (23, 12), (23, 23), (23, 12), (23, 23), (23, 23),
        (23, 23), (23, 23), (23, 12), (23, 23), (23, 23), (23, 12), (23, 23), (12, 23),
    ],
}

PROFILE_TYPES = {
    "gsq": {"id": "gsq", "cache": "10240", "ple": ("Q8_0", "BF16")},
    "swift": {"id": "swift", "cache": "9213", "ple": ("Q8_0", "BF16")},
    "iq4": {"id": "iq4", "cache": "7000", "ple": ("IQ4_NL",)},
    "xl": {"id": "xl", "cache": "4800", "ple": ("IQ4_NL",)},
    "gsq_k": {"id": "gsq_k", "cache": "auto", "ple": ("Q8_0",)},
}
PLE_TYPE_IDS = {"Q8_0": 8, "BF16": 30, "IQ4_NL": 20}
EXPERTS = ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")
RECURRENT_LAYOUT = [True, True, True, False] * 10
COMPRESS_LAYOUT = [0, 0, 0, 4] * 10


def _gguf_string(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _meta_string(key: str, value: str) -> bytes:
    return _gguf_string(key) + struct.pack("<I", 8) + _gguf_string(value)


def _meta_u32(key: str, value: int) -> bytes:
    return _gguf_string(key) + struct.pack("<II", 4, value)


def _meta_array(key: str, element_type: int, values) -> bytes:
    body = _gguf_string(key) + struct.pack("<IIQ", 9, element_type, len(values))
    if element_type == 7:
        body += bytes(values)
    else:
        body += struct.pack(f"<{len(values)}I", *values)
    return body


def write_native(path: Path, profile_id: str, *, metadata=None, tensors=None) -> None:
    pairs = TYPE_ROWS[profile_id]
    md = {
        "general.architecture": ("string", "qwen4exp"),
        "block_count": ("u32", 40), "embedding_length": ("u32", 2048),
        "expert_count": ("u32", 256), "expert_used_count": ("u32", 8),
        "expert_feed_forward_length": ("u32", 512),
        "attention.head_count": ("u32", 16), "attention.head_count_kv": ("u32", 2),
        "attention.key_length": ("u32", 256), "attention.value_length": ("u32", 256),
        "full_attention_interval": ("u32", 4), "ssm.conv_kernel": ("u32", 4),
        "ssm.state_size": ("u32", 128), "ssm.group_count": ("u32", 16),
        "ssm.time_step_rank": ("u32", 32), "ssm.inner_size": ("u32", 4096),
        "embedding_length_per_layer_input": ("u32", 128), "ple.ngram_size": ("u32", 3),
        "ple.heads_per_ngram": ("u32", 8),
    }
    md.update(metadata or {})
    encoded = []
    for key, (kind, value) in md.items():
        full_key = key if key == "general.architecture" else f"qwen4exp.{key}"
        encoded.append(_meta_string(full_key, value) if kind == "string"
                       else _meta_u32(full_key, value))
    encoded.extend((_meta_array("qwen4exp.attention.recurrent_layers", 7, RECURRENT_LAYOUT),
                    _meta_array("qwen4exp.attention.compress_ratios", 4, COMPRESS_LAYOUT)))

    entries = []
    if tensors is None:
        for layer, (gu, down) in enumerate(pairs):
            entries.extend((
                (f"blk.{layer}.{EXPERTS[0]}", [2048, 512, 256], gu),
                (f"blk.{layer}.{EXPERTS[1]}", [2048, 512, 256], gu),
                (f"blk.{layer}.{EXPERTS[2]}", [512, 2048, 256], down),
            ))
    else:
        entries = tensors
    tensor_data = []
    for name, shape, type_id in entries:
        tensor_data.append(_gguf_string(name) + struct.pack("<I", len(shape)) +
                           struct.pack(f"<{len(shape)}Q", *shape) + struct.pack("<IQ", type_id, 0))
    header = struct.pack("<I I Q Q", 0x46554747, 3, len(entries), len(encoded))
    header += b"".join(encoded) + b"".join(tensor_data)
    header += bytes((-len(header)) % 32) + bytes(256)
    path.write_bytes(header)


def write_ple(path: Path, type_name: str = "Q8_0", shape=None) -> None:
    write_native(path, "gsq", tensors=[("per_layer_token_embd.weight",
                                         shape or [128, 160003584], PLE_TYPE_IDS[type_name])])


def write_pack(pack: Path, profile_id: str, native: Path, *, corrupt_layer=None) -> None:
    pairs = list(TYPE_ROWS[profile_id])
    if corrupt_layer is not None:
        pairs[corrupt_layer] = (pairs[corrupt_layer][0], pairs[corrupt_layer][1] + 1)
    gguf = GGUFFile(native)
    data_start = gguf.data_start
    by_name = {tensor.name: tensor for tensor in gguf.tensors}
    rows = ["# layer gu_type d_type offset blob_bytes gate_off up_off down_off"]
    group_offset = 0
    for layer, (gu, down) in enumerate(pairs):
        tensors = [by_name[f"blk.{layer}.{name}"] for name in EXPERTS]
        sizes = [tensor.expected_bytes() for tensor in tensors]
        rows.append(f"{layer} {gu} {down} {group_offset} {sum(sizes) // 256} "
                    f"{data_start} {data_start} {data_start}")
        group_offset += sum(sizes)
    (pack / "native_experts.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")


def write_mtp(path: Path, *, valid=True) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "dense.bin").write_bytes(b"x")
    (path / "dense.txt").write_text("\n".join(
        f"tensor_{i} q8_0 1 1 0 1" for i in range(20 if valid else 1)
    ) + "\n", encoding="utf-8")
    (path / "experts.bin").write_bytes(bytes(256 if valid else 255))
    (path / "experts.txt").write_text(
        "format native\ngu_type 2\nd_type 2\nn_expert 256\nn_embd 2048\nn_ff 512\nblob_bytes 1769472\n",
        encoding="utf-8")
    (path / "draft_vocab_full.bin").write_bytes(b"x")


@contextmanager
def compact_fixture_sizes(native: Path, ple: Path, mtp: Path):
    """Report model-shaped sizes through stat without allocating tensor payloads."""
    original_stat = Path.stat
    native_gguf, ple_gguf = GGUFFile(native), GGUFFile(ple)
    native_size = native_gguf.data_start + max(
        tensor.expected_bytes() for tensor in native_gguf.tensors)
    ple_size = ple_gguf.data_start + max(tensor.expected_bytes() for tensor in ple_gguf.tensors)

    def fixture_stat(path, *args, **kwargs):
        result = original_stat(path, *args, **kwargs)
        if path == native:
            size = native_size
        elif path == ple:
            size = ple_size
        elif path == mtp / "experts.bin":
            size = 1769472 * 256
        else:
            return result
        if size is not None:
            return SimpleNamespace(**{
                name: (size if name == "st_size" else getattr(result, name))
                for name in dir(result) if name.startswith("st_")
            })
        return result

    with patch.object(Path, "stat", fixture_stat):
        yield


class WindowsLocalProfileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.native = self.root / "arbitrarily-renamed-model.gguf"
        self.ple = self.root / "renamed-ple.gguf"
        self.pack = self.root / "renamed-pack"
        self.mtp = self.root / "renamed-mtp"
        self.pack.mkdir()
        write_mtp(self.mtp)

    def tearDown(self):
        self.temp.cleanup()

    def select(self, profile_id, ple_type, *, gpu_mib=20000, **kwargs):
        corrupt_layer = kwargs.pop("corrupt_layer", None)
        write_native(self.native, profile_id, **kwargs)
        write_ple(self.ple, ple_type)
        write_pack(self.pack, profile_id, self.native, corrupt_layer=corrupt_layer)
        # Compact tensor spans keep fixtures small while byte/index checks execute.
        with compact_fixture_sizes(self.native, self.ple, self.mtp):
            return profiles.select_profile(self.native, self.pack, self.ple, self.mtp,
                                           GGUFFile, gpu_mib)

    def assert_profile(self, profile_id, ple_type):
        result, reason = self.select(profile_id, ple_type)
        self.assertIsNotNone(result, reason)
        self.assertEqual(result["id"], profile_id, reason)
        self.assertEqual(result["ple_type"], ple_type)
        self.assertEqual(result["cache"], PROFILE_TYPES[profile_id]["cache"])
        self.assertTrue(result["exe"].endswith("strata.exe"))
        self.assertEqual(bool(result["env"]), profile_id != "gsq_k")

    def test_renamed_standard_model_paths_are_selected_from_structure(self):
        self.assert_profile("gsq", "Q8_0")
        self.assert_profile("swift", "Q8_0")
        self.assert_profile("iq4", "IQ4_NL")
        self.assert_profile("xl", "IQ4_NL")

    def test_mixed_q2_q3_q4_ple_q8_selects_kquants_engine_by_exact_structure(self):
        result, reason = self.select("gsq_k", "Q8_0")
        self.assertIsNotNone(result, reason)
        self.assertEqual(result, {"id": "gsq_k", "cache": "auto",
                                  "exe": "bin/kquants/strata.exe", "env": {},
                                  "ple_type": "Q8_0"})
        self.assertIn("gsq_k", reason)

    def test_mixed_quant_profile_rejects_near_match_and_wrong_ple(self):
        pairs = list(TYPE_ROWS["gsq_k"])
        pairs[0] = (10, 12)
        TYPE_ROWS["gsq_k-near"] = pairs
        PROFILE_TYPES["gsq_k-near"] = PROFILE_TYPES["gsq_k"]
        try:
            result, _ = self.select("gsq_k-near", "Q8_0")
            self.assertIsNone(result)
            result, _ = self.select("gsq_k", "BF16")
            self.assertIsNone(result)
        finally:
            TYPE_ROWS.pop("gsq_k-near")
            PROFILE_TYPES.pop("gsq_k-near")

    def test_legacy_gsq_structure_is_recognized_independent_of_directory_name(self):
        self.native = self.root / "GSQ" / "qwen4-gsq-trunk40.gguf"
        self.native.parent.mkdir()
        self.ple = self.native.parent / "ple.gguf"
        self.assert_profile("gsq", "Q8_0")

    def test_gsq_and_swift_accept_q8_and_bf16_ple(self):
        for profile_id in ("gsq", "swift"):
            for ple_type in ("Q8_0", "BF16"):
                with self.subTest(profile=profile_id, ple=ple_type):
                    self.assert_profile(profile_id, ple_type)

    def test_iq4_nl_selects_both_unsloth_profiles(self):
        self.assert_profile("iq4", "IQ4_NL")
        self.assert_profile("xl", "IQ4_NL")

    def test_profile_cache_falls_back_when_gpu_capacity_is_unverified_or_out_of_range(self):
        for gpu_mib in (None, 18999, 21505):
            with self.subTest(gpu_mib=gpu_mib):
                result, reason = self.select("gsq", "Q8_0", gpu_mib=gpu_mib)
                self.assertIsNone(result)
                self.assertIn("GPU", reason)
        result, _ = self.select("gsq", "Q8_0", gpu_mib=19000)
        self.assertEqual(result["cache"], "10240")

    def test_fake_name_cannot_override_an_unmatched_expert_signature(self):
        write_native(self.native, "iq4")
        write_ple(self.ple, "IQ4_NL")
        write_pack(self.pack, "iq4", self.native, corrupt_layer=9)
        with compact_fixture_sizes(self.native, self.ple, self.mtp):
            selected, reason = profiles.select_profile(
                self.native, self.pack, self.ple, self.mtp, GGUFFile, 20000)
        self.assertIsNone(selected)
        self.assertIn("native_experts.txt", reason)

    def test_wrong_layer_shape_or_extra_layer_falls_back(self):
        cases = {
            "shape": [(f"blk.{i}.{name}", ([2048, 512, 255] if i == 2 and name == EXPERTS[0]
                                           else ([2048, 512, 256] if name != EXPERTS[2]
                                                 else [512, 2048, 256])),
                       TYPE_ROWS["gsq"][i][0 if name != EXPERTS[2] else 1])
                      for i in range(40) for name in EXPERTS],
            "layer40": None,
        }
        for label, tensors in cases.items():
            with self.subTest(case=label):
                if label == "layer40":
                    tensors = [(f"blk.{i}.{name}",
                                [2048, 512, 256] if name != EXPERTS[2] else [512, 2048, 256],
                                TYPE_ROWS["gsq"][min(i, 39)][0 if name != EXPERTS[2] else 1])
                               for i in range(41) for name in EXPERTS]
                write_native(self.native, "gsq", tensors=tensors)
                write_ple(self.ple, "Q8_0")
                write_pack(self.pack, "gsq", self.native)
                with compact_fixture_sizes(self.native, self.ple, self.mtp):
                    selected, reason = profiles.select_profile(
                        self.native, self.pack, self.ple, self.mtp, GGUFFile, 20000)
                self.assertIsNone(selected)
                self.assertTrue(reason)

    def test_wrong_metadata_ple_or_mtp_falls_back(self):
        write_native(self.native, "gsq", metadata={"expert_count": ("u32", 255)})
        write_ple(self.ple, "Q8_0")
        write_pack(self.pack, "gsq", self.native)
        with compact_fixture_sizes(self.native, self.ple, self.mtp):
            selected, reason = profiles.select_profile(
                self.native, self.pack, self.ple, self.mtp, GGUFFile, 20000)
        self.assertIsNone(selected)
        self.assertIn("结构不匹配", reason)

        write_native(self.native, "gsq")
        write_ple(self.ple, "BF16", shape=[128, 160003583])
        with compact_fixture_sizes(self.native, self.ple, self.mtp):
            selected, _ = profiles.select_profile(
                self.native, self.pack, self.ple, self.mtp, GGUFFile, 20000)
        self.assertIsNone(selected)

        write_ple(self.ple, "IQ4_NL")
        with compact_fixture_sizes(self.native, self.ple, self.mtp):
            selected, _ = profiles.select_profile(
                self.native, self.pack, self.ple, self.mtp, GGUFFile, 20000)
        self.assertIsNone(selected)

        write_ple(self.ple, "Q8_0")
        write_mtp(self.mtp, valid=False)
        with compact_fixture_sizes(self.native, self.ple, self.mtp):
            selected, _ = profiles.select_profile(
                self.native, self.pack, self.ple, self.mtp, GGUFFile, 20000)
        self.assertIsNone(selected)

    def load_core(self):
        spec = importlib.util.spec_from_file_location("core", WINDOWS_LOCAL / "core.py")
        core = importlib.util.module_from_spec(spec)
        # core creates models/, logs/ and state/ beside __file__ at import time.
        core.__file__ = str(self.root / "core.py")
        with patch.dict(os.environ, {"SystemRoot": str(self.root)}):
            spec.loader.exec_module(core)
        return core

    def model_config(self, profile_id, *, legacy=False, ple_type=None, ctx=106496,
                     spec=4, enable_prefill_4096=False, enable_xl_prefill_8192=False,
                     xl_pcie_kernel="0", auto_pcie=None, pcie_policy=True, ud4_engine=False,
                     local_launch=False, auto_pcie_file=None, pcie_kernel_candidate=False,
                     fast_memory=True, effort="xhigh", xl_prefill_setting=None):
        switch_value = "1" if enable_prefill_4096 else "0"
        xl_switch_value = "1" if enable_xl_prefill_8192 else "0"
        switches = {"STRATA_LOCAL_IQ3_PREFILL_4096": switch_value,
                    "STRATA_LOCAL_XL_PREFILL_8192": xl_switch_value,
                    "STRATA_LOCAL_XL_PCIE_KERNEL": xl_pcie_kernel}
        if local_launch and not enable_xl_prefill_8192:
            if xl_prefill_setting is None:
                switches.pop("STRATA_LOCAL_XL_PREFILL_8192")
            else:
                switches["STRATA_LOCAL_XL_PREFILL_8192"] = xl_prefill_setting
        if auto_pcie is not None:
            switches["STRATA_LOCAL_AUTO_PCIE"] = "1" if auto_pcie is True else str(auto_pcie)
        with patch.dict(os.environ, switches):
            core = self.load_core()
        self.loaded_core = core
        policy = core.ROOT / "pcie_policy.py"
        if pcie_policy:
            policy.write_text(
                "def apply(root, config):\n"
                "    hit = dict(config, pcie_policy_called=True)\n"
                "    args = config['args']\n"
                f"    if {pcie_kernel_candidate!r} and args[args.index('--prefill')+1] == '8192':\n"
                "        hit['args'] = args + ['--pcie-mode', 'kernel']\n"
                "    return hit\n", encoding="utf-8")
        elif policy.exists():
            policy.unlink()
        data = core.FRONT / "data"
        data.mkdir(parents=True, exist_ok=True)
        state = core.ROOT / "state"
        state.mkdir(parents=True, exist_ok=True)
        setting_path = state / "auto-pcie.txt"
        if auto_pcie_file is not None:
            setting_path.write_text(auto_pcie_file, encoding="utf-8")
        elif setting_path.exists():
            setting_path.unlink()
        (data / "qwen4-prior-profile.bin").touch()
        (data / "draft_vocab.bin").touch()
        (core.ROOT / "bin").mkdir(exist_ok=True)
        (core.ROOT / "bin/strata.exe").touch()
        if profile_id == "gsq_k":
            (core.ROOT / "bin/kquants").mkdir(parents=True, exist_ok=True)
            (core.ROOT / "bin/kquants/strata.exe").touch()

        key = "old-gsq-folder" if legacy else "renamed-catalog-entry"
        folder = core.MODELS / key
        folder.mkdir(exist_ok=True)
        (folder / "model.json").write_text(json.dumps({"name": "arbitrary display name"}),
                                           encoding="utf-8")
        pack = folder / ("gsq-native-pack" if legacy else "pack")
        native = folder / ("qwen4-gsq-trunk40.gguf" if legacy else "trunk.gguf")
        ple = folder / "ple.gguf"
        mtp = folder / ("mtp-q4-from-gsq" if legacy else "mtp")
        (pack / "tokenizer").mkdir(parents=True, exist_ok=True)
        (pack / "tokenizer/tokenizer.json").write_text("{}", encoding="utf-8")
        write_native(native, profile_id)
        ple_type = ple_type or PROFILE_TYPES[profile_id]["ple"][0]
        write_ple(ple, ple_type)
        write_pack(pack, profile_id, native)
        write_mtp(mtp)
        if ud4_engine:
            ud4 = core.ROOT / "bin/ud4"
            ud4.mkdir(parents=True, exist_ok=True)
            (ud4 / "strata.exe").touch()
        device = SimpleNamespace(probe_device=Mock(return_value={"supported": True, "gpu_mib": 20000}))
        with (patch.dict(os.environ, switches),
              patch.dict(sys.modules, hip_device=device, model_profiles=profiles),
              compact_fixture_sizes(native, ple, mtp)):
            if auto_pcie is None:
                os.environ.pop("STRATA_LOCAL_AUTO_PCIE", None)
            if local_launch and not enable_xl_prefill_8192 and xl_prefill_setting is None:
                os.environ.pop("STRATA_LOCAL_XL_PREFILL_8192", None)
            with patch.object(core, "fast_memory_available", Mock(return_value=fast_memory),
                              create=True):
                return core.config(key, ctx=ctx, spec=spec, effort=effort,
                                   local_launch=local_launch)

    def test_local_launch_auto_pcie_setting_file_and_environment_precedence(self):
        default = self.model_config("gsq", local_launch=True)
        self.assertNotIn("pcie_policy_called", default)
        unset = self.model_config("gsq", local_launch=True, auto_pcie_file="on")
        self.assertTrue(unset["pcie_policy_called"])
        explicit_off = self.model_config("gsq", local_launch=True, auto_pcie="0",
                                         auto_pcie_file="on")
        self.assertNotIn("pcie_policy_called", explicit_off)
        non_local = self.model_config("gsq", auto_pcie_file="on")
        self.assertNotIn("pcie_policy_called", non_local)

    def test_local_launch_prefer_8192_requires_policy_candidate_and_fast_memory(self):
        eligible = self.model_config("xl", ctx=262144, ud4_engine=True, local_launch=True,
                                     auto_pcie_file="prefer-8192", pcie_kernel_candidate=True)
        self.assertEqual(self.prefill(eligible), "8192")
        self.assertIn("--pcie-mode", eligible["args"])
        for changes in ({"pcie_kernel_candidate": False},
                        {"pcie_kernel_candidate": True, "fast_memory": False},
                        {"pcie_policy": False}):
            with self.subTest(changes=changes):
                fallback = self.model_config("xl", ctx=262144, ud4_engine=True,
                                             local_launch=True, auto_pcie_file="prefer-8192",
                                             **changes)
                self.assertEqual(self.prefill(fallback), "2048")
                self.assertNotIn("--pcie-mode", fallback["args"])
        explicit_zero = self.model_config("xl", ctx=262144, ud4_engine=True,
                                          local_launch=True, auto_pcie_file="prefer-8192",
                                          xl_prefill_setting="0", pcie_kernel_candidate=True)
        self.assertEqual(self.prefill(explicit_zero), "2048")
        non_xhigh = self.model_config("xl", ctx=262144, ud4_engine=True,
                                      local_launch=True, auto_pcie_file="prefer-8192",
                                      pcie_kernel_candidate=True, effort="high")
        self.assertEqual(self.prefill(non_xhigh), "2048")
        bad_setting = self.model_config("xl", ctx=262144, ud4_engine=True,
                                        local_launch=True, auto_pcie_file="maybe",
                                        pcie_kernel_candidate=True)
        self.assertEqual(self.prefill(bad_setting), "2048")

    def test_local_launch_auto_pcie_does_not_change_gsq_or_swift_prefill(self):
        for profile_id in ("gsq", "swift"):
            with self.subTest(profile=profile_id):
                config = self.model_config(profile_id, local_launch=True,
                                           auto_pcie_file="prefer-8192")
                self.assertEqual(self.prefill(config), "2048")

    def test_auto_pcie_is_opt_in_and_applies_fixture_policy(self):
        default = self.model_config("gsq")
        self.assertNotIn("pcie_policy_called", default)
        enabled = self.model_config("gsq", auto_pcie=True)
        self.assertTrue(enabled["pcie_policy_called"])

    def test_auto_pcie_yields_to_explicit_xl_switch_and_missing_policy(self):
        xl = self.model_config("xl", ctx=262144, enable_xl_prefill_8192=True,
                               xl_pcie_kernel="1", auto_pcie=True, ud4_engine=True)
        self.assertNotIn("pcie_policy_called", xl)
        self.assertIn("--pcie-mode", xl["args"])
        missing = self.model_config("gsq", auto_pcie=True, pcie_policy=False)
        self.assertNotIn("pcie_policy_called", missing)

    def test_auto_pcie_switch_is_removed_from_child_environment(self):
        config = self.model_config("gsq", auto_pcie=True)
        self.assertNotIn("STRATA_LOCAL_AUTO_PCIE", config["env"])
        child = self.loaded_core.engine_environment("test-key", config["env"])
        self.assertNotIn("STRATA_LOCAL_AUTO_PCIE", child)

    def test_core_config_selects_standard_and_legacy_directory_layouts(self):
        for legacy, profile_id in ((False, "swift"), (True, "gsq")):
            with self.subTest(legacy=legacy):
                config = self.model_config(profile_id, legacy=legacy)
                self.assertEqual(config["profile"], profile_id, config["profile_reason"])
                self.assertEqual(Path(config["exe"]), self.root / "bin/strata.exe")

    def test_core_config_uses_selected_kquants_engine_with_default_cache_and_env(self):
        config = self.model_config("gsq_k")
        self.assertEqual(config["profile"], "gsq_k")
        self.assertEqual(Path(config["exe"]), self.root / "bin/kquants/strata.exe")
        self.assertEqual(config["args"][config["args"].index("--expert-cache") + 1], "auto")
        self.assertFalse(set(config["env"]) & {
            "STRATA_GFX1100_IQ_AUTO", "STRATA_GFX1100_KV_FAST",
            "STRATA_GFX1100_PF_TILE", "STRATA_DF_PLE", "STRATA_ADAPT_OVERLAP",
            "STRATA_GFX1100_UD4", "STRATA_Q4F_BLOCKS",
        })

    @staticmethod
    def prefill(config):
        return config["args"][config["args"].index("--prefill") + 1]

    def test_core_config_keeps_default_prefill_and_original_cache_paths(self):
        config = self.model_config("gsq", ctx=262144)
        self.assertEqual(self.prefill(config), "2048")
        self.assertEqual(config["cache_dir"], str(self.root / "cache/renamed-catalog-entry"))
        self.assertEqual(config["pin_dir"], str(self.root / "pins/renamed-catalog-entry"))
        self.assertNotIn("STRATA_LOCAL_IQ3_PREFILL_4096", config["env"])
        self.assertEqual(self.loaded_core.ENV.get("STRATA_LOCAL_IQ3_PREFILL_4096"), "0")
        self.assertNotIn("STRATA_LOCAL_IQ3_PREFILL_4096",
                         self.loaded_core.engine_environment("test-key", config["env"]))

    def test_explicit_prefill_4096_requires_verified_iq3_q8_and_supported_context_spec(self):
        for profile_id in ("gsq", "swift"):
            for ctx in (131072, 262144):
                with self.subTest(profile=profile_id, ctx=ctx):
                    config = self.model_config(profile_id, ple_type="Q8_0", ctx=ctx,
                                               spec=4, enable_prefill_4096=True)
                    self.assertEqual(self.prefill(config), "4096")
                    self.assertEqual(config["cache_dir"],
                                     str(self.root / "cache-pf4096/renamed-catalog-entry"))
                    self.assertEqual(config["pin_dir"],
                                     str(self.root / "pins-pf4096/renamed-catalog-entry"))
                    self.assertIn("已按显式环境变量启用 4096 prefill", config["profile_reason"])
                    self.assertNotIn("STRATA_LOCAL_IQ3_PREFILL_4096", config["env"])
                    self.assertEqual(self.loaded_core.ENV.get("STRATA_LOCAL_IQ3_PREFILL_4096"), "1")
                    self.assertNotIn("STRATA_LOCAL_IQ3_PREFILL_4096",
                                     self.loaded_core.engine_environment("test-key", config["env"]))

    def test_explicit_prefill_4096_is_rejected_for_bf16_non_iq3_context_or_spec(self):
        cases = (
            ("gsq", "BF16", 131072, 4, False, "PLE 类型必须为 Q8_0"),
            ("iq4", "IQ4_NL", 131072, 4, True, "需要已验证的 gsq 或 swift profile"),
            ("swift", "Q8_0", 106496, 4, False, "ctx 必须为 131072 或 262144"),
            ("gsq", "Q8_0", 262144, 3, False, "spec 必须为 4"),
        )
        for profile_id, ple_type, ctx, spec, ud4, reason_fragment in cases:
            with self.subTest(profile=profile_id, ple=ple_type, ctx=ctx, spec=spec):
                config = self.model_config(profile_id, ple_type=ple_type, ctx=ctx, spec=spec,
                                           enable_prefill_4096=True, ud4_engine=ud4)
                self.assertEqual(self.prefill(config), "2048")
                self.assertEqual(config["cache_dir"], str(self.root / "cache/renamed-catalog-entry"))
                self.assertEqual(config["pin_dir"], str(self.root / "pins/renamed-catalog-entry"))
                self.assertIn(reason_fragment, config["profile_reason"])

    def test_verified_xl_defaults_to_2048_and_original_cache_paths(self):
        config = self.model_config("xl", ctx=262144, ud4_engine=True)
        self.assertEqual(config["profile"], "xl")
        self.assertEqual(self.prefill(config), "2048")
        self.assertEqual(config["cache_dir"], str(self.root / "cache/renamed-catalog-entry"))
        self.assertEqual(config["pin_dir"], str(self.root / "pins/renamed-catalog-entry"))

    def test_explicit_xl_prefill_8192_requires_verified_xl_settings(self):
        key = "renamed-catalog-entry"
        config = self.model_config("xl", ctx=262144, spec=4,
                                   enable_xl_prefill_8192=True, ud4_engine=True)
        self.assertEqual(self.prefill(config), "8192")
        self.assertEqual(config["cache_dir"], str(self.root / "cache-pf8192" / key))
        self.assertEqual(config["pin_dir"], str(self.root / "pins-pf8192" / key))
        self.assertIn("已按显式环境变量为 XL 启用 8192 prefill", config["profile_reason"])
        self.assertNotIn("STRATA_LOCAL_XL_PREFILL_8192", config["env"])
        self.assertNotIn("STRATA_LOCAL_IQ3_PREFILL_4096", config["env"])
        child_env = self.loaded_core.engine_environment("test-key", config["env"])
        self.assertNotIn("STRATA_LOCAL_XL_PREFILL_8192", child_env)
        self.assertNotIn("STRATA_LOCAL_IQ3_PREFILL_4096", child_env)

    def test_xl_kernel_only_changes_mode_reason_and_storage(self):
        options = dict(ctx=262144, enable_xl_prefill_8192=True, ud4_engine=True)
        fast = self.model_config("xl", **options)
        self.assertNotIn("--pcie-mode", fast["args"])
        kernel = self.model_config("xl", xl_pcie_kernel="1", **options)
        self.assertEqual(self.prefill(kernel), "8192")
        self.assertIn("--pcie-mode kernel", kernel["profile_reason"])
        self.assertTrue(kernel["profile_reason"].startswith(fast["profile_reason"]))
        key = "renamed-catalog-entry"
        self.assertEqual(kernel, dict(fast, args=fast["args"] + ["--pcie-mode", "kernel"],
                                      cache_dir=str(self.root / "cache-pf8192-kernel" / key),
                                      pin_dir=str(self.root / "pins-pf8192-kernel" / key),
                                      profile_reason=kernel["profile_reason"]))

    def test_xl_kernel_requires_exact_one_and_approved_prefill(self):
        options = dict(ctx=262144, enable_xl_prefill_8192=True, ud4_engine=True)
        fast = self.model_config("xl", **options)
        for value in ("", "01", "true", "1 ", " 1"):
            with self.subTest(value=value):
                self.assertEqual(self.model_config("xl", xl_pcie_kernel=value, **options), fast)
        for profile, changes in (("xl", dict(enable_xl_prefill_8192=False)),
                                 ("xl", dict(ctx=131072)), ("xl", dict(spec=3)),
                                 ("xl", dict(ple_type="Q8_0")), ("iq4", {}),
                                 ("gsq", {}), ("swift", {})):
            with self.subTest(profile=profile, changes=changes):
                opts = {**options, **changes}
                baseline = self.model_config(profile, **opts)
                self.assertEqual(self.prefill(baseline), "2048")
                self.assertNotIn("--pcie-mode", baseline["args"])
                self.assertEqual(self.model_config(profile, xl_pcie_kernel="1", **opts), baseline)

    def test_xl_kernel_does_not_bypass_missing_ud4_engine(self):
        config = self.model_config("xl", ctx=262144, enable_xl_prefill_8192=True, xl_pcie_kernel="1")
        self.assertIsNone(config["profile"])
        self.assertEqual(self.prefill(config), "2048")
        self.assertNotIn("--pcie-mode", config["args"])

    def test_xl_kernel_combined_with_iq3_switch_and_child_cleanup(self):
        switch = "STRATA_LOCAL_XL_PCIE_KERNEL"
        for profile in ("xl", "gsq", "swift"):
            with self.subTest(profile=profile):
                options = dict(ctx=262144, enable_prefill_4096=True, enable_xl_prefill_8192=True,
                               ud4_engine=True)
                baseline = self.model_config(profile, **options)
                config = self.model_config(profile, xl_pcie_kernel="1", **options)
                if profile == "xl":
                    self.assertEqual(self.prefill(config), "8192")
                    self.assertEqual(config["args"], baseline["args"] + ["--pcie-mode", "kernel"])
                else:
                    self.assertEqual(self.prefill(config), "4096")
                    self.assertEqual(config, baseline)
                self.assertNotIn(switch, config["env"])
                self.assertNotIn(switch, self.loaded_core.ENV)
                child = self.loaded_core.engine_environment("test-key", {**config["env"], switch: "1"})
                for name in (switch, "STRATA_LOCAL_XL_PREFILL_8192", "STRATA_LOCAL_IQ3_PREFILL_4096"):
                    self.assertNotIn(name, child)

    def test_xl_kernel_launcher_only_adds_local_switch(self):
        fast = (WINDOWS_LOCAL / "启动-Q4_K_XL-256K-快速预填充.cmd").read_text(encoding="ascii")
        kernel = (WINDOWS_LOCAL / "启动-Q4_K_XL-256K-快速预填充-专家加速.cmd").read_text(encoding="ascii")
        prefill = 'set "STRATA_LOCAL_XL_PREFILL_8192=1"'
        self.assertLess(fast.index("setlocal"), fast.index(prefill))
        self.assertEqual(kernel, fast.replace(prefill, prefill + '\nset "STRATA_LOCAL_XL_PCIE_KERNEL=1"'))

    def test_xl_switch_rejects_wrong_profile_ple_context_or_spec(self):
        cases = (
            ("iq4", "IQ4_NL", 262144, 4, "需要已验证的 xl profile"),
            ("xl", "Q8_0", 262144, 4,
             "该优化配置未实测兼容 PLE Q8_0"),
            ("xl", "IQ4_NL", 131072, 4,
             "ctx 必须为 262144"),
            ("xl", "IQ4_NL", 262144, 3,
             "spec 必须为 4"),
        )
        for profile_id, ple_type, ctx, spec, reason_fragment in cases:
            with self.subTest(profile=profile_id, ple=ple_type, ctx=ctx, spec=spec):
                config = self.model_config(profile_id, ple_type=ple_type,
                                           ctx=ctx, spec=spec, enable_xl_prefill_8192=True,
                                           ud4_engine=True)
                self.assertEqual(self.prefill(config), "2048")
                key = "renamed-catalog-entry"
                self.assertEqual(config["cache_dir"], str(self.root / "cache" / key))
                self.assertEqual(config["pin_dir"], str(self.root / "pins" / key))
                self.assertIn(reason_fragment, config["profile_reason"])

    def test_iq3_and_xl_prefill_switches_do_not_enable_each_other(self):
        config = self.model_config("xl", ple_type="IQ4_NL", ctx=262144,
                                   spec=4, enable_prefill_4096=True, ud4_engine=True)
        self.assertEqual(self.prefill(config), "2048")
        self.assertIn("需要已验证的 gsq 或 swift profile", config["profile_reason"])

        config = self.model_config("gsq", ple_type="Q8_0", ctx=262144,
                                   spec=4, enable_xl_prefill_8192=True)
        self.assertEqual(self.prefill(config), "2048")
        self.assertIn("需要已验证的 xl profile", config["profile_reason"])

    def test_core_config_falls_back_when_ud4_engine_is_missing(self):
        config = self.model_config("iq4")
        self.assertIsNone(config["profile"])
        self.assertIn("bin/ud4/strata.exe", config["profile_reason"])
        self.assertEqual(Path(config["exe"]), self.root / "bin/strata.exe")
        self.assertEqual(Path(config["cwd"]), self.root / "bin")
        args = config["args"]
        self.assertEqual(args[args.index("--expert-cache") + 1], "auto")
        self.assertNotIn("--suffix-draft", args)
        self.assertNotIn("STRATA_GFX1100_UD4", config["env"])
        self.assertNotIn("STRATA_ADAPT_OVERLAP", config["env"])

    def load_importer(self):
        spec = importlib.util.spec_from_file_location("import_qwen4", WINDOWS_LOCAL / "import_qwen4.py")
        importer = importlib.util.module_from_spec(spec)
        with (patch.dict(os.environ, {"SystemRoot": str(self.root)}),
              patch.dict(sys.modules, core=self.load_core()),
              patch.object(sys, "path", sys.path.copy())):
            spec.loader.exec_module(importer)
        return importer

    def test_two_explicit_gguf_names_are_accepted_by_check_selector(self):
        importer = self.load_importer()
        first = self.root / "any-first-name.gguf"
        second = self.root / "any-ple-name.gguf"
        first.touch()
        second.touch()
        with (patch.object(importer.core, "inspect", return_value="Q8_0") as inspect,
              patch.object(importer.core, "add") as add,
              patch.object(sys, "argv", ["import_qwen4.py", str(first), str(second), "--check"]),
              redirect_stdout(StringIO())):
            importer.main()
        inspect.assert_called_once_with(first.resolve(), second.resolve())
        add.assert_not_called()

    def test_implicit_second_shard_keeps_original_bf16_despite_shared_q8(self):
        importer = self.load_importer()
        first = self.root / "original-00001-of-00002.gguf"
        second = self.root / "original-00002-of-00002.gguf"
        first.touch()
        write_ple(second, "BF16")
        shared = importer.core.MODELS / "GSQ/ple.gguf"
        shared.parent.mkdir()
        write_ple(shared, "Q8_0")
        with (patch.object(importer.core, "inspect", return_value="BF16") as inspect,
              patch.object(importer.core, "add") as add,
              patch.object(sys, "argv", ["import_qwen4.py", str(first)]),
              redirect_stdout(StringIO())):
            importer.main()
        inspect.assert_called_once_with(first.resolve(), second.resolve())
        add.assert_called_once_with(first.resolve(), second.resolve())


if __name__ == "__main__":
    unittest.main()
