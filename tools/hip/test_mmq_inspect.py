from pathlib import Path
import hashlib
import struct
import tempfile
import unittest

import mmq_inspect as mmq


class TestMMQInspection(unittest.TestCase):
    def test_bundle(self):
        tag = b'hip-amdgcn-amd-amdhsa--gfx1100:xnack-'
        code = b'\x7fELFpayload'
        header = mmq.BUNDLE + struct.pack('<Q', 2) + struct.pack('<QQQ', 0, 0, 4) + b'host'
        image = header + struct.pack('<QQQ', len(header) + 24 + len(tag), len(code), len(tag)) + tag + code
        self.assertEqual(mmq.extract(b'object' + image + b'tail'), code)
        with self.assertRaises(ValueError):
            mmq.extract(image[:-1])
        with self.assertRaises(ValueError):
            mmq.extract(image.replace(b'gfx1100', b'gfx1200'))

    def test_metadata_and_instructions(self):
        name = '_ZL9mul_mat_qIL9ggml_type23ELi128ELb0EEv'
        notes = f'''  [ 8] .text PROGBITS 0000000000001000 000002 00000c 00 AX 0 0 256
   42: 0000000000001004 4 FUNC GLOBAL PROTECTED 8 {name}
  - .args:
    .name: {name}
    .vgpr_count: 199
    .vgpr_spill_count: 2
    .sgpr_spill_count: 0
    .private_segment_fixed_size: 8
'''
        asm = f'1004 <{name}>:\n v_wmma_test\n scratch_store_dword\n1008 <other>:\n scratch_load_dword\n'
        binary = b'HEADERtest....'
        row, = mmq.parse(notes, asm, binary)
        self.assertEqual(row['isa_sha256'], hashlib.sha256(b'test').hexdigest())
        self.assertEqual((row['type'], row['j'], row['fallback']), (23, 128, 0))
        self.assertEqual((row['spill'], row['private_bytes'], row['scratch_ops'], row['wmma_ops']), (2, 8, 1, 1))
        with self.assertRaises(ValueError):
            mmq.parse(notes, asm, binary[:7])
        with self.assertRaises(ValueError):
            mmq.parse(notes, asm.replace('v_wmma', 'v_other'), binary)

    def test_stale_objects(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for directory in ['original', 'overlay']:
                (base / directory).mkdir()
                (base / directory / 'mmq-instance-iq3_s.cu.obj').touch()
            with self.assertRaisesRegex(ValueError, 'Expected one iq3_s'):
                mmq.inspect(base, base)


if __name__ == '__main__':
    unittest.main()
