"""Inspect gfx1100 HIP MMQ objects without executing a model or changing a build.

Point --objects at the directory of the active template instances, not a
reconfigured build containing stale originals. The HIP clang bundle must be
uncompressed. Requires llvm-readelf and llvm-objdump from the HIP toolchain.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import tempfile


BUNDLE = b'__CLANG_OFFLOAD_BUNDLE__'
SYMBOL = re.compile(r'_ZL9mul_mat_qIL9ggml_type(\d+)ELi(\d+)ELb([01])EE')
TYPES = {'iq3_s': 21, 'iq3_xxs': 18, 'iq4_xs': 23, 'iq4_nl': 20, 'q8_0': 8}


def extract(data):
    start = data.index(BUNDLE)
    pos = start + len(BUNDLE)
    count, = struct.unpack_from('<Q', data, pos)
    pos += 8
    found = []
    for _ in range(count):
        offset, size, length = struct.unpack_from('<QQQ', data, pos)
        pos += 24
        target = data[pos:pos + length].split(b':')[0]
        pos += length
        if target.endswith(b'--gfx1100'):
            elf = data[start + offset:start + offset + size]
            if len(elf) != size or not elf.startswith(b'\x7fELF'):
                raise ValueError('Invalid gfx1100 code object')
            found.append(elf)
    if len(found) != 1:
        raise ValueError(f'Expected exactly one gfx1100 bundle, got {len(found)}')
    return found[0]


def parse(notes, disasm, code):
    section = re.search(r'\[\s*(\d+)\] \.text\s+PROGBITS\s+(\w+)\s+(\w+)\s+(\w+)', notes)
    if not section:
        raise ValueError('Missing ELF .text')
    addr, offset, length = (int(x, 16) for x in section.groups()[1:])
    symbols = {}
    for base, size, index, name in re.findall(
            r'^\s*\d+:\s+(\w+)\s+(\d+)\s+FUNC\s+\w+\s+\w+\s+(\d+)\s+(\S+)', notes, re.M):
        if index == section[1] and SYMBOL.match(name):
            start = int(base, 16) - addr
            end = start + int(size)
            if not (0 <= start < end <= length and offset + end <= len(code)):
                raise ValueError('Invalid ELF function span')
            symbols[name] = hashlib.sha256(code[offset + start:offset + end]).hexdigest()

    bodies = dict(re.findall(r'^\w+ <([^>]+)>:\n(.*?)(?=^\w+ <|\Z)', disasm, re.M | re.S))
    rows = []
    for block in notes.split('  - .args:'):
        name = re.search(r'^    \.name:\s+(\S+)', block, re.M)
        if not name or not (key := SYMBOL.match(name[1])):
            continue
        t, j, fb = map(int, key.groups())
        fields = dict(re.findall(r'^    \.(\w+):\s+(\d+)', block, re.M))
        body = bodies[name[1]]
        if not body.strip():
            raise ValueError('No disassembly for ' + name[1])
        rows.append(dict(isa_sha256=symbols[name[1]], type=t, j=j, fallback=fb, vgpr=int(fields['vgpr_count']),
                         spill=int(fields['vgpr_spill_count']), sgpr_spill=int(fields['sgpr_spill_count']),
                         private_bytes=int(fields['private_segment_fixed_size']),
                         scratch_ops=len(re.findall(r'^\s*scratch_(?:load|store)', body, re.M)),
                         wmma_ops=len(re.findall(r'^\s*v_wmma_', body, re.M))))
    if not any(r['j'] == 128 and r['fallback'] == 0 and r['wmma_ops'] for r in rows):
        raise ValueError('Compiled J=128 WMMA kernel not found in this object')
    return rows


def inspect(objects, llvm):
    result = {}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'kernel.co'
        for q in TYPES:
            files = list(objects.rglob('mmq-instance-' + q + '.cu.obj'))
            if len(files) != 1:
                raise ValueError(f'Expected one {q} object, got {files}')
            code = extract(files[0].read_bytes())
            path.write_bytes(code)
            notes, asm = [subprocess.check_output([llvm / tool, *flags, path], text=True)
                          for tool, flags in [('llvm-readelf', ['-n', '-sW', '-SW']),
                                              ('llvm-objdump', ['-d'])]]
            rows = parse(notes, asm, code)
            if any(r['type'] != TYPES[q] for r in rows):
                raise ValueError(f'Unexpected GGML type for {q}')
            result[q] = dict(sha256=hashlib.sha256(code).hexdigest(), kernels=rows)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--objects', required=True, type=Path)
    parser.add_argument('--llvm', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(args.objects, args.llvm), indent=2))
