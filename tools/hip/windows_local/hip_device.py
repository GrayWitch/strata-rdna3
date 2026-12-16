"""Probe the deployed HIP runtime without initializing it in the long-lived server."""
import json
import os
from pathlib import Path
import subprocess
import sys


_TIMEOUT_SECONDS = 10
_TARGET = 'AMD Radeon RX 7900 XT'
# Pass device visibility through verbatim (including an empty mask), never the server env.
_PROBE_ENV = ('SystemRoot', 'WINDIR', 'TEMP', 'TMP', 'LOCALAPPDATA', 'USERPROFILE',
              'PROGRAMDATA', 'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES',
              'CUDA_VISIBLE_DEVICES', 'GPU_DEVICE_ORDINAL')
_HIP_CALLS = ('hipGetDeviceCount', 'hipDeviceGetName', 'hipDeviceTotalMem')


def _probe_in_child(dll_path):
    import ctypes

    try:
        hip = ctypes.WinDLL(dll_path)
    except (OSError, AttributeError):
        return {'error': 'load'}
    try:
        count = ctypes.c_int()
        result = hip.hipGetDeviceCount(ctypes.byref(count))
        if result != 0:
            return {'error': 'hipGetDeviceCount', 'code': result}
        if count.value != 1:
            return {'count': count.value}
        name = ctypes.create_string_buffer(256)
        result = hip.hipDeviceGetName(name, len(name), 0)
        if result != 0:
            return {'error': 'hipDeviceGetName', 'code': result}
        total = ctypes.c_size_t()
        result = hip.hipDeviceTotalMem(ctypes.byref(total), 0)
        if result != 0:
            return {'error': 'hipDeviceTotalMem', 'code': result}
        device = {'count': 1, 'name': name.value.decode('utf-8'), 'gpu_mib': total.value >> 20}
        # A failed optional query must not invalidate previously working model profiles.
        try:
            free, capacity = ctypes.c_size_t(), ctypes.c_size_t()
            if (hip.hipMemGetInfo(ctypes.byref(free), ctypes.byref(capacity)) == 0
                    and free.value <= total.value and capacity.value > 0):
                device['free_mib'] = free.value >> 20
        except (OSError, AttributeError, ctypes.ArgumentError):
            pass
        return device
    except (AttributeError, OSError, ValueError, ctypes.ArgumentError):
        return {'error': 'read'}


def _failure(reason):
    return {'supported': False, 'reason': reason}


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError
    return fields


def _device_info(data):
    # Only accept the helper's wire formats. Never relay arbitrary error text or flags.
    if not isinstance(data, dict):
        raise ValueError
    if data == {'error': 'load'}:
        return _failure('无法载入 HIP runtime')
    if data == {'error': 'read'}:
        return _failure('HIP 设备读取失败')
    if (data.keys() == {'error', 'code'} and data['error'] in _HIP_CALLS
            and type(data['code']) is int and data['code'] != 0):
        return _failure(f"{data['error']} 失败：{data['code']}")
    count = data.get('count')
    if type(count) is not int or count < 0:
        raise ValueError
    if count != 1 and data.keys() == {'count'}:
        return dict(_failure(f'检测到 {count} 个 HIP 设备，快路径要求恰好 1 个'), count=count)
    if count != 1 or data.keys() - {'free_mib'} != {'count', 'name', 'gpu_mib'}:
        raise ValueError
    name, mib = data['name'], data['gpu_mib']
    if (not isinstance(name, str) or not name.strip() or not name.isprintable()
            or len(name) > 255 or type(mib) is not int or mib <= 0):
        raise ValueError
    if 'free_mib' in data and (type(data['free_mib']) is not int or not 0 <= data['free_mib'] <= mib):
        raise ValueError
    supported = name == _TARGET
    return dict(data, supported=supported,
                reason='实测硬件匹配' if supported else 'GPU 型号不匹配：' + name)


def probe_device(dll_path):
    """Return device facts after the helper has exited and released its HIP context."""
    try:
        script = Path(__file__).resolve()
        command = [sys.executable, '-I', '-B', '-X', 'utf8', str(script),
                   '--probe', str(Path(dll_path).resolve())]
        result = subprocess.run(
            command, cwd=script.parent, shell=False, timeout=_TIMEOUT_SECONDS,
            env={key: os.environ[key] for key in _PROBE_ENV if key in os.environ},
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
    except subprocess.TimeoutExpired:
        return _failure(f'HIP 设备探测超时（{_TIMEOUT_SECONDS} 秒）')
    except (OSError, ValueError, TypeError, RuntimeError, subprocess.SubprocessError):
        return _failure('无法启动 HIP 设备探测进程')
    if result.returncode != 0:
        return _failure(f'HIP 设备探测进程异常退出（{result.returncode}）')
    try:
        output = result.stdout
        if not isinstance(output, (bytes, str)) or not output or len(output) > 4096:
            raise ValueError
        if isinstance(output, bytes):
            output = output.decode('utf-8')
        return _device_info(json.loads(output, object_pairs_hook=_unique_fields))
    except (ValueError, RecursionError):
        return _failure('HIP 设备探测进程输出无效')


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] != '--probe':
        sys.exit(2)
    print(json.dumps(_probe_in_child(sys.argv[2])))
