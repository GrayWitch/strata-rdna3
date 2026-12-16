"""Offline tests of the HIP probe's parent process and JSON contract."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

if __package__:
    from .windows_local import hip_device, model_profiles
else:
    from windows_local import hip_device, model_profiles


DLL = Path(__file__).parent / 'fake runtime' / 'amdhip64_7.dll'
GPU = {'count': 1, 'name': 'AMD Radeon RX 7900 XT', 'gpu_mib': 20480}


def reply(data, rc=0):
    stdout = data if isinstance(data, bytes) else json.dumps(data).encode('utf-8')
    return subprocess.CompletedProcess([], rc, stdout, b'private-stderr')


@patch.object(subprocess, 'run')
class DeviceProbeTests(unittest.TestCase):
    def test_single_gpu_isolated_process_and_environment(self, run):
        run.return_value = reply(GPU)
        for mask in ('1', ''):
            env = {'HIP_VISIBLE_DEVICES': mask, 'STRATA_API_KEY': 'fake-key',
                   'OPENAI_API_KEY': 'fake-key', 'HF_TOKEN': 'fake-token'}
            with self.subTest(mask=mask), patch.object(os, 'environ', env):
                run.reset_mock()
                device = hip_device.probe_device(DLL)
                self.assertIs(device['supported'], True)
                for key, value in GPU.items():
                    self.assertEqual(device[key], value)
                run.assert_called_once()
                cmd, = run.call_args.args
                opts = run.call_args.kwargs
                self.assertEqual(cmd, [sys.executable, '-I', '-B', '-X', 'utf8',
                                       str(Path(hip_device.__file__).resolve()), '--probe', str(DLL.resolve())])
                self.assertEqual(opts['env'], {'HIP_VISIBLE_DEVICES': mask})
                self.assertFalse(opts['shell'])
                self.assertGreater(opts['timeout'], 0)
                self.assertEqual(opts['stdout'], subprocess.PIPE)
                self.assertEqual(opts['stderr'], subprocess.DEVNULL)
                if os.name == 'nt':
                    self.assertTrue(opts['creationflags'] & subprocess.CREATE_NO_WINDOW)

    def test_optional_free_vram_is_bounded(self, run):
        for value in (0, 19200, 20480):
            run.return_value = reply(dict(GPU, free_mib=value))
            self.assertEqual(hip_device.probe_device(DLL)['free_mib'], value)
        for value in (True, -1, 20481, '19200'):
            run.return_value = reply(dict(GPU, free_mib=value))
            self.assertFalse(hip_device.probe_device(DLL)['supported'])

    def test_device_and_runtime_mismatches(self, run):
        for data, reason in [({'count': 0}, '0 个'), ({'count': 2}, '2 个'),
                             (dict(GPU, name='AMD Radeon RX 7900 XTX'), '型号'),
                             ({'error': 'load'}, '载入'),
                             ({'error': 'hipDeviceTotalMem', 'code': 7}, 'hipDeviceTotalMem')]:
            with self.subTest(data=data):
                run.return_value = reply(data)
                device = hip_device.probe_device(DLL)
                self.assertIs(device['supported'], False)
                self.assertIn(reason, device['reason'])

    def test_out_of_range_memory_rejected_before_model_read(self, run):
        # The probe reports measured MiB; the profile selector owns the VRAM range.
        reader = Mock()
        for mib in (16384, 24576):
            with self.subTest(mib=mib):
                run.return_value = reply(dict(GPU, gpu_mib=mib))
                device = hip_device.probe_device(DLL)
                self.assertEqual(device['gpu_mib'], mib)
                profile, reason = model_profiles.select_profile(
                    DLL, DLL, DLL, DLL, reader, device['gpu_mib'])
                self.assertIsNone(profile)
                self.assertIn('显存', reason)
                reader.assert_not_called()

    def test_process_failures_do_not_echo_diagnostics(self, run):
        run.side_effect = [subprocess.TimeoutExpired('private-command', 10),
                           OSError('private-error'), reply(GPU, rc=1)]
        for reason in ('超时', '启动', '异常退出'):
            with self.subTest(reason=reason):
                device = hip_device.probe_device(DLL)
                self.assertIs(device['supported'], False)
                self.assertIn(reason, device['reason'])
                self.assertNotIn('private', str(device))

    def test_bad_output_fails_closed(self, run):
        for data in (b'', b'\xff', b'{private-output', b'{"count":2,"count":1,"name":"AMD Radeon RX 7900 XT","gpu_mib":20480}',
                     [], dict(GPU, supported=True), dict(GPU, gpu_mib=0), dict(GPU, gpu_mib=True)):
            with self.subTest(data=data):
                run.return_value = reply(data)
                device = hip_device.probe_device(DLL)
                self.assertIs(device['supported'], False)
                self.assertIn('输出无效', device['reason'])
                self.assertNotIn('private', str(device))


if __name__ == '__main__':
    unittest.main()
