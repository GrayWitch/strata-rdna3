"""Read-only AMD ADL telemetry on Windows x64. ABI: AMD display-library/include/adl_structures.h."""
import ctypes as c
from pathlib import Path
import os, uuid, struct

I, U, P = c.c_int, c.c_uint, c.c_void_p
T = c.c_char * 256

class Adapter(c.Structure):
    _fields_ = [('size', I), ('index', I), ('udid', T), ('bus', I), ('device', I), ('function', I),
                ('vendor', I), ('name', T), ('display', T), ('present', I), ('exists', I),
                ('driver', T), ('driver_ext', T), ('pnp', T), ('os_index', I)]

class Sensors(c.Structure):
    _fields_ = [('ids', c.c_ushort * 256), ('rate', U), ('reserved', I * 15)]

class Values(c.Structure):
    _fields_ = [('size', I), ('values', (I * 2) * 256)]

class Radeon:
    def __init__(self, card):
        self.card = card
        self.ctx = P()
        self.device = U()
        self.started = False
        self.dll = c.CDLL(str(Path(os.environ['SystemRoot'])/'System32/atiadlxx.dll'))
        self.malloc = c.CDLL('ucrtbase.dll').malloc
        self.malloc.restype = P
        self.malloc.argtypes = [c.c_size_t]
        self.alloc = c.CFUNCTYPE(P, I)(self.malloc)
        if self.dll.ADL2_Main_Control_Create(self.alloc, 1, c.byref(self.ctx)) != 0:
            raise OSError('ADL initialization failed')
        count = I()
        if self.dll.ADL2_Adapter_NumberOfAdapters_Get(self.ctx, c.byref(count)) or not 0 < count.value <= 256:
            raise OSError('ADL device count unavailable')
        rows = (Adapter * count.value)()
        if self.dll.ADL2_Adapter_AdapterInfo_Get(self.ctx, rows, c.sizeof(rows)):
            raise OSError('ADL adapter list unavailable')
        matches = {}
        for row in rows:
            if row.present and row.name.decode('mbcs','replace').strip().casefold() == card['name'].casefold():
                matches.setdefault((row.bus,row.device,row.function),row.index)
        if len(matches) != 1:
            raise OSError('No unique ADL adapter for ' + card['name'])
        self.index = next(iter(matches.values()))
        self.node = U()
        pnp = next(row.pnp for row in rows if row.index == self.index)
        self.cm = c.WinDLL('cfgmgr32.dll')
        self.has_node = bool(pnp) and self.cm.CM_Locate_DevNodeW(c.byref(self.node),pnp.decode('mbcs','replace'),0) == 0
        supported = Sensors()
        if self.call('Adapter_PMLog_Support_Get',c.byref(supported)) == 0 and self.call('Device_PMLog_Device_Create',c.byref(self.device)) == 0:
            supported.rate = 1000
            self.output = (c.c_ulonglong * 8)()
            self.started = self.call('Adapter_PMLog_Start',c.byref(supported),c.byref(self.output),self.device) == 0

    def call(self, fn, *args):
        try:
            return getattr(self.dll,'ADL2_'+fn)(self.ctx,self.index,*args)
        except (OSError,AttributeError):
            return -1

    def ok(self): return bool(self.ctx)
    def name(self): return self.card['name']

    def pci(self, pid):
        # Windows SDK pciprop.h: current generation, width and max generation.
        if not self.has_node:return None
        key = uuid.UUID('3ab22e31-8264-4b4e-9af5-a8d2d8e33e62').bytes_le + struct.pack('<I',pid)
        value,kind,size = U(),U(),U(4)
        if self.cm.CM_Get_DevNode_PropertyW(self.node,key,c.byref(kind),c.byref(value),c.byref(size),0)==0:
            return value.value or None

    def read(self):
        v = Values(); v.size = c.sizeof(v)
        result = {'mem_total': self.card['vram_bytes']}
        used = I()
        if self.call('Adapter_DedicatedVRAMUsage_Get',c.byref(used)) == 0 and used.value >= 0:
            result['mem_used'] = used.value << 20
        if self.call('New_QueryPMLogData_Get',c.byref(v)) == 0:
            fields = {k:n for k,(enabled,n) in enumerate(v.values) if enabled}
            for key,ids,lo,hi in [('util',(19,),0,100),('temp',(8,28),1,130),('power',(73,23,30),1,1500),('pcie_width',(41,),1,32)]:
                for sensor in ids:
                    if sensor in fields and lo <= fields[sensor] <= hi:
                        result[key] = fields[sensor]
                        break
        result['pcie_gen'] = self.pci(9)
        result['pcie_gen_max'] = self.pci(11)
        result['pcie_width'] = self.pci(10) or result.get('pcie_width')
        return result

    def close(self):
        if self.ctx:
            if self.started:self.call('Adapter_PMLog_Stop',self.device)
            if self.device.value:self.call('Device_PMLog_Device_Destroy',self.device)
            self.dll.ADL2_Main_Control_Destroy(self.ctx)
            self.ctx = P()

    def __del__(self):
        try:self.close()
        except Exception:pass
