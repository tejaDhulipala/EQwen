"""Cumulative CPU, GPU and ANE energy from Apple's IOReport "Energy Model" counters, without root."""
import ctypes as C
from time import monotonic_ns

_cf = C.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
_io = C.CDLL("/usr/lib/libIOReport.dylib")
P = C.c_void_p


def _f(lib, name, res, *args):
    f = getattr(lib, name); f.restype = res; f.argtypes = args
    return f


_str = _f(_cf, "CFStringCreateWithCString", P, P, C.c_char_p, C.c_uint32)
_get = _f(_cf, "CFStringGetCString", C.c_bool, P, C.c_char_p, C.c_long, C.c_uint32)
_value = _f(_cf, "CFDictionaryGetValue", P, P, P)
_count = _f(_cf, "CFArrayGetCount", C.c_long, P)
_at = _f(_cf, "CFArrayGetValueAtIndex", P, P, C.c_long)
_release = _f(_cf, "CFRelease", None, P)
_group = _f(_io, "IOReportCopyChannelsInGroup", P, P, P, C.c_uint64, C.c_uint64, C.c_uint64)
_subscribe = _f(_io, "IOReportCreateSubscription", P, P, P, C.POINTER(P), C.c_uint64, P)
_samples = _f(_io, "IOReportCreateSamples", P, P, P, P)
_name = _f(_io, "IOReportChannelGetChannelName", P, P)
_unit = _f(_io, "IOReportChannelGetUnitLabel", P, P)
_int = _f(_io, "IOReportSimpleGetIntegerValue", C.c_int64, P, C.c_int32)
UNITS = {"mJ": 1e-3, "uJ": 1e-6, "nJ": 1e-9}


def _text(ref):
    buf = C.create_string_buffer(256)
    return buf.value.decode() if ref and _get(ref, buf, 256, 0x08000100) else ""


class Counters:
    def __init__(self):
        group = _str(None, b"Energy Model", 0x08000100)
        self.key = _str(None, b"IOReportChannels", 0x08000100)
        channels = _group(group, None, 0, 0, 0)
        self.sub = P()
        self.handle = _subscribe(None, channels, C.byref(self.sub), 0, None)
        if not self.handle:
            raise RuntimeError("IOReport subscription refused")

    def read(self):
        """Return (monotonic ns before, after, {channel: cumulative joules})."""
        a = monotonic_ns()
        sample = _samples(self.handle, self.sub, None)
        b = monotonic_ns()
        if not sample:
            raise RuntimeError("IOReport sample failed")
        try:
            rows = _value(sample, self.key)
            out = {}
            for i in range(_count(rows)):
                row = _at(rows, i)
                unit = _text(_unit(row)).strip()
                if unit in UNITS:
                    out[_text(_name(row))] = _int(row, 0) * UNITS[unit]
            return a, b, out
        finally:
            _release(sample)


class GpuActivity:
    """Cumulative GPU residency (off ticks, total ticks) from the GPU performance states."""
    _n = staticmethod(_f(_io, "IOReportStateGetCount", C.c_int32, P))
    _state = staticmethod(_f(_io, "IOReportStateGetNameForIndex", P, P, C.c_int32))
    _res = staticmethod(_f(_io, "IOReportStateGetResidency", C.c_int64, P, C.c_int32))

    def __init__(self):
        channels = _group(_str(None, b"GPU Stats", 0x08000100),
                          _str(None, b"GPU Performance States", 0x08000100), 0, 0, 0)
        self.key = _str(None, b"IOReportChannels", 0x08000100)
        self.sub = P()
        self.handle = _subscribe(None, channels, C.byref(self.sub), 0, None)
        if not self.handle:
            raise RuntimeError("IOReport GPU subscription refused")

    def read(self):
        sample = _samples(self.handle, self.sub, None)
        try:
            rows = _value(sample, self.key)
            row = next(r for r in (_at(rows, i) for i in range(_count(rows))) if _text(_name(r)) == "GPUPH")
            states = [(_text(self._state(row, j)), self._res(row, j)) for j in range(self._n(row))]
            if states[0][0] != "OFF":
                raise RuntimeError("Unexpected GPU state layout")
            return states[0][1], sum(t for _, t in states)
        finally:
            _release(sample)
