"""Intel Open Image Denoise from numpy, through the library that ships inside the bpy wheel."""
import ctypes as C, os, sys
import numpy as np

V, S = C.c_void_p, C.c_size_t
METAL, CPU = 5, 1
HIGH, BALANCED, FAST = 6, 5, 4


def _lib():
    for p in sys.path:
        f = os.path.join(p, "bpy", "lib", "libOpenImageDenoise.dylib")
        if os.path.exists(f):
            return C.CDLL(f)
    raise RuntimeError("OIDN library not found")


L = _lib()
for name, res, args in (
        ("oidnNewDevice", V, [C.c_int]), ("oidnSetDeviceInt", None, [V, C.c_char_p, C.c_int]), ("oidnSetDeviceBool", None, [V, C.c_char_p, C.c_bool]), ("oidnCommitDevice", None, [V]), ("oidnGetDeviceError", C.c_int, [V, C.POINTER(C.c_char_p)]),
        ("oidnNewBuffer", V, [V, S]), ("oidnWriteBuffer", None, [V, S, S, V]), ("oidnReadBuffer", None, [V, S, S, V]), ("oidnReleaseBuffer", None, [V]),
        ("oidnNewFilter", V, [V, C.c_char_p]), ("oidnSetFilterImage", None, [V, C.c_char_p, V, C.c_int, S, S, S, S, S]),
        ("oidnSetFilterBool", None, [V, C.c_char_p, C.c_bool]), ("oidnSetFilterInt", None, [V, C.c_char_p, C.c_int]),
        ("oidnCommitFilter", None, [V]), ("oidnExecuteFilter", None, [V]), ("oidnReleaseFilter", None, [V]), ("oidnReleaseDevice", None, [V])):
    f = getattr(L, name); f.restype = res; f.argtypes = args


class Denoiser:
    """Keeps filters and buffers alive between calls: building them costs more than running them."""

    def __init__(self, kind=CPU, max_mb=1500, threads=0):
        self.d = L.oidnNewDevice(kind)
        if kind == CPU and threads:
            L.oidnSetDeviceInt(self.d, b"numThreads", threads); L.oidnSetDeviceBool(self.d, b"setAffinity", False)
        L.oidnCommitDevice(self.d); self.check(); self.max_mb = max_mb; self.cache = {}

    def check(self):
        m = C.c_char_p(); e = L.oidnGetDeviceError(self.d, C.byref(m))
        if e:
            raise RuntimeError(f"OIDN {e}: {m.value}")

    def _filter(self, key, h, w, names, hdr, clean, quality):
        if key not in self.cache:
            n = h * w * 12
            f = L.oidnNewFilter(self.d, b"RT"); b = {k: L.oidnNewBuffer(self.d, n) for k in names + ["output"]}
            for k, v in b.items():
                L.oidnSetFilterImage(f, k.encode(), v, 3, w, h, 0, 0, 0)
            if "color" in names:
                L.oidnSetFilterBool(f, b"hdr", hdr); L.oidnSetFilterBool(f, b"cleanAux", clean)
            L.oidnSetFilterInt(f, b"quality", quality); L.oidnSetFilterInt(f, b"maxMemoryMB", self.max_mb)
            L.oidnCommitFilter(f); self.check(); self.cache[key] = (f, b)
        return self.cache[key]

    def run(self, imgs, hdr=True, clean=False, quality=HIGH):
        h, w = next(iter(imgs.values())).shape[:2]; names = sorted(imgs)
        f, b = self._filter((h, w, tuple(names), hdr, clean, quality), h, w, names, hdr, clean, quality)
        for k, a in imgs.items():
            a = np.ascontiguousarray(a[..., :3], np.float32); L.oidnWriteBuffer(b[k], 0, h * w * 12, a.ctypes.data_as(V))
        L.oidnExecuteFilter(f); self.check()
        r = np.empty((h, w, 3), np.float32); L.oidnReadBuffer(b["output"], 0, h * w * 12, r.ctypes.data_as(V)); self.check()
        return r

    def quick(self, color, albedo, normal):
        return self.run(dict(color=color, albedo=albedo, normal=normal), quality=BALANCED)

    def full(self, color, albedo, normal, guide_quality=HIGH):
        """Clean both guides first, then the picture: what Cycles calls 'accurate'."""
        a = self.run(dict(albedo=albedo), quality=guide_quality); n = self.run(dict(normal=normal), quality=guide_quality)
        return self.run(dict(color=color, albedo=a, normal=n), clean=True)
