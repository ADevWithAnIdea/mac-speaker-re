"""Python bindings to native macOS libSystem and Accelerate/vDSP primitives."""

from __future__ import annotations

import array
import ctypes
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
C_SRC = ROOT / "mac_prim.c"
DYLIB = ROOT / "libmac_prim.dylib"


def _ensure_built() -> Path:
    if not DYLIB.exists() or C_SRC.stat().st_mtime > DYLIB.stat().st_mtime:
        subprocess.run(
            ["clang", "-O2", "-fPIC", "-shared", str(C_SRC), "-framework", "Accelerate", "-o", str(DYLIB)],
            check=True,
        )
    return DYLIB


libm = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
for name in ("exp", "exp2", "__exp10", "log", "log10", "log2", "sin", "cos", "tan", "tanh", "sinh", "cosh", "sqrt"):
    fn = getattr(libm, name)
    fn.argtypes = [ctypes.c_double]
    fn.restype = ctypes.c_double

libm.pow.argtypes = [ctypes.c_double, ctypes.c_double]
libm.pow.restype = ctypes.c_double

for name in ("expf", "exp2f", "__exp10f", "logf", "log10f", "log2f", "sinf", "cosf", "tanf", "tanhf", "sinhf", "coshf", "sqrtf"):
    fn = getattr(libm, name)
    fn.argtypes = [ctypes.c_float]
    fn.restype = ctypes.c_float

libm.powf.argtypes = [ctypes.c_float, ctypes.c_float]
libm.powf.restype = ctypes.c_float

prim = ctypes.CDLL(str(_ensure_built()))

_c_f32_p = ctypes.POINTER(ctypes.c_float)
_c_f64_p = ctypes.POINTER(ctypes.c_double)

prim.mac_vsmul.argtypes = [_c_f32_p, ctypes.c_float, _c_f32_p, ctypes.c_size_t]
prim.mac_vrampmul.argtypes = [_c_f32_p, ctypes.c_float, ctypes.c_float, _c_f32_p, ctypes.c_size_t]
prim.mac_vrampmul_f64_gain.argtypes = [_c_f32_p, ctypes.c_double, ctypes.c_double, _c_f32_p, ctypes.c_size_t]
prim.mac_vrampmul_f32_acc.argtypes = [_c_f32_p, ctypes.c_float, ctypes.c_float, _c_f32_p, ctypes.c_size_t]
prim.mac_biquad_vdsp_f32.argtypes = [_c_f64_p, ctypes.c_size_t, _c_f32_p, _c_f32_p, _c_f32_p, ctypes.c_size_t]
prim.mac_biquad_vdsp_f64.argtypes = [_c_f64_p, ctypes.c_size_t, _c_f64_p, _c_f32_p, _c_f32_p, ctypes.c_size_t]
prim.mac_biquad_tdf2_f64.argtypes = [ctypes.c_double]*5 + [_c_f64_p, _c_f64_p, _c_f32_p, _c_f32_p, ctypes.c_size_t]
prim.mac_biquad_df1_f64.argtypes = [ctypes.c_double]*5 + [_c_f64_p, _c_f32_p, _c_f32_p, ctypes.c_size_t]
prim.mac_biquad_tdf2_f32.argtypes = [ctypes.c_float]*5 + [_c_f32_p, _c_f32_p, _c_f32_p, _c_f32_p, ctypes.c_size_t]
prim.mac_biquad_df1_f32.argtypes = [ctypes.c_float]*5 + [_c_f32_p, _c_f32_p, _c_f32_p, ctypes.c_size_t]
prim.mac_conv_vdsp.argtypes = [_c_f32_p, ctypes.c_size_t, _c_f32_p, ctypes.c_size_t, _c_f32_p, ctypes.c_size_t]


def f32(x: float) -> float:
    return ctypes.c_float(x).value


def as_f32_ptr(arr: array.array):
    return (ctypes.c_float * len(arr)).from_buffer(arr)


def vsmul(x: array.array, scalar: float) -> array.array:
    out = array.array("f", [0.0]) * len(x)
    prim.mac_vsmul(as_f32_ptr(x), scalar, as_f32_ptr(out), len(x))
    return out
