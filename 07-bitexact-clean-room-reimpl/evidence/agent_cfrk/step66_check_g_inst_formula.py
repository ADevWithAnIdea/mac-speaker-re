"""Step 66: Crack exact g_inst(pk) formula on TP=0 and TP=1!
Test T0/a vs T0*(1/a) vs expf/powf/exp2f vs NEON vrecpe on a = 1.0 + j/16 (j=0..15)!
"""
import array
import ctypes
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

libm = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
libm.log10f.argtypes = [ctypes.c_float]; libm.log10f.restype = ctypes.c_float
libm.log2f.argtypes = [ctypes.c_float]; libm.log2f.restype = ctypes.c_float
libm.logf.argtypes = [ctypes.c_float]; libm.logf.restype = ctypes.c_float
libm.expf.argtypes = [ctypes.c_float]; libm.expf.restype = ctypes.c_float
libm.exp2f.argtypes = [ctypes.c_float]; libm.exp2f.restype = ctypes.c_float
libm.powf.argtypes = [ctypes.c_float, ctypes.c_float]; libm.powf.restype = ctypes.c_float
libm.__exp10f.argtypes = [ctypes.c_float]; libm.__exp10f.restype = ctypes.c_float

T0 = u2f(0x3f7fffd9)
ov0 = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 0), ("ControlFreakLF", 3, 0.0)]

# Measure exact g_inst on TP=0 using single impulse a at t0=64 + readout carrier 0.5 at t0+20..t0+55!
print("=== 1. EXACT g_inst(a) ON TP=0 FOR a = 1.0 + j/16 (j=0..15) ===")
obs0 = []
for j in range(16):
    a = f32(1.0 + j * 0.0625)
    t0 = 64
    s = array.array("f", [0.0]*(512*2))
    s[t0*2] = a
    for t in range(t0+20, t0+56): s[t*2] = 0.5
    r = oracle.run_box("ControlFreakLF", s, 2, block_size=512, overrides=ov0)
    g_ref = min(f32(r[i*2]*2.0) for i in range(t0+44, t0+60))
    obs0.append((a, g_ref))

# Test candidate formulas for g_inst(a) on TP=0:
cands = {
    "T0 / a":                lambda a: f32(T0 / a),
    "T0 * (1.0f / a)":       lambda a: f32(T0 * f32(1.0 / a)),
    "expf(logf(T0)-logf(a))":lambda a: libm.expf(ctypes.c_float(f32(libm.logf(ctypes.c_float(T0)) - libm.logf(ctypes.c_float(a))))),
    "exp2f(log2f(T0)-log2f)":lambda a: libm.exp2f(ctypes.c_float(f32(libm.log2f(ctypes.c_float(T0)) - libm.log2f(ctypes.c_float(a))))),
    "powf(10, -log10f(a))":  lambda a: libm.powf(ctypes.c_float(10.0), ctypes.c_float(f32(-libm.log10f(ctypes.c_float(a))))),
    "T0 * exp2f(-log2f(a))": lambda a: f32(T0 * libm.exp2f(ctypes.c_float(-libm.log2f(ctypes.c_float(a))))),
    "1.0f / (a / T0)":       lambda a: f32(1.0 / f32(a / T0)),
    "T0/(a + 0)":            lambda a: f32(1.0 / f32(a * f32(1.0 / T0))),
}
for name, fn in cands.items():
    errs = [f2u(g_ref) - f2u(fn(a)) for a, g_ref in obs0]
    print(f"  {name:24s}: errs={errs}")

# Print exact g_ref vs T0/a and T0*(1/a) for a = 1.0..1.9375!
print("\n  Check T_db = -3 dB on TP=0 with same test:")
ov0_m3 = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 0), ("ControlFreakLF", 3, -3.0)]
Tm3 = u2f(0x3f353bd4)
obs_m3 = []
for j in range(16):
    a = f32(1.0 + j * 0.0625)
    t0 = 64
    s = array.array("f", [0.0]*(512*2))
    s[t0*2] = a
    for t in range(t0+20, t0+56): s[t*2] = 0.5
    r = oracle.run_box("ControlFreakLF", s, 2, block_size=512, overrides=ov0_m3)
    g_ref = min(f32(r[i*2]*2.0) for i in range(t0+44, t0+60))
    obs_m3.append((a, g_ref))
for name, fn in [
    ("Tm3 / a",          lambda a: f32(Tm3 / a)),
    ("Tm3 * (1.0f / a)", lambda a: f32(Tm3 * f32(1.0 / a))),
    ("1 / (a / Tm3)",    lambda a: f32(1.0 / f32(a / Tm3))),
    ("expf(-logf)",      lambda a: libm.expf(ctypes.c_float(f32(libm.logf(ctypes.c_float(Tm3)) - libm.logf(ctypes.c_float(a)))))),
]:
    errs = [f2u(g_ref) - f2u(fn(a)) for a, g_ref in obs_m3]
    print(f"  T=-3 {name:18s}: errs={errs}")

# NOW CHECK TP=1 SINGLE IMPULSE: WHY DID du(e7) JUMP BETWEEN -2 AND 0?!
# Print ALL 16 consecutive output frames r[t0+44..t0+60] for a=1.5000 and a=1.5625!
# WAIT A SECOND!! Could vDSP_conv's 0-ULP phase be SHIFTED, OR could g_ref have 0-ULP vs +1-ULP?!
print("\n=== 2. INSPECT ALL 16 READOUT SAMPLES FOR TP=1 a=1.5000 vs a=1.5625 ===")
ov1 = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1), ("ControlFreakLF", 3, 0.0)]
for a in [1.1875, 1.5000, 1.5625]:
    t0 = 64
    s = array.array("f", [0.0]*(512*2))
    s[t0*2] = a
    for t in range(t0+20, t0+56): s[t*2] = 0.5
    r = oracle.run_box("ControlFreakLF", s, 2, block_size=512, overrides=ov1)
    gs = [f2u(f32(r[i*2]*2.0)) for i in range(t0+44, t0+60)]
    mn = min(gs)
    print(f"  a={a:.4f}: min={hex(mn)}, offsets={[g - mn for g in gs]}")
