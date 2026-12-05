"""Step 64: EUREKA TEST FOR TP=1!
Check if pk_meas(a) / a = T0 / (g_exact * a) varies with `a` as h[5] + eps/a (e.g. g = T / (pk + eps))
for BOTH TP=0 and TP=1 across a = 1.0, 1.5, 2.0, 4.0, 8.0, 16.0, 32.0!
"""
import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

T0 = u2f(0x3f7fffd9)

print("=== 1. CHECK TP=0 AND TP=1 ON DC = a FOR a = 1.0, 1.25, 1.5, 2.0, 4.0, 8.0, 16.0 ===")
for tp in [0, 1]:
    print(f"  TP={tp}:")
    ov = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, tp), ("ControlFreakLF", 3, 0.0)]
    for a in [1.0, 1.125, 1.25, 1.5, 2.0, 4.0, 8.0, 16.0]:
        s = array.array("f", [float(a)] * (512 * 2))
        r = oracle.run_box("ControlFreakLF", s, 2, block_size=512, overrides=ov)
        gs = [r[i*2] / a for i in range(200, 216)]
        g_min = min(gs)
        # Note: for TP=0, a*g_min should equal T_eff! For TP=1, T0/(a*g_min) should equal dc_gain!
        print(f"    a={a:6.3f}: g_min={g_min:.10f} ({hex(f2u(f32(g_min)))}), a*g_min={a*g_min:.10f}, T0/(a*g_min)={T0/(a*g_min):.10f}")

print("\n=== 2. CHECK TP=1 SINGLE IMPULSE a = 1.0, 1.25, 1.5, 2.0, 4.0, 8.0, 16.0 ===")
ov1 = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1), ("ControlFreakLF", 3, 0.0)]
for a in [1.0, 1.125, 1.25, 1.5, 2.0, 4.0, 8.0, 16.0]:
    t0 = 64
    s = array.array("f", [0.0] * (512 * 2))
    s[t0 * 2] = float(a)
    for t in range(t0 + 20, t0 + 56): s[t * 2] = 0.5
    r = oracle.run_box("ControlFreakLF", s, 2, block_size=512, overrides=ov1)
    gs = [f32(r[i * 2] * 2.0) for i in range(t0 + 44, t0 + 60)]
    g_min = min(gs)
    print(f"  imp a={a:6.3f}: g_min={g_min:.10f} ({hex(f2u(g_min))}), a*g_min={a*g_min:.10f}, T0/(a*g_min)={T0/(a*g_min):.10f}")

print("\n=== 3. CHECK TP=1 AT T = -3 dB AND T = -6 dB FOR DC = 1.0, 2.0, 4.0 ===")
for tdb in [-3.0, -6.0]:
    ov = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1), ("ControlFreakLF", 3, tdb)]
    T_th = f32((10.0**(tdb/20.0)) * float(T0))
    for a in [1.0, 2.0, 4.0]:
        s = array.array("f", [float(a)] * (512 * 2))
        r = oracle.run_box("ControlFreakLF", s, 2, block_size=512, overrides=ov)
        gs = [r[i*2] / a for i in range(200, 216)]
        g_min = min(gs)
        print(f"  T={tdb:4.1f} dB, DC={a:4.1f}: g_min={g_min:.10f}, T_th/(a*g_min)={T_th/(a*g_min):.10f}")
