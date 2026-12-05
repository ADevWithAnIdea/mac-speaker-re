"""Step 65: Why is sum(p18_exact) = 1.08414875 while DC = 1.08414812 (+6.2e-7)?!
Test boxcar of length 12, 16, 24, 32, 64 AND check exact g_inst vs T0 / pk on a = 1.0..1.5!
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
ov1 = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1), ("ControlFreakLF", 3, 0.0)]

# 1. Test boxcar of length L_box = 12, 14, 16, 20, 24, 32, 64, 128 at amplitude 1.0!
for Lb in [12, 14, 16, 20, 24, 32, 64, 128]:
    t0 = 64
    s = array.array("f", [0.0]*(512*2))
    for i in range(t0, t0 + Lb):
        s[i*2] = 1.0
    # Put readout carrier 0.5 after t0 + Lb + 20 (only if needed; inside boxcar we also have 1.0)
    for i in range(t0 + Lb + 20, min(512, t0 + Lb + 56)):
        s[i*2] = 0.5
    r = oracle.run_box("ControlFreakLF", s, 2, block_size=512, overrides=ov1)
    # Peak occurs around t0+5 (overshoot of step!) -> wait, a boxcar has step overshoot (~1.2067)!!
    # AHA!! For a boxcar of length 12, the step at t0 has overshoot > 1.084!
    # So to measure sum(h[0..11]) without step overshoot, look at the 12-tap window at i = t0 + 11:
    # We MUST suppress the edges! Put a slow ramp up (10 samples) -> flat 1.0 for Lb -> slow ramp down!
    pass

# Better: smooth raised-cosine ramp up (32 samp) -> flat 1.0 for 32 samp -> smooth ramp down (32 samp)!
s = array.array("f", [0.0]*(512*2))
for i in range(32):
    v = f32(0.5 * (1.0 - math.cos(math.pi * i / 32.0)))
    s[(32 + i)*2] = v
for i in range(32):
    s[(64 + i)*2] = 1.0
for i in range(32):
    v = f32(0.5 * (1.0 + math.cos(math.pi * i / 32.0)))
    s[(96 + i)*2] = v
r = oracle.run_box("ControlFreakLF", s, 2, block_size=512, overrides=ov1)
gs = [r[i*2] for i in range(64 + 24, 96 + 24) if abs(s[(i-24)*2] - 1.0) < 1e-6]
print(f"Smooth plateau 1.0: g_min={min(gs):.10f} ({hex(f2u(f32(min(gs))))}), pk={T0/min(gs):.10f}")

# WAIT A SECOND! Check if phase 1/8 AND phase 7/8 are DIFFERENT on a single impulse vs DC,
# OR check if g_inst = T0 / pk uses FAST RECIPROCAL / SQRT / LOG2 / EXP2 / APPROXIMATE DIVISION!!
print("\n=== CHECK TP=0 DIVISION EXACTNESS: g_min vs f32(T0 / a) ===")
ov0 = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 0), ("ControlFreakLF", 3, 0.0)]
for a in [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.7, 1.9, 2.3, 2.7]:
    af = f32(a)
    s = array.array("f", [af]*(512*2))
    r = oracle.run_box("ControlFreakLF", s, 2, block_size=512, overrides=ov0)
    # Wait: r[i*2] = f32(af * g_sm[i]), so check f32(af * f32(T0 / af))!
    g_pred = f32(T0 / af)
    y_pred = f32(af * g_pred)
    ys = [r[i*2] for i in range(200, 216)]
    y_min = min(ys)
    print(f"  TP=0 a={af:.4f}: y_min={hex(f2u(y_min))} vs f32(a*f32(T0/a))={hex(f2u(y_pred))} (du={f2u(y_min)-f2u(y_pred):+d})")

# NOW CHECK WHY step63 p18[5] DID NOT MATCH 16/16 ON a = 1.0, 1.0625, ..., 1.9375!
print("\n=== CHECK TP=1 SINGLE IMPULSE a = 1.0 + j/16 FOR j=0..15 ===")
h5_c = u2f(0x3f86b1e7) # 1.0523041487
for j in range(16):
    a = 1.0 + j * 0.0625
    t0 = 64
    s = array.array("f", [0.0]*(512*2))
    s[t0*2] = float(a)
    for t in range(t0 + 20, t0 + 56): s[t*2] = 0.5
    r = oracle.run_box("ControlFreakLF", s, 2, block_size=512, overrides=ov1)
    g_ref = min(f32(r[i*2]*2.0) for i in range(t0 + 44, t0 + 60))
    g_p7  = f32(T0 / f32(a * h5_c))
    g_p8  = f32(T0 / f32(a * u2f(0x3f86b1e8)))
    print(f"  a={a:.4f}: g_ref={hex(f2u(g_ref))}  du(e7)={f2u(g_ref)-f2u(g_p7):+2d}  du(e8)={f2u(g_ref)-f2u(g_p8):+2d}  pk_ref/a={T0/g_ref/a:.10f}")
