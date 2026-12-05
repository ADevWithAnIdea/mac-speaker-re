"""Step 50: EUREKA TEST!
Test S_safe = S + 1e-6f (0x3f800008), inv_S_safe = 1.0f / S_safe (0x3f7ffff0)
+ 07_Comp's exact Flavor 1 (c1=0x3f818043, c3=0x3e1d1a80, clamp ±2.96504f)!
ALSO test Flavor 0 at 0.999999*2^-20 to see if S + 1e-6f is global!
"""
import array
import math
import random
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

S_safe = f32(1.0 + f32(1e-6))       # 0x3f800008
inv_S  = f32(1.0 / S_safe)          # 0x3f7ffff0
c1     = u2f(0x3f818043)
c3     = u2f(0x3e1d1a80)
print(f"S_safe = {S_safe:.10f} ({hex(f2u(S_safe))}), inv_S = {inv_S:.10f} ({hex(f2u(inv_S))})")

def flavor1_exact(x, S, iS, use_fma=False, clamp_v=2.96504):
    u = f32(x * S)
    cl = f32(clamp_v)
    if u > cl: u = cl
    elif u < -cl: u = -cl
    u2 = f32(u * u)
    if use_fma:
        w = f32(u * f32(-float(c3)*float(u2) + float(c1)))
    else:
        w = f32(u * f32(c1 - f32(c3 * u2)))
    return f32(w * iS)

ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]

# 1. Test ALL 5 tiny test vectors (rand_2^-30, base 0.5, 0.9, 0.9884, 1.0) + FULL-SCALE [-3.5, +3.5]!
rng = random.Random(123)
xs_rand = [f32(rng.uniform(0.5, 1.0) * 2.0**-30) for _ in range(512)]
tests = [("rand_2^-30", xs_rand)]
for bv in [0.5, 0.6, 0.7, 0.8, 0.9, 0.9884, 1.0]:
    bu = f2u(f32(bv * 2.0**-20))
    tests.append((f"base_{bv}", [u2f(bu + m) for m in range(512)]))
xs_fs = [f32(-3.5 + 7.0 * i / 511.0) for i in range(512)]
tests.append(("full_[-3.5,3.5]", xs_fs))

for use_fma in [False, True]:
    print(f"\n=== TEST S_safe=1+1e-6f, inv_S=1/S_safe, c1=0x3f818043, c3=0x3e1d1a80 (fma={int(use_fma)}) ===")
    for name, xs in tests:
        s = array.array("f", [0.0]*(512*2))
        for i, x in enumerate(xs): s[i*2] = x; s[i*2+1] = x
        r = oracle.run_box("ControlFreakLF", s, 2, block_size=512, overrides=ov_sat)
        p = array.array("f", [0.0]*(512*2))
        for i, x in enumerate(xs):
            y = flavor1_exact(x, S_safe, inv_S, use_fma=use_fma)
            p[i*2] = y; p[i*2+1] = y
        print(f"  {name:16s}: {oracle.fmt_cmp('', oracle.compare_f32(r, p))}")

# 2. Check exact clamp_v on x in [2.9649, 2.9651] AND check Flavor 0 at 0.999999*2^-20!
print("\n=== CHECK EXACT CLAMP THRESHOLD & FLAVOR 0 AT 0.999999*2^-20 ===")
bu_near1 = f2u(f32(1.0 * 2.0**-20)) - 32
s_n1 = array.array("f", [0.0]*(512*2))
for m in range(512): x = u2f(bu_near1 + m); s_n1[m*2] = x; s_n1[m*2+1] = x
ov_fl0 = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 0), ("ControlFreakLF", 17, 20.0)]
o_fl0 = oracle.run_box("ControlFreakLF", s_n1, 2, block_size=512, overrides=ov_fl0)
d_id = sum(1 for m in range(512) if f2u(o_fl0[m*2]) != f2u(s_n1[m*2]))
d_ss = sum(1 for m in range(512) if f2u(o_fl0[m*2]) != f2u(f32(f32(s_n1[m*2] * S_safe) * inv_S)))
print(f"  Flavor 0 near 1.0*2^-20: vs identity={d_id}/512, vs (x*S_safe)*inv_S={d_ss}/512")

# Find exact clamp value for Flavor 1!
s_cl = array.array("f", [0.0]*(512*2))
bu_cl = f2u(f32(2.9648))
for m in range(512): x = u2f(bu_cl + m * 4); s_cl[m*2] = x; s_cl[m*2+1] = x
o_cl = oracle.run_box("ControlFreakLF", s_cl, 2, block_size=512, overrides=ov_sat)
# Find last m where o_cl[m*2] changes!
y_sat = o_cl[511*2]
for m in range(512):
    if f2u(o_cl[m*2]) == f2u(y_sat):
        x_prev = s_cl[(m-1)*2]; x_hit = s_cl[m*2]
        print(f"  Clamp hit at m={m}: x_prev={x_prev:.8f} ({hex(f2u(x_prev))}) -> y={o_cl[(m-1)*2]:+.10f}, x_hit={x_hit:.8f} ({hex(f2u(x_hit))}) -> y={o_cl[m*2]:+.10f}")
        print(f"    u_prev = x_prev * S_safe = {f32(x_prev*S_safe):.8f}, u_hit = x_hit * S_safe = {f32(x_hit*S_safe):.8f}")
        break
