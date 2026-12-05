"""Step 56:
1) Test ALL candidate polynomial evaluations for Flavor 1 on [-2.9, +2.9] AND blk 7 to hit 0/1024!
2) Measure exact r_ref and d_floor directly from 4 consecutive pure-zero blocks at bs=128, 256, 512!
"""
import array
import ctypes
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import as_f32_ptr, f32

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

S_safe = f32(1.0 + f32(1e-6))       # 0x3f800008
inv_S  = f32(1.0 / S_safe)          # 0x3f7ffff0
c1     = u2f(0x3f818043)
ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]

# =========================================================================
# 1. CRACK EXACT FLAVOR-1 POLYNOMIAL EVALUATION ON [-2.9, +2.9] + blk 7!
# =========================================================================
print("=== 1. CRACK EXACT FLAVOR-1 POLYNOMIAL EVALUATION ===")
xs_fs = [f32(-3.5 + 7.0 * i / 511.0) for i in range(512)]
s_fs = array.array("f", [0.0]*(512*2))
for i, x in enumerate(xs_fs): s_fs[i*2] = x; s_fs[i*2+1] = x
r_fs = oracle.run_box("ControlFreakLF", s_fs, 2, block_size=512, overrides=ov_sat)

# Test A: w = (c1 * u) * (1.0 - m2 * u * u) or (c1 * u) * (1.0 - m2 * (c1*u)^2)
m2_0 = 0.153421391 / float(c1)
print(f"  m2 = c3/c1 = {m2_0:.10f} ({hex(f2u(f32(m2_0)))})")
for dm in range(-4, 5):
    m2 = u2f(f2u(f32(m2_0)) + dm)
    for use_fma in [False, True]:
        d1 = 0; d2 = 0
        for idx in range(42, 470):
            u = f32(xs_fs[idx] * S_safe)
            u2 = f32(u * u)
            v = f32(c1 * u)
            if use_fma:
                w1 = f32(v * f32(-float(m2)*float(u2) + 1.0))
                w2 = f32(u * f32(c1 * f32(-float(m2)*float(u2) + 1.0)))
            else:
                w1 = f32(v * f32(1.0 - f32(m2 * u2)))
                w2 = f32(u * f32(c1 * f32(1.0 - f32(m2 * u2))))
            if f2u(f32(w1 * inv_S)) != f2u(r_fs[idx*2]): d1 += 1
            if f2u(f32(w2 * inv_S)) != f2u(r_fs[idx*2]): d2 += 1
        if d1 < 120 or d2 < 120:
            print(f"  m2={hex(f2u(m2))} fma={int(use_fma)}: (c1*u)*(1-m2*u2)={d1}/428, u*(c1*(1-m2*u2))={d2}/428")

# Test B: w = u * (c1 - (k * u)^2)
k0 = math.sqrt(0.153421391)
print(f"  k = sqrt(c3) = {k0:.10f} ({hex(f2u(f32(k0)))})")
for dk in range(-4, 5):
    kv = u2f(f2u(f32(k0)) + dk)
    for use_fma in [False, True]:
        d = 0
        for idx in range(42, 470):
            u = f32(xs_fs[idx] * S_safe)
            ku = f32(kv * u)
            w = f32(u * f32(-float(ku)*float(ku) + float(c1))) if use_fma else f32(u * f32(c1 - f32(ku * ku)))
            if f2u(f32(w * inv_S)) != f2u(r_fs[idx*2]): d += 1
        if d < 120:
            print(f"  k={hex(f2u(kv))} fma={int(use_fma)}: u*(c1-(k*u)^2)={d}/428")

# Test C: w = v * (1 - a * v^2) where v = c1 * u!
a0 = 0.153421391 / (float(c1)**3)
print(f"  a = c3/c1^3 = {a0:.10f} ({hex(f2u(f32(a0)))}) vs 4/27 = {4/27:.10f} ({hex(f2u(f32(4/27)))})")
for da in range(-4, 5):
    av = u2f(f2u(f32(a0)) + da)
    for use_fma in [False, True]:
        d = 0
        for idx in range(42, 470):
            u = f32(xs_fs[idx] * S_safe)
            v = f32(c1 * u)
            v2 = f32(v * v)
            w = f32(v * f32(-float(av)*float(v2) + 1.0)) if use_fma else f32(v * f32(1.0 - f32(av * v2)))
            if f2u(f32(w * inv_S)) != f2u(r_fs[idx*2]): d += 1
        if d < 120:
            print(f"  a={hex(f2u(av))} fma={int(use_fma)}: v*(1-a*v^2)={d}/428")

# Test D: WAIT A SECOND!! WHAT ABOUT `vDSP_vpoly` (Accelerate)?!
# Check vDSP_vpoly with coeffs [-c3, 0, c1, 0] (Horner's method!) on u!
acc = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
acc.vDSP_vpoly.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.c_long,
    ctypes.POINTER(ctypes.c_float), ctypes.c_long,
    ctypes.POINTER(ctypes.c_float), ctypes.c_long,
    ctypes.c_size_t, ctypes.c_size_t,
]
u_arr = array.array("f", [max(-2.965, min(2.965, f32(x * S_safe))) for x in xs_fs])
for c3_hex in [0x3e1d1a7e, 0x3e1d1a7f, 0x3e1d1a80]:
    coeffs = array.array("f", [-u2f(c3_hex), 0.0, c1, 0.0])
    out_v = array.array("f", [0.0]*512)
    acc.vDSP_vpoly(as_f32_ptr(coeffs), 1, as_f32_ptr(u_arr), 1, as_f32_ptr(out_v), 1, 512, 3)
    d = sum(1 for idx in range(42, 470) if f2u(f32(out_v[idx] * inv_S)) != f2u(r_fs[idx*2]))
    print(f"  vDSP_vpoly [-{hex(c3_hex)}, 0, c1, 0]: diffs={d}/428")

# Test E: WAIT A SECOND!! WHAT ABOUT DOUBLE-PRECISION OR 5TH-ORDER OR RATIONAL OR `sin` OR `atan` OR `tanh`?!
# Check (c1*u - c3*u^3 - w_ref) vs u^5 for u = 1.0, 1.5, 2.0, 2.5, 2.9!
print("  Check residual (c1*u - 0x3e1d1a7f*u^3 - w_ref) vs u:")
c3_7f = float(u2f(0x3e1d1a7f))
for idx in [42, 60, 80, 100, 120, 150, 180, 200, 310, 340, 370, 400, 430, 460, 469]:
    u = float(f32(xs_fs[idx] * S_safe))
    w_ref = float(r_fs[idx*2]) / float(inv_S)
    w_pred = float(c1)*u - c3_7f*(u**3)
    res = w_ref - w_pred
    print(f"    u={u:+8.5f}: w_ref={w_ref:+.8f}, res={res:+.3e}, res/u^3={res/(u**3):+.3e}")

# =========================================================================
# 2. MEASURE EXACT r_ref AND d_floor FROM PURE ZEROS + 1-SAMPLE READOUT!
# =========================================================================
print("\n=== 2. EXACT r_ref AND d_floor AT bs = 512, 256, 128 ===")
# Use pure zeros for K blocks, then on block K put a constant DC = 0.0? No, DC step excites 7k HPF!
# Wait: on a smooth 40 Hz sine of amp 0.5, 7k HPF attenuation is (40/7000)^4 = 1e-9 (-180 dB!)!
# Even at t=0, sin(2*pi*40*t/48000) starts at 0 with derivative 0.005 -> wait, check 4th-order HPF response to sin^4(2*pi*20*t)!
# Actually: even simpler! Run our OWN 7k/13k biquad on `0.5 * (sin(pi * i / 3072))^4` and print d_blk[0..15]!!
# Let's check what d_blk ACTUALLY WAS on `0.5 * (sin(pi * i / 3072))^4`!
N = 3072
s_sm = array.array("f", [0.0]*(N*2))
for i in range(N):
    v = f32(0.5 * (math.sin(math.pi * i / N) ** 4))
    s_sm[i*2] = v; s_sm[i*2+1] = v

# Compute exact S_ref & D_ex for EVERY block where D is in (-40, -30) at bs=256 (blks 5, 6, 7) and bs=128 (blks 10, 11, 12, 13, 14)!
for bs, blks in [(512, [2]), (256, [5, 6]), (128, [10, 11, 12, 13])]:
    r = oracle.run_box("ControlFreakLF", s_sm, 2, block_size=bs, overrides=ov_sat)
    Ds_m = []
    for blk in blks:
        st = blk * bs
        ss = []
        for i in range(st, st + bs):
            x = s_sm[i*2]; y = r[i*2]
            if abs(x) > 0.15:
                v = (float(c1)*x - y) / (c3_7f*(x**3))
                if v > 0: ss.append(math.sqrt(v))
        u0 = f2u(f32(sum(ss)/len(ss)))
        best = (999999, u0)
        for ds in range(-32, 33):
            sv = u2f(u0 + ds); isv = f32(1.0 / sv)
            d = sum(1 for i in range(st, st+bs) if f2u(f32(f32(f32(s_sm[i*2]*sv) * f32(c1 - f32(u2f(0x3e1d1a7f)*f32(f32(s_sm[i*2]*sv)**2)))) * isv)) != f2u(r[i*2]))
            if d < best[0]: best = (d, u0 + ds)
        S_ex = u2f(best[1])
        D_ex = 2.0 * (20.0 * math.log10(S_ex / float(S_safe))) - 30.0
        Ds_m.append((blk, D_ex, best[0]))
        print(f"  bs={bs:3d} blk={blk:2d} (T={(blk+1)*bs}): D_ex={D_ex:+.7f} dB (diffs={best[0]}/{bs})")
    if len(Ds_m) >= 3:
        # Compute exact r = (D[k+2] - D[k+1]) / (D[k+1] - D[k]) and exact d_floor!
        for j in range(len(Ds_m) - 2):
            d0, d1, d2 = Ds_m[j][1], Ds_m[j+1][1], Ds_m[j+2][1]
            r_ex = (d2 - d1) / (d1 - d0)
            df_ex = (d1 - r_ex * d0) / (1.0 - r_ex)
            r_exp = math.exp(-bs / 4800.0)
            print(f"    -> bs={bs} from blks {Ds_m[j][0]}..{Ds_m[j+2][0]}: r_ex={r_ex:.10f} (vs exp={r_exp:.10f}, diff={r_ex-r_exp:+.3e}), d_floor_ex={df_ex:+.6f} dB")
