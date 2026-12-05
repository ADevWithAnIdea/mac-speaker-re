"""Step 35: Nail last micro-details on TruePeak taps, Limiter Block 0/1 short-circuit, DeEsser formula, and OS=1 taps."""
import array
import cmath
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import as_f32_ptr, f32, libm, prim

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

T_eff_lf = u2f(0x3f353bd4)
ov_tp1 = [("ControlFreakLF", 14, 1), ("ControlFreakLF", 16, 0), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 6, 1)]
ov_tp0 = [("ControlFreakLF", 14, 1), ("ControlFreakLF", 16, 0), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 6, 0)]

print("=== 1. TRUE-PEAK: CHECK TAPS OUTSIDE k=-5..+6 (k=-10..+10) WITH a=100, b=20, eps=0.5 ===")
for k in [-10, -9, -8, -7, -6, 7, 8, 9, 10]:
    pks = []
    for sign in [+1.0, -1.0]:
        s = array.array("f", [0.0] * (512 * 2))
        for i in range(512): s[i*2+1] = 0.5
        s[100*2] = 100.0; s[101*2] = 20.0
        s[(100 + k)*2] += sign * 0.5
        o = oracle.run_box("ControlFreakLF", s, in_ch=2, block_size=512, overrides=ov_tp1)
        gmin = min(o[i*2+1]*2.0 for i in range(100, 160))
        pks.append(T_eff_lf / gmin)
    print(f"  k={k:+3d}: tap={(pks[0]-pks[1])/1.0:+.8f}")

# Check exact sum(p18) via smaller eps=0.05 on a=10.0, b=2.0 (where g_min ~ 0.067, well within float32 range)
# AND compare DC=2.0 peak_det!
# Wait: why did d18[0] from imp=100 give 1.0523041982 while pert gave 1.0522923954?!
# Check g_min on [100, 20] vs [100, 20 + 0.5] — oh! For [100, 20], 0.5 is NOT small enough? No, for k=0 it's linear!
# Wait: why did g_min on imp=100 give T_eff / (g_imp * 100) = 1.0523042 while pert on [100, 20] gave 1.0522924?!
# CHECK IF [100, 20] PEAKED AT A DIFFERENT PHASE THAN [100, 0]!!
# WAIT A SECOND!!
# ON [100, 0], PHASE 1/8 AND PHASE 7/8 ARE EQUAL (BOTH GIVE 100*h(1/8)[0])!
# ON [100, 20], PHASE 1/8 GIVES 100*1.052304 + 20*0.148660 = 108.2036!
# WHAT IF THERE IS AN **8x** FILTER (PHASES 1/16, 3/16, 5/16, 7/16) SO [100, 0] PICKS 1/16 AND [100, 20] PICKS 3/16?!
# TEST [100, b] FOR b = 0, 5, 10, 15, 20, 30, 40, 60, 80, 100!!
# For a 4x filter, peak(b) is PIECEWISE LINEAR in b with ONLY 2 SLOPES (slope=h(1/8)[1] then slope=h(3/8)[1])!
# For an 8x filter, peak(b) has 4 SLOPES!
print("\n  Check piecewise-linear slopes of peak([100, b]) for b = 0..100 (4x vs 8x test!):")
prev_pk = None; prev_b = None
for b in [0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100]:
    s = array.array("f", [0.0] * (512 * 2))
    for i in range(512): s[i*2+1] = 0.5
    s[100*2] = 100.0; s[101*2] = float(b)
    o = oracle.run_box("ControlFreakLF", s, in_ch=2, block_size=512, overrides=ov_tp1)
    gmin = min(o[i*2+1]*2.0 for i in range(100, 160))
    pk = T_eff_lf / gmin
    slope = (pk - prev_pk) / (b - prev_b) if prev_pk is not None else 0.0
    print(f"    b={b:3d}: pk={pk:11.6f}  slope={slope:+.7f}")
    prev_pk = pk; prev_b = b

print("\n=== 2. LIMITER BLOCK 0/1 +1 ULP: DOES IT RETURN AFTER A LATE PULSE AT f=2000? ===")
# Put quiet DC=0.5 everywhere, with a single loud pulse 2.0 at f=2000 (Block 3), check f=2048..3584!
s_late = array.array("f", [0.5] * (4096 * 2))
s_late[2000 * 2] = 2.0
o_late = oracle.run_box("ControlFreakLF", s_late, in_ch=2, block_size=512, overrides=ov_tp0)
for blk in range(8):
    st = blk * 512
    hi = sum(1 for i in range(st, st + 512) if o_late[i*2+1] > 0.5)
    lo = sum(1 for i in range(st, st + 512) if o_late[i*2+1] < 0.5)
    ex = sum(1 for i in range(st, st + 512) if o_late[i*2+1] == 0.5)
    print(f"  Block {blk} ({st:4d}..{st+511:4d}): hi(+1ulp)={hi:3d} ex(0ulp)={ex:3d} lo(limited)={lo:3d}")

print("\n=== 3. DE-ESSER AT f0=5000 Hz, Q=1, strength=12 (CONFIRM EXACT FORMULA!) ===")
# Check if a_boost matches Vicanek poles at f0=5000 Hz too, AND check exact residual!
# Also check exact flavor=0, de=12, os=0 impulse tail (first 20 lags)!
imp = array.array("f", [0.0] * (512 * 2)); imp[100*2] = 1.0
ov_f0_de = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 0), ("ControlFreakHF", 19, 12), ("ControlFreakHF", 10, 0)]
o_f0 = oracle.run_box("ControlFreakHF", imp, in_ch=2, block_size=512, overrides=ov_f0_de)
print("  flavor=0 de=12 os=0 impulse tail (lags 0..10):")
for k in range(11):
    print(f"    lag {k:2d}: {o_f0[(100+k)*2]:+.10e} ({hex(f2u(o_f0[(100+k)*2]))})")

# Also check if os=1, flavor=0 on system_sounds HF had frame 1 = 0.0!
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
chs_in = oracle.deinterleave(tone3, 4)
hf_sub = oracle.interleave([chs_in[2][:512], chs_in[3][:512]])
ov_id = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 1), ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 0)]
ref_id = oracle.run_box("ControlFreakHF", hf_sub, in_ch=2, block_size=512, overrides=ov_id)
print("\n=== 4. CHECK FIRST 8 FRAMES OF system_sounds HF (flavor=0, os=1) ===")
for i in range(8):
    print(f"  f={i}: inL={chs_in[2][i]:+.4e} outL={ref_id[i*2]:+.4e} | inR={chs_in[3][i]:+.4e} outR={ref_id[i*2+1]:+.4e}")
