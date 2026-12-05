"""Step 43: (1) Inspect & crack the 145 diffs in LF lim_only TP=1 to 0 ULP,
(2) Probe consecutive float32 mantissas & power-of-2 inputs on sat_only to crack c1/c3 exact arithmetic."""
import array
import math
import random
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import as_f32_ptr, f32, libm, prim
from stages.stage09_cfrk import Stage09ControlFreak

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

print("=== 1. INSPECT THE 145 DIFFS IN LF lim_only TP=1 (system_sounds_v100) ===")
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
# Extract active slice [95232..97792] (5 blocks around active limiting cluster [96397..96513])
c0, c1_idx = 95232, 97792
L_sl = chs_in[0][c0:c1_idx]; R_sl = chs_in[1][c0:c1_idx]
sl = oracle.interleave([L_sl, R_sl])
ov_tp1 = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1)]
r1 = oracle.run_box("ControlFreakLF", sl, 2, block_size=512, overrides=ov_tp1)
p1 = Stage09ControlFreak.from_introspect("ControlFreakLF", enable_sat=0, true_peak=1).process_interleaved(sl, 2, 512)
print("  Slice [95232..97792] TP=1:", oracle.fmt_cmp("sl_tp1", oracle.compare_f32(r1, p1)))

# Inspect g_ref vs g_pred on the differing frames!
diff_frames = []
for f in range(len(L_sl)):
    if f2u(r1[f*2]) != f2u(p1[f*2]) or f2u(r1[f*2+1]) != f2u(p1[f*2+1]):
        xL = L_sl[f-24] if f >= 24 else 0.0
        g_r = r1[f*2] / xL if abs(xL) > 1e-3 else float("nan")
        g_p = p1[f*2] / xL if abs(xL) > 1e-3 else float("nan")
        uL = f2u(r1[f*2]) - f2u(p1[f*2])
        uR = f2u(r1[f*2+1]) - f2u(p1[f*2+1])
        diff_frames.append((f, uL, uR, g_r, g_p, g_r - g_p))
print(f"  Differing frames: {len(diff_frames)}, range=[{diff_frames[0][0]}..{diff_frames[-1][0]}]")
for row in diff_frames[:15]:
    print(f"    f={row[0]:4d} (abs={c0+row[0]}): ulpL={row[1]:+2d} ulpR={row[2]:+2d} g_ref={row[3]:.9f} g_pred={row[4]:.9f} dg={row[5]:+.3e}")
# Check where peak occurs in the cluster (g_min plateau!)
plateau = [r for r in diff_frames if not math.isnan(r[3]) and r[3] < 0.87]
if plateau:
    print(f"  Plateau sample (f={plateau[len(plateau)//2][0]}): g_ref={plateau[len(plateau)//2][3]:.10f} g_pred={plateau[len(plateau)//2][4]:.10f} dg={plateau[len(plateau)//2][5]:+.3e}")

# Check exact 48-tap 4x TruePeak filter taps vs ITU-R BS.1770-4 / windowed sinc!
# Extract ALL 24 unique taps using exact power-of-2 amplitudes a=1024.0, b=256.0 (p18) and a=1024.0, b=768.0 (p38), eps=32.0!
# Wait: at a=1024, g_min = T_eff / ~1080 ~ 6.5e-4, with R=0.5 probe -> exact 24-bit precision!
# Even better: also measure exact DC gain with a=1.0, 2.0, 4.0, 8.0 and T=0 dB!
T_eff_0 = u2f(0x3f7fffd9)
ov_tp1_t0 = [("ControlFreakLF", 14, 1), ("ControlFreakLF", 16, 0), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 6, 1), ("ControlFreakLF", 3, 0.0)]
s_dc = array.array("f", [0.0]*(1024*2))
for i in range(1024): s_dc[i*2] = 2.0; s_dc[i*2+1] = 0.5
o_dc = oracle.run_box("ControlFreakLF", s_dc, 2, block_size=512, overrides=ov_tp1_t0)
g_dc = o_dc[800*2+1] * 2.0
print(f"\n  TP1 exact DC=2.0 (T=0dB): g={g_dc:.10f} ({hex(f2u(g_dc))}) -> DC_gain = {T_eff_0/(g_dc*2.0):.10f}")

# Extract ALL 24 taps at T=0dB with a=2.0, b=0.5 (p18) and a=2.0, b=1.75 (p38), eps=0.25 (exact binary floats!)
def extract_p_exact(a, b, eps=0.25):
    taps = {}
    for k in range(-5, 7):
        pks = []
        for sign in [+1.0, -1.0]:
            s = array.array("f", [0.0]*(512*2))
            for i in range(512): s[i*2+1] = 0.5
            s[100*2] = a; s[101*2] = b
            s[(100 + k)*2] += sign * eps
            o = oracle.run_box("ControlFreakLF", s, 2, block_size=512, overrides=ov_tp1_t0)
            gmin = min(o[i*2+1]*2.0 for i in range(100, 160))
            pks.append(T_eff_0 / gmin)
        taps[k] = (pks[0] - pks[1]) / (2.0 * eps)
    return taps

p18 = extract_p_exact(2.0, 0.5, eps=0.25)
p38 = extract_p_exact(2.0, 1.75, eps=0.25)
print(f"  T=0dB binary-exact sum(p18)={sum(p18.values()):.10f} (obs DC={T_eff_0/(g_dc*2.0):.10f}, diff={sum(p18.values())-T_eff_0/(g_dc*2.0):+.3e})")
print(f"  T=0dB binary-exact sum(p38)={sum(p38.values()):.10f}")

# Assemble 48-tap symmetric filter H[0..47] and inspect!
# Phase 1/8 has k=-5..+6 -> H[4*m + 3] or H[4*m + 0]:
# Wait: H[0..47] is symmetric around 23.5:
#   m=0..11: p18[6-m] (at distance (6-m)-1/8 -> for m=5, k=1 -> dist 7/8; for m=6, k=0 -> dist -1/8!)
#   In 4x index n = 0..47 (center between 23 and 24, so d = n - 23.5 = ..., -1.5, -0.5, +0.5, +1.5, ... in 1/4-sample units -> d/4 = ..., -3/8, -1/8, +1/8, +3/8):
#     d = +0.5 (+1/8) -> p18[0] = 1.052304 -> n=24 (and n=23 = 1.052304)
#     d = +1.5 (+3/8) -> p38[0] = 0.844061 -> n=25 (and n=22 = 0.844061)
#     d = +2.5 (+5/8) -> p38[1] = 0.503425 -> n=26 (and n=21 = 0.503425)
#     d = +3.5 (+7/8) -> p18[1] = 0.148650 -> n=27 (and n=20 = 0.148650)
H24 = [] # n = 24..47 (distance (n - 23.5)/4 = 1/8, 3/8, 5/8, 7/8, 9/8, ...)
for m in range(6):
    # Wait: for k = 0, 1, 2, 3, 4, 5, 6:
    #   +1/8 + m -> p18[-m]?? Let's check signs!
    #   p18[0] = +1.0523 (dist -1/8), p18[+1] = +0.1487 (dist +7/8), p18[-1] = -0.1107 (dist -9/8)!
    #   p38[0] = +0.8441 (dist -3/8), p38[+1] = +0.5034 (dist +5/8), p38[-1] = -0.2168 (dist -11/8)!
    H24.append(p18[-m])     # dist m + 1/8: m=0 -> 1/8, m=1 -> 9/8 (-0.1107)... WAIT!
print("  Check 48-tap half-filter H[24..47] (distances 1/8, 3/8, 5/8, 7/8, 9/8, ...):")
H_half = []
for m in range(6):
    H_half.append((f"{m}+1/8", p18[-m]))
    H_half.append((f"{m}+3/8", p38[-m]))
    H_half.append((f"{m}+5/8", p38[m+1]))
    H_half.append((f"{m}+7/8", p18[m+1]))
for lbl, val in H_half:
    print(f"    d={lbl:5s}: {val:+.10f} ({hex(f2u(val))})")

print("\n=== 2. CRACK SATURATOR c1/c3 EXACT ARITHMETIC VIA CONSECUTIVE MANTISSAS ===")
ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]
# Feed 512 consecutive mantissas starting at 2^-20 (0x35800000 + m)
base_u = f2u(2.0**-20)
s_con = array.array("f", [0.0]*(512*2))
for m in range(512):
    x = u2f(base_u + m)
    s_con[m*2] = x; s_con[m*2+1] = x
o_con = oracle.run_box("ControlFreakLF", s_con, 2, block_size=512, overrides=ov_sat)
print("  First 32 consecutive mantissas at 2^-20: m -> y_u - y0_u, step = y[m] - y[m-1]:")
y0_u = f2u(o_con[0])
steps = [f2u(o_con[m*2]) - f2u(o_con[(m-1)*2]) for m in range(1, 512)]
print(f"  y[0] = {o_con[0]:.10e} ({hex(y0_u)}), y[0]/x[0] = {o_con[0]/(2.0**-20):.10f} ({hex(f2u(o_con[0]/(2.0**-20)))})")
print("  steps[0..64]:", "".join(str(s) for s in steps[:64]))
print("  step histogram:", {k: steps.count(k) for k in sorted(set(steps))})
# Where do 2-ULP steps occur?
twos = [m for m, s in enumerate(steps, 1) if s == 2]
print("  First 25 indices of 2-ULP step:", twos[:25])
print("  Gaps between 2-ULP steps:", [twos[i+1]-twos[i] for i in range(min(20, len(twos)-1))])
# Compare with single f32 mul 0x3f818043!
y_1mul = [f2u(f32(u2f(0x3f818043) * u2f(base_u + m))) for m in range(512)]
twos_1mul = [m for m in range(1, 512) if y_1mul[m] - y_1mul[m-1] == 2]
print("  1-mul 0x3f818043 gaps:     ", [twos_1mul[i+1]-twos_1mul[i] for i in range(min(20, len(twos_1mul)-1))])
print("  diffs vs 1-mul 0x3f818043 on 512 consec:", sum(1 for m in range(512) if f2u(o_con[m*2]) != y_1mul[m]))
# Check which m differ vs 1-mul!
d_con = [(m, f2u(o_con[m*2]) - y_1mul[m]) for m in range(512) if f2u(o_con[m*2]) != y_1mul[m]]
print("  First 25 diffs vs 1-mul (m, du):", d_con[:25])
