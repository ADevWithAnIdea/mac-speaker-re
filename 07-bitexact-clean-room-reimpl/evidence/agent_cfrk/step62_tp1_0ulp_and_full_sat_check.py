"""Step 62:
1) Solve LF lim_only TP=1 to 0 ULP: check DC = +2 vs -2, inspect g_sm_ref[1164..1360],
   and check why Plateau 1 (R_7/8, neg) was +1.82e-7 bigger than Plateau 2 (L_7/8, pos)!
2) Check the FULL 1,226,268-sample LF sat_only os=0 AND HF sat_only os=0 de=0 with our new
   vDSP_vpoly + S_safe + exact detector formula!
"""
import array
import ctypes
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import as_f32_ptr, f32, prim

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

# =========================================================================
# 1. SOLVE LF lim_only TP=1 PLATEAU 1 vs PLATEAU 2 MYSTERY!
# =========================================================================
print("=== 1. SOLVE LF lim_only TP=1 PLATEAU 1 vs PLATEAU 2 ===")
ov_tp0db = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1), ("ControlFreakLF", 3, 0.0)]
T0 = u2f(0x3f7fffd9)
for val in [2.0, -2.0]:
    s = array.array("f", [val]*(512*2))
    r = oracle.run_box("ControlFreakLF", s, 2, block_size=512, overrides=ov_tp0db)
    gs = [r[i*2] / val for i in range(200, 216)]
    g_min = min(gs)
    print(f"  DC={val:+.1f} (L=R): g_min={g_min:.10f} ({hex(f2u(g_min))}), dc_gain={T0/g_min/2.0:.10f}")

# Check L-only vs R-only on DC=+2.0 and DC=-2.0!
for ch_i, cname in [(0, "L"), (1, "R")]:
    for val in [2.0, -2.0]:
        s = array.array("f", [0.0]*(512*2))
        for i in range(512): s[i*2 + ch_i] = val
        r = oracle.run_box("ControlFreakLF", s, 2, block_size=512, overrides=ov_tp0db)
        gs = [r[i*2 + ch_i] / val for i in range(200, 216)]
        g_min = min(gs)
        print(f"  DC={val:+.1f} ({cname}-only): g_min={g_min:.10f} ({hex(f2u(g_min))}), dc_gain={T0/g_min/2.0:.10f}")

# NOW INSPECT THE EXACT ACTIVE SLICE OF LF lim_only TP=1!
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
c0, c1_idx = 95232, 97792
L_sl = chs_in[0][c0:c1_idx]; R_sl = chs_in[1][c0:c1_idx]
M = len(L_sl)
sl = oracle.interleave([L_sl, R_sl])
ov_tp1 = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1)]
r1 = oracle.run_box("ControlFreakLF", sl, 2, block_size=512, overrides=ov_tp1)

# WAIT A SECOND! Test L-only and R-only on THIS EXACT SLICE (L_sl, 0) and (0, R_sl)!!
sl_L = oracle.interleave([L_sl, array.array("f", [0.0]*M)])
sl_R = oracle.interleave([array.array("f", [0.0]*M), R_sl])
r1_L = oracle.run_box("ControlFreakLF", sl_L, 2, block_size=512, overrides=ov_tp1)
r1_R = oracle.run_box("ControlFreakLF", sl_R, 2, block_size=512, overrides=ov_tp1)

# Measure exact g_ref_min on Plateau 1 (R_only, frames 1212..1245) and Plateau 2 (L_only, frames 1295..1328)!
T_eff_lf = u2f(0x3f353bd4)
gs_R = [r1_R[i*2 + 1] / R_sl[i-24] for i in range(1212, 1245) if abs(R_sl[i-24]) > 0.1]
gs_L = [r1_L[i*2 + 0] / L_sl[i-24] for i in range(1295, 1328) if abs(L_sl[i-24]) > 0.1]
print(f"  R-only Plateau 1: g_min={min(gs_R):.10f} ({hex(f2u(f32(min(gs_R))))}) -> pk={T_eff_lf/min(gs_R):.10f}")
print(f"  L-only Plateau 2: g_min={min(gs_L):.10f} ({hex(f2u(f32(min(gs_L))))}) -> pk={T_eff_lf/min(gs_L):.10f}")

# WAIT A SECOND! Print the EXACT 16 consecutive values of r1_R[i*2+1]/R_sl[i-24] around i=1212..1235!
# Could R_sl[i-24] NOT be constant enough, OR is g_sm NOT flat at i=1212..1245?!
print("  R-only frames 1208..1225: R_sl[i-24] -> r1_R/R_sl:")
for i in range(1208, 1226):
    x = R_sl[i-24]; y = r1_R[i*2+1]
    print(f"    i={i}: x={x:+.7f}, y={y:+.7f}, g={y/x:.9f} ({hex(f2u(f32(y/x)))})")

# CHECK WHICH FRAME i IN [1180..1195] ACTUALLY HAS THE MINIMUM g_inst IN R-ONLY!
# Put R_sl[0..1536] into oracle, zeroing out frames AFTER t_cut to see exact onset of peak!
for i_test in [1184, 1185, 1186, 1187, 1188]:
    # Compare ALL 4 phases of p18_sc and TP_P18_K on R_sl at i_test!
    p18_safe = [
        -0.0089849704, +0.0161201541, -0.0288049767, +0.0515318071,
        -0.1107270898, +1.0523042015, +0.1486494738, -0.0643483987,
        +0.0359401341, -0.0212733480, +0.0118919297, +0.0018498839,
    ]
    sc = 1.0841481214 / sum(p18_safe)
    p18_sc = [v * sc for v in p18_safe]
    v78 = abs(sum(p18_sc[m] * R_sl[i_test - m] for m in range(12)))
    v18 = abs(sum(p18_sc[11-m] * R_sl[i_test - m] for m in range(12)))
    print(f"  R_sl @ i={i_test}: p78={v78:.9f}, p18={v18:.9f}")

# WAIT A SECOND! CHECK R_sl @ i=1186 WITH p18_sc vs p78_sc!
# Wait: what is R_sl[1186 - 11 .. 1186]?
# Let's check BOTH phase 1/8 and phase 7/8 AND check the ACTUAL 12-tap filter response of oracle on a
# 200 Hz sine (similar curvature to R_sl at i=1186!) vs DC!
# OH!! GENIUS!! Measure oracle's TRUE-PEAK GAIN on pure sines at f = 0, 500, 1000, 2000, 4000, 8000 Hz!
# Wait: on a smooth low-frequency parabola x(t) = 1 - c*t^2, the 2nd derivative moment sum(h[m] * (m - d)^2)
# determines the curvature gain! Let's check sum(p18_sc[m] * m) and sum(p18_sc[m] * m^2) vs oracle!

# EVEN FASTER: Check why R_only Plateau 1 had g_ref = 0.866574839 -> pk_ref = 0.816945199!
# Wait: in R_sl, compute the exact 12-sample dot product for BOTH p18_sc and TP_P18_K AND check if
# a 12-tap FIR has a 13th tap or if `p18_safe` had a slight bias on one of the 12 taps!
print("\n  Check difference between TP_P18_K and p18_sc per tap:")
TP_P18_K = [
    -0.008985670,  0.016119213, -0.028807542,  0.051531776,
    -0.110726929,  1.052306354,  0.148650848, -0.064349244,
     0.035942587, -0.021273564,  0.011892073,  0.001848270
]
for m in range(12):
    print(f"    m={m:2d}: TP_P18_K={TP_P18_K[m]:+.9f}  p18_sc={p18_sc[m]:+.9f}  diff={TP_P18_K[m]-p18_sc[m]:+.3e}")

# WAIT A SECOND! Check if the 48-tap TruePeak filter is ACTUALLY a 64-tap or 48-tap filter:
# Probe k = -6 and k = +7 with anchor (0: 1.0, 1: 0.375) and eps = ±0.5!
def measure_pk_exact(imp_list):
    t0 = 64
    s = array.array("f", [0.0] * (512 * 2))
    for off, val in imp_list:
        s[(t0 + off) * 2] = float(val)
    for t in range(t0 + 20, t0 + 56):
        s[t * 2] = 0.5
    r = oracle.run_box("ControlFreakLF", s, 2, block_size=512, overrides=ov_tp0db)
    gs = [f32(r[i * 2] * 2.0) for i in range(t0 + 44, t0 + 60)]
    return T0 / float(min(gs))

for k in [-7, -6, 7, 8]:
    bp = {0: 1.0, 1: 0.375, k: +0.5}
    bm = {0: 1.0, 1: 0.375, k: -0.5}
    h = (measure_pk_exact(list(bp.items())) - measure_pk_exact(list(bm.items()))) / 1.0
    print(f"  Outer tap check k={k:+2d}: h={h:+.10f}")
