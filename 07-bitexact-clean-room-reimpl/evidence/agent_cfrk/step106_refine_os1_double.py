"""Step 106: Clean-room double-precision refinement of OS1_HALF[0..24] using ONLY:
  1) Unclipped impulse A=0.5 (flavor=0, de=0, os=1) -> exact autocorrelation 2*sum h[j]*h[j+2m]
  2) Single-sample clipped impulse A=1.65 (flavor=0) -> pins even/odd split u[0], u[1], ...
Then verify on held-out real HF audio (32768 frames, flavor=0 AND flavor=1)!
"""
import array
import ctypes
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import as_f32_ptr, f32

ov_os0 = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 1),
          ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 0), ("ControlFreakHF", 17, 20.0)]

# 1. Measure exact autocorrelation from A=0.5 (flavor=0, os=1, de=0)
sig05 = array.array("f", [0.0]*512); sig05[100] = 0.5
ref05 = oracle.run_box("ControlFreakHF", oracle.interleave([sig05, sig05]), 2, block_size=512, overrides=ov_os0)
# Average symmetric lags +m and -m (or check both) for exact symmetric target ac[0..24]!
ac_target = [0.5 * (ref05[(124 - m)*2] + ref05[(124 + m)*2]) / 0.5 for m in range(25)]

# 2. Measure clipped impulse A=1.65 (flavor=0: clips ONLY sample 0 of 96kHz upsampled signal: 2*1.65*u[0] = 1.2375 -> clipped to 1.0!)
# Excess clipped = 2*1.65*u[0] - 1.0 = delta_0 at 96kHz lag 0 -> output change at 48kHz lag m is -delta_0 * u[2*|m|]!
# Wait: check 2*1.65*u[1] = 2*1.65*0.29165 = 0.96245 < 1.0 -> ONLY sample 0 clips!!
# Even better: use A = 1.65 AND A = 0.5:
#   y_diff[m] = y(1.65)[124+m] - (1.65/0.5)*y(0.5)[124+m] = -(2*1.65*u[0] - 1.0) * u[2*|m|] !!
# That directly measures EVERY EVEN TAP u[0], u[2], u[4], ..., u[24] cleanly!!
sig165 = array.array("f", [0.0]*512); sig165[100] = f32(1.65)
ref165 = oracle.run_box("ControlFreakHF", oracle.interleave([sig165, sig165]), 2, block_size=512, overrides=ov_os0)
# Note S = 1.0 + 1e-6f -> exact clip point is 1.0, pre-scale S=0x3f800008, inv_S=0x3f7ffff0!
sf = struct.unpack("<f", struct.pack("<I", 0x3f800008))[0]
inv_sf = f32(1.0 / sf)
# Pre-scaled amplitude at 96kHz center: 2 * (1.65 * sf) * u[0], clipped to 1.0!
# Output excess after * inv_sf: -inv_sf * (2 * (1.65*sf)*u[0] - 1.0) * u[2*m]
y_diff = [ref165[(124+m)*2] - (f32(1.65)/0.5)*ref05[(124+m)*2] for m in range(13)]
# Solve quadratic for u[0]: y_diff[0] = -inv_sf * (2*1.65*sf*u[0] - 1.0) * u[0]
a_q = 2.0 * f32(1.65 * sf) * inv_sf
b_q = -inv_sf
c_q = y_diff[0] # negative!
# a_q * u0^2 + b_q * u0 + c_q = 0 -> u0 = (-b_q + sqrt(b_q^2 - 4*a_q*c_q)) / (2*a_q)
u0_ex = (-b_q + math.sqrt(b_q*b_q - 4.0*a_q*c_q)) / (2.0*a_q)
excess = inv_sf * (2.0 * f32(1.65 * sf) * u0_ex - 1.0)
u_even_ex = [-y_diff[m] / excess for m in range(13)]
print("=== DIRECT X-RAY OF EVEN TAPS u[0, 2, 4, ..., 24] (A=1.65 vs A=0.5) ===")
OS1_HALF = [
     0.374997892,  0.291651887,  0.108866543, -0.037677728, -0.069645427,
    -0.019767308,  0.027728625,  0.027784864, -0.000000194, -0.016353281,
    -0.009512241,  0.003869603,  0.007495039,  0.002090568, -0.002760333,
    -0.002519616, -0.000000064,  0.001131516,  0.000551591, -0.000182269,
    -0.000275679, -0.000057161,  0.000052375,  0.000029731,  0.000000005,
]
for m in range(13):
    print(f"  u[{2*m:2d}]: xray={u_even_ex[m]:+.10f}  cur={OS1_HALF[2*m]:+.10f}  diff={u_even_ex[m]-OS1_HALF[2*m]:+.3e}")

# 3. Also check DC gain of os=1 on constant DC = 0.5 (blocks 1..2 -> steady state)!
dc_sig = array.array("f", [0.5]*512)
ref_dc = oracle.run_box("ControlFreakHF", oracle.interleave([dc_sig, dc_sig]), 2, block_size=512, overrides=ov_os0)
dc_gain_sq = ref_dc[200*2] / 0.5 # = (u[0] + 2*sum(u[1:]))^2
dc_sum_ref = math.sqrt(dc_gain_sq)
print(f"\nOracle DC gain^2 = {dc_gain_sq:.10f} -> DC sum = {dc_sum_ref:.10f} (cur={OS1_HALF[0]+2*sum(OS1_HALF[1:]):.10f})")

# 4. Now do exact Levenberg-Marquardt / Gauss-Newton on u[0..24] (25 unknowns) fitting:
#    - 25 autocorrelation equations ac_target[0..24] (weight 1.0)
#    - 13 even-tap X-ray equations u_even_ex[0..12] (weight 0.5, exact u[8]=u[16]=u[24]=0!)
#    - 1 DC sum equation dc_sum_ref (weight 10.0)
def solve_ls(A, b):
    # Solve (A^T A + lam I) x = A^T b via Gaussian elimination
    m, n = len(A), len(A[0])
    ATA = [[sum(A[k][i]*A[k][j] for k in range(m)) for j in range(n)] for i in range(n)]
    ATb = [sum(A[k][i]*b[k] for k in range(m)) for i in range(n)]
    for i in range(n): ATA[i][i] += 1e-14
    # Gauss-Jordan
    for i in range(n):
        piv = max(range(i, n), key=lambda r: abs(ATA[r][i]))
        ATA[i], ATA[piv] = ATA[piv], ATA[i]
        ATb[i], ATb[piv] = ATb[piv], ATb[i]
        d = ATA[i][i]
        for j in range(i, n): ATA[i][j] /= d
        ATb[i] /= d
        for r in range(n):
            if r != i:
                f = ATA[r][i]
                for j in range(i, n): ATA[r][j] -= f * ATA[i][j]
                ATb[r] -= f * ATb[i]
    return ATb

u = list(OS1_HALF)
for it in range(15):
    h49 = [u[abs(i - 24)] for i in range(49)]
    J = []; r = []
    # Autocorrelation residuals
    for m in range(25):
        val = 2.0 * sum(h49[j]*h49[j + 2*m] for j in range(49) if 0 <= j + 2*m < 49)
        r.append(ac_target[m] - val)
        row = [0.0]*25
        for j in range(49):
            j2 = j + 2*m
            if 0 <= j2 < 49:
                row[abs(j - 24)] += 2.0 * h49[j2]
                row[abs(j2 - 24)] += 2.0 * h49[j]
        J.append(row)
    # Even-tap X-ray residuals (weight 0.2 so exact ac_target dominates, X-ray breaks even/odd degeneracy!)
    for m in range(13):
        w = 0.2
        r.append(w * (u_even_ex[m] - u[2*m]))
        row = [0.0]*25; row[2*m] = w
        J.append(row)
    # DC sum residual
    w_dc = 5.0
    dc_cur = u[0] + 2.0*sum(u[1:])
    r.append(w_dc * (dc_sum_ref - dc_cur))
    row = [w_dc] + [2.0*w_dc]*24
    J.append(row)
    du = solve_ls(J, r)
    u = [u[i] + du[i] for i in range(25)]

h49 = [u[abs(i - 24)] for i in range(49)]
max_ac = max(abs(2.0*sum(h49[j]*h49[j+2*m] for j in range(49) if 0<=j+2*m<49) - ac_target[m]) for m in range(25))
print(f"\nRefined u[0..24]: max_ac_err = {max_ac:.3e}, DC_sum = {u[0]+2*sum(u[1:]):.10f}")
for i in range(25):
    print(f"  u[{i:2d}] = {u[i]:+.12f}  (cur={OS1_HALF[i]:+.9f}, diff={u[i]-OS1_HALF[i]:+.3e})")

# 5. Test refined u[0..24] on real HF audio (32768 frames, flavor=0 AND flavor=1, os=1, de=0)!
lib105 = ctypes.CDLL("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/step105_os1.dylib")
lib105.run_os1.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t, ctypes.c_float, ctypes.c_float]
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
hf_L = array.array("f", chs[2][:32768])
ref_real = oracle.run_box("ControlFreakHF", oracle.interleave([hf_L, array.array("f", chs[3][:32768])]), 2, block_size=512, overrides=ov_os0)
ref_realL = array.array("f", [ref_real[i*2] for i in range(32768)])
print("\n=== TEST REFINED u[0..24] ON HELD-OUT REAL HF AUDIO (flavor=0, os=1, de=0) ===")
for nm, ul in [("cur OS1_HALF", OS1_HALF), ("refined u25", u)]:
    uc = (ctypes.c_double*25)(*ul)
    for m, mn in [(0,"vDSP_conv f32"), (1,"vDSP_convD f64")]:
        o = array.array("f", [0.0]*32768)
        lib105.run_os1(m, uc, as_f32_ptr(hf_L), as_f32_ptr(o), 32768, 512, sf, inv_sf)
        print("  " + oracle.fmt_cmp(f"{nm:12s} {mn:14s}", oracle.compare_f32(ref_realL, o)))
