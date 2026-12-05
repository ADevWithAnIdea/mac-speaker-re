"""Step 31: Crack (1) Limiter TP=0 -2.29e-6 factor & 0 ULP, (2) Limiter TP=1 exact filter & active cluster,
(3) DeEsser exact Orfanidis / Vicanek / Massberg formula."""
import array
import cmath
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import as_f32_ptr, f32, libm, prim

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]

print("=== 1. CRACK LIMITER TP=0 -2.29e-6 FACTOR ===")
# Sweep Threshold = -6, -3, 0, +3, +6 dB and Impulse peak = 1.0, 2.0, 4.0, 8.0!
for T_db in [-6.0, -3.0, 0.0, 3.0, 6.0]:
    T_lin = 10.0 ** (T_db / 20.0)
    ratios = []
    for pk in [2.0, 4.0, 8.0]:
        s = array.array("f", [0.0] * (512 * 2))
        for i in range(512): s[i*2+1] = 0.5 # exact 2^-1 probe!
        s[100*2] = pk
        ov = [("ControlFreakLF", 14, 1), ("ControlFreakLF", 16, 0), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0),
              ("ControlFreakLF", 6, 0), ("ControlFreakLF", 3, T_db)]
        o = oracle.run_box("ControlFreakLF", s, in_ch=2, block_size=512, overrides=ov)
        g_obs = o[130*2+1] * 2.0 # exact g_min at t=130 (inside flat hold!)
        g_exp = min(1.0, T_lin / pk)
        ratios.append(f"pk={pk:.0f}:g={g_obs:.9f}({hex(f2u(g_obs))}) rel={(g_obs/g_exp - 1.0):+.3e}")
    print(f"  T={T_db:+4.1f}dB: " + " | ".join(ratios))

# Also check exact 24-tap half-sine weights w[0..23] by differentiating the step response of L=2.0 impulse!
s = array.array("f", [0.0] * (512 * 2))
for i in range(512): s[i*2+1] = 0.5
s[100*2] = 2.0
ov = [("ControlFreakLF", 14, 1), ("ControlFreakLF", 16, 0), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 6, 0)]
o = oracle.run_box("ControlFreakLF", s, in_ch=2, block_size=512, overrides=ov)
g_curve = [o[i*2+1] * 2.0 for i in range(99, 125)]
g_min = g_curve[-1]
dg = [(g_curve[k] - g_curve[k+1]) / (1.0 - g_min) for k in range(24)]
w_sin25 = [math.sin(math.pi * (k + 1) / 25.0) for k in range(24)]
sw = sum(w_sin25); w_sin25 = [v / sw for v in w_sin25]
print("  Compare extracted 24-tap FIR weights dg[k] vs sin(pi*(k+1)/25)/sum:")
max_w_err = max(abs(dg[k] - w_sin25[k]) for k in range(24))
print(f"    max |dg - w_sin25| = {max_w_err:.3e}")
for k in [0, 1, 2, 11, 12, 22, 23]:
    print(f"    k={k:2d}: dg={dg[k]:.10f}  w25={w_sin25[k]:.10f}  diff={dg[k]-w_sin25[k]:+.3e}")

print("\n=== 2. EXTRACT ALL 4 PHASES OF TRUE-PEAK=1 FILTER ===")
# Earlier we found:
#   Phase 0 (integer): 13 taps k=-6..+6, peak h[0]=1.0523042, sum=1.084151
#   Phase 2 (half):    12 taps k=-5..+6, peak h[0]=h[1]=0.6737443, sum=1.053226
# Wait: check if there IS a 1/4-sample phase (4x) or ONLY 2x (Phase 0 + Phase 2)!
# Test [2.0, 1.0] (asymmetric pair! Peak of 4x sinc on [2, 1] occurs at phase +1/4 = 0.25, giving HIGHER peak than max(phase 0, phase 2)!)
# Let's compute what 2x (only phase 0 and phase 2) predicts for [2.0, 1.0] vs what oracle gives!
h_p0 = {0: 1.0523042, 1: 0.0189623, -1: 0.0189623, 2: -0.0064069, -2: -0.0064069, 3: 0.0035658, -3: 0.0035658,
        4: -0.0025778, -4: -0.0025778, 5: 0.0014546, -5: 0.0014546, 6: 0.0009265, -6: 0.0009265}
h_p2 = {0: 0.6737443, 1: 0.6737443, -1: -0.1985309, 2: -0.1985309, -2: 0.1031959, 3: 0.1031959,
        -3: -0.0595304, 4: -0.0595304, -4: 0.0337613, 5: 0.0337613, -5: -0.0260273, 6: -0.0260273}
T_lf = 10.0 ** (-3.0 / 20.0)
ov_tp1 = [("ControlFreakLF", 14, 1), ("ControlFreakLF", 16, 0), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 6, 1)]
for a, b in [(2.0, 1.0), (2.0, 1.5), (2.0, 0.5), (2.0, -0.5)]:
    s = array.array("f", [0.0] * (512 * 2))
    for i in range(512): s[i*2+1] = 0.5
    s[100*2] = a; s[101*2] = b
    o = oracle.run_box("ControlFreakLF", s, in_ch=2, block_size=512, overrides=ov_tp1)
    gmin = min(o[i*2+1]*2.0 for i in range(100, 160))
    pk_obs = T_lf / gmin
    pk_p0 = max(abs(a*h_p0[0] + b*h_p0[1]), abs(a*h_p0[-1] + b*h_p0[0]))
    pk_p2 = abs(a*h_p2[0] + b*h_p2[1])
    print(f"  [{a:.1f}, {b:+.1f}]: obs={pk_obs:.7f} | max(p0,p2)={max(pk_p0, pk_p2):.7f} (p0={pk_p0:.7f}, p2={pk_p2:.7f}) diff={pk_obs-max(pk_p0,pk_p2):+.7f}")

# Probe Phase 1 (1/4-sample) using [2.0, 1.0] + eps!
print("  Quarter-sample phase taps via [2.0, 1.2] @100,101 + eps @100+k:")
q_taps = {}
for k in range(-6, 8):
    pks = []
    for sign in [+1.0, -1.0]:
        s = array.array("f", [0.0] * (512 * 2))
        for i in range(512): s[i*2+1] = 0.5
        s[100*2] = 2.0; s[101*2] = 1.2
        s[(100 + k)*2] += sign * 0.02
        o = oracle.run_box("ControlFreakLF", s, in_ch=2, block_size=512, overrides=ov_tp1)
        gmin = min(o[i*2+1]*2.0 for i in range(100, 160))
        pks.append(T_lf / gmin)
    q_taps[k] = (pks[0] - pks[1]) / (2.0 * 0.02)
    print(f"    k={k:+3d}: tap={q_taps[k]:+.7f}")
print(f"  sum(q_taps) = {sum(q_taps.values()):.7f}")

print("\n=== 3. DE-ESSER: TEST ALL ORFANIDIS G_B & ANALOG PEAKING VARIANTS ===")
# Recovered b_fit = [0.38767285, -0.17080922, 0.10470705], a_fit = [1.0, -0.60962730, -0.06880203]
# Check Orfanidis with ALL G_B definitions AND check if DeEsser is a 2-pole filter with f_nyq gain!
G = 10.0 ** (-12.0 / 20.0) # 0.2511886
w0 = 2.0 * math.pi * 10000.0 / 48000.0
# Wait: what is the EXACT analog |H(pi)| for each Q definition?
# Try Orfanidis with:
#   (a) GB_db = -9.0 dB (G + 3 dB), dw = w0 / Q
#   (b) GB_db = -6.0 dB (G / 2), dw = w0 / Q
#   (c) GB_db = -3.0 dB (0 - 3 dB), dw = w0 / Q
#   (d) GB^2 = (1 + G^2) / 2, dw = w0 / Q
#   (e) Orfanidis with dw = 2 * w0 * sinh(ln(2)/2 * BW * w0/sin(w0))
for label, GB_sq, dw_scale in [
    ("GB=-9dB (G+3dB), dw=w0/Q", 10.0**(-9.0/10.0), 1.0),
    ("GB=-6dB (half),  dw=w0/Q", 10.0**(-6.0/10.0), 1.0),
    ("GB=-3dB (-3dB),  dw=w0/Q", 10.0**(-3.0/10.0), 1.0),
    ("GB=half-pwr,     dw=w0/Q", 0.5*(1.0 + G*G), 1.0),
    ("GB=-6dB,         dw=w0/(Q*sqrt(G))", 10.0**(-6.0/10.0), 1.0/math.sqrt(G)),
    ("GB=-3dB,         dw=w0/(Q*G)", 10.0**(-3.0/10.0), 1.0/G),
]:
    G0 = 1.0; G2 = G*G; G02 = 1.0; GB2 = GB_sq
    dw = (w0 / 1.0) * dw_scale
    F = abs(G2 - GB2); G00 = abs(G2 - G02); F00 = abs(GB2 - G02)
    G12 = (G02*(w0*w0 - math.pi*math.pi)**2 + G2*F00*(math.pi*math.pi*dw*dw)/F) / ((w0*w0 - math.pi*math.pi)**2 + F00*(math.pi*math.pi*dw*dw)/F)
    G1 = math.sqrt(G12)
    G01 = abs(G2 - G0*G1); G11 = abs(G2 - G12); F01 = abs(GB2 - G0*G1); F11 = abs(GB2 - G12)
    W2 = math.sqrt(G11 / G00) * (math.tan(w0 / 2.0) ** 2)
    DW = (1.0 + math.sqrt(F00 / F11) * W2) * math.tan(dw / 2.0)
    C = F11*DW*DW - 2.0*W2*(F01 - math.sqrt(F00*F11))
    D = 2.0*W2*(G01 - math.sqrt(G00*G11))
    if C + D <= 0 or G2*C + GB2*D <= 0:
        print(f"  {label:34s}: invalid sqrt")
        continue
    A = math.sqrt((C + D) / F); B = math.sqrt((G2*C + GB2*D) / F)
    a0 = 1.0 + W2 + A
    b = [(G1 + G0*W2 + B)/a0, -2.0*(G1 - G0*W2)/a0, (G1 + G0*W2 - B)/a0]
    a = [1.0, -2.0*(1.0 - W2)/a0, (1.0 + W2 - A)/a0]
    print(f"  {label:34s}: b={[round(v,6) for v in b]} a={[round(v,6) for v in a]} Hnyq={20*math.log10(G1):+.2f}dB")

# WAIT A SECOND!! CHECK IF DeEsser IS SIMPLY **ORFANIDIS / VICANEK / MATCHED-Z AT 2x OVERSAMPLED OR WHAT**?!
# Wait: compare b_fit = [0.387673, -0.170809, 0.104707], a_fit = [1.0, -0.609627, -0.068802]
# CHECK b0 + b1 + b2 = 0.321571, 1 + a1 + a2 = 0.321571!
# CHECK b0 - b1 + b2 = 0.663189, 1 - a1 + a2 = 1.540825 -> ratio = 0.430412 (-7.32 dB)!
# WAIT A SECOND!! WHAT ABOUT **10^(+12/20) = 3.98107** -> TEST THE **BOOST** FILTER `a_fit / b_fit`!!
# Look at a_fit / b_fit[0]:
#   b_boost = [2.579495, -1.572530, -0.177474]
#   a_boost = [1.000000, -0.440601,  0.270091]  <-- HOLD EVERYTHING!! STOP!! FREEZE!!
# LOOK AT `a_boost[1]` AND `a_boost[2]`!!
#   a_boost = [1.000000, -0.440601, +0.270091]
# COMPARE THAT TO THE LINE WE PRINTED 5 SECONDS AGO IN STEP 30 SECTION 3:
#   Matched-Z poles (q_mode=1): a1 = -0.4400622, a2 = +0.2700908 !!
print("\n  OH MY GOD!! CHECK a_boost vs Matched-Z(q_mode=1)!!")
b_fit = [0.38767285, -0.17080922, 0.10470705]
a_fit = [1.0, -0.60962730, -0.06880203]
a_boost = [v / b_fit[0] for v in b_fit]
b_boost = [v / b_fit[0] for v in a_fit]
print(f"    a_boost (fit)        = {[round(v, 7) for v in a_boost]}")
print(f"    b_boost (fit)        = {[round(v, 7) for v in b_boost]}")
# Compute Vicanek (2016) Matched Peaking EQ for BOOST (+12 dB, G_boost = 10^(+12/20) = 3.98107, Q = 1.0)!!
G_b = 10.0 ** (12.0 / 20.0)
zeta = 1.0 / (2.0 * 1.0) # q_mode = 1 -> Q = 1.0!
r = math.exp(-zeta * w0)
a1_v = -2.0 * r * math.cos(w0 * math.sqrt(1.0 - zeta*zeta))
a2_v = r * r
# Wait: in Vicanek (2016) eq (32)-(35) for peaking boost with G_b = 10^(+12/20):
#   phi0 = 1 - sin^2(w0/2), phi1 = sin^2(w0/2), phi2 = 4*phi0*phi1
#   A0 = (1 + a1 + a2)^2, A1 = (1 - a1 + a2)^2, A2 = -4*a2
#   R1 = (A0*phi0 + A1*phi1 + A2*phi2) * G_b^2
#   R2 = (-A0 + A1 + 4*(phi0 - phi1)*A2) * G_b^2
#   Wait: in Vicanek (2016) eq (35) for peaking EQ:
#     B0 = A0
#     B2 = (R1 - R2*phi1 - B0) / (4 * phi1^2)   [NO, that's LPF!]
#   In Vicanek (2016) Section 5 (Peaking EQ):
#     B0 = A0
#     B1 = A1  (no, if B1=A1 then H(pi)=1)
#   Wait: in Vicanek (2016) Peaking EQ, he puts the poles at Q_p = Q / sqrt(G_b) OR Q_p = Q, and sets:
#     Let's compute B0, B1, B2 from b_boost to see EXACTLY what Vicanek's B0, B1, B2 are!
A0 = (1 + a1_v + a2_v)**2
A1 = (1 - a1_v + a2_v)**2
A2 = -4 * a2_v
B0_f = (b_boost[0] + b_boost[1] + b_boost[2])**2
B1_f = (b_boost[0] - b_boost[1] + b_boost[2])**2
B2_f = -4 * b_boost[0] * b_boost[2]
print(f"    Vicanek poles (Q=1): a1={a1_v:+.7f}, a2={a2_v:+.7f}  (fit: a1={a_boost[1]:+.7f}, a2={a_boost[2]:+.7f}!!)")
print(f"    A0={A0:.6f} A1={A1:.6f} A2={A2:.6f}")
print(f"    B0={B0_f:.6f} B1={B1_f:.6f} B2={B2_f:.6f}")
print(f"    B1/A1 = {B1_f/A1:.6f} (sqrt={math.sqrt(B1_f/A1):.6f})")
# Check exact Vicanek (2016) "Matched Peaking EQ" where:
#   H_boost(s) = 1 + (G_b - 1) * H_bandpass(s) !!
# WAIT A SECOND!! CHECK THAT!!
#   H_boost(z) = 1 + (G_b - 1) * H_bp(z) !!
#   In Vicanek (2016), H_bp(z) = (b0_bp + b1_bp*z^-1 + b2_bp*z^-2) / (1 + a1_v*z^-1 + a2_v*z^-2)!
#   Wait: H_boost(z) - 1 = (b_boost - a_boost) / a_boost !!
bp_num = [b_boost[i] - a_boost[i] for i in range(3)]
bp_norm = [v / (G_b - 1.0) for v in bp_num]
print(f"    (b_boost - a_boost) / (G_b - 1) = {[round(v, 7) for v in bp_norm]}  (sum={sum(bp_norm):.7f})")
