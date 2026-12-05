"""Step 30: Nail (1) Limiter TP=0 to 0 ULP (vDSP_conv + exact gain computer), (2) Limiter TP=1 exact phases,
(3) DeEsser exact formula (Vicanek/Orfanidis/Matched-Z), (4) OS=1 exact convolution."""
import array
import cmath
import ctypes
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import as_f32_ptr, f32, libm, prim

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]

print("=== 1. TEST vDSP_conv ON 24-TAP HALF-SINE FIR (BLOCK 0/1 +1 ULP CHECK!) ===")
# Check if vDSP_conv([1.0]*(512+23), w_hs_f32) produces the EXACT (12 ones, 4 zeros) period-16 pattern!
for norm_mode in ["f64_norm", "f32_sum_norm", "sin_pi_k_25", "sin_pi_k_24", "hann_24"]:
    if norm_mode == "f64_norm":
        w = [math.sin(math.pi * (k + 1) / 25.0) for k in range(24)]
        sw = sum(w)
        wf = array.array("f", [f32(v / sw) for v in w])
    elif norm_mode == "f32_sum_norm":
        w = [f32(math.sin(math.pi * (k + 1) / 25.0)) for k in range(24)]
        sw = f32(sum(w))
        wf = array.array("f", [f32(v / sw) for v in w])
    elif norm_mode == "sin_pi_k_25":
        w = [libm.sinf(f32(math.pi * (k + 1) / 25.0)) for k in range(24)]
        sw = sum(w)
        wf = array.array("f", [f32(v / sw) for v in w])
    elif norm_mode == "sin_pi_k_24":
        w = [math.sin(math.pi * (k + 0.5) / 24.0) for k in range(24)]
        sw = sum(w)
        wf = array.array("f", [f32(v / sw) for v in w])
    else:
        w = [0.5*(1 - math.cos(2*math.pi*(k+1)/25.0)) for k in range(24)]
        sw = sum(w)
        wf = array.array("f", [f32(v / sw) for v in w])
    sig_ones = array.array("f", [1.0] * (512 + 23))
    out_c = array.array("f", [0.0] * 512)
    prim.mac_conv_vdsp(as_f32_ptr(sig_ones), len(sig_ones), as_f32_ptr(wf), 24, as_f32_ptr(out_c), 512)
    pat = [1 if v > 1.0 else (-1 if v < 1.0 else 0) for v in out_c]
    rle = []
    cur, cnt = pat[0], 1
    for v in pat[1:]:
        if v == cur: cnt += 1
        else: rle.append((cur, cnt)); cur, cnt = v, 1
    rle.append((cur, cnt))
    print(f"  vDSP_conv {norm_mode:14s}: sum_f64={sum(wf):.10f} RLE[:8]={rle[:8]}")

print("\n=== 2. INSPECT ACTIVE LIMITING CLUSTER TP=0 DIFFS (WHY 1.6e-6?) ===")
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
chs_in = oracle.deinterleave(tone3, 4)
c_start, c_end = 95232, 103424
L_sl = chs_in[0][c_start:c_end]; R_sl = chs_in[1][c_start:c_end]
M = len(L_sl)
sl = oracle.interleave([L_sl, R_sl])
ov_tp0 = [("ControlFreakLF", 14, 1), ("ControlFreakLF", 16, 0), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 6, 0)]
r0 = oracle.run_box("ControlFreakLF", sl, in_ch=2, block_size=512, overrides=ov_tp0)

# Compare g_obs = r0 / x_delayed vs our g_sm (hold_len=74)!
T_lf = 10.0 ** (-3.0 / 20.0)
w_hs = [math.sin(math.pi * (k + 1) / 25.0) for k in range(24)]
sw = sum(w_hs); w_hs = [v / sw for v in w_hs]
g_inst = [min(1.0, T_lf / max(abs(L_sl[i]), abs(R_sl[i]))) if max(abs(L_sl[i]), abs(R_sl[i])) > T_lf else 1.0 for i in range(M)]
g_hold = [min(g_inst[max(0, i - 73) : i + 1]) for i in range(M)]
g_sm = [sum(w_hs[k] * (g_hold[i - k] if i - k >= 0 else 1.0) for k in range(24)) for i in range(M)]
# Print where |r0 - x*g_sm| > 2e-7!
bad = []
for i in range(24, M):
    e = abs(r0[i*2] - f32(L_sl[i-24] * g_sm[i]))
    if e > 2e-7:
        g_obs = r0[i*2] / L_sl[i-24] if abs(L_sl[i-24]) > 1e-3 else float("nan")
        bad.append((i, g_obs, g_sm[i], g_obs - g_sm[i], e))
print(f"  Active cluster frames with err > 2e-7: {len(bad)}")
for row in bad[:15]:
    print(f"    i={row[0]:4d}: g_obs={row[1]:.9f} g_sm={row[2]:.9f} dg={row[3]:+.3e} err={row[4]:.3e}")
if bad:
    print("  Last 5 bad frames:")
    for row in bad[-5:]:
        print(f"    i={row[0]:4d}: g_obs={row[1]:.9f} g_sm={row[2]:.9f} dg={row[3]:+.3e} err={row[4]:.3e}")

# WAIT: also check if g_sm is convolved in dB (log domain) vs linear domain!
# On L=2.0 impulse, linear g_sm matched 0.676986 (exact midpoint of 1.0 and 0.353972!), so definitely LINEAR domain!
# Check hold_len=74 vs 75!
g_hold75 = [min(g_inst[max(0, i - 74) : i + 1]) for i in range(M)]
g_sm75 = [sum(w_hs[k] * (g_hold75[i - k] if i - k >= 0 else 1.0) for k in range(24)) for i in range(M)]
pred75 = array.array("f", [0.0]*(M*2))
for i in range(24, M):
    pred75[i*2] = f32(L_sl[i-24]*g_sm75[i]); pred75[i*2+1] = f32(R_sl[i-24]*g_sm75[i])
print("  Active cluster TP=0 hold_len=75:", oracle.fmt_cmp("h75", oracle.compare_f32(r0, pred75)))

print("\n=== 3. CRACK DE-ESSER FORMULA: TEST VICANEK (2016) & ORFANIDIS (1997) ===")
# Compare recovered b_fit = [0.38767285, -0.17080922, 0.10470705], a_fit = [1.0, -0.6096273, -0.06880203]
# Check Vicanek (2016) Matched Peaking EQ!
# Vicanek eq (12)-(14):
#   w0 = 2*pi*f0/fs, G = 10^(gain_db/20)
#   q = w0 / (2 * Q * sqrt(G)) [or w0 / (2 * Q * G)?]
w0 = 2.0 * math.pi * 10000.0 / 48000.0
Q = 1.0; G_db = -12.0
G = 10.0 ** (G_db / 20.0) # 0.2511886
V = 1.0 / G # 3.98107

def vicanek_peaking(w0, Q, G, q_mode="sqrtG"):
    # Denominator poles via impulse-invariance / matched-Z of analog denominator
    # Analog denominator: s^2 + (w0 / Q_p) s + w0^2
    if q_mode == "sqrtG":
        Qp = Q * math.sqrt(G)
    elif q_mode == "G":
        Qp = Q * G
    elif q_mode == "1":
        Qp = Q
    q = w0 / (2.0 * Qp)
    if q <= 1.0:
        a1 = -2.0 * math.exp(-q) * math.cos(math.sqrt(1.0 - q*q) * w0) # wait: q is w0/(2Qp), so sqrt(w0^2 - q^2) = w0*sqrt(1 - 1/(4Qp^2))!
    # Wait: write properly with zeta = 1 / (2 * Qp)!
    zeta = 1.0 / (2.0 * Qp)
    if zeta < 1.0:
        r = math.exp(-zeta * w0)
        a1 = -2.0 * r * math.cos(w0 * math.sqrt(1.0 - zeta*zeta))
        a2 = r * r
    else:
        a1 = -2.0 * math.exp(-zeta * w0) * math.cosh(w0 * math.sqrt(zeta*zeta - 1.0))
        a2 = math.exp(-2.0 * zeta * w0)
    # Vicanek basis functions: phi0 = 1 - sin^2(w0/2) = cos^2(w0/2), phi1 = sin^2(w0/2), phi2 = 4*phi0*phi1
    phi0 = math.cos(w0 / 2.0) ** 2
    phi1 = math.sin(w0 / 2.0) ** 2
    phi2 = 4.0 * phi0 * phi1
    A0 = (1.0 + a1 + a2) ** 2
    A1 = (1.0 - a1 + a2) ** 2
    A2 = -4.0 * a2
    # Match |H(0)|^2 = 1 -> B0 = A0
    # Match |H(w0)|^2 = G^2 -> B0*phi0 + B1*phi1 + B2*phi2 = G^2 * (A0*phi0 + A1*phi1 + A2*phi2)
    # Match R1 = (A0*phi0 + A1*phi1 + A2*phi2) -> R2 = (-A0 + A1 + 4*(phi0-phi1)*A2) (derivative = 0 at w0 or match Nyquist!)
    # Vicanek eq (32): B0 = A0, B1 = A1 + ... Wait: Vicanek sets B2 = (G^2*(A0*phi0+A1*phi1+A2*phi2) - A0*phi0 - B1*phi1) / phi2
    # AND chooses R1 = G^2 * (A0*phi0 + A1*phi1 + A2*phi2) and B1 = (R1 - A0*phi0 - B2*phi2)/phi1 with:
    # Actually Vicanek eq (33) for peaking:
    #   R1 = (A0*phi0 + A1*phi1 + A2*phi2) * G^2
    #   R2 = (-A0 + A1 + 4*(phi0 - phi1)*A2) * G^2   (matches exact derivative / Nyquist? No, Vicanek matches |H(w0)|^2 and slope at w0 OR exact Vicanek eq (33): B0 = A0; B2 = (R1 - R2*phi1 - B0) / (4*phi1^2); B1 = R2 + B0 + 4*(phi1 - phi0)*B2)
    # Wait: let's test Vicanek's peaking formula (match H(0)=1, H(w0)=G, and exact |H(pi)|^2 = analog |H(pi)|^2!)
    # Wait: in Vicanek (2016) Section 5 (Peaking EQ), B1 = A1 (matches H(pi)=1? No, for peaking Vicanek sets R1 = G^2*(...), R2 = ... -> actually in Vicanek 2016 eq 34:
    #   B0 = A0; B1 = (R1 - A0*phi0 - B2*phi2)/phi1 where Vicanek sets B1 = A1? NO, if B1=A1 then |H(pi)|=1!
    # Wait: our H_fit(pi) = -7.32 dB != 0 dB! So B1 != A1!
    # Let's check Vicanek's eq where B1 is solved from matching 3dB bandwidth / derivative, AND check exact poles (a1, a2) FIRST!
    return a1, a2

for qm in ["sqrtG", "G", "1"]:
    a1, a2 = vicanek_peaking(w0, Q, G, qm)
    print(f"  Matched-Z poles (q_mode={qm:5s}): a1={a1:+.7f}, a2={a2:+.7f}  (fit: a1=-0.6096273, a2=-0.0688020)")

# WAIT A SECOND!! LOOK AT a_fit[2] = -0.06880203 (NEGATIVE!!)!!
# In Matched-Z, a2 = exp(-2*zeta*w0) IS ALWAYS POSITIVE!!
# HOW CAN a2 BE NEGATIVE (-0.06880203) WITH REAL POLES AT -0.0973 AND +0.7069?!
# BILINEAR TRANSFORM!! When zeta*K > 1, a2 = (1 - c*K + K^2) / (1 + c*K + K^2) IS NEGATIVE!!
# CHECK BILINEAR TRANSFORM OF H(s) = (s^2 + (w0/Q)*s + w0^2) / (s^2 + (V*w0/Q)*s + w0^2) WITH UNWARPED OR PREWARPED K!!
for name, K in [("prewarped tan(w0/2)", math.tan(w0/2.0)), ("unwarped w0/2", w0/2.0)]:
    for V_use, V_lbl in [(V, "V=10^(12/20)"), (math.sqrt(V), "A=10^(12/40)")]:
        # Standard bilinear peaking: num = 1 + (1/Q)*K + K^2, den = 1 + (V/Q)*K + K^2
        a0 = 1.0 + (V_use/Q)*K + K*K
        b = [(1 + (1/Q)*K + K*K)/a0, 2*(K*K - 1)/a0, (1 - (1/Q)*K + K*K)/a0]
        a = [1.0, 2*(K*K - 1)/a0, (1 - (V_use/Q)*K + K*K)/a0]
        print(f"  Bilinear {name:20s} {V_lbl:12s}: b={[round(v,6) for v in b]} a={[round(v,6) for v in a]}")

# WAIT A SECOND!! CHECK ORFANIDIS (1997) "Digital Parametric Equalizer Design with Prescribed Nyquist-Frequency Gain"!
# In Orfanidis (1997), a2 CAN BE NEGATIVE AND H(Nyquist) IS NON-UNITARY (-7.32 dB)!!
def orfanidis_peaking(f0, Q, G_db, fs=48000.0, Q_mode="constQ_boost_inv"):
    # Analog H(s) = (s^2 + (w0/Q_n)s + w0^2) / (s^2 + (w0/Q_d)s + w0^2)
    # Wait: let G0 = 1.0, G = 10^(G_db/20) (< 1 for cut)
    G0 = 1.0
    G = 10.0 ** (G_db / 20.0)
    w0 = 2.0 * math.pi * f0 / fs
    W0 = w0 # analog rad/s normalized to fs=1
    # Analog bandwidth dw = w0 / Q (at half-power or GB)
    # For constant-Q boost-inverse: H_analog(jw) = (w0^2 - w^2 + j*w*w0/Q) / (w0^2 - w^2 + j*w*w0/(Q*G))
    # Evaluate exact analog |H_a(pi)| at Nyquist (w = pi):
    def Ha_sq(w):
        x = w0*w0 - w*w
        if Q_mode == "constQ_boost_inv":
            return (x*x + (w*w0/Q)**2) / (x*x + (w*w0/(Q*G))**2)
        else:
            return (x*x + (w*w0*math.sqrt(G)/Q)**2) / (x*x + (w*w0/(Q*math.sqrt(G)))**2)
    G1_sq = Ha_sq(math.pi)
    G1 = math.sqrt(G1_sq)
    # At 3dB/half-gain point: GB^2 = G0*G (geometric mean) or (G0^2 + G^2)/2
    # For Orfanidis eq (11)-(26):
    #   GB^2 = G (if sqrt(G0*G)) -> analog bandwidth dw where |Ha(w)|^2 = GB^2:
    #   From Ha_sq(w) = GB^2: (w0^2 - w^2)^2 / w^2 = ((w0/(Q*G))^2 * GB^2 - (w0/Q)^2) / (1 - GB^2)
    #   so dw = sqrt( ... )!
    GB_sq = G # geometric mean: -6 dB for -12 dB cut!
    if Q_mode == "constQ_boost_inv":
        dw = (w0 / Q) * math.sqrt((GB_sq / (G*G) - 1.0) / (1.0 - GB_sq))
    else:
        dw = (w0 / Q) * math.sqrt((GB_sq / G - G) / (1.0 - GB_sq))
    # Orfanidis equations (with G0=1):
    G2 = G*G; G02 = 1.0; G12 = G1_sq; GB2 = GB_sq
    F = abs(G2 - GB2)
    G00 = abs(G2 - G02)
    F00 = abs(GB2 - G02)
    num = G02 * (w0*w0 - math.pi*math.pi)**2 + G2 * F00 * (math.pi*math.pi * dw*dw) / F
    den = (w0*w0 - math.pi*math.pi)**2 + F00 * (math.pi*math.pi * dw*dw) / F
    G1_orf_sq = num / den
    # Wait: use exact G1_orf_sq!
    G01 = abs(G2 - G0*math.sqrt(G1_orf_sq))
    G11 = abs(G2 - G1_orf_sq)
    F01 = abs(GB2 - G0*math.sqrt(G1_orf_sq))
    F11 = abs(GB2 - G1_orf_sq)
    W2 = math.sqrt(G11 / G00) * (math.tan(w0 / 2.0) ** 2)
    DW = (1.0 + math.sqrt(F00 / F11) * W2) * math.tan(dw / 2.0)
    C = F11 * DW*DW - 2.0 * W2 * (F01 - math.sqrt(F00 * F11))
    D = 2.0 * W2 * (G01 - math.sqrt(G00 * G11))
    A = math.sqrt((C + D) / F)
    B = math.sqrt((G2 * C + GB2 * D) / F)
    G1_orf = math.sqrt(G1_orf_sq)
    a0 = 1.0 + W2 + A
    b0 = (G1_orf + G0 * W2 + B) / a0
    b1 = -2.0 * (G1_orf - G0 * W2) / a0
    b2 = (G1_orf + G0 * W2 - B) / a0
    a1 = -2.0 * (1.0 - W2) / a0
    a2 = (1.0 + W2 - A) / a0
    return [b0, b1, b2], [1.0, a1, a2], G1_orf

for qm in ["constQ_boost_inv", "sym"]:
    bo, ao, g1 = orfanidis_peaking(10000.0, 1.0, -12.0, 48000.0, qm)
    print(f"  Orfanidis ({qm:16s}): b={[round(v,7) for v in bo]} a={[round(v,7) for v in ao]} H_nyq={20*math.log10(g1):+.3f} dB")
