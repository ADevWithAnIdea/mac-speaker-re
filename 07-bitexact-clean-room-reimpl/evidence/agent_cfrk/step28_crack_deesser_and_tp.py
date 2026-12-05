"""Step 28: (1) Recover exact DeEsser biquad (dropping 12kHz fs/4 alias), (2) Measure exact TruePeak filter taps,
(3) Check exact Limiter gain formula & Block 0/1 +1 ULP on system_sounds."""
import array
import cmath
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

print("=== 1. EXACT DE-ESSER BIQUAD RECOVERY (EXCLUDING fs/4=12kHz ALIAS!) ===")
c1 = 1.0117267370223999; c3 = 0.1534217000
def measure_hpre2(f, f0=10000.0, Q=1.0, strength=12.0):
    M = 512
    def run_a(A):
        s = array.array("f", [0.0] * (M * 2))
        for i in range(M):
            v = A * math.cos(2 * math.pi * f * i / 48000.0)
            s[i*2] = v; s[i*2+1] = v
        ov = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 0),
              ("ControlFreakHF", 18, f0), ("ControlFreakHF", 19, strength), ("ControlFreakHF", 20, Q),
              ("ControlFreakHF", 10, 1), ("ControlFreakHF", 17, 20.0)]
        o = oracle.run_box("ControlFreakHF", s, in_ch=2, block_size=512, overrides=ov)
        re = im = 0.0
        for i in range(256, 512):
            w = 0.5 * (1.0 - math.cos(2*math.pi*(i-256)/256.0))
            ang = 2 * math.pi * f * i / 48000.0
            re += w * o[i*2] * math.cos(ang); im -= w * o[i*2] * math.sin(ang)
        return math.hypot(re, im) / A
    g_lo = run_a(0.001); g_hi = run_a(0.025)
    drop = 1.0 - g_hi / g_lo
    return drop / (0.75 * (c3 / c1) * (0.025**2 - 0.001**2))

# Pick clean frequencies avoiding fs/4 = 12kHz and fs/2 = 24kHz
freqs_fit = [1000, 2000, 4000, 6000, 8000, 10000, 14000, 16000, 18000, 20000, 22000, 23500]
h2_obs = [measure_hpre2(f) for f in freqs_fit]

# Fit |B(z)/A(z)|^2 with H(1)=1
rows = []; rhs = []
for f, h2 in zip(freqs_fit, h2_obs):
    w = 2 * math.pi * f / 48000.0
    c1w = math.cos(w) - 1.0; c2w = math.cos(2 * w) - 1.0
    rows.append([c1w, c2w, -h2*c1w, -h2*c2w])
    rhs.append(h2 - 1.0)
ATA = [[sum(rows[k][i]*rows[k][j] for k in range(len(rows))) for j in range(4)] for i in range(4)]
ATb = [sum(rows[k][i]*rhs[k] for k in range(len(rows))) for i in range(4)]
M4 = [ATA[i] + [ATb[i]] for i in range(4)]
for col in range(4):
    piv = max(range(col, 4), key=lambda r: abs(M4[r][col]))
    M4[col], M4[piv] = M4[piv], M4[col]
    pv = M4[col][col]
    for j in range(col, 5): M4[col][j] /= pv
    for r in range(4):
        if r != col:
            fac = M4[r][col]
            for j in range(col, 5): M4[r][j] -= fac * M4[col][j]
B1, B2, A1, A2 = [M4[i][4] for i in range(4)]
B0 = 1.0 - B1 - B2; A0 = 1.0 - A1 - A2
max_err = 0.0
for f, h2 in zip(freqs_fit, h2_obs):
    w = 2 * math.pi * f / 48000.0
    p = (B0 + B1*math.cos(w) + B2*math.cos(2*w)) / (A0 + A1*math.cos(w) + A2*math.cos(2*w))
    err = abs(10*math.log10(p) - 10*math.log10(h2))
    max_err = max(max_err, err)
print(f"  Clean rational |H|^2 fit max_err = {max_err:.5f} dB!!")

def factor_quad_trig(C0, C1, C2):
    disc = C1*C1 - 8*C2*(C0 - C2)
    u1 = (-C1 + cmath.sqrt(disc)) / (2*C2)
    u2 = (-C1 - cmath.sqrt(disc)) / (2*C2)
    roots = []
    for u in [u1, u2]:
        d2 = cmath.sqrt(u*u - 4)
        r1 = (u + d2) / 2; r2 = (u - d2) / 2
        roots.append(r1 if abs(r1) <= 1.0001 else r2)
    p0 = 1.0; p1 = -(roots[0] + roots[1]).real; p2 = (roots[0] * roots[1]).real
    s = p0 + p1 + p2
    return [p0/s, p1/s, p2/s], roots

b_fit, z_roots = factor_quad_trig(B0, B1, B2)
a_fit, p_roots = factor_quad_trig(A0, A1, A2)
sc = a_fit[0]
b_fit = [v/sc for v in b_fit]; a_fit = [v/sc for v in a_fit]
print(f"  b_fit = {[round(v, 8) for v in b_fit]}")
print(f"  a_fit = {[round(v, 8) for v in a_fit]}")
print(f"  Zeros: {[complex(round(r.real,7), round(r.imag,7)) for r in z_roots]}")
print(f"  Poles: {[complex(round(r.real,7), round(r.imag,7)) for r in p_roots]}")
# Check Vicanek (2016) exact matched peaking EQ formula!
# In Vicanek (2016) "Matched Second Order Digital Filters", Section 5 (Peaking EQ):
#   w0 = 2*pi*f0/fs, G = 10^(gain_db/20) [linear gain at f0, here G = 10^(-12/20) = 0.2511886]
#   q_den = Q * sqrt(G) [or Q / G for constant-Q!]
# Let's check BOTH Vicanek (2016) and Orfanidis (1997) and bilinear inv_bilin of b_fit, a_fit!
def inv_bilin(c0, c1, c2, fs=48000.0):
    K = 2.0 * fs
    p2 = c0 - c1 + c2
    p1 = 2.0 * K * (c0 - c2)
    p0 = K * K * (c0 + c1 + c2)
    w = math.sqrt(p0 / p2)
    Q = w / (p1 / p2)
    return w / (2.0 * math.pi), Q
print(f"  inv_bilin(b): {inv_bilin(*b_fit)}, inv_bilin(a): {inv_bilin(*a_fit)}")
# Also check exact Orfanidis (1997) peaking EQ!
# Orfanidis matches G0=1 at DC, G at f0, G_B at bandwidth, AND G_N = analog |H(fs/2)| at Nyquist!
G_lin = 10.0 ** (-12.0 / 20.0) # 0.2511886
w0 = 2.0 * math.pi * 10000.0 / 48000.0
# Check |H_fit(Nyquist)| = (b0 - b1 + b2) / (1 - a1 + a2):
H_nyq_fit = (b_fit[0] - b_fit[1] + b_fit[2]) / (1.0 - a_fit[1] + a_fit[2])
print(f"  H_fit(Nyquist) = {H_nyq_fit:.6f} ({20*math.log10(abs(H_nyq_fit)):+.4f} dB)")
# Check exact Vicanek matched peaking with G = 10^(-12/20) and V = 1/G:
# Wait: look at b_fit and a_fit poles/zeros first!
# Compare |H_pre(f)| against b_fit, a_fit on system_sounds HF (sat_only_os0, de=12)!!
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
chs_in = oracle.deinterleave(tone3, 4)
N_ss = 8192
hf_sub = oracle.interleave([chs_in[2][:N_ss], chs_in[3][:N_ss]])
ov_de0 = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 0), ("ControlFreakHF", 19, 12)]
ref_de = oracle.run_box("ControlFreakHF", hf_sub, in_ch=2, block_size=512, overrides=ov_de0)

def run_bq(b, a, x):
    b0, b1, b2 = b; _, a1, a2 = a
    s1 = s2 = 0.0; out = [0.0]*len(x)
    for i, xi in enumerate(x):
        yi = b0*xi + s1; s1 = b1*xi - a1*yi + s2; s2 = b2*xi - a2*yi; out[i] = yi
    return out

# Inverse of b_fit/a_fit is a_fit/b_fit!
b_inv = [v / b_fit[0] for v in a_fit]
a_inv = [v / b_fit[0] for v in b_fit]
pred_de = array.array("f", [0.0] * (N_ss * 2))
for ch in range(2):
    x = [chs_in[2 + ch][i] for i in range(N_ss)]
    u = run_bq(b_fit, a_fit, x)
    w = [c1 * v - c3 * v**3 for v in u]
    y = run_bq(b_inv, a_inv, w)
    for i in range(N_ss):
        pred_de[i*2 + ch] = f32(y[i])
print("  Test recovered DeEsser biquad on system_sounds HF (sat_only_os0, de=12):", oracle.fmt_cmp("de12", oracle.compare_f32(ref_de, pred_de)))

print("\n=== 2. TRUE-PEAK DETECTOR FORENSICS (STEADY DC + IMPULSE PERTURBATION) ===")
# (a) Steady DC=2.0 from t=0..511: check g at t=300!
s_dc = array.array("f", [0.0] * (512 * 2))
for i in range(512): s_dc[i*2] = 2.0; s_dc[i*2+1] = 0.01
ov_tp1 = [("ControlFreakLF", 14, 1), ("ControlFreakLF", 16, 0), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 6, 1)]
o_dc = oracle.run_box("ControlFreakLF", s_dc, in_ch=2, block_size=512, overrides=ov_tp1)
print(f"  TP1 DC=2.0 from t=0: g[100]={o_dc[100*2+1]/0.01:.8f} g[300]={o_dc[300*2+1]/0.01:.8f} (TP0=0.35397208)")
print(f"  TP1 DC=2.0 peak_det at t=300 = {(10**(-3/20))/(o_dc[300*2+1]/0.01):.8f}")

# (b) Perturbation probe: x[100] = 2.0, x[100 + k] = +/- 0.05 -> measure h_tp[m_pk - k] directly!
print("  Perturbation probe h_tp relative to peak of impulse at t=100 (k = -8..+8):")
T_lin = 10.0 ** (-3.0 / 20.0)
for k in range(-8, 9):
    if k == 0:
        continue
    pks = []
    for sign in [+1.0, -1.0]:
        s = array.array("f", [0.0] * (512 * 2))
        for i in range(512): s[i*2+1] = 0.01
        s[100 * 2] = 2.0
        s[(100 + k) * 2] = sign * 0.05
        o = oracle.run_box("ControlFreakLF", s, in_ch=2, block_size=512, overrides=ov_tp1)
        gmin = min(o[i*2+1]/0.01 for i in range(100, 160))
        pks.append(T_lin / gmin)
    tap = (pks[0] - pks[1]) / (2.0 * 0.05)
    print(f"    k={k:+3d}: pk+={pks[0]:.7f} pk-={pks[1]:.7f} -> h_tp_tap={tap:+.7f}")

print("\n=== 3. TEST LIMITER (TP=0 AND TP=1) ON system_sounds LF & HF ===")
# First check TP=0 with our exact half-sine 24-tap FIR + 72-sample sliding min!
lf_sub = oracle.interleave([chs_in[0][:16384], chs_in[1][:16384]])
ov_lim_tp0 = [("ControlFreakLF", 14, 1), ("ControlFreakLF", 16, 0), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 6, 0)]
ov_lim_tp1 = [("ControlFreakLF", 14, 1), ("ControlFreakLF", 16, 0), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 6, 1)]
ref_lim0 = oracle.run_box("ControlFreakLF", lf_sub, in_ch=2, block_size=512, overrides=ov_lim_tp0)
ref_lim1 = oracle.run_box("ControlFreakLF", lf_sub, in_ch=2, block_size=512, overrides=ov_lim_tp1)
print("  system_sounds LF lim_only TP=0 vs TP=1:", oracle.fmt_cmp("tp0vtp1", oracle.compare_f32(ref_lim0, ref_lim1)))

# Simulate TP=0 limiter: 24-sample delay, sliding min of length 72 (or 73?) of min(1, T/max(|L|,|R|)), convolved with 24-tap half-sine!
w_hs = [math.sin(math.pi * (k + 1) / 25.0) for k in range(24)]
sw = sum(w_hs)
w_hs = [v / sw for v in w_hs]
# Compute g_inst[i] = min(1.0, T_lin / max(|L[i]|, |R[i]|))
g_inst = [1.0] * 16384
for i in range(16384):
    pk = max(abs(chs_in[0][i]), abs(chs_in[1][i]))
    if pk > T_lin:
        g_inst[i] = T_lin / pk
for hold_len in [72, 73, 74]:
    # Sliding min over [i - hold_len + 1 .. i]
    g_hold = [1.0] * 16384
    for i in range(16384):
        lo = max(0, i - hold_len + 1)
        g_hold[i] = min(g_inst[lo : i + 1])
    # Convolve g_hold with w_hs (initialized with 1.0 before t=0!)
    g_sm = [1.0] * 16384
    for i in range(16384):
        acc = 0.0
        for k in range(24):
            val = g_hold[i - k] if i - k >= 0 else 1.0
            acc += w_hs[k] * val
        g_sm[i] = acc
    pred_lim0 = array.array("f", [0.0] * (16384 * 2))
    for i in range(24, 16384):
        pred_lim0[i*2] = f32(chs_in[0][i - 24] * g_sm[i])
        pred_lim0[i*2 + 1] = f32(chs_in[1][i - 24] * g_sm[i])
    print(f"  TP=0 model hold_len={hold_len}: {oracle.fmt_cmp('', oracle.compare_f32(ref_lim0, pred_lim0))}")
