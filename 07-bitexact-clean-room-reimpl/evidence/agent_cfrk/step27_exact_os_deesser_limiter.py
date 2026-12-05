"""Step 27: (1) Exact Newton solve of OS=1 49-tap 2x FIR g[0..24], (2) Exact biquad fit of DeEsser H_pre(z),
(3) Deep Limiter forensics (TruePeak=1, slow release, Block 0/1 +1 ULP)."""
import array
import cmath
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]

print("=== 1. EXACT NEWTON SOLVE FOR OS=1 AND OS=2 49-TAP 2x FIR g[0..24] ===")
imp = array.array("f", [0.0] * (512 * 2)); imp[100*2] = 1.0
for os_m, fc in [(1, 18.0/48.0), (2, 17.0/48.0)]:
    ov = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, os_m), ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 0)]
    oid = oracle.run_box("ControlFreakHF", imp, in_ch=2, block_size=512, overrides=ov)
    h_obs = [oid[i*2] for i in range(100, 149)]
    # Symmetric g[0..48] parameterized by u[0..24] where g[24+d] = g[24-d] = u[d]
    # Initialize u via Kaiser(M=25, beta=10.8)
    def bessel_i0(x):
        s = 1.0; t = 1.0
        for k in range(1, 35): t *= (0.5*x/k)**2; s += t
        return s
    i0b = bessel_i0(10.8)
    u = [fc * (1.0 if d==0 else math.sin(math.pi*fc*d)/(math.pi*fc*d)) * bessel_i0(10.8*math.sqrt(max(0.0, 1-(d/25.0)**2)))/i0b for d in range(25)]
    su = u[0] + 2*sum(u[1:])
    u = [v/su for v in u]
    # Newton iterations to match 2*(g*g)[2k] == h_obs[k] for k=0..24
    def eval_f(u):
        g = [u[abs(i - 24)] for i in range(49)]
        res = []
        for k in range(25):
            m = 2 * k
            acc = sum(g[j] * g[m - j] for j in range(49) if 0 <= m - j < 49)
            res.append(2.0 * acc - h_obs[k])
        return res
    for it in range(12):
        f0 = eval_f(u)
        if max(abs(v) for v in f0) < 1e-13:
            break
        # Finite-diff Jacobian 25x25
        J = [[0.0]*25 for _ in range(25)]
        eps = 1e-7
        for j in range(25):
            u2 = list(u); u2[j] += eps
            f1 = eval_f(u2)
            for i in range(25):
                J[i][j] = (f1[i] - f0[i]) / eps
        # Gaussian elimination
        A = [J[i] + [-f0[i]] for i in range(25)]
        for col in range(25):
            piv = max(range(col, 25), key=lambda r: abs(A[r][col]))
            A[col], A[piv] = A[piv], A[col]
            pv = A[col][col]
            for j in range(col, 26): A[col][j] /= pv
            for r in range(25):
                if r != col:
                    fac = A[r][col]
                    for j in range(col, 26): A[r][j] -= fac * A[col][j]
        for j in range(25): u[j] += A[j][25]
    max_res = max(abs(v) for v in eval_f(u))
    print(f"  os_mode={os_m} (fc={fc:.6f}): Newton residual = {max_res:.3e}, sum(g) = {u[0]+2*sum(u[1:]):.10f}")
    # Print w[d] = u[d] / (fc * sinc(fc*d)) normalized by w[0]
    w = []
    for d in range(25):
        sv = 1.0 if d == 0 else math.sin(math.pi * fc * d) / (math.pi * fc * d)
        w.append(u[d] / (fc * sv) if abs(sv) > 1e-6 else float("nan"))
    if os_m == 1:
        g_os1 = [u[abs(i - 24)] for i in range(49)]
        print(f"    os1 u[8]={u[8]:+.3e} u[16]={u[16]:+.3e} u[24]={u[24]:+.3e}")
    print("    w[d]/w[0] for d = 0,1,2,4,6,10,12,14,18,20,22,23,24:")
    for d in [0, 1, 2, 4, 6, 10, 12, 14, 18, 20, 22, 23, 24]:
        if not math.isnan(w[d]):
            print(f"      d={d:2d}: w={w[d]/w[0]:.10f}  u={u[d]:+.10f}")

# Test g_os1 on system_sounds ControlFreakHF (sat_only_keep_os, de=0, lim=0)!!
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
chs_in = oracle.deinterleave(tone3, 4)
N_ss = 4096
hf_sub = oracle.interleave([chs_in[2][:N_ss], chs_in[3][:N_ss]])
ov_hf_os = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 1), ("ControlFreakHF", 19, 0)]
ref_hf_os = oracle.run_box("ControlFreakHF", hf_sub, in_ch=2, block_size=512, overrides=ov_hf_os)
# Run 2x upsample (2*g_os1) -> cubic (c1, c3_max) -> 2x downsample (g_os1)
c1 = 1.0117267370223999; c3 = 0.1534217000
pred_hf = array.array("f", [0.0] * (N_ss * 2))
for ch in range(2):
    x = [chs_in[2 + ch][i] for i in range(N_ss)]
    # 2x zero-stuffed length 2*N_ss
    x2 = [0.0] * (2 * N_ss)
    for i in range(N_ss): x2[2*i] = 2.0 * x[i]
    # Causal conv with g_os1 (49 taps)
    u2 = [0.0] * (2 * N_ss)
    for m in range(2 * N_ss):
        acc = 0.0
        for k in range(49):
            if m - k >= 0: acc += x2[m - k] * g_os1[k]
        u2[m] = acc
    # Saturate (wait: check if detector triggered on hf_sub? No, hf_sub is 10kHz+ tweeter signal!)
    w2 = [c1 * v - c3 * v**3 for v in u2]
    # Causal conv with g_os1 & decimate by 2
    for i in range(N_ss):
        m = 2 * i
        acc = 0.0
        for k in range(49):
            if m - k >= 0: acc += w2[m - k] * g_os1[k]
        pred_hf[i*2 + ch] = f32(acc)
print("  Test Newton g_os1 on system_sounds HF (sat_only_os1, de=0):", oracle.fmt_cmp("hf_os1", oracle.compare_f32(ref_hf_os, pred_hf)))

print("\n=== 2. EXACT DE-ESSER BIQUAD FIT (f0=10000, Q=1, strength=12) ===")
# Fit biquad H(z) = (b0 + b1*z^-1 + b2*z^-2) / (1 + a1*z^-1 + a2*z^-2) with H(1)=1 to 13 measured frequencies!
# Wait: first check exact high-precision |H_pre(f)| using A=0.03 (tiny O(A^4) error) at 12 frequencies!
def measure_hpre_db(f, f0=10000.0, Q=1.0, strength=12.0):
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
    g_lo = run_a(0.001); g_hi = run_a(0.04)
    drop = 1.0 - g_hi / g_lo
    hpre2 = drop / (0.75 * (c3 / c1) * (0.04**2 - 0.001**2))
    return hpre2

# Test exact Vicanek (2016) & Orfanidis (1997) & 1st-order & AudioDSP peaking formulas!
freqs_fit = [1000, 2000, 4000, 6000, 8000, 10000, 12000, 15000, 18000, 20000, 22000, 23500]
h2_obs = [measure_hpre_db(f) for f in freqs_fit]
for f, h2 in zip(freqs_fit, h2_obs):
    print(f"  f={f:5d} Hz: |H_pre| = {10*math.log10(h2):+8.4f} dB (|H|^2 = {h2:.6f})")

# Fit |B(e^-jw)|^2 / |A(e^-jw)|^2 = (B0 + B1*c + B2*c^2) / (A0 + A1*c + A2*c^2) where c = cos(w)!
# Wait: |b0 + b1*z^-1 + b2*z^-2|^2 = (b0^2+b1^2+b2^2) + 2*(b0*b1+b1*b2)*cos(w) + 2*b0*b2*cos(2w)
# Linearize: B0 + B1*cos(w) + B2*cos(2w) - h2*(A0 + A1*cos(w) + A2*cos(2w)) = 0 with H(1)=1 -> B0+B1+B2 = A0+A1+A2, normalize A0=1!
# Solve via least squares!
rows = []
rhs = []
for f, h2 in zip(freqs_fit, h2_obs):
    w = 2 * math.pi * f / 48000.0
    c1w = math.cos(w) - 1.0
    c2w = math.cos(2 * w) - 1.0
    # Using B0 = 1 + A1 + A2 - B1 - B2 -> B0 + B1*cos + B2*cos2 = (1+A1+A2) + B1*(cos-1) + B2*(cos2-1)
    # Wait: normalize A0 + A1 + A2 = 1 -> A(1)^2 = 1, B(1)^2 = 1!
    # Then Num = 1 + B1*c1w + B2*c2w, Den = 1 + A1*c1w + A2*c2w -> B1*c1w + B2*c2w - h2*A1*c1w - h2*A2*c2w = h2 - 1!
    rows.append([c1w, c2w, -h2*c1w, -h2*c2w])
    rhs.append(h2 - 1.0)
# Normal equations 4x4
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
B0 = 1.0 - B1 - B2
A0 = 1.0 - A1 - A2
print(f"  Rational |H|^2 fit: B=[{B0:.6f}, {B1:.6f}, {B2:.6f}], A=[{A0:.6f}, {A1:.6f}, {A2:.6f}]")
max_fit_db = 0.0
for f, h2 in zip(freqs_fit, h2_obs):
    w = 2 * math.pi * f / 48000.0
    p = (B0 + B1*math.cos(w) + B2*math.cos(2*w)) / (A0 + A1*math.cos(w) + A2*math.cos(2*w))
    err = abs(10*math.log10(p) - 10*math.log10(h2))
    max_fit_db = max(max_fit_db, err)
print(f"  Rational |H|^2 fit max error = {max_fit_db:.5f} dB")
# Factor B0 + B1*cos(w) + B2*cos(2w) -> minimum-phase (b0, b1, b2) and (a0, a1, a2)!
def factor_quad_trig(C0, C1, C2):
    # C0 + C1*(z+z^-1)/2 + C2*(z^2+z^-2)/2 = 0 -> (C2/2)*z^4 + (C1/2)*z^3 + C0*z^2 + (C1/2)*z + (C2/2) = 0
    # Let u = z + 1/z: (C2/2)*(u^2 - 2) + (C1/2)*u + C0 = 0 -> C2*u^2 + C1*u + 2*(C0 - C2) = 0
    disc = C1*C1 - 8*C2*(C0 - C2)
    u1 = (-C1 + cmath.sqrt(disc)) / (2*C2)
    u2 = (-C1 - cmath.sqrt(disc)) / (2*C2)
    roots = []
    for u in [u1, u2]:
        d2 = cmath.sqrt(u*u - 4)
        r1 = (u + d2) / 2; r2 = (u - d2) / 2
        roots.append(r1 if abs(r1) <= 1.0001 else r2)
    # poly (z - r1)(z - r2) = z^2 - (r1+r2)z + r1*r2
    p0 = 1.0; p1 = -(roots[0] + roots[1]).real; p2 = (roots[0] * roots[1]).real
    # Scale so (p0 + p1 + p2) = 1.0
    s = p0 + p1 + p2
    return [p0/s, p1/s, p2/s], roots
b_fit, z_roots = factor_quad_trig(B0, B1, B2)
a_fit, p_roots = factor_quad_trig(A0, A1, A2)
# Normalize so a_fit[0] = 1
sc = a_fit[0]
b_fit = [v/sc for v in b_fit]; a_fit = [v/sc for v in a_fit]
print(f"  Recovered b = {[round(v, 7) for v in b_fit]}")
print(f"  Recovered a = {[round(v, 7) for v in a_fit]}")
print(f"  Zeros: {z_roots}")
print(f"  Poles: {p_roots}")

print("\n=== 3. LIMITER TRUE-PEAK=1 & BLOCK 0/1 +1 ULP FORENSICS ===")
# Probe TruePeak=1 with DC=2.0 vs impulse=2.0 vs [2.0, 2.0] vs [2.0, -2.0]!
for name, fn in [
    ("DC = 2.0 (t>=100)", lambda i: 2.0 if i >= 100 else 0.0),
    ("impulse [2.0] @100", lambda i: 2.0 if i == 100 else 0.0),
    ("pair [2.0, 2.0] @100,101", lambda i: 2.0 if i in (100, 101) else 0.0),
    ("alt [2.0, -2.0] @100,101", lambda i: 2.0 if i == 100 else (-2.0 if i == 101 else 0.0)),
    ("4-pulse [2,2,-2,-2]", lambda i: 2.0 if i in (100,101) else (-2.0 if i in (102,103) else 0.0)),
]:
    s = array.array("f", [0.0] * (512 * 2))
    for i in range(512):
        s[i*2] = fn(i); s[i*2+1] = 0.01
    ov0 = [("ControlFreakLF", 14, 1), ("ControlFreakLF", 16, 0), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 6, 0)]
    ov1 = [("ControlFreakLF", 14, 1), ("ControlFreakLF", 16, 0), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 6, 1)]
    o0 = oracle.run_box("ControlFreakLF", s, in_ch=2, block_size=512, overrides=ov0)
    o1 = oracle.run_box("ControlFreakLF", s, in_ch=2, block_size=512, overrides=ov1)
    g0_min = min(o0[i*2+1]/0.01 for i in range(100, 200))
    g1_min = min(o1[i*2+1]/0.01 for i in range(100, 200))
    pk0 = (10**(-3/20)) / g0_min
    pk1 = (10**(-3/20)) / g1_min
    print(f"  {name:26s}: TP0 peak_det={pk0:.7f} (g={g0_min:.7f}) | TP1 peak_det={pk1:.7f} (g={g1_min:.7f}) ratio={pk1/pk0:.7f}")
