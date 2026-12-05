"""Step 33: Push DeEsser, Limiter TP=0, Limiter TP=1, and OS=1 to 0 ULP."""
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

print("=== 1. LIMITER TP=0: CHECK EXACT T_eff & EXACT 24-TAP HALF-SINE WEIGHTS ===")
# Check if T_eff(0 dB) = 0x3f7fffd9 depends on Lookahead (0.1..1.0 ms) or FastGainReleaseTime (0..20 ms)!
for la in [0.1, 0.25, 0.5, 1.0]:
    s = array.array("f", [0.0] * (512 * 2))
    for i in range(512): s[i*2+1] = 0.5
    s[100*2] = 2.0
    ov = [("ControlFreakLF", 14, 1), ("ControlFreakLF", 16, 0), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0),
          ("ControlFreakLF", 6, 0), ("ControlFreakLF", 3, 0.0), ("ControlFreakLF", 7, la)]
    o = oracle.run_box("ControlFreakLF", s, in_ch=2, block_size=512, overrides=ov)
    g_min = min(o[i*2+1]*2.0 for i in range(100, 180))
    print(f"  Lookahead={la:4.2f}ms ({round(la*48):2d} samp): g_min(T=0,pk=2) = {g_min:.10f} ({hex(f2u(g_min))}) rel={(g_min/0.5 - 1):+.3e}")

# Check exact onset of limiting around pk = 0.999995..1.000001 at T=0 dB!
for d in [-5, -4, -3, -2, -1, 0, 1]:
    pk = 1.0 + d * 1e-6
    s = array.array("f", [0.0] * (512 * 2))
    for i in range(512): s[i*2+1] = 0.5
    s[100*2] = pk
    ov = [("ControlFreakLF", 14, 1), ("ControlFreakLF", 16, 0), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0),
          ("ControlFreakLF", 6, 0), ("ControlFreakLF", 3, 0.0)]
    o = oracle.run_box("ControlFreakLF", s, in_ch=2, block_size=512, overrides=ov)
    g_min = min(o[i*2+1]*2.0 for i in range(100, 160))
    print(f"  T=0dB pk={pk:.7f}: g_min={g_min:.10f} ({hex(f2u(g_min))})")

# Check WHY T_eff = 0.9999976754! Test Threshold = -0.0001, 0.0, +0.0001 AND check 20*log10(0.9999976754) = -0.00002019 dB!
# Wait: check what 1.0 - 0.9999976754 = 2.32458e-6 is!
# WAIT A SECOND!! Check 10^(-0.00002 / 20) vs expf(-...) vs vDSP_conv sum!
# Test active cluster TP=0 with T_eff = f32(T_lin * 0.9999976754) and vDSP_conv!
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
chs_in = oracle.deinterleave(tone3, 4)
c_start, c_end = 95232, 103424
L_sl = chs_in[0][c_start:c_end]; R_sl = chs_in[1][c_start:c_end]
M = len(L_sl)
sl = oracle.interleave([L_sl, R_sl])
ov_tp0 = [("ControlFreakLF", 14, 1), ("ControlFreakLF", 16, 0), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 6, 0)]
r0 = oracle.run_box("ControlFreakLF", sl, in_ch=2, block_size=512, overrides=ov_tp0)

T_eff_lf = u2f(0x3f353bd4) # exact 2 * g_obs(T=-3, pk=2) = 0.7079441547!
w_hs = [math.sin(math.pi * (k + 1) / 25.0) for k in range(24)]
sw = sum(w_hs)
wf = array.array("f", [f32(v / sw) for v in w_hs])
g_inst = [f32(T_eff_lf / max(abs(L_sl[i]), abs(R_sl[i]))) if max(abs(L_sl[i]), abs(R_sl[i])) > T_eff_lf else 1.0 for i in range(M)]
g_hold = [min(g_inst[max(0, i - 73) : i + 1]) for i in range(M)]
g_in = array.array("f", [1.0]*23 + g_hold)
g_sm = array.array("f", [0.0]*M)
prim.mac_conv_vdsp(as_f32_ptr(g_in), len(g_in), as_f32_ptr(wf), 24, as_f32_ptr(g_sm), M)
pred0 = array.array("f", [0.0]*(M*2))
for i in range(24, M):
    # Skip Block 0/1 +1 ULP check first by comparing i >= 1024 (where active limiting occurs!)
    pred0[i*2] = f32(L_sl[i-24] * g_sm[i])
    pred0[i*2+1] = f32(R_sl[i-24] * g_sm[i])
print("  Active cluster TP=0 with T_eff + vDSP_conv (i>=1024):", oracle.fmt_cmp("tp0_act", oracle.compare_f32(r0[2048:], pred0[2048:])))

print("\n=== 2. INSPECT TP=1 ACTIVE CLUSTER RESIDUAL (WHY 5.58e-5?) ===")
ov_tp1 = [("ControlFreakLF", 14, 1), ("ControlFreakLF", 16, 0), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 6, 1)]
r1 = oracle.run_box("ControlFreakLF", sl, in_ch=2, block_size=512, overrides=ov_tp1)
# Print g_obs1 vs g_obs0 around the peak in the active cluster!
for i in range(1140, 1280):
    if abs(L_sl[i-24]) > 0.1:
        g0 = r0[i*2] / L_sl[i-24]
        g1 = r1[i*2] / L_sl[i-24]
        if abs(g0 - g1) > 1e-4 and i % 4 == 0:
            print(f"    i={i:4d}: L[i]={L_sl[i]:+.6f} g_tp0={g0:.7f} g_tp1={g1:.7f} diff={g1-g0:+.7f}")
# Check if TruePeak=1 peak_det on a SINGLE 100 Hz SINE (no intersample peak!) equals 1.08415 * A!
s_sin = array.array("f", [0.0] * (2048 * 2))
for i in range(2048):
    s_sin[i*2] = 2.0 * math.sin(2*math.pi*100.0*i/48000.0)
    s_sin[i*2+1] = 0.5
o_s1 = oracle.run_box("ControlFreakLF", s_sin, in_ch=2, block_size=512, overrides=ov_tp1)
g_s1 = min(o_s1[i*2+1]*2.0 for i in range(200, 1000))
print(f"  TP1 on 100Hz sine (amp=2.0): g_min={g_s1:.8f}, pk_det={T_eff_lf/g_s1:.8f}, ratio={T_eff_lf/(g_s1*2.0):.8f}")
# Check TruePeak=1 on 1000 Hz, 4000 Hz, 8000 Hz, 12000 Hz, 16000 Hz, 20000 Hz sines!
for f in [1000, 4000, 8000, 12000, 16000, 20000]:
    s_s = array.array("f", [0.0] * (2048 * 2))
    for i in range(2048):
        s_s[i*2] = 2.0 * math.sin(2*math.pi*f*i/48000.0)
        s_s[i*2+1] = 0.5
    o_s = oracle.run_box("ControlFreakLF", s_s, in_ch=2, block_size=512, overrides=ov_tp1)
    gs = min(o_s[i*2+1]*2.0 for i in range(200, 1000))
    print(f"  TP1 on {f:5d}Hz sine (amp=2.0): ratio={T_eff_lf/(gs*2.0):.8f}")

print("\n=== 3. DE-ESSER: EXACT 8-DIGIT COEFF RECOVERY VIA GAUSS-NEWTON ON system_sounds HF ===")
# Use sat_only_os0, de=12 on first 4096 frames of system_sounds HF!
# Parameterize b_boost = [b0, b1, b2] and a_boost = [1, a1, a2] with H(1)=1 -> b0+b1+b2 = 1+a1+a2 (only 4 free params: a1, a2, b1, b2!)
N_de = 4096
hf_de = oracle.interleave([chs_in[2][:N_de], chs_in[3][:N_de]])
ov_de = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 0), ("ControlFreakHF", 19, 12)]
ref_de = oracle.run_box("ControlFreakHF", hf_de, in_ch=2, block_size=512, overrides=ov_de)
xL = [chs_in[2][i] for i in range(N_de)]
yL_ref = [ref_de[i*2] for i in range(N_de)]
c1 = 1.0117267370223999; c3 = 0.1534217000

def eval_de_model(p):
    a1, a2, b1, b2 = p
    b0 = 1.0 + a1 + a2 - b1 - b2
    # H_pre = a_boost / b_boost = [1/b0, a1/b0, a2/b0] / [1, b1/b0, b2/b0]
    # H_post = b_boost / a_boost = [b0, b1, b2] / [1, a1, a2]
    pb0, pb1, pb2, pa1, pa2 = 1.0/b0, a1/b0, a2/b0, b1/b0, b2/b0
    s1 = s2 = 0.0; u = [0.0]*N_de
    for i, xi in enumerate(xL):
        yi = pb0*xi + s1; s1 = pb1*xi - pa1*yi + s2; s2 = pb2*xi - pa2*yi; u[i] = yi
    w = [c1*v - c3*v**3 for v in u]
    s1 = s2 = 0.0; out = [0.0]*N_de
    for i, xi in enumerate(w):
        yi = b0*xi + s1; s1 = b1*xi - a1*yi + s2; s2 = b2*xi - a2*yi; out[i] = yi
    return out

# Initialize from our Step 31 fit: a_boost=[1, -0.4406, 0.2701], b_boost=[2.5795, -1.5725, -0.1775]
p = [-0.4400622, 0.2700908, -1.5725303, -0.1774745]
for it in range(10):
    y0 = eval_de_model(p)
    res = [y0[i] - yL_ref[i] for i in range(N_de)]
    rms = math.sqrt(sum(r*r for r in res) / N_de)
    if it == 0 or it == 9 or rms < 1e-10:
        print(f"  GN iter {it}: rms={rms:.3e}, p={[round(v, 8) for v in p]}")
    # Compute Jacobian (4 cols)
    eps = 1e-6
    J = []
    for j in range(4):
        p2 = list(p); p2[j] += eps
        y1 = eval_de_model(p2)
        J.append([(y1[i] - y0[i]) / eps for i in range(N_de)])
    ATA = [[sum(J[r][i]*J[c][i] for i in range(N_de)) for c in range(4)] for r in range(4)]
    ATr = [-sum(J[r][i]*res[i] for i in range(N_de)) for r in range(4)]
    # Solve 4x4
    M4 = [ATA[r] + [ATr[r]] for r in range(4)]
    for col in range(4):
        piv = max(range(col, 4), key=lambda r: abs(M4[r][col]))
        M4[col], M4[piv] = M4[piv], M4[col]
        pv = M4[col][col]
        for j in range(col, 5): M4[col][j] /= pv
        for r in range(4):
            if r != col:
                fac = M4[r][col]
                for j in range(col, 5): M4[r][j] -= fac * M4[col][j]
    step = [M4[r][4] for r in range(4)]
    p = [p[j] + step[j] for j in range(4)]
    if max(abs(s) for s in step) < 1e-9:
        print(f"  GN converged at iter {it+1}: rms={rms:.3e}")
        break

a1, a2, b1, b2 = p
b0 = 1.0 + a1 + a2 - b1 - b2
G_b = 10.0 ** (12.0 / 20.0)
print(f"  EXACT a_boost = [1.0, {a1:+.10f}, {a2:+.10f}]")
print(f"  EXACT b_boost = [{b0:+.10f}, {b1:+.10f}, {b2:+.10f}]")
bp = [(b0 - 1.0)/(G_b - 1.0), (b1 - a1)/(G_b - 1.0), (b2 - a2)/(G_b - 1.0)]
print(f"  EXACT bp_num  = [{bp[0]:+.10f}, {bp[1]:+.10f}, {bp[2]:+.10f}]")
print(f"  EXACT b_pre   = [{1/b0:+.10f}, {a1/b0:+.10f}, {a2/b0:+.10f}]")
print(f"  EXACT a_pre   = [1.0, {b1/b0:+.10f}, {b2/b0:+.10f}]")
# Compare to Vicanek exact poles!
w0 = 2.0 * math.pi * 10000.0 / 48000.0
r_v = math.exp(-0.5 * w0)
print(f"  Vicanek poles: a1={-2*r_v*math.cos(w0*math.sqrt(0.75)):+.10f}, a2={r_v*r_v:+.10f}")
# Check |H_boost(f)| at f=10000 Hz and f=24000 Hz!
for f in [0, 10000, 24000]:
    z = cmath.exp(-1j * 2 * math.pi * f / 48000.0)
    H = (b0 + b1*z + b2*z*z) / (1 + a1*z + a2*z*z)
    print(f"  |H_boost({f:5d} Hz)| = {20*math.log10(abs(H)):+.6f} dB")
