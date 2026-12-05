"""Step 36: Extract exact full-precision tables for TruePeak 48-tap, OS=1 49-tap, Limiter 24-tap half-sine, and DeEsser."""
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

print("=== 1. FULL-PRECISION 24 SYMMETRIC TAPS OF 48-TAP 4x TRUE-PEAK FILTER ===")
# Use a=100, b=20, eps=5.0 for Phase 1/8 (well inside slope=0.14865 linear region b in [0,50]!)
# Use a=100, b=85, eps=5.0 for Phase 3/8 (well inside slope=0.50343 linear region b in [70,100]!)
def extract_phase_exact(a, b, eps=5.0):
    taps = {}
    for k in range(-5, 7):
        pks = []
        for sign in [+1.0, -1.0]:
            s = array.array("f", [0.0] * (512 * 2))
            for i in range(512): s[i*2+1] = 0.5
            s[100*2] = a; s[101*2] = b
            s[(100 + k)*2] += sign * eps
            o = oracle.run_box("ControlFreakLF", s, in_ch=2, block_size=512, overrides=ov_tp1)
            gmin = min(o[i*2+1]*2.0 for i in range(100, 160))
            pks.append(T_eff_lf / gmin)
        taps[k] = (pks[0] - pks[1]) / (2.0 * eps)
    return taps

d18 = extract_phase_exact(100.0, 20.0, eps=5.0)
d38 = extract_phase_exact(100.0, 85.0, eps=5.0)
print(f"  sum(d18) = {sum(d18.values()):.10f} (obs DC = 1.08414817, diff = {sum(d18.values()) - 1.08414817:+.3e})")
print(f"  sum(d38) = {sum(d38.values()):.10f}")
print("  d18 (k=-5..+6):", [round(d18[k], 9) for k in range(-5, 7)])
print("  d38 (k=-5..+6):", [round(d38[k], 9) for k in range(-5, 7)])

# Verify on system_sounds active cluster!
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
chs_in = oracle.deinterleave(tone3, 4)
c_start, c_end = 95232, 103424
L_sl = chs_in[0][c_start:c_end]; R_sl = chs_in[1][c_start:c_end]
M = len(L_sl)
sl = oracle.interleave([L_sl, R_sl])
r1 = oracle.run_box("ControlFreakLF", sl, in_ch=2, block_size=512, overrides=ov_tp1)

h_phases = [
    [f32(d18[6 - m]) for m in range(12)],
    [f32(d38[6 - m]) for m in range(12)],
    [f32(d38[m - 5]) for m in range(12)],
    [f32(d18[m - 5]) for m in range(12)],
]
w_hs = [math.sin(math.pi * (k + 1) / 25.0) for k in range(24)]
sw = sum(w_hs); w_hs = [v / sw for v in w_hs]
g_inst = [1.0] * M
for i in range(M):
    pk = 0.0
    for ch_arr in (L_sl, R_sl):
        for hp in h_phases:
            acc = 0.0
            for m in range(12):
                idx = i - m
                if 0 <= idx < M: acc += hp[m] * ch_arr[idx]
            if abs(acc) > pk: pk = abs(acc)
    if pk > T_eff_lf:
        g_inst[i] = T_eff_lf / pk
g_hold = [min(g_inst[max(0, i - 73) : i + 1]) for i in range(M)]
g_sm = [sum(w_hs[k] * (g_hold[i - k] if i - k >= 0 else 1.0) for k in range(24)) for i in range(M)]
pred1 = array.array("f", [0.0] * (M * 2))
for i in range(24, M):
    pred1[i*2] = f32(L_sl[i - 24] * g_sm[i])
    pred1[i*2 + 1] = f32(R_sl[i - 24] * g_sm[i])
print("  Exact 48-tap TP1 active cluster (i>=1024):", oracle.fmt_cmp("tp1_exact", oracle.compare_f32(r1[2048:], pred1[2048:])))

print("\n=== 2. CHECK EXACT w_hs NORMALIZATION FOR vDSP_conv (+1 ULP PERIOD-16 PATTERN!) ===")
# We know Block 0/1 has RLE [(1, 4), (0, 4), (1, 12), (0, 4), ...] for Block 1!
# Test slight variations of how w_hs[0..23] is generated in f32!
for label, wf_list in [
    ("sin(pi*(k+1)/25) f64, sum f32, div f32",
     (lambda: (lambda w: [f32(f32(v) / f32(sum(f32(x) for x in w))) for v in w])([math.sin(math.pi*(k+1)/25.0) for k in range(24)]))()),
    ("sinf(pi*(k+1)/25) f32, sum f32, mul inv",
     (lambda: (lambda w: (lambda inv: [f32(v * inv) for v in w])(f32(1.0 / f32(sum(w)))))([libm.sinf(f32(math.pi*(k+1)/25.0)) for k in range(24)]))()),
    ("sin(pi*(k+1)/25) f64, mul f32(1/sum_f64)",
     (lambda: (lambda w: (lambda inv: [f32(f32(v) * inv) for v in w])(f32(1.0 / sum(w))))([math.sin(math.pi*(k+1)/25.0) for k in range(24)]))()),
    ("sin(pi*(k+1)/25) f64, vDSP_vsdiv",
     (lambda: (lambda w: (lambda s: [f32(v / s) for v in w])(f32(sum(w))))([f32(math.sin(math.pi*(k+1)/25.0)) for k in range(24)]))()),
    ("sin(pi*(k+1)/25) f32 sum_acc",
     (lambda: (lambda w: (lambda s: [f32(v / s) for v in w])( (lambda a: [a := f32(a + x) for x in w][-1])(0.0) ))([f32(math.sin(math.pi*(k+1)/25.0)) for k in range(24)]))()),
]:
    wf = array.array("f", wf_list)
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
    print(f"  {label:42s}: sum={sum(wf):.10f} RLE[:6]={rle[:6]}")

print("\n=== 3. CONSTRAINED EXACT 49-TAP 2x OVERSAMPLING FIR g_os1 ===")
# Solve for symmetric g_os1[0..48] (25 vars u[0..24]) minimizing:
#   sum_k (2*(g*g)[2k] - h_id[k])^2 + lambda * sum_{w in [0.55pi..pi]} |G(w)|^2
# using regularized Gauss-Newton!
imp = array.array("f", [0.0] * (512 * 2)); imp[100*2] = 1.0
ov_id = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 1), ("ControlFreakHF", 19, 0), ("ControlFreakHF", 10, 0)]
oid = oracle.run_box("ControlFreakHF", imp, in_ch=2, block_size=512, overrides=ov_id)
h_id = [oid[i*2] for i in range(100, 149)]

M_fft = 4096
G_spec = []
for b in range(M_fft):
    w2x = 2.0 * math.pi * b / M_fft
    if w2x > math.pi: w2x = 2.0 * math.pi - w2x
    if w2x <= math.pi / 2.0:
        w1x = 2.0 * w2x
        Hw = h_id[24] + 2.0 * sum(h_id[24 + m] * math.cos(m * w1x) for m in range(1, 25))
        G_spec.append(math.sqrt(max(0.0, Hw)))
    else:
        G_spec.append(0.0)
u = [sum(G_spec[b] * math.cos(2.0 * math.pi * b * n / M_fft) for b in range(M_fft)) / M_fft for n in range(25)]
# Refine u with Levenberg-Marquardt keeping G(w)=0 for w in [0.52*pi .. pi] (stopband)
stop_ws = [math.pi * (0.55 + 0.45 * j / 20.0) for j in range(21)]
def eval_res(u):
    g = [u[abs(i - 24)] for i in range(49)]
    res = []
    for k in range(25):
        m = 2 * k
        acc = sum(g[j] * g[m - j] for j in range(49) if 0 <= m - j < 49)
        res.append(2.0 * acc - h_id[k])
    for w in stop_ws:
        Gw = u[0] + 2.0 * sum(u[d] * math.cos(d * w) for d in range(1, 25))
        res.append(1e-3 * Gw)
    return res

for it in range(10):
    f0 = eval_res(u)
    m_res = len(f0)
    J = [[0.0]*25 for _ in range(m_res)]
    eps = 1e-7
    for j in range(25):
        u2 = list(u); u2[j] += eps
        f1 = eval_res(u2)
        for i in range(m_res): J[i][j] = (f1[i] - f0[i]) / eps
    ATA = [[sum(J[r][i]*J[r][j] for r in range(m_res)) + (1e-12 if i==j else 0.0) for j in range(25)] for i in range(25)]
    ATf = [-sum(J[r][i]*f0[r] for r in range(m_res)) for i in range(25)]
    A = [ATA[i] + [ATf[i]] for i in range(25)]
    for col in range(25):
        piv = max(range(col, 25), key=lambda r: abs(A[r][col]))
        A[col], A[piv] = A[piv], A[col]
        pv = A[col][col]
        for j in range(col, 26): A[col][j] /= pv
        for r in range(25):
            if r != col:
                fac = A[r][col]
                for j in range(col, 26): A[r][j] -= fac * A[col][j]
    step = [A[i][25] for i in range(25)]
    u = [u[i] + step[i] for i in range(25)]
    if max(abs(s) for s in step) < 1e-11: break

g_opt = [u[abs(i - 24)] for i in range(49)]
max_herr = max(abs(2.0*sum(g_opt[j]*g_opt[2*k-j] for j in range(49) if 0<=2*k-j<49) - h_id[k]) for k in range(25))
print(f"  Constrained g_opt: max |2*(g*g)[2k] - h_id[k]| = {max_herr:.3e}, u[8]={u[8]:+.3e}, u[16]={u[16]:+.3e}, u[24]={u[24]:+.3e}")
# Test g_opt on system_sounds HF (flavor=0 and flavor=1, os=1, de=0)!
N_ss = 4096
hf_sub = oracle.interleave([chs_in[2][:N_ss], chs_in[3][:N_ss]])
ref_hf_id = oracle.run_box("ControlFreakHF", hf_sub, in_ch=2, block_size=512, overrides=ov_id)
ov_hf_os = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 1), ("ControlFreakHF", 19, 0)]
ref_hf_os = oracle.run_box("ControlFreakHF", hf_sub, in_ch=2, block_size=512, overrides=ov_hf_os)
c1 = 1.0117267370223999; c3 = 0.1534217000
gf = array.array("f", [f32(v) for v in g_opt])
pred_id = array.array("f", [0.0]*(N_ss*2))
pred_f1 = array.array("f", [0.0]*(N_ss*2))
for ch in range(2):
    x = chs_in[2 + ch][:N_ss]
    x2 = array.array("f", [0.0]*(2*N_ss + 48))
    for i in range(N_ss): x2[48 + 2*i] = f32(2.0 * x[i])
    u2 = array.array("f", [0.0]*(2*N_ss))
    prim.mac_conv_vdsp(as_f32_ptr(x2), len(x2), as_f32_ptr(gf), 49, as_f32_ptr(u2), 2*N_ss)
    u2_pad = array.array("f", [0.0]*48 + list(u2))
    y2_id = array.array("f", [0.0]*(2*N_ss))
    prim.mac_conv_vdsp(as_f32_ptr(u2_pad), len(u2_pad), as_f32_ptr(gf), 49, as_f32_ptr(y2_id), 2*N_ss)
    w2 = array.array("f", [f32(c1*v - c3*v**3) for v in u2])
    w2_pad = array.array("f", [0.0]*48 + list(w2))
    y2_f1 = array.array("f", [0.0]*(2*N_ss))
    prim.mac_conv_vdsp(as_f32_ptr(w2_pad), len(w2_pad), as_f32_ptr(gf), 49, as_f32_ptr(y2_f1), 2*N_ss)
    for i in range(N_ss):
        pred_id[i*2 + ch] = y2_id[2*i]
        pred_f1[i*2 + ch] = y2_f1[2*i]
print("  g_opt on flavor=0 os=1:", oracle.fmt_cmp("id", oracle.compare_f32(ref_hf_id, pred_id)))
print("  g_opt on flavor=1 os=1:", oracle.fmt_cmp("f1", oracle.compare_f32(ref_hf_os, pred_f1)))
print("  g_opt u[0..24]:", [round(v, 9) for v in u])
