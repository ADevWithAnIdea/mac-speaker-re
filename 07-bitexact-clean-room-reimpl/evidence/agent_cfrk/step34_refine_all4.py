"""Step 34: Refine all 4 sub-blocks toward 0 ULP:
(1) High-precision 48-tap TruePeak filter + exact vDSP_conv w_hs for Limiter,
(2) Exact OS=1 polyphase FIR + vDSP_conv,
(3) Exact DeEsser formula + 3-tier biquad check,
(4) Saturator 0.002 dB smoother + pre/post gain check."""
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

T_eff_lf = u2f(0x3f353bd4) # exact T_eff for -3 dB

print("=== 1. HIGH-PRECISION 48-TAP TRUE-PEAK FILTER & TEST ON ACTIVE CLUSTER ===")
ov_tp1 = [("ControlFreakLF", 14, 1), ("ControlFreakLF", 16, 0), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 6, 1)]
# Use large base amplitude (a=100, b=20 for p18; a=100, b=60 for p38) and eps=0.5 (tiny relative, large float32 precision!)
def extract_phase_hp(a, b, eps=0.5):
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

d18 = extract_phase_hp(100.0, 20.0, eps=0.5)
d38 = extract_phase_hp(100.0, 60.0, eps=0.5)
print(f"  High-prec sum(p18)={sum(d18.values()):.10f} (DC obs=1.08415067), sum(p38)={sum(d38.values()):.10f}")
# Also check exact peak of single impulse 100.0 to get d18[0] to 8 digits!
s_imp = array.array("f", [0.0]*(512*2))
for i in range(512): s_imp[i*2+1] = 0.5
s_imp[100*2] = 100.0
o_imp = oracle.run_box("ControlFreakLF", s_imp, in_ch=2, block_size=512, overrides=ov_tp1)
g_imp = min(o_imp[i*2+1]*2.0 for i in range(100, 160))
print(f"  Exact d18[0] from imp=100: {T_eff_lf / (g_imp * 100.0):.10f} vs pert={d18[0]:.10f}")

# Test on system_sounds active cluster!
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
chs_in = oracle.deinterleave(tone3, 4)
c_start, c_end = 95232, 103424
L_sl = chs_in[0][c_start:c_end]; R_sl = chs_in[1][c_start:c_end]
M = len(L_sl)
sl = oracle.interleave([L_sl, R_sl])
r1 = oracle.run_box("ControlFreakLF", sl, in_ch=2, block_size=512, overrides=ov_tp1)

h_phases = [
    [d18[6 - m] for m in range(12)], # p18
    [d38[6 - m] for m in range(12)], # p38
    [d38[m - 5] for m in range(12)], # p58
    [d18[m - 5] for m in range(12)], # p78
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
print("  High-prec TP1 active cluster (i>=1024):", oracle.fmt_cmp("tp1_act", oracle.compare_f32(r1[2048:], pred1[2048:])))

# Find worst diff frame in TP1 active cluster!
worst_i = max(range(1024, M), key=lambda i: abs(r1[i*2] - pred1[i*2]))
print(f"  Worst frame i={worst_i}: ref={r1[worst_i*2]:.9f} pred={pred1[worst_i*2]:.9f} diff={r1[worst_i*2]-pred1[worst_i*2]:+.3e}")
if abs(L_sl[worst_i-24]) > 0.01:
    print(f"    g_ref={r1[worst_i*2]/L_sl[worst_i-24]:.9f} g_pred={g_sm[worst_i]:.9f}")
# Print g_ref vs g_pred for i = 1160..1215 (attack of TP1!)
for i in range(1160, 1215, 5):
    if abs(L_sl[i-24]) > 0.05:
        print(f"    i={i}: g_ref={r1[i*2]/L_sl[i-24]:.8f} g_pred={g_sm[i]:.8f} dg={r1[i*2]/L_sl[i-24]-g_sm[i]:+.3e}")

print("\n=== 2. TEST OS=1 WITH FFT-g (g[32]=0) ON system_sounds HF (sat_only_os1, de=0) ===")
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
g_fft = [sum(G_spec[b] * math.cos(2.0 * math.pi * b * n / M_fft) for b in range(M_fft)) / M_fft for n in range(-24, 25)]
# Test g_fft on system_sounds HF (sat_only_os1, de=0) AND on flavor=0 (identity os=1)!
N_ss = 4096
hf_sub = oracle.interleave([chs_in[2][:N_ss], chs_in[3][:N_ss]])
ref_hf_id = oracle.run_box("ControlFreakHF", hf_sub, in_ch=2, block_size=512, overrides=ov_id)
ov_hf_os = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 16, 1), ("ControlFreakHF", 1, 1), ("ControlFreakHF", 19, 0)]
ref_hf_os = oracle.run_box("ControlFreakHF", hf_sub, in_ch=2, block_size=512, overrides=ov_hf_os)

# Compare direct 1x conv with h_id vs 2x conv with g_fft on flavor=0 (identity!)
pred_id_1x = array.array("f", [0.0] * (N_ss * 2))
pred_id_2x = array.array("f", [0.0] * (N_ss * 2))
pred_f1_2x = array.array("f", [0.0] * (N_ss * 2))
c1 = 1.0117267370223999; c3 = 0.1534217000
for ch in range(2):
    x = [chs_in[2 + ch][i] for i in range(N_ss)]
    # 1x direct h_id
    for i in range(N_ss):
        acc = sum(x[i - k] * h_id[k] for k in range(49) if i - k >= 0)
        pred_id_1x[i*2 + ch] = f32(acc)
    # 2x g_fft (with f32 taps via vDSP_conv!)
    x2 = array.array("f", [0.0] * (2 * N_ss + 48))
    for i in range(N_ss): x2[48 + 2*i] = f32(2.0 * x[i])
    gf = array.array("f", [f32(v) for v in g_fft])
    u2 = array.array("f", [0.0] * (2 * N_ss))
    prim.mac_conv_vdsp(as_f32_ptr(x2), len(x2), as_f32_ptr(gf), 49, as_f32_ptr(u2), 2 * N_ss)
    # Identity downsample
    u2_pad = array.array("f", [0.0]*48 + list(u2))
    y2_id = array.array("f", [0.0] * (2 * N_ss))
    prim.mac_conv_vdsp(as_f32_ptr(u2_pad), len(u2_pad), as_f32_ptr(gf), 49, as_f32_ptr(y2_id), 2 * N_ss)
    # Flavor 1 downsample
    w2 = array.array("f", [f32(c1*v - c3*v**3) for v in u2])
    w2_pad = array.array("f", [0.0]*48 + list(w2))
    y2_f1 = array.array("f", [0.0] * (2 * N_ss))
    prim.mac_conv_vdsp(as_f32_ptr(w2_pad), len(w2_pad), as_f32_ptr(gf), 49, as_f32_ptr(y2_f1), 2 * N_ss)
    for i in range(N_ss):
        pred_id_2x[i*2 + ch] = y2_id[2*i]
        pred_f1_2x[i*2 + ch] = y2_f1[2*i]

print("  flavor=0 os=1 vs 1x h_id:", oracle.fmt_cmp("id_1x", oracle.compare_f32(ref_hf_id, pred_id_1x)))
print("  flavor=0 os=1 vs 2x g_fft:", oracle.fmt_cmp("id_2x", oracle.compare_f32(ref_hf_id, pred_id_2x)))
print("  flavor=1 os=1 vs 2x g_fft:", oracle.fmt_cmp("f1_2x", oracle.compare_f32(ref_hf_os, pred_f1_2x)))

print("\n=== 3. CHECK SATURATOR 0.002 dB SMOOTHER DRIFT (f32 vs f64, tau=4800) ===")
# Check pure zeros P=1946 with f32 vs f64 smoother!
# Earlier: P=1946 -> measured D = -39.993032 vs f64 -120*(1-exp(-1946/4800)) = -39.99612!
for name, r_val, use_f32 in [
    ("f64 exp(-1/4800)", math.exp(-1.0/4800.0), False),
    ("f32 expf(-1/4800)", libm.expf(f32(-1.0/4800.0)), True),
    ("f32 1 - 1/4800", f32(1.0 - 1.0/4800.0), True),
    ("f32 4800/4801", f32(4800.0/4801.0), True),
    ("f64 4800/4801", 4800.0/4801.0, False),
]:
    D = 0.0
    b = f32(1.0 - r_val) if use_f32 else (1.0 - r_val)
    for _ in range(1946):
        D = f32(f32(r_val * D) + f32(b * (-120.0))) if use_f32 else (r_val * D + b * (-120.0))
    print(f"  {name:20s}: D(1946) = {D:+.6f} (obs = -39.993032, diff = {D - (-39.993032):+.6f})")
