"""Step 63:
1) Pin ALL 12 p18 taps to exact float32 bits (keeping p18[5]=0x3f86b1e7 intact) and test LF lim_only TP=1 for 0 ULP!
2) Check max_sat_db clamping order with S_safe (before or after blk_pk clamp?) on loud signals!
3) Check how many total diffs remain on FULL 1,226,268-sample LF sat_only os=0 and HF sat_only os=0 de=0!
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
# 1. PIN ALL 12 p18 TAPS TO EXACT FLOAT32 BITS & TEST LF lim_only TP=1!
# =========================================================================
print("=== 1. EXACT INTERVAL EXTRACTION OF ALL 12 p18 TAPS ===")
T0 = u2f(0x3f7fffd9)
ov_tp0db = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1), ("ControlFreakLF", 3, 0.0)]

def measure_pk_bracket(imp_list):
    t0 = 64
    s = array.array("f", [0.0] * (512 * 2))
    for off, val in imp_list:
        s[(t0 + off) * 2] = float(val)
    for t in range(t0 + 20, t0 + 56):
        s[t * 2] = 0.5
    r = oracle.run_box("ControlFreakLF", s, 2, block_size=512, overrides=ov_tp0db)
    gs = [f32(r[i * 2] * 2.0) for i in range(t0 + 44, t0 + 60)]
    g_exact = min(gs)
    u = f2u(g_exact)
    g_lo = 0.5 * (u2f(u - 1) + g_exact)
    g_hi = 0.5 * (g_exact + u2f(u + 1))
    return (T0 / g_hi, T0 / g_lo, T0 / g_exact)

# Check single-impulse exact float32 hex for p18[5]:
# Test candidate float32 values around 0x3f86b1e7 against 16 different binary impulses a in [1.0, 2.0)!
obs_k0 = []
for j in range(16):
    a = 1.0 + j * 0.0625
    lo, hi, mid = measure_pk_bracket([(0, a)])
    obs_k0.append((a, lo, hi, mid))
h5_vals = []
for du in range(-4, 5):
    cand = u2f(0x3f86b1e7 + du)
    ok = sum(1 for a, lo, hi, _ in obs_k0 if lo <= f32(a * cand) <= hi)
    if ok >= 14:
        print(f"  p18[5] cand {hex(f2u(cand))} ({cand:.10f}): {ok}/16 exact matches")
        h5_vals.append((ok, cand))
h5_exact = max(h5_vals)[1] if h5_vals else u2f(0x3f86b1e7)

# For each k != 0, use anchor (0: 1.0, 1: 0.375) + 12 safe eps values in [-e_max, +e_max]!
# First pin the exact base peak B0 = 1.0*p18[5] + 0.375*p18[6] using k=1!
# Wait: with (0: 1.0, 1: b) for b in [0.25, 0.3125, 0.375, 0.4375, 0.5, 0.5625]:
#   pk(b) = h5_exact + b * p18[6]!
obs_k1 = []
for b in [0.25, 0.28125, 0.3125, 0.34375, 0.375, 0.40625, 0.4375, 0.46875, 0.5]:
    lo, hi, mid = measure_pk_bracket([(0, 1.0), (1, b)])
    obs_k1.append((b, lo, hi, mid))
h6_est = sum((mid - h5_exact) / b for b, _, _, mid in obs_k1) / len(obs_k1)
u6 = f2u(f32(h6_est))
best6 = (-1, u6)
for du in range(-16, 17):
    cand = u2f(u6 + du)
    ok = sum(1 for b, lo, hi, _ in obs_k1 if lo <= (h5_exact + b * cand) <= hi)
    if ok > best6[0]: best6 = (ok, u6 + du)
h6_exact = u2f(best6[1])
print(f"  p18[6] exact {hex(best6[1])} ({h6_exact:.10f}): {best6[0]}/{len(obs_k1)} matches")

# Now for every other k in [-5..+6] \ {0, 1}, use anchor (0: 1.0, 1: 0.375) -> exact base B0 = h5_exact + 0.375*h6_exact!
B0 = float(h5_exact) + 0.375 * float(h6_exact)
p18_exact = [0.0]*12
p18_exact[5] = h5_exact
p18_exact[6] = h6_exact

for idx, k in enumerate(range(-5, 7)):
    if k in (0, 1): continue
    if k == -1:
        eps_list = [-0.1875, -0.15625, -0.125, -0.09375, 0.09375, 0.125, 0.15625, 0.1875]
    elif k in (-2, 2):
        eps_list = [-0.375, -0.3125, -0.25, -0.1875, 0.1875, 0.25, 0.3125, 0.375]
    else:
        eps_list = [-0.75, -0.625, -0.5, -0.375, 0.375, 0.5, 0.625, 0.75]
    obs = []
    for e in eps_list:
        lo, hi, mid = measure_pk_bracket([(0, 1.0), (1, 0.375), (k, e)])
        obs.append((e, lo, hi, mid))
    h_est = sum((mid - B0) / e for e, _, _, mid in obs) / len(obs)
    # Find float32 candidate maximizing interval matches (and minimizing max residual)!
    u0 = f2u(f32(h_est))
    best = (-1, 1e9, u0)
    for du in range(-64, 65):
        cand = u2f(u0 + du)
        ok = sum(1 for e, lo, hi, _ in obs if lo <= (B0 + e * cand) <= hi)
        err = max(abs((B0 + e * cand) - mid) for e, _, _, mid in obs)
        if ok > best[0] or (ok == best[0] and err < best[1]):
            best = (ok, err, u0 + du)
    p18_exact[idx] = u2f(best[2])
    print(f"  p18[{idx:2d}] (k={k:+2d}): {p18_exact[idx]:+.10f} ({hex(best[2])}), matches={best[0]}/{len(obs)}, max_err={best[1]:.2e}")

print(f"  sum(p18_exact) = {sum(p18_exact):.10f} (vs exact DC = 1.0841481214, diff = {sum(p18_exact)-1.0841481214:+.3e})")

# TEST p18_exact ON LF lim_only TP=1 ACTIVE SLICE RIGHT NOW!!
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
c0, c1_idx = 95232, 97792
L_sl = chs_in[0][c0:c1_idx]; R_sl = chs_in[1][c0:c1_idx]
M = len(L_sl)
sl = oracle.interleave([L_sl, R_sl])
ov_tp1 = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1)]
r1 = oracle.run_box("ControlFreakLF", sl, 2, block_size=512, overrides=ov_tp1)

TP_P38_K = [
    -0.020480744,  0.035808526, -0.063027567,  0.109933159,
    -0.216828023,  0.844061378,  0.503425050, -0.180230121,
     0.096458769, -0.056024095,  0.031711332, -0.031579370
]
w_sin = [math.sin(math.pi * (k + 1) / 25.0) for k in range(24)]
inv_sw = f32(1.0 / sum(w_sin))
wf = array.array("f", [f32(f32(v) * inv_sw) for v in w_sin])
T_eff_lf = u2f(0x3f353bd4)

phases = [
    array.array("f", [f32(p18_exact[11 - m]) for m in range(12)]),
    array.array("f", [f32(TP_P38_K[11 - m])  for m in range(12)]),
    array.array("f", [f32(TP_P38_K[m])       for m in range(12)]),
    array.array("f", [f32(p18_exact[m])      for m in range(12)]),
]
for conv_mode in ["vdsp", "scalar_fma", "scalar_nofma"]:
    pk = [max(abs(L_sl[i]), abs(R_sl[i])) for i in range(M)]
    for ch_arr in (L_sl, R_sl):
        pad = array.array("f", [0.0]*11 + list(ch_arr))
        for hp in phases:
            if conv_mode == "vdsp":
                out_p = array.array("f", [0.0]*M)
                prim.mac_conv_vdsp(as_f32_ptr(pad), len(pad), as_f32_ptr(hp), 12, as_f32_ptr(out_p), M)
                for i in range(M):
                    a = abs(out_p[i])
                    if a > pk[i]: pk[i] = a
            elif conv_mode == "scalar_fma":
                for i in range(M):
                    acc_v = 0.0
                    for m in range(12): acc_v = f32(float(hp[m]) * float(pad[11 + i - m]) + float(acc_v))
                    a = abs(acc_v)
                    if a > pk[i]: pk[i] = a
            else:
                for i in range(M):
                    acc_v = 0.0
                    for m in range(12): acc_v = f32(acc_v + f32(hp[m] * pad[11 + i - m]))
                    a = abs(acc_v)
                    if a > pk[i]: pk[i] = a
    g_inst = [f32(T_eff_lf / pk[i]) if pk[i] > T_eff_lf else 1.0 for i in range(M)]
    g_hold = [min(g_inst[max(0, i - 73) : i + 1]) for i in range(M)]
    g_in = array.array("f", [1.0]*23 + g_hold)
    g_sm = array.array("f", [0.0]*M)
    prim.mac_conv_vdsp(as_f32_ptr(g_in), len(g_in), as_f32_ptr(wf), 24, as_f32_ptr(g_sm), M)
    pred = array.array("f", [0.0]*(M*2))
    for blk in range(M // 512):
        st = blk * 512
        run_c = (blk < 2) or any(g_hold[st+k] < 1.0 for k in range(512)) or (blk == 3)
        for i in range(max(24, st), st + 512):
            if run_c:
                pred[i*2] = f32(L_sl[i-24] * g_sm[i])
                pred[i*2+1] = f32(R_sl[i-24] * g_sm[i])
            else:
                pred[i*2] = L_sl[i-24]
                pred[i*2+1] = R_sl[i-24]
    print(f"  TP1_exact ({conv_mode:12s}): {oracle.fmt_cmp('', oracle.compare_f32(r1, pred))}")

# =========================================================================
# 2. CHECK max_sat_db CLAMPING ORDER WITH S_safe!
# =========================================================================
print("\n=== 2. CHECK max_sat_db CLAMPING ORDER WITH S_safe ===")
# Test blk_pk = 2.0 with max_sat_db = 1.0 dB (max_sat_lin = 1.12201845) -> S_clamp = 1.12201845 / 2.0 = 0.56100923!
s_loud = array.array("f", [0.0]*(512*2))
for i in range(512):
    v = f32(2.0 * math.sin(2*math.pi*500*i/48000))
    s_loud[i*2] = v; s_loud[i*2+1] = v
pk_act = max(abs(v) for v in s_loud)
ov_ms1 = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 1.0)]
r_ms1 = oracle.run_box("ControlFreakLF", s_loud, 2, block_size=512, overrides=ov_ms1)

acc = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
acc.vDSP_vpoly.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.c_long,
    ctypes.POINTER(ctypes.c_float), ctypes.c_long,
    ctypes.POINTER(ctypes.c_float), ctypes.c_long,
    ctypes.c_size_t, ctypes.c_size_t,
]
c1 = u2f(0x3f818043); c3 = u2f(0x3e1d1a7f); cl = u2f(0x403dc28f)
coeffs = array.array("f", [-c3, 0.0, c1, 0.0])
S_safe = f32(1.0 + f32(1e-6))
ms_lin_d = 10.0**(1.0/20.0); ms_lin_f = f32(ms_lin_d)

for label, sv in [
    ("min(S, ms/pk) * S_safe",   f32(min(1.0, ms_lin_d / pk_act) * float(S_safe))),
    ("min(S, ms/pk) NO safe",    f32(min(1.0, ms_lin_d / pk_act))),
    ("S*ms_f/pk_f * S_safe",     f32(f32(ms_lin_f / pk_act) * S_safe)),
    ("S_safe * ms_f / pk_f",     f32(f32(S_safe * ms_lin_f) / pk_act)),
    ("ms_f / (pk_f + 1e-6)",     f32(ms_lin_f / f32(pk_act + f32(1e-6)))),
    ("(ms/pk) + 1e-6f",          f32(f32(ms_lin_f / pk_act) + f32(1e-6))),
]:
    isv = f32(1.0 / sv)
    u = array.array("f", [max(-cl, min(cl, f32(x * sv))) for x in s_loud])
    w = array.array("f", [0.0]*len(s_loud))
    acc.vDSP_vpoly(as_f32_ptr(coeffs), 1, as_f32_ptr(u), 1, as_f32_ptr(w), 1, len(s_loud), 3)
    p = array.array("f", [f32(w[i] * isv) for i in range(len(s_loud))])
    print(f"  {label:26s} (sv={hex(f2u(sv))}): {oracle.fmt_cmp('', oracle.compare_f32(r_ms1, p))}")
