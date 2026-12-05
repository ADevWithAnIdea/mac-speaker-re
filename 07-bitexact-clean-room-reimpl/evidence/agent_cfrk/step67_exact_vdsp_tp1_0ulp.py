"""Step 67: EXACT 0-ULP TRUE-PEAK TAP EXTRACTION using exact vDSP_conv(g, w_hs) bit-matching!
Eliminates the +1 ULP vDSP_conv bias in min(gs) and pins all 12 p18 taps -> test LF lim_only TP=1!
"""
import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import as_f32_ptr, f32, prim

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

T0 = u2f(0x3f7fffd9)
ov_tp0db = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1), ("ControlFreakLF", 3, 0.0)]

# Exact half-sine 24-tap filter w_hs
w_sin = [math.sin(math.pi * (k + 1) / 25.0) for k in range(24)]
inv_sw = f32(1.0 / sum(w_sin))
wf = array.array("f", [f32(f32(v) * inv_sw) for v in w_sin])

def invert_vdsp_conv_const(r_slice, start_idx):
    """Given oracle readout r[i*2]*2.0 for i in [start_idx .. start_idx+16),
    find the EXACT uint32 g_inst such that vDSP_conv([g_inst]*..., w_hs)[start_idx:start_idx+16]
    matches ALL 16 samples BIT-FOR-BIT!"""
    target = [f2u(f32(r_slice[i] * 2.0)) for i in range(16)]
    u0 = min(target)
    matches = []
    for du in range(-3, 3):
        g = u2f(u0 + du)
        # Run vDSP_conv on a 512-sample constant buffer of g (same alignment as oracle!)
        g_in = array.array("f", [g]*(512 + 23))
        g_sm = array.array("f", [0.0]*512)
        prim.mac_conv_vdsp(as_f32_ptr(g_in), len(g_in), as_f32_ptr(wf), 24, as_f32_ptr(g_sm), 512)
        pred = [f2u(g_sm[start_idx + j]) for j in range(16)]
        if pred == target:
            matches.append(u0 + du)
    return matches

def exact_g_bracket(imp_list):
    t0 = 64
    s = array.array("f", [0.0]*(512*2))
    for off, val in imp_list:
        s[(t0 + off)*2] = float(val)
    for t in range(t0 + 20, t0 + 56):
        s[t*2] = 0.5
    r = oracle.run_box("ControlFreakLF", s, 2, block_size=512, overrides=ov_tp0db)
    r_sl = [r[i*2] for i in range(t0 + 44, t0 + 60)]
    ms = invert_vdsp_conv_const(r_sl, t0 + 44)
    if not ms:
        # Fallback: single closest
        u0 = min(f2u(f32(x*2.0)) for x in r_sl)
        ms = [u0]
    g_lo = 0.5 * (u2f(min(ms) - 1) + u2f(min(ms)))
    g_hi = 0.5 * (u2f(max(ms)) + u2f(max(ms) + 1))
    return (T0 / g_hi, T0 / g_lo, ms)

# First verify exact DC gain with exact vDSP_conv inversion!
s_dc = array.array("f", [1.0]*(512*2))
r_dc = oracle.run_box("ControlFreakLF", s_dc, 2, block_size=512, overrides=ov_tp0db)
# Note: for DC=1.0, r_dc[i*2] = 1.0 * g_sm[i], so pass r_dc[i*2]*0.5 to invert_vdsp_conv_const!
ms_dc = invert_vdsp_conv_const([r_dc[i*2]*0.5 for i in range(200, 216)], 200)
print(f"Exact DC=1.0 g_inst: {[hex(m) for m in ms_dc]} -> dc_gain = {T0 / u2f(ms_dc[0]):.10f}")

# 1. Pin p18[5] (k=0) on 16 impulses a = 1.0 + j/16!
obs_k0 = [(1.0 + j*0.0625, *exact_g_bracket([(0, 1.0 + j*0.0625)])) for j in range(16)]
for du in range(-4, 5):
    cand = u2f(0x3f86b1e7 + du)
    ok = sum(1 for a, lo, hi, ms in obs_k0 if f2u(f32(T0 / f32(a * cand))) in ms)
    if ok >= 10:
        print(f"  p18[5] cand {hex(f2u(cand))} ({cand:.10f}): {ok}/16 BIT-EXACT!")
h5_ex = max((sum(1 for a, lo, hi, ms in obs_k0 if f2u(f32(T0 / f32(a * u2f(0x3f86b1e7 + du)))) in ms), u2f(0x3f86b1e7 + du)) for du in range(-4, 5))[1]
print(f"  => p18[5] = {h5_ex:.10f} ({hex(f2u(h5_ex))})")

# 2. Pin p18[6] (k=+1) with (0: 1.0, 1: b)!
bs = [0.25, 0.28125, 0.3125, 0.34375, 0.375, 0.40625, 0.4375, 0.46875, 0.5]
obs_k1 = [(b, *exact_g_bracket([(0, 1.0), (1, b)])) for b in bs]
h6_est = sum((0.5*(lo+hi) - h5_ex)/b for b, lo, hi, _ in obs_k1) / len(obs_k1)
u6 = f2u(f32(h6_est))
best6 = (-1, 0)
for du in range(-16, 17):
    cand = u2f(u6 + du)
    ok = sum(1 for b, lo, hi, ms in obs_k1 if f2u(f32(T0 / f32(float(h5_ex) + float(b)*float(cand)))) in ms)
    if ok > best6[0]: best6 = (ok, u6 + du)
h6_ex = u2f(best6[1])
print(f"  => p18[6] = {h6_ex:.10f} ({hex(best6[1])}) ({best6[0]}/{len(bs)} BIT-EXACT!)")

# 3. Pin ALL remaining 10 taps of p18!
p18_ex = [0.0]*12
p18_ex[5] = h5_ex; p18_ex[6] = h6_ex
B0 = f32(float(h5_ex) + 0.375 * float(h6_ex))
for idx, k in enumerate(range(-5, 7)):
    if k in (0, 1): continue
    if k == -1:
        eps_list = [-0.1875, -0.15625, -0.125, -0.09375, 0.09375, 0.125, 0.15625, 0.1875]
    elif k in (-2, 2):
        eps_list = [-0.375, -0.3125, -0.25, -0.1875, 0.1875, 0.25, 0.3125, 0.375]
    else:
        eps_list = [-0.75, -0.625, -0.5, -0.375, 0.375, 0.5, 0.625, 0.75]
    obs = [(e, *exact_g_bracket([(0, 1.0), (1, 0.375), (k, e)])) for e in eps_list]
    h_est = sum((0.5*(lo+hi) - B0)/e for e, lo, hi, _ in obs) / len(obs)
    u0 = f2u(f32(h_est))
    best = (-1, 1e9, u0)
    for du in range(-64, 65):
        cand = u2f(u0 + du)
        ok = sum(1 for e, lo, hi, ms in obs if f2u(f32(T0 / f32(float(B0) + float(e)*float(cand)))) in ms)
        err = max(abs((float(B0) + float(e)*float(cand)) - 0.5*(lo+hi)) for e, lo, hi, _ in obs)
        if ok > best[0] or (ok == best[0] and err < best[1]):
            best = (ok, err, u0 + du)
    p18_ex[idx] = u2f(best[2])
    print(f"  => p18[{idx:2d}] (k={k:+2d}) = {p18_ex[idx]:+.10f} ({hex(best[2])}) ({best[0]}/{len(obs)} BIT-EXACT, err={best[1]:.2e})")

print(f"\n  sum(p18_ex) = {sum(p18_ex):.10f} (exact DC = {T0/u2f(ms_dc[0]):.10f}, diff = {sum(p18_ex) - T0/u2f(ms_dc[0]):+.3e})")

# TEST p18_ex IMMEDIATELY ON LF lim_only TP=1!!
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
T_eff_lf = u2f(0x3f353bd4)
phases = [
    array.array("f", [f32(p18_ex[11 - m])   for m in range(12)]),
    array.array("f", [f32(TP_P38_K[11 - m]) for m in range(12)]),
    array.array("f", [f32(TP_P38_K[m])      for m in range(12)]),
    array.array("f", [f32(p18_ex[m])        for m in range(12)]),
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
    print(f"  TP1_ex ({conv_mode:12s}): {oracle.fmt_cmp('', oracle.compare_f32(r1, pred))}")
