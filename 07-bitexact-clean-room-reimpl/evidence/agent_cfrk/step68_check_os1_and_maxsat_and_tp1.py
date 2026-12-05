"""Step 68:
1) Check exact S_final when BOTH S_det < 1.0 AND blk_pk > max_sat_lin!
2) Check why p18[5] missed 2/16 in step67 AND test 48-tap 4x zero-stuffed vDSP_conv on LF lim_only TP=1!
3) Check HF sat_only os=1 de=0 with vDSP_vpoly + S_safe + exact detector!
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

acc = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
acc.vDSP_vpoly.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.c_long,
    ctypes.POINTER(ctypes.c_float), ctypes.c_long,
    ctypes.POINTER(ctypes.c_float), ctypes.c_long,
    ctypes.c_size_t, ctypes.c_size_t,
]

c1 = u2f(0x3f818043); c3 = u2f(0x3e1d1a7f); cl = u2f(0x403dc28f)
coeffs = array.array("f", [-c3, 0.0, c1, 0.0])

# =========================================================================
# 1. CHECK S_final WHEN BOTH S_det = -5 dB AND blk_pk = 2.0 (> max_sat=1 dB)!
# =========================================================================
print("=== 1. CHECK S_final WHEN S_det = -5 dB AND blk_pk = 2.0 (max_sat = 1 dB) ===")
# 8192 zeros (so D -> -98 dB -> S_det = 10^(-5/20)!) + 512 samples of 500 Hz sine amp 2.0!
s_both = array.array("f", [0.0]*((8192 + 512)*2))
for i in range(512):
    v = f32(2.0 * math.sin(2*math.pi*500*i/48000))
    s_both[(8192 + i)*2] = v; s_both[(8192 + i)*2 + 1] = v
pk_act = max(abs(s_both[(8192 + i)*2]) for i in range(512))
ov_ms1 = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 1.0)]
r_both = oracle.run_box("ControlFreakLF", s_both, 2, block_size=512, overrides=ov_ms1)[8192*2:]
in_blk = s_both[8192*2:]

S_det = f32(10.0**(-5.0/20.0))
ms_lin = f32(10.0**(1.0/20.0))
for label, sv in [
    ("S_det * (ms/pk + 1e-6f)",       f32(S_det * f32(f32(ms_lin / pk_act) + f32(1e-6)))),
    ("S_det * (ms/pk) + 1e-6f",       f32(f32(S_det * f32(ms_lin / pk_act)) + f32(1e-6))),
    ("min(S_det, ms/pk) + 1e-6f",     f32(min(S_det, f32(ms_lin / pk_act)) + f32(1e-6))),
    ("min(S_det*(1+1e-6), ms/pk+1e-6)", min(f32(S_det*f32(1.0+f32(1e-6))), f32(f32(ms_lin/pk_act)+f32(1e-6)))),
    ("S_det * (ms/pk) * (1+1e-6f)",   f32(f32(S_det * f32(ms_lin / pk_act)) * f32(1.0 + f32(1e-6)))),
    ("f64(S_det*ms/pk) + 1e-6f",      f32(f32((10.0**(-5.0/20.0))*(10.0**(1.0/20.0))/pk_act) + f32(1e-6))),
    ("f64(S_det*ms/pk) * (1+1e-6)",   f32((10.0**(-5.0/20.0))*(10.0**(1.0/20.0))/pk_act * (1.0 + 1e-6))),
]:
    isv = f32(1.0 / sv)
    u = array.array("f", [max(-cl, min(cl, f32(x * sv))) for x in in_blk])
    w = array.array("f", [0.0]*len(in_blk))
    acc.vDSP_vpoly(as_f32_ptr(coeffs), 1, as_f32_ptr(u), 1, as_f32_ptr(w), 1, len(in_blk), 3)
    p = array.array("f", [f32(w[i] * isv) for i in range(len(in_blk))])
    print(f"  {label:32s} (sv={hex(f2u(sv))}): {oracle.fmt_cmp('', oracle.compare_f32(r_both, p))}")

# =========================================================================
# 2. INSPECT THE 2 MISSES ON p18[5] IN step67 & TEST 48-TAP 4x ZERO-STUFFED vDSP_conv!
# =========================================================================
print("\n=== 2. INSPECT THE 2 MISSES ON p18[5] & TEST 48-TAP ZERO-STUFFED vDSP_conv ===")
T0 = u2f(0x3f7fffd9)
ov_tp0db = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1), ("ControlFreakLF", 3, 0.0)]
w_sin = [math.sin(math.pi * (k + 1) / 25.0) for k in range(24)]
inv_sw = f32(1.0 / sum(w_sin))
wf = array.array("f", [f32(f32(v) * inv_sw) for v in w_sin])

def invert_vdsp(r_slice, start_idx):
    target = [f2u(f32(r_slice[i] * 2.0)) for i in range(16)]
    u0 = min(target)
    ms = []
    for du in range(-3, 3):
        g = u2f(u0 + du)
        g_in = array.array("f", [g]*(512 + 23))
        g_sm = array.array("f", [0.0]*512)
        prim.mac_conv_vdsp(as_f32_ptr(g_in), len(g_in), as_f32_ptr(wf), 24, as_f32_ptr(g_sm), 512)
        if [f2u(g_sm[start_idx + j]) for j in range(16)] == target:
            ms.append(u0 + du)
    return ms

h5 = u2f(0x3f86b1e8)
for j in range(16):
    a = 1.0 + j * 0.0625
    t0 = 64
    s = array.array("f", [0.0]*(512*2))
    s[t0*2] = a
    for t in range(t0+20, t0+56): s[t*2] = 0.5
    r = oracle.run_box("ControlFreakLF", s, 2, block_size=512, overrides=ov_tp0db)
    ms = invert_vdsp([r[i*2] for i in range(t0+44, t0+60)], t0+44)
    g_p = f2u(f32(T0 / f32(a * h5)))
    if g_p not in ms:
        print(f"  MISS a={a:.4f}: g_pred={hex(g_p)}, exact_ms={[hex(m) for m in ms]}, diff={ms[0]-g_p if ms else 'empty'}")

# Test 48-tap 4x zero-stuffed vDSP_conv vs 4x12-tap vDSP_conv on LF active slice with BOTH stage09_K and p18_ex!
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
c0, c1_idx = 95232, 97792
L_sl = chs_in[0][c0:c1_idx]; R_sl = chs_in[1][c0:c1_idx]
M = len(L_sl)
sl = oracle.interleave([L_sl, R_sl])
ov_tp1 = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1)]
r1 = oracle.run_box("ControlFreakLF", sl, 2, block_size=512, overrides=ov_tp1)

# Build p18_dc_fix: keep p18[5]=0x3f86b1e8 and p18[6]=0x3e183778 exact, shift the other 10 taps by -3.957e-7/10!
p18_ex = [
    u2f(0xbc1335e0), u2f(0x3c840e89), u2f(0xbcebf841), u2f(0x3d531300),
    u2f(0xbde2c4ce), u2f(0x3f86b1e8), u2f(0x3e183778), u2f(0xbd83c922),
    u2f(0x3d1335eb), u2f(0xbcae4577), u2f(0x3c42d675), u2f(0x3af276f3),
]
dc_err = sum(p18_ex) - 1.0841481914
p18_fix = list(p18_ex)
for idx in range(12):
    if idx not in (5, 6):
        p18_fix[idx] = f32(p18_ex[idx] - dc_err / 10.0)
print(f"  p18_fix sum = {sum(p18_fix):.10f} (target 1.0841481914)")

TP_P38_K = [
    -0.020480744,  0.035808526, -0.063027567,  0.109933159,
    -0.216828023,  0.844061378,  0.503425050, -0.180230121,
     0.096458769, -0.056024095,  0.031711332, -0.031579370
]
T_eff_lf = u2f(0x3f353bd4)
for name, p18_use in [("p18_fix", p18_fix)]:
    phases = [
        array.array("f", [f32(p18_use[11 - m])   for m in range(12)]),
        array.array("f", [f32(TP_P38_K[11 - m])  for m in range(12)]),
        array.array("f", [f32(TP_P38_K[m])       for m in range(12)]),
        array.array("f", [f32(p18_use[m])        for m in range(12)]),
    ]
    for mode in ["vdsp", "scalar_fma"]:
        pk = [max(abs(L_sl[i]), abs(R_sl[i])) for i in range(M)]
        for ch_arr in (L_sl, R_sl):
            pad = array.array("f", [0.0]*11 + list(ch_arr))
            for hp in phases:
                if mode == "vdsp":
                    out_p = array.array("f", [0.0]*M)
                    prim.mac_conv_vdsp(as_f32_ptr(pad), len(pad), as_f32_ptr(hp), 12, as_f32_ptr(out_p), M)
                    for i in range(M):
                        a = abs(out_p[i])
                        if a > pk[i]: pk[i] = a
                else:
                    for i in range(M):
                        acc_v = 0.0
                        for m in range(12): acc_v = f32(float(hp[m]) * float(pad[11 + i - m]) + float(acc_v))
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
        print(f"  {name} ({mode:10s}): {oracle.fmt_cmp('', oracle.compare_f32(r1, pred))}")
