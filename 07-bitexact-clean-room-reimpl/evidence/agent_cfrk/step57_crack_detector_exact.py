"""Step 57:
1) Verify 0/1024 on full_[-3.5,+3.5] AND blk 0..7 with vDSP_vpoly([-0x3e1d1a7f, 0, 0x3f818043, 0])!
2) Pure constant DC=0.5 probe -> EXACT r_blk and d_floor to 8 digits at bs=512, 256, 128!
3) Exact frequency response probe of the 7k..13k detector filter at 500, 2k, 5k, 7k, 10k, 13k, 16k Hz!
"""
import array
import ctypes
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import as_f32_ptr, f32

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

acc = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
acc.vDSP_vpoly.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.c_long,
    ctypes.POINTER(ctypes.c_float), ctypes.c_long,
    ctypes.POINTER(ctypes.c_float), ctypes.c_long,
    ctypes.c_size_t, ctypes.c_size_t,
]

S_safe = f32(1.0 + f32(1e-6))       # 0x3f800008
inv_S  = f32(1.0 / S_safe)          # 0x3f7ffff0
c1     = u2f(0x3f818043)
c3     = u2f(0x3e1d1a7f)
ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]

def eval_vpoly_blk(in_vals, sv, isv, clamp_v=u2f(0x403dc28f)):
    n = len(in_vals)
    u = array.array("f", [0.0]*n)
    for i, x in enumerate(in_vals):
        v = f32(x * sv)
        if v > clamp_v: v = clamp_v
        elif v < -clamp_v: v = -clamp_v
        u[i] = v
    coeffs = array.array("f", [-c3, 0.0, c1, 0.0])
    w = array.array("f", [0.0]*n)
    acc.vDSP_vpoly(as_f32_ptr(coeffs), 1, as_f32_ptr(u), 1, as_f32_ptr(w), 1, n, 3)
    return array.array("f", [f32(w[i] * isv) for i in range(n)])

# =========================================================================
# 1. VERIFY 0/1024 ON full_[-3.5, +3.5] & SYSTEM_SOUNDS LF blk 0..7!
# =========================================================================
print("=== 1. VERIFY 0/1024 WITH vDSP_vpoly ===")
xs_fs = [f32(-3.5 + 7.0 * i / 511.0) for i in range(512)]
s_fs = array.array("f", [0.0]*(512*2))
for i, x in enumerate(xs_fs): s_fs[i*2] = x; s_fs[i*2+1] = x
r_fs = oracle.run_box("ControlFreakLF", s_fs, 2, block_size=512, overrides=ov_sat)

for cl_hex in [0x403dc28e, 0x403dc28f, 0x403dc290]:
    p_fs = eval_vpoly_blk(s_fs, S_safe, inv_S, u2f(cl_hex))
    print(f"  full_[-3.5,+3.5] clamp={hex(cl_hex)} ({u2f(cl_hex):.8f}): {oracle.fmt_cmp('', oracle.compare_f32(r_fs, p_fs))}")

# Check blk 0..7 AND blk 12..15 of system_sounds LF!
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
in_lf = oracle.interleave([chs_in[0][:8192], chs_in[1][:8192]])
ov_lf_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0)]
r_lf = oracle.run_box("ControlFreakLF", in_lf, 2, block_size=512, overrides=ov_lf_sat)

S_m5 = u2f(0x3f0ff5a3); inv_S_m5 = f32(1.0 / S_m5)
for blk in [0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15]:
    st = blk * 512
    sv, isv = (S_safe, inv_S) if blk < 8 else (S_m5, inv_S_m5)
    p = eval_vpoly_blk(in_lf[st*2:(st+512)*2], sv, isv)
    c = oracle.compare_f32(r_lf[st*2:(st+512)*2], p)
    print(f"  system_sounds LF blk {blk:2d}: {oracle.fmt_cmp('', c)}")

# =========================================================================
# 2. PURE CONSTANT DC=0.5 PROBE -> EXACT r_blk & d_floor!
# =========================================================================
print("\n=== 2. PURE CONSTANT DC=0.5 PROBE (EXACT r_blk & d_floor) ===")
# Wait: on DC=0.5 from t=0, blk 0 has a step at t=0 (exciting 7k HPF!), then blks 1,2,3,... are PURE ZERO BP!
# So for blks k = 2, 3, 4, ..., D[k] = r * D[k-1] + (1 - r) * d_floor EXACTLY!!
N = 4096
s_dc = array.array("f", [0.5]*(N*2))
for bs in [256, 128]:
    r = oracle.run_box("ControlFreakLF", s_dc, 2, block_size=bs, overrides=ov_sat)
    # Find blocks where D is strictly inside (-39.5, -30.5)!
    Ds = []
    for blk in range(1, N // bs):
        y = r[blk * bs * 2]
        # Solve S_ex from single DC=0.5!
        # Since y = (0.5*S)*(c1 - c3*(0.5*S)^2)/S = 0.5*c1 - 0.125*c3*S^2!
        v = (float(c1)*0.5 - y) / (float(c3) * 0.125)
        if v <= 0: continue
        S_est = math.sqrt(v)
        # Refine S_ex to exact float32 matching y!
        u0 = f2u(f32(S_est))
        best_u = u0
        for ds in range(-8, 9):
            sv = u2f(u0 + ds); isv = f32(1.0 / sv)
            yp = eval_vpoly_blk([0.5], sv, isv)[0]
            if f2u(yp) == f2u(y):
                best_u = u0 + ds; break
        S_ex = u2f(best_u)
        s_db = 20.0 * math.log10(S_ex / float(S_safe))
        if -4.95 < s_db < -0.05:
            D_ex = 2.0 * s_db - 30.0
            Ds.append((blk, D_ex, hex(best_u)))
            print(f"  DC=0.5 bs={bs:3d} blk={blk:2d}: D_ex={D_ex:+.7f} dB (S={hex(best_u)})")
    for j in range(len(Ds) - 2):
        b0, d0, _ = Ds[j]; b1, d1, _ = Ds[j+1]; b2, d2, _ = Ds[j+2]
        if b1 == b0 + 1 and b2 == b1 + 1:
            r_ex = (d2 - d1) / (d1 - d0)
            df_ex = (d1 - r_ex * d0) / (1.0 - r_ex)
            r_exp = math.exp(-bs / 4800.0)
            print(f"    -> bs={bs} blks {b0}..{b2}: r_ex={r_ex:.10f} (exp={r_exp:.10f}, diff={r_ex-r_exp:+.3e}), d_floor={df_ex:+.6f} dB")

# =========================================================================
# 3. EXACT DETECTOR FILTER FREQUENCY RESPONSE PROBE (STEADY STATE)!
# =========================================================================
print("\n=== 3. EXACT DETECTOR FILTER FREQ RESPONSE (500 Hz + probe f) ===")
# Mix 500 Hz (amp 0.5) + probe freq f (amp A_f chosen so BP/full ≈ -35 dB -> D in (-38, -32)!)
# Run 32768 frames (0.68 s = 6.8 tau -> steady state to 0.001 dB!) and compare measured |H(f)| vs Butter4(7k)+Butter2(13k)!
def H_butter_mag(f, fs=48000.0):
    w = 2.0 * math.pi * f / fs
    import cmath
    z = cmath.exp(-1j * w)
    H = 1.0 + 0j
    for order, fc, is_lp in [(4, 7000.0, False), (2, 13000.0, True)]:
        K = math.tan(math.pi * fc / fs); K2 = K*K
        for s in range(order // 2):
            c = 2.0 * math.sin(math.pi * (2*s + 1) / (2.0 * order))
            d = 1.0 + c*K + K2
            b0 = (K2 if is_lp else 1.0) / d
            b1 = (2.0 if is_lp else -2.0) * b0
            a1 = 2.0 * (K2 - 1.0) / d
            a2 = (1.0 - c*K + K2) / d
            H *= (b0 + b1*z + b0*z*z) / (1.0 + a1*z + a2*z*z)
    return abs(H)

N_ss = 32768
for f_probe in [3000.0, 5000.0, 7000.0, 10000.0, 13000.0, 16000.0, 20000.0]:
    H_pred = H_butter_mag(f_probe)
    # Choose A_f so H_pred * A_f / 0.5 = 10^(-35/20) = 0.01778 -> A_f = 0.5 * 0.01778 / H_pred
    A_f = min(0.25, 0.5 * 0.01778 / max(H_pred, 0.02))
    s = array.array("f", [0.0]*(N_ss*2))
    for i in range(N_ss):
        v = f32(0.5 * math.sin(2*math.pi*500.0*i/48000.0) + A_f * math.sin(2*math.pi*f_probe*i/48000.0))
        s[i*2] = v; s[i*2+1] = v
    r = oracle.run_box("ControlFreakLF", s, 2, block_size=512, overrides=ov_sat)
    st = N_ss - 512
    ss = []
    for i in range(st, N_ss):
        x = s[i*2]; y = r[i*2]
        if abs(x) > 0.2:
            v = (float(c1)*x - y) / (float(c3)*(x**3))
            if v > 0: ss.append(math.sqrt(v))
    S_ss = sum(ss)/len(ss)
    D_ss = 2.0 * (20.0 * math.log10(S_ss / float(S_safe))) - 30.0
    # True rms_full = sqrt((0.5^2 + A_f^2)/2); rms_bp = |H(f_probe)| * A_f / sqrt(2)
    rms_full = math.sqrt(0.5*(0.5*0.5 + A_f*A_f))
    # Predicted D_ss (including tiny 500 Hz leakage ~0)
    H_meas = (10.0**(D_ss / 20.0)) * rms_full / (A_f / math.sqrt(2.0))
    print(f"  f={f_probe:7.1f} Hz (A={A_f:.4f}): D_ss={D_ss:+8.4f} dB, |H|_meas={20*math.log10(H_meas):+8.4f} dB, |H|_pred={20*math.log10(H_pred):+8.4f} dB, diff={20*math.log10(H_meas/H_pred):+.4f} dB")
