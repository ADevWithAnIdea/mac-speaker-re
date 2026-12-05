"""Step 58:
1) Measure r_ex and d_floor to 8+ digits using DC = 1.5 at bs = 512, 256, 128!
2) Compare exact sample-by-sample simulation vs oracle on 500Hz+10kHz sine AND on system_sounds LF blk 0..11!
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
acc.vDSP_biquad_CreateSetup.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]
acc.vDSP_biquad_CreateSetup.restype = ctypes.c_void_p
acc.vDSP_biquad_DestroySetup.argtypes = [ctypes.c_void_p]
acc.vDSP_biquad.argtypes = [
    ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float), ctypes.c_long,
    ctypes.POINTER(ctypes.c_float), ctypes.c_long,
    ctypes.c_size_t,
]

S_safe = f32(1.0 + f32(1e-6))       # 0x3f800008
inv_S  = f32(1.0 / S_safe)          # 0x3f7ffff0
c1     = u2f(0x3f818043)
c3     = u2f(0x3e1d1a7f)
cl     = u2f(0x403dc28f)
ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]

def eval_vpoly_1(x, sv, isv):
    u = f32(x * sv)
    if u > cl: u = cl
    elif u < -cl: u = -cl
    coeffs = array.array("f", [-c3, 0.0, c1, 0.0])
    ua = array.array("f", [u]); wa = array.array("f", [0.0])
    acc.vDSP_vpoly(as_f32_ptr(coeffs), 1, as_f32_ptr(ua), 1, as_f32_ptr(wa), 1, 1, 3)
    return f32(wa[0] * isv)

# =========================================================================
# 1. DC = 1.5 PROBE -> 8-DIGIT r_ex & d_floor AT bs = 512, 256, 128!
# =========================================================================
print("=== 1. DC = 1.5 PROBE (8-DIGIT r_ex & d_floor) ===")
N = 4096
s_dc = array.array("f", [1.5]*(N*2))
for bs in [512, 256, 128]:
    r = oracle.run_box("ControlFreakLF", s_dc, 2, block_size=bs, overrides=ov_sat)
    Ds = []
    for blk in range(1, N // bs):
        y = r[blk * bs * 2]
        v = (float(c1)*1.5 - y) / (float(c3) * (1.5**3))
        if v <= 0: continue
        S_est = math.sqrt(v)
        u0 = f2u(f32(S_est))
        best_u = u0
        for ds in range(-16, 17):
            sv = u2f(u0 + ds); isv = f32(1.0 / sv)
            if f2u(eval_vpoly_1(1.5, sv, isv)) == f2u(y):
                best_u = u0 + ds; break
        S_ex = u2f(best_u)
        s_db = 20.0 * math.log10(S_ex / float(S_safe))
        if -4.95 < s_db < -0.05:
            D_ex = 2.0 * s_db - 30.0
            Ds.append((blk, D_ex, best_u))
            print(f"  DC=1.5 bs={bs:3d} blk={blk:2d}: D_ex={D_ex:+.7f} dB (S={hex(best_u)})")
    for j in range(len(Ds) - 2):
        b0, d0, _ = Ds[j]; b1, d1, _ = Ds[j+1]; b2, d2, _ = Ds[j+2]
        if b1 == b0 + 1 and b2 == b1 + 1:
            r_ex = (d2 - d1) / (d1 - d0)
            df_ex = (d1 - r_ex * d0) / (1.0 - r_ex)
            r_exp = math.exp(-bs / 4800.0)
            tau_ex = -bs / (48000.0 * math.log(r_ex))
            print(f"    -> bs={bs} blks {b0}..{b2}: r_ex={r_ex:.10f} (exp={r_exp:.10f}, diff={r_ex-r_exp:+.3e}), tau={tau_ex:.8f}, d_floor={df_ex:+.6f} dB")

# =========================================================================
# 2. CHECK D_ex ON DC=1.5 AT bs=512 (blk 2 & 3) AND COMPARE WITH OUR EXACT DETECTOR!
# =========================================================================
print("\n=== 2. EXACT SIM VS ORACLE ON DC=1.5 (bs=256) AND 500Hz+10kHz (bs=512) ===")
def butter_secs():
    secs = []
    for order, fc, is_lp in [(4, 7000.0, False), (2, 13000.0, True)]:
        K = math.tan(math.pi * fc / 48000.0); K2 = K*K
        for s in range(order // 2):
            c = 2.0 * math.sin(math.pi * (2*s + 1) / (2.0 * order))
            d = 1.0 + c*K + K2
            b0 = (K2 if is_lp else 1.0) / d
            b1 = (2.0 if is_lp else -2.0) * b0
            a1 = 2.0 * (K2 - 1.0) / d
            a2 = (1.0 - c*K + K2) / d
            secs.append((b0, b1, b0, a1, a2))
    return secs

def run_det(L, R, bs, eps_bp=1e-12, eps_full=1e-6, d_floor=-120.0):
    secs = butter_secs()
    c = (ctypes.c_double * (5 * len(secs)))(*[v for sec in secs for v in sec])
    def filt(x_arr):
        setup = acc.vDSP_biquad_CreateSetup(c, len(secs))
        delay = (ctypes.c_float * (2 * len(secs) + 2))()
        xa = array.array("f", x_arr); ya = array.array("f", [0.0]*len(x_arr))
        acc.vDSP_biquad(setup, delay, as_f32_ptr(xa), 1, as_f32_ptr(ya), 1, len(x_arr))
        acc.vDSP_biquad_DestroySetup(setup)
        return list(ya)
    bL = filt(L); bR = filt(R)
    D = 0.0
    r = math.exp(-bs / 4800.0)
    out = []
    for blk in range(len(L) // bs):
        st = blk * bs
        ef = sum(L[i]*L[i] + R[i]*R[i] for i in range(st, st+bs))
        eb = sum(bL[i]*bL[i] + bR[i]*bR[i] for i in range(st, st+bs))
        rf = math.sqrt(ef / (2*bs)); rb = math.sqrt(eb / (2*bs))
        rat = (rb + eps_bp) / (rf + eps_full)
        d_blk = max(d_floor, 20.0 * math.log10(max(rat, 1e-6)))
        D = r * D + (1.0 - r) * d_blk
        out.append((d_blk, D, rf, rb))
    return out

# Run on DC = 1.5, bs = 256!
det_dc = run_det([1.5]*2560, [1.5]*2560, 256)
for blk in range(8):
    db, D, rf, rb = det_dc[blk]
    print(f"  SIM DC=1.5 bs=256 blk {blk}: rf={rf:.4f}, rb={rb:.3e}, d_blk={db:+.6f} dB, D={D:+.7f} dB")

# Run on 500 Hz (0.5) + 10 kHz (0.01) for 20 blocks of 512, compare blk 10..19 exact D_ref vs D_sim!
N_s = 10240
L_s = [f32(0.5*math.sin(2*math.pi*500*i/48000) + 0.01*math.sin(2*math.pi*10000*i/48000)) for i in range(N_s)]
s_s = oracle.interleave([array.array("f", L_s), array.array("f", L_s)])
r_s = oracle.run_box("ControlFreakLF", s_s, 2, block_size=512, overrides=ov_sat)
det_s = run_det(L_s, L_s, 512)
print("\n  500Hz(0.5) + 10kHz(0.01), bs=512 (blks 15..19):")
for blk in range(15, 20):
    st = blk * 512
    ss = []
    for i in range(st, st+512):
        x = L_s[i]; y = r_s[i*2]
        if abs(x) > 0.25:
            v = (float(c1)*x - y) / (float(c3)*(x**3))
            if v > 0: ss.append(math.sqrt(v))
    u0 = f2u(f32(sum(ss)/len(ss)))
    best = (9999, u0)
    for ds in range(-16, 17):
        sv = u2f(u0+ds); isv = f32(1.0/sv)
        d = sum(1 for i in range(st, st+512) if f2u(eval_vpoly_1(L_s[i], sv, isv)) != f2u(r_s[i*2]))
        if d < best[0]: best = (d, u0+ds)
    S_ex = u2f(best[1])
    D_ex = 2.0*(20.0*math.log10(S_ex / float(S_safe))) - 30.0
    db, D_sim, _, _ = det_s[blk]
    print(f"    blk {blk:2d}: diffs={best[0]:2d}/512, D_ex={D_ex:+.7f}, D_sim={D_sim:+.7f}, err={D_sim-D_ex:+.7f} dB (d_blk={db:+.6f})")
