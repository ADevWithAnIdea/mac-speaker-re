"""Step 92: Debug why step84 j=10 (step89 j=5) has +5 ULP error and j=1 has -3 ULP!
Test:
1) Exact power-of-2 scaling of L_s (0.5x, 1.0x, 2.0x)
2) Does the 5 ULP error happen ALREADY ON BLOCK 0..3, or only after 60 blocks of smoothing?!
   (Use k=0..59 with initial D=-33 via pre-conditioning, or measure D after 3, 5, 10, 60 blocks!)
3) Check ALL biquad implementations (vDSP_biquad, 3-tier LsmBiquad, TDF-II f32, DF-I f32, DF-II f32, f64 coeffs vs f32 coeffs) on j=0..15!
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
acc.vDSP_biquad_CreateSetup.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]; acc.vDSP_biquad_CreateSetup.restype = ctypes.c_void_p
acc.vDSP_biquad_DestroySetup.argtypes = [ctypes.c_void_p]
acc.vDSP_biquad.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.c_size_t]
acc.vDSP_vpoly.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.c_size_t, ctypes.c_size_t]
libm = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
libm.expf.argtypes = [ctypes.c_float]; libm.expf.restype = ctypes.c_float

S_safe = f32(1.0 + f32(1e-6))
c1 = u2f(0x3f818043); c3 = u2f(0x3e1d1a7f); cl = u2f(0x403dc28f)
coeffs_v = array.array("f", [-c3, 0.0, c1, 0.0])
ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]

secs = []
for order, fc, is_lp in [(4, 7000.0, False), (2, 13000.0, True)]:
    K = math.tan(math.pi * fc / 48000.0); K2 = K*K
    for s in range(order // 2):
        c = 2.0 * math.sin(math.pi * (2*s + 1) / (2.0 * order))
        d = 1.0 + c*K + K2
        b0 = (K2 if is_lp else 1.0)/d; b1 = (2.0 if is_lp else -2.0)*b0
        secs.extend([b0, b1, b0, 2.0*(K2-1.0)/d, (1.0-c*K+K2)/d])
c_arr = (ctypes.c_double * 15)(*secs)

def get_vdsp(L_arr):
    setup = acc.vDSP_biquad_CreateSetup(c_arr, 3)
    delay = (ctypes.c_float * 8)()
    xa = array.array("f", L_arr); ya = array.array("f", [0.0]*len(L_arr))
    acc.vDSP_biquad(setup, delay, as_f32_ptr(xa), 1, as_f32_ptr(ya), 1, len(L_arr))
    acc.vDSP_biquad_DestroySetup(setup)
    return ya

def find_S(sub_in, sub_r, u_guess):
    hits = []
    for ds in range(-32, 33):
        sv = u2f(u_guess+ds); isv = f32(1.0/sv)
        u = array.array("f", [max(-cl, min(cl, f32(x*sv))) for x in sub_in])
        w = array.array("f", [0.0]*len(sub_in))
        acc.vDSP_vpoly(as_f32_ptr(coeffs_v), 1, as_f32_ptr(u), 1, as_f32_ptr(w), 1, len(sub_in), 3)
        p = array.array("f", [f32(w[i]*isv) for i in range(len(sub_in))])
        if oracle.compare_f32(sub_r, p)["diffs"] == 0:
            hits.append(u_guess + ds)
    return hits

# Test 1: For step89 j=5 (step84 j=10, where f64 err = +5 ULP!), track S_err across blks 25, 30, 35, 40, 50, 59!
print("=== 1. TRACK j=5 (f64=+5 ULP) ACROSS BLOCKS 20..59 (TRANSIENT -> STEADY STATE) ===")
N_ss = 30720; kf = 107
m_tgt = 1.0 + 5 / 16.0
rat_tgt = m_tgt * (2.0**-6)
A_f = 0.5 * rat_tgt / 0.898
L_s = [f32(0.5 * math.sin(2*math.pi*5*i/512.0) + A_f * math.sin(2*math.pi*kf*i/512.0)) for i in range(N_ss)]
sig = oracle.interleave([array.array("f", L_s), array.array("f", L_s)])
r_o = oracle.run_box("ControlFreakLF", sig, 2, block_size=512, overrides=ov_sat)
ya = get_vdsp(L_s)
r512 = float(libm.expf(ctypes.c_float(f32(-512.0/4800.0))))
D = 0.0
for blk in range(60):
    s_i = blk * 512
    rf = math.sqrt(sum(L_s[i]*L_s[i] for i in range(s_i, s_i+512))/512.0)
    rb = math.sqrt(sum(ya[i]*ya[i] for i in range(s_i, s_i+512))/512.0)
    d_blk = 20.0 * math.log10(rb/(rf+1e-6)+1e-6)
    D = r512*D + (1.0-r512)*d_blk
    if blk in [22, 24, 26, 28, 30, 35, 40, 45, 50, 55, 59]:
        u64 = f2u(f32(pow(10.0, 0.5*(D+30)/20.0)*float(S_safe)))
        hits = find_S(sig[s_i*2:(s_i+512)*2], r_o[s_i*2:(s_i+512)*2], u64)
        u_ref = hits[0] if hits else 0
        D_ref = 2.0 * (20.0 * math.log10(u2f(u_ref) / float(S_safe))) - 30.0
        print(f"  blk={blk:2d}: D64={D:+.7f}, D_ref={D_ref:+.7f}, dD={D_ref-D:+.7f} dB, err_u={u64-u_ref:+3d} (hits={len(hits)})")

# Test 2: Now hold D_ref FIXED at blk 59, and test bs=64, 128, 256, 512 on the EXACT SAME steady-state signal!
print("\n=== 2. SAME STEADY-STATE SIGNAL (j=5) AT bs = 512, 256, 128, 64 ===")
for bs in [512, 256, 128, 64]:
    r_o_b = oracle.run_box("ControlFreakLF", sig, 2, block_size=bs, overrides=ov_sat)
    rb_c = float(libm.expf(ctypes.c_float(f32(-f32(bs)/4800.0))))
    D = 0.0
    for blk in range(N_ss // bs):
        s_i = blk * bs
        rf = math.sqrt(sum(L_s[i]*L_s[i] for i in range(s_i, s_i+bs))/bs)
        rb = math.sqrt(sum(ya[i]*ya[i] for i in range(s_i, s_i+bs))/bs)
        D = rb_c*D + (1.0-rb_c)*(20.0*math.log10(rb/(rf+1e-6)+1e-6))
    s_i = N_ss - bs
    u64 = f2u(f32(pow(10.0, 0.5*(D+30)/20.0)*float(S_safe)))
    hits = find_S(sig[s_i*2:(s_i+bs)*2], r_o_b[s_i*2:(s_i+bs)*2], u64)
    u_ref = hits[0] if hits else 0
    D_ref = 2.0 * (20.0 * math.log10(u2f(u_ref) / float(S_safe))) - 30.0
    print(f"  bs={bs:3d}: D64={D:+.7f}, D_ref={D_ref:+.7f}, dD={D_ref-D:+.7f} dB, err_u={u64-u_ref:+3d} (hits={len(hits)})")

# Test 3: Scale j=5 by exact 0.5x, 1.0x, 2.0x, 4.0x!
print("\n=== 3. POWER-OF-2 SCALING OF j=5 (0.5x, 1.0x, 2.0x, 4.0x) ===")
for sc in [0.5, 1.0, 2.0, 4.0]:
    L_sc = [f32(x * sc) for x in L_s]
    sig_sc = oracle.interleave([array.array("f", L_sc), array.array("f", L_sc)])
    r_sc = oracle.run_box("ControlFreakLF", sig_sc, 2, block_size=512, overrides=ov_sat)
    ya_sc = get_vdsp(L_sc)
    D = 0.0
    for blk in range(60):
        s_i = blk * 512
        rf = math.sqrt(sum(L_sc[i]*L_sc[i] for i in range(s_i, s_i+512))/512.0)
        rb = math.sqrt(sum(ya_sc[i]*ya_sc[i] for i in range(s_i, s_i+512))/512.0)
        D = r512*D + (1.0-r512)*(20.0*math.log10(rb/(rf+1e-6)+1e-6))
    s_i = N_ss - 512
    u64 = f2u(f32(pow(10.0, 0.5*(D+30)/20.0)*float(S_safe)))
    hits = find_S(sig_sc[s_i*2:(s_i+512)*2], r_sc[s_i*2:(s_i+512)*2], u64)
    u_ref = hits[0] if hits else 0
    D_ref = 2.0 * (20.0 * math.log10(u2f(u_ref) / float(S_safe))) - 30.0
    print(f"  sc={sc:3.1f}: D64={D:+.7f}, D_ref={D_ref:+.7f}, dD={D_ref-D:+.7f} dB, err_u={u64-u_ref:+3d} (hits={len(hits)})")
