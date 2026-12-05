"""Step 93: Fine scan of (D_ref - D64) across 32 fine points in m in [1.0, 1.125] (step 1/256)
to reveal the EXACT shape of d_blk_oracle(rat) - 20*log10(rat) (sawtooth LUT vs polynomial vs float32 rounding)!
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

# Use ONLY 1 block of 512 repeated 60 times (fast!) with 1.0*sin(5) + A_f*sin(107)
N_ss = 30720; kf = 107
r512 = float(libm.expf(ctypes.c_float(f32(-512.0/4800.0))))
sin5 = [math.sin(2*math.pi*5*i/512.0) for i in range(512)]
sin107 = [math.sin(2*math.pi*kf*i/512.0) for i in range(512)]

for j in range(32):
    m_tgt = 1.28 + j * 0.0025 # 1.2800 .. 1.3575 (fine scan around j=5 where err was -6.8e-6 dB!)
    rat_tgt = m_tgt * (2.0**-6)
    A_f = 0.5 * rat_tgt / 0.898
    blk1 = [f32(0.5 * sin5[i] + A_f * sin107[i]) for i in range(512)]
    L_s = blk1 * 60
    sig = oracle.interleave([array.array("f", L_s), array.array("f", L_s)])
    r_o = oracle.run_box("ControlFreakLF", sig, 2, block_size=512, overrides=ov_sat)

    setup = acc.vDSP_biquad_CreateSetup(c_arr, 3)
    delay = (ctypes.c_float*8)()
    xa = array.array("f", L_s); ya = array.array("f", [0.0]*N_ss)
    acc.vDSP_biquad(setup, delay, as_f32_ptr(xa), 1, as_f32_ptr(ya), 1, N_ss)
    acc.vDSP_biquad_DestroySetup(setup)
    D = 0.0
    for blk in range(60):
        s_i = blk * 512
        rf = math.sqrt(sum(L_s[i]*L_s[i] for i in range(s_i, s_i+512))/512.0)
        rb = math.sqrt(sum(ya[i]*ya[i] for i in range(s_i, s_i+512))/512.0)
        rat = rb/(rf+1e-6)+1e-6
        D = r512*D + (1.0-r512)*(20.0*math.log10(rat))
    st = N_ss - 512; sub_in = sig[st*2:]; sub_r = r_o[st*2:]
    u64 = f2u(f32(pow(10.0, 0.5*(D+30.0)/20.0)*float(S_safe)))
    u_ref = u64
    for ds in range(-16, 17):
        sv = u2f(u64+ds); isv = f32(1.0/sv)
        u = array.array("f", [max(-cl, min(cl, f32(x*sv))) for x in sub_in])
        w = array.array("f", [0.0]*1024)
        acc.vDSP_vpoly(as_f32_ptr(coeffs_v), 1, as_f32_ptr(u), 1, as_f32_ptr(w), 1, 1024, 3)
        p = array.array("f", [f32(w[i]*isv) for i in range(1024)])
        if oracle.compare_f32(sub_r, p)["diffs"] == 0:
            u_ref = u64 + ds; break
    D_ref = 2.0 * (20.0 * math.log10(u2f(u_ref) / float(S_safe))) - 30.0
    dD = (D_ref - D) * 1e6 # micro-dB!
    bar = "#" * int(abs(dD) * 2)
    sgn = "+" if dD >= 0 else "-"
    print(f"j={j:2d} m={rat*(2**6):.5f} D={D:+.5f} err_u={u64-u_ref:+3d} dD={dD:+6.2f} udB | {sgn}{bar}")
