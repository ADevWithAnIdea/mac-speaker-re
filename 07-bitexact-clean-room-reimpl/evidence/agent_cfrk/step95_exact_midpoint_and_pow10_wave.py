"""Step 95: Use the EXACT symmetric hysteresis midpoint (D_ABOVE + D_BELOW)/2 at bs=512
across 16 values of D in [-39.5, -30.5] to simultaneously expose:
  A) The exact s_db -> S error wave (comparing S_ABOVE & S_BELOW to powf(10, 0.5*(D+30)/20)*S_safe
     at the exact float32 D values that have gap = 8 D-ULP!)
  B) The exact d_oracle - d_sim(vDSP_biquad + log10f) curve vs rat AND vs frequency!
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
acc.vDSP_svesq.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]

libm = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
for fn in ["expf", "log10f", "sqrtf", "exp2f"]:
    f = getattr(libm, fn); f.argtypes = [ctypes.c_float]; f.restype = ctypes.c_float
libm.powf.argtypes = [ctypes.c_float, ctypes.c_float]; libm.powf.restype = ctypes.c_float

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

def probe_hysteresis(D_tgt, kf=107):
    rat_tgt = 10.0**(D_tgt / 20.0)
    A_f = 0.5 * rat_tgt / 0.898
    blk0 = [f32(0.5 * math.sin(2*math.pi*5*i/512.0) + A_f * math.sin(2*math.pi*kf*i/512.0)) for i in range(512)]
    L_above = blk0 * 200
    L_below = [0.0]*(100*512) + blk0 * 200
    # Compute exact steady-state d_sim
    setup = acc.vDSP_biquad_CreateSetup(c_arr, 3)
    delay = (ctypes.c_float*8)()
    xa = array.array("f", L_above[:20*512]); ya = array.array("f", [0.0]*(20*512))
    acc.vDSP_biquad(setup, delay, as_f32_ptr(xa), 1, as_f32_ptr(ya), 1, 20*512)
    acc.vDSP_biquad_DestroySetup(setup)
    st0 = 19*512
    rf = math.sqrt(sum(xa[i]*xa[i] for i in range(st0, st0+512))/512.0)
    rb = math.sqrt(sum(ya[i]*ya[i] for i in range(st0, st0+512))/512.0)
    d_sim = 20.0 * math.log10(rb/(rf+1e-6) + 1e-6)

    u_pair = []
    for L_s in [L_above, L_below]:
        sig = oracle.interleave([array.array("f", L_s), array.array("f", L_s)])
        r_o = oracle.run_box("ControlFreakLF", sig, 2, block_size=512, overrides=ov_sat)
        st = len(L_s) - 512; sub_in = sig[st*2:]; sub_r = r_o[st*2:]
        u0 = f2u(f32(pow(10.0, 0.5*(d_sim+30.0)/20.0)*float(S_safe)))
        u_ref = u0
        for ds in range(-64, 65):
            sv = u2f(u0+ds); isv = f32(1.0/sv)
            u = array.array("f", [max(-cl, min(cl, f32(v*sv))) for v in sub_in])
            w = array.array("f", [0.0]*1024)
            acc.vDSP_vpoly(as_f32_ptr(coeffs_v), 1, as_f32_ptr(u), 1, as_f32_ptr(w), 1, 1024, 3)
            p = array.array("f", [f32(w[i]*isv) for i in range(1024)])
            if oracle.compare_f32(sub_r, p)["diffs"] == 0:
                u_ref = u0 + ds; break
        u_pair.append(u_ref)
    D_a = 2.0 * (20.0 * math.log10(u2f(u_pair[0]) / float(S_safe))) - 30.0
    D_b = 2.0 * (20.0 * math.log10(u2f(u_pair[1]) / float(S_safe))) - 30.0
    D_mid = 0.5 * (D_a + D_b)
    # Find nearest float32 to D_mid -> D_f32_mid, then check D_a_f32 = D_mid + 4 ULP, D_b_f32 = D_mid - 4 ULP!
    uD_mid = f2u(f32(D_mid))
    # Recall negative float32: smaller uint32 = MORE POSITIVE (ABOVE), larger uint32 = MORE NEGATIVE (BELOW)
    D_a_pred = u2f(uD_mid - 4)
    D_b_pred = u2f(uD_mid + 4)
    uS_a_pred = f2u(f32(float(libm.powf(ctypes.c_float(10.0), ctypes.c_float(f32(f32(0.5*f32(D_a_pred+30.0))/20.0)))) * float(S_safe)))
    uS_b_pred = f2u(f32(float(libm.powf(ctypes.c_float(10.0), ctypes.c_float(f32(f32(0.5*f32(D_b_pred+30.0))/20.0)))) * float(S_safe)))
    return d_sim, D_mid, (D_a - D_b)*1e6, uS_a_pred - u_pair[0], uS_b_pred - u_pair[1], (D_mid - d_sim)*1e6

print("=== PART A: SWEEP D in [-39.5, -30.5] AT FIXED f = 10031.25 Hz (kf=107) ===")
for i in range(19):
    D_tgt = -30.5 - i * 0.5
    d_sim, D_mid, gap, ea, eb, err_mid = probe_hysteresis(D_tgt, kf=107)
    s_db = 0.5 * (D_mid + 30.0)
    print(f"  D={D_mid:+8.4f} s_db={s_db:+7.4f} | gap={gap:5.2f} udB | S_powf_err=(A:{ea:+2d}, B:{eb:+2d}) | d_mid - d_sim = {err_mid:+7.2f} udB")

print("\n=== PART B: SWEEP FREQUENCY kf AT FIXED D ~ -35.0 dB ===")
for kf in [75, 85, 95, 107, 120, 130, 140]:
    f_hz = kf * 48000.0 / 512.0
    d_sim, D_mid, gap, ea, eb, err_mid = probe_hysteresis(-35.0, kf=kf)
    print(f"  kf={kf:3d} ({f_hz:7.1f} Hz): D_mid={D_mid:+8.4f} | gap={gap:5.2f} udB | S_powf_err=(A:{ea:+2d}, B:{eb:+2d}) | d_mid - d_sim = {err_mid:+7.2f} udB")
