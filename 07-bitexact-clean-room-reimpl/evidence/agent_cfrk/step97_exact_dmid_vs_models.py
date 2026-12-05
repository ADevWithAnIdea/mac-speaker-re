"""Step 97: Compare EXACT float32 df_fma simulation (ABOVE & BELOW) directly against oracle
on step95 Part B (kf=75..140) AND check what causes the -2.5 udB offset!
Also check DC=1.5 bs=64 blk 0..29 with float32 df_fma vs oracle!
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
libm.fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]; libm.fmaf.restype = ctypes.c_float

S_safe = f32(1.0 + f32(1e-6))
c1 = u2f(0x3f818043); c3 = u2f(0x3e1d1a7f); cl = u2f(0x403dc28f)
coeffs_v = array.array("f", [-c3, 0.0, c1, 0.0])
ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]

# Check PURE DC=0.0 -> -120 dB (wait: feed 0.5*sin(5) + A_f*sin(kf) at TWO amplitudes: 0.5 and 2.0, and check d_mid!)
secs = []
for order, fc, is_lp in [(4, 7000.0, False), (2, 13000.0, True)]:
    K = math.tan(math.pi * fc / 48000.0); K2 = K*K
    for s in range(order // 2):
        c = 2.0 * math.sin(math.pi * (2*s + 1) / (2.0 * order))
        d = 1.0 + c*K + K2
        b0 = (K2 if is_lp else 1.0)/d; b1 = (2.0 if is_lp else -2.0)*b0
        secs.extend([b0, b1, b0, 2.0*(K2-1.0)/d, (1.0-c*K+K2)/d])
c_arr = (ctypes.c_double * 15)(*secs)

# Compare d_sim across ALL biquad/RMS variants on kf=75..140 against exact oracle d_mid!
lib94 = ctypes.CDLL("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/step94_bq.dylib")
lib94.run_filter.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]

print("=== 1. EXACT d_mid vs biquad/RMS variants across kf = 75..140 ===")
for kf in [75, 85, 95, 107, 120, 130, 140]:
    rat_tgt = 10.0**(-35.0 / 20.0)
    A_f = 0.5 * rat_tgt / 0.898
    blk0 = [f32(0.5 * math.sin(2*math.pi*5*i/512.0) + A_f * math.sin(2*math.pi*kf*i/512.0)) for i in range(512)]
    L_above = blk0 * 200
    L_below = [0.0]*(100*512) + blk0 * 200
    # Oracle ABOVE & BELOW
    u_pair = []
    for L_s in [L_above, L_below]:
        sig = oracle.interleave([array.array("f", L_s), array.array("f", L_s)])
        r_o = oracle.run_box("ControlFreakLF", sig, 2, block_size=512, overrides=ov_sat)
        st = len(L_s) - 512; sub_in = sig[st*2:]; sub_r = r_o[st*2:]
        idx = max(range(512), key=lambda i: abs(blk0[i]))
        x = blk0[idx]; y = sub_r[idx*2]
        u0 = f2u(f32(math.sqrt(max(0.0, (c1*x - y)/(c3*x**3)))))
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
    D_a = 2.0*(20.0*math.log10(u2f(u_pair[0])/float(S_safe))) - 30.0
    D_b = 2.0*(20.0*math.log10(u2f(u_pair[1])/float(S_safe))) - 30.0
    D_mid = 0.5*(D_a + D_b)

    # Compare 6 filter/RMS models on steady-state block 19!
    xa = array.array("f", L_above[:20*512])
    st0 = 19*512
    subX = array.array("f", xa[st0:st0+512])
    ef_sv = ctypes.c_float(0.0); acc.vDSP_svesq(as_f32_ptr(subX), 1, ctypes.byref(ef_sv), 512)
    rf64 = math.sqrt(sum(v*v for v in subX)/512.0)
    rf32 = float(libm.sqrtf(ctypes.c_float(f32(ef_sv.value / 512.0))))
    diffs = []
    for m_id, mn in [(0,"vdsp"), (1,"vdspD"), (2,"3tier"), (3,"tdf2"), (4,"df1")]:
        ya = array.array("f", [0.0]*len(xa))
        lib94.run_filter(m_id, c_arr, 3, as_f32_ptr(xa), as_f32_ptr(ya), len(xa))
        subY = array.array("f", ya[st0:st0+512])
        eb_sv = ctypes.c_float(0.0); acc.vDSP_svesq(as_f32_ptr(subY), 1, ctypes.byref(eb_sv), 512)
        rb32 = float(libm.sqrtf(ctypes.c_float(f32(eb_sv.value / 512.0))))
        d32 = f32(20.0 * float(libm.log10f(ctypes.c_float(f32(f32(rb32/f32(rf32+f32(1e-6)))+f32(1e-6))))))
        diffs.append(f"{mn}:{(D_mid-d32)*1e6:+5.2f}")
    print(f"  kf={kf:3d}: D_mid={D_mid:+.7f} | (D_mid - d32) udB: " + "  ".join(diffs))
