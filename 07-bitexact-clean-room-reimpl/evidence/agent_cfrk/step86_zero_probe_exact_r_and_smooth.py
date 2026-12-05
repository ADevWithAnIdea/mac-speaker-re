"""Step 86: ZERO-FILTER-INTERFERENCE exact measurement of detector r_blk, D arithmetic, and pow10!
Feed ALL ZEROS for blocks 0..k-1, then 1 block of DC=1.5 (where HPF transient only enters block k,
wait - even better: check if detector updates BEFORE or AFTER shaping, AND feed tiny/DC probes!)
Wait: if we feed 1 block of 1.5 at block k, the HPF step response IS in block k!
Instead, feed a tiny 100 Hz sine or DC=1.0 only in the LAST block? Wait: at 100 Hz, 7kHz 4th-order HPF
attenuates by (100/7000)^4 = 4e-8, so rb < 4e-8 << 1e-6! Even better: feed 1e-4 DC? No, we need large
amplitude (>= 0.5) in the probe block so y = c1*x - c3*x^3 has huge cubic sensitivity to S (1 ULP of S = 1+ ULP of y)!
Wait: if we feed ZERO for blocks 0..k-1, and in block k we feed a smooth half-cosine or 100 Hz sine of amp 2.0:
Wait — a 1-period 48000/512 = 93.75 Hz sine (smooth from 0!) has almost ZERO 7kHz energy!
Actually, even simpler: feed ZERO for blocks 0..29 at bs=64, and at blk=22..30 feed a single-block 100 Hz sine? No, each run is independent!
For each k in [20..30]: run oracle on [0.0]*(k*64) + [2.0]*64? Wait: [2.0]*64 has a step at sample 0 of block k!
What if we just feed [0.0] for blocks 0..k-1, and in block k feed 2.0 * sin(2*pi*i/bs) (smooth, C^0, tiny 7kHz) OR
feed [0.0] for blocks 0..k-1, and at block k use bs=512 with 2.0 * (1 - cos(2*pi*i/512))/2 (Hann window! C^1 smooth, 7kHz energy is < 1e-12!!)?!
YES!! A Hann window in block k has ZERO 7k..13k energy (< 1e-10), so rb = 0.0000000000, rat = 1e-6 EXACTLY, d_blk = -120.0 EXACTLY!!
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
libm = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
libm.expf.argtypes = [ctypes.c_float]; libm.expf.restype = ctypes.c_float
libm.powf.argtypes = [ctypes.c_float, ctypes.c_float]; libm.powf.restype = ctypes.c_float
libm.fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]; libm.fmaf.restype = ctypes.c_float

S_safe = f32(1.0 + f32(1e-6))
c1 = u2f(0x3f818043); c3 = u2f(0x3e1d1a7f); cl = u2f(0x403dc28f)
coeffs_v = array.array("f", [-c3, 0.0, c1, 0.0])
ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]

def probe_pure_silence_then_hann(bs, k_list):
    """Feed k blocks of 0.0, then 1 block of 1.5 * Hann^2 (C^3 smooth, ZERO 7k..13k energy!)."""
    hann = [f32(1.5 * (0.5 * (1.0 - math.cos(2.0 * math.pi * i / bs)))**2) for i in range(bs)]
    hann2 = oracle.interleave([array.array("f", hann), array.array("f", hann)])
    res = {}
    for k in k_list:
        sig = array.array("f", [0.0] * (k * bs * 2))
        sig.extend(hann2)
        out = oracle.run_box("ControlFreakLF", sig, 2, block_size=bs, overrides=ov_sat)
        sub_r = out[k*bs*2:]
        D_g = -120.0 * (1.0 - math.exp(-(k+1)*bs / 4800.0))
        u0 = f2u(f32(pow(10.0, 0.5*(D_g+30)/20.0) * float(S_safe)))
        best = (99999, u0)
        for ds in range(-128, 129):
            sv = u2f(u0+ds); isv = f32(1.0/sv)
            u = array.array("f", [max(-cl, min(cl, f32(x*sv))) for x in hann2])
            w = array.array("f", [0.0]*len(hann2))
            acc.vDSP_vpoly(as_f32_ptr(coeffs_v), 1, as_f32_ptr(u), 1, as_f32_ptr(w), 1, len(hann2), 3)
            p = array.array("f", [f32(w[i]*isv) for i in range(len(hann2))])
            dc = oracle.compare_f32(sub_r, p)["diffs"]
            if dc < best[0]: best = (dc, u0+ds)
            if dc == 0: break
        res[k] = (best[1], best[0], D_g)
    return res

for bs, ks in [(512, [2, 3]), (256, [5, 6, 7]), (128, [10, 11, 12, 13, 14]), (64, [21, 22, 23, 24, 25, 26, 27, 28, 29])]:
    print(f"\n=== PURE SILENCE (rat=1e-6 EXACT, d_blk=-120.0 EXACT) at bs = {bs} ===")
    res = probe_pure_silence_then_hann(bs, ks)
    r_f64 = math.exp(-bs / 4800.0)
    r_f32 = float(libm.expf(ctypes.c_float(f32(-f32(bs) / f32(4800.0)))))
    r_1s  = float(libm.expf(ctypes.c_float(f32(-1.0 / 4800.0))))
    for k in ks:
        u_ref, dc, _ = res[k]
        # Compute D under multiple exact hypotheses
        D_f64 = -120.0 * (1.0 - r_f64**(k+1))
        # f64 loop with r_f32
        D_r32_f64 = 0.0
        for _ in range(k+1): D_r32_f64 = r_f32 * D_r32_f64 + (1.0 - r_f32) * (-120.0)
        # f32 loop with r_f32 (mul_add, fma1, diff_fma, d_sub_rf)
        D_m = D_f1 = D_df = D_drf = f32(0.0)
        omr = f32(1.0 - r_f32)
        for _ in range(k+1):
            D_m   = f32(f32(r_f32 * D_m) + f32(omr * f32(-120.0)))
            D_f1  = float(libm.fmaf(ctypes.c_float(r_f32), ctypes.c_float(D_f1), ctypes.c_float(f32(omr * f32(-120.0)))))
            D_df  = float(libm.fmaf(ctypes.c_float(omr), ctypes.c_float(f32(-120.0 - D_df)), ctypes.c_float(D_df)))
            D_drf = float(libm.fmaf(ctypes.c_float(r_f32), ctypes.c_float(f32(D_drf - f32(-120.0))), ctypes.c_float(-120.0)))
        # sample-by-sample f32 loop with r_1s!
        D_1s = f32(0.0); omr1 = f32(1.0 - r_1s)
        for _ in range((k+1)*bs):
            D_1s = float(libm.fmaf(ctypes.c_float(r_1s), ctypes.c_float(D_1s), ctypes.c_float(f32(omr1 * f32(-120.0)))))
        def to_u(Dv):
            return f2u(f32(pow(10.0, 0.5*(Dv+30.0)/20.0) * float(S_safe)))
        def to_u_f32(Dv):
            s_db = f32(0.5 * f32(Dv + 30.0))
            return f2u(f32(float(libm.powf(ctypes.c_float(10.0), ctypes.c_float(f32(s_db / 20.0)))) * float(S_safe)))
        D_ref = 2.0 * (20.0 * math.log10(u2f(u_ref) / float(S_safe))) - 30.0
        print(f"  k={k:2d} (dc={dc}): D_ref={D_ref:+10.6f} | err_u: f64={to_u(D_f64)-u_ref:+3d} r32_f64={to_u(D_r32_f64)-u_ref:+3d} "
              f"f32_m={to_u_f32(D_m)-u_ref:+3d} f32_f1={to_u_f32(D_f1)-u_ref:+3d} f32_df={to_u_f32(D_df)-u_ref:+3d} "
              f"f32_drf={to_u_f32(D_drf)-u_ref:+3d} 1s={to_u_f32(D_1s)-u_ref:+4d} | dD_f64={D_ref-D_f64:+.7f}")
