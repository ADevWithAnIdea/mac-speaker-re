"""Step 87: Measure exact r_blk and D_ref(blk=0) on DC=1.5 across bs=512,256,128,64,
and test 7kHz/13kHz filter implementations (vDSP_biquad vs 3-tier LsmBiquad vs tanf/sinf f32 coeffs
vs RBJ vs biquadD) + detector d_blk/D/pow formulas against ALL targets!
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
acc.vDSP_vpoly.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.c_size_t, ctypes.c_size_t]
acc.vDSP_biquad_CreateSetup.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]; acc.vDSP_biquad_CreateSetup.restype = ctypes.c_void_p
acc.vDSP_biquad_DestroySetup.argtypes = [ctypes.c_void_p]
acc.vDSP_biquad.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.c_size_t]
libm = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
libm.expf.argtypes = [ctypes.c_float]; libm.expf.restype = ctypes.c_float
libm.tanf.argtypes = [ctypes.c_float]; libm.tanf.restype = ctypes.c_float
libm.sinf.argtypes = [ctypes.c_float]; libm.sinf.restype = ctypes.c_float
libm.cosf.argtypes = [ctypes.c_float]; libm.cosf.restype = ctypes.c_float
libm.log10f.argtypes = [ctypes.c_float]; libm.log10f.restype = ctypes.c_float
libm.powf.argtypes = [ctypes.c_float, ctypes.c_float]; libm.powf.restype = ctypes.c_float

S_safe = f32(1.0 + f32(1e-6))
c1 = u2f(0x3f818043); c3 = u2f(0x3e1d1a7f)
coeffs_v = array.array("f", [-c3, 0.0, c1, 0.0])
ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]

# Measure exact D_ref for DC=1.5 at bs=64 blks 22..29
N = 2560
s_dc = array.array("f", [1.5]*(N*2))
r_dc64 = oracle.run_box("ControlFreakLF", s_dc, 2, block_size=64, overrides=ov_sat)

secs_f64 = []
for order, fc, is_lp in [(4, 7000.0, False), (2, 13000.0, True)]:
    K = math.tan(math.pi * fc / 48000.0); K2 = K*K
    for s in range(order // 2):
        c = 2.0 * math.sin(math.pi * (2*s + 1) / (2.0 * order))
        d = 1.0 + c*K + K2
        b0 = (K2 if is_lp else 1.0)/d; b1 = (2.0 if is_lp else -2.0)*b0
        secs_f64.extend([b0, b1, b0, 2.0*(K2-1.0)/d, (1.0-c*K+K2)/d])

setup = acc.vDSP_biquad_CreateSetup((ctypes.c_double*15)(*secs_f64), 3)
delay = (ctypes.c_float*8)()
xa = array.array("f", [1.5]*N); ya = array.array("f", [0.0]*N)
acc.vDSP_biquad(setup, delay, as_f32_ptr(xa), 1, as_f32_ptr(ya), 1, N)
acc.vDSP_biquad_DestroySetup(setup)

print("=== 1. DC=1.5 bs=64: D_ref vs D_sim (f64) and consecutive r_est ===")
D_sim = 0.0
r64 = float(libm.expf(ctypes.c_float(f32(-64.0 / 4800.0))))
prev_D = None
for blk in range(30):
    st = blk * 64
    rb = math.sqrt(sum(ya[i]*ya[i] for i in range(st, st+64))/64.0)
    d_blk = 20.0 * math.log10(rb/(1.5+1e-6)+1e-6)
    D_sim = r64*D_sim + (1.0-r64)*d_blk
    if blk <= 4:
        print(f"  blk={blk}: rb={rb:.8e}, d_blk={d_blk:+.6f}, D_sim={D_sim:+.6f}")
    if 22 <= blk <= 29:
        y_ref = r_dc64[st*2]
        u0 = f2u(f32(pow(10.0, 0.5*(D_sim+30)/20.0)*float(S_safe)))
        best_u = u0
        for ds in range(-128, 129):
            sv = u2f(u0+ds); isv = f32(1.0/sv)
            u = array.array("f", [f32(1.5*sv)]); w = array.array("f", [0.0])
            acc.vDSP_vpoly(as_f32_ptr(coeffs_v), 1, as_f32_ptr(u), 1, as_f32_ptr(w), 1, 1, 3)
            if f2u(f32(w[0]*isv)) == f2u(y_ref):
                best_u = u0 + ds; break
        D_ref = 2.0 * (20.0 * math.log10(u2f(best_u) / float(S_safe))) - 30.0
        r_est = (D_ref + 120.0) / (prev_D + 120.0) if prev_D is not None else 0.0
        # Project D_ref - D_sim back to blk=0!
        dD_proj0 = (D_ref - D_sim) / (r64**blk)
        print(f"  blk={blk}: D_ref={D_ref:+.7f}, D_sim={D_sim:+.7f}, dD={D_ref-D_sim:+.7f} (proj_blk0={dD_proj0:+.6f}), r_est={r_est:.9f} (r32={r64:.9f})")
        prev_D = D_ref

print("\n=== 2. Check biquad coeff/implementation sensitivity on DC=1.5 blk 0..2 ===")
def run_tdf2_f64(x, secs):
    y = list(x)
    for s in range(len(secs)//5):
        b0, b1, b2, a1, a2 = secs[s*5:(s+1)*5]
        z1 = z2 = 0.0
        out = [0.0]*len(y)
        for i, v in enumerate(y):
            o = b0*v + z1
            z1 = b1*v - a1*o + z2
            z2 = b2*v - a2*o
            out[i] = o
        y = out
    return y

def run_tdf2_f32(x, secs):
    y = [f32(v) for v in x]
    for s in range(len(secs)//5):
        b0, b1, b2, a1, a2 = [f32(c) for c in secs[s*5:(s+1)*5]]
        z1 = z2 = f32(0.0)
        out = [0.0]*len(y)
        for i, v in enumerate(y):
            o = f32(f32(b0*v) + z1)
            z1 = f32(f32(b1*v) - f32(a1*o) + z2)
            z2 = f32(f32(b2*v) - f32(a2*o))
            out[i] = o
        y = out
    return y

# 2a. RBJ Butterworth (f64 and f32)
secs_rbj_f64 = []
secs_rbj_f32 = []
for order, fc, is_lp in [(4, 7000.0, False), (2, 13000.0, True)]:
    w0 = 2.0 * math.pi * fc / 48000.0
    cw = math.cos(w0); sw = math.sin(w0)
    w0f = f32(2.0 * f32(math.pi) * f32(fc) / f32(48000.0))
    cwf = float(libm.cosf(ctypes.c_float(w0f))); swf = float(libm.sinf(ctypes.c_float(w0f)))
    for s in range(order // 2):
        Q = 1.0 / (2.0 * math.sin(math.pi * (2*s + 1) / (2.0 * order)))
        al = sw / (2.0 * Q); a0 = 1.0 + al
        b0 = ((1.0 - cw)/2.0 if is_lp else (1.0 + cw)/2.0) / a0
        b1 = ((1.0 - cw) if is_lp else -(1.0 + cw)) / a0
        secs_rbj_f64.extend([b0, b1, b0, (-2.0*cw)/a0, (1.0-al)/a0])
        Qf = f32(Q)
        alf = f32(swf / f32(2.0 * Qf)); a0f = f32(1.0 + alf)
        b0f = f32((f32(1.0 - cwf)*0.5 if is_lp else f32(1.0 + cwf)*0.5) / a0f)
        b1f = f32((f32(1.0 - cwf) if is_lp else -f32(1.0 + cwf)) / a0f)
        secs_rbj_f32.extend([b0f, b1f, b0f, f32(f32(-2.0*cwf)/a0f), f32(f32(1.0-alf)/a0f)])

# 2b. Check DIFFERENT section order (LPF first, then HPF! Or HPF s1 then s0!)
secs_rev = secs_f64[10:15] + secs_f64[0:10]
secs_swap = secs_f64[5:10] + secs_f64[0:5] + secs_f64[10:15]

# 2c. Check 2nd-order + 2nd-order cascaded identical Butterworth (Q=0.7071 twice = LR4!) vs true Butter4!
secs_lr4 = []
for fc, is_lp in [(7000.0, False), (7000.0, False), (13000.0, True)]:
    K = math.tan(math.pi * fc / 48000.0); K2 = K*K
    c = math.sqrt(2.0)
    d = 1.0 + c*K + K2
    b0 = (K2 if is_lp else 1.0)/d; b1 = (2.0 if is_lp else -2.0)*b0
    secs_lr4.extend([b0, b1, b0, 2.0*(K2-1.0)/d, (1.0-c*K+K2)/d])

for name, y_test in [
    ("vDSP_biquad f64", list(ya[:256])),
    ("tdf2_f64 butter", run_tdf2_f64([1.5]*256, secs_f64)),
    ("tdf2_f32 butter", run_tdf2_f32([1.5]*256, secs_f64)),
    ("tdf2_f32 rbj_f32", run_tdf2_f32([1.5]*256, secs_rbj_f32)),
    ("tdf2_f32 rev(LP->HP)", run_tdf2_f32([1.5]*256, secs_rev)),
    ("tdf2_f32 swap(s1->s0)", run_tdf2_f32([1.5]*256, secs_swap)),
    ("tdf2_f64 LR4", run_tdf2_f64([1.5]*256, secs_lr4)),
]:
    D_t = 0.0
    for blk in range(4):
        st = blk*64
        rb = math.sqrt(sum(y_test[i]*y_test[i] for i in range(st, st+64))/64.0)
        d_blk = 20.0 * math.log10(rb/(1.5+1e-6)+1e-6)
        D_t = r64*D_t + (1.0-r64)*d_blk
    # compare to vDSP_biquad at blk 3
    if name == "vDSP_biquad f64": D_base3 = D_t
    print(f"  {name:22s}: D(blk=3)={D_t:+.7f}, diff_vs_vDSP={D_t - D_base3:+.7f} (proj_blk0={(D_t-D_base3)/(r64**3):+.6f})")
