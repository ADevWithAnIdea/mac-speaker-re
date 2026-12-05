import array, ctypes, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
DC = 1.0 / 65536.0
def f32(x): return struct.unpack("f", struct.pack("f", x))[0]

def eval_curve(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    def pwl(x):
        if x <= T - (M + U): return M
        if x <= T: return (-M / (M + U)) * (x - T)
        return (-(abs(T) - D) / abs(T)) * (x - T)
    u = (L - T) / 5.5
    k = int(math.floor(u))
    t = u - k
    w0 = ((1.0 - t) ** 3) / 6.0
    w1 = (3.0 * t**3 - 6.0 * t**2 + 4.0) / 6.0
    w2 = (-3.0 * t**3 + 3.0 * t**2 + 3.0 * t + 1.0) / 6.0
    w3 = (t ** 3) / 6.0
    return (w0 * pwl(T + 5.5 * (k - 1)) + w1 * pwl(T + 5.5 * k)
          + w2 * pwl(T + 5.5 * (k + 1)) + w3 * pwl(T + 5.5 * (k + 2)))

def inv_curve(g_db):
    lo, hi = -45.0, 10.0
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        if eval_curve(mid) > g_db: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

k200 = math.tan(math.pi * 200.0 / SR)
b0_200 = f32(k200 / (1.0 + k200))
a1_200 = f32((k200 - 1.0) / (1.0 + k200))

# Load native Accelerate vDSP_biquad!
accel = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
accel.vDSP_biquad_CreateSetup.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]
accel.vDSP_biquad_CreateSetup.restype = ctypes.c_void_p
accel.vDSP_biquad_DestroySetup.argtypes = [ctypes.c_void_p]
accel.vDSP_biquad.argtypes = [
    ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float), ctypes.c_long,
    ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.c_size_t
]

k80 = math.tan(math.pi * 80.0 / SR)
nm80 = 1.0 / (1.0 + math.sqrt(2.0) * k80 + k80 * k80)
# 2-section cascaded biquad: Stage 1 BS.1770 + Stage 2 80Hz Butterworth HPF
coeffs = (ctypes.c_double * 10)(
    1.53512485958697, -2.69169618940638, 1.19839281085285, -1.69065929318241, 0.73248077421585,
    nm80, -2.0 * nm80, nm80, 2.0 * (k80 * k80 - 1.0) * nm80, (1.0 - math.sqrt(2.0) * k80 + k80 * k80) * nm80
)
setup = accel.vDSP_biquad_CreateSetup(coeffs, 2)

# Also test vDSP_biquad with f32-quantized coefficients vs f64 coefficients!
coeffs_f32 = (ctypes.c_double * 10)(*[f32(c) for c in coeffs])
setup_f32 = accel.vDSP_biquad_CreateSetup(coeffs_f32, 2)

n = 16384
for freq in [100.0, 1000.0, 4000.0]:
    x = array.array("f", [0.0] * (2 * n))
    xL = (ctypes.c_float * n)()
    for i in range(n):
        v = f32(math.sin(2.0 * math.pi * freq * i / SR))
        x[2 * i] = v; x[2 * i + 1] = DC; xL[i] = v
    yr = oracle.run_box("Norm", x, 2, block_size=64)
    refs = {}
    for blk in [5, 10, 200]:
        i = blk * 64 + 32
        ur = (yr[2*i+1]/DC + a1_200*(yr[2*(i-1)+1]/DC)) / (2.0 * b0_200)
        refs[blk] = inv_curve(20.0 * math.log10(ur))
    print(f"\n=== f = {freq:.0f} Hz ===")
    for label, stp, pf_f32 in [
        ("vDSP_biquad(f64c) + f64 pf", setup, False),
        ("vDSP_biquad(f64c) + f32 pf", setup, True),
        ("vDSP_biquad(f32c) + f32 pf", setup_f32, True),
    ]:
        delay = (ctypes.c_float * 6)()
        wL = (ctypes.c_float * n)()
        # Process in 64-sample blocks with chunk_idx==1 reset!
        for pos in range(0, n, 64):
            if pos == 64:
                for k in range(6): delay[k] = 0.0
            accel.vDSP_biquad(stp, delay, ctypes.cast(ctypes.byref(xL, pos*4), ctypes.POINTER(ctypes.c_float)), 1, ctypes.cast(ctypes.byref(wL, pos*4), ctypes.POINTER(ctypes.c_float)), 1, 64)
        a_pf = f32(math.exp(-1.0 / (SR * 0.030))) if pf_f32 else math.exp(-1.0 / (SR * 0.030))
        b_pf = f32(1.0 - a_pf) if pf_f32 else (1.0 - a_pf)
        p_fast = 0.0
        L_det1 = -18.0
        o = {}
        for i in range(n):
            p = float(wL[i]) * float(wL[i])
            if pf_f32:
                p_fast = f32(f32(a_pf * p_fast) + f32(b_pf * f32(p)))
            else:
                p_fast = a_pf * p_fast + b_pf * p
            if (i & 63) == 0:
                Lf8 = 10.0 * math.log10(max(p_fast, 1e-12)) - 8.0
                if Lf8 > L_det1: L_det1 = Lf8
            if i == 5*64+63: o[5] = L_det1
            if i == 10*64+63: o[10] = L_det1
            if i == 200*64+63: o[200] = L_det1
        print(f"  {label:28s}: d5={refs[5]-o[5]:+.6f}  d10={refs[10]-o[10]:+.6f}  d200={refs[200]-o[200]:+.6f}")

accel.vDSP_biquad_DestroySetup(setup)
accel.vDSP_biquad_DestroySetup(setup_f32)
