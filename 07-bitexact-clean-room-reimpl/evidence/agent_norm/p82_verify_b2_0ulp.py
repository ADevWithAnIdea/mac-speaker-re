import array, ctypes, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
def f32(x): return struct.unpack("f", struct.pack("f", x))[0]
def pwl_d(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    if L <= T - (M + U): return M
    if L <= T: return -(M / (M + U)) * (L - T)
    return -((abs(T) - D) / abs(T)) * (L - T)
def bsp3_d(u):
    a = abs(u)
    if a < 1.0: return (2.0/3.0) - a*a + 0.5*a*a*a
    if a < 2.0: t = 2.0 - a; return (t*t*t)/6.0
    return 0.0
def eval_d(L):
    h = 5.5; T = -12.0; k0 = int(math.floor((L - T) / h))
    return sum(pwl_d(T + k*h) * bsp3_d((L - (T + k*h)) / h) for k in range(k0 - 1, k0 + 3))
def inv_curve(g_db):
    lo, hi = -45.0, 10.0
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        if eval_d(mid) > g_db: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

def get_L512(x, y, b):
    s0 = b * 512 + 384; s1 = (b + 1) * 512
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-5]
    if len(gs) < 10: return None
    gs.sort()
    return inv_curve(20.0 * math.log10(max(gs[len(gs)//2], 1e-12)))

accel = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
accel.vDSP_biquad_CreateSetup.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]
accel.vDSP_biquad_CreateSetup.restype = ctypes.c_void_p
accel.vDSP_biquad.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.c_size_t]

k80 = math.tan(math.pi * 80.0 / SR); nm80 = 1.0 / (1.0 + math.sqrt(2.0)*k80 + k80*k80)
coeffs = (ctypes.c_double * 10)(*[f32(v) for v in (
    1.53512485958697, -2.69169618940638, 1.19839281085285, -1.69065929318241, 0.73248077421585,
    nm80, -2.0*nm80, nm80, 2.0*(k80*k80-1.0)*nm80, (1.0-math.sqrt(2.0)*k80+k80*k80)*nm80
)])
stp = accel.vDSP_biquad_CreateSetup(coeffs, 2)

def compute_pf512(x, n_frames, phase=0):
    dly0 = (ctypes.c_float * 6)(); dly1 = (ctypes.c_float * 6)()
    a_pf = f32(math.exp(-1.0 / (SR * 0.030))); b_pf = f32(1.0 - a_pf)
    pf = 0.0
    out = []
    for pos in range(0, n_frames - 511, 512):
        if pos == 512:
            for k in range(6): dly0[k] = 0.0; dly1[k] = 0.0
        xL = (ctypes.c_float * 512)(*[x[2*(pos+i)] for i in range(512)])
        xR = (ctypes.c_float * 512)(*[x[2*(pos+i)+1] for i in range(512)])
        wL = (ctypes.c_float * 512)(); wR = (ctypes.c_float * 512)()
        accel.vDSP_biquad(stp, dly0, xL, 1, wL, 1, 512)
        accel.vDSP_biquad(stp, dly1, xR, 1, wR, 1, 512)
        for i in range(512):
            p = f32(f32(wL[i]*wL[i]) + f32(wR[i]*wR[i]))
            pf = f32(f32(a_pf * pf) + f32(b_pf * p))
            if i == phase:
                out.append(pf)
    return out

# Test 1: -12 dBFS attack (b=48..62)
N2 = SR * 2
x2 = array.array("f", [0.0]*(2*N2))
for i in range(N2):
    v = f32(math.sin(2.0*math.pi*1000.0*i/SR) * 0.25)
    x2[2*i] = v; x2[2*i+1] = v
y_ref2 = oracle.run_box("Norm", x2, 2, block_size=512)
ref2 = [get_L512(x2, y_ref2, b) for b in range(65)]

for win_len in [94, 95, 96, 97]:
    for phase in [0, 511]:
        pf5 = compute_pf512(x2, N2, phase=phase)
        p_init = 10.0**(-18.0/10.0)
        med = [p_init] * win_len
        L_det2 = -18.0
        errs = []
        for b in range(65):
            med[b % win_len] = pf5[b]
            s = sorted(med)
            pm = s[win_len // 2]
            Lm5 = 10.0 * math.log10(max(pm, 1e-12)) - 5.0
            if Lm5 > L_det2: L_det2 = Lm5
            if 50 <= b <= 62:
                errs.append(ref2[b] - L_det2)
        print(f"  ATTACK win={win_len} phase={phase:3d}: max_err={max(abs(e) for e in errs):.6f} dB | b51..56={[round(e,5) for e in errs[1:7]]}")

# Print exact b=50..62 for best!
pf5 = compute_pf512(x2, N2, phase=0)
med = [10.0**(-18.0/10.0)] * 95
L_det2 = -18.0
print("\n  Exact block-by-block win=95, phase=0:")
for b in range(63):
    med[b % 95] = pf5[b]
    pm = sorted(med)[47]
    Lm5 = 10.0 * math.log10(max(pm, 1e-12)) - 5.0
    if Lm5 > L_det2: L_det2 = Lm5
    if 49 <= b <= 62:
        print(f"    b={b:2d}: ref={ref2[b]:10.6f} pred={L_det2:10.6f} err={ref2[b]-L_det2:+.6f} dB")
