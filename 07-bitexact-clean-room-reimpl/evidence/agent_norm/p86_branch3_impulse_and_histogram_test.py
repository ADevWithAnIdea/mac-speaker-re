import array, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
def eval_d(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    def pwl(x):
        if x <= T - (M + U): return M
        if x <= T: return (-M / (M + U)) * (x - T)
        return (-(abs(T) - D) / abs(T)) * (x - T)
    u = (L - T) / 5.5; k = int(math.floor(u)); t = u - k
    w0 = ((1.0 - t)**3)/6.0; w1 = (3*t**3 - 6*t**2 + 4)/6.0
    w2 = (-3*t**3 + 3*t**2 + 3*t + 1)/6.0; w3 = (t**3)/6.0
    return w0*pwl(T+5.5*(k-1)) + w1*pwl(T+5.5*k) + w2*pwl(T+5.5*(k+1)) + w3*pwl(T+5.5*(k+2))
def inv_curve(g_db):
    lo, hi = -45.0, 10.0
    for _ in range(55):
        mid = 0.5*(lo+hi)
        if eval_d(mid) > g_db: lo = mid
        else: hi = mid
    return 0.5*(lo+hi)
def get_L512(x, y, b):
    s0 = b*512 + 384; s1 = (b+1)*512
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-5]
    if len(gs) < 10: return None
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))

# === TEST 1: EQUAL MEAN POWER (-20 dBFS), DIFFERENT DUTY CYCLE (0.05, 0.1, 0.25, 0.5, 1.0) ON 1.0s PERIOD ===
# Base floor = -35 dBFS (for measuring L_eff during off phase!). Period = 1.0 s, duration = 20 s.
print("=== 1. EQUAL MEAN POWER (-20 dBFS) WITH DIFFERENT DUTY CYCLES (Period = 1.0 s, T = 20 s) ===")
N = SR * 20
a_flr = 10.0**(-35.0/20.0)
for duty in [0.05, 0.10, 0.25, 0.50, 0.75, 1.00]:
    # Peak amplitude so duty * a_pk^2 = 10^(-20/10) => a_pk = 10^(-10/20) / sqrt(duty)
    a_pk = 10.0**(-20.0/20.0) / math.sqrt(duty)
    x = array.array("f", [0.0]*(2*N))
    for i in range(N):
        amp = a_pk if (i % SR) < int(SR * duty) else a_flr
        v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
        x[2*i] = v; x[2*i+1] = v
    y = oracle.run_box("Norm", x, 2, block_size=512)
    # Measure L at t = 18.95 s (end of off phase, where D1 & D2 have released -> pure D3!)
    b_off = int(18.95 * SR) // 512
    b_on  = int(19.00 * SR + int(SR * duty * 0.5)) // 512
    print(f"  duty={duty:4.2f} (pk={20*math.log10(a_pk):+6.2f} dBFS): L_off={get_L512(x,y,b_off):8.4f}  L_on={get_L512(x,y,b_on):8.4f}")

# === TEST 2: HISTOGRAM BIN QUANTIZATION CHECK (-14.0 10s -> L2 10s, p28=-25, fine 0.1 dB grid!) ===
print("\n=== 2. HISTOGRAM BIN QUANTIZATION CHECK (-14 10s -> L2 8s, p28=-25, fine 0.1 dB grid) ===")
N2 = SR * 18
a14 = 10.0**(-14.0/20.0)
prev_L = None
for idx in range(11):
    L2 = -17.0 - 0.1 * idx
    a2 = 10.0**(L2/20.0)
    x = array.array("f", [0.0]*(2*N2))
    for i in range(N2):
        amp = a14 if i < SR*10 else a2
        v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
        x[2*i] = v; x[2*i+1] = v
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -25.0)])
    Lv = get_L512(x, y, int(17.5 * SR) // 512)
    dL = (Lv - prev_L) if prev_L is not None else 0.0
    print(f"  L2={L2:6.2f}: L(+7.5s)={Lv:9.5f}  diff={dL:+.5f}")
    prev_L = Lv

# === TEST 3: UNCLAMPED STEP-UP (-18 -> -16 dBFS) vs STEP-DOWN (-14 -> -16 dBFS) ===
# Trick to get unclamped step-up: play -18 with brief +4 dB spikes? No, just compare -20 (10s) -> -17 (10s) vs -20 -> -15!
print("\n=== 3. HISTOGRAM BIN CHECK ON CONSTANT STEADY NOISE vs SINE AT -14 -> -18.0 (p28=-25) ===")
# Check single 4096-block impulse of -10 dBFS inside -18 dBFS steady stream!
# Start p28=-25, play -18 dBFS for 10s (Wait: -18 from -25 rises to -19.342 due to L_up_cap!)
# Start p28=-14, play -18 dBFS for 15s (falls unclamped to -18.000!), THEN inject K=1, 2, 4, 8 blocks of -12 dBFS at t=15s!
for K in [1, 2, 4, 8]:
    N3 = SR * 22
    a18 = 10.0**(-18.0/20.0); a12 = 10.0**(-12.0/20.0)
    x = array.array("f", [0.0]*(2*N3))
    i0 = SR * 15; i1 = i0 + K * 4096
    for i in range(N3):
        amp = a12 if i0 <= i < i1 else a18
        v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
        x[2*i] = v; x[2*i+1] = v
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    k0 = i0 // 4096
    pts = [f"+{dk:2d}:{get_L512(x, y, (k0+dk)*8):7.3f}" for dk in [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 36, 48]]
    print(f"  K={K} blks of -12dBFS in -18dBFS: " + " ".join(pts))
