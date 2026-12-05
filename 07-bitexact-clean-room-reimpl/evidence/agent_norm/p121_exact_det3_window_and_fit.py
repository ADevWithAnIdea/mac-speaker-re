import array, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
def eval_d(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    def pwl(z):
        if z <= T - (M + U): return M
        if z <= T: return (-M / (M + U)) * (z - T)
        return (-(abs(T) - D) / abs(T)) * (z - T)
    u = (L - T) / 5.5; k = int(math.floor(u)); t = u - k
    w0 = ((1.0 - t)**3)/6.0; w1 = (3*t**3 - 6*t**2 + 4)/6.0
    w2 = (-3*t**3 + 3*t**2 + 3*t + 1)/6.0; w3 = (t**3)/6.0
    return w0*pwl(T+5.5*(k-1)) + w1*pwl(T+5.5*k) + w2*pwl(T+5.5*(k+1)) + w3*pwl(T+5.5*(k+2))
def inv_curve(g_db):
    lo, hi = -45.0, 10.0
    for _ in range(58):
        mid = 0.5*(lo+hi)
        if eval_d(mid) > g_db: lo = mid
        else: hi = mid
    return 0.5*(lo+hi)
def get_L4k(x, y, k):
    s1 = (k + 1) * 4096
    s0 = s1 - 128
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-5]
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))

a14 = 10.0**(-14.0/20.0)
a11 = 10.0**(-11.0/20.0)
a8  = 10.0**(-8.0/20.0)

print("=== 1. MEASURE EXACT det3 WINDOW SHAPE WITH A 512-SAMPLE PULSE AT SAMPLE 300*4096 + off ===")
# Put a 512-sample pulse of -8 dBFS at 300*4096 + off (off = 0, 1024, 2048, 3072) on -14 dBFS bg.
# X-ray at dk = 2, 3, 4, 5, 11, 12, 13, 14 using 1 blk of -11 dBFS!
for off in [0, 1024, 2048, 3072]:
    row = f"  off={off:4d}: "
    prev = -14.000733
    for dk in [2, 3, 4, 5, 6, 11, 12, 13, 14]:
        N = (300 + dk + 1) * 4096
        x = array.array("f", [0.0]*(2*N))
        p0 = 300*4096 + off; p1 = p0 + 512
        xr0 = (300 + dk) * 4096
        for i in range(N):
            if i >= xr0: amp = a11
            elif p0 <= i < p1: amp = a8
            else: amp = a14
            v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
            x[2*i] = v; x[2*i+1] = v
        y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
        L = get_L4k(x, y, 300 + dk)
        row += f"dk{dk}:{L+14:+.4f} "
    print(row)

print("\n=== 2. FIT EXACT (W_init, dec) TO p120+p105 STARTUP CURVE (p28=-18 -> -14, k=11..180) ===")
# Exact Oracle data from p120 + p105:
data = [
    (11, -17.752056), (12, -17.479764), (13, -17.211556), (14, -16.968768),
    (15, -16.756272), (16, -16.569217), (17, -16.403522), (18, -16.255820),
    (19, -16.123338), (20, -16.003814), (21, -15.895458), (25, -15.547340),
    (30, -15.241040), (40, -14.856660), (50, -14.626897), (80, -14.292776),
    (120, -14.127213), (160, -14.060027), (180, -14.041856),
]
P14 = 10.0**(-14.0/10.0); P18 = 10.0**(-18.0/10.0)
# For each k, W_new/W_old = (P(k) - P18) / (P14 - P(k))!
print("  k     L_ora       W_new/W_old   (fit: W_init*dec^(k-k0) vs (1-dec^(k-k0))/(1-dec))")
for dec in [0.980, 0.981, 0.982, 0.983, 0.984, 0.985, 0.986, 0.987]:
    # Fit W_init & k0 (effective start block) for k >= 15!
    best = (1e9, 0, 0)
    for wi_i in range(100, 260, 2):
        wi = wi_i * 0.1
        for k0_i in range(95, 115):
            k0 = k0_i * 0.1
            err = 0.0
            for k, Lo in data:
                if k < 15: continue
                m = k - k0
                wn = (1.0 - dec**m) / (1.0 - dec)
                wo = wi * (dec**m)
                P = (wo*P18 + wn*P14) / (wo + wn)
                Lp = 10.0*math.log10(P)
                err = max(err, abs(Lp - Lo))
            if err < best[0]: best = (err, wi, k0)
    print(f"  dec={dec:.3f} (tau={-(4096/SR)/math.log(dec):.3f}s, W_inf={1/(1-dec):.1f}): max_err={best[0]:.6f} dB  W_init={best[1]:.2f}  k0={best[2]:.2f}")
