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
    s1 = (k + 1) * 4096; s0 = s1 - 128
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-6]
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))

def make_sig(amps_per_4k):
    N = len(amps_per_4k) * 4096
    x = array.array("f", [0.0]*(2*N))
    for k, amp in enumerate(amps_per_4k):
        if amp > 0:
            for i in range(k*4096, (k+1)*4096):
                v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
                x[2*i] = v; x[2*i+1] = v
    return x

# Sec 1: Check steady-state L_out for constant 1 kHz sine at L_in = -28, -26, -24, -22, -18, -14, -10 dBFS
# starting from BOTH p28 = L_in - 6 (step UP) and p28 = L_in + 6 (step DOWN), for 250 blks!
print("=== Sec 1: Steady-state L_out (k=249) for 1 kHz sine from p28 = L_in - 6 vs p28 = L_in + 6 ===")
print("  L_in   | from_below (def)   diff    | from_above (def)   diff    | from_below (vad)   from_above (vad)")
for Lin in [-26.0, -24.0, -20.0, -16.0, -14.0, -10.0]:
    a = 10.0**(Lin/20.0)
    x = make_sig([a]*250)
    yd_lo = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, Lin - 6.0)])
    yd_hi = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, Lin + 6.0)])
    yv_lo = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, Lin - 6.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)])
    yv_hi = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, Lin + 6.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)])
    Ld_lo = get_L4k(x, yd_lo, 249)
    Ld_hi = get_L4k(x, yd_hi, 249)
    Lv_lo = get_L4k(x, yv_lo, 249)
    Lv_hi = get_L4k(x, yv_hi, 249)
    print(f" {Lin:6.1f}  | {Ld_lo:10.6f} ({Ld_lo-Lin:+7.4f}) | {Ld_hi:10.6f} ({Ld_hi-Lin:+7.4f}) | {Lv_lo:10.6f}         {Lv_hi:10.6f}")

# Sec 2: Step DOWN from steady -14 dB by tiny amounts dL = -0.2, -0.5, -1.0, -2.0 dB!
print("\n=== Sec 2: Step DOWN from steady -14 (120) -> -14 - dL (150), p28=-14 ===")
a14 = 10.0**(-14.0/20.0)
for dL in [0.2, 0.5, 1.0, 2.0]:
    a2 = 10.0**((-14.0 - dL)/20.0)
    x = make_sig([a14]*120 + [a2]*150)
    yd = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    ks = [125, 140, 160, 200, 269]
    print(f"  dL=-{dL:.1f}: " + " ".join(f"{k}:{get_L4k(x,yd,k):.5f}" for k in ks))

# Sec 3: Step UP from steady -18 dB (after 120 blks of -18 with p28=-18) by +0.5, +1.0, +1.5, +2.0, +4.0 dB!
print("\n=== Sec 3: Step UP from steady -18 (120) -> -18 + dL (150), p28=-18 ===")
a18 = 10.0**(-18.0/20.0)
for dL in [0.5, 1.0, 1.5, 2.0, 4.0]:
    a2 = 10.0**((-18.0 + dL)/20.0)
    x = make_sig([a18]*120 + [a2]*150)
    yd = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    ks = [125, 140, 160, 200, 269]
    print(f"  dL=+{dL:.1f}: " + " ".join(f"{k}:{get_L4k(x,yd,k):.5f}" for k in ks))
