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

a14 = 10.0**(-14.0/20.0)
a26 = 10.0**(-26.0/20.0)
a10 = 10.0**(-10.0/20.0)
a18 = 10.0**(-18.0/20.0)

# Sec 1: Steady -26 dB (120 blks) + N_p blks of -18 dB (only +8 dB above -26, NO huge B1!) + 40 blks -26 dB
print("=== Sec 1: Steady -26 (120) + N_p blks of -18 dB + 40 blks -26 (p28=-26) ===")
for Np in [1, 2, 4, 8, 12]:
    amps = [a26]*120 + [a18]*Np + [a26]*40
    x = make_sig(amps)
    yd = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -26.0)])
    yv = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -26.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)])
    # Print k = 120 + Np + 4 .. 120 + Np + 18 (after B1/B2 decay)
    k0 = 120 + Np + 5
    vals_d = [get_L4k(x, yd, k) for k in range(k0, k0+6)]
    vals_v = [get_L4k(x, yv, k) for k in range(k0, k0+6)]
    print(f"  Np={Np:2d}: Ld[{k0}..{k0+5}] = " + " ".join(f"{v:.4f}" for v in vals_d))
    print(f"         Lv[{k0}..{k0+5}] = " + " ".join(f"{v:.4f}" for v in vals_v))

# Sec 2: Test 2 extended to k=290! (-14 (120) -> -26 (180), with 1-blk -10 dB pulse at k=220)
print("\n=== Sec 2: Test 2 extended (-14(120)->-26(180), 1-blk -10 dB at k=220) ===")
amps_b = [a14]*120 + [a26]*180
amps_p = list(amps_b); amps_p[220] = a10
xb = make_sig(amps_b); xp = make_sig(amps_p)
ydb = oracle.run_box("Norm", xb, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
ydp = oracle.run_box("Norm", xp, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
for k in range(222, 275, 2):
    Ldb = get_L4k(xb, ydb, k); Ldp = get_L4k(xp, ydp, k)
    print(f"  k={k:3d} (dk={k-220:2d}): Ld_b={Ldb:10.6f}  Ld_p={Ldp:10.6f}  diff={Ldp-Ldb:+9.6f}")

# Sec 3: What about a TINY step UP from steady -26 dB? (-26 (120) -> -26 + dL (60))
print("\n=== Sec 3: Step UP from steady -26 (120) -> -26 + dL (60), checking default vs VAD ===")
for dL in [0.5, 1.0, 2.0, 4.0]:
    a_up = 10.0**((-26.0 + dL)/20.0)
    amps = [a26]*120 + [a_up]*60
    x = make_sig(amps)
    yd = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -26.0)])
    yv = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -26.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)])
    # Check k = 124, 128, 132, 136, 140, 150, 175
    ks = [124, 128, 132, 136, 140, 150, 175]
    print(f"  dL=+{dL:.1f} dB:")
    print("    def:", " ".join(f"{k}:{get_L4k(x,yd,k):.4f}" for k in ks))
    print("    vad:", " ".join(f"{k}:{get_L4k(x,yv,k):.4f}" for k in ks))
