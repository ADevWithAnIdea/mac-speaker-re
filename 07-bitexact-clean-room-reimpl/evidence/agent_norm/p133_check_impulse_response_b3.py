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
dt = 4096.0 / SR
c5 = 1.0 - math.exp(-dt / 5.0)

# Test 1: Steady -26 dB (120 blks), then 1-block pulse of -10 dB at k=120, then -26 dB (30 blks)
# Use p28 = -26 so we start cleanly at -26 dB, well above -29 knee!
amps = [a26]*120 + [a10] + [a26]*30
x = make_sig(amps)
yd = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -26.0)])
yv = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -26.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)])

print("=== Test 1: Steady -26 dB + 1-blk -10 dB pulse at k=120 (p28=-26) ===")
print("  k   dk |  Ld         dLd        |  Lv         dLv")
for k in range(119, 145):
    Ld = get_L4k(x, yd, k)
    Lv = get_L4k(x, yv, k)
    Ld0 = get_L4k(x, yd, k-1)
    Lv0 = get_L4k(x, yv, k-1)
    print(f" {k:3d} {k-120:3d} | {Ld:10.6f}  {Ld-Ld0:+9.6f} | {Lv:10.6f}  {Lv-Lv0:+9.6f}")

# Test 2: -14 (120) -> -26 (150), with 1-blk -10 dB pulse at k = 120 + 100 = 220 (so boxcar enters at k=224!)
# Wait: compare with NO pulse!
amps_b = [a14]*120 + [a26]*150
amps_p = list(amps_b); amps_p[220] = a10
xb = make_sig(amps_b)
xp = make_sig(amps_p)
ydb = oracle.run_box("Norm", xb, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
ydp = oracle.run_box("Norm", xp, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
yvb = oracle.run_box("Norm", xb, 2, block_size=512, overrides=[("Norm", 28, -14.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)])
yvp = oracle.run_box("Norm", xp, 2, block_size=512, overrides=[("Norm", 28, -14.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)])

print("\n=== Test 2: -14 (120) -> -26 (150), 1-blk -10 dB pulse at k=220 ===")
print("  k   dk |  Ld_b       Ld_p      diff_d   |  Lv_b       Lv_p      diff_v")
for k in range(219, 240):
    Ldb = get_L4k(xb, ydb, k); Ldp = get_L4k(xp, ydp, k)
    Lvb = get_L4k(xb, yvb, k); Lvp = get_L4k(xp, yvp, k)
    print(f" {k:3d} {k-220:3d} | {Ldb:10.6f} {Ldp:10.6f} {Ldp-Ldb:+9.6f} | {Lvb:10.6f} {Lvp:10.6f} {Lvp-Lvb:+9.6f}")
