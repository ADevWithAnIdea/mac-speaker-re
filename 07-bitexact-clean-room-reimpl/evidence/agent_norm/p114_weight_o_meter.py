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

def make_segs(segs):
    tot = sum(n for n, _ in segs)
    N = tot * 4096
    x = array.array("f", [0.0]*(2*N))
    pos = 0
    for nb, amp in segs:
        for i in range(pos, pos + nb*4096):
            if amp > 0:
                v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
                x[2*i] = v; x[2*i+1] = v
        pos += nb*4096
    return x

a14  = 10.0**(-14.0/20.0)
a139 = 10.0**(-13.9/20.0)
a141 = 10.0**(-14.1/20.0)
a10  = 10.0**(-10.0/20.0)
a_up = a14 * (10.0**(2.5/20.0))
a_dn = a14 * (10.0**(-0.5/20.0))

def measure_W(pre_segs, bg_amp=a14, p28=-18.0, extra_ov=[]):
    k0 = sum(n for n, _ in pre_segs)
    # 4 blks of -10 dBFS, 8 blks of bg_amp, 1 blk of -10 dBFS
    x = make_segs(pre_segs + [(4, a10), (8, bg_amp), (1, a10)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, p28)] + extra_ov)
    Lb = get_L4k(x, y, k0)
    La = get_L4k(x, y, k0 + 12)
    Pb = 10.0**(Lb/10.0); Pa = 10.0**(La/10.0); P10 = 10.0**(-10.0/10.0)
    dP = Pa - Pb
    W = 4.0 * (P10 - Pb) / dP if dP > 1e-9 else 0.0
    return Lb, La, W

print("=== 1. W(k) DURING CONSTANT -14 dBFS (p28=-18) [default] vs [VAD p45=5s] ===")
for k in [20, 40, 80, 120, 160, 180, 185, 190, 200, 220, 260, 300]:
    Lb, La, W = measure_W([(k, a14)])
    _, _, Wv = measure_W([(k, a14)], extra_ov=[("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)])
    print(f"  k={k:3d} ({k*4096/SR:5.2f}s): L_I={Lb:9.5f}  W_def={W:6.2f} blks  W_vad={Wv:6.2f} blks")

print("\n=== 2. W(N) AFTER +2.5@50: 50(-14) + 1(+2.5) + N(-14) ===")
for N in [20, 60, 100, 150, 200, 300]:
    Lb, La, W = measure_W([(50, a14), (1, a_up), (N, a14)])
    print(f"  +2.5@50 + {N:3d}(-14): L_I={Lb:9.5f}  W={W:6.2f} blks")

print("\n=== 3. W(N) AFTER +2.5@50 + 200(-14) + 1(-0.5) + N(-14) ===")
for N in [10, 20, 40, 60, 100, 150]:
    Lb, La, W = measure_W([(50, a14), (1, a_up), (200, a14), (1, a_dn), (N, a14)])
    print(f"  dip + {N:3d}(-14): L_I={Lb:9.5f}  W={W:6.2f} blks")

print("\n=== 4. W(N) DURING 300(-14) + N(-14.1) [STEP DOWN 0.1dB] vs 300(-14) + N(-13.9) [STEP UP 0.1dB] ===")
for N in [10, 25, 50, 100, 200, 300]:
    Ldn, _, Wdn = measure_W([(300, a14), (N, a141)], bg_amp=a141)
    Lup, _, Wup = measure_W([(300, a14), (N, a139)], bg_amp=a139)
    print(f"  N={N:3d}: (-14.1) L={Ldn:8.4f} W={Wdn:6.2f}  |  (-13.9) L={Lup:8.4f} W={Wup:6.2f}")
