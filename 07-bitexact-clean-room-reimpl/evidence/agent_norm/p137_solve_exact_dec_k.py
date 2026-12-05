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

a14 = 10.0**(-14.0/20.0)
a34 = 10.0**(-34.0/20.0)
P14 = 10.0**(-14.0/10.0)
P34 = 10.0**(-34.0/10.0)
dt = 4096.0 / SR
c5 = 1.0 - math.exp(-dt / 5.0)

x = make_segs([(120, a14), (160, a34)])
yd = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
yv = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)])

Ld = [get_L4k(x, yd, 120 + dk) for dk in range(155)]
Lv = [get_L4k(x, yv, 120 + dk) for dk in range(155)]
Lvi = [Lv[0]] + [Lv[k-1] + (Lv[k] - Lv[k-1])/c5 for k in range(1, 155)]

def analyze(name, L_arr):
    print(f"\n=== {name}: EXACT W_tot(dk) = 1/(1-r) AND dec(dk) = (W(k)-1)/W(k-1) ===")
    print("  dk  f_new(k-1)   r(k)     W_tot(k)   dec(k)    tau_dec(k)")
    fo = [(10.0**(L/10.0) - P34) / (P14 - P34) for L in L_arr]
    W = [0.0]*len(L_arr)
    for dk in range(1, len(L_arr)):
        r = fo[dk] / fo[dk-1] if fo[dk-1] > 1e-6 else 1.0
        W[dk] = 1.0 / (1.0 - r) if r < 0.9999 else 0.0
    for dk in range(25, 130):
        if dk < 55 and dk % 5 != 0: continue
        if dk > 105 and dk % 3 != 0: continue
        r = fo[dk] / fo[dk-1]
        dec = (W[dk] - 1.0) / W[dk-1] if W[dk-1] > 1.0 else 0.0
        tau_d = -dt / math.log(dec) if 0.01 < dec < 0.99999 else 0.0
        print(f"  {dk:3d}   {1-fo[dk-1]:8.5f}  {r:8.5f}  {W[dk]:8.3f}  {dec:8.5f}   {tau_d:7.3f}s")

analyze("DEFAULT", Ld)
analyze("VAD (inv L_hist)", Lvi)
