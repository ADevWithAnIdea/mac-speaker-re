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

dt = 4096.0 / SR
a14 = 10.0**(-14.0/20.0); P14 = 10.0**(-14.0/10.0)

def run_and_invert(label, segs, k_start, L_old, L_new, p28=-14.0):
    x = make_segs(segs)
    yd = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, p28)])
    P_old = 10.0**(L_old/10.0); P_new = 10.0**(L_new/10.0)
    n_check = len(x)//(2*4096) - k_start
    Ls = [get_L4k(x, yd, k_start + dk) for dk in range(n_check)]
    fo = [(10.0**(L/10.0) - P_new) / (P_old - P_new) for L in Ls]
    W = [0.0]*n_check
    for dk in range(1, n_check):
        r = fo[dk] / fo[dk-1] if fo[dk-1] > 1e-6 else 1.0
        W[dk] = 1.0 / (1.0 - r) if 0 < r < 0.9999 else 0.0
    print(f"\n=== {label} ===")
    print("  dk   f_new(k-1)   W_tot(k)   dec(k)    tau(k)   L_I(k)")
    for dk in range(15, n_check - 1):
        dec = (W[dk] - 1.0) / W[dk-1] if W[dk-1] > 1.0 else 0.0
        tau = -dt / math.log(dec) if 0.01 < dec < 0.9999 else 0.0
        # Print key points: every 5 blks, or every 2 blks where tau is between 1.9 and 4.8
        if (2.05 < tau < 4.75 and dk % 2 == 0) or (dk % 10 == 0) or (dk in [54,56,58,60,84,86,87,88,89,90]):
            print(f"  {dk:3d}    {1-fo[dk-1]:8.5f}   {W[dk]:7.2f}   {dec:8.5f}  {tau:6.3f}s  {Ls[dk]:8.4f}")

# Test A: -14 (120) -> -18 (140)  (dL = 4 dB!)
a18 = 10.0**(-18.0/20.0)
run_and_invert("A: -14 (120) -> -18 (140) [dL=4 dB]", [(120, a14), (140, a18)], 120, -14.0, -18.0)

# Test B: -14 (120) -> -22 (140)  (dL = 8 dB!)
a22 = 10.0**(-22.0/20.0)
run_and_invert("B: -14 (120) -> -22 (140) [dL=8 dB]", [(120, a14), (140, a22)], 120, -14.0, -22.0)

# Test C: -14 (20) -> -34 (120) [SHORT 20-blk warmup! W_init is smaller!]
a34 = 10.0**(-34.0/20.0)
run_and_invert("C: -14 (20) -> -34 (120) [short warmup, p28=-14]", [(20, a14), (120, a34)], 20, -14.0, -34.0)

# Test D: -14 (120) -> -34 (120) starting from p28=-18 (so W_tot at k=120 is ~75, NOT 38.5? Wait: at k=120, -14 is steady!)
# Even better: -14 (120) -> -34 (50) -> -14 (10) -> -34 (120)!!
# Or: -14 (120) -> -34 (35) [f_new=0.40] -> -24 (100) [now 3 bins: -14, -34, -24!]
# Even simpler: p28=-14, 0 blks of -14, straight into -34 (120 blks)! (W_init = 15.8 instead of 38.5!)
run_and_invert("D: p28=-14 -> immediate -34 (120 blks) [W_init ~ 16!]", [(120, a34)], 0, -14.0, -34.0, p28=-14.0)
