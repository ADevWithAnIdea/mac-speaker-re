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
c5 = 1.0 - math.exp(-dt / 5.0)
a14 = 10.0**(-14.0/20.0); a34 = 10.0**(-34.0/20.0); a22 = 10.0**(-22.0/20.0)

# Collect Oracle ground truth for 4 clean datasets:
x120 = make_segs([(120, a14), (150, a34)])
yd120 = oracle.run_box("Norm", x120, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
yv120 = oracle.run_box("Norm", x120, 2, block_size=512, overrides=[("Norm", 28, -14.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)])
Ld120 = [get_L4k(x120, yd120, 120 + dk) for dk in range(148)]
Lv120 = [get_L4k(x120, yv120, 120 + dk) for dk in range(148)]
Lvi120 = [Lv120[0]] + [Lv120[k-1] + (Lv120[k] - Lv120[k-1])/c5 for k in range(1, 148)]

x20 = make_segs([(20, a14), (120, a34)])
yd20 = oracle.run_box("Norm", x20, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
Ld20 = [get_L4k(x20, yd20, 20 + dk) for dk in range(118)]

x240 = make_segs([(240, a14), (120, a34)])
yd240 = oracle.run_box("Norm", x240, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
Ld240 = [get_L4k(x240, yd240, 240 + dk) for dk in range(118)]

x0 = make_segs([(100, a34)])
yd0 = oracle.run_box("Norm", x0, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
Ld0 = [get_L4k(x0, yd0, dk) for dk in range(98)]

# Also check if a 1-step forward simulator with exact 75x512 boxcar + 26x512 delay matches ALL FOUR!
def gen_Lm(n1, L1, n2, L2):
    # Exact 1 kHz K-weighted power: +0.66562 - 0.691 = -0.02538 dB
    P1 = 10.0**((L1 - 0.02538)/10.0); P2 = 10.0**((L2 - 0.02538)/10.0)
    p512 = [P1]*(n1*8) + [P2]*(n2*8)
    Lm = []
    for k in range(n1 + n2):
        # Match p120 startup: at k=11 (b=88), window is ~64% full -> 48 of 75 blocks!
        # Wait: 88 - 40 = 48! Let's check: delay = 26 -> end = 88 - 26 = 62 -> 62/75 = 82.7%.
        # At k=11 (p120): W_new/W_old -> 64% full at k=11, 82% at k=12, 94% at k=13, 100% at k=14!
        # That's end = (k+1)*8 - 40? At k=11: 96-40=56 (74%), wait: k=11 is sample 11*4096..12*4096.
        # Let's check end = k*8 - 26: at k=11, end = 88-26 = 62 (62/75=82.7%).
        # Wait: k=10: end=54, k=11: end=62, k=12: end=70, k=13: end=78 (>=75!).
        # And in p121: pulse at k=300 (b=2400..2408) entered at dk=4 (k=304 -> b=2432, 2432-26=2406 > 2400!)
        # and exited at dk=13 (k=313 -> b=2504, 2504-26-75=2403!). YES!! end = k*8 - 26, start = end - 75!!
        end = k*8 - 26
        start = end - 75
        s = 0.0
        for idx in range(max(0, start), max(0, end)):
            s += p512[idx]
        Lm.append(10.0*math.log10(max(s / 75.0, 1e-18)))
    return Lm

NB = 801
bin_P = [10.0**((-70.0 + 0.1*b)/10.0) for b in range(NB)]
def l2b(L): return max(0, min(NB-1, int(round((L + 70.0) * 10.0))))

def sim(Lm_seq, L_init, W_init, tau_fn, use_cdf_le=True, k_start=11):
    hw = [0.0]*NB
    hw[l2b(L_init)] = W_init
    L_I = L_init
    out = []
    for k, Lm in enumerate(Lm_seq):
        if k < k_start:
            out.append(L_I)
            continue
        Wtot = sum(hw)
        b_I = l2b(L_I)
        cdf = (sum(hw[:b_I+1]) if use_cdf_le else sum(hw[:b_I])) / Wtot
        tau = tau_fn(cdf)
        dec = math.exp(-dt / tau)
        for j in range(NB):
            if hw[j] > 0.0: hw[j] *= dec
        hw[l2b(Lm)] += 1.0
        wt = sum(hw)
        pt = sum(hw[j]*bin_P[j] for j in range(NB) if hw[j] > 0.0)
        L_I = 10.0*math.log10(pt / wt)
        out.append(L_I)
    return out

Lm120 = gen_Lm(120, -14.0, 150, -34.0)
Lm20  = gen_Lm(20,  -14.0, 120, -34.0)
Lm240 = gen_Lm(240, -14.0, 120, -34.0)
Lm0   = gen_Lm(0,   -14.0, 100, -34.0)

def eval_law(name, tau_fn, W_init=15.0, use_le=True):
    s120 = sim(Lm120, -14.0, W_init, tau_fn, use_le)
    s20  = sim(Lm20,  -14.0, W_init, tau_fn, use_le)
    s240 = sim(Lm240, -14.0, W_init, tau_fn, use_le)
    s0   = sim(Lm0,   -14.0, W_init, tau_fn, use_le)
    e120 = max(abs(s120[120+dk] - Ld120[dk]) for dk in range(28, 145))
    e20  = max(abs(s20[20+dk]   - Ld20[dk])  for dk in range(28, 115))
    e240 = max(abs(s240[240+dk] - Ld240[dk]) for dk in range(28, 115))
    e0   = max(abs(s0[dk]       - Ld0[dk])   for dk in range(28, 95))
    print(f"  {name:42s}: e120={e120:.4f}  e20={e20:.4f}  e240={e240:.4f}  e0={e0:.4f}  (max={max(e120,e20,e240,e0):.4f})")

print("=== Testing candidate tau(cdf) laws across Ton=0, 20, 120, 240 (DEFAULT: 5.0s -> 2.0s) ===")
# 1. Linear in cdf from [c0, c1]
for c0, c1 in [(0.55, 0.77), (0.58, 0.76), (0.60, 0.76), (0.62, 0.76), (0.60, 0.77), (0.63, 0.77)]:
    eval_law(f"lin_cdf [{c0:.2f}, {c1:.2f}]", lambda c, a=c0, b=c1: 5.0 if c<=a else (2.0 if c>=b else 5.0 - 3.0*(c-a)/(b-a)))

# 2. Power / quadratic in cdf: (c-c0)^p
for c0, c1, p in [(0.50, 0.76, 2.0), (0.55, 0.77, 1.5), (0.55, 0.77, 2.0), (0.50, 0.77, 2.0), (0.50, 0.78, 2.0), (0.50, 0.77, 2.5)]:
    eval_law(f"pow_cdf [{c0:.2f},{c1:.2f}] p={p:.1f}", lambda c, a=c0, b=c1, pp=p: 5.0 if c<=a else (2.0 if c>=b else 5.0 - 3.0*((c-a)/(b-a))**pp))

# 3. Linear in odds ratio R = cdf / (1 - cdf) from [R0, R1]
for r0, r1 in [(1.0, 3.0), (1.0, 3.2), (1.2, 3.3), (1.25, 3.35), (1.3, 3.4), (1.5, 3.5)]:
    def make_r(a, b):
        def f(c):
            if c >= 0.999: return 2.0
            R = c / (1.0 - c)
            if R <= a: return 5.0
            if R >= b: return 2.0
            return 5.0 - 3.0*(R - a)/(b - a)
        return f
    eval_law(f"lin_R [{r0:.2f}, {r1:.2f}]", make_r(r0, r1))

# 4. Linear in 1/(1-cdf) (= W_tot / W_above)
for k0, k1 in [(2.2, 4.3), (2.3, 4.3), (2.4, 4.4), (2.5, 4.4)]:
    def make_inv(a, b):
        def f(c):
            if c >= 0.999: return 2.0
            v = 1.0 / (1.0 - c)
            if v <= a: return 5.0
            if v >= b: return 2.0
            return 5.0 - 3.0*(v - a)/(b - a)
        return f
    eval_law(f"lin_1/(1-c) [{k0:.2f}, {k1:.2f}]", make_inv(k0, k1))

# 5. Linear in log(1-cdf) or log(R)
for r0, r1 in [(1.2, 3.3), (1.3, 3.4)]:
    def make_lr(a, b):
        la, lb = math.log(a), math.log(b)
        def f(c):
            if c >= 0.999: return 2.0
            if c <= 1e-6: return 5.0
            v = math.log(c / (1.0 - c))
            if v <= la: return 5.0
            if v >= lb: return 2.0
            return 5.0 - 3.0*(v - la)/(lb - la)
        return f
    eval_law(f"lin_logR [{r0:.2f}, {r1:.2f}]", make_lr(r0, r1))

# 6. Wait: what if tau is 2.0 / 5.0 STEP at a single threshold? (check error to compare!)
for th in [0.68, 0.70, 0.72, 0.75]:
    eval_law(f"STEP at cdf={th:.2f}", lambda c, t=th: 2.0 if c >= t else 5.0)
