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
P14 = 10.0**(-14.0/10.0); P34 = 10.0**(-34.0/10.0)

# Sec 1: Check k = 0..20 of p28=-14 -> -34 (VAD & DEF)
print("=== Sec 1: k = 0..20 of p28=-14 -> -34 (VAD & DEF) ===")
x0 = make_segs([(30, a34)])
yd0 = oracle.run_box("Norm", x0, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
yv0 = oracle.run_box("Norm", x0, 2, block_size=512, overrides=[("Norm", 28, -14.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)])
Lv0 = [get_L4k(x0, yv0, k) for k in range(30)]
Lvi0 = [Lv0[0]] + [Lv0[k-1] + (Lv0[k] - Lv0[k-1])/c5 for k in range(1, 30)]
for k in range(1, 20):
    Ld = get_L4k(x0, yd0, k)
    fo = (10.0**(Lvi0[k]/10.0) - P34) / (P14 - P34)
    print(f"  k={k:2d}: Ld={Ld:10.5f}  Lv={Lv0[k]:10.5f}  Lvi={Lvi0[k]:10.5f}  f_new_vi={1-fo:8.5f}")

# Sec 2: Check WHY Ton=120 had W(25)=54.83 and Ton=160 dropped to 43.99!
# Check exact W(25) for Ton = 140, 142, 144, 146, 148, 150, 152, 155!
print("\n=== Sec 2: Exact drop block on p28=-14 -> -14 (Ton) -> -34 ===")
for Ton in [140, 143, 145, 146, 147, 148, 150, 155]:
    x = make_segs([(Ton, a14), (40, a34)])
    yd = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    Ls = [get_L4k(x, yd, Ton + dk) for dk in range(40)]
    fo = [(10.0**(L/10.0) - P34) / (P14 - P34) for L in Ls]
    W30 = 1.0 / (1.0 - fo[30]/fo[29])
    print(f"  Ton={Ton:3d}: L(30)={Ls[30]:8.4f}  W(30)={W30:6.2f}")

# Sec 3: Check the EXACT tau(cdf) fit on DS1 (-14(120)->-34) starting from W_old at dk=25!
# No warmup ambiguity — start from exact W_tot(25) = 54.83, f_old(25) = 0.72781!
x120 = make_segs([(120, a14), (150, a34)])
yd120 = oracle.run_box("Norm", x120, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
yv120 = oracle.run_box("Norm", x120, 2, block_size=512, overrides=[("Norm", 28, -14.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)])
Ld120 = [get_L4k(x120, yd120, 120 + dk) for dk in range(148)]
Lv120 = [get_L4k(x120, yv120, 120 + dk) for dk in range(148)]
Lvi120 = [Lv120[0]] + [Lv120[k-1] + (Lv120[k] - Lv120[k-1])/c5 for k in range(1, 148)]

print("\n=== Sec 3: Pure 2-bin ODE fit from dk=25..145 on DS1 (DEF & VAD) ===")
def test_2bin(name, tau_fn, L_ora, dk0=30, dk1=140):
    fo0 = (10.0**(L_ora[dk0]/10.0) - P34) / (P14 - P34)
    r0 = fo0 / ((10.0**(L_ora[dk0-1]/10.0) - P34) / (P14 - P34))
    W0 = 1.0 / (1.0 - r0)
    wo = W0 * fo0
    wn = W0 * (1.0 - fo0)
    max_e = 0.0; worst_dk = dk0
    for dk in range(dk0 + 1, dk1):
        cdf = wn / (wo + wn)
        tau = tau_fn(cdf)
        dec = math.exp(-dt / tau)
        wo *= dec
        wn = wn * dec + 1.0
        P = (wo * P14 + wn * P34) / (wo + wn)
        Lp = 10.0 * math.log10(P)
        e = abs(Lp - L_ora[dk])
        if e > max_e: max_e = e; worst_dk = dk
    print(f"  {name:45s}: max_err = {max_e:.5f} dB (at dk={worst_dk})")

for c0, c1 in [(0.55, 0.773), (0.57, 0.773), (0.58, 0.773), (0.59, 0.773), (0.60, 0.773), (0.61, 0.773)]:
    test_2bin(f"DEF lin_cdf [{c0:.2f}, {c1:.3f}]", lambda c,a=c0,b=c1: 5.0 if c<=a else (2.0 if c>=b else 5.0-3.0*(c-a)/(b-a)), Ld120)
for p in [1.3, 1.5, 1.7, 2.0, 2.2]:
    test_2bin(f"DEF pow_cdf [0.55, 0.773] p={p:.1f}", lambda c,pp=p: 5.0 if c<=0.55 else (2.0 if c>=0.773 else 5.0-3.0*((c-0.55)/(0.773-0.55))**pp), Ld120)
for r0, r1 in [(1.2, 3.4), (1.3, 3.4), (1.4, 3.4), (1.35, 3.40), (1.35, 3.45)]:
    test_2bin(f"DEF lin_R [{r0:.2f}, {r1:.2f}]", lambda c,a=r0,b=r1: 2.0 if c>=0.999 else (5.0 if c/(1-c)<=a else (2.0 if c/(1-c)>=b else 5.0-3.0*(c/(1-c)-a)/(b-a))), Ld120)
# Test 1/tau linear in R!
for r0, r1 in [(1.2, 3.4), (1.3, 3.4), (1.4, 3.4)]:
    test_2bin(f"DEF lin_1/tau_R [{r0:.2f}, {r1:.2f}]", lambda c,a=r0,b=r1: 2.0 if c>=0.999 else (5.0 if c/(1-c)<=a else (2.0 if c/(1-c)>=b else 1.0/(0.2+0.3*(c/(1-c)-a)/(b-a)))), Ld120)
# Test VAD with same laws (5.0 -> 1.0)!
for c0, c1 in [(0.58, 0.773), (0.60, 0.773), (0.62, 0.773), (0.65, 0.773)]:
    test_2bin(f"VAD lin_cdf [{c0:.2f}, {c1:.3f}]", lambda c,a=c0,b=c1: 5.0 if c<=a else (1.0 if c>=b else 5.0-4.0*(c-a)/(b-a)), Lvi120, 35, 130)
for r0, r1 in [(1.35, 3.40), (1.5, 3.4), (1.6, 3.4), (1.7, 3.4)]:
    test_2bin(f"VAD lin_R [{r0:.2f}, {r1:.2f}]", lambda c,a=r0,b=r1: 1.0 if c>=0.999 else (5.0 if c/(1-c)<=a else (1.0 if c/(1-c)>=b else 5.0-4.0*(c/(1-c)-a)/(b-a))), Lvi120, 35, 130)
for r0, r1 in [(1.35, 3.40), (1.5, 3.4)]:
    test_2bin(f"VAD lin_1/tau_R [{r0:.2f}, {r1:.2f}]", lambda c,a=r0,b=r1: 1.0 if c>=0.999 else (5.0 if c/(1-c)<=a else (1.0 if c/(1-c)>=b else 1.0/(0.2+0.8*(c/(1-c)-a)/(b-a)))), Lvi120, 35, 130)
