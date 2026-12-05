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

a14 = 10.0**(-14.0/20.0)
a16 = 10.0**(-16.0/20.0)
a24 = 10.0**(-24.0/20.0)

print("=== 1. EXACT 1-BLOCK SCAN AROUND T_pre=180..195 ON -14 (T_pre) -> -16 (p28=-18) ===")
for T_pre in range(180, 196):
    x = make_segs([(T_pre, a14), (90, a16)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    print(f"  T_pre={T_pre:3d} ({T_pre*4096/SR:6.3f}s): L(dk=80)={get_L4k(x, y, T_pre+80):10.6f}")

print("\n=== 2. FULL TAIL dk=50..260 ON -14 (300) -> -16 (p28=-18) [default] ===")
x = make_segs([(300, a14), (270, a16)])
y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
L_inf = get_L4k(x, y, 300 + 269)
print(f"  L_inf (dk=269) = {L_inf:.6f}")
for dk in [55, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 180, 200, 220, 240, 260]:
    L = get_L4k(x, y, 300 + dk)
    Lp = get_L4k(x, y, 300 + dk - 1)
    dL = L - Lp
    rate = -dL / (Lp - L_inf) if Lp > L_inf + 1e-6 else 0.0
    tau = (4096.0/SR) / rate if rate > 1e-6 else 0.0
    print(f"    dk={dk:3d} ({dk*4096/SR:5.2f}s): L={L:10.6f}  L-Linf={L-L_inf:9.6f}  dL={dL:+.6f}  rate={rate:.5f}/blk  tau={tau:6.3f}s")

print("\n=== 3. DOES STEP-UP (-24 (T_pre) -> -14) ALSO SHOW THE T_pre=187 SWITCH?! (p28=-28) ===")
# Note: during -24 (T_pre), L_I settles to -24.0; then at -14, L_up_cap jumps to -15.32 so L_det3 is UNCLAMPED from -24 to -15.32!
for T_pre in [40, 100, 150, 180, 185, 190, 210, 240, 300]:
    x = make_segs([(T_pre, a24), (80, a14)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -28.0)])
    vals = [get_L4k(x, y, T_pre + dk) for dk in [4, 10, 20, 40, 60]]
    s = " ".join(f"{v:8.4f}" for v in vals)
    print(f"  T_pre={T_pre:3d} ({T_pre*4096/SR:5.2f}s) -> -14: dk=[4,10,20,40,60]: {s}")

print("\n=== 4. UNCLAMPED STEP-UP -24 (300) -> -14 BLOCK-BY-BLOCK (default vs VAD p45=5s) ===")
x = make_segs([(300, a24), (80, a14)])
for label, ov in [("default", [("Norm", 28, -28.0)]),
                  ("VAD p45=5s", [("Norm", 28, -28.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)])]:
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=ov)
    print(f"\n  [{label}] -24 (300) -> -14:")
    for dk in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30, 40, 50]:
        L = get_L4k(x, y, 300 + dk)
        P = 10.0**(L/10.0)
        P24 = 10.0**(-24.0/10.0); P14 = 10.0**(-14.0/10.0)
        frac = (P - P24) / (P14 - P24)
        print(f"    dk={dk:2d}: L={L:9.5f}  power_frac={frac:+.5f}")
