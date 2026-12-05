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

print("=== 1. EXACT STEADY-STATE X-RAY L_I FOR Lbase = -14.00 .. -14.12 (STEP 0.01 dB) ===")
a10 = 10.0**(-10.0/20.0)
for i in range(13):
    Lb = -14.00 - 0.01 * i
    a1 = 10.0**(Lb/20.0)
    x = make_segs([(300, a1), (1, a10)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    LI = get_L4k(x, y, 300)
    print(f"  Lbase={Lb:7.2f} dBFS -> steady L_I = {LI:10.6f}  (L_I - Lbase = {LI - Lb:+.6f})")

print("\n=== 2. MEASURE EFFECTIVE WEIGHT W_eff OF FAST vs SLOW VIA 1-BLK -10 dBFS PROBE! ===")
# After FAST (300 blks -14) vs SLOW (50 blks -14 + 1 blk +2.5dB + 249 blks -14):
# Inject 4 blocks of -10 dBFS (Wait: 4 blks of -10 dBFS has L_f8=-17.32, L_m5=-14.32, L_up_cap=-11.32 -> pure B3!)
# Read L_I BEFORE probe (at dk=0, before pipe) and AFTER probe (at dk=12, via 1-blk -10 dBFS X-ray at dk=12!)
a14 = 10.0**(-14.0/20.0); a_up = a14*(10.0**(2.5/20.0)); a_p08 = a14*(10.0**(0.8/20.0))
for name, pre in [
    ("FAST: 300(-14)",                [(300, a14)]),
    ("SLOW: 50(-14)+1(+2.5)+249(-14)",[(50, a14), (1, a_up), (249, a14)]),
    ("SLOW: 300(-14)+1(+0.8)+100(-14)",[(300, a14), (1, a_p08), (100, a14)]),
]:
    k0 = sum(n for n, _ in pre)
    # 1 blk -10 at k0 -> reads L_I(k0); then 3 more blks -10 (total 4 blks -10), then 8 blks -14, then 1 blk -10 at k0+12 -> reads L_I(k0+12)!
    x = make_segs(pre + [(4, a10), (8, a14), (1, a10)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    L_before = get_L4k(x, y, k0)
    L_after  = get_L4k(x, y, k0 + 12)
    P_bef = 10.0**(L_before/10.0); P_aft = 10.0**(L_after/10.0); P10 = 10.0**(-10.0/10.0)
    # 4 blocks of -10 dBFS enter the 8-block window (total excess power added over 11 blocks ≈ 4 * (P10 - P_bef)?)
    dP = P_aft - P_bef
    W_est = 4.0 * (P10 - P_bef) / dP if dP > 1e-9 else 0.0
    print(f"  {name:34s}: L_bef={L_before:9.5f} -> L_aft={L_after:9.5f} (jump={L_after-L_before:+.5f} dB, W_est={W_est:6.1f} blks)")

print("\n=== 3. CHECK 300(-14) + N(-13.9) -> -16 FOR N = 0, 10, 25, 50, 75, 100, 150, 200, 250 ===")
a139 = 10.0**(-13.9/20.0); a16 = 10.0**(-16.0/20.0)
for N_up in [0, 10, 25, 50, 75, 100, 150, 200, 250]:
    segs = [(300, a14), (N_up, a139), (100, a16)] if N_up > 0 else [(300, a14), (100, a16)]
    x = make_segs(segs)
    k0 = 300 + N_up
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    print(f"  N(-13.9)={N_up:3d}: L60={get_L4k(x,y,k0+60):8.4f}  L80={get_L4k(x,y,k0+80):8.4f}")
