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
def get_L512(x, y, b):
    s0 = b * 512 + 256; s1 = (b + 1) * 512
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-8]
    if not gs: return None
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))

def make_segs512(segs):
    tot = sum(n for n, _ in segs)
    N = tot * 512
    x = array.array("f", [0.0]*(2*N))
    pos = 0
    for nb, amp in segs:
        for i in range(pos, pos + nb*512):
            if amp > 0:
                v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
                x[2*i] = v; x[2*i+1] = v
        pos += nb*512
    return x

a14 = 10.0**(-14.0/20.0)
a44 = 10.0**(-44.0/20.0)
a54 = 10.0**(-54.0/20.0)
a10 = 10.0**(-10.0/20.0)

# Sec 1: Does a -1.5 dB drop affect p_gate?
# Run: 960 blks of -14 (steady -14, p_gate=-14) -> 24 blks silence -> 800 blks of -54 dB!
# Compare to NO silence (960 blks of -14 -> 800 blks of -54 dB, where dk_unfreeze = 63!).
# If -1.5 dB fires after 24 blks silence -> -54 dB:
#   - If p_gate is reset to 0, -54 dB unfreezes IMMEDIATELY!
#   - If p_gate is shifted by -1.5 dB, dk_unfreeze drops by ~4 blks (63 -> 59)!
#   - If p_gate is untouched, dk_unfreeze stays ~60 (just 3 blks of silence decay)!
print("=== Sec 1: Does -1.5 dB drop affect p_gate? (-14 (960) -> Tsil silence -> -54 (800)) ===")
for Tsil in [0, 16, 24, 40, 80]:
    segs = [(960, a14)] + ([(Tsil, 0.0)] if Tsil > 0 else []) + [(800, a54)]
    x = make_segs512(segs)
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    b0 = 960 + Tsil
    L_early = [get_L512(x, y, b0 + db) for db in [0, 3, 4, 5, 8, 16]]
    # Find dk (from b0) where L drops below L_early[4] - 0.1!
    Lref = L_early[4]
    dk_u = -1; Lu = 0.0
    for dk in range(2, 95):
        L = get_L512(x, y, b0 + dk*8 + 7)
        if L is not None and L < Lref - 0.15:
            dk_u = dk; Lu = L; break
    print(f"  Tsil={Tsil:2d}: early[0,3,4,5,8,16]=" + " ".join(f"{v:7.3f}" for v in L_early) + f" | dk_unfreeze={dk_u:2d} (L={Lu:7.3f})")

# Sec 2: Does a -1.5 dB drop shift hist_w, or ONLY L_d3_track, or BOTH?!
# Run: 960 blks of -14 -> 40 blks silence -> 16 blks of -44 (triggers -1.5 dB drop!) -> 8 blks of -10 (X-ray!)
# If hist_w was shifted down by -1.5 dB, X-ray reveals L_I = -15.5 dB (or -16.7 dB)!
# If hist_w was NOT shifted, X-ray snaps L_d3_track BACK UP to -15.2 dB!
print("\n=== Sec 2: Does -1.5 dB drop shift hist_w? (-14 (960) -> 40 sil -> 16 blks -44 -> 8 blks -10 X-ray) ===")
for Tsil in [0, 20, 40, 80]:
    segs = [(960, a14)] + ([(Tsil, 0.0)] if Tsil > 0 else []) + [(16, a44), (8, a10)]
    x = make_segs512(segs)
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    b0 = 960 + Tsil
    L_pre_xr = get_L512(x, y, b0 + 15)
    L_xr = [get_L512(x, y, b0 + 16 + db) for db in range(8)]
    print(f"  Tsil={Tsil:2d}: pre_xr={L_pre_xr:8.4f}  xr[0..7]=" + " ".join(f"{v:7.3f}" for v in L_xr))

# Sec 3: What if we run system_sounds with ONLY the first 350 blocks, and compare Oracle with VAD mode (p35=1,p34=1,p45=5)?
# Wait: even better, check exact -1.5 dB drop trigger on: 960 blks -14 -> 80 blks silence -> 16 blks L_act!
print("\n=== Sec 3: Exact -1.5 dB trigger after 960 blks -14 + 80 blks silence -> 16 blks L_act ===")
for Lact in [-20, -24, -26, -28, -32, -40, -50, -60, -70]:
    aa = 10.0**(Lact/20.0)
    x = make_segs512([(960, a14), (80, 0.0), (16, aa)])
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    b0 = 1040
    vals = [get_L512(x, y, b0 + db) for db in [0, 1, 2, 3, 4, 5, 8]]
    print(f"  Lact={Lact:3d}: b0+[0,1,2,3,4,5,8]=" + " ".join(f"{v:7.3f}" for v in vals))
