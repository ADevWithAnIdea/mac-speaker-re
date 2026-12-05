import array, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000; dt4k = 4096.0/SR
def bspline3(u):
    a = abs(u)
    if a < 1.0: return 2.0/3.0 - a*a + 0.5*a*a*a
    if a < 2.0: t = 2.0 - a; return t*t*t/6.0
    return 0.0
def pwl(L):
    if L <= -29.0: return 8.0
    if L <= -12.0: return -(8.0/17.0)*(L+12.0)
    return -(2.0/12.0)*(L+12.0)
def eval_bs(L):
    k0 = math.floor((L+12.0)/5.5)
    return sum(pwl(-12.0+5.5*k)*bspline3((L-(-12.0+5.5*k))/5.5) for k in range(k0-1, k0+3))
def inv_bs(gdb):
    lo, hi = -45.0, 20.0
    for _ in range(60):
        mid = 0.5*(lo+hi)
        if eval_bs(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5*(lo+hi)

print("=== 1. 3s SILENCE (k=0..34) -> -30 dBFS (k=35..60), p28=-14.0 ===")
# Note: during silence, L_d3 stays -14.0, B2 drops to ~-50. When -30 dBFS starts at k=35,
# B1 is -37.9, B2 is -34.3, so B3 is 100% VISIBLE FROM THE VERY FIRST PUSH!
# Wait: quiet-onset (-1.5 dB) might fire if -30 rises > +15 dB above -70!
# Use -58 dBFS (still > -70? No, -65 dBFS? Better: use -18 dBFS? No, let's test BOTH silence -> -30 AND -75 dBFS -> -30 AND 0s silence -> -30!)
for k_sil in (0, 20, 35):
    nk = k_sil + 30
    a30 = 10.0**(-30.0/20.0)
    x = array.array("f", [0.0]*(2*nk*4096))
    for i in range(k_sil*4096, nk*4096):
        s = math.sin(2.0*math.pi*1000.0*i/SR)*a30
        x[2*i] = x[2*i+1] = s
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    P14 = 10.0**(-14.0/10.0); P30 = 10.0**(-30.0/10.0)
    print(f"\n--- k_sil={k_sil} -> -30 dBFS (p28=-14.0) ---")
    Lo = {}
    for k in range(k_sil, nk):
        b = k*8; i0, i1 = b*512+256, b*512+512
        ei = sum(x[2*(j-144)]**2+x[2*(j-144)+1]**2 for j in range(i0,i1))
        er = sum(y[2*j]**2+y[2*j+1]**2 for j in range(i0,i1))
        if ei > 1e-18: Lo[k] = inv_bs(10*math.log10(er/ei))
    rs = {k: (10.0**(Lo[k]/10.0) - P30)/(P14 - P30) for k in Lo}
    W = {}
    for k in sorted(Lo):
        if k-1 in rs and rs[k] < rs[k-1] - 1e-5:
            W[k] = 1.0 / (1.0 - rs[k]/rs[k-1])
    for k in range(k_sil, min(nk, k_sil+22)):
        if k in Lo:
            wstr = f"{W[k]:8.4f}" if k in W else "     ---"
            dstr = ""
            if k in W and k-1 in W:
                dec = (W[k]-1.0)/W[k-1]
                tau = -dt4k/math.log(dec) if 0.5 < dec < 0.9999 else -1
                dstr = f" | dec={dec:.6f} tau={tau:6.3f}"
            print(f"  dk={k-k_sil:2d} (k={k:2d}): Lo={Lo[k]:9.5f} | r={rs[k]:.6f} | W={wstr}{dstr}")
