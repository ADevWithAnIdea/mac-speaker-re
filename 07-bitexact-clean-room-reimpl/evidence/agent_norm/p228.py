import array, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
dt4k = 4096.0 / SR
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

print("=== 1. MEASURE ORACLE'S EXACT W_tot(k) AND dec(k) ON B3 STEP-DOWN (p28=-18 vs p28=-14) ===")
k_on = 120; k_off = 120
a14 = 10.0**(-14.0/20.0); a34 = 10.0**(-34.0/20.0)
x = array.array("f", [0.0]*(2*(k_on+k_off)*4096))
for i in range((k_on+k_off)*4096):
    s = math.sin(2.0*math.pi*1000.0*i/SR)*(a14 if i < k_on*4096 else a34)
    x[2*i] = s; x[2*i+1] = s

P_hi = 10.0**(-14.0/10.0); P_lo = 10.0**(-34.0/10.0)
for p28 in (-18.0, -14.0):
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, p28)])
    Ls = {}
    for k in range(135, 240):
        b = k*8; i0, i1 = b*512+256, b*512+512
        ei = sum(x[2*(j-144)]**2+x[2*(j-144)+1]**2 for j in range(i0,i1))
        er = sum(y[2*j]**2+y[2*j+1]**2 for j in range(i0,i1))
        Ls[k] = inv_bs(10*math.log10(max(er/ei, 1e-18)))
    fhi = {k: (10.0**(Ls[k]/10.0) - P_lo)/(P_hi - P_lo) for k in Ls}
    Wtot = {k: 1.0/(1.0 - fhi[k]/fhi[k-1]) for k in range(136, 240) if fhi[k]/fhi[k-1] < 0.999}
    print(f"\n--- p28 = {p28} ---")
    for k in range(146, 238, 6):
        if k in Wtot and k-1 in Wtot:
            dec = (Wtot[k] - 1.0) / Wtot[k-1]
            tau = -dt4k / math.log(dec) if 0.8 < dec < 0.9999 else -1
            print(f"  k={k:3d}: Lo={Ls[k]:8.4f} | cdf={1-fhi[k-1]:.4f} | Wtot={Wtot[k]:7.3f} | dec={dec:.6f} | tau={tau:6.3f}")

print("\n=== 2. MEASURE ORACLE'S EXACT tau ON 3-LEVEL HISTOGRAM (-14 8s -> -20 4s -> -30 8s) ===")
# Compare against pure 2-level (-14 12s -> -30 8s) at the same cdf!
k1, k2, k3 = 96, 48, 96
a20 = 10.0**(-20.0/20.0); a30 = 10.0**(-30.0/20.0)
x3 = array.array("f", [0.0]*(2*(k1+k2+k3)*4096))
for i in range((k1+k2+k3)*4096):
    k = i // 4096
    amp = a14 if k < k1 else (a20 if k < k1+k2 else a30)
    s = math.sin(2.0*math.pi*1000.0*i/SR)*amp
    x3[2*i] = s; x3[2*i+1] = s
y3 = oracle.run_box("Norm", x3, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
# Print L_ora every 4 steps during phase 2 (k=105..144) and phase 3 (k=155..238)
print("  3-level (-14 -> -20 -> -30) Oracle L_ora:")
for k in [105,115,125,135,143,155,165,175,185,195,205,215,225,235]:
    b = k*8; i0, i1 = b*512+256, b*512+512
    ei = sum(x3[2*(j-144)]**2+x3[2*(j-144)+1]**2 for j in range(i0,i1))
    er = sum(y3[2*j]**2+y3[2*j+1]**2 for j in range(i0,i1))
    print(f"    k={k:3d}: Lo={inv_bs(10*math.log10(er/ei)):8.4f}")
