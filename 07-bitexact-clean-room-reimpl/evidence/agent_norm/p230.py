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

def measure_step(L1, L2, k1=120, k2=120, p28=None):
    if p28 is None: p28 = L1
    a1 = 10.0**(L1/20.0); a2 = 10.0**(L2/20.0)
    x = array.array("f", [0.0]*(2*(k1+k2)*4096))
    for i in range((k1+k2)*4096):
        s = math.sin(2.0*math.pi*1000.0*i/SR)*(a1 if i < k1*4096 else a2)
        x[2*i] = s; x[2*i+1] = s
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, p28)])
    Ls = {}
    for k in range(k1+15, k1+k2):
        b = k*8; i0, i1 = b*512+256, b*512+512
        ei = sum(x[2*(j-144)]**2+x[2*(j-144)+1]**2 for j in range(i0,i1))
        er = sum(y[2*j]**2+y[2*j+1]**2 for j in range(i0,i1))
        Ls[k] = inv_bs(10*math.log10(max(er/ei, 1e-18)))
    P1 = 10.0**(L1/10.0); P2 = 10.0**(L2/10.0)
    f1 = {k: (10.0**(Ls[k]/10.0) - P2)/(P1 - P2) for k in Ls}
    Wtot = {k: 1.0/(1.0 - f1[k]/f1[k-1]) for k in range(k1+16, k1+k2) if 0 < f1[k]/f1[k-1] < 0.999}
    print(f"\n--- Step {L1} -> {L2} (D={L1-L2:+.1f} dB, p28={p28}) ---")
    for k in range(k1+24, k1+k2-2, 8):
        if k in Wtot and k-1 in Wtot:
            dec = (Wtot[k] - 1.0) / Wtot[k-1]
            tau = -dt4k / math.log(dec) if 0.5 < dec < 0.9999 else -1
            f_new = 1.0 - f1[k-1]
            print(f"  k={k:3d}: Lo={Ls[k]:8.4f} | f_new={f_new:.4f} | Wtot={Wtot[k]:7.3f} | dec={dec:.6f} | tau={tau:6.3f}")

print("=== 1. TEST SMALL STEP-DOWNS (D = 1, 2, 3, 6 dB) ===")
for D in (1.0, 2.0, 3.0, 6.0):
    measure_step(-14.0, -14.0 - D)

print("\n=== 2. TEST STEP-UP (-24 -> -18, D = -6 dB, p28=-24) ===")
# Note: at -18, Branch 1 is -18 - 7.94 = -25.94 < -24, Branch 2 is -18 - 5 = -23, so wait for B3!
# Better: -28 -> -24 (D = -4 dB: B2 attack is -29 < -28, B1 is -32 < -28, L_fast - 2 = -26 >= -28 -> B3 PURELY DOMINATES!)
measure_step(-28.0, -24.0, k1=120, k2=120, p28=-28.0)
measure_step(-28.0, -22.0, k1=120, k2=120, p28=-28.0)
