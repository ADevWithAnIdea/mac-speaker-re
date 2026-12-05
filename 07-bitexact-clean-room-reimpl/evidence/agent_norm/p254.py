import array, ctypes, math, sys
from pathlib import Path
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

print("=== 1. EXACT STEP RESPONSE OF BRANCH 3 p_m(k) VIA -24(k=0..99) -> -14(k=100..130) ===")
# Wait: on step-down -14(100) -> -34(30), B1/B2 decay faster? No, at k=100..115 B2 holds -14.0 for 0.5s!
# On step-UP -24(100) -> -20(30) with p28=-24:
#   At -20 dBFS, B1 = -27.9 < -24, B2 = -20 + 0.691 - 5.0 = -24.3 < -24!!
#   SO BRANCH 3 IS 100% VISIBLE AT EVERY SINGLE STEP k=100..130 WITH ZERO B1/B2 INTERFERENCE!!
#   Wait: L_fast - 2.0 = -19.3 - 2.0 = -21.3 > -24, so B3 rises IMMEDIATELY on the VERY FIRST step p_m rises!
a24 = 10.0**(-24.0/20.0); a20 = 10.0**(-20.0/20.0)
P24 = 10.0**((-24.0212 + 0.691)/10.0)
P20 = 10.0**((-20.0212 + 0.691)/10.0)

x = array.array("f", [0.0]*(2*130*4096))
for i in range(130*4096):
    s = math.sin(2.0*math.pi*1000.0*i/SR)*(a24 if i < 100*4096 else a20)
    x[2*i] = x[2*i+1] = s
y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -24.0)])

# Extract Lo at k=98..125, AND extract our model's p_m(k) (both WITH 30ms p_fast and WITHOUT 30ms p_fast)!
Lo = {}
for k in range(98, 126):
    b = k*8; i0, i1 = b*512+256, b*512+512
    ei = sum(x[2*(j-144)]**2+x[2*(j-144)+1]**2 for j in range(i0,i1))
    er = sum(y[2*j]**2+y[2*j+1]**2 for j in range(i0,i1))
    Lo[k] = inv_bs(10*math.log10(er/ei))

# Steady W_tot at k=99 (after 100 steps at tau=5.0s, W_init=11.71875):
dec5 = math.exp(-dt4k/5.0)
W99 = 11.71875*(dec5**96) + (1.0 - dec5**96)/(1.0 - dec5)
print(f"  Steady W99 ≈ {W99:.3f}, Lo(99) = {Lo[99]:.6f}")
print("  k   |    Lo       dLo     | implied_p_m_frac (0=P24, 1=P20) | linear_0.8s_raw | linear_0.8s_pf30ms")
# Compute implied p_m(k) from P_I(k) = (dec * W * P_I(k-1) + p_m(k)) / (dec * W + 1)
# Wait: at k=100..115, cdf jumps from 0 -> ~0.95 -> tau=2.0s! Wait: at k=100..104, Lo hasn't risen yet!
# So let's check BOTH exact block b where Lo first moves AND exact step fraction!
for b in range(100*8, 108*8):
    i0, i1 = b*512+256, b*512+512
    ei = sum(x[2*(j-144)]**2+x[2*(j-144)+1]**2 for j in range(i0,i1))
    er = sum(y[2*j]**2+y[2*j+1]**2 for j in range(i0,i1))
    Lb = inv_bs(10*math.log10(er/ei))
    if abs(Lb - Lo[99]) > 1e-5:
        print(f"  FIRST MOVE at b={b} (k={b//8}, b%8={b%8}): Lb={Lb:.6f} (Lo99={Lo[99]:.6f})")
        break

# Now simulate pure raw boxcar (T_box) vs p_fast(30ms) boxcar on step at i=100*4096
# Wait: at k=100..120, let's compute implied (p_m - P24)/(P20 - P24) assuming W_k!
# Better: use Lo[k] with W = W99 and dec = exp(-dt4k/tau) (check k=103..118)
W = W99
for k in range(100, 120):
    dL = Lo[k] - Lo[k-1]
    Pi0 = 10.0**((Lo[k-1] + 0.691)/10.0)
    Pi1 = 10.0**((Lo[k] + 0.691)/10.0)
    # At first move (k=103 or 104), dec = dec5 (since Lo was flat!). After first move, cdf > 0.9 -> tau = 2.0!
    dec = dec5 if k <= 104 else math.exp(-dt4k/2.0)
    pm_imp = Pi1 * (dec * W + 1.0) - dec * W * Pi0
    frac = (pm_imp - P24) / (P20 - P24)
    if k >= 103:
        W = dec * W + 1.0
    # Ideal raw 0.8s boxcar (9.375 blocks) starting at k=104 (i.e. 3-slot delay):
    dk = k - 103
    f_raw = max(0.0, min(1.0, dk / (0.8 / dt4k)))
    # Ideal 30ms LPF + 0.8s boxcar: integral of (1 - exp(-t/0.03)) from 0 to dk*dt4k, divided by 0.8
    t = dk * dt4k
    if t <= 0: f_pf = 0.0
    elif t <= 0.8: f_pf = (t - 0.03*(1.0 - math.exp(-t/0.03))) / 0.8
    else: f_pf = (0.8 - 0.03*(math.exp(-(t-0.8)/0.03) - math.exp(-t/0.03))) / 0.8
    print(f"  {k:3d} | {Lo[k]:9.5f} {dL:+8.5f} | {frac:10.5f}                      | {f_raw:10.5f}      | {f_pf:10.5f}")
