import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
SR = 48000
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

print("=== 1. EXACT STEP-UP tau(CDF): -28 dBFS (15s) -> -14 dBFS (10s) ===")
# Note: on step-up to -14 dBFS, B1 = -21.3, B2 = -18.3, so once L_I > -18.3 (after ~1.5s), B3 wins cleanly!
# Wait: rise-unlock guard is (L_fast - 2.0) >= L_I. At -14 dBFS, L_fast - 2 = -15.334!
# So for L_I in [-18.3, -15.334], B3 is 100% UNLOCKED AND UNIMPEDED!
# Even better: step from -30 dBFS (k=0..180, p28=-30) -> -14 dBFS (k=180..260), so L_I rises from -30 -> -15.334!
# Wait: B2 at -14 dBFS rises to -18.334 at k=186, so use -26 dBFS -> -14 dBFS? No, B2 is -18.334, so for L_I in [-18.33, -15.33], B3 wins!
# Better: step from -24 dBFS -> -12 dBFS (B1=-19.3, B2=-16.3, L_fast-2=-13.33 -> B3 wins cleanly on [-16.3, -13.33]!)
k_on = 180; k_up = 100
a_lo = 10.0**(-24.0/20.0); a_hi = 10.0**(-12.0/20.0)
n_tot = (k_on + k_up) * 4096
x = array.array("f", [0.0]*(2*n_tot))
for i in range(n_tot):
    s = math.sin(2.0*math.pi*1000.0*i/SR) * (a_lo if i < k_on*4096 else a_hi)
    x[2*i] = s; x[2*i+1] = s
y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -24.0)])

L_lo = -24.0 + 0.66564 - 0.691
L_hi = -12.0 + 0.66564 - 0.691
P_lo = 10.0**(L_lo/10.0); P_hi = 10.0**(L_hi/10.0)
dt4k = 4096.0 / SR
Ls = {}
for k in range(k_on + 5, k_on + k_up):
    b = k*8; i0, i1 = b*512+256, b*512+512
    ei = sum(x[2*(j-144)]**2 + x[2*(j-144)+1]**2 for j in range(i0, i1))
    er = sum(y[2*j]**2 + y[2*j+1]**2 for j in range(i0, i1))
    Ls[k] = inv_bs(10*math.log10(max(er/ei, 1e-18)))

# On a step-up, W_lo(k) = dec(k)*W_lo(k-1), W_hi(k) = dec(k)*W_hi(k-1) + 1
# So f_lo(k) = (P_hi - P_I(k)) / (P_hi - P_lo) = EXACTLY CDF(k)!!
# And f_lo(k)/f_lo(k-1) = 1 - 1/W_tot(k) -> W_tot(k) = 1/(1 - f_lo(k)/f_lo(k-1)), dec(k) = (W_tot(k)-1)/W_tot(k-1)!
flo = {k: (P_hi - 10.0**(Ls[k]/10.0)) / (P_hi - P_lo) for k in Ls}
Wtot = {}
for k in range(k_on + 15, k_on + k_up):
    r = flo[k] / flo[k-1]
    if 0.5 < r < 0.9999:
        Wtot[k] = 1.0 / (1.0 - r)
print("  k   |   L_ora  | cdf(k-1) | R=cdf/(1-cdf) |  Wtot(k) |  dec(k)  | tau_exp(k)")
for k in range(k_on + 16, k_on + 60):
    if k in Wtot and (k-1) in Wtot and -16.2 < Ls[k] < -13.4:
        dec = (Wtot[k] - 1.0) / Wtot[k-1]
        if 0.85 < dec < 0.999:
            tau_exp = -dt4k / math.log(dec)
            cdf = flo[k-1]
            R = cdf / max(1.0 - cdf, 1e-9)
            print(f" {k:4d} | {Ls[k]:8.4f} |  {cdf:7.4f} |    {R:8.4f}   | {Wtot[k]:8.3f} | {dec:8.6f} |   {tau_exp:7.4f}")

print("\n=== 2. INSPECT system_sounds k=35..40 AND speech b=422..455 AT 1-BLOCK RESOLUTION ===")
c_src = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage01_norm.c").read_text()
# Test p_gate variants & quiet-onset drop behavior
# First print system_sounds b=280..320 (k=35..40) block-by-block Oracle L_ora!
for clip, b0, b1 in [("system_sounds", 285, 315), ("speech", 422, 456)]:
    d = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
    xin = oracle.read_f32(d/"00_in.f32"); ref = oracle.read_f32(d/"01_Norm.f32")
    print(f"--- {clip} Oracle L_ora b={b0}..{b1} ---")
    for b in range(b0, b1+1):
        i0, i1 = b*512+256, b*512+512
        ei = sum(xin[2*(j-144)]**2 + xin[2*(j-144)+1]**2 for j in range(i0, i1))
        er = sum(ref[2*j]**2 + ref[2*j+1]**2 for j in range(i0, i1))
        if ei < 1e-12:
            print(f"  b={b:3d} (k={b//8:2d}, m={b%8}): SIL")
        else:
            Lo = inv_bs(10*math.log10(max(er/ei, 1e-18)))
            print(f"  b={b:3d} (k={b//8:2d}, m={b%8}): Lo={Lo:8.4f}")
