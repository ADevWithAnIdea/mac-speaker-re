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

print("=== 1. EXACT ALGEBRAIC INVERSION OF tau(CDF) ON -14 dBFS (15s) -> -26 dBFS (12s) ===")
# After 15s (k=180) at -14 dBFS, the histogram is a single pure delta spike at bin(-14.025) with weight W0.
# Then step down to -26 dBFS (which is 12 dB below -14 -> ALWAYS passes -20 dB relative gate, NEVER hits B1 or B2 after ~2s!).
# Wait: for the first ~2.5s after step-down, B2 is releasing, so use -14 -> -20 dBFS?
# Better: use -14 dBFS (180 k-blocks = 15.36s) -> -32 dBFS (140 k-blocks = 11.95s)!
# Wait: -32 dBFS is 18 dB below -14 dBFS, so it PASSES the -20 dB relative gate immediately, AND B2 drops below L_det3 after ~1.5s!
# Even better: during k = 195..315, we know EVERY bin is at either L_hi (-14.025) or L_lo (-32.025),
# so P_I(k) = (W_hi(k) * P_hi + W_lo(k) * P_lo) / (W_hi(k) + W_lo(k))!
# Since P_I(k) is linear in f_lo(k) = W_lo(k) / (W_hi(k) + W_lo(k)) = CDF(k)!!
# WAIT A SECOND!!
# ON A 2-LEVEL STEP-DOWN (-14 -> -32 dBFS), SINCE ALL WEIGHT IS IN TWO BINS (L_hi AND L_lo),
#   f_lo(k) = (P_hi - P_I(k)) / (P_hi - P_lo) = EXACTLY CDF(k)!!
# AND SINCE W_hi(k) = dec(k) * W_hi(k-1) AND W_lo(k) = dec(k) * W_lo(k-1) + 1:
#   W_tot(k) = dec(k) * W_tot(k-1) + 1
#   f_hi(k) / f_hi(k-1) = dec(k) * W_tot(k-1) / W_tot(k) = (W_tot(k) - 1) / W_tot(k) = 1 - 1/W_tot(k)!!
# THEREFORE:
#   W_tot(k) = 1 / (1 - f_hi(k) / f_hi(k-1))  (EXACT!)
#   dec(k) = (W_tot(k) - 1) / W_tot(k-1)       (EXACT!)
#   tau(k) = -dt4k / ln(dec(k))                (EXACT TO 5 DIGITS!)
#   cdf(k-1) = 1 - f_hi(k-1)                   (EXACT TO 5 DIGITS!)

k_on = 180
k_off = 150
a_hi = 10.0**(-14.0/20.0)
a_lo = 10.0**(-30.0/20.0) # 16 dB below -14 -> well above -20 dB gate!
n_tot = (k_on + k_off) * 4096
x = array.array("f", [0.0]*(2*n_tot))
for i in range(n_tot):
    s = math.sin(2.0*math.pi*1000.0*i/SR) * (a_hi if i < k_on*4096 else a_lo)
    x[2*i] = s; x[2*i+1] = s
y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])

# Extract L_ora(k) at every k = 175..325
Ls = {}
for k in range(175, k_on + k_off):
    b = k*8; i0, i1 = b*512+256, b*512+512
    ei = sum(x[2*(j-144)]**2 + x[2*(j-144)+1]**2 for j in range(i0, i1))
    er = sum(y[2*j]**2 + y[2*j+1]**2 for j in range(i0, i1))
    Ls[k] = inv_bs(10*math.log10(max(er/ei, 1e-18)))

# Exact P_hi and P_lo (using 1 kHz BS.1770 gain +0.66564 dB - 0.691)
L_hi = -14.0 + 0.66564 - 0.691
L_lo = -30.0 + 0.66564 - 0.691
P_hi = 10.0**(L_hi/10.0)
P_lo = 10.0**(L_lo/10.0)
dt4k = 4096.0 / SR

print(f"L_hi={L_hi:.4f}, L_lo={L_lo:.4f}, steady L_ora(179)={Ls[179]:.4f}")
# Compute f_hi(k) = (P_I(k) - P_lo) / (P_hi - P_lo)
fhi = {}
for k in range(k_on + 20, k_on + k_off):
    PI = 10.0**(Ls[k]/10.0)
    fhi[k] = (PI - P_lo) / (P_hi - P_lo)

Wtot = {}
for k in range(k_on + 21, k_on + k_off):
    r = fhi[k] / fhi[k-1]
    if r < 0.9999:
        Wtot[k] = 1.0 / (1.0 - r)

print("  k   |   L_ora  | cdf(k-1) | R=cdf/(1-cdf) |  Wtot(k) |  dec(k)  | tau_exp(k) | tau_eul(k)")
for k in range(k_on + 22, k_on + k_off, 2):
    if k in Wtot and (k-1) in Wtot:
        dec = (Wtot[k] - 1.0) / Wtot[k-1]
        if 0.85 < dec < 0.999:
            tau_exp = -dt4k / math.log(dec)
            tau_eul = dt4k / (1.0 - dec)
            cdf = 1.0 - fhi[k-1]
            R = cdf / max(1.0 - cdf, 1e-9)
            print(f" {k:4d} | {Ls[k]:8.4f} |  {cdf:7.4f} |    {R:8.4f}   | {Wtot[k]:8.3f} | {dec:8.6f} |   {tau_exp:7.4f}  |   {tau_eul:7.4f}")
