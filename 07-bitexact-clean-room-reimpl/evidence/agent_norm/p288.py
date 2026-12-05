"""p288: Three ultra-clean black-box probes:
  1. Measure sd (-14 dBFS 1000 Hz) L_lock across bs = 16, 32, 64, 128, 256, 512! (Reveals exact offset!)
  2. Directly invert Oracle's EXACT tau(R) curve across R = 0.5..5.0 using a clean 2-bin histogram!
  3. Inspect stepped_pink b=350..460 & step_transients k=64..72 to see what causes their remaining 0.04/0.10 dB!
"""
import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage01_norm import Stage01Norm

SR = 48000
DT4K = 4096.0 / SR

def inv_curve_L(g_lin: float, T=-12.0, M=8.0, U=9.0, D=10.0, h=5.5) -> float:
    gdb = 20.0 * math.log10(max(g_lin, 1e-12))
    def pwl(L):
        if L <= T - (M + U): return M
        if L <= T: return -(M / (M + U)) * (L - T)
        return -((abs(T) - D) / abs(T)) * (L - T)
    def bs3(u):
        a = abs(u)
        if a < 1.0: return 2.0/3.0 - a*a + 0.5*a*a*a
        if a < 2.0: t = 2.0 - a; return t*t*t/6.0
        return 0.0
    def f(L):
        k0 = int(math.floor((L - T) / h))
        return sum(pwl(T + k*h) * bs3((L - (T + k*h))/h) for k in range(k0-1, k0+3))
    lo, hi = -70.0, 20.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if f(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

def gain_L_by_block(y: array.array, x: array.array, bs: int) -> list[float]:
    n_blk = (len(x) // 2) // bs
    out = []
    for b in range(n_blk):
        s0 = max(144, b * bs + bs // 2)
        s1 = (b + 1) * bs
        num = den = 0.0
        for i in range(s0, s1):
            xl, xr = x[2 * (i - 144)], x[2 * (i - 144) + 1]
            yl, yr = y[2 * i], y[2 * i + 1]
            num += yl * xl + yr * xr
            den += xl * xl + xr * xr
        out.append(inv_curve_L(num / den) if den > 1e-14 else float("nan"))
    return out

# --- 1. L_lock on sd (-14 dBFS 1000 Hz, p28=-18) across bs = 16, 32, 64, 128, 256, 512 ---
print("=== 1. sd (-14 dBFS 1000 Hz, p28=-18) L_lock across bs = 16..512 ===")
amp14 = 10.0 ** (-14.0 / 20.0)
x14 = array.array("f", [0.0] * (2 * 36 * 4096))
for i in range(36 * 4096):
    s = math.sin(2.0 * math.pi * 1000.0 * i / SR) * amp14
    x14[2 * i] = s
    x14[2 * i + 1] = s

for bs in (16, 32, 64, 128, 256, 512):
    rf = oracle.run_box("Norm", x14, 2, block_size=bs)
    Lf = gain_L_by_block(rf, x14, bs)
    # sample at k = 34 (sample 34 * 4096)
    b34 = (34 * 4096) // bs
    # also find exact sample where it hits L_lock (between k=28 and k=31)
    b0 = (28 * 4096) // bs
    b1 = (31 * 4096) // bs
    L_lk = Lf[b34]
    s_hit = -1
    for b in range(b0, b1):
        if abs(Lf[b] - L_lk) < 1e-4:
            s_hit = b * bs
            break
    print(f"  bs={bs:3d}: L_lock={L_lk:11.6f}, first_hit s={s_hit:6d} (k={s_hit/4096:.4f}, s-29*4096={s_hit-29*4096:+5d})")

# --- 2. Directly invert Oracle's exact tau(R) from clean 2-level step-down (-14 -> -34, p28=-14) ---
# Wait: with p28=-14, after 200 blocks at -14 dBFS, hist_w is 100% in bin -14.0 (steady weight W_hi = 1/(1-exp(-dt/5)) = 59.092)!
# Then step to -34 dBFS (which is > -34 = -14 - 20, wait: use -28 dBFS so it's well inside the -20 dB relative gate!).
# With ONLY TWO bins (-14.0 and -28.0) populated (after boxcar settles ~12 blocks after step):
#   At each k: L_I(k) uniquely determines W_lo(k) / W_hi(k) = R(k)!!
#   And the ratio of W_lo/W_hi from k to k+1 uniquely determines dec(k) = exp(-dt4k / tau(R(k)))!!
#   NO ASSUMPTION ON W_init OR ANYTHING! Pure direct algebraic inversion of tau(R)!
print("\n=== 2. Direct algebraic inversion of Oracle tau(R) on 2-bin (-14 -> -28 dBFS, p28=-14) ===")
n1 = 200 * 4096
n2 = 160 * 4096
a14 = 10.0 ** (-14.0 / 20.0)
a28 = 10.0 ** (-28.0 / 20.0)
x2b = array.array("f", [0.0] * (2 * (n1 + n2)))
for i in range(n1 + n2):
    s = math.sin(2.0 * math.pi * 1000.0 * i / SR) * (a14 if i < n1 else a28)
    x2b[2 * i] = s
    x2b[2 * i + 1] = s
ref2b = oracle.run_box("Norm", x2b, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
L2b = gain_L_by_block(ref2b, x2b, 512)

# Find steady bin powers p_hi and p_lo directly from Oracle!
# Wait: at k = 200 (after 200 blocks of -14), L_hi = -14.0 (bin -14.0 -> bin_p = 10^((-14.0+0.691)/10))
# At k = 359, signal is -28 -> bin -28.0 -> bin_p = 10^((-28.0+0.691)/10)
# Wait: check what bin -14 dBFS 1kHz actually lands in: L_m = -13.3332 - 0.691 = -14.0242 -> bin -14.0!
# And -28 dBFS 1kHz: L_m = -27.3332 - 0.691 = -28.0242 -> bin -28.0!
# Let's track W_hi and W_lo recursively by solving for dec[k] at every step from L_ref[k]!
# Note: during transition (k=201..213), intermediate bins get added (~12 bins between -14 and -28).
# AFTER k = 214, ONLY bin -28.0 gets +1.0! And all earlier bins (including transition bins) decay by the SAME factor dec[k]!
# Even better: let P_old(k) = sum_{j > b_lo} w_j(k) * p_j and W_old(k) = sum_{j > b_lo} w_j(k).
# Notice that if ALL bins j > b_lo are ALSO > b_I (which is true once L_I drops below the lowest transition bin, OR wait:
# once L_I drops below -15 dB, wait - transition bins are at -14.5..-26 dB!).
# Even cleaner: use -14.0 -> -20.0? No, with -14 -> -28, wait: at k=215..340, let's compute EXACT d(L_I)/dk AND invert tau using our exact boxcar transition bins!
p_hi = 10.0 ** ((-14.0 + 0.691) / 10.0)
p_lo = 10.0 ** ((-28.0 + 0.691) / 10.0)
# Let's just print L_ref[k] and dL = L_ref[k] - L_ref[k-1] from k=210..310 (every 2k) first, and solve exact tau(k) by running the exact boxcar & solving for dec[k] to match L_ref[k]!
# Wait: for any given k >= 214, if we know hist_w at k-1, then hist_w_new = dec * hist_w_old + e_{b_lo}.
# So P_new / W_new = (dec * P_old + p_lo) / (dec * W_old + 1) = P_ref(k)!!
# SOLVE LINEARLY FOR dec:
#   dec * (P_old - P_ref * W_old) = P_ref - p_lo
#   dec = (P_ref - p_lo) / (P_old - P_ref * W_old) !!
# THAT'S AN EXACT CLOSED-FORM 1-LINE INVERSION OF dec[k] AND tau[k] = -DT4K / ln(dec[k]) AT EVERY SINGLE k!!
# Let's run our C boxcar or Python boxcar for x2b to get exact L_m[k] for k=1..360, then invert dec[k] and tau[k] directly!

# Compute exact L_m[k] for x2b in Python (using our exact 600-hop boxcar + 3-slot FIFO)
b1 = [1.53512485958697, -2.69169618940638, 1.19839281085285]
a1 = [1.0, -1.69065929318241, 0.73248077421585]
k80 = math.tan(math.pi * 80.0 / SR)
n80 = 1.0 / (1.0 + math.sqrt(2.0)*k80 + k80*k80)
b2 = [n80, -2*n80, n80]
a2 = [1.0, 2*(k80*k80-1)*n80, (1 - math.sqrt(2.0)*k80 + k80*k80)*n80]
apf = math.exp(-1.0 / (SR * 0.030))
bpf = 1.0 - apf

# Fast steady-state approx for k=1..199 (all -14.0), simulate exact only around k=195..225!
# Actually, simulating 360 * 4096 samples in C takes 20 ms; let's just simulate k=195..225 (30*4096 = 122k samples = 0.1s in Python!)
z11 = z12 = z21 = z22 = 0.0
pf = 0.0
ring = [0.0] * 600
ridx = 0
fifo = [0.0, 0.0, 0.0]
Lm_arr = {}
# Warm up 10 blocks at -14 then run 20 blocks at -28
for kk in range(1, 35):
    amp = a14 if kk <= 12 else a28
    for s_in in range(4096):
        idx = (kk - 1) * 4096 + s_in
        x = math.sin(2.0 * math.pi * 1000.0 * idx / SR) * amp
        y1 = b1[0]*x + z11
        z11 = b1[1]*x - a1[1]*y1 + z12
        z12 = b1[2]*x - a1[2]*y1
        y2 = b2[0]*y1 + z21
        z21 = b2[1]*y1 - a2[1]*y2 + z22
        z22 = b2[2]*y1 - a2[2]*y2
        pf = apf * pf + bpf * (2.0 * y2 * y2)
        if s_in % 64 == 0:
            ring[ridx % 600] = pf
            ridx += 1
    pm_now = sum(ring) / 600.0
    pm = fifo[0]
    fifo = [fifo[1], fifo[2], pm_now]
    if kk >= 12:
        Lm_arr[200 + (kk - 12)] = 10.0 * math.log10(max(pm, 1e-18)) - 0.691

def l2bin(L):
    return max(0, min(700, 700 + int(round(L * 10.01))))

bin_p = [10.0 ** ((-70.0 + 0.1 * j + 0.691) / 10.0) for j in range(701)]
hist_w = [0.0] * 701
# After 200 blocks of -14.0 at tau=5.0 s:
hist_w[l2bin(-14.0242)] = 1.0 / (1.0 - math.exp(-DT4K / 5.0))
L_I = -14.0
print(f"  {'k':>4s} {'L_ref':>9s} {'R=Wlt/Wgt':>10s} {'R_dB':>7s} {'cdf':>7s} {'tau_obs':>8s}")
for k in range(201, 320):
    Lm = Lm_arr.get(k, -28.0242)
    bm = l2bin(Lm)
    # Before updating hist_w, compute W_lt, W_gt relative to current b_I
    b_I = l2bin(L_I)
    Wlt = sum(hist_w[:b_I])
    Wgt = sum(hist_w[b_I+1:])
    P_old = sum(hist_w[j] * bin_p[j] for j in range(701))
    W_old = sum(hist_w)
    L_ref = L2b[8 * k]
    P_ref = 10.0 ** ((L_ref + 0.691) / 10.0)
    # Solve dec from (dec * P_old + bin_p[bm]) / (dec * W_old + 1) = P_ref
    denom = P_old - P_ref * W_old
    if k >= 216 and abs(denom) > 1e-12:
        dec = (P_ref - bin_p[bm]) / denom
        if 0.8 < dec < 0.9999:
            tau_obs = -DT4K / math.log(dec)
        else:
            tau_obs = float("nan")
        # Advance hist_w using observed dec!
        dec_use = dec if 0.90 < dec < 0.995 else math.exp(-DT4K / 5.0)
    else:
        dec_use = math.exp(-DT4K / 5.0)
        tau_obs = float("nan")
    for j in range(701):
        hist_w[j] *= dec_use
    hist_w[bm] += 1.0
    P_new = sum(hist_w[j] * bin_p[j] for j in range(701))
    W_new = sum(hist_w)
    L_I = 10.0 * math.log10(P_new / W_new) - 0.691
    if k >= 218 and k <= 295 and k % 2 == 0:
        R = Wlt / Wgt if Wgt > 1e-12 else 999.0
        rdb = 10.0 * math.log10(R) if R > 0 else -99.0
        cdf = Wlt / (Wlt + Wgt) if (Wlt + Wgt) > 1e-12 else 0.0
        print(f"  {k:4d} {L_ref:9.5f} {R:10.5f} {rdb:7.3f} {cdf:7.4f} {tau_obs:8.4f}")
