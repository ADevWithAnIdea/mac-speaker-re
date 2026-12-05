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
    s1 = (k + 1) * 4096; s0 = s1 - 128
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-6]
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

dt = 4096.0 / SR
c5 = 1.0 - math.exp(-dt / 5.0)
a14 = 10.0**(-14.0/20.0); a34 = 10.0**(-34.0/20.0); a18 = 10.0**(-18.0/20.0)

# Collect Oracle ground truth for 4 datasets:
# 1. -14 (120) -> -34 (160) default & VAD
x1 = make_segs([(120, a14), (160, a34)])
yd1 = oracle.run_box("Norm", x1, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
yv1 = oracle.run_box("Norm", x1, 2, block_size=512, overrides=[("Norm", 28, -14.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)])
Ld1 = [get_L4k(x1, yd1, 120 + dk) for dk in range(155)]
Lv1 = [get_L4k(x1, yv1, 120 + dk) for dk in range(155)]
Lvi1 = [Lv1[0]] + [Lv1[k-1] + (Lv1[k] - Lv1[k-1])/c5 for k in range(1, 155)]

# 2. -14 (20) -> -34 (120) default
x2 = make_segs([(20, a14), (120, a34)])
yd2 = oracle.run_box("Norm", x2, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
Ld2 = [get_L4k(x2, yd2, 20 + dk) for dk in range(118)]

# 3. p28=-14 -> immediate -34 (120) default & VAD
x3 = make_segs([(120, a34)])
yd3 = oracle.run_box("Norm", x3, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
yv3 = oracle.run_box("Norm", x3, 2, block_size=512, overrides=[("Norm", 28, -14.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)])
Ld3 = [get_L4k(x3, yd3, k) for k in range(118)]
Lv3 = [get_L4k(x3, yv3, k) for k in range(118)]
Lvi3 = [Lv3[0]] + [Lv3[k-1] + (Lv3[k] - Lv3[k-1])/c5 for k in range(1, 118)]

# Wait: FIRST check what exact quantity triggers the tau=5s -> tau=2s ramp!
# Could it be:
#   (1) CDF(L_I) = sum_{b <= b_I} hist_w[b] / W_tot   [bins at or below L_I]
#   (2) CDF(L_m) = sum_{b <= b_m} hist_w[b] / W_tot   [bins at or below current L_m]
#   (3) What if it's a SMOOTH function of CDF, e.g. linear ramp tau(c) from c0..c1, OR cosine, OR power,
#       OR what if tau is a function of (1 - CDF) = fraction of weight ABOVE L_I?!
#   WAIT A SECOND!! CHECK WHAT 1 - CDF IS AT THE TWO CORNERS OF p137:
#     - Start of ramp: f_new = 0.57 -> 1 - f_new = 0.43 (or 0.40?)
#     - End of ramp:   f_new = 0.773 -> 1 - f_new = 0.227 (or 0.25?!)
#   WAIT A SECOND!! WHAT ABOUT A *QUANTILE* OR *STD DEV* OR *MEDIAN* OR *PERCENTILE* OF THE HISTOGRAM?!
#   HOLD ON!! Let's simulate the EXACT 0.1 dB histogram (with exact 75x512 boxcar + 26x512 delay)
#   and test linear / power / smoothstep / sigmoid / 2-regime tau(CDF) on ALL datasets!

# Precompute exact L_m[k] for a step from L1 (n1 blks) to L2 (n2 blks) with delay_512=26, win_512=75
def gen_Lm(n1, L1, n2, L2):
    # Each 4096 block = 8 blocks of 512.
    # K-weighting gain at 1 kHz = +0.66562 dB, BS.1770 offset = -0.691 -> -0.02538 dB!
    # Wait: earlier p113 proved a -14.000 dBFS 1 kHz sine lands in bin -14.0 (center -14.0)!
    P1 = 10.0**(L1/10.0); P2 = 10.0**(L2/10.0)
    tot512 = (n1 + n2) * 8
    p512 = [P1]*(n1*8) + [P2]*(n2*8)
    Lm = []
    for k in range(n1 + n2):
        b = (k + 1) * 8  # end of 4096-blk k
        # Delayed by 26 blocks of 512, window 75 blocks of 512
        # Check: at k=11 (b=88), b - 26 = 62 samples of window 75? Wait: let's match p120 (first update at k=11)
        end = b - 26
        start = end - 75
        s = 0.0
        for idx in range(max(0, start), max(0, end)):
            s += p512[idx]
        pm = s / 75.0
        Lm.append(10.0*math.log10(max(pm, 1e-18)))
    return Lm

def sim_hist(Lm_seq, L_init, W_init, tau_fn, k_start_push=11):
    # 801 bins: -70.0 .. +10.0 in 0.1 dB steps
    NB = 801
    bin_P = [10.0**((-70.0 + 0.1*b)/10.0) for b in range(NB)]
    def l2b(L):
        b = int(round((L + 70.0) * 10.0))
        return max(0, min(NB-1, b))
    hw = [0.0]*NB
    hw[l2b(L_init)] = W_init
    L_I = L_init
    out = []
    for k, Lm in enumerate(Lm_seq):
        if k < k_start_push:
            out.append(L_I)
            continue
        # Compute CDF(b_I) BEFORE or AFTER? Let's pass (hw, b_I, b_m) to tau_fn!
        Wtot = sum(hw)
        b_I = l2b(L_I)
        cdf_I = sum(hw[:b_I+1]) / Wtot if Wtot > 1e-12 else 0.0
        cdf_strict = sum(hw[:b_I]) / Wtot if Wtot > 1e-12 else 0.0
        tau = tau_fn(cdf_I, cdf_strict)
        dec = math.exp(-dt / tau)
        for j in range(NB):
            if hw[j] > 0.0: hw[j] *= dec
        bm = l2b(Lm)
        hw[bm] += 1.0
        # Compute L_I (no relative gate issue here since -14 > -34, wait: -34 IS 20 dB below -14!)
        wt = 0.0; pt = 0.0
        for j in range(NB):
            if hw[j] > 0.0:
                wt += hw[j]
                pt += hw[j] * bin_P[j]
        L_I = 10.0*math.log10(pt / wt)
        out.append(L_I)
    return out

# Test different tau(cdf) shapes on Dataset 1 (def & vad), Dataset 2 (def), Dataset 3 (def & vad)!
Lm1 = gen_Lm(120, -14.0, 160, -34.0)
Lm2 = gen_Lm(20, -14.0, 120, -34.0)
Lm3 = gen_Lm(0, -14.0, 120, -34.0)

# WAIT: first let's print the EXACT (cdf_strict, tau_obs) pairs from p137 (Dataset 1) and p139 (Dataset 3)
# using our simulated histogram driven by the EXACT observed dec(k) from Oracle!
print("=== EXACT (cdf_strict, tau_obs) FOR DATASET 1 (-14(120)->-34) vs DATASET 2 (-14(20)->-34) vs DATASET 3 (0->-34) ===")
def extract_curve(name, Lm_seq, L_ora, k_off, L_init, W_init, dk_list):
    # Track exact histogram by matching Oracle L_I at each step (solving for dec(k) that matches L_ora[dk]!)
    NB = 801
    bin_P = [10.0**((-70.0 + 0.1*b)/10.0) for b in range(NB)]
    def l2b(L): return max(0, min(NB-1, int(round((L + 70.0) * 10.0))))
    hw = [0.0]*NB
    hw[l2b(L_init)] = W_init
    L_I = L_init
    print(f"\n--- {name} ---")
    print("  dk   cdf_le   cdf_lt   frac_m  |  tau_fit   dec_fit  | L_ora")
    for k, Lm in enumerate(Lm_seq):
        if k < 11: continue
        Wtot = sum(hw)
        b_I = l2b(L_I)
        bm = l2b(Lm)
        cdf_le = sum(hw[:b_I+1]) / Wtot
        cdf_lt = sum(hw[:b_I]) / Wtot
        frac_m = hw[bm] / Wtot
        # Before k_off + 26, use tau = 5.0 (or 2.0 when cdf_le==1.0)
        dk = k - k_off
        if dk < 27 or dk >= len(L_ora):
            tau = 2.0 if cdf_le > 0.99 else 5.0
            dec = math.exp(-dt / tau)
        else:
            # Solve for dec in [0.80, 0.995] such that L_I_new == L_ora[dk]!
            P_tgt = 10.0**(L_ora[dk]/10.0)
            # P_new = (dec * P_sum + bin_P[bm]) / (dec * W_sum + 1.0) = P_tgt
            # => dec * (P_sum - P_tgt * W_sum) = P_tgt - bin_P[bm]
            P_sum = sum(hw[j]*bin_P[j] for j in range(NB) if hw[j] > 0)
            num = P_tgt - bin_P[bm]
            den = P_sum - P_tgt * Wtot
            dec = num / den if abs(den) > 1e-12 else 0.983
            dec = max(0.85, min(0.995, dec))
            tau = -dt / math.log(dec)
        for j in range(NB):
            if hw[j] > 0: hw[j] *= dec
        hw[bm] += 1.0
        wt = sum(hw)
        pt = sum(hw[j]*bin_P[j] for j in range(NB) if hw[j] > 0)
        L_I = 10.0*math.log10(pt / wt)
        if dk in dk_list:
            print(f"  {dk:3d}  {cdf_le:7.4f}  {cdf_lt:7.4f}  {frac_m:7.4f} |  {tau:7.3f}s  {dec:8.5f} | {L_ora[dk]:8.4f}")

extract_curve("DS1: -14(120)->-34 DEF", Lm1, Ld1, 120, -14.0, 15.0, [30,45,55,60,65,70,74,78,82,85,87,88,89,90,95,105,120])
extract_curve("DS2: -14(20)->-34 DEF",  Lm2, Ld2,  20, -14.0, 15.0, [28,34,38,42,46,50,54,56,58,60,62,64,66,70,80,95])
extract_curve("DS3: 0->-34 DEF",        Lm3, Ld3,   0, -14.0, 15.0, [27,28,29,30,31,32,33,34,36,40,50,60])
extract_curve("DS1: -14(120)->-34 VAD", Lm1, Lvi1,120, -14.0, 15.0, [35,55,65,70,74,78,82,85,87,88,89,90,95,105,120])
