import math

# Data from p25 Section 2: Li = -18.0, tone = -14 dBFS 12 kHz (L_ss_rise = -14.969176)
# Note: 10*log10(p_tone) = -12.96764, L_bs1770 = -13.65864
data_m14 = [
    (12, -17.296699), (13, -17.001126), (14, -16.746566), (15, -16.525581),
    (16, -16.331410), (17, -16.159797), (18, -16.007138), (19, -15.870295),
    (20, -15.747087), (21, -15.635499), (22, -15.533986), (23, -15.441232),
    (24, -15.356213), (25, -15.277809), (26, -15.205448), (27, -15.138407),
    (28, -15.076129), (29, -15.018114),
]

# Data from p15 Section 4: Li = -18.0, tone = 0 dBFS 12 kHz (L_ss_rise = -0.969206)
data_0_li18 = [
    (16, -3.687257), (17, -3.404436), (18, -3.159922), (19, -2.945937),
    (20, -2.756886), (21, -2.588725), (22, -2.438144), (23, -2.302227),
    (24, -2.178855), (25, -2.066733), (26, -1.963843), (27, -1.869457),
    (28, -1.782458), (29, -1.702134),
]

# Data from p15 Section 4: Li = -35.0, tone = 0 dBFS 12 kHz (L_ss_rise = -0.969206)
data_0_li35 = [
    (12, -2.457268), (13, -2.079055), (14, -1.796585), (15, -1.576964),
    (16, -1.402383), (17, -1.260109), (18, -1.142310), (19, -1.043077),
]

# Hypothesis 1: EXACT running average p(k) = (W * p_init + (k - k0) * P_tone) / (W + (k - k0))
# with output L(k) = 10*log10(p(k)) - off, clamped at L_ss!
# Wait: test for EACH dataset what (off, W, k0) fits to 0.0001 dB!
def fit_running_avg(data, L_tone_10logp, Li):
    best = (1e9, None)
    for off_i in range(0, 300):
        off = off_i * 0.01  # 0.00 .. 2.99 dB
        # p_k = 10^((L + off)/10)
        # Wait: P_tone = 10^(L_tone_10logp / 10), p_init = 10^((Li + off)/10)
        # No, test both p_init = 10^((Li + off)/10) and arbitrary p_init!
        Pt = 10.0 ** (L_tone_10logp / 10.0)
        Pi = 10.0 ** ((Li + off) / 10.0)
        # If p(k) = (W*Pi + (k - k0)*Pt) / (W + k - k0)
        # => (Pt - p(k)) / (Pt - Pi) = W / (W + k - k0)
        # => (Pt - Pi) / (Pt - p(k)) = 1 + (k - k0) / W  (LINEAR in k!!)
        ys = []
        ok = True
        for k, L in data:
            pk = 10.0 ** ((L + off) / 10.0)
            if pk >= Pt:
                ok = False
                break
            ys.append((k, (Pt - Pi) / (Pt - pk)))
        if not ok:
            continue
        # Linear regression of y vs k
        n = len(ys)
        mk = sum(k for k, y in ys) / n
        my = sum(y for k, y in ys) / n
        slope = sum((k - mk) * (y - my) for k, y in ys) / sum((k - mk) ** 2 for k, y in ys)
        icpt = my - slope * mk
        # Recompute max dB error
        W = 1.0 / slope
        k0 = (1.0 - icpt) * W
        max_e = 0.0
        ok2 = True
        for k, L in data:
            den = W + k - k0
            if den <= 0: ok2 = False; break
            pk = (W * Pi + (k - k0) * Pt) / den
            if pk <= 0: ok2 = False; break
            Lhat = 10.0 * math.log10(pk) - off
            max_e = max(max_e, abs(L - Lhat))
        if ok2 and max_e < best[0]:
            best = (max_e, (off, W, k0))
    return best

print("=== FIT HYPOTHESIS 1: EXACT RUNNING AVERAGE p(k) = (W*Pi + (k-k0)*Pt)/(W + k - k0) ===")
for name, dat, Ltp, Li in [
    ("tone=-14, Li=-18", data_m14, -12.96764, -18.0),
    ("tone=  0, Li=-18", data_0_li18, 1.03236, -18.0),
    ("tone=  0, Li=-35", data_0_li35, 1.03236, -35.0),
]:
    err, (off, W, k0) = fit_running_avg(dat, Ltp, Li)
    print(f"  {name:18s}: max_err={err:.6f} dB | off={off:.3f} dB, W={W:.4f}, k0={k0:.4f}")

# Hypothesis 2: What if p_init is NOT at Li+off, or what if it's a 1-pole leaky integrator with fixed dec?
def fit_leaky(data, L_tone_10logp, Li):
    best = (1e9, None)
    for off_i in (691, 1000, 1500, 2000, 1691, 1750, 1250):
        off = off_i / 1000.0
        Pt = 10.0 ** (L_tone_10logp / 10.0)
        Pi = 10.0 ** ((Li + off) / 10.0)
        for dec_i in range(900, 1001):
            dec = dec_i / 1000.0
            # p(k) = (W*dec^m*Pi + ((1-dec^m)/(1-dec))*Pt) / (W*dec^m + (1-dec^m)/(1-dec))
            # Test W in 1..40, k0 in 0..12
            for k0_2 in range(10, 25):
                k0 = k0_2 * 0.5
                # solve W from first point
                k1, L1 = data[0]
                p1 = 10.0 ** ((L1 + off) / 10.0)
                if p1 >= Pt: continue
                m1 = k1 - k0
                if m1 <= 0: continue
                S1 = m1 if dec == 1.0 else (1.0 - dec**m1) / (1.0 - dec)
                W = S1 * (Pt - p1) / ((p1 - Pi) * (dec**m1)) if p1 > Pi else -1
                if W <= 0 or W > 200: continue
                max_e = 0.0
                for k, L in data:
                    m = k - k0
                    S = m if dec == 1.0 else (1.0 - dec**m) / (1.0 - dec)
                    pk = (W * (dec**m) * Pi + S * Pt) / (W * (dec**m) + S)
                    Lhat = 10.0 * math.log10(pk) - off
                    max_e = max(max_e, abs(L - Lhat))
                if max_e < best[0]:
                    best = (max_e, (off, dec, W, k0))
    return best

print("\n=== FIT HYPOTHESIS 2: LEAKY INTEGRATOR WITH STANDARD OFFSETS ===")
for name, dat, Ltp, Li in [
    ("tone=-14, Li=-18", data_m14, -12.96764, -18.0),
    ("tone=  0, Li=-18", data_0_li18, 1.03236, -18.0),
    ("tone=  0, Li=-35", data_0_li35, 1.03236, -35.0),
]:
    err, (off, dec, W, k0) = fit_leaky(dat, Ltp, Li)
    print(f"  {name:18s}: max_err={err:.6f} dB | off={off:.3f} dB, dec={dec:.4f}, W={W:.4f}, k0={k0:.2f}")
