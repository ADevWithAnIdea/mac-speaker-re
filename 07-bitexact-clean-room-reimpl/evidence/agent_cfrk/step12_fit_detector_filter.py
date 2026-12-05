"""Step 12: Identify exact norm (L1/L2/Peak), exact filter H(z), and exact smoother update of Saturator detector."""
import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def run_sat(sig, bs=64, max_sat=20.0, flavor=1, box="ControlFreakLF"):
    ov = [
        (box, 14, 0),
        (box, 16, 1),
        (box, 1, 0),
        (box, 19, 0),
        (box, 10, flavor),
        (box, 17, max_sat),
    ]
    return oracle.run_box(box, sig, in_ch=2, block_size=bs, overrides=ov)

q = array.array("f", [2.0**-14, 0.0] + [0.0]*1022)
c1 = run_sat(q, bs=512)[0] / (2.0**-14)
c3_max = c1 - run_sat(array.array("f", [1.0, 1.0]*16), bs=16)[0]

def s_db_from_y(x, y):
    c3 = (c1*x - y) / (x**3)
    return 10.0 * math.log10(max(c3 / c3_max, 1e-12))

print("=== 1. DISTINGUISH L1 vs L2 vs PEAK IN DENOMINATOR & NUMERATOR ===")
# Compare (a) DC=1.0 + 0.03*cos(10k) vs (b) 100Hz sine (amp=1.0) + 0.03*cos(10k) vs (c) 100Hz square (+/-1) + 0.03*cos(10k)
# For DC=1:     L1=1.000, L2=1.000, Peak=1.000
# For 100Hz sin: L1=0.6366 (-3.92 dB), L2=0.7071 (-3.01 dB), Peak=1.000 (0.00 dB)
# Wait: 100Hz sine has 0 energy at 10kHz, so numerator is identical for (a) and (b)!
# The difference D(b) - D(a) IMMEDIATELY tells us whether denominator is L1 (+3.92 dB), L2 (+3.01 dB), or Peak (0.00 dB)!
N = 32000
for name, base_fn in [
    ("DC = 1.0", lambda i: 1.0),
    ("100 Hz sine (amp=1.0)", lambda i: math.sin(2*math.pi*100.0*i/48000.0)),
    ("100 Hz tri (amp=1.0)", lambda i: 1.0 - 4.0*abs(((i % 480)/480.0) - 0.5)),
]:
    s = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v = 0.8 * (base_fn(i) + 0.025 * math.cos(2*math.pi*10000.0*i/48000.0))
        s[i*2] = v; s[i*2+1] = v
    o = run_sat(s, bs=480) # bs=480 = exact 1 period of 100 Hz!
    bi = max(range(N - 480, N), key=lambda i: abs(s[i*2]))
    sdb = s_db_from_y(s[bi*2], o[bi*2])
    D = -30.0 + 2.0 * sdb
    print(f"  {name:24s}: S_dB={sdb:+8.5f} -> D={D:+8.5f}")

# Also test numerator L1 vs L2 vs Peak: single tone 10k (a=0.03) vs two tones 9.5k+10.5k (same L2 = 0.03/sqrt(2) each, higher peak = 1.414x, lower L1 = 0.90x!)
s1 = array.array("f", [0.0] * (N * 2))
s2 = array.array("f", [0.0] * (N * 2))
for i in range(N):
    v1 = 0.8 * (1.0 + 0.03 * math.cos(2*math.pi*10000.0*i/48000.0))
    v2 = 0.8 * (1.0 + (0.03/math.sqrt(2.0)) * (math.cos(2*math.pi*9600.0*i/48000.0) + math.cos(2*math.pi*10400.0*i/48000.0)))
    s1[i*2] = v1; s1[i*2+1] = v1
    s2[i*2] = v2; s2[i*2+1] = v2
o1 = run_sat(s1, bs=240)
o2 = run_sat(s2, bs=240)
d1 = -30.0 + 2.0 * s_db_from_y(s1[(N-240)*2], o1[(N-240)*2])
d2 = -30.0 + 2.0 * s_db_from_y(s2[(N-240)*2], o2[(N-240)*2])
print(f"  Numerator test: 1-tone(10k) D={d1:+.5f}, 2-tone(9.6k+10.4k, same L2) D={d2:+.5f}, diff={d2-d1:+.5f} dB")

print("\n=== 2. CHECK STEREO COMBINATION IN DETECTOR ===")
# L = DC 1.0, R = DC 1.0 + 0.03*cos(10k) vs both = DC 1.0 + 0.03*cos(10k) vs L=0, R=DC 1.0 + 0.03*cos(10k)
for label, lfn, rfn in [
    ("L=R=DC+0.03*cos10k", lambda i: 0.8*(1+0.03*math.cos(2*math.pi*10000*i/48000)), lambda i: 0.8*(1+0.03*math.cos(2*math.pi*10000*i/48000))),
    ("L=DC, R=DC+0.03*cos10k", lambda i: 0.8, lambda i: 0.8*(1+0.03*math.cos(2*math.pi*10000*i/48000))),
    ("L=0, R=DC+0.03*cos10k", lambda i: 0.0, lambda i: 0.8*(1+0.03*math.cos(2*math.pi*10000*i/48000))),
    ("L=DC+0.03*cos10k, R=-(DC+0.03*cos10k)", lambda i: 0.8*(1+0.03*math.cos(2*math.pi*10000*i/48000)), lambda i: -0.8*(1+0.03*math.cos(2*math.pi*10000*i/48000))),
]:
    s = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        s[i*2] = lfn(i); s[i*2+1] = rfn(i)
    o = run_sat(s, bs=64)
    # Read from R channel (always nonzero)
    x = s[(N-64)*2+1]; y = o[(N-64)*2+1]
    d = -30.0 + 2.0 * s_db_from_y(x, y)
    print(f"  {label:40s}: D={d:+.5f} dB")

print("\n=== 3. FIT FILTER CANDIDATES TO MEASURED |H(f)| ===")
# Measured H_full (using L2) from Step 11:
meas = [
    (4000, -21.1908), (5000, -13.1776), (6000, -7.0517), (7000, -3.1159),
    (8000, -1.3149), (9000, -0.8062), (9500, -0.7991), (10000, -0.8901),
    (11000, -1.3015), (12000, -1.9874), (14000, -4.2797), (16000, -7.9644),
    (18000, -13.1967), (20000, -20.5918), (21000, -25.7407), (22000, -32.8979),
]
# Test Butterworth HPF(ord, f_hp) * Butterworth LPF(ord, f_lp) with bilinear prewarp
def butter_hp_db(f, fc, order, fs=48000.0):
    w = math.tan(math.pi * f / fs)
    wc = math.tan(math.pi * fc / fs)
    return -10.0 * math.log10(1.0 + (wc / w)**(2 * order))

def butter_lp_db(f, fc, order, fs=48000.0):
    w = math.tan(math.pi * f / fs)
    wc = math.tan(math.pi * fc / fs)
    return -10.0 * math.log10(1.0 + (w / wc)**(2 * order))

# Grid search (ord_hp, f_hp, ord_lp, f_lp)
best = (1e9, None)
for oh in [2, 3, 4]:
    for ol in [2, 3, 4]:
        for fhp in range(6000, 9000, 100):
            for flp in range(11000, 16000, 100):
                for off in [0.0, -0.912, -0.60]: # check L2 vs L1 offset!
                    err = max(abs((butter_hp_db(f, fhp, oh) + butter_lp_db(f, flp, ol) + off) - m) for f, m in meas)
                    if err < best[0]:
                        best = (err, (oh, fhp, ol, flp, off))
print(f"  Best Butter HP+LP fit: max_err={best[0]:.4f} dB, params (oh,fhp,ol,flp,off)={best[1]}")

# Also test cascaded identical 2nd-order bandpass (order 2*K)
def bp2_db(f, f0, Q, fs=48000.0):
    w = math.tan(math.pi * f / fs)
    w0 = math.tan(math.pi * f0 / fs)
    # |H(jw)|^2 = ((w/Q)*w0)^2 / ((w0^2 - w^2)^2 + (w*w0/Q)^2)
    num = (w * w0 / Q) ** 2
    den = (w0*w0 - w*w)**2 + num
    return 10.0 * math.log10(num / den)

best_bp = (1e9, None)
for K in [1, 2, 3, 4]:
    for f0 in range(8500, 11500, 100):
        for q10 in range(5, 30):
            Q = q10 / 10.0
            for off in [0.0, -0.8, -0.912]:
                err = max(abs((K * bp2_db(f, f0, Q) + off) - m) for f, m in meas)
                if err < best_bp[0]:
                    best_bp = (err, (K, f0, Q, off))
print(f"  Best K*BP2 fit:        max_err={best_bp[0]:.4f} dB, params (K,f0,Q,off)={best_bp[1]}")

# Also test Linkwitz-Riley (two cascaded Butter2 -> LR4!) or Chebyshev / Bessel / Butter4 bandpass
# Wait: Butter4 HPF (fhp) + Butter4 LPF (flp) with exact fhp, flp
oh, fhp, ol, flp, off = best[1]
for f, m in meas:
    pred = butter_hp_db(f, fhp, oh) + butter_lp_db(f, flp, ol) + off
    print(f"    f={f:5d}: meas={m:+8.4f}  pred={pred:+8.4f}  diff={m-pred:+7.4f}")
