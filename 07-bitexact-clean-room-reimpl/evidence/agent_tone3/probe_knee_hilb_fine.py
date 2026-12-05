"""1. Fine 0.1 dB scan of exact soft-knee f(u) from u=-2.5 to +3.5 at bs=4 (calibrated for lp_g).
2. Fine Hilbert phase-ripple / AC-to-DC spectrum vs frequency for type=15 (f0=200, 600, 2000, 6000, 12000 Hz)
   and type=17 (Slot 8, f0=360 Hz)!
"""
import array
import math
import sys

ROOT = "/Users/user/gravity/audio_investigation/bitexact_reimpl"
sys.path.insert(0, ROOT)
import oracle

fs = 48000.0

def solo_t2_slot0(f0, Q, g_db, ratio, thresh_db, ar_en=0, att=0.0, rel=0.0, ch_mask=3):
    ov = []
    for s in range(25):
        base = 14 + s * 10
        if s == 0:
            ov.extend([
                ("Tone2", base + 0, 3.0),
                ("Tone2", base + 1, 15.0),
                ("Tone2", base + 2, float(g_db)),
                ("Tone2", base + 3, float(f0)),
                ("Tone2", base + 4, float(Q)),
                ("Tone2", base + 5, float(ratio)),
                ("Tone2", base + 6, float(thresh_db)),
                ("Tone2", base + 7, float(ch_mask)),
            ])
        else:
            ov.append(("Tone2", base + 0, 1.0))
    ov.extend([("Tone2", 616, float(att)), ("Tone2", 617, float(rel)), ("Tone2", 618, float(ar_en))])
    return ov

def make_stereo_sine(N, f0, amp, phase=0.0):
    buf = array.array("f", [0.0] * (2 * N))
    w = 2.0 * math.pi * f0 / fs
    for n in range(N):
        v = amp * math.sin(w * n + phase)
        buf[2 * n] = v
        buf[2 * n + 1] = v
    return buf

def rms_ch0(buf, start, end):
    s = 0.0
    for n in range(start, end):
        v = buf[2 * n]
        s += v * v
    return math.sqrt(s / (end - start))

N = 24576
ov_byp = [("Tone2", 14 + s * 10, 1.0) for s in range(25)]

print("=== 1. Fine 0.125 dB Soft-Knee Scan (bs=4, f0=997 Hz, Q=1.0, R=2.0, ar_en=0) ===")
x997 = make_stereo_sine(N, 997.0, 0.1)
y_byp = oracle.run_box("Tone2", x997, in_ch=2, block_size=4, mvsc=0.0, overrides=ov_byp)
r_byp = rms_ch0(y_byp, 18000, N)

# Calibrate EXACT G_out(G_in) curve at bs=4 via hard-clamped g_max in 0.05 dB steps from 0 to -2.5 dB!
# Wait: even simpler! For each measured g_out, we know its exact g_in by testing g_max = -cut_est with T=-80, R=100!
# Or build a 26-point LUT of g_in -> g_out on [0, -2.5 dB] so we invert bs=4 sawtooth to 0.0005 dB!
lut_in, lut_out = [], []
for k in range(26):
    gdb = -0.1 * k
    ov = solo_t2_slot0(997.0, 1.0, gdb, 100.0, -80.0, ar_en=0)
    y = oracle.run_box("Tone2", x997, in_ch=2, block_size=4, mvsc=0.0, overrides=ov)
    go = rms_ch0(y, 18000, N) / r_byp
    lut_in.append(gdb)
    lut_out.append(20.0 * math.log10(go))

def inv_bs4(gout_db):
    # piecewise linear invert lut_out -> lut_in (descending)
    for i in range(len(lut_out) - 1):
        if lut_out[i] >= gout_db >= lut_out[i+1]:
            t = (lut_out[i] - gout_db) / (lut_out[i] - lut_out[i+1] + 1e-12)
            return lut_in[i] + t * (lut_in[i+1] - lut_in[i])
    return gout_db - 0.025

# Measure linear ref at T=-40, g=-24 -> use bias at -10 dB
ov_c10 = solo_t2_slot0(997.0, 1.0, -10.0, 100.0, -80.0, ar_en=0)
y_c10 = oracle.run_box("Tone2", x997, in_ch=2, block_size=4, mvsc=0.0, overrides=ov_c10)
bias10 = 20.0 * math.log10(rms_ch0(y_c10, 18000, N) / r_byp) - (-10.0)
ov_lin = solo_t2_slot0(997.0, 1.0, -24.0, 2.0, -40.0, ar_en=0)
y_lin = oracle.run_box("Tone2", x997, in_ch=2, block_size=4, mvsc=0.0, overrides=ov_lin)
cut_lin = -(20.0 * math.log10(rms_ch0(y_lin, 18000, N) / r_byp) - bias10)
le = -40.0 + cut_lin / 0.5
print(f"  bias10={bias10:+.5f} dB, exact lvl_eff={le:.6f} dB")

prev_f = None
prev_u = None
print(f"{'u (dB)':>7s} | {'f(u)':>9s} {'excess':>9s} {'df/du':>8s}")
for k in range(-20, 29):
    u = k * 0.125
    T = le - u
    ov = solo_t2_slot0(997.0, 1.0, -24.0, 2.0, T, ar_en=0)
    y = oracle.run_box("Tone2", x997, in_ch=2, block_size=4, mvsc=0.0, overrides=ov)
    go_db = 20.0 * math.log10(rms_ch0(y, 18000, N) / r_byp)
    cut = -inv_bs4(go_db)
    fu = cut / 0.5
    ex = fu - max(0.0, u)
    slp = (fu - prev_f) / (u - prev_u) if prev_f is not None else 0.0
    print(f"{u:+7.3f} | {fu:9.5f} {ex:+9.5f} {slp:8.4f}")
    prev_f, prev_u = fu, u

print("\n=== 2. Hilbert phase-ripple vs frequency (probe at f = 3000, 6000, 12000 Hz by sweeping phase 0..pi) ===")
# Wait: at ANY f_probe = 3000 Hz (period 16 samples!), (i & 15) == 0 ALWAYS samples the EXACT SAME phase of the
# Hilbert envelope! So sweeping sine phase 0..pi in 8 steps directly measures the EXACT peak-to-peak Hilbert
# phase error |phi_A(f) - phi_B(f) - 90 deg| at f = 3000, 6000, 12000 Hz (and 1500 Hz -> 2 phases)!
# Even better: use f_test = 1500, 3000, 6000, 12000 Hz with varying f0!
for f0 in [200.0, 600.0, 1000.0, 1910.0, 3000.0, 6000.0, 12000.0]:
    # Test at f_sig = 3000 Hz (exact 16-sample period!) if within BP? Use Q=0.1 so BP is super wide!
    # Wait: test at f_sig = 3000 Hz AND f_sig = 6000 Hz AND f_sig = 12000 Hz!
    res = []
    for f_sig in [3000.0, 6000.0, 12000.0]:
        vals = []
        for ph_i in range(8):
            ph = ph_i * math.pi / 8.0
            x = make_stereo_sine(16384, f_sig, 0.2, phase=ph)
            ov = solo_t2_slot0(f0, 0.2, -24.0, 2.0, -50.0, ar_en=0)
            y = oracle.run_box("Tone2", x, in_ch=2, block_size=4, mvsc=0.0, overrides=ov)
            r = rms_ch0(y, 12000, 16384)
            vals.append(20.0 * math.log10(r + 1e-12))
        pp_cut = max(vals) - min(vals)  # peak-to-peak cut variation in dB -> 2 * pp_cut is p-p env variation in dB!
        pp_env = 2.0 * pp_cut
        # Convert pp_env (dB) to phase error |dphi| from 90 deg:
        # 10^(pp_env/20) = sqrt((1 + sin|dphi|)/(1 - sin|dphi|)) -> sin|dphi| = (ratio^2 - 1)/(ratio^2 + 1)
        rat = 10.0 ** (pp_env / 20.0)
        s = (rat * rat - 1.0) / (rat * rat + 1.0)
        dphi = math.degrees(math.asin(min(1.0, max(0.0, s))))
        res.append(f"@{int(f_sig)}Hz:pp={pp_env:.2f}dB(dphi={dphi:.1f}deg)")
    print(f"  f0={f0:7.1f} Hz | " + " | ".join(res))
