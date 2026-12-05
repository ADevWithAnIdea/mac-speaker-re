import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0
ov_pk = [
    ("LSM", 1048580, 1.0), ("LSM", 1048590, 0.0), ("LSM", 1048581, 0.0),
    ("LSM", 1048582, 0.0), ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0),
    ("LSM", 1048587, 0.0),
]

print("=== 1. EXACT Band 4 gain curve g4(n) on PeakOnly single impulse (2.0 at n=2048+off) ===")
# Use DIFFERENTIAL probe: y_diff = LSM(imp + eps * sin(4800Hz)) - LSM(imp) divided by eps*sin(4800Hz)!
#Wait: 4800 Hz has period = 10 samples (and 12000 Hz has period 4 samples: [0, 1, 0, -1]!)
# EVEN BETTER: use TWO quadrature runs: eps*cos(12kHz) and eps*sin(12kHz)!!
# At 12 kHz (fs/4), 100% of energy is in Band 4 (h4(12kHz) == 1.0 exactly!), and cos^2+sin^2 == 1 at EVERY SINGLE SAMPLE!
# So sqrt((dc)^2 + (ds)^2) / eps gives the EXACT sample-by-sample Band 4 gain g4[n] to 1e-6 at EVERY SAMPLE n!!
Nq = 4096
eps = 1e-4

def measure_band_gain_curve(base_sig, probe_freq, overrides):
    x0 = array.array("f", [0.0] * (Nq * 4))
    xc = array.array("f", [0.0] * (Nq * 4))
    xs = array.array("f", [0.0] * (Nq * 4))
    for i in range(Nq):
        b = base_sig[i]
        x0[i*4] = b
        xc[i*4] = b + eps * math.cos(2.0 * math.pi * probe_freq * i / fs)
        xs[i*4] = b + eps * math.sin(2.0 * math.pi * probe_freq * i / fs)
    y0 = oracle.run_box("LSM", x0, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=overrides)
    yc = oracle.run_box("LSM", xc, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=overrides)
    ys = oracle.run_box("LSM", xs, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=overrides)
    g = []
    for i in range(Nq):
        dc = (yc[i*4] - y0[i*4]) / eps
        ds = (ys[i*4] - y0[i*4]) / eps
        g.append(math.hypot(dc, ds))
    return g, [y0[i*4] for i in range(Nq)]

for off in (0, 64, 128):
    sig = [0.0] * Nq
    sig[2048 + off] = 2.0
    g4, y0 = measure_band_gain_curve(sig, 12000.0, ov_pk)
    imp_out = 2048 + off + 352
    # Find first sample where g4 < 0.999999 and minimum sample and where release starts!
    i_start = next((i for i in range(1800, 3000) if g4[i] < 0.999999), -1)
    g_min = min(g4[2000:3000])
    i_mins = [i for i in range(2000, 3000) if abs(g4[i] - g_min) < 1e-6]
    print(f"\n--- Imp at {2048+off} (off={off:3d}, imp_out={imp_out}) ---")
    print(f"  start={i_start} (imp_out - start = {imp_out - i_start}), min_g={g_min:.9f}, flat_min_range=[{i_mins[0]}..{i_mins[-1]}] (len={len(i_mins)}, rel_start - imp_out = {i_mins[-1]+1 - imp_out})")
    if off == 0:
        # Print exact attack ramp first 10 and last 10 samples!
        print("  Attack ramp start:")
        for k in range(8):
            i = i_start + k
            f_emp = (1.0 - g4[i]) / (1.0 - g_min)
            f_k1  = 0.5 * (1.0 - math.cos(math.pi * (k + 1) / 160.0))
            f_k   = 0.5 * (1.0 - math.cos(math.pi * k / 160.0))
            f_161 = 0.5 * (1.0 - math.cos(math.pi * (k + 1) / 161.0))
            print(f"    k={k:3d} (i={i}): g4={g4[i]:.9f}, f_emp={f_emp:.9f}, cos(k+1)/160={f_k1:.9f}, cos(k+1)/161={f_161:.9f}")
        print("  Around imp_out (2395..2408):")
        for i in range(imp_out - 5, imp_out + 8):
            f_emp = (1.0 - g4[i]) / (1.0 - g_min)
            print(f"    i={i} (dt={i-imp_out:+3d}): g4={g4[i]:.9f}, f_emp={f_emp:.9f}")
        print("  Release start (around i_mins[-1]):")
        i_r0 = i_mins[-1]
        for k in range(-2, 10):
            i = i_r0 + k
            ratio = (1.0 - g4[i]) / (1.0 - g4[i-1]) if g4[i-1] < 0.9999 else 0.0
            print(f"    i={i} (dt={i-imp_out:+4d}): g4={g4[i]:.9f}, (1-g)/(1-g_prev)={ratio:.9f}")

print("\n=== 2. Check exact g4_min vs amp for imp=1.2, 2.0, 4.0, 10.0 ===")
eff_amp = 1.0 - 10.0**(-36.0/20.0)
for amp in (1.2, 2.0, 4.0, 10.0):
    sig = [0.0] * Nq
    sig[2048] = amp
    g4, y0 = measure_band_gain_curve(sig, 12000.0, ov_pk)
    g_min = min(g4[2000:3000])
    # Exact Band 4 impulse response at lag 0 is 301/320 = 0.940625, sum of bands 0..3 is 19/320 = 0.059375!
    c4 = amp * (301.0 / 320.0)
    c03 = amp * (19.0 / 320.0)
    g4_exact_no_margin = (eff_amp - c03) / c4
    print(f"  amp={amp:5.2f}: g4_min={g_min:.9f}, g4(imp_out)={g4[2400]:.9f}, g4_exact_wf={g4_exact_no_margin:.9f}, ratio={g_min/g4_exact_no_margin:.9f}, y_pred_from_g4={c03 + g4[2400]*c4:.9f}, y_or={y0[2400]:.9f}")
