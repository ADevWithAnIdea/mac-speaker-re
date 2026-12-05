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

print("=== 1. PeakOnly exact release start sample vs impulse offset inside 256-chunk ===")
# Put tiny 12kHz probe ONLY after imp_out + 100 (or use tiny 1e-4 12kHz with cos/sin ONLY at samples >= 2400)
# Wait: even cleaner! Measure g4(n) cleanly by using a 12kHz probe that starts at n=0 with TINY eps=1e-5,
# EXCEPT zero it out near n=2048+off so it NEVER perturbs the impulse peak!!
Nq = 4096
eps = 1e-4
for off in (0, 32, 64, 95, 96, 128, 192, 255):
    imp_in = 2048 + off
    imp_out = imp_in + 352
    x0 = array.array("f", [0.0] * (Nq * 4))
    xc = array.array("f", [0.0] * (Nq * 4))
    xs = array.array("f", [0.0] * (Nq * 4))
    x0[imp_in * 4] = 2.0
    for i in range(Nq):
        xc[i*4] = x0[i*4]
        xs[i*4] = x0[i*4]
        # Only add 12kHz probe FAR from imp_in (outside +/- 200 samples of imp_in so it can't perturb impulse peak!)
        if abs(i - imp_in) > 200:
            xc[i*4] += eps * math.cos(2.0 * math.pi * 12000.0 * i / fs)
            xs[i*4] += eps * math.sin(2.0 * math.pi * 12000.0 * i / fs)
    y0 = oracle.run_box("LSM", x0, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
    yc = oracle.run_box("LSM", xc, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
    ys = oracle.run_box("LSM", xs, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
    # Wait: probe is zeroed in [imp_in-200 .. imp_in+200], so in output it's zeroed in [imp_out-200 .. imp_out+200]!
    # Instead, just use eps=1e-5 everywhere and check where g4 rises > g_min + 2e-4!
    xc2 = array.array("f", [0.0] * (Nq * 4))
    xs2 = array.array("f", [0.0] * (Nq * 4))
    for i in range(Nq):
        xc2[i*4] = x0[i*4] + 1e-5 * math.cos(2.0 * math.pi * 12000.0 * i / fs)
        xs2[i*4] = x0[i*4] + 1e-5 * math.sin(2.0 * math.pi * 12000.0 * i / fs)
    yc2 = oracle.run_box("LSM", xc2, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
    ys2 = oracle.run_box("LSM", xs2, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
    g = [math.hypot((yc2[i*4]-y0[i*4])/1e-5, (ys2[i*4]-y0[i*4])/1e-5) for i in range(Nq)]
    i_atk = next(i for i in range(1800, 3200) if g[i] < 0.9999)
    # g_flat at i_atk + 165
    g_flat = g[i_atk + 165]
    i_rel = next(i for i in range(i_atk + 165, 3600) if g[i] > g_flat + 5e-4)
    print(f"  imp_in={imp_in:4d} (off={off:3d}, fb_ctr={imp_in+160:4d}, imp_out={imp_out:4d}): atk_start={i_atk:4d}, g_flat={g_flat:.7f}, rel_start={i_rel:4d} (rel - atk = {i_rel - i_atk}, rel - imp_out = {i_rel - imp_out:+4d})")

print("\n=== 2. Check exact g4_flat vs amp (zero-perturbation via impulse+tiny DC? No, eps=1e-6!) ===")
eff_amp = 1.0 - 10.0**(-36.0/20.0)
for amp in (1.2, 1.5, 2.0, 4.0, 10.0):
    x0 = array.array("f", [0.0] * (Nq * 4))
    x0[2048 * 4] = amp
    y0 = oracle.run_box("LSM", x0, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
    # Measure exact ratio of y0[2400+lag] to Band 4 FIR tap h4[159+lag] for lag = 1..20!
    # Since u[2048+lag] = 0 for lag != 0, y0[2400+lag] = (g4 - 1.0) * h4[159+lag] * amp!!
    #Wait: sum_b h_b[159+lag] == 0 for lag != 0! So if g0=g1=g2=g3=1.0 and only Band 4 has g4, then
    # y0[2400+lag] = (g4 - 1.0) * h4[159+lag] * amp EXACTLY!!
    # Compute exact h4[159+lag] from 320-pt IDFT:
    W4 = [0.0] * 161
    for k in range(161):
        if k >= 13: W4[k] = 1.0
        elif k > 6: W4[k] = 0.5 * (1.0 - math.cos(math.pi * (k - 6) / 7.0))
    def h4_tap(lag):
        s = W4[0] + W4[160] * ((-1) ** lag)
        for k in range(1, 160):
            s += 2.0 * W4[k] * math.cos(2.0 * math.pi * k * lag / 320.0)
        return s / 320.0
    h4_0 = h4_tap(0)
    h4_1 = h4_tap(1)
    h4_5 = h4_tap(5)
    g4_from_0 = (y0[2400*4] - amp * (1.0 - h4_0)) / (amp * h4_0)
    g4_from_1 = 1.0 + y0[2401*4] / (amp * h4_1)
    g4_from_5 = 1.0 + y0[2405*4] / (amp * h4_5)
    g4_wf = (eff_amp - amp * (1.0 - h4_0)) / (amp * h4_0)
    print(f"  amp={amp:5.2f}: g4(lag0)={g4_from_0:.9f}, g4(lag1)={g4_from_1:.9f}, g4(lag5)={g4_from_5:.9f} | wf={g4_wf:.9f} | ratio={g4_from_0/g4_wf:.9f} | diff_wf={g4_from_0-g4_wf:+.9f}")

print("\n=== 3. VelOnly single-sine 150Hz & 521Hz: inspect exact sample-by-sample gain waveform! ===")
ov_vel_clean = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 30.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
]
for f_hz in (150.0, 600.0):
    N8 = 8192
    x = array.array("f", [0.0] * (N8 * 4))
    for i in range(N8):
        env = min(1.0, i / 500.0)
        x[i*4] = 0.50 * env * math.sin(2.0 * math.pi * f_hz * i / fs)
    y = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_vel_clean)
    # Print g(i) = y[i] / x[i-352] at peaks of x[i-352] across frames 4096..5120!
    print(f"\n  --- f = {f_hz} Hz (peaks of delayed input in [4096..5120]) ---")
    peaks = []
    for i in range(4096, 5120):
        u0 = x[(i-352-1)*4]; u1 = x[(i-352)*4]; u2 = x[(i-352+1)*4]
        if abs(u1) > abs(u0) and abs(u1) >= abs(u2) and abs(u1) > 0.4:
            peaks.append((i, i % 256, y[i*4] / u1))
    for i, m, g in peaks[:12]:
        print(f"    i={i:4d} (mod256={m:3d}): g={g:.8f}")
