"""Pin exact Cubic B-Spline LUT grid spacing (to 0.0005 dB!) and origin (to 0.005 dB!)
by measuring f(u=0) across TWO wide-apart windows: [-52..-46 dB] and [-14..-8 dB] (~38 dB = ~16 periods apart!),
AND check whether the LUT stores dB gain or linear gain G = 10^(g/20),
AND check whether Tone1 (ar_en=1) uses the EXACT SAME LUT!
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

def make_stereo_sine(N, f0, amp):
    buf = array.array("f", [0.0] * (2 * N))
    w = 2.0 * math.pi * f0 / fs
    for n in range(N):
        v = amp * math.sin(w * n)
        buf[2 * n] = v
        buf[2 * n + 1] = v
    return buf

def rms_ch0(buf, start, end):
    s = 0.0
    for n in range(start, end):
        v = buf[2 * n]
        s += v * v
    return math.sqrt(s / (end - start))

N = 20480
x0 = make_stereo_sine(N, 997.0, 0.1)
rb0 = rms_ch0(x0, 15000, N)
b03 = 20.0 * math.log10(rms_ch0(oracle.run_box("Tone2", x0, in_ch=2, block_size=4, mvsc=0.0, overrides=solo_t2_slot0(997.0, 1.0, -0.3, 100.0, -80.0)), 15000, N) / rb0) + 0.3
ov_lin = solo_t2_slot0(997.0, 1.0, -24.0, 2.0, -40.0)
cut_lin = -(20.0 * math.log10(rms_ch0(oracle.run_box("Tone2", x0, in_ch=2, block_size=4, mvsc=0.0, overrides=ov_lin), 15000, N) / rb0) - 0.028)
le_ref = -40.0 + cut_lin / 0.5  # exact lvl_eff at A = 0.1 (-20 dB nominal)
offset = le_ref - (-20.0)
print(f"offset = {offset:+.5f} dB, b03 = {b03:+.5f} dB")

pts = []
for label, start_db in [("LOW [-52..-46]", -52.0), ("HIGH [-14..-8]", -14.0)]:
    print(f"\n=== {label} (u = 0.0 dB, R = 2.0, bs = 4) ===")
    for k in range(25):
        nom = start_db + k * 0.25
        A = 10.0 ** (nom / 20.0)
        lvl = nom + offset
        x = make_stereo_sine(N, 997.0, A)
        rb = rms_ch0(x, 15000, N)
        y = oracle.run_box("Tone2", x, in_ch=2, block_size=4, mvsc=0.0, overrides=solo_t2_slot0(997.0, 1.0, -24.0, 2.0, lvl))
        fv = -(20.0 * math.log10(rms_ch0(y, 15000, N) / rb) - b03) / 0.5
        pts.append((lvl, fv))
        print(f"  lvl={lvl:+7.3f} -> f(0)={fv:.5f}")

def bsp3(t):
    return [(1-t)**3/6, (3*t**3-6*t**2+4)/6, (-3*t**3+3*t**2+3*t+1)/6, t**3/6]

def pred_bsp3(step, orig, lvl, in_lin=False, slope=0.5):
    pos = (lvl - orig) / step
    k = int(math.floor(pos))
    t = pos - k
    w = bsp3(t)
    T = lvl
    if not in_lin:
        val = 0.0
        for j, idx in enumerate([k-1, k, k+1, k+2]):
            L = orig + idx * step
            val += w[j] * max(0.0, L - T)
        return val
    else:
        gval = 0.0
        for j, idx in enumerate([k-1, k, k+1, k+2]):
            L = orig + idx * step
            cut = slope * max(0.0, L - T)
            gval += w[j] * (10.0 ** (-cut / 20.0))
        return (-20.0 * math.log10(gval)) / slope

print("\n=== High-precision fit of (step, orig) across 44 dB span! ===")
for in_lin in [False, True]:
    best = (999.0, 0.0, 0.0)
    # Coarse
    for is_ in range(2200, 2500):
        step = is_ * 0.001
        for io in range(0, 60):
            orig = -120.0 + io * step / 60.0
            se = 0.0
            for lvl, fv in pts:
                d = pred_bsp3(step, orig, lvl, in_lin) - fv
                se += d*d
            rmse = math.sqrt(se / len(pts))
            if rmse < best[0]:
                best = (rmse, step, orig)
    # Fine around best
    b_step, b_orig = best[1], best[2]
    for is_ in range(-100, 101):
        step = b_step + is_ * 0.0001
        for io in range(-50, 51):
            orig = b_orig + io * 0.002
            se = 0.0
            for lvl, fv in pts:
                d = pred_bsp3(step, orig, lvl, in_lin) - fv
                se += d*d
            rmse = math.sqrt(se / len(pts))
            if rmse < best[0]:
                best = (rmse, step, orig)
    print(f"  in_lin={str(in_lin):5s} | best step={best[1]:.5f} dB, orig={best[2]:+.5f} dB | RMSE={best[0]:.5f} dB")
    # Print implied integer counts for standard ranges
    s = best[1]
    for rng in [96, 100, 120, 140, 144, 150, 160, 180, 200, 240]:
        print(f"    rng={rng:3d} dB -> N={rng/s:.3f} (0 mod step = {(0 - best[2]) / s:.3f})")

print("\n=== Check exact clean candidates (150/64, 140/60, 144/62, 120/51, 20*log10(2)/2.57, etc.) ===")
for name, s, o in [
    ("150/64 (2.34375) @ -120", 150.0/64.0, -120.0),
    ("150/64 (2.34375) @ -126", 150.0/64.0, -126.0),
    ("140/60 (2.33333) @ -120", 140.0/60.0, -120.0),
    ("144/64 (2.25000) @ -120", 144.0/64.0, -120.0),
    ("120/50 (2.40000) @ -120", 120.0/50.0, -120.0),
    ("120/51 (2.35294) @ -120", 120.0/51.0, -120.0),
    ("120/52 (2.30769) @ -120", 120.0/52.0, -120.0),
    ("150/63 (2.38095) @ -120", 150.0/63.0, -120.0),
]:
    best_o = (999.0, 0.0)
    for io in range(100):
        oo = -120.0 + io * s / 100.0
        rmse = math.sqrt(sum((pred_bsp3(s, oo, lvl, False) - fv)**2 for lvl, fv in pts) / len(pts))
        if rmse < best_o[0]: best_o = (rmse, oo)
    rmse0 = math.sqrt(sum((pred_bsp3(s, o, lvl, False) - fv)**2 for lvl, fv in pts) / len(pts))
    print(f"  {name:26s}: rmse@o={rmse0:.5f} | best_o={best_o[1]:+.4f} (rmse={best_o[0]:.5f})")
