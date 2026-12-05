"""Pin exact Cubic B-Spline LUT spacing to 0.0001 dB (across 80 dB span: -90..-84 and -10..-4 dB),
find LUT lower/upper bounds, and confirm Tone1 (ar_en=1) uses the exact same LUT grid!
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
offset = -0.04847
b03 = +0.02934

pts = []
for label, start_db in [("VLOW [-92..-86]", -92.0), ("HIGH [-12..-6]", -12.0)]:
    print(f"=== {label} (u=0, R=2, bs=4) ===")
    for k in range(25):
        nom = start_db + k * 0.25
        A = 10.0 ** (nom / 20.0)
        lvl = nom + offset
        x = make_stereo_sine(N, 997.0, A)
        rb = rms_ch0(x, 15000, N)
        y = oracle.run_box("Tone2", x, in_ch=2, block_size=4, mvsc=0.0, overrides=solo_t2_slot0(997.0, 1.0, -24.0, 2.0, lvl))
        fv = -(20.0 * math.log10(rms_ch0(y, 15000, N) / rb) - b03) / 0.5
        pts.append((lvl, fv))
        if k % 4 == 0:
            print(f"  lvl={lvl:+7.3f} -> f(0)={fv:.5f}")

def bsp3(t):
    return [(1-t)**3/6, (3*t**3-6*t**2+4)/6, (-3*t**3+3*t**2+3*t+1)/6, t**3/6]

def pred_bsp3(step, orig, lvl):
    pos = (lvl - orig) / step
    k = int(math.floor(pos))
    t = pos - k
    w = bsp3(t)
    val = 0.0
    for j, idx in enumerate([k-1, k, k+1, k+2]):
        val += w[j] * max(0.0, orig + idx * step - lvl)
    return val

best = (999.0, 0.0, 0.0)
for is_ in range(23000, 23600, 5):
    step = is_ * 0.0001
    for io in range(40):
        orig = io * step / 40.0
        se = sum((pred_bsp3(step, orig, lvl) - fv)**2 for lvl, fv in pts)
        rmse = math.sqrt(se / len(pts))
        if rmse < best[0]:
            best = (rmse, step, orig)
# Ultra-fine around best
bs_, bo_ = best[1], best[2]
for is_ in range(-100, 101):
    step = bs_ + is_ * 0.00001
    for io in range(-50, 51):
        orig = bo_ + io * 0.001
        se = sum((pred_bsp3(step, orig, lvl) - fv)**2 for lvl, fv in pts)
        rmse = math.sqrt(se / len(pts))
        if rmse < best[0]:
            best = (rmse, step, orig)
print(f"\n80-dB SPAN FIT: step = {best[1]:.6f} dB, orig (mod step) = {best[2]:+.5f} dB | RMSE = {best[0]:.5f} dB")
s = best[1]
for name, cand in [
    ("100/43", 100.0/43.0),
    ("140/60", 140.0/60.0),
    ("150/64", 150.0/64.0),
    ("128/55", 128.0/55.0),
    ("20*log10(1.307)", 20*math.log10(1.307)),
    ("ln(10) = 2.302585", math.log(10.0)),
    ("2.325", 2.325),
    ("2.32558 (100/43)", 100.0/43.0),
    ("120/51.6", 120.0/51.6),
    ("144/62", 144.0/62.0),
    ("150/64.5", 150.0/64.5),
    ("240/103", 240.0/103.0),
    ("1000/430", 1000.0/430.0),
    ("1/0.43", 1.0/0.43),
    ("2.3255814 @ orig=0", 100.0/43.0),
    ("300/129", 300.0/129.0),
    ("200/86", 200.0/86.0),
    ("10*log10(2)*...", 10*math.log10(2)*0.7725),
]:
    r0 = math.sqrt(sum((pred_bsp3(cand, 0.0, lvl) - fv)**2 for lvl, fv in pts) / len(pts))
    print(f"  {name:22s} ({cand:.6f}): rmse@orig=0 = {r0:.5f}")

print("\n=== Check LUT lower/upper edge (lvl = -130..+30 dB, T = lvl - 10 dB -> expect 5.0 dB cut) ===")
for nom in [-130, -125, -120, -115, -110, -105, -100, -95, -90, 0, +10, +20, +25, +30]:
    A = 10.0 ** (nom / 20.0)
    x = make_stereo_sine(N, 997.0, A)
    rb = rms_ch0(x, 15000, N)
    # T = nom - 10 -> expect 5.0 dB cut if inside LUT!
    y = oracle.run_box("Tone2", x, in_ch=2, block_size=4, mvsc=0.0, overrides=solo_t2_slot0(997.0, 1.0, -24.0, 2.0, nom - 10.0))
    cut = -20.0 * math.log10(rms_ch0(y, 15000, N) / rb)
    print(f"  nom={nom:+4d} dB, T={nom-10:+4d} dB -> cut={cut:.4f} dB")

print("\n=== Check Tone1 (ar_en=1, att=0, rel=0, bs=512) shift-invariance at u=0 across -25..-20 dB ===")
for k in range(13):
    nom = -25.0 + k * 0.4
    A = 10.0 ** (nom / 20.0)
    x = make_stereo_sine(N, 574.765, A)
    rb = rms_ch0(x, 15000, N)
    ov = [("Tone1", 14, 1.0), ("Tone1", 26, -24.0), ("Tone1", 30, nom), ("Tone1", 616, 0.0), ("Tone1", 617, 0.0), ("Tone1", 618, 1.0)]
    y = oracle.run_box("Tone1", x, in_ch=2, block_size=512, mvsc=0.0, overrides=ov)
    cut = -(20.0 * math.log10(rms_ch0(y, 15000, N) / rb) - 0.11785)
    print(f"  Tone1 nom={nom:+6.2f} -> f(0)={cut/0.5:.5f} | bsp3(100/43,0)={pred_bsp3(100.0/43.0, 0.0, nom):.5f}")
