"""1. Verify exact soft-knee f(u) by varying AMPLITUDE A (fixed T=-20) vs varying T (fixed A=0.1),
   AND verify Type 17 (Slot 8) upward-boost knee!
2. Decoupled Hilbert phase-error spectrum probe (L=probe, R=signal, ch_mask=1) for f0=300, 1000, 3000, 6000 Hz!
3. Check if Tone1 (ar_en=1, att=0, rel=0) has the EXACT SAME lp_g step response as Tone2 (ar_en=0)!
"""
import array
import math
import sys

ROOT = "/Users/user/gravity/audio_investigation/bitexact_reimpl"
sys.path.insert(0, ROOT)
import oracle

fs = 48000.0

def solo_t2_slot0(f0, Q, g_db, ratio, thresh_db, ar_en=0, att=0.0, rel=0.0, ch_mask=3, stype=15):
    ov = []
    for s in range(25):
        base = 14 + s * 10
        if s == 0:
            ov.extend([
                ("Tone2", base + 0, 3.0),
                ("Tone2", base + 1, float(stype)),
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

print("=== 1. Verify soft-knee by varying AMPLITUDE A (fixed T=-20, f0=997 Hz, R=2, bs=4) ===")
# First calibrate unity bs=4 bias (~+0.025 dB)
x0 = make_stereo_sine(N, 997.0, 0.1)
r0 = rms_ch0(oracle.run_box("Tone2", x0, in_ch=2, block_size=4, mvsc=0.0, overrides=ov_byp), 18000, N)
bias = 20.0 * math.log10(rms_ch0(oracle.run_box("Tone2", x0, in_ch=2, block_size=4, mvsc=0.0, overrides=solo_t2_slot0(997.0, 1.0, -1.0, 100.0, -80.0)), 18000, N) / r0) + 1.0
print(f"  bs=4 bias @ -1dB = {bias:+.5f} dB")
for u in [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 0.75, 0.875, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]:
    A = 0.1 * (10.0 ** (u / 20.0))
    x = make_stereo_sine(N, 997.0, A)
    rb = rms_ch0(x, 18000, N)
    ov = solo_t2_slot0(997.0, 1.0, -24.0, 2.0, -20.0, ar_en=0)
    y = oracle.run_box("Tone2", x, in_ch=2, block_size=4, mvsc=0.0, overrides=ov)
    cut = -(20.0 * math.log10(rms_ch0(y, 18000, N) / rb) - bias)
    fu = cut / 0.5
    print(f"  vary-A u={u:+6.3f} -> f(u)={fu:8.4f} (ex={fu-max(0.0,u):+8.4f})")

print("\n=== 2. Check Type 17 (Slot 8) upward-boost knee (f0=360 Hz, g=+12, R=2.5, T=-20, bs=4) ===")
# Probe at 30 Hz (well inside LP1 passband where shelf gain = G exactly!)
x30 = make_stereo_sine(N, 30.0, 0.1)
rb30 = rms_ch0(x30, 18000, N)
slope17 = 1.0 - 1.0 / 2.5
# Measure far-in-linear boost at T = -10 (so T - L = +10 dB -> boost = 0.6 * 10 = +6.0 dB)
ov17_l = solo_t2_slot0(360.0, 1.0, 12.0, 2.5, -10.0, ar_en=0, stype=17)
y17_l = oracle.run_box("Tone2", x30, in_ch=2, block_size=4, mvsc=0.0, overrides=ov17_l)
boost_l = 20.0 * math.log10(rms_ch0(y17_l, 18000, N) / rb30) - bias
le17 = -10.0 - boost_l / slope17
print(f"  Type 17 @ 30 Hz: boost@T=-10 = {boost_l:+.4f} dB -> le17 = {le17:.4f} dB")
for u in [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 0.875, 1.0, 1.5, 2.0, 2.5, 3.0]:
    # u = T - L -> T = le17 + u
    ov = solo_t2_slot0(360.0, 1.0, 12.0, 2.5, le17 + u, ar_en=0, stype=17)
    y = oracle.run_box("Tone2", x30, in_ch=2, block_size=4, mvsc=0.0, overrides=ov)
    boost = 20.0 * math.log10(rms_ch0(y, 18000, N) / rb30) - bias
    fu = boost / slope17
    print(f"  type17 u={u:+6.3f} -> f(u)={fu:8.4f} (ex={fu-max(0.0,u):+8.4f})")

print("\n=== 3. Decoupled Hilbert phase-error spectrum (L=12kHz tiny probe, R=f_sig, ch_mask=1) ===")
# Wait: L is at f0=12000 Hz? No, we want to test ANY f0! So put L = 1e-4 * sin(2*pi*f0*n/fs) (tiny, -80 dB!)
# and R = 0.2 * sin(2*pi*f_sig*n/fs + ph) (-14 dB, dominates L+R!). Then outL = G * L (at f0)!!
# Wait: since L is at f0, |BP(f0)| = 1.0 and phase=0 -> outL = G * L!
# Test at f_sig = 3000, 6000, 12000 Hz (multiples of 48000/16 = 3000 Hz!) with Q=0.15 so BP passes f_sig!
for f0 in [300.0, 1000.0, 3000.0, 6000.0, 12000.0]:
    res = []
    for f_sig in [3000.0, 6000.0, 12000.0]:
        vals = []
        for ph_i in range(8):
            ph = ph_i * math.pi / 8.0
            buf = array.array("f", [0.0] * (2 * 16384))
            w0 = 2.0 * math.pi * f0 / fs
            ws = 2.0 * math.pi * f_sig / fs
            for n in range(16384):
                buf[2 * n]     = 1e-4 * math.sin(w0 * n + 0.3)
                buf[2 * n + 1] = 0.25 * math.sin(ws * n + ph)
            ov = solo_t2_slot0(f0, 0.15, -24.0, 2.0, -60.0, ar_en=0, ch_mask=1)
            y = oracle.run_box("Tone2", buf, in_ch=2, block_size=4, mvsc=0.0, overrides=ov)
            r = rms_ch0(y, 12000, 16384)
            vals.append(20.0 * math.log10(r + 1e-15))
        pp_env = 2.0 * (max(vals) - min(vals))
        rat = 10.0 ** (pp_env / 20.0)
        s = (rat * rat - 1.0) / (rat * rat + 1.0)
        dphi = math.degrees(math.asin(min(1.0, max(0.0, s))))
        res.append(f"@{int(f_sig)}Hz:pp={pp_env:5.2f}dB({dphi:4.1f}deg)")
    print(f"  f0={f0:7.1f} Hz | " + " | ".join(res))
