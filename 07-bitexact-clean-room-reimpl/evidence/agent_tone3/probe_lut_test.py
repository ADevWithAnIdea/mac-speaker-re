"""1. Test shift-invariance of (lvl, T) at u = +1.0 dB across d = 0..6 dB (0.25 dB steps) to check for a dB/log2 LUT!
2. Measure exact vary-A soft knee at 0.1 dB steps (bs=4, f0=997 Hz, R=2 & R=4, fixed T=-20.0)
   AND compare against Quadratic W=4.8, C2 W=6.4, Softplus, etc.!
3. Check Tone1 (ar_en=1) vs Tone2 (ar_en=0) lp_g step response AND bs=8 DC gain at G=1.0, 1.5, 2.0, 0.5, 0.25!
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

print("=== 1. Shift-invariance test: fix u = lvl - T = +1.0 dB, shift both lvl & T by d = 0..6 dB ===")
for k in range(13):
    d = k * 0.5
    A = 0.1 * (10.0 ** (d / 20.0))
    T = -21.0 + d
    x = make_stereo_sine(N, 997.0, A)
    rb = rms_ch0(x, 18000, N)
    ov = solo_t2_slot0(997.0, 1.0, -24.0, 2.0, T, ar_en=0)
    y = oracle.run_box("Tone2", x, in_ch=2, block_size=4, mvsc=0.0, overrides=ov)
    cut = -20.0 * math.log10(rms_ch0(y, 18000, N) / rb)
    print(f"  d={d:+4.1f} (lvl={-20+d:+5.1f}, T={T:+5.1f}) -> raw_cut={cut:.5f} dB (f_raw={cut/0.5:.5f})")

print("\n=== 2. Check T parameter quantization? Fix A=0.1, vary T from -20.0 to -22.0 in 0.1 dB steps (far in linear region: R=2, T=-30..-32!) ===")
x0 = make_stereo_sine(N, 997.0, 0.1)
rb0 = rms_ch0(x0, 18000, N)
for k in range(11):
    T = -30.0 - 0.1 * k
    ov = solo_t2_slot0(997.0, 1.0, -24.0, 2.0, T, ar_en=0)
    y = oracle.run_box("Tone2", x0, in_ch=2, block_size=4, mvsc=0.0, overrides=ov)
    cut = -20.0 * math.log10(rms_ch0(y, 18000, N) / rb0)
    print(f"  T={T:+6.2f} -> raw_cut={cut:.5f} dB (expected ~{0.5*(-20-T):.5f})")

print("\n=== 3. Exact bs=8 DC gain signature of lp_g across G = 0.25..4.0 (type=15 & type=17 & Tone1) ===")
x1k = make_stereo_sine(32768, 997.0, 0.1)
rb1k = rms_ch0(x1k, 24000, 32768)
for gdb in [-12.0, -6.0, -3.0, 0.0, +3.5, +6.0, +12.0]:
    ov = solo_t2_slot0(997.0, 1.0, gdb, 100.0, -80.0, ar_en=0)
    y4 = oracle.run_box("Tone2", x1k, in_ch=2, block_size=4, mvsc=0.0, overrides=ov)
    y8 = oracle.run_box("Tone2", x1k, in_ch=2, block_size=8, mvsc=0.0, overrides=ov)
    g_in = 10.0 ** (gdb / 20.0)
    g4 = rms_ch0(y4, 24000, 32768) / rb1k
    g8 = rms_ch0(y8, 24000, 32768) / rb1k
    print(f"  g_in={gdb:+6.2f} ({g_in:.6f}) | bs4={g4:.7f} (r={g4/g_in:.7f}) | bs8={g8:.7f} (r={g8/g_in:.7f})")

print("\n=== 4. Tone1 Slot 1 (ar_en=1) bs=4 & bs=8 DC gain check at g=0 and g=-6 dB ===")
x_t1 = make_stereo_sine(32768, 574.765, 0.1)
rb_t1 = rms_ch0(x_t1, 24000, 32768)
for gdb in [0.0, -6.0]:
    ov = [("Tone1", 14, 1.0), ("Tone1", 26, gdb), ("Tone1", 29, 100.0), ("Tone1", 30, -80.0), ("Tone1", 616, 0.0), ("Tone1", 617, 0.0), ("Tone1", 618, 1.0)]
    y4 = oracle.run_box("Tone1", x_t1, in_ch=2, block_size=4, mvsc=0.0, overrides=ov)
    y8 = oracle.run_box("Tone1", x_t1, in_ch=2, block_size=8, mvsc=0.0, overrides=ov)
    g_in = 10.0 ** (gdb / 20.0)
    g4 = rms_ch0(y4, 24000, 32768) / rb_t1
    g8 = rms_ch0(y8, 24000, 32768) / rb_t1
    print(f"  Tone1 g_in={gdb:+6.2f} | bs4={g4:.7f} (r={g4/g_in:.7f}) | bs8={g8:.7f} (r={g8/g_in:.7f})")
