"""1. Measure exact bs=4 & bs=8 DC gain of lp_g for BOOST gains G > 1 (+3.5, +6.0, +12.0 dB) via type=17!
2. Measure decoupled Hilbert phase-error spectrum for Type 17 (Slot 8, f0=360 Hz & f0=1000 Hz)
   across f_sig = 1500, 3000, 6000, 12000 Hz (and 375, 750 Hz)!
"""
import array
import math
import sys

ROOT = "/Users/user/gravity/audio_investigation/bitexact_reimpl"
sys.path.insert(0, ROOT)
import oracle

fs = 48000.0

def solo_t2_slot0(f0, Q, g_db, ratio, thresh_db, ar_en=0, ch_mask=3, stype=17):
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
    ov.extend([("Tone2", 616, 0.0), ("Tone2", 617, 0.0), ("Tone2", 618, float(ar_en))])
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

print("=== 1. Exact bs=4 & bs=8 lp_g DC gain at BOOST gains (+3.5, +6.0, +12.0 dB) via type=17 (f0=2000 Hz, 10 Hz probe) ===")
# At f0 = 2000 Hz, probe f = 10 Hz -> |LP1(10 Hz)| = 1 / sqrt(1 + (10/2000)^2) = 0.9999875 -> exact DC gain!
# Put silence on R? No, put tiny 10 Hz on L & R (A = 0.001 -> -60 dBFS, T = 0 dB, R = 100 -> clamped to +g_max!)
N = 48000
x10 = make_stereo_sine(N, 10.0, 0.001)
rb10 = rms_ch0(x10, 38400, N)
for gdb in [0.0, 3.5, 6.0, 12.0]:
    ov = solo_t2_slot0(2000.0, 1.0, gdb, 100.0, 0.0, ar_en=0, ch_mask=3, stype=17)
    y1 = oracle.run_box("Tone2", x10, in_ch=2, block_size=1, mvsc=0.0, overrides=ov)
    y4 = oracle.run_box("Tone2", x10, in_ch=2, block_size=4, mvsc=0.0, overrides=ov)
    y8 = oracle.run_box("Tone2", x10, in_ch=2, block_size=8, mvsc=0.0, overrides=ov)
    g_in = 10.0 ** (gdb / 20.0)
    g1 = rms_ch0(y1, 38400, N) / rb10
    g4 = rms_ch0(y4, 38400, N) / rb10
    g8 = rms_ch0(y8, 38400, N) / rb10
    print(f"  g_in={gdb:+5.1f} ({g_in:.6f}) | bs1={g1:.7f} | bs4={g4:.7f} (r={g4/g_in:.7f}) | bs8={g8:.7f} (r={g8/g_in:.7f})")

print("\n=== 2. Decoupled Hilbert phase-error spectrum for Type 17 (f0 = 180, 360, 1000 Hz) ===")
# L = tiny 20 Hz probe (1e-4, inside LP1 passband so outL = G * L!), R = f_sig at 0.25!
# Wait: for Type 17, SC goes through LP2(f0), so f_sig <= f0 (or slightly above) is passed!
# Note: 3000 Hz has period 16, 1500 Hz has period 32 -> 2 phases sampled by hop=16,
# wait: 375 Hz, 750 Hz, 1500 Hz are sub-harmonics of 3000 Hz! Better: measure time-domain 2*f_sig ripple directly
# OR use hop=16 exact multiples: 3000 Hz (period 16)!
# Wait: at f_sig = 3000 Hz, LP2(360 Hz) attenuates by (360/3000)^2 = -37 dB, so with R = 0.5 (-6 dB), SC = -43 dB!
# If T = -20 dB, g_max = +18 dB, R = 2.5 -> boost = 0.6*(T - L) = 0.6*(-20 - (-43)) = +13.8 dB (right in linear region!)
# We can ALSO probe f_sig = 3000 Hz AND check lower f_sig by sweeping R amplitude? No, 3000 Hz & 6000 Hz work cleanly!
# Wait: what about f_sig = 100..2000 Hz? Just measure the 2*f_sig modulation amplitude in G(t) at bs=4!
# At f_sig = 200 Hz, 2*f_sig = 400 Hz is attenuated by lp_g (20 Hz LPF) by (20/400)^2 = -52 dB, still HUGE (~1e-3) in float32!
# Even better: measure BOTH decoupled 3000 Hz (phase sweep!) AND low-freq 2*f_sig FFT ripple at f_sig = 30, 60, 100, 200, 400, 800 Hz!
for f0 in [180.0, 360.0, 1000.0]:
    vals = []
    for ph_i in range(8):
        ph = ph_i * math.pi / 8.0
        buf = array.array("f", [0.0] * (2 * 24576))
        wL = 2.0 * math.pi * 20.0 / fs
        wR = 2.0 * math.pi * 3000.0 / fs
        for n in range(24576):
            buf[2 * n]     = 1e-4 * math.sin(wL * n)
            buf[2 * n + 1] = 0.5 * math.sin(wR * n + ph)
        # Choose T so boost is in linear region (below g_max=24 dB):
        # At f0=180, LP2(180)@3k is -49 dB -> SC = -55 dB -> set T = -35 dB!
        # At f0=360, LP2(360)@3k is -37 dB -> SC = -43 dB -> set T = -23 dB!
        # At f0=1000, LP2(1k)@3k is -19 dB -> SC = -25 dB -> set T = -5 dB!
        T = {180.0: -35.0, 360.0: -23.0, 1000.0: -5.0}[f0]
        ov = solo_t2_slot0(f0, 1.0, 24.0, 2.5, T, ar_en=0, ch_mask=1, stype=17)
        y = oracle.run_box("Tone2", buf, in_ch=2, block_size=4, mvsc=0.0, overrides=ov)
        r = rms_ch0(y, 18000, 24576)
        vals.append(20.0 * math.log10(r + 1e-15))
    pp_boost = max(vals) - min(vals)
    pp_env = pp_boost / 0.6
    rat = 10.0 ** (pp_env / 20.0)
    s = (rat * rat - 1.0) / (rat * rat + 1.0)
    dphi = math.degrees(math.asin(min(1.0, max(0.0, s))))
    print(f"  type17 f0={f0:6.1f} Hz @ 3000 Hz: pp_env={pp_env:6.2f} dB -> dphi = {dphi:5.1f} deg")
