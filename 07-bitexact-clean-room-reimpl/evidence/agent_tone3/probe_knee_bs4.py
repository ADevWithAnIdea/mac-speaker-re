"""1. Exact bs=4 (deadband-free!) soft knee measurement (lower & upper clamp, R=2 & R=4, ar_en=0 & ar_en=1)
   using exact lp_g bs=4 calibration curve (g_out vs g_in).
2. Measure exact Hilbert phase-ripple vs frequency at f0 = 200, 500, 1000, 2000, 4000, 6000, 12000 Hz!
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

# PART A: Calibrate exact bs=4 lp_g mapping G_out(G_in) at f0=1000 Hz, Q=1.0, ar_en=1, T=-80, R=100 -> clamped at g_max!
# Wait: with T=-80, R=100, L=-20, cut is +60 dB >> g_max, so G_in = 10^(g_max/20) EXACTLY!
print("=== PART A: Exact bs=4 lp_g DC gain G_out / G_in vs g_max ===")
N = 32768
x1k = make_stereo_sine(N, 1000.0, 0.1)
# Reference: bypass slot 0 completely
ov_byp = [("Tone2", 14 + s * 10, 1.0) for s in range(25)]
y_byp = oracle.run_box("Tone2", x1k, in_ch=2, block_size=4, mvsc=0.0, overrides=ov_byp)
r_byp = rms_ch0(y_byp, 24000, N)

cal_pts = []
for gdb in [0.0, -0.5, -1.0, -2.0, -4.0, -6.0, -9.0, -12.0]:
    ov = solo_t2_slot0(1000.0, 1.0, gdb, 100.0, -80.0, ar_en=0)
    y = oracle.run_box("Tone2", x1k, in_ch=2, block_size=4, mvsc=0.0, overrides=ov)
    g_out = rms_ch0(y, 24000, N) / r_byp
    g_in = 10.0 ** (gdb / 20.0)
    cal_pts.append((g_in, g_out))
    print(f"  g_in={gdb:+6.2f} dB ({g_in:.6f}) -> g_out={g_out:.7f} | ratio={g_out/g_in:.7f} ({20*math.log10(g_out/g_in):+.5f} dB)")

# Notice at bs=4, g_out / g_in is CONSTANT (~1.00403)! Let's verify!
bias_bs4 = sum(go / gi for gi, go in cal_pts) / len(cal_pts)
bias_db = 20.0 * math.log10(bias_bs4)
print(f"  Mean bs=4 bias = {bias_bs4:.7f} ({bias_db:+.5f} dB)")

# PART B: EXACT bs=4 Lower Soft Knee f(u) at f0=1000 Hz, Q=1.0 (NOT a multiple of 48000/16=3000 Hz, so 1000 Hz has 3 phases? Wait: 48000/1000 = 48 = 3*16 -> 3 distinct phases!)
# Even better: use f0 = 997.0 Hz (incommensurate with 48000/16 = 3000 Hz -> averages all phases!)
print("\n=== PART B: EXACT bs=4 Lower Soft Knee f(u) at f0=997 Hz, Q=1.0 (ar_en=0, R=2 & R=4) ===")
x997 = make_stereo_sine(N, 997.0, 0.1)
y_byp9 = oracle.run_box("Tone2", x997, in_ch=2, block_size=4, mvsc=0.0, overrides=ov_byp)
r_byp9 = rms_ch0(y_byp9, 24000, N)

# Check unity and far-linear at bs=4:
lvl_eff = {}
for R in [2.0, 4.0]:
    slope = 1.0 - 1.0 / R
    ov_l = solo_t2_slot0(997.0, 1.0, -24.0, R, -40.0, ar_en=0)
    yl = oracle.run_box("Tone2", x997, in_ch=2, block_size=4, mvsc=0.0, overrides=ov_l)
    g_out = rms_ch0(yl, 24000, N) / r_byp9
    cut_in = -20.0 * math.log10(g_out / bias_bs4)
    le = -40.0 + cut_in / slope
    lvl_eff[R] = le
    print(f"  [ar0, R={R:.1f}] linear cut_in@T=-40 = {cut_in:.6f} dB -> exact lvl_eff = {le:.6f} dB")

print(f"{'u (dB)':>7s} | {'R=2 f(u)':>9s} {'R=4 f(u)':>9s} | {'R=2 ex':>9s} {'R=4 ex':>9s} | {'C2(W=6.4)':>9s} {'C2(W=6.67)':>10s} {'Quad(W=5)':>9s}")
for u in [-3.5, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]:
    fs_u = []
    for R in [2.0, 4.0]:
        slope = 1.0 - 1.0 / R
        T = lvl_eff[R] - u
        ov = solo_t2_slot0(997.0, 1.0, -24.0, R, T, ar_en=0)
        y = oracle.run_box("Tone2", x997, in_ch=2, block_size=4, mvsc=0.0, overrides=ov)
        g_out = rms_ch0(y, 24000, N) / r_byp9
        cut_in = -20.0 * math.log10(g_out / bias_bs4)
        fs_u.append(cut_in / slope)
    base = max(0.0, u)
    def c2(u, W):
        if u <= -0.5*W: return 0.0
        if u >=  0.5*W: return u
        t = (u + 0.5*W)/W
        return W*(t**3 - 0.5*t**4)
    def qk(u, W):
        if u <= -0.5*W: return 0.0
        if u >=  0.5*W: return u
        return (u + 0.5*W)**2 / (2.0*W)
    print(f"{u:+7.2f} | {fs_u[0]:9.5f} {fs_u[1]:9.5f} | {fs_u[0]-base:+9.5f} {fs_u[1]-base:+9.5f} | {c2(u,6.4)-base:+9.5f} {c2(u,6.6667)-base:+10.5f} {qk(u,5.0)-base:+9.5f}")

# PART C: EXACT bs=4 Upper Clamp Knee (g_max = -6.0 dB, ar_en=0, R=2 vs R=4)
print("\n=== PART C: EXACT bs=4 Upper Clamp Knee (g_max = -6.0 dB, ar_en=0, R=2 vs R=4) ===")
print(f"{'u_hi(in)':>8s} | {'R=2 cut':>9s} {'R=2 def/s':>9s} {'R=2 def':>9s} | {'R=4 cut':>9s} {'R=4 def/s':>9s} {'R=4 def':>9s}")
for u_hi in [-3.5, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]:
    vals = []
    for R in [2.0, 4.0]:
        slope = 1.0 - 1.0 / R
        le = lvl_eff[R]
        T = le - u_hi - 6.0 / slope
        ov = solo_t2_slot0(997.0, 1.0, -6.0, R, T, ar_en=0)
        y = oracle.run_box("Tone2", x997, in_ch=2, block_size=4, mvsc=0.0, overrides=ov)
        g_out = rms_ch0(y, 24000, N) / r_byp9
        cut = -20.0 * math.log10(g_out / bias_bs4)
        cut_hard = min(6.0, slope * (le - T))
        deficit = cut_hard - cut
        vals.append((cut, deficit / slope, deficit))
    print(f"{u_hi:+8.2f} | {vals[0][0]:9.5f} {vals[0][1]:9.5f} {vals[0][2]:9.5f} | {vals[1][0]:9.5f} {vals[1][1]:9.5f} {vals[1][2]:9.5f}")

# PART D: EXACT bs=512 ar_en=1 Lower & Upper Knee on Tone1 Slot 1 (f0=574.765 Hz, Q=1.6, att=0, rel=0)!
print("\n=== PART D: Tone1 Slot 1 (ar_en=1, att=0, rel=0, bs=512) Lower Knee vs ar_en=0 ===")
x_t1 = make_stereo_sine(N, 574.765, 0.1)
ov_t1_byp = [("Tone1", 14, 1.0), ("Tone1", 24, 1.0)]
y_t1_byp = oracle.run_box("Tone1", x_t1, in_ch=2, block_size=512, mvsc=0.0, overrides=ov_t1_byp)
r_t1_byp = rms_ch0(y_t1_byp, 24000, N)
# Measure bs=512 unity (g=0) and linear (T=-40, g=-24) for ar_en=1 and ar_en=0
for ar_en in [1, 0]:
    ov_u = [("Tone1", 14, 1.0), ("Tone1", 26, 0.0), ("Tone1", 616, 0.0), ("Tone1", 617, 0.0), ("Tone1", 618, float(ar_en))]
    yu = oracle.run_box("Tone1", x_t1, in_ch=2, block_size=512, mvsc=0.0, overrides=ov_u)
    b512 = rms_ch0(yu, 24000, N) / r_t1_byp
    ov_l = [("Tone1", 14, 1.0), ("Tone1", 26, -24.0), ("Tone1", 30, -40.0), ("Tone1", 616, 0.0), ("Tone1", 617, 0.0), ("Tone1", 618, float(ar_en))]
    yl = oracle.run_box("Tone1", x_t1, in_ch=2, block_size=512, mvsc=0.0, overrides=ov_l)
    cut_l = -20.0 * math.log10((rms_ch0(yl, 24000, N) / r_t1_byp) / b512)
    le = -40.0 + cut_l / 0.5
    print(f"  Tone1 ar_en={ar_en}: b512={b512:.6f} ({20*math.log10(b512):+.5f} dB) | cut_l={cut_l:.5f} -> le={le:.5f} dB")
    pts = []
    for u in [-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0]:
        ov = [("Tone1", 14, 1.0), ("Tone1", 26, -24.0), ("Tone1", 30, le - u), ("Tone1", 616, 0.0), ("Tone1", 617, 0.0), ("Tone1", 618, float(ar_en))]
        y = oracle.run_box("Tone1", x_t1, in_ch=2, block_size=512, mvsc=0.0, overrides=ov)
        cut = -20.0 * math.log10((rms_ch0(y, 24000, N) / r_t1_byp) / b512)
        ex = cut / 0.5 - max(0.0, u)
        pts.append(f"{u:+.1f}:{ex:+.4f}")
    print("    excess:", "  ".join(pts))
