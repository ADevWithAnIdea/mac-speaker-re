"""Pure-stdlib exact bs=1 soft-knee + |BP_sc(f0)| + Tone1 Slot 1 probe via oracle.run_box."""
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
    # AR triplet 0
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

print("=== 1. Far-in-linear-region gain offset vs f0 (T=-40, L=-20, R=2, g=-24 -> theoretical -10.0000 dB) ===")
N = 32768
for f0 in [120.0, 574.765, 1000.0, 3000.0, 6000.0, 12000.0]:
    x = make_stereo_sine(N, f0, 0.1)
    ov0 = solo_t2_slot0(f0, 1.0, 0.0, 2.0, -40.0, ar_en=1, att=0.0, rel=0.0)
    y0 = oracle.run_box("Tone2", x, in_ch=2, block_size=1, mvsc=0.0, overrides=ov0)
    r0 = rms_ch0(y0, 24000, N)

    ov1 = solo_t2_slot0(f0, 1.0, -24.0, 2.0, -40.0, ar_en=1, att=0.0, rel=0.0)
    y1_b1 = oracle.run_box("Tone2", x, in_ch=2, block_size=1, mvsc=0.0, overrides=ov1)
    y1_b512 = oracle.run_box("Tone2", x, in_ch=2, block_size=512, mvsc=0.0, overrides=ov1)
    ov2 = solo_t2_slot0(f0, 1.0, -24.0, 2.0, -40.0, ar_en=0, att=0.0, rel=0.0)
    y2_b1 = oracle.run_box("Tone2", x, in_ch=2, block_size=1, mvsc=0.0, overrides=ov2)

    db1_b1 = 20.0 * math.log10(rms_ch0(y1_b1, 24000, N) / r0)
    db1_b512 = 20.0 * math.log10(rms_ch0(y1_b512, 24000, N) / r0)
    db2_b1 = 20.0 * math.log10(rms_ch0(y2_b1, 24000, N) / r0)
    print(f"  f0={f0:8.2f} Hz | ar1(bs1)={db1_b1:+9.5f} (err={db1_b1+10:+.5f}) | ar1(bs512)={db1_b512:+9.5f} | ar0(bs1)={db2_b1:+9.5f} (err={db2_b1+10:+.5f})")

print("\n=== 2. EXACT bs=1 Lower Soft-Knee f(u) at f0=12000 Hz, Q=0.5 (exact 0-bias!) ===")
x12 = make_stereo_sine(N, 12000.0, 0.1, phase=0.25 * math.pi)
ov_u = solo_t2_slot0(12000.0, 0.5, 0.0, 2.0, -20.0, ar_en=0)
yu = oracle.run_box("Tone2", x12, in_ch=2, block_size=1, mvsc=0.0, overrides=ov_u)
ru = rms_ch0(yu, 24000, N)

lvl_effs = {}
for ar_en in [0, 1]:
    for R in [2.0, 4.0]:
        slope = 1.0 - 1.0 / R
        ov_l = solo_t2_slot0(12000.0, 0.5, -24.0, R, -40.0, ar_en=ar_en)
        yl = oracle.run_box("Tone2", x12, in_ch=2, block_size=1, mvsc=0.0, overrides=ov_l)
        cut_l = -20.0 * math.log10(rms_ch0(yl, 24000, N) / ru)
        le = -40.0 + cut_l / slope
        lvl_effs[(ar_en, R)] = le
        print(f"  [ar_en={ar_en}, R={R:.1f}] linear cut@T=-40 = {cut_l:.6f} dB -> exact lvl_eff = {le:.6f} dB")

print("\nLower knee f(u) = cut(u)/slope at bs=1 (using EXACT per-mode lvl_eff so u=0 is exact!):")
print(f"{'u (dB)':>7s} | {'ar0 R=2':>9s} {'ar0 R=4':>9s} | {'ar1 R=2':>9s} {'ar1 R=4':>9s} | {'ex(ar0,R2)':>10s} {'ex(ar0,R4)':>10s} {'ex(ar1,R2)':>10s}")
u_vals = [-3.5, -3.25, -3.0, -2.75, -2.5, -2.25, -2.0, -1.75, -1.5, -1.25, -1.0, -0.75, -0.5, -0.25,
          0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
for u in u_vals:
    row = []
    for ar_en in [0, 1]:
        for R in [2.0, 4.0]:
            slope = 1.0 - 1.0 / R
            T = lvl_effs[(ar_en, R)] - u
            ov = solo_t2_slot0(12000.0, 0.5, -24.0, R, T, ar_en=ar_en)
            y = oracle.run_box("Tone2", x12, in_ch=2, block_size=1, mvsc=0.0, overrides=ov)
            cut = -20.0 * math.log10(rms_ch0(y, 24000, N) / ru)
            row.append(cut / slope)
    base = max(0.0, u)
    print(f"{u:+7.2f} | {row[0]:9.6f} {row[1]:9.6f} | {row[2]:9.6f} {row[3]:9.6f} | {row[0]-base:+10.6f} {row[1]-base:+10.6f} {row[2]-base:+10.6f}")

print("\n=== 3. EXACT bs=1 Upper Clamp Knee (g_max = -6.0 dB, ar_en=0, R=2 vs R=4) ===")
print(f"{'u_hi(in)':>8s} | {'R=2 cut':>9s} {'R=2 def/s':>9s} {'R=2 def':>9s} | {'R=4 cut':>9s} {'R=4 def/s':>9s} {'R=4 def':>9s}")
for u_hi in [-3.5, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]:
    vals = []
    for R in [2.0, 4.0]:
        slope = 1.0 - 1.0 / R
        le = lvl_effs[(0, R)]
        T = le - u_hi - 6.0 / slope
        ov = solo_t2_slot0(12000.0, 0.5, -6.0, R, T, ar_en=0)
        y = oracle.run_box("Tone2", x12, in_ch=2, block_size=1, mvsc=0.0, overrides=ov)
        cut = -20.0 * math.log10(rms_ch0(y, 24000, N) / ru)
        cut_hard = min(6.0, slope * (le - T))
        deficit = cut_hard - cut
        vals.append((cut, deficit / slope, deficit))
    print(f"{u_hi:+8.2f} | {vals[0][0]:9.6f} {vals[0][1]:9.6f} {vals[0][2]:9.6f} | {vals[1][0]:9.6f} {vals[1][1]:9.6f} {vals[1][2]:9.6f}")

print("\n=== 4. Tone1 Slot 1 exact bs=1 knee check (574.765 Hz, Q=1.6, R=2, g=-6, ar_en=1, att=0, rel=0) ===")
x_t1 = make_stereo_sine(N, 574.765, 0.1)
# Disable Slot 0 (param 14 = 1.0) on Tone1, set att=0, rel=0 on param 616, 617
ov_t1_u = [("Tone1", 14, 1.0), ("Tone1", 26, 0.0), ("Tone1", 616, 0.0), ("Tone1", 617, 0.0), ("Tone1", 618, 1.0)]
y_t1_u = oracle.run_box("Tone1", x_t1, in_ch=2, block_size=1, mvsc=0.0, overrides=ov_t1_u)
r_t1_u = rms_ch0(y_t1_u, 24000, N)
# Measure linear cut at T = -40, g = -24
ov_t1_lin = [("Tone1", 14, 1.0), ("Tone1", 26, -24.0), ("Tone1", 30, -40.0), ("Tone1", 616, 0.0), ("Tone1", 617, 0.0), ("Tone1", 618, 1.0)]
y_t1_lin = oracle.run_box("Tone1", x_t1, in_ch=2, block_size=1, mvsc=0.0, overrides=ov_t1_lin)
cut_t1_lin = -20.0 * math.log10(rms_ch0(y_t1_lin, 24000, N) / r_t1_u)
le_t1 = -40.0 + cut_t1_lin / 0.5
print(f"  Tone1 Slot 1 (574.765 Hz, ar_en=1, bs=1): linear cut@T=-40 = {cut_t1_lin:.6f} dB -> lvl_eff = {le_t1:.6f} dB")
for u in [-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0]:
    T = le_t1 - u
    ov = [("Tone1", 14, 1.0), ("Tone1", 26, -24.0), ("Tone1", 30, T), ("Tone1", 616, 0.0), ("Tone1", 617, 0.0), ("Tone1", 618, 1.0)]
    y = oracle.run_box("Tone1", x_t1, in_ch=2, block_size=1, mvsc=0.0, overrides=ov)
    cut = -20.0 * math.log10(rms_ch0(y, 24000, N) / r_t1_u)
    f_u = cut / 0.5
    print(f"  u={u:+5.2f} -> f(u)={f_u:9.6f} | ex={f_u - max(0.0, u):+9.6f}")
