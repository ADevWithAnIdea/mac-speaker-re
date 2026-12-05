"""Crack the EXACT 2.25 dB Gain-Transfer LUT (spacing, origin, kernel: linear vs quad/cubic B-spline,
dB vs linear-G) on type=15 AND type=17!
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
# Measure exact shift curve at u = 0.0 dB AND u = +1.0 dB across d = 0..4.5 dB in 0.25 dB steps (at bs=4)
# First measure exact bias at -0.3 dB and -0.6 dB
x0 = make_stereo_sine(N, 997.0, 0.1)
rb0 = rms_ch0(x0, 15000, N)
b03 = 20.0 * math.log10(rms_ch0(oracle.run_box("Tone2", x0, in_ch=2, block_size=4, mvsc=0.0, overrides=solo_t2_slot0(997.0, 1.0, -0.3, 100.0, -80.0)), 15000, N) / rb0) + 0.3
b06 = 20.0 * math.log10(rms_ch0(oracle.run_box("Tone2", x0, in_ch=2, block_size=4, mvsc=0.0, overrides=solo_t2_slot0(997.0, 1.0, -0.6, 100.0, -80.0)), 15000, N) / rb0) + 0.6
print(f"bs=4 biases: @-0.3dB={b03:+.5f}, @-0.6dB={b06:+.5f}")

# Measure exact lvl_eff of A=0.1 at f0=997 Hz
ov_lin = solo_t2_slot0(997.0, 1.0, -24.0, 2.0, -40.0)
cut_lin = -(20.0 * math.log10(rms_ch0(oracle.run_box("Tone2", x0, in_ch=2, block_size=4, mvsc=0.0, overrides=ov_lin), 15000, N) / rb0) - 0.028)
le0 = -40.0 + cut_lin / 0.5
print(f"exact lvl_eff(A=0.1) = {le0:.5f} dB")

meas_u0 = []
meas_u1 = []
print("\n=== Fine 0.25 dB shift scan across d = 0..4.5 dB (u=0.0 and u=+1.0) ===")
for k in range(19):
    d = k * 0.25
    A = 0.1 * (10.0 ** (d / 20.0))
    lvl = le0 + d
    x = make_stereo_sine(N, 997.0, A)
    rb = rms_ch0(x, 15000, N)
    # u = 0.0
    y0 = oracle.run_box("Tone2", x, in_ch=2, block_size=4, mvsc=0.0, overrides=solo_t2_slot0(997.0, 1.0, -24.0, 2.0, lvl))
    f0_v = -(20.0 * math.log10(rms_ch0(y0, 15000, N) / rb) - b03) / 0.5
    # u = +1.0
    y1 = oracle.run_box("Tone2", x, in_ch=2, block_size=4, mvsc=0.0, overrides=solo_t2_slot0(997.0, 1.0, -24.0, 2.0, lvl - 1.0))
    f1_v = -(20.0 * math.log10(rms_ch0(y1, 15000, N) / rb) - b06) / 0.5
    meas_u0.append((lvl, f0_v))
    meas_u1.append((lvl, f1_v))
    print(f"  lvl={lvl:+7.3f} dB | f(u=0)={f0_v:.5f} | f(u=1)={f1_v:.5f}")

# Fit candidate LUT models to meas_u0 + meas_u1!
def bsp3(t):
    return [(1-t)**3/6, (3*t**3-6*t**2+4)/6, (-3*t**3+3*t**2+3*t+1)/6, t**3/6]
def bsp2(t):
    # Quadratic B-spline centered: knots at k-0.5, k+0.5? Use standard shift
    return [0.5*(1-t)**2, 0.75-(t-0.5)**2, 0.5*t**2]
def smooth3_lin(t, alpha=0.25):
    # 3-tap [alpha, 1-2*alpha, alpha] smoothed table, then linear interp between k and k+1:
    # val(k+t) = (1-t)*(a*g[k-1]+(1-2a)*g[k]+a*g[k+1]) + t*(a*g[k]+(1-2a)*g[k+1]+a*g[k+2])
    return [(1-t)*alpha, (1-t)*(1-2*alpha)+t*alpha, (1-t)*alpha+t*(1-2*alpha), t*alpha]

def eval_lut(step, orig, kind, u_val, lvl):
    pos = (lvl - orig) / step
    k = int(math.floor(pos))
    t = pos - k
    T = lvl - u_val
    def g(idx):
        L = orig + idx * step
        return max(0.0, L - T)
    if kind == "bsp3":
        w = bsp3(t)
        return w[0]*g(k-1) + w[1]*g(k) + w[2]*g(k+1) + w[3]*g(k+2)
    elif kind == "bsp2":
        pos2 = (lvl - orig) / step + 0.5
        k2 = int(math.floor(pos2))
        t2 = pos2 - k2
        w = [0.5*(1-t2)**2, 0.5 + t2 - t2**2, 0.5*t2**2]
        return w[0]*g(k2-1) + w[1]*g(k2) + w[2]*g(k2+1)
    elif kind == "lin":
        return (1-t)*g(k) + t*g(k+1)
    elif kind == "sm25":
        w = smooth3_lin(t, 0.25)
        return w[0]*g(k-1) + w[1]*g(k) + w[2]*g(k+1) + w[3]*g(k+2)
    elif kind == "sm20":
        w = smooth3_lin(t, 0.20)
        return w[0]*g(k-1) + w[1]*g(k) + w[2]*g(k+1) + w[3]*g(k+2)

print("\n=== Fitting exact grid spacing, origin, and interpolation kernel ===")
for kind in ["lin", "bsp2", "bsp3", "sm25", "sm20"]:
    best = (999.0, 0.0, 0.0)
    for is_ in range(200, 260):
        step = is_ * 0.01
        for io in range(0, 100):
            orig = -120.0 + io * step / 100.0
            se = 0.0
            for lvl, fv in meas_u0:
                d = eval_lut(step, orig, kind, 0.0, lvl) - fv
                se += d*d
            for lvl, fv in meas_u1:
                d = eval_lut(step, orig, kind, 1.0, lvl) - fv
                se += d*d
            rmse = math.sqrt(se / (len(meas_u0) + len(meas_u1)))
            if rmse < best[0]:
                best = (rmse, step, orig)
    print(f"  kind={kind:5s} | best step={best[1]:.3f} dB, orig={best[2]:+.4f} dB | RMSE={best[0]:.5f} dB")

print("\n=== Verify Type 17 (Slot 8) shift-invariance at u = +1.0 dB ===")
for k in range(11):
    d = k * 0.25
    A = 0.1 * (10.0 ** (d / 20.0))
    x = make_stereo_sine(N, 30.0, A)
    rb = rms_ch0(x, 15000, N)
    # T = lvl + 1.0 (so u = T - lvl = +1.0)
    T = -20.0 + d + 1.0
    ov = solo_t2_slot0(360.0, 1.0, 12.0, 2.5, T, ar_en=0, stype=17)
    y = oracle.run_box("Tone2", x, in_ch=2, block_size=4, mvsc=0.0, overrides=ov)
    boost = 20.0 * math.log10(rms_ch0(y, 15000, N) / rb)
    print(f"  type17 d={d:+4.2f} (T={T:+6.2f}) -> boost={boost:.5f} dB")
