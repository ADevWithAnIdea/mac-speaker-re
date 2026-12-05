import sys, math, struct, array, random
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
dc = 1.0 / 65536.0

def bspline3(u):
    a = abs(u)
    if a < 1.0: return (2.0/3.0) - a*a + 0.5*a*a*a
    elif a < 2.0: t = 2.0 - a; return t*t*t / 6.0
    return 0.0

def pwl_gain(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    if L <= T - (M + U): return M
    elif L <= T: return -(M / (M + U)) * (L - T)
    else: return -((abs(T) - D) / abs(T)) * (L - T)

def eval_bspline_curve(L, h=5.5, T=-12.0, M=8.0, U=9.0, D=10.0):
    k0 = math.floor((L - T) / h)
    return sum(pwl_gain(T + k * h, T, M, U, D) * bspline3((L - (T + k * h)) / h) for k in range(k0 - 1, k0 + 3))

def inv_bspline(gdb):
    lo, hi = -60.0, 20.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if eval_bspline_curve(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

# === 1. Sine vs Square vs Triangle vs Saw vs White Noise (same RMS, hp=0, 1 kHz / 12 kHz!) ===
# Use 12 kHz (4 samples/cycle: sin=[0, 1, 0, -1], square=[1, 1, -1, -1] at 6 kHz, etc.)
# Better yet, test at 12 kHz (where K-weighting is flat +4.000 dB across 12k, 24k -> wait harmonics fold! Use 500 Hz where K-weighting is ~0 dB, OR compare Comp vs AGC on the EXACT same waveform!)
print("=== 1. Comp vs AGC on different waveforms (same signal -> compare L_comp - L_agc!) ===")
n_10s = 512 * 940 # ~10 s
ov_agc = [("Norm", 30, 1.0), ("Norm", 31, 0.0), ("Norm", 4, 40.0), ("Norm", 5, 40.0), ("Norm", 10, 0.0)]
ov_cmp = [("Norm", 10, 0.0)]

rng = random.Random(42)
waveforms = []
# a) 1 kHz sine, peak=1.0 (RMS = 0.7071)
x = array.array("f", [0.0]) * (2 * n_10s)
for i in range(n_10s): x[2*i] = math.sin(2*math.pi*1000*i/SR); x[2*i+1] = dc
waveforms.append(("1kHz sine", x))

# b) 1 kHz square wave, amp=0.7071 (RMS = 0.7071)
x = array.array("f", [0.0]) * (2 * n_10s)
for i in range(n_10s): x[2*i] = 0.70710678 if (i % 48) < 24 else -0.70710678; x[2*i+1] = dc
waveforms.append(("1kHz square", x))

# c) 12 kHz alternating [+0.7071, -0.7071] (24 kHz Nyquist? No, 12 kHz = [0.7071, 0.7071, -0.7071, -0.7071]!)
x = array.array("f", [0.0]) * (2 * n_10s)
for i in range(n_10s): x[2*i] = 0.70710678 if (i % 4) < 2 else -0.70710678; x[2*i+1] = dc
waveforms.append(("12kHz square", x))

# d) 12 kHz sine [0, 1, 0, -1]
x = array.array("f", [0.0]) * (2 * n_10s)
for i in range(n_10s): x[2*i] = [0.0, 1.0, 0.0, -1.0][i % 4]; x[2*i+1] = dc
waveforms.append(("12kHz sine", x))

# e) Gaussian white noise, sigma=0.35
x = array.array("f", [0.0]) * (2 * n_10s)
for i in range(n_10s): x[2*i] = rng.gauss(0.0, 0.35); x[2*i+1] = dc
waveforms.append(("Gaussian noise", x))

# f) AM-modulated 1 kHz sine (50% duty cycle: 500ms ON, 500ms OFF)
x = array.array("f", [0.0]) * (2 * n_10s)
for i in range(n_10s): x[2*i] = math.sin(2*math.pi*1000*i/SR) if (i % 48000) < 24000 else 0.0; x[2*i+1] = dc
waveforms.append(("1kHz 50% AM 1Hz", x))

for name, w in waveforms:
    ya = oracle.run_box("Norm", w, block_size=512, overrides=ov_agc)
    yc = oracle.run_box("Norm", w, block_size=512, overrides=ov_cmp)
    ga = 20.0 * math.log10(ya[2*(n_10s-1)+1] / dc)
    gc = 20.0 * math.log10(yc[2*(n_10s-1)+1] / dc)
    La = -12.0 - ga
    Lc = inv_bspline(gc)
    print(f"  {name:18s}: L_agc={La:+9.5f} | L_comp={Lc:+9.5f} | L_comp - L_agc = {Lc - La:+9.5f}")

# === 2. Detector 1 release vs param 28 (exp=-60 vs -35) for amp=1.0 and amp=0.25 ===
print("\n=== 2. Detector 1 release: does it depend on param 28 (L_integrated)? ===")
n_3s = 512 * 260
for a_val, exp_val in [(1.0, -35.0), (1.0, -60.0), (0.25, -35.0), (0.25, -60.0)]:
    x3 = array.array("f", [0.0]) * (2 * n_3s)
    for i in range(4800): x3[2*i] = a_val * math.sin(2*math.pi*12000*i/SR)
    for i in range(n_3s): x3[2*i+1] = dc
    y3 = oracle.run_box("Norm", x3, block_size=512, overrides=[("Norm", 28, exp_val)])
    pts = [9, 50, 110, 150, 210]
    out = []
    for b in pts:
        L = inv_bspline(20.0 * math.log10(y3[2*(b*512+511)+1] / dc))
        Lp = inv_bspline(20.0 * math.log10(y3[2*((b-1)*512+511)+1] / dc))
        out.append(f"b{b}:{L:+.3f}({L-Lp:+.5f})")
    print(f"  amp={a_val:4.2f}, exp={exp_val:5.1f}: " + " ".join(out))

# === 3. Check quiet steady state (amp=-14, -18, -24, -30 dBFS at 20 seconds!) ===
print("\n=== 3. Quiet steady state at 20s (1 kHz L-only, hp=0) ===")
n_20s = 512 * 1875
for amp_db in [-12, -14, -18, -24, -30]:
    a = 10.0 ** (amp_db / 20.0)
    x4 = array.array("f", [0.0]) * (2 * n_20s)
    for i in range(n_20s):
        x4[2*i] = a * math.sin(2*math.pi*1000*i/SR)
        x4[2*i+1] = dc
    y4 = oracle.run_box("Norm", x4, block_size=512, overrides=ov_cmp)
    L5 = inv_bspline(20.0 * math.log10(y4[2*(470*512+511)+1] / dc))
    L10 = inv_bspline(20.0 * math.log10(y4[2*(940*512+511)+1] / dc))
    L20 = inv_bspline(20.0 * math.log10(y4[2*(1874*512+511)+1] / dc))
    print(f"  amp={amp_db:+3d}: L@5s={L5:+8.4f} L@10s={L10:+8.4f} L@20s={L20:+8.4f} (L20 - amp = {L20 - amp_db:+8.4f})")
