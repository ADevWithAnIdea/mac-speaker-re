"""Step 5: Pin down exact Saturator math (c1, c3, block peak, crest-factor/RMS adaptive detector)."""
import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f2h(x):
    return hex(struct.unpack("<I", struct.pack("<f", x))[0])

def run_sat(sig, bs=512, max_sat=1.0, flavor=1, box="ControlFreakLF"):
    ov = [
        (box, 14, 0),
        (box, 16, 1),
        (box, 1, 0),
        (box, 19, 0),
        (box, 10, flavor),
        (box, 17, max_sat),
    ]
    return oracle.run_box(box, sig, in_ch=2, block_size=bs, overrides=ov)

print("=== 1. ALL SATURATION FLAVORS (0..4) ON QUIET IMPULSE & RAMP ===")
sig = array.array("f", [0.0] * (512 * 2))
xs = [2.0**-14, 0.25, 0.5, 0.75, 1.0]
for i, x in enumerate(xs):
    sig[i*2] = x
for fl in range(5):
    out = run_sat(sig, bs=512, max_sat=20.0, flavor=fl)
    c1 = out[0] / xs[0]
    vals = [(x, out[i*2], (c1*x - out[i*2])/(x**3) if x > 0.1 else 0.0) for i, x in enumerate(xs)]
    print(f"  flavor={fl}: c1={c1:.10f} ({f2h(c1)}) | " + " ".join(f"x={x}:y={y:.7f},c3={c3:.7f}" for x,y,c3 in vals[1:]))

print("\n=== 2. EXACT c3(n) CURVE FOR DC=1.0 AT bs=1 (f=0..2200) ===")
N = 2200
dc1 = array.array("f", [1.0] * (N * 2))
out = run_sat(dc1, bs=1, max_sat=20.0, flavor=1)
# Extract c1 from quiet sample
q_out = run_sat(array.array("f", [2.0**-14, 0.0] + [0.0]*1022), bs=512, max_sat=20.0, flavor=1)
c1 = q_out[0] / (2.0**-14)
c3_max = c1 - out[0]
print(f"  c1 = {c1:.10f} ({f2h(c1)}), c3_max = {c3_max:.10f}, c3_max/c1^3 = {c3_max/c1**3:.10f} (4/27={4/27:.10f})")
print(f"  Sample points of S_dB(n) = 10*log10(c3(n)/c3_max):")
for n in [0, 1400, 1401, 1402, 1403, 1404, 1405, 1410, 1420, 1450, 1500, 1600, 1700, 1800, 1900, 1960, 1968, 1969, 1970, 1971, 1972, 2000]:
    c3_n = c1 - out[n*2]
    s_lin = math.sqrt(c3_n / c3_max)
    s_db = 20.0 * math.log10(s_lin)
    print(f"    n={n:4d} (t={n/48.0:6.3f} ms): y={out[n*2]:.9f} c3={c3_n:.9f} S={s_lin:.9f} S_dB={s_db:+.6f}")

print("\n=== 3. STEADY-STATE S_dB vs CREST FACTOR (PERIODIC PULSE TRAINS) ===")
# Pulse train with duty cycle 1/K -> peak=1.0, RMS=1/sqrt(K), crest factor = 10*log10(K) dB!
# Use period K = 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 32, 64 over 16384 samples at bs=1 (or bs=64)
for K in [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 32, 64]:
    M = 16384
    pt = array.array("f", [0.0] * (M * 2))
    for i in range(M):
        v = 1.0 if (i % K == 0) else 0.0
        pt[i*2] = v
        pt[i*2+1] = v
    o = run_sat(pt, bs=64, max_sat=20.0, flavor=1)
    # Find last pulse index near end
    idx = (M - 1) - ((M - 1) % K)
    y = o[idx*2]
    c3_n = c1 - y
    s_db = 10.0 * math.log10(c3_n / c3_max)
    cf_db = 10.0 * math.log10(K)
    print(f"  K={K:2d} (CF={cf_db:6.3f} dB): y={y:.9f} c3={c3_n:.9f} S_dB={s_db:+.6f}")

print("\n=== 4. TEST RELEASE / ATTACK DYNAMICS (DC=1.0 -> DC=0.01 -> DC=1.0 at bs=1) ===")
# 2500 samples of 1.0, then 4000 samples of 0.01 (or 0.0), wait: check recovery with small probes!
M = 6000
sig_rel = array.array("f", [0.0] * (M * 2))
for i in range(M):
    if i < 2500:
        v = 1.0
    else:
        v = 0.01
    sig_rel[i*2] = v
    sig_rel[i*2+1] = v
o_rel = run_sat(sig_rel, bs=1, max_sat=20.0, flavor=1)
# Actually 0.01 has tiny x^3 (1e-6), so let's instead put 0.0 for silence and probe at one sample? No, if we use 0.1 during release, crest factor of 0.1 is STILL 0 dB!
# To change crest factor back UP, drop from 1.0 to 0.0 (zero) and put a single 0.5 pulse at T_wait!
for wait in [0, 100, 500, 1000, 2000, 4000, 8000, 16000]:
    L = 2500 + wait + 16
    s = array.array("f", [0.0] * (L * 2))
    for i in range(2500):
        s[i*2] = 1.0; s[i*2+1] = 1.0
    s[(2500 + wait) * 2] = 1.0
    s[(2500 + wait) * 2 + 1] = 1.0
    o = run_sat(s, bs=1, max_sat=20.0, flavor=1)
    y = o[(2500 + wait) * 2]
    c3_n = c1 - y
    s_db = 10.0 * math.log10(c3_n / c3_max)
    print(f"  after 2500 DC=1.0 + {wait:5d} zeros ({wait/48.0:6.1f} ms): y={y:.9f} S_dB={s_db:+.6f}")

print("\n=== 5. TEST BLOCK PEAK / MAX SATURATION INTERACTION ===")
# Block 0 has a single peak P at sample 10, and probe x=0.5 at sample 0 and sample 500!
for P in [0.5, 1.0, 1.1220185, 1.5, 2.0, 4.0]:
    s = array.array("f", [0.0] * (512 * 2))
    s[0*2] = 0.5
    s[10*2] = P
    s[500*2] = 0.5
    o = run_sat(s, bs=512, max_sat=1.0, flavor=1)
    c3_0 = (c1*0.5 - o[0*2]) / (0.5**3)
    c3_500 = (c1*0.5 - o[500*2]) / (0.5**3)
    print(f"  MS=1.0 P={P:9.6f}: y[0]={o[0*2]:.9f} (c3={c3_0:.8f}) | y[500]={o[500*2]:.9f} (c3={c3_500:.8f}) | c3_0*P^2={c3_0*P*P:.8f}")
