import sys, math, random, plistlib, struct
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

fs = 48000.0
ov_meter = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ("LSM", 1058838, 40.0),
    ("LSM", 1058825, 0.05), ("LSM", 1058826, 0.40), ("LSM", 1058827, 0.75),
    ("LSM", 1058828, 0.0),  ("LSM", 1058829, 35.0), ("LSM", 1058830, 70.0), ("LSM", 1058831, 120.0),
]

def amp_521(y0, i0, i1):
    re = im = 0.0
    M = i1 - i0
    for k in range(M):
        i = i0 + k
        w = 0.5*(1.0 - math.cos(2*math.pi*k/M))
        ph = 2*math.pi*521.0*i/fs
        re += w * y0[i] * math.cos(ph)
        im += w * y0[i] * math.sin(ph)
    return 2.0 * math.hypot(re, im) / (0.5 * M)

amp_per_vl = 0.429961

# 1. Does ch0 (woofer) mask itself via PressureResponse when ch2 = 0.0?!
print("=== 1. Does ch0 (woofer) mask itself via PressureResponse? ===")
N = 24576
rng = random.Random(123)
wn = [rng.gauss(0.0, 1.0) for _ in range(N)]
r = math.sqrt(sum(v*v for v in wn)/N)
wn30 = [v / r * 10.0**(-30.0/20.0) for v in wn]
# High-pass wn30 above 3 kHz (32-tone comb [3.2..9.8k] @ -20 dBFS so zero 521 Hz interference!)
comb_hi = [0.0]*N
for j in range(32):
    f = 3200.0 + 6600.0*(j+0.5)/32.0
    ph = rng.uniform(0, 2*math.pi)
    w = 2*math.pi*f/fs
    for i in range(N): comb_hi[i] += math.sin(w*i + ph)
rc = math.sqrt(sum(v*v for v in comb_hi)/N)
comb_hi20 = [v / rc * 0.1 for v in comb_hi]  # -20 dBFS

for label, on_ch0, on_ch2 in [
    ("ch2 only (-20 dBFS [3.2..9.8k])", False, True),
    ("ch0 only (-20 dBFS [3.2..9.8k], ch2=0)", True, False),
    ("BOTH ch0 + ch2 (-20 dBFS)", True, True),
    ("ch0 only + Ch0 MaskBand=[3..10k]", True, False),
]:
    x = array('f', [0.0]*(4*N))
    for i in range(N):
        x[4*i] = 0.45 * math.sin(2*math.pi*521.0*i/fs) + (comb_hi20[i] if on_ch0 else 0.0)
        x[4*i + 2] = comb_hi20[i] if on_ch2 else 0.0
    ov = ov_meter + ([("LSM", 1058821, 3000.0), ("LSM", 1058822, 10000.0)] if "Ch0 MaskBand" in label else [])
    y0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov)[0::4]
    a = amp_521(y0, N-4096, N)
    e = (a / amp_per_vl - 0.05) * 100.0
    print(f"  {label:42s}: E_mask = {e:6.2f} dB")

# 2. Solve the -60 -> -30 -> -60 (30.3 -> 39.1 dB) mystery!
# Sweep candidate params on -60 -> -30 -> -60 with Rel=0.01s!
print("\n=== 2. Which parameter moves the 39.1 dB post-step plateau on -60 -> -30 -> -60? ===")
N2 = 65536
wn2 = [rng.gauss(0.0, 1.0) for _ in range(N2)]
r2 = math.sqrt(sum(v*v for v in wn2)/N2)
wn2 = [v / r2 for v in wn2]
g60, g30 = 10.0**(-60.0/20.0), 10.0**(-30.0/20.0)
x_step = array('f', [0.0]*(4*N2))
for i in range(N2):
    x_step[4*i] = 0.45 * math.sin(2*math.pi*521.0*i/fs)
    x_step[4*i + 2] = (g30 if 16384 <= i < 32768 else g60) * wn2[i]

for label, extra in [
    ("Rel=0.01s default", [("LSM", 1060872, 0.01)]),
    ("Rel=0.01s + Ch0 MaskRel=0.01", [("LSM", 1060872, 0.01), ("LSM", 1058824, 0.01)]),
    ("Rel=0.01s + FastRel=20ms", [("LSM", 1060872, 0.01), ("LSM", 1048577, 20.0)]),
    ("Rel=0.01s + VelRel=20ms", [("LSM", 1060872, 0.01), ("LSM", 1048600, 20.0)]),
    ("Rel=0.01s + SlowRel=100ms", [("LSM", 1060872, 0.01), ("LSM", 1048578, 100.0)]),
    ("Rel=0.01s + MaskAtkFast=1", [("LSM", 1060872, 0.01), ("LSM", 1060891, 1.0)]),
    ("Rel=0.01s + MaskAtkRange=10", [("LSM", 1060872, 0.01), ("LSM", 1060892, 10.0)]),
    ("Rel=0.01s + MaskAtk=0.005", [("LSM", 1060872, 0.01), ("LSM", 1060871, 0.005)]),
]:
    y0 = oracle.run_box("LSM", x_step, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                        overrides=ov_meter + extra)[0::4]
    def em(b):
        return (amp_521(y0, b*256+64, b*256+256) / amp_per_vl - 0.05) * 100.0
    print(f"  {label:32s}: pre(b60)={em(60):5.2f}  hi(b120)={em(120):5.2f}  post(b160)={em(160):5.2f}  post(b240)={em(240):5.2f}")

# 2b. Also check: in -60 -> -30 -> -60, what if step is -60 -> -50 -> -60, -60 -> -40 -> -60, -60 -> -20 -> -60?
print("\n=== 2b. Post-step plateau vs peak height (-60 -> X -> -60, Rel=0.01s) ===")
for x_db in [-55, -50, -45, -40, -30, -20]:
    gx = 10.0**(x_db/20.0)
    xs = array('f', [0.0]*(4*N2))
    for i in range(N2):
        xs[4*i] = 0.45 * math.sin(2*math.pi*521.0*i/fs)
        xs[4*i + 2] = (gx if 16384 <= i < 32768 else g60) * wn2[i]
    y0 = oracle.run_box("LSM", xs, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                        overrides=ov_meter + [("LSM", 1060872, 0.01)])[0::4]
    def em(b):
        return (amp_521(y0, b*256+64, b*256+256) / amp_per_vl - 0.05) * 100.0
    print(f"  -60 -> {x_db:3d} -> -60: pre(b60)={em(60):5.2f}  hi(b120)={em(120):5.2f}  post(b240)={em(240):5.2f}  (post-pre = {em(240)-em(60):+5.2f} dB)")
