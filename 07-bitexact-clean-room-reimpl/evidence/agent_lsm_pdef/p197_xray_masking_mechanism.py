import sys, math, array, random
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
P0 = 1034 * 1024
P2 = 1036 * 1024
HV600 = 1.863108
params = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(params)
cc0 = st0.cfg_c.ch[0]

def run_probe(x2, extra=None, amp0=0.40):
    N = len(x2)
    x0 = [amp0 * math.sin(2*math.pi*600.0*n/SR) for n in range(N)]
    z = array.array("f", [0.0]*N)
    inp = oracle.interleave([array.array("f", x0), z, array.array("f", x2), z])
    ovs = [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0),
           ("LSM", P0+22, 30.0), ("LSM", 1048577, 10.0)]
    if extra: ovs.extend(extra)
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs), 4)[0]
    yu = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="off", block_size=256, overrides=[("LSM", 1048587, 0.0)]), 4)[0]
    return yo, yu

def vlim_at(y, yu, b, amp0=0.40):
    s0 = b * 256 + 160
    ru = math.sqrt(sum(yu[i]**2 for i in range(s0, s0+96)))
    ry = math.sqrt(sum(y[i]**2 for i in range(s0, s0+96)))
    return (ry / (ru + 1e-12)) * amp0 * HV600 / 0.94658

N = 64 * 256
rng = random.Random(123)

print("=== TEST 1: Pure single tone @ amp=0.50 (-6dBFS!) across 2..15 kHz on ch2 ===")
for f in (2000, 4000, 6000, 7500, 8500, 9500, 10500, 11500, 12500, 14000):
    x2 = [0.50 * math.sin(2*math.pi*f*n/SR) for n in range(N)]
    yo, yu = run_probe(x2)
    print(f"  tone {f:5d} Hz @ 0.50: vlim_O = {vlim_at(yo, yu, 55):.5f}")

print("\n=== TEST 2: 200-Hz narrowband noise vs 1000-Hz bandpass noise (RMS=0.05) across 2..15 kHz ===")
# Synthesize bandpass noise via sum of 40 random-freq tones inside [f1, f2]
for f1, f2 in [(2000,3000),(3000,4000),(4000,5000),(5000,6000),(6000,7000),(7000,8000),(8000,9000),(9000,10000),(10000,11000),(11000,12000),(12000,13000),(13000,14000),(7000,12000)]:
    fs_t = [rng.uniform(f1, f2) for _ in range(40)]
    phs = [rng.uniform(0, 2*math.pi) for _ in range(40)]
    a_each = 0.05 * math.sqrt(2.0 / 40.0)
    x2 = [0.0] * N
    for f, ph in zip(fs_t, phs):
        w = 2*math.pi*f/SR
        for n in range(N): x2[n] += a_each * math.sin(w*n + ph)
    yo, yu = run_probe(x2)
    print(f"  band [{f1:5d},{f2:5d}] Hz (40 rand tones, rms=0.05): vlim_O = {vlim_at(yo, yu, 55):.5f}")

print("\n=== TEST 3: Which channel's MaskBand / MaskAttack / MaskRelease does Oracle read? (ch0 vs ch2) ===")
wn = [rng.gauss(0.0, 1.0) * (10.0**(-52.0/20.0)) for _ in range(N)]
yo_base, yu = run_probe(wn)
print(f"  WN@-52dBFS baseline: b55 vlim_O = {vlim_at(yo_base, yu, 55):.5f}")
for label, ov in [
    ("ch0 MaskBand=[2k,4k]", [("LSM", P0+5, 2000.0), ("LSM", P0+6, 4000.0)]),
    ("ch2 MaskBand=[2k,4k]", [("LSM", P2+5, 2000.0), ("LSM", P2+6, 4000.0)]),
    ("ch0 MaskAtk=2.0s",     [("LSM", P0+7, 2.0)]),
    ("ch2 MaskAtk=2.0s",     [("LSM", P2+7, 2.0)]),
    ("ch0 MaskRel=2.0s",     [("LSM", P0+8, 2.0)]),
    ("ch2 MaskRel=2.0s",     [("LSM", P2+8, 2.0)]),
    ("ch0 MaskAtkFast=500",  [("LSM", P0+27, 500.0)]),
    ("ch2 MaskAtkFast=500",  [("LSM", P2+27, 500.0)]),
    ("ch0 MaskAtkRng=10",    [("LSM", P0+28, 10.0)]),
    ("ch2 MaskAtkRng=10",    [("LSM", P2+28, 10.0)]),
]:
    yo, _ = run_probe(wn, extra=ov)
    print(f"  {label:22s}: b20={vlim_at(yo, yu, 20):.5f}  b55={vlim_at(yo, yu, 55):.5f}")

print("\n=== TEST 4: Check WHY 81 tones@0.01 gave 0.046 while WN@-52dBFS gave >0.15! ===")
# Check 81 tones at 75Hz grid WITH amp=0.01 vs RANDOM freqs vs WN filtered to [7000..13000]!
for label, x2 in [
    ("81 tones 75Hz grid amp=0.01", [sum(0.01*math.sin(2*math.pi*((93+i)*75.0)*n/SR + i*1.7) for i in range(81)) for n in range(N)]),
    ("81 tones 75Hz grid amp=0.001", [sum(0.001*math.sin(2*math.pi*((93+i)*75.0)*n/SR + i*1.7) for i in range(81)) for n in range(N)]),
    ("81 tones rand freqs amp=0.001", [sum(0.001*math.sin(2*math.pi*(6988 + i*73.17)*n/SR + i*1.7) for i in range(81)) for n in range(N)]),
    ("200 tones rand 3k..14k amp=0.0005", [sum(0.0005*math.sin(2*math.pi*(3000 + i*54.73)*n/SR + i*1.7) for i in range(200)) for n in range(N)]),
]:
    yo, yu = run_probe(x2)
    rms2 = math.sqrt(sum(v*v for v in x2)/N)
    print(f"  {label:34s} (rms={rms2:.5f}): vlim_O={vlim_at(yo, yu, 55):.5f}")
