import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000.0
N = 8192
P0 = 1034 * 1024

def fade_in(n, L=2048):
    return 1.0 if n >= L else 0.5 * (1.0 - math.cos(math.pi * n / L))

def run_lsm(x0, ovs):
    z = array.array("f", [0.0] * len(x0))
    inp = oracle.interleave([array.array("f", x0), z, z, z])
    return oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs), 4)[0]

print("=== Pure 375 Hz & 450 Hz & 600 Hz HIGH-AMP SWEEP (MaxAtt=11 dB, CR=1 vs CR=0) ===")
for f in (375.0, 450.0, 600.0):
    print(f"\n--- f = {f} Hz, CR = 0, MaxAtt = 11 dB ---")
    for amp in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.60, 0.80, 1.00):
        x = [fade_in(n) * amp * math.sin(2*math.pi*f*n/SR) for n in range(N)]
        yu = run_lsm(x, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0)])
        yv = run_lsm(x, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0),
                         ("LSM", P0+22, 11.0)])
        ru = math.sqrt(sum(yu[i]**2 for i in range(24*256, 28*256)))
        rv = math.sqrt(sum(yv[i]**2 for i in range(24*256, 28*256)))
        print(f"  amp={amp:4.2f}: g={rv/ru:.5f}")

print("\n=== Check system_sounds_v100 b18..b26 with VelocityLimit1, VelocityLimit2, MaskEnergy overridden! ===")
cap_path = oracle.CAPTURES_DIR / "system_sounds_v100_Pdef" / "09_ControlFreak.f32"
x = oracle.read_f32(cap_path)
chs = oracle.deinterleave(x, 4)
Ns = 32 * 256
z = array.array("f", [0.0] * Ns)
x_sub = oracle.interleave([chs[0][:Ns], z, z, z])
ovs_base = [("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0)]
unlim = oracle.deinterleave(oracle.run_box("LSM", x_sub, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off"), 4)[0]

for label, extra in [
    ("default", []),
    ("VelLim1=VelLim0", [("LSM", P0+10, 0.045578), ("LSM", P0+11, 0.045578)]),
    ("MaskE=100dB", [("LSM", P0+12, 100.0), ("LSM", P0+13, 100.0), ("LSM", P0+14, 100.0), ("LSM", P0+15, 100.0)]),
    ("CR=0", [("LSM", 1048587, 0.0)]),
    ("SlowRel=100", [("LSM", 1048578, 100.0)]),
    ("LowRel=10000", [("LSM", 1048594, 10000.0)]),
]:
    r = oracle.deinterleave(oracle.run_box("LSM", x_sub, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                                           overrides=ovs_base + extra), 4)[0]
    row = []
    for b in (18, 20, 21, 22, 24):
        s0 = b * 256
        ru = math.sqrt(sum(unlim[i]**2 for i in range(s0, s0+256))/256)
        rr = math.sqrt(sum(r[i]**2 for i in range(s0, s0+256))/256)
        row.append(f"b{b}:{rr/ru:.4f}")
    print(f"  {label:16s}: " + " ".join(row))
