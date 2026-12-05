import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

params = oracle.get_box_params("AID37_general", "LSM")
cap_path = oracle.CAPTURES_DIR / "system_sounds_v100_Pdef" / "09_ControlFreak.f32"
x = oracle.read_f32(cap_path)
chs = oracle.deinterleave(x, 4)
Ns = 32 * 256
z = array.array("f", [0.0] * Ns)
x_sub = oracle.interleave([chs[0][:Ns], z, z, z])
ovs_base = [("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0)]
unlim = oracle.deinterleave(oracle.run_box("LSM", x_sub, in_ch=4, mvsc=1.0, block_size=256, protection="off", pilot="off"), 4)[0]
r_def = oracle.deinterleave(oracle.run_box("LSM", x_sub, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ovs_base), 4)[0]

print("=== 1. Sweep ALL time/control params on system_sounds ch0 b18..b24 ===")
P0 = 1034 * 1024
tests = [
    ("default", []),
    ("VelRel=10ms", [("LSM", 1048600, 10.0)]),
    ("VelRel=10000ms", [("LSM", 1048600, 10000.0)]),
    ("FastPeakRel=100", [("LSM", 1048591, 100.0)]),
    ("Attack=1.67ms", [("LSM", 1048593, 1.6666667)]),
    ("LA=0ms", [("LSM", 1048592, 0.0)]),
    ("LA=2ms", [("LSM", 1048592, 2.0)]),
    ("VelLim0=0.02", [("LSM", P0+9, 0.02)]),
    ("VelLim0=0.06", [("LSM", P0+9, 0.06)]),
    ("VelLim0=0.08", [("LSM", P0+9, 0.08)]),
    ("IgnLo=0", [("LSM", P0+23, 0.0)]),
]
for label, extra in tests:
    r = oracle.deinterleave(oracle.run_box("LSM", x_sub, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off",
                                           overrides=ovs_base + extra), 4)[0]
    row = []
    for b in (18, 19, 20, 21, 22, 23):
        s0 = b * 256
        ru = math.sqrt(sum(unlim[i]**2 for i in range(s0, s0+256))/256)
        rr = math.sqrt(sum(r[i]**2 for i in range(s0, s0+256))/256)
        row.append(f"b{b}:{rr/ru:.4f}")
    print(f"  {label:16s}: " + " ".join(row))

print("\n=== 2. Sample-by-sample peak ratio (r_def / unlim) across b19..b23 (every 32 samples) ===")
for b in range(19, 24):
    s0 = b * 256
    pts = []
    for sub in range(8):
        a = s0 + sub*32
        ru = math.sqrt(sum(unlim[i]**2 for i in range(a, a+32))/32)
        rr = math.sqrt(sum(r_def[i]**2 for i in range(a, a+32))/32)
        pts.append(f"@{sub*32:3d}:{rr/(ru+1e-9):.3f}")
    print(f"  b{b}: " + " ".join(pts))

print("\n=== 3. Check 375Hz pure tone (CR=1!) amp sweep with MaxAtt=11 dB! ===")
SR = 48000.0; N = 8192
def fade_in(n, L=2048): return 1.0 if n >= L else 0.5*(1-math.cos(math.pi*n/L))
for amp in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.60, 0.80):
    x3 = [fade_in(n)*amp*math.sin(2*math.pi*375.0*n/SR) for n in range(N)]
    z2 = array.array("f", [0.0]*N)
    inp = oracle.interleave([array.array("f", x3), z2, z2, z2])
    yu = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="off", block_size=256), 4)[0]
    yv = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs_base), 4)[0]
    ru = math.sqrt(sum(yu[i]**2 for i in range(24*256, 28*256)))
    rv = math.sqrt(sum(yv[i]**2 for i in range(24*256, 28*256)))
    print(f"  375Hz CR=1 amp={amp:.2f}: g={rv/ru:.5f}")
