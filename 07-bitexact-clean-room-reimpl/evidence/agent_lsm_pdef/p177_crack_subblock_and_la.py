import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000.0
N = 4096
P0 = 1034 * 1024

def run_lsm(x0, ovs):
    z = array.array("f", [0.0] * len(x0))
    inp = oracle.interleave([array.array("f", x0), z, z, z])
    return oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs), 4)[0]

def proj_amp(sig, freq, s0, length):
    c = s = 0.0
    w = 2.0 * math.pi * freq / SR
    for i in range(s0, s0 + length):
        c += sig[i] * math.cos(w * i)
        s += sig[i] * math.sin(w * i)
    return 2.0 * math.hypot(c, s) / length

print("=== 1. PeakOnly 187.5@1.50 with Long Release (10000ms) vs Short Release (20ms) ===")
for frel, lrel in ((20.0, 20.0), (10000.0, 10000.0)):
    row = []
    for deg in (0, 30, 60, 90, 120, 150):
        ph = math.radians(deg)
        x0 = [1.50 * math.sin(2*math.pi*187.5*n/SR + ph) for n in range(N)]
        yu = run_lsm(x0, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0)])
        yp = run_lsm(x0, [("LSM", 1048587, 0.0), ("LSM", 1048580, 1.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0),
                          ("LSM", 1048577, frel), ("LSM", 1048594, lrel)])
        g12 = proj_amp(yp, 187.5, 12*256, 256) / proj_amp(yu, 187.5, 12*256, 256)
        row.append(f"{deg}:{g12:.5f}")
    print(f"PeakOnly FRel={frel:7.1f} LRel={lrel:7.1f}: " + "  ".join(row))

print("\n=== 2. VelOnly 150 Hz PURE TONE @ 0.65 (IgnLo=1) vs LA = 0, 32, 64, 96, 128 ===")
x150 = [0.65 * math.sin(2*math.pi*150.0*n/SR) for n in range(N)]
for la_samp in (0, 32, 64, 96, 128):
    la_ms = la_samp * 1000.0 / SR
    yu = run_lsm(x150, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048592, la_ms)])
    yv = run_lsm(x150, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0),
                        ("LSM", 1048577, 20.0), ("LSM", P0+23, 1.0), ("LSM", 1048592, la_ms)])
    g12 = proj_amp(yv, 150.0, 10*256, 320) / proj_amp(yu, 150.0, 10*256, 320)
    print(f"150Hz@0.65 IgnLo=1 LA={la_samp:3d}: g12={g12:.6f}")

print("\n=== 3. VelOnly 187.5@1.50 (IgnLo=1, FRel=10000ms vs 20ms) across phase! ===")
for frel in (20.0, 10000.0):
    row = []
    for deg in (0, 30, 60, 90, 120, 150):
        ph = math.radians(deg)
        x0 = [1.50 * math.sin(2*math.pi*187.5*n/SR + ph) for n in range(N)]
        yu = run_lsm(x0, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0)])
        yv = run_lsm(x0, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0),
                          ("LSM", 1048577, frel), ("LSM", P0+23, 1.0)])
        g12 = proj_amp(yv, 187.5, 12*256, 256) / proj_amp(yu, 187.5, 12*256, 256)
        row.append(f"{deg}:{g12:.5f}")
    print(f"VelOnly 187.5@1.50 FRel={frel:7.1f}: " + "  ".join(row))

print("\n=== 4. VelOnly 187.5@1.50 sample-by-sample yv/yu in b10..b12 (FRel=20ms, phi=0) ===")
x0 = [1.50 * math.sin(2*math.pi*187.5*n/SR) for n in range(N)]
yu = run_lsm(x0, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0)])
yv = run_lsm(x0, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0),
                  ("LSM", 1048577, 20.0), ("LSM", P0+23, 1.0)])
for b in (10, 11):
    s0 = b * 256
    pts = [f"@{o}:{yv[s0+o]/yu[s0+o]:.5f}" if abs(yu[s0+o]) > 0.1 else f"@{o}:(~0)" for o in range(0, 256, 16)]
    print(f"b{b}: " + " ".join(pts))

print("\n=== 5. Check 600Hz PURE TONE (pure B2!) amp sweep for exact VelOnly steady gain (FRel=10000ms) ===")
# Pure 600Hz is 100% in Band 2 (W2=1.0, W0=W1=W3=W4=0.0)!
for amp in (0.020, 0.024, 0.0245, 0.025, 0.026, 0.028, 0.030, 0.040, 0.060, 0.080, 0.100):
    x6 = [amp * math.sin(2*math.pi*600.0*n/SR) for n in range(N)]
    yu = run_lsm(x6, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0)])
    yv = run_lsm(x6, [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0),
                      ("LSM", 1048577, 10000.0), ("LSM", P0+23, 1.0)])
    g12 = proj_amp(yv, 600.0, 10*256, 320) / proj_amp(yu, 600.0, 10*256, 320)
    v_ratio = amp * 40.8773
    print(f"600Hz amp={amp:.4f} (v/vlim={v_ratio:.4f}): g12={g12:.6f}  g*v/vlim={g12*v_ratio:.6f}")
