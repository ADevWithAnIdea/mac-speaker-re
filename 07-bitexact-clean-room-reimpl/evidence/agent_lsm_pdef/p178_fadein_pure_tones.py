import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000.0
N = 8192
P0 = 1034 * 1024

def fade_in(n, L=2048):
    if n >= L: return 1.0
    return 0.5 * (1.0 - math.cos(math.pi * n / L))

def run_lsm(x0, ovs):
    z = array.array("f", [0.0] * len(x0))
    inp = oracle.interleave([array.array("f", x0), z, z, z])
    return oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs), 4)[0]

def vel_ovs(extra=None, cr=0):
    ovs = [("LSM", 1048587, float(cr)), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0),
           ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0), ("LSM", 1048601, 0.0)]
    if extra: ovs.extend(extra)
    return ovs

def unlim_ovs(cr=0):
    return [("LSM", 1048587, float(cr)), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0),
            ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0)]

def proj_amp(sig, freq, s0, length):
    c = s = 0.0
    w = 2.0 * math.pi * freq / SR
    for i in range(s0, s0 + length):
        c += sig[i] * math.cos(w * i)
        s += sig[i] * math.sin(w * i)
    return 2.0 * math.hypot(c, s) / length

print("=== 1. PURE 600 Hz WITH 2048-SAMP FADE-IN (ZERO ONSET TRANSIENT!) ===")
for frel in (200.0, 10000.0):
    print(f"\n--- 600Hz fade-in, FRel={frel} ms ---")
    for amp in (0.020, 0.023, 0.024, 0.0245, 0.025, 0.026, 0.028, 0.030, 0.040, 0.060, 0.080, 0.100):
        x6 = [fade_in(n) * amp * math.sin(2*math.pi*600.0*n/SR) for n in range(N)]
        yu = run_lsm(x6, unlim_ovs(0))
        yv = run_lsm(x6, vel_ovs([("LSM", 1048577, frel), ("LSM", P0+23, 1.0)], cr=0))
        g = proj_amp(yv, 600.0, 20*256, 320) / proj_amp(yu, 600.0, 20*256, 320)
        vr = amp * 40.8773
        print(f"  amp={amp:.4f} (v/vlim={vr:.4f}): g={g:.6f}  g*v/vlim={g*vr:.6f}")

print("\n=== 2. PURE 187.5 Hz WITH 2048-SAMP FADE-IN (IgnLo=1, FRel=20ms) ===")
for amp in (0.50, 0.65, 0.72, 0.73, 1.00, 1.50, 2.00):
    row = []
    for deg in (0, 30, 90):
        ph = math.radians(deg)
        x = [fade_in(n) * amp * math.sin(2*math.pi*187.5*n/SR + ph) for n in range(N)]
        yu = run_lsm(x, unlim_ovs(0))
        yv = run_lsm(x, vel_ovs([("LSM", 1048577, 20.0), ("LSM", P0+23, 1.0)], cr=0))
        g = proj_amp(yv, 187.5, 24*256, 256) / proj_amp(yu, 187.5, 24*256, 256)
        row.append(f"phi={deg:2d}:{g:.5f}")
    print(f"  amp={amp:4.2f}: " + "  ".join(row))

print("\n=== 3. PURE 521 Hz WITH 2048-SAMP FADE-IN (CR=0 & CR=1, FRel=200ms) ===")
for cr in (0, 1):
    print(f"\n--- 521Hz fade-in, CR={cr} ---")
    for amp in (0.02, 0.05, 0.10, 0.20, 0.40, 0.80):
        x = [fade_in(n) * amp * math.sin(2*math.pi*521.0*n/SR) for n in range(N)]
        yu = run_lsm(x, unlim_ovs(cr))
        yv = run_lsm(x, vel_ovs([("LSM", 1048577, 200.0), ("LSM", P0+23, 1.0)], cr=cr))
        # measure steady RMS ratio at b24..b27
        ru = math.sqrt(sum(yu[i]**2 for i in range(24*256, 28*256)))
        rv = math.sqrt(sum(yv[i]**2 for i in range(24*256, 28*256)))
        print(f"  amp={amp:.2f}: rms_ratio={rv/ru:.6f}")
