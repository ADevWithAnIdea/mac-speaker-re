import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000.0
N = 4096
P0 = 1034 * 1024

def run_vel(x0, extra=None, cr=0):
    z = array.array("f", [0.0] * len(x0))
    inp = oracle.interleave([array.array("f", x0), z, z, z])
    ovs = [("LSM", 1048587, float(cr)), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0),
           ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0), ("LSM", 1048601, 0.0)]
    if extra: ovs.extend(extra)
    return oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs), 4)[0]

def run_unlim(x0, cr=0):
    z = array.array("f", [0.0] * len(x0))
    inp = oracle.interleave([array.array("f", x0), z, z, z])
    ovs = [("LSM", 1048587, float(cr)), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0),
           ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0)]
    return oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs), 4)[0]

def proj_amp(sig, freq, s0, length):
    c = s = 0.0
    w = 2.0 * math.pi * freq / SR
    for i in range(s0, s0 + length):
        c += sig[i] * math.cos(w * i)
        s += sig[i] * math.sin(w * i)
    return 2.0 * math.hypot(c, s) / length

print("=== TEST 1: 187.5 Hz amp=0.65 fine phase sweep (5 deg steps) vs SpeakerResponseLookAhead ===")
for la_samp in (0, 16, 32, 64, 96, 128):
    la_ms = la_samp * 1000.0 / SR
    cuts = []
    for deg in range(0, 180, 5):
        ph = math.radians(deg)
        x0 = [0.65 * math.sin(2*math.pi*187.5*n/SR + ph) for n in range(N)]
        yu = run_unlim(x0)
        yv = run_vel(x0, [("LSM", 1048577, 20.0), ("LSM", P0+23, 1.0), ("LSM", 1048592, la_ms)])
        g12 = proj_amp(yv, 187.5, 12*256, 256) / proj_amp(yu, 187.5, 12*256, 256)
        if g12 < 0.999:
            cuts.append((deg, round(g12, 4)))
    print(f"LA={la_samp:3d} samp ({la_ms:.3f}ms): {len(cuts):2d}/36 cut -> {cuts}")

print("\n=== TEST 2: 187.5 Hz amp=0.65, LA=32, fine phase sweep around 140..180 and 0..20, checking b2..b12 ===")
for deg in (0, 5, 10, 75, 80, 85, 140, 145, 150, 155, 160, 165, 170, 175):
    ph = math.radians(deg)
    x0 = [0.65 * math.sin(2*math.pi*187.5*n/SR + ph) for n in range(N)]
    yu = run_unlim(x0)
    yv = run_vel(x0, [("LSM", 1048577, 20.0), ("LSM", P0+23, 1.0)])
    gs = [proj_amp(yv, 187.5, b*256, 256) / proj_amp(yu, 187.5, b*256, 256) for b in range(2, 13)]
    print(f"phi={deg:3d}: b2={gs[0]:.4f} b3={gs[1]:.4f} b4={gs[2]:.4f} b5={gs[3]:.4f} b6={gs[4]:.4f} | b12={gs[-1]:.4f}")

print("\n=== TEST 3: 187.5 Hz amp=1.50 phase sweep with LA=0, 32, 128 ===")
for la_samp in (0, 32, 128):
    la_ms = la_samp * 1000.0 / SR
    row = []
    for deg in range(0, 180, 30):
        ph = math.radians(deg)
        x0 = [1.50 * math.sin(2*math.pi*187.5*n/SR + ph) for n in range(N)]
        yu = run_unlim(x0)
        yv = run_vel(x0, [("LSM", 1048577, 20.0), ("LSM", P0+23, 1.0), ("LSM", 1048592, la_ms)])
        g12 = proj_amp(yv, 187.5, 12*256, 256) / proj_amp(yu, 187.5, 12*256, 256)
        row.append(f"{deg}:{g12:.5f}")
    print(f"amp=1.50 LA={la_samp:3d}: " + "  ".join(row))

print("\n=== TEST 4: 187.5 Hz amp=1.50, check WHICH bands are cut using tiny orthogonal probe tones! ===")
# Add tiny 400Hz (pure B1), 600Hz (pure B2), 900Hz (pure B3) at amp=1e-4 so we read exact g1, g2, g3!
for amp in (0.65, 1.00, 1.50, 2.00):
    for deg in (0, 30, 90):
        ph = math.radians(deg)
        eps = 1e-4
        x0 = [amp*math.sin(2*math.pi*187.5*n/SR + ph)
              + eps*math.sin(2*math.pi*450.0*n/SR) # pure B1? Wait: B1 center=400(k=3=450Hz!), B2=600(k=4), B3=900(k=6)
              + eps*math.sin(2*math.pi*600.0*n/SR)
              + eps*math.sin(2*math.pi*900.0*n/SR) for n in range(N)]
        yu = run_unlim(x0)
        yv = run_vel(x0, [("LSM", 1048577, 20.0), ("LSM", P0+23, 1.0)])
        # Wait: 450, 600, 900 are exact multiples of 150 Hz -> 320 samples is exact period, NOT orthogonal to 187.5!
        # Use 1280 samples = 5 cycles of 187.5 Hz = 4 cycles of 150 Hz = exact orthogonal for ALL of 187.5, 450, 600, 900!
        s0 = 10 * 256
        g187 = proj_amp(yv, 187.5, s0, 1280) / proj_amp(yu, 187.5, s0, 1280)
        g1 = proj_amp(yv, 450.0, s0, 1280) / proj_amp(yu, 450.0, s0, 1280)
        g2 = proj_amp(yv, 600.0, s0, 1280) / proj_amp(yu, 600.0, s0, 1280)
        g3 = proj_amp(yv, 900.0, s0, 1280) / proj_amp(yu, 900.0, s0, 1280)
        print(f"amp={amp:4.2f} phi={deg:2d}: g_tot={g187:.5f} | g1(450)={g1:.5f} g2(600)={g2:.5f} g3(900)={g3:.5f}")
