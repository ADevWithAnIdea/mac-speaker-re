import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def measure_600hz_gain(N, ov, bs=512, start=4096, length=3200):
    t600 = array.array("f", [0.0] * (N * 4))
    for i in range(N):
        t600[i*4] = 0.5 * math.sin(2*math.pi*600*i/48000)
    r = oracle.run_box("LSM", t600, in_ch=4, mvsc=1.0, block_size=bs, protection="default", pilot="off", overrides=ov)
    in_rms = math.sqrt(sum(t600[i*4]**2 for i in range(start, start+length)))
    out_rms = math.sqrt(sum(r[(i+352)*4]**2 for i in range(start, start+length)))
    return out_rms / in_rms

def main():
    ov_base = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1058825, 0.0001), ("LSM", 1058838, 6.0205999),
    ]
    print("=== 1. Why is g_meas = 0.49965754 instead of 0.50000000? Sweep params ===")
    for name, extra, N, st in [
        ("default (t=4096..7296)", [], 8192, 4096),
        ("longer (t=40000..43200)", [], 48000, 40000),
        ("VelRel=50ms", [("LSM", 1048600, 50.0)], 8192, 4096),
        ("VelRel=2000ms", [("LSM", 1048600, 2000.0)], 8192, 4096),
        ("FastRel=50ms", [("LSM", 1048577, 50.0)], 8192, 4096),
        ("FastRel=2000ms", [("LSM", 1048577, 2000.0)], 8192, 4096),
        ("LowBandRel=50ms", [("LSM", 1048594, 50.0)], 8192, 4096),
        ("Att=1.0ms", [("LSM", 1048593, 1.0)], 8192, 4096),
        ("Att=2.0ms", [("LSM", 1048593, 2.0)], 8192, 4096),
        ("Att=5.0ms", [("LSM", 1048593, 5.0)], 8192, 4096),
        ("IgnoreLow=0,IgnoreHigh=0", [("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0)], 8192, 4096),
    ]:
        g = measure_600hz_gain(N, ov_base + extra, bs=512, start=st)
        print(f"  {name:30s}: g={g:.8f} ({20*math.log10(g):+.6f} dB, diff={20*math.log10(g/0.5):+.6f} dB)")

    print("\n=== 2. Check bs = 1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256 ===")
    for bs in (1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256):
        g = measure_600hz_gain(8192, ov_base, bs=bs)
        print(f"  bs={bs:3d}: g={g:.8f} ({20*math.log10(g):+.6f} dB, diff={20*math.log10(g/0.5):+.6f} dB)")

    print("\n=== 3. Check PeakOnly on DC=2.0 (step response & steady state) ===")
    # Use a 100 Hz tone? No, use a CONSTANT DC = 2.0 on ch0 with PeakOnly!
    # Wait: let's check DC = 2.0 for t = 0..8191, then DC = 0.1 for t = 8192..24575!
    # That directly gives us the EXACT sample-by-sample gain curve g[t] = y[t+352] / x[t]!!
    Nstep = 24576
    x_dc = array.array("f", [0.0] * (Nstep * 4))
    for i in range(Nstep):
        if i < 1024:
            x_dc[i*4] = 0.1
        elif i < 8192:
            x_dc[i*4] = 2.0
        else:
            x_dc[i*4] = 0.1
    ov_pk = [
        ("LSM", 1048580, 1.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
    ]
    r_pk = oracle.run_box("LSM", x_dc, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
    print("  PeakOnly DC step (x=0.1 -> 2.0 at t=1024 -> 0.1 at t=8192):")
    print("  Around attack (t=840..1040, step 16):")
    for t in range(840, 1048, 16):
        g = r_pk[(t+352)*4] / x_dc[t*4]
        print(f"    t={t:5d}: x={x_dc[t*4]:.2f} y(t+352)={r_pk[(t+352)*4]:.7f} g={g:.7f} ({20*math.log10(max(abs(g),1e-12)):+.4f} dB)")
    print("  Steady state (t=2000..8000, step 1000):")
    for t in range(2000, 8001, 1000):
        g = r_pk[(t+352)*4] / x_dc[t*4]
        print(f"    t={t:5d}: y={r_pk[(t+352)*4]:.7f} g={g:.7f}")
    print("  Around release (t=8192..16000):")
    for dt in (0, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192):
        t = 8192 + dt
        g = r_pk[(t+352)*4] / x_dc[t*4]
        print(f"    t={t:5d} (+{dt:4d}): g={g:.7f} ({20*math.log10(max(abs(g),1e-12)):+.4f} dB)")

if __name__ == "__main__":
    main()
