import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def main():
    N = 16384
    fs = 48000.0

    print("=== 1. Resonator Comp order (before vs after limiter) ===")
    # At 300 Hz, resonator comp boosts by ~+1.1 dB; at 521 Hz, resonator comp cuts!
    # Check steady-state output amplitude of 300 Hz and 521 Hz under VelOnly with CompRes=0 vs CompRes=1!
    for freq in (400.0, 521.0, 600.0):
        x = array.array("f", [0.0] * (N * 4))
        for i in range(N):
            x[i*4] = 0.5 * math.sin(2*math.pi*freq*i/fs)
        ov0 = [("LSM", 1048580, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0), ("LSM", 1058838, 36.0)]
        ov1 = [("LSM", 1048580, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 1.0), ("LSM", 1058838, 36.0)]
        r0_off = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off", overrides=[("LSM", 1048587, 0.0)])
        r1_off = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off", overrides=[("LSM", 1048587, 1.0)])
        r0_vel = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov0)
        r1_vel = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov1)
        def rms(buf):
            return math.sqrt(sum(buf[i*4]**2 for i in range(8192, 14000)) / (14000-8192))
        print(f"  f={freq:5.1f} Hz: Poff(CR0)={rms(r0_off):.6f}, Poff(CR1)={rms(r1_off):.6f} (CR gain={20*math.log10(rms(r1_off)/rms(r0_off)):+.3f} dB) | "
              f"Vel(CR0)={rms(r0_vel):.6f}, Vel(CR1)={rms(r1_vel):.6f} (ratio={20*math.log10(rms(r1_vel)/rms(r0_vel)):+.4f} dB)")

    print("\n=== 2. Check exact per-band release time constants (Band 0..4, PeakOnly vs VelOnly) ===")
    # Step a sine at each BandCenter (150, 450, 600, 900, 2000 Hz) from loud (t=0..8191) to quiet (t=8192..24575)
    Nr = 24576
    for mode_name, base_ov in [
        ("VelOnly", [("LSM", 1048580, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
                     ("LSM", 1058825, 0.002), ("LSM", 1058838, 12.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0)]),
        ("PeakOnly", [("LSM", 1048580, 1.0), ("LSM", 1048582, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0)]),
    ]:
        print(f"--- {mode_name} ---")
        for freq in (150.0, 450.0, 600.0, 900.0, 3000.0):
            x = array.array("f", [0.0] * (Nr * 4))
            for i in range(Nr):
                amp = 2.0 if i < 8192 else 0.01
                x[i*4] = amp * math.sin(2*math.pi*freq*i/fs)
            r = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=base_ov)
            # Measure RMS gain in 256-sample windows at dt = 512, 1024, 2048, 4096 after 8192
            gs = []
            for dt in (512, 1024, 2048, 4096):
                t0 = 8192 + dt
                # Wait: use exact integer cycles! 150Hz=320samp, 450Hz=320samp/3, 600Hz=80samp, 900Hz=160samp/3, 3000Hz=16samp -> 320 samples is exact integer cycles for ALL 5!
                in_r = math.sqrt(sum(x[i*4]**2 for i in range(t0, t0+320)))
                out_r = math.sqrt(sum(r[(i+352)*4]**2 for i in range(t0, t0+320)))
                gs.append(out_r / in_r)
            # Estimate linear 1-g tau between dt=512 and dt=2048 (1536 samples)
            d1, d3 = 1.0 - gs[0], 1.0 - gs[2]
            tau_ms = (-1536.0 / math.log(d3 / d1)) / 48.0 if d3 > 1e-5 and d1 > d3 else float('nan')
            t99_ms = tau_ms * math.log(100.0)
            print(f"  f={freq:6.1f} Hz: g(512,1024,2048,4096)=[{gs[0]:.5f}, {gs[1]:.5f}, {gs[2]:.5f}, {gs[3]:.5f}] | tau={tau_ms:6.2f} ms (T_99={t99_ms:6.1f} ms)")

    print("\n=== 3. Check exact attack curve of PeakOnly (3000 Hz burst at t=2048) & VelOnly (600 Hz burst at t=2048) ===")
    Nb = 8192
    # 600 Hz quiet (0.001) then loud (0.5) at t=2048, MaxVelAtt=6.0206 dB, IgnoreLow=0, IgnoreHigh=0
    xb = array.array("f", [0.0] * (Nb * 4))
    for i in range(Nb):
        amp = 0.001 if i < 2048 else 0.5
        xb[i*4] = amp * math.sin(2*math.pi*600*i/fs)
    ov_v = [("LSM", 1048580, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
            ("LSM", 1058825, 0.0001), ("LSM", 1058838, 6.0205999)]
    rv = oracle.run_box("LSM", xb, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_v)
    r0 = oracle.run_box("LSM", xb, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off", overrides=[("LSM", 1048587, 0.0)])
    # Find first sample where rv != r0!
    first_i = next(i for i in range(Nb) if rv[i*4] != r0[i*4])
    print(f"  VelOnly 600Hz step at t=2048 (delay->2400): first diff at out_frame={first_i} (t={first_i-352})")
    for t in range(1840, 2120, 16):
        yi = rv[(t+352)*4]
        y0 = r0[(t+352)*4]
        diff = yi - y0
        ratio = yi / y0 if abs(y0) > 1e-6 else float('nan')
        print(f"    t={t:4d} (out={t+352:4d}): y0={y0:+.6e} y={yi:+.6e} ratio={ratio:+.5f}")

if __name__ == "__main__":
    main()
