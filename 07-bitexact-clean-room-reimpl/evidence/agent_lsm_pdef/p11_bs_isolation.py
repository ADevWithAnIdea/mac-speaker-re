import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def main():
    N = 8192
    chord = array.array("f", [0.0] * (N * 4))
    for i in range(N):
        chord[i*4] = 0.25 * (
            math.sin(2*math.pi*400*i/48000) +
            math.sin(2*math.pi*600*i/48000) +
            math.sin(2*math.pi*900*i/48000)
        )
    ov_sat = [
        ("LSM", 1048580, 0.0),
        ("LSM", 1048581, 0.0),
        ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0),
        ("LSM", 1048584, 0.0),
        ("LSM", 1048587, 0.0), # CompRes=0
        ("LSM", 1058825, 0.0001),
        ("LSM", 1058838, 6.0205999), # g = 0.5
        ("LSM", 1058839, 1.0),
        ("LSM", 1058840, 1.0),
    ]
    r512 = oracle.run_box("LSM", chord, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_sat)
    print("=== Steady-state saturated chord [4096..8191]: bs vs 512 ===")
    for bs in (16, 32, 64, 128, 192, 256):
        r = oracle.run_box("LSM", chord, in_ch=4, mvsc=1.0, block_size=bs, protection="default", pilot="off", overrides=ov_sat)
        c_all = oracle.compare_f32(r512, r)
        c_ss = oracle.compare_f32(r512[4096*4:], r[4096*4:])
        print(f"  bs={bs:3d}: full SNR={c_all['snr_db']:6.2f} dB (max={c_all['max_abs']:.2e}) | steady[4096:] SNR={c_ss['snr_db']:6.2f} dB (diffs={c_ss['diffs']}, max={c_ss['max_abs']:.2e})")

    # Also check impulse on top of saturated chord for bs=32, 64, 128, 256!
    print("\n=== Impulse (t0=4096+p) span on saturated chord for bs=32, 64 ===")
    for bs in (32, 64):
        r0 = oracle.run_box("LSM", chord, in_ch=4, mvsc=1.0, block_size=bs, protection="default", pilot="off", overrides=ov_sat)
        for p in (0, 31, 32, 63, 64, 127, 128):
            t0 = 4096 + p
            s1 = array.array("f", chord); s1[t0*4] += 0.05
            r1 = oracle.run_box("LSM", s1, in_ch=4, mvsc=1.0, block_size=bs, protection="default", pilot="off", overrides=ov_sat)
            nz = [i for i in range(N) if abs((r1[i*4]-r0[i*4])/0.05) > 1e-6]
            print(f"  bs={bs:2d} p={p:3d} (t0={t0}): abs=[{nz[0]}..{nz[-1]}] (len={nz[-1]-nz[0]+1})")

    # Also check exact steady-state gain for MaxVelocityAttenuation = 3, 6, 6.0206, 10, 11, 12 dB!
    print("\n=== Exact saturated gain vs MaxVelocityAttenuation (600 Hz tone, IgnoreLow/High=1) ===")
    t600 = array.array("f", [0.0] * (N * 4))
    for i in range(N):
        t600[i*4] = 0.5 * math.sin(2*math.pi*600*i/48000)
    for att in (3.0, 6.0, 6.0205999, 10.0, 11.0, 12.0, 20.0):
        ov = [
            ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
            ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
            ("LSM", 1058825, 0.0001), ("LSM", 1058838, att),
        ]
        r = oracle.run_box("LSM", t600, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov)
        # Measure RMS ratio on [4096..7936] (exact 48 cycles of 600 Hz = 3840 samples!)
        in_rms = math.sqrt(sum(t600[i*4]**2 for i in range(4096, 4096+3840)))
        out_rms = math.sqrt(sum(r[(i+352)*4]**2 for i in range(4096, 4096+3840)))
        g_meas = out_rms / in_rms
        g_exp = 10.0 ** (-att / 20.0)
        print(f"  MaxAtt={att:9.6f} dB: g_meas={g_meas:.8f} ({20*math.log10(g_meas):+.6f} dB) vs 10^(-att/20)={g_exp:.8f} (ratio={g_meas/g_exp:.6f})")

if __name__ == "__main__":
    main()
