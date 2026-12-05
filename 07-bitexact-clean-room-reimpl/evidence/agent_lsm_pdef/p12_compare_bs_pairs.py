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
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1058825, 0.0001), ("LSM", 1058838, 6.0205999),
        ("LSM", 1058839, 1.0), ("LSM", 1058840, 1.0),
    ]
    outs = {}
    for bs in (16, 32, 64, 128, 256, 512):
        outs[bs] = oracle.run_box("LSM", chord, in_ch=4, mvsc=1.0, block_size=bs, protection="default", pilot="off", overrides=ov_sat)

    print("=== Pairwise comparisons ===")
    for a, b in [(16, 32), (32, 64), (64, 128), (128, 256), (256, 512)]:
        print(oracle.fmt_cmp(f"bs={a:3d} vs {b:3d} (full)  ", oracle.compare_f32(outs[a], outs[b])))
        print(oracle.fmt_cmp(f"bs={a:3d} vs {b:3d} (steady)", oracle.compare_f32(outs[a][4096*4:], outs[b][4096*4:])))

    print("\n=== Check steady-state 600 Hz gain vs MaxVelocityAttenuation ===")
    t600 = array.array("f", [0.0] * (N * 4))
    for i in range(N):
        t600[i*4] = 0.5 * math.sin(2*math.pi*600*i/48000)
    for att in (1.0, 3.0, 6.0, 6.0205999, 10.0, 11.0, 12.0, 20.0):
        ov = [
            ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
            ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
            ("LSM", 1058825, 0.0001), ("LSM", 1058838, att),
        ]
        r = oracle.run_box("LSM", t600, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov)
        # 4096..7296 = 3200 samples = 40 exact cycles of 600 Hz!
        in_rms = math.sqrt(sum(t600[i*4]**2 for i in range(4096, 4096+3200)))
        out_rms = math.sqrt(sum(r[(i+352)*4]**2 for i in range(4096, 4096+3200)))
        g_meas = out_rms / in_rms
        g_exp = 10.0 ** (-att / 20.0)
        print(f"  MaxAtt={att:9.6f} dB: g_meas={g_meas:.8f} ({20*math.log10(g_meas):+.6f} dB) vs 10^(-att/20)={g_exp:.8f} (diff_dB={20*math.log10(g_meas/g_exp):+.6f})")

    print("\n=== Check steady-state 600 Hz gain for bs=16, 32, 64, 128, 256 at MaxAtt=6.0206 dB ===")
    ov6 = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1058825, 0.0001), ("LSM", 1058838, 6.0205999),
    ]
    for bs in (16, 32, 64, 128, 256):
        r = oracle.run_box("LSM", t600, in_ch=4, mvsc=1.0, block_size=bs, protection="default", pilot="off", overrides=ov6)
        in_rms = math.sqrt(sum(t600[i*4]**2 for i in range(4096, 4096+3200)))
        out_rms = math.sqrt(sum(r[(i+352)*4]**2 for i in range(4096, 4096+3200)))
        g_meas = out_rms / in_rms
        print(f"  bs={bs:3d}: g_meas={g_meas:.8f} ({20*math.log10(g_meas):+.6f} dB)")

if __name__ == "__main__":
    main()
